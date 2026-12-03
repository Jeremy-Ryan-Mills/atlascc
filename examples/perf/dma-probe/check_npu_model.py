"""Execute the probe's Atlas streams on npu_model and check what they move.

Run with npu_model's interpreter (Python >= 3.14, torch) and the pinned checkout on PYTHONPATH:

    PYTHONPATH=NPU_MODEL_ROOT NPU_PYTHON check_npu_model.py GEN_DIR [--atlas-root ATLAS_MLIR] [--cycle-model] -o R.json

GEN_DIR is gen_program.py's --out. Each case's words are first given the epilogue atlas-mlir's raw launch
appends (runtime/atlas_host.c `load_raw_program`), so the model runs the image the guest writes to IMEM.
The words are decoded with atlas-mlir's RTL decoder inventory (tools/check_program_decode.py) and bound to
npu_model instruction objects that must re-encode to the same words (tools/model_instructions.py), then:

  functional   atlas-mlir's PhysicalFunctionalInterpreter (exactness/functional_runtime.py) over npu_model's
               instruction semantics: the stream must halt at its ECALL; every executed DMA transfer is
               recorded and the loads and stores must tile the requested DRAM ranges exactly, in order,
               with the requested byte totals; data checks mirror the guest's (probe.c) and extend them to
               every written block; guard bytes around each written range must be unchanged.
  cycle model  (--cycle-model) npu_model's tick model through npu_performance.speed_of_light.execute, the
               runner atlascc's npu_model_stats.py uses: cycles and DMA beats. Simulated, on npu_model's
               DRAM curve (untethered VCS EE290SimConfig), not TL100.
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

EPILOGUE = (0x00000013, 0xc1102ff3, 0x00000013, 0xc10f9073, 0x00000013, 0x00000073)   # atlas_host.c
ECALL = 0x00000073


def dram_sig(region, t, end):
    return 0xd3a0000000000000 | region << 48 | end << 44 | t


def vmem_sig(region, ch, end):
    return 0x5eed000000000000 | region << 48 | end << 44 | ch << 32 | 0x9abcdef


class Recorded:
    """An npu_model DMA instruction that logs (direction, DRAM address, VMEM byte, length) as it executes."""

    def __init__(self, instruction, log):
        self.instruction, self.log = instruction, log

    def __getattr__(self, name):
        return getattr(self.instruction, name)

    def exec(self, state):
        i = self.instruction
        load = type(i).__name__ == 'DMA_LOAD'
        dram_reg, vmem_reg = (i.rs1, i.rd) if load else (i.rd, i.rs1)
        self.log.append(('load' if load else 'store', state.dma_dram_address(state.read_xrf(dram_reg)),
                         state.dma_vmem_byte_address(state.read_xrf(vmem_reg)), state.read_xrf(i.rs2)))
        i.exec(state)


def channels(case, load):
    return [ch for ch, role in enumerate(case['roles']) if (role == 'load') == load]


def functional(case, instructions, atlas_root):
    sys.path.insert(0, str(atlas_root / 'python' / 'atlas_mlir' / 'exactness'))
    from functional_runtime import PhysicalFunctionalInterpreter
    from npu_model.functional import FunctionalConfig
    from npu_model.functional.program import FunctionalInstruction, FunctionalProgram

    T, region = case['transfer_bytes'], case['region']
    log, problems = [], []
    program = FunctionalProgram([FunctionalInstruction(pc, Recorded(i, log) if type(i).__name__ in
                                                       ('DMA_LOAD', 'DMA_STORE') else i, pc + 1, f'{i.to_bytecode():08x}')
                                 for pc, i in enumerate(instructions)])
    dram, vmem = {}, {}
    loads, stores = channels(case, True), channels(case, False)
    for k, ch in enumerate(loads if case['load_transfers'] else []):
        t = case['load_transfers'] - len(loads) + k
        a = case['read_base'] + t * T
        dram[a], dram[a + T - 8] = struct.pack('<Q', dram_sig(region, t, 0)), struct.pack('<Q', dram_sig(region, t, 1))
    for ch in stores if case['store_transfers'] else []:
        b = case['vmem_byte'][ch]
        vmem[b], vmem[b + T - 8] = struct.pack('<Q', vmem_sig(region, ch, 0)), struct.pack('<Q', vmem_sig(region, ch, 1))
    guard = bytes([0xa5]) * T
    if case['write_bytes']:
        dram[case['write_base'] - T] = guard
        dram[case['write_base'] + case['write_bytes']] = guard
    start = time.time()
    result = PhysicalFunctionalInterpreter(FunctionalConfig(numerics='rtl')).run(
        program, max_instructions=10 * len(instructions) * (case['rounds'] + 1), dram=dram, vmem=vmem)
    state = result.state
    if not state.halted or result.halt_reason != 'ecall':
        problems.append(f'halt {result.halt_reason!r}')
    if result.final_pc != len(instructions):
        problems.append(f'final pc {result.final_pc} != {len(instructions)}')
    for direction, base, count in (('load', case['read_base'], case['load_transfers']),
                                   ('store', case['write_base'], case['store_transfers'])):
        seen = [(a, v, n) for d, a, v, n in log if d == direction]
        roles = channels(case, direction == 'load')
        want = [(base + t * T, case['vmem_byte'][roles[t % len(roles)]], T) for t in range(count)]
        if seen != want:
            bad = next((t for t, (s, w) in enumerate(zip(seen, want)) if s != w), min(len(seen), len(want)))
            problems.append(f'{direction}: {len(seen)} transfers, first difference at {bad}')
    read = lambda a, n: bytes(state.read_dram(a, n).numpy().tobytes())
    vread = lambda b, n: bytes(state.read_vmem(b, 0, n).numpy().tobytes())
    q = lambda raw: struct.unpack('<Q', raw)[0]
    for k, ch in enumerate(loads if case['load_transfers'] else []):
        t = case['load_transfers'] - len(loads) + k
        b = case['vmem_byte'][ch]
        if (q(vread(b, 8)), q(vread(b + T - 8, 8))) != (dram_sig(region, t, 0), dram_sig(region, t, 1)):
            problems.append(f'load channel {ch}: buffer is not block {t}')
    for t in range(case['store_transfers']):
        ch = stores[t % len(stores)]
        a = case['write_base'] + t * T
        if (q(read(a, 8)), q(read(a + T - 8, 8))) != (vmem_sig(region, ch, 0), vmem_sig(region, ch, 1)):
            problems.append(f'store block {t}: not channel {ch} buffer')
            break
    if case['write_bytes'] and (read(case['write_base'] - T, T) != guard or
                                read(case['write_base'] + case['write_bytes'], T) != guard):
        problems.append('a store wrote outside its range')
    moved = {d: sum(n for dd, _, _, n in log if dd == d) for d in ('load', 'store')}
    if moved['load'] != case['read_bytes'] or moved['store'] != case['write_bytes']:
        problems.append(f'bytes moved {moved} != requested')
    return {'status': 'PASS' if not problems else 'FAIL', 'problems': problems,
            'instructions_executed': result.instructions_executed, 'halt_reason': result.halt_reason,
            'dma_transfers': len(log), 'read_bytes': moved['load'], 'write_bytes': moved['store'],
            'seconds': round(time.time() - start, 2)}


def cycle_model(instructions, max_cycles):
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.software.program import InstantiableProgram
    from npu_performance import speed_of_light as sol

    config = DefaultHardwareConfig()
    start = time.time()
    run = sol.execute(InstantiableProgram(list(instructions)), config, max_cycles)
    read, write = 32 * run.load_beats, 32 * run.store_beats
    return {'evidence': 'simulated', 'model': 'npu_model DefaultHardwareConfig, ' + sol.describe_memory(config),
            'cycles': run.cycles, 'read_bytes': read, 'write_bytes': write,
            'B_per_cycle': round((read + write) / run.cycles, 6), 'seconds': round(time.time() - start, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gen', type=Path)
    ap.add_argument('--atlas-root', type=Path, default=Path(__file__).resolve().parents[4] / 'atlas-mlir')
    ap.add_argument('--cycle-model', action='store_true')
    ap.add_argument('--max-cycles', type=int, default=200_000_000)
    ap.add_argument('-o', dest='out', type=Path)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.atlas_root))
    from npu_model.configs import isa_definition as isa
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((args.atlas_root / 'docs' / 'selected-variant-inventory.json').read_text())
    meta = json.loads((args.gen / 'programs.json').read_text())
    report = {'schema': 'atlascc.dma_probe.npu_model', 'gen': str(args.gen), 'cases': {}}
    for case in meta['cases']:
        words = list(struct.unpack(f'<{case["words"]}I', (args.gen / f'{case["case"]}.bin').read_bytes()))
        assert words[-1] == ECALL
        image = words[:-1] + list(EPILOGUE)            # what atlas_host_load_raw writes to IMEM
        decoded = decode_binary(inventory, struct.pack(f'<{len(image)}I', *image))
        instructions = [model_instruction(row, inventory, isa) for row in decoded['instructions']]
        entry = {'image_words': len(image), 'decode': 'atlas-mlir RTL inventory; npu_model re-encodes every word',
                 'modes': sorted({row['mode_id'] for row in decoded['instructions']}),
                 'functional': functional(case, instructions, args.atlas_root)}
        if args.cycle_model:
            entry['cycle_model'] = cycle_model(instructions, args.max_cycles)
        report['cases'][case['case']] = entry
        print(case['case'], json.dumps({k: v for k, v in entry.items() if k != 'modes'}))
    report['status'] = 'PASS' if all(c['functional']['status'] == 'PASS' for c in report['cases'].values()) else 'FAIL'
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(report['status'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
