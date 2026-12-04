"""Execute the probe's Atlas streams on npu_model and check what they move.

Run with npu_model's interpreter (Python >= 3.14, torch) and the pinned checkout on PYTHONPATH:

    PYTHONPATH=NPU_MODEL_ROOT ATLASCC=... NPU_PYTHON check_npu_model.py GEN_DIR --atlas-root ATLAS_MLIR [--cycle-model] -o R.json

GEN_DIR is gen_program.py's --out. Each case's words are first given the epilogue atlas-mlir's raw launch
appends (runtime/atlas_host.c `load_raw_program`), so the model runs the image the guest writes to IMEM.
The words are decoded with atlas-mlir's RTL decoder inventory (tools/check_program_decode.py) and bound to
npu_model instruction objects that must re-encode to the same words (tools/model_instructions.py), then:

  functional   atlas-mlir's PhysicalFunctionalInterpreter (exactness/functional_runtime.py) over npu_model's
               instruction semantics: the stream must halt at its ECALL; every executed DMA transfer and DMA.WAIT
               is recorded, the transfers must equal the case specification (probe_spec.transfers: direction,
               DRAM and VMEM address, size, in order) and the 8-slot command ring must never be overwritten while
               live (probe_spec.check_ring); data checks mirror the guest's (probe.c) and extend them to every
               block a store position writes; guard bytes around each written range stay unchanged; Mess streams
               must write their two result words, d1 streams one round-trip word per transfer.
  cycle model  (--cycle-model) npu_model's tick model, as npu_performance.speed_of_light.execute runs it (the
               runner atlascc's npu_model_stats.py uses): it must halt with nothing outstanding and issue exactly
               the requested load and store beats; cycles and B/cycle are reported, for Mess cases the probe and
               phase cycles the stream stored to VMEM (probe > 0, probe < phase), for d1 the round trips. Simulated, on npu_model's
               DRAM curve (untethered VCS EE290SimConfig), not TL100.
"""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_spec as spec  # noqa: E402

EPILOGUE = (0x00000013, 0xc1102ff3, 0x00000013, 0xc10f9073, 0x00000013, 0x00000073)   # atlas_host.c
ECALL = 0x00000073


class Recorded:
    """An npu_model DMA instruction that logs itself as an ops-style trace entry as it executes."""

    def __init__(self, instruction, log):
        self.instruction, self.log = instruction, log

    def __getattr__(self, name):
        return getattr(self.instruction, name)

    def exec(self, state):
        i = self.instruction
        kind = type(i).__name__
        if kind == 'DMA_WAIT':
            self.log.append(('wait', int(i.ch)))
        else:
            load = kind == 'DMA_LOAD'
            dram_reg, vmem_reg = (i.rs1, i.rd) if load else (i.rd, i.rs1)
            self.log.append(('dma', int(i.ch), 'load' if load else 'store',
                             state.dma_dram_address(state.read_xrf(dram_reg)),
                             state.dma_vmem_byte_address(state.read_xrf(vmem_reg)), state.read_xrf(i.rs2)))
        i.exec(state)


def marks(case):
    """Initial DRAM and VMEM contents (probe.c prepare) and guards around every written DRAM range."""
    dram, vmem = {}, {}
    q = lambda v: struct.pack('<Q', v)  # noqa: E731
    blocks = []
    for k, p in enumerate(case['positions']):
        if p['dir'] == 'load':
            a = spec.last_block(p)
            dram[a], dram[a + p['size'] - 8] = q(spec.dram_sig(case['index'], k, 0)), q(spec.dram_sig(case['index'], k, 1))
        else:
            vmem[p['vmem']] = q(spec.vmem_sig(case['index'], k, 0))
            vmem[p['vmem'] + p['size'] - 8] = q(spec.vmem_sig(case['index'], k, 1))
            blocks += [(p['dram'] + r * p['step'], p['size']) for r in range(p['count'])]
    # a guard beat just before the first and just after every written block that no block covers
    starts = sorted(set(blocks))
    every = {(p['dram'] + r * p['step'], p['size']) for p in case['positions'] for r in range(p['count'])}
    inside = lambda g: any(w < g + spec.BEAT and g < w + n for w, n in every)  # noqa: E731  (no block overlap)
    candidates = ([starts[0][0] - spec.BEAT] if starts else []) + [w + n for w, n in starts]
    guards = sorted({g for g in candidates if g >= spec.WINDOW and not inside(g) and g not in dram})
    guard = bytes([0xa5]) * spec.BEAT
    for g in guards:
        dram[g] = guard
    if case['kind'] == 'mess':
        vmem[spec.RESULT_VMEM] = struct.pack('<II', spec.RESULT_SENTINEL, spec.RESULT_SENTINEL)
    if case['kind'] == 'rt':
        vmem[spec.RT_VMEM] = struct.pack(f'<{case["samples"]}I', *[spec.RESULT_SENTINEL] * case['samples'])
    return dram, vmem, guards, guard


def functional(case, instructions, atlas_root):
    sys.path.insert(0, str(atlas_root / 'python' / 'atlas_mlir' / 'exactness'))
    from functional_runtime import PhysicalFunctionalInterpreter
    from npu_model.functional import FunctionalConfig
    from npu_model.functional.program import FunctionalInstruction, FunctionalProgram

    log, problems = [], []
    program = FunctionalProgram([FunctionalInstruction(pc, Recorded(i, log) if type(i).__name__ in
                                                       ('DMA_LOAD', 'DMA_STORE', 'DMA_WAIT') else i, pc + 1,
                                                       f'{i.to_bytecode():08x}')
                                 for pc, i in enumerate(instructions)])
    dram, vmem, guards, guard = marks(case)
    start = time.time()
    result = PhysicalFunctionalInterpreter(FunctionalConfig(numerics='rtl')).run(
        program, max_instructions=20 * len(instructions) * (case.get('rounds') or 1) + 10_000, dram=dram, vmem=vmem)
    state = result.state
    if not state.halted or result.halt_reason != 'ecall':
        problems.append(f'halt {result.halt_reason!r}')
    if result.final_pc != len(instructions):
        problems.append(f'final pc {result.final_pc} != {len(instructions)}')
    seen = [op[2:] for op in log if op[0] == 'dma']
    want = spec.transfers(case)
    if seen != want:
        bad = next((t for t, (s, w) in enumerate(zip(seen, want)) if s != w), min(len(seen), len(want)))
        problems.append(f'{len(seen)} transfers (want {len(want)}), first difference at {bad}')
    ring = spec.check_ring(log)
    problems += ring[:3]
    read = lambda a, n: bytes(state.read_dram(a, n).numpy().tobytes())  # noqa: E731
    vread = lambda b, n: bytes(state.read_vmem(b, 0, n).numpy().tobytes())  # noqa: E731
    q = lambda raw: struct.unpack('<Q', raw)[0]  # noqa: E731
    for k, p in enumerate(case['positions']):
        sigs = (spec.dram_sig(case['index'], k, 0), spec.dram_sig(case['index'], k, 1)) if p['dir'] == 'load' else \
               (spec.vmem_sig(case['index'], k, 0), spec.vmem_sig(case['index'], k, 1))
        if p['dir'] == 'load':
            if (q(vread(p['vmem'], 8)), q(vread(p['vmem'] + p['size'] - 8, 8))) != sigs:
                problems.append(f'load position {k}: buffer does not hold its last block')
        else:
            for r in range(p['count']):
                a = p['dram'] + r * p['step']
                if (q(read(a, 8)), q(read(a + p['size'] - 8, 8))) != sigs:
                    problems.append(f'store position {k} block {r}: not its buffer')
                    break
    if any(read(g, spec.BEAT) != guard for g in guards):
        problems.append('a store wrote outside its blocks')
    result_words = None
    if case['kind'] == 'mess':
        result_words = list(struct.unpack('<II', vread(spec.RESULT_VMEM, 8)))
        if spec.RESULT_SENTINEL in result_words:
            problems.append(f'result words not written: {result_words}')
    if case['kind'] == 'rt':
        words = struct.unpack(f'<{case["samples"]}I', vread(spec.RT_VMEM, 4 * case['samples']))
        result_words = len(words) - list(words).count(spec.RESULT_SENTINEL)
        if result_words != case['samples']:
            problems.append(f'{result_words} of {case["samples"]} round-trip words written')
    moved = {d: sum(op[5] for op in log if op[0] == 'dma' and op[2] == d) for d in ('load', 'store')}
    if moved['load'] != case['read_bytes'] or moved['store'] != case['write_bytes']:
        problems.append(f'bytes moved {moved} != requested')
    return {'status': 'PASS' if not problems else 'FAIL', 'problems': problems,
            'instructions_executed': result.instructions_executed, 'halt_reason': result.halt_reason,
            'dma_transfers': len(seen), 'dma_waits': sum(op[0] == 'wait' for op in log), 'ring_problems': len(ring),
            'read_bytes': moved['load'], 'write_bytes': moved['store'], 'result_words': result_words,
            'seconds': round(time.time() - start, 2)}


def cycle_model(case, instructions, max_cycles):
    """speed_of_light.execute, unrolled so the final VMEM can be read before the simulation closes."""
    import npu_model.hardware  # noqa: F401  (hardware before programs: npu_model import order)
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import DmaExecutionUnit
    from npu_model.logging import LoggerConfig
    from npu_model.simulation import Simulation
    from npu_model.software.program import InstantiableProgram
    from npu_performance import speed_of_light as sol

    config = DefaultHardwareConfig()
    start = time.time()
    sim = Simulation(config, LoggerConfig(filename=os.devnull), InstantiableProgram(list(instructions)), verbose=False)
    core = sim.core
    engine = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
    beats = {'load': 0, 'store': 0}
    tick = core.tick

    def observed_tick():
        tick()
        beat = engine.last_cycle.a
        if beat is not None:
            beats['store' if beat[2] else 'load'] += 1

    core.tick = observed_tick
    problems = []
    try:
        sim.run(max_cycles=max_cycles)
        if not core.is_finished():
            problems.append(f'did not finish within {max_cycles} cycles')
        busy = [unit.name for unit in core.exus if unit.has_in_flight]
        if busy:
            problems.append('halted with outstanding work in ' + ', '.join(busy))
        cycles = sim.cycle_count
        words = trips = None
        if case['kind'] == 'mess':
            words = list(struct.unpack('<II', bytes(core.arch_state.read_vmem(spec.RESULT_VMEM, 0, 8).numpy().tobytes())))
        if case['kind'] == 'rt':
            n = case['samples']
            trips = list(struct.unpack(f'<{n}I', bytes(core.arch_state.read_vmem(spec.RT_VMEM, 0, 4 * n).numpy().tobytes())))
        model = sol.describe_memory(config)
    finally:
        sim.close()
    read, write = spec.BEAT * beats['load'], spec.BEAT * beats['store']
    if (read, write) != (case['read_bytes'], case['write_bytes']):
        problems.append(f'beats {beats} != requested bytes')
    out = {'evidence': 'simulated', 'model': 'npu_model DefaultHardwareConfig, ' + model,
           'cycles': cycles, 'read_bytes': read, 'write_bytes': write,
           'B_per_cycle': round((read + write) / cycles, 6), 'seconds': round(time.time() - start, 2)}
    if words is not None:
        out['probe_cycles'], out['phase_cycles'] = words
        if not 0 < words[0] < words[1]:
            problems.append(f'Mess result words {words}: want 0 < probe < phase')
    if trips is not None:
        out['round_trip'] = {'mean': round(sum(trips) / len(trips), 1), 'min': min(trips), 'max': max(trips)}
        if not all(0 < v < spec.RESULT_SENTINEL for v in trips):
            problems.append('round-trip words not all written')
    out['status'] = 'PASS' if not problems else 'FAIL'
    out['problems'] = problems
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gen', type=Path)
    ap.add_argument('--atlas-root', type=Path, default=Path(os.environ['ATLAS_MLIR']) if os.environ.get('ATLAS_MLIR') else None,
                    required=not os.environ.get('ATLAS_MLIR'))
    ap.add_argument('--cycle-model', action='store_true')
    ap.add_argument('--only', nargs='*', help='case names (default: all)')
    ap.add_argument('--max-cycles', type=int, default=200_000_000)
    ap.add_argument('-o', dest='out', type=Path)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.atlas_root))
    from npu_model.configs import isa_definition as isa
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((args.atlas_root / 'docs' / 'selected-variant-inventory.json').read_text())
    meta = json.loads((args.gen / 'programs.json').read_text())
    cases = spec.cases(meta['profile'])
    report = {'schema': 'atlascc.dma_probe.npu_model', 'gen': str(args.gen), 'profile': meta['profile'], 'cases': {}}
    for case, recorded in zip(cases, meta['cases']):
        if args.only and case['name'] not in args.only:
            continue
        binary = (args.gen / f'{case["name"]}.bin').read_bytes()
        words = list(struct.unpack(f'<{len(binary) // 4}I', binary))
        assert words[-1] == ECALL and recorded['name'] == case['name']
        image = words[:-1] + list(EPILOGUE)            # what atlas_host_load_raw writes to IMEM
        decoded = decode_binary(inventory, struct.pack(f'<{len(image)}I', *image))
        instructions = [model_instruction(row, inventory, isa) for row in decoded['instructions']]
        entry = {'image_words': len(image), 'decode': 'atlas-mlir RTL inventory; npu_model re-encodes every word',
                 'modes': sorted({row['mode_id'] for row in decoded['instructions']}),
                 'functional': functional(case, instructions, args.atlas_root)}
        if args.cycle_model:
            entry['cycle_model'] = cycle_model(case, instructions, args.max_cycles)
        report['cases'][case['name']] = entry
        brief = {k: v for k, v in entry['functional'].items() if k in ('status', 'problems', 'dma_transfers', 'seconds')}
        if args.cycle_model:
            brief['cycle'] = {k: entry['cycle_model'].get(k) for k in ('status', 'cycles', 'B_per_cycle', 'probe_cycles',
                                                                     'phase_cycles', 'round_trip')}
        print(case['name'], json.dumps(brief), flush=True)
    statuses = [c['functional']['status'] for c in report['cases'].values()]
    if args.cycle_model:
        statuses += [c['cycle_model']['status'] for c in report['cases'].values()]
    report['status'] = 'PASS' if statuses and all(s == 'PASS' for s in statuses) else 'FAIL'
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + '\n')
    print(report['status'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
