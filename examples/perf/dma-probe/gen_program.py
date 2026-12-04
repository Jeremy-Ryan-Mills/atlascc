#!/usr/bin/env python3
"""Generate the Atlas instruction streams of the TL100 DMA bandwidth probe.

Each case is written as Atlas machine IR (the atlas-mlir dialect, one op per instruction word), checked with
`atlas-opt --verify-atlas-machine-stream`, and encoded with `atlas-emit`. Nothing is hand-encoded: the
words come from atlas-mlir's encoder (lib/AtlasEncoding.cpp), and `atlas-emit --program-json` records the
decoded fields of every word.

Cases (DRAM -> VMEM is a DMA load, VMEM -> DRAM a DMA store):

    read   every channel loads 4 KiB transfers from a contiguous DRAM sweep
    write  every channel stores 4 KiB transfers to a contiguous DRAM sweep
    mixed  even channels load and odd channels store, interleaved (half the bytes each way)

Every stream keeps all 8 channels busy. Before it reuses channel c it waits for c (DMA.WAIT), so at most
8 commands are outstanding, which is the DMA engine's command-slot count: the engine enqueues a command
into the next slot of an 8-entry ring without a ready handshake (atlas-npu DMA.scala `commandQueue`,
`enqueueIdx`), so a ninth outstanding command would overwrite a live slot. The engine then keeps up to 64
32-byte beats in flight (DmaParams.maxInFlight); one 4 KiB command alone is 128 beats.

    python3 gen_program.py --out OUT [--bytes-per-case 16777216] [--atlas-bin DIR]

The DMA and VMEM parameters (channels, beat, largest transfer, VMEM size and banks) are the tl100 platform facts,
read from the RTL by atlascc (`platforms --fetch`) or, without the sources, their recorded values.

Writes OUT/<case>.mlir, OUT/<case>.program.json, OUT/<case>.bin, OUT/dma_probe_programs.h (the words and
the case table the C harness includes) and OUT/programs.json (parameters and digests).
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'src'))
from atlascc.perf import platform as plat  # noqa: E402

_TL100 = plat.read('tl100')[0]
CHANNELS = plat.value(_TL100, 'dma.channels')
BEAT = plat.value(_TL100, 'dma.beat_bytes')
MAX_TRANSFER = plat.value(_TL100, 'dma.max_transfer_bytes')
VMEM_BYTES = plat.value(_TL100, 'vmem.bytes')
VMEM_BANK_BYTES = VMEM_BYTES // plat.value(_TL100, 'vmem.banks')   # block banked: 256 KiB per bank
LOAD_VMEM_BASE = 0                 # bank 0: load destinations
STORE_VMEM_BASE = VMEM_BANK_BYTES  # bank 1: store sources, so mixed loads and stores use different banks
REGIONS = {'read': 1, 'write': 2, 'mixed': 3}


class Stream:
    """A flat machine-IR op chain; `label`/`branch` resolve branch offsets in words."""

    def __init__(self):
        self.ops, self.labels, self.fixups = [], {}, []

    def op(self, name, **props):
        self.ops.append([name, props])

    def label(self, name):
        self.labels[name] = len(self.ops)

    def branch(self, kind, lhs, rhs, target):
        self.fixups.append((len(self.ops), target))
        self.op('atlas.branch', kind=kind, lhs=lhs, rhs=rhs, offset_bytes=None)

    def li(self, dst, value):
        """Load a 32-bit constant with LUI/ADDI (standard RV32 split)."""
        value &= 0xffffffff
        low = value & 0xfff
        low = low - 0x1000 if low >= 0x800 else low
        high = ((value - low) >> 12) & 0xfffff
        if high:
            self.op('atlas.upper', kind='lui', dst=dst, immediate=high)
            if low:
                self.op('atlas.alu_imm', kind='addi', dst=dst, src=dst, immediate=low)
        else:
            self.op('atlas.alu_imm', kind='addi', dst=dst, src=0, immediate=low)

    def mlir(self, attrs):
        for index, target in self.fixups:
            # atlas.branch: target word = branch word + offset_bytes / 2 (docs/dialect-reference.md; RTL
            # ScalarCore.scala `branch_target = s1_pc + (imm >> 1)` with word-indexed PCs).
            self.ops[index][1]['offset_bytes'] = 2 * (self.labels[target] - index)
        lines = ['module attributes {%s} {' % ', '.join(f'{k} = {v}' for k, v in attrs.items()),
                 '  %s0 = "atlas.start"() : () -> !atlas.state']
        for n, (name, props) in enumerate(self.ops, 1):
            fields = ', '.join(f'{k} = "{v}"' if isinstance(v, str) else f'{k} = {v} : i32'
                               for k, v in props.items())
            lines.append(f'  %s{n} = "{name}"(%s{n - 1}) <{{{fields}}}> : (!atlas.state) -> !atlas.state')
        lines.append('}')
        return '\n'.join(lines) + '\n'


def plan(case, bytes_per_case, transfer, read_base, write_base):
    """Channel roles, transfer counts and DRAM ranges of one case."""
    if case == 'read':
        roles = ['load'] * CHANNELS
        loads, stores = bytes_per_case // transfer, 0
    elif case == 'write':
        roles = ['store'] * CHANNELS
        loads, stores = 0, bytes_per_case // transfer
    else:
        roles = ['load', 'store'] * (CHANNELS // 2)
        loads = stores = bytes_per_case // 2 // transfer
    per_round = {r: roles.count(r) for r in ('load', 'store')}
    rounds = (loads or stores) // per_round['load' if loads else 'store']
    if (loads and loads != rounds * per_round['load']) or (stores and stores != rounds * per_round['store']):
        raise ValueError(f'{case}: {bytes_per_case} B is not a whole number of {CHANNELS}-channel rounds')
    vmem = [(LOAD_VMEM_BASE if role == 'load' else STORE_VMEM_BASE) + ch * transfer for ch, role in enumerate(roles)]
    return {'case': case, 'region': REGIONS[case], 'roles': roles, 'rounds': rounds, 'transfer_bytes': transfer,
            'load_transfers': loads, 'store_transfers': stores,
            'read_bytes': loads * transfer, 'write_bytes': stores * transfer,
            'read_base': read_base if loads else 0, 'write_base': write_base if stores else 0,
            'vmem_byte': vmem}


def stream(p):
    """x1 DRAM load pointer, x3 DRAM store pointer, x2 transfer size (also the pointer stride), x4 rounds left,
    x5+c the VMEM word address of channel c. DMA VMEM operands are word addresses (ScalarCore dmaCmd.vmemAddr,
    AtlasCore `vmemLineAddr := vmemAddr(wordAddrBits-1, wordOffBits)`)."""
    s = Stream()
    s.op('atlas.dma_config', channel=0, base_reg=0)        # DMA base (DRAM address bits 63:32) = 0
    s.li(2, p['transfer_bytes'])
    if p['read_base']:
        s.li(1, p['read_base'])
    if p['write_base']:
        s.li(3, p['write_base'])
    for ch in range(CHANNELS):
        s.li(5 + ch, p['vmem_byte'][ch] // 4)
    s.li(4, p['rounds'])
    s.label('round')
    for ch, role in enumerate(p['roles']):
        dram = 1 if role == 'load' else 3
        s.op('atlas.dma_wait', channel=ch)                  # channel's previous transfer done: its slot is free
        s.op('atlas.dma', direction=role, channel=ch, reg=5 + ch, dram=dram, size=2)
        s.op('atlas.alu_reg', kind='add', dst=dram, lhs=dram, rhs=2)
    s.op('atlas.alu_imm', kind='addi', dst=4, src=4, immediate=-1)
    s.branch('bne', 4, 0, 'round')
    s.op('atlas.alu_imm', kind='addi', dst=0, src=0, immediate=0)   # branch delay slot: NOP
    for ch in range(CHANNELS):
        s.op('atlas.dma_wait', channel=ch)                  # drain before the only ECALL (raw-launch contract)
    s.op('atlas.trap', kind='ecall')
    return s


def run(cmd, **kw):
    done = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if done.returncode:
        raise SystemExit(f'{" ".join(map(str, cmd))} failed:\n{done.stderr}')
    return done.stdout


def c_array(name, words):
    rows = [', '.join(f'0x{w:08x}u' for w in words[i:i + 6]) for i in range(0, len(words), 6)]
    return f'static const uint32_t {name}[{len(words)}] = {{\n  ' + ',\n  '.join(rows) + '\n};\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bytes-per-case', type=int, default=16 << 20, help='bytes moved per case (default 16 MiB)')
    ap.add_argument('--transfer-bytes', type=int, default=MAX_TRANSFER, help=f'bytes per DMA command (max {MAX_TRANSFER})')
    ap.add_argument('--read-base', type=lambda v: int(v, 0), default=0x90000000)
    ap.add_argument('--write-base', type=lambda v: int(v, 0), default=0xA0000000)
    ap.add_argument('--mixed-write-base', type=lambda v: int(v, 0), default=0xB0000000)
    ap.add_argument('--atlas-bin', type=Path, default=os.environ.get('ATLAS_OOT_BIN_DIR'),
                    help='atlas-mlir build/bin with atlas-opt and atlas-emit (default $ATLAS_OOT_BIN_DIR)')
    args = ap.parse_args(argv)
    if args.atlas_bin is None:
        raise SystemExit('pass --atlas-bin or set ATLAS_OOT_BIN_DIR to the atlas-mlir build/bin with atlas-opt and atlas-emit')
    t = args.transfer_bytes
    if not (BEAT <= t <= MAX_TRANSFER and t % BEAT == 0):
        raise SystemExit(f'--transfer-bytes must be a multiple of {BEAT} in [{BEAT}, {MAX_TRANSFER}] (DmaParams)')
    if STORE_VMEM_BASE + CHANNELS * t > VMEM_BYTES or CHANNELS * t > VMEM_BANK_BYTES:
        raise SystemExit('VMEM buffers do not fit')
    opt, emit = args.atlas_bin / 'atlas-opt', args.atlas_bin / 'atlas-emit'
    args.out.mkdir(parents=True, exist_ok=True)
    cases, header = [], []
    for case in ('read', 'write', 'mixed'):
        wbase = args.mixed_write_base if case == 'mixed' else args.write_base
        p = plan(case, args.bytes_per_case, t, args.read_base, wbase)
        for base, n in ((p['read_base'], p['read_bytes']), (p['write_base'], p['write_bytes'])):
            if n and base + n > 1 << 32:
                raise SystemExit(f'{case}: DRAM sweep crosses 4 GiB (the stream keeps the DMA base at 0)')
        text = stream(p).mlir({'atlas.dma_probe': f'"{case}"'})
        mlir = args.out / f'{case}.mlir'
        mlir.write_text(text)
        run([opt, '--verify-atlas-machine-stream', str(mlir)])
        program = json.loads(run([emit, '--allow-untimed', '--program-json', str(mlir)]))
        words = [row['word_u32'] for row in program['instructions']]
        if words != [int(w, 16) for w in run([emit, '--allow-untimed', str(mlir)]).split()]:
            raise SystemExit(f'{case}: atlas-emit word and JSON outputs differ')
        if words[-1] != 0x00000073 or 0x00000073 in words[:-1]:
            raise SystemExit(f'{case}: the stream must end at its only ECALL (atlas_host_load_raw)')
        (args.out / f'{case}.program.json').write_text(json.dumps(program, indent=1) + '\n')
        binary = struct.pack(f'<{len(words)}I', *words)
        (args.out / f'{case}.bin').write_bytes(binary)
        p.update(words=len(words), sha256=hashlib.sha256(binary).hexdigest(),
                 mlir_sha256=hashlib.sha256(text.encode()).hexdigest(),
                 dma_instructions=sum(r['operation'] == 'atlas.dma' for r in program['instructions']))
        cases.append(p)
        header.append(c_array(f'dma_probe_{case}_words', words))
    rows = []
    for p in cases:
        mask = sum(1 << ch for ch, r in enumerate(p['roles']) if r == 'load')
        vmem = ', '.join(f'0x{v:x}u' for v in p['vmem_byte'])
        rows.append(f'  {{"{p["case"]}", {p["region"]}u, dma_probe_{p["case"]}_words, {p["words"]}u, '
                    f'{p["load_transfers"]}u, {p["store_transfers"]}u, UINT64_C({p["read_bytes"]}), '
                    f'UINT64_C({p["write_bytes"]}), 0x{p["read_base"]:x}u, 0x{p["write_base"]:x}u, 0x{mask:02x}u, '
                    f'{{{vmem}}}}},')
    tool = run([opt, '--version']).split('\n')
    meta = {'schema': 'atlascc.dma_probe.programs', 'bytes_per_case': args.bytes_per_case, 'transfer_bytes': t,
            'channels': CHANNELS, 'atlas_bin': str(args.atlas_bin),
            'atlas_opt_version': ' '.join(x.strip() for x in tool if x.strip()),
            'command': ' '.join([os.path.relpath(sys.argv[0])] + sys.argv[1:]), 'cases': cases}
    (args.out / 'programs.json').write_text(json.dumps(meta, indent=1) + '\n')
    (args.out / 'dma_probe_programs.h').write_text(
        '/* Generated by atlascc/examples/perf/dma-probe/gen_program.py; do not edit. */\n'
        '#ifndef DMA_PROBE_PROGRAMS_H\n#define DMA_PROBE_PROGRAMS_H\n#include <stdint.h>\n\n'
        f'#define DMA_PROBE_CHANNELS {CHANNELS}u\n#define DMA_PROBE_BEAT_BYTES {BEAT}u\n#define DMA_PROBE_TRANSFER_BYTES {t}u\n'
        f'#define DMA_PROBE_BYTES_PER_CASE UINT64_C({args.bytes_per_case})\n#define DMA_PROBE_CASES 3u\n\n'
        + '\n'.join(header) +
        '\ntypedef struct {\n  const char *name;\n  unsigned region;\n  const uint32_t *words;\n  unsigned word_count;\n'
        '  unsigned load_transfers, store_transfers;\n  uint64_t read_bytes, write_bytes;\n'
        '  uint32_t read_base, write_base;\n  unsigned load_mask;           /* bit c: channel c loads */\n'
        '  uint32_t vmem_byte[DMA_PROBE_CHANNELS];  /* channel buffer, VMEM byte offset */\n} dma_probe_case;\n\n'
        'static const dma_probe_case dma_probe_cases[DMA_PROBE_CASES] = {\n' + '\n'.join(rows) + '\n};\n\n#endif\n')
    for p in cases:
        print(f'{p["case"]:5} region {p["region"]}: {p["words"]} words, {p["load_transfers"]} loads, '
              f'{p["store_transfers"]} stores of {t} B, read {p["read_bytes"]} B write {p["write_bytes"]} B, '
              f'sha256 {p["sha256"][:16]}')


if __name__ == '__main__':
    main()
