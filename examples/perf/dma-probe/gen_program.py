#!/usr/bin/env python3
"""Generate and verify the Atlas instruction streams of the TL100 DMA probe.

    gen_program.py --out GEN [--profile tl100|sims] [--atlas-bin DIR]     write the streams, verify them
    gen_program.py verify GEN [--atlas-bin DIR]                           re-verify a generated directory

Every case (probe_spec.cases(): d1, d3, d2, Mess) is written as Atlas machine IR (the atlas-mlir
dialect, one op per instruction word), checked with `atlas-opt --verify-atlas-machine-stream`, and encoded with
`atlas-emit`. Nothing is hand-encoded: the words come from atlas-mlir's encoder (lib/AtlasEncoding.cpp), and
`atlas-emit --program-json` records the decoded fields of every word.

Sweep cases are one loop: before it reuses channel c the stream waits for c (DMA.WAIT), so at most `slots`
commands are outstanding: 8 for reads, at most 7 when the stream stores (probe_spec.check_ring explains the RTL's
stale store prefetch). The DMA engine enqueues a command into the next slot of an 8-entry ring without a ready
handshake (atlas-npu DMA.scala `commandQueue`, `enqueueIdx`); probe_spec.check_ring proves on the executed trace
that no live slot is overwritten and no prefetched store beats outlive their command's slot. Mess cases are npu_model's
perf_dma_probe programs (scripts/gen_dma_probe_programs.py) instruction for instruction, except that the two
cycle counts are stored to VMEM with SW (the raw launch reserves DBG0/DBG1 for its completion marker).

Verification, for every case (also `verify`):
  - atlas-opt verifies the IR; atlas-emit's words, its JSON and the C header agree; one ECALL, at the end;
    the image plus the raw launch's 5-word epilogue fits IMEM;
  - the decoded words are executed (probe_spec.interpret) and their command trace equals the case's
    specification (probe_spec.ops): every transfer's direction, channel, DRAM and VMEM address and size;
  - the 8-slot command ring is never overwritten while live, no store is left to the RTL's stale prefetch, and
    every command is drained before ECALL (probe_spec.check_ring);
  - every transfer stays inside the DMA window and VMEM; positions' buffers do not overlap;
  - the run budget (UART characters, pessimistic cycles) is within the limits below.

Writes GEN/<case>.mlir, .program.json, .bin, GEN/dma_probe_programs.h (words, positions, case table),
GEN/programs.json (parameters, digests, predictions, budget) and GEN/verify.json.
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
sys.path.insert(0, str(HERE))
import probe_spec as spec  # noqa: E402

UART_CYCLES_PER_CHAR = 43_400          # 500 MHz / 115200 baud x 10 bits
UART_CHAR_LIMIT = 20_000
CYCLE_LIMIT = 1.2e9                    # expected run: data at the pessimistic rate + UART + boot
BOOT_CYCLES = 20e6
HOST_CYCLES_PER_CASE = 200_000         # load, marks, PMU readout, checks
FPGA_STOP_CYCLE = 1_750_000_000        # the guest starts no case after this rdcycle (max-cycles is 2e9)
FPGA_DEADLINE_CYCLE = 1_900_000_000    # and stops waiting for one here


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

    def nop(self):
        self.op('atlas.alu_imm', kind='addi', dst=0, src=0, immediate=0)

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


def sweep_stream(case):
    """x1 DRAM load pointer, x3 DRAM store pointer, x2 transfer size, x19 the pointer stride when it is not the
    size, x4 rounds left, x5+p the VMEM word address of round position p (at most 14 positions: a mixed round on
    7 channels). DMA VMEM operands are word addresses
    (ScalarCore dmaCmd.vmemAddr, AtlasCore `vmemLineAddr := vmemAddr(wordAddrBits-1, wordOffBits)`)."""
    s = Stream()
    s.op('atlas.dma_config', channel=0, base_reg=0)        # DMA base (DRAM address bits 63:32) = 0
    s.li(2, case['size'])
    step = 2
    if len(case['positions']) > 14:
        raise ValueError(f'{case["name"]}: more than 14 round positions')
    if case['stride'] != case['size']:
        s.li(19, case['stride'])
        step = 19
    if case['read_base']:
        s.li(1, case['read_base'])
    if case['write_base']:
        s.li(3, case['write_base'])
    for p, pos in enumerate(case['positions']):
        s.li(5 + p, pos['vmem'] // 4)
    s.li(4, case['rounds'])
    s.label('round')
    for p, pos in enumerate(case['positions']):
        dram = 1 if pos['dir'] == 'load' else 3
        s.op('atlas.dma_wait', channel=pos['channel'])     # the channel's previous command is done
        s.op('atlas.dma', direction=pos['dir'], channel=pos['channel'], reg=5 + p, dram=dram, size=2)
        s.op('atlas.alu_reg', kind='add', dst=dram, lhs=dram, rhs=step)
    s.op('atlas.alu_imm', kind='addi', dst=4, src=4, immediate=-1)
    s.branch('bne', 4, 0, 'round')
    s.nop()                                                 # branch delay slot
    for ch in range(spec.CHANNELS):
        s.op('atlas.dma_wait', channel=ch)                  # drain before the only ECALL (raw-launch contract)
    s.op('atlas.trap', kind='ecall')
    return s


def rt_stream(case):
    """d1: one 32 B transfer per iteration on channel 0, timed: x20/x21 cycle CSR before the command and after
    its DMA.WAIT, x22 their difference, stored with SW to VMEM at x9 (RT_VMEM, +4 per transfer). x1/x3 DRAM
    pointer, x2 size, x19 the stride when it is not the size, x5 the VMEM word address, x4 transfers left."""
    s = Stream()
    pos = case['positions'][0]
    dram = 1 if pos['dir'] == 'load' else 3
    s.op('atlas.dma_config', channel=0, base_reg=0)
    s.li(2, case['size'])
    step = 2
    if case['stride'] != case['size']:
        s.li(19, case['stride'])
        step = 19
    s.li(dram, pos['dram'])
    s.li(5, pos['vmem'] // 4)
    s.li(9, spec.RT_VMEM)
    s.li(4, case['rounds'])
    cycle = lambda dst: s.op('atlas.csr', kind='rrs', dst=dst, source=0, address=0xc00)  # noqa: E731
    s.label('round')
    cycle(20)                                               # before the command
    s.op('atlas.dma', direction=pos['dir'], channel=pos['channel'], reg=5, dram=dram, size=2)
    s.op('atlas.dma_wait', channel=pos['channel'])
    cycle(21)                                               # after its completion
    s.op('atlas.alu_reg', kind='add', dst=dram, lhs=dram, rhs=step)   # keeps the CSR read apart from its use
    s.op('atlas.alu_reg', kind='sub', dst=22, lhs=21, rhs=20)
    s.op('atlas.alu_imm', kind='addi', dst=4, src=4, immediate=-1)
    s.op('atlas.scalar_store', kind='sw', src=22, base=9, offset=0)
    s.op('atlas.alu_imm', kind='addi', dst=9, src=9, immediate=4)
    s.branch('bne', 4, 0, 'round')
    s.nop()                                                 # branch delay slot
    for ch in range(spec.CHANNELS):
        s.op('atlas.dma_wait', channel=ch)
    s.op('atlas.trap', kind='ecall')
    return s


def stream_of(case):
    return {'sweep': sweep_stream, 'mess': mess_stream, 'rt': rt_stream}[case['kind']](case)


def mess_stream(case):
    """npu_model scripts/gen_dma_probe_programs.py program(), same registers and order: x12 = 32, x13 = size,
    x8/x10 probe VMEM word/DRAM, x{ch}/x{23+ch} channel ch's VMEM word/DRAM, x20..x23 cycle reads. The probe's
    cycles (x22) and the traffic phase's (x23) go to VMEM RESULT_VMEM and +4 (x9 holds the address)."""
    s = Stream()
    probe, background = case['positions'][0], case['positions'][1:]
    s.op('atlas.dma_config', channel=0, base_reg=0)
    s.li(12, spec.BEAT)
    s.li(13, case['size'])
    s.li(8, probe['vmem'] // 4)
    s.li(10, probe['dram'])
    for pos in background:
        s.li(pos['channel'], pos['vmem'] // 4)
        s.li(23 + pos['channel'], pos['dram'])
    cycle = lambda dst: s.op('atlas.csr', kind='rrs', dst=dst, source=0, address=0xc00)  # noqa: E731
    cycle(20)                                               # traffic phase start
    s.nop()                                                 # keep CSR reads apart
    for rep in range(case['repeats']):
        for pos in background:
            ch = pos['channel']
            if pos['dir'] == 'load':
                s.op('atlas.dma', direction='load', channel=ch, reg=ch, dram=23 + ch, size=13)
            else:
                s.op('atlas.dma', direction='store', channel=ch, reg=ch, dram=23 + ch, size=13)
        if rep == 0:
            cycle(21)                                       # probe issue
            s.op('atlas.dma', direction=probe['dir'], channel=0, reg=8, dram=10, size=12)
            s.op('atlas.dma_wait', channel=0)
            cycle(22)                                       # probe done
            s.nop()
        for pos in background:
            s.op('atlas.dma_wait', channel=pos['channel'])
    cycle(23)                                               # traffic phase end
    s.op('atlas.alu_reg', kind='sub', dst=22, lhs=22, rhs=21)
    s.op('atlas.alu_reg', kind='sub', dst=23, lhs=23, rhs=20)
    s.li(9, spec.RESULT_VMEM)
    s.op('atlas.scalar_store', kind='sw', src=22, base=9, offset=0)
    s.op('atlas.scalar_store', kind='sw', src=23, base=9, offset=4)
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


def tools(atlas_bin):
    if atlas_bin is None:
        raise SystemExit('pass --atlas-bin or set ATLAS_OOT_BIN_DIR to the atlas-mlir build/bin with atlas-opt and atlas-emit')
    return Path(atlas_bin) / 'atlas-opt', Path(atlas_bin) / 'atlas-emit'


def encode(mlir, opt, emit):
    """atlas-opt verify, then atlas-emit words and program JSON (which must agree)."""
    run([opt, '--verify-atlas-machine-stream', str(mlir)])
    program = json.loads(run([emit, '--allow-untimed', '--program-json', str(mlir)]))
    words = [row['word_u32'] for row in program['instructions']]
    if words != [int(w, 16) for w in run([emit, '--allow-untimed', str(mlir)]).split()]:
        raise SystemExit(f'{mlir}: atlas-emit word and JSON outputs differ')
    return words, program


def check_case(case, words, rows):
    """Structural and functional checks of one case's words (see the module docstring)."""
    problems = []
    if words[-1] != 0x00000073 or 0x00000073 in words[:-1]:
        problems.append('the stream must end at its only ECALL (atlas_host_load_raw)')
    if len(words) + 5 > spec.IMEM_WORDS:
        problems.append(f'{len(words)} words + 5 epilogue words exceed IMEM ({spec.IMEM_WORDS} words)')
    for word in words[:-1]:
        if (word & 0x7f) == 0x73 and (word >> 20) in (0xc10, 0xc11) and (word >> 12) & 7:
            problems.append(f'word {word:08x} touches DBG0/DBG1, which the raw launch owns')
    result = spec.interpret(rows)
    problems += result['problems']
    trace = spec.named_trace(case, result['trace'])
    want = spec.ops(case)
    if trace != want:
        bad = next((i for i, (a, b) in enumerate(zip(trace, want)) if a != b), min(len(trace), len(want)))
        problems.append(f'command trace differs from the specification at op {bad} '
                        f'({trace[bad] if bad < len(trace) else None} vs {want[bad] if bad < len(want) else None})')
    problems += spec.check_ring(trace)
    for op in trace:
        if op[0] == 'dma':
            _, ch, direction, dram, vbyte, n = op
            if not (spec.WINDOW <= dram and dram + n <= spec.WINDOW + spec.WINDOW_BYTES):
                problems.append(f'DMA DRAM {dram:#x}+{n} outside the window')
            if not (0 < n <= spec.MAX_TRANSFER and n % spec.BEAT == 0 and vbyte + n <= spec.VMEM_BYTES):
                problems.append(f'DMA VMEM {vbyte:#x}+{n} or size outside the engine limits')
            if dram % spec.BEAT or vbyte % spec.BEAT:
                problems.append(f'DMA addresses {dram:#x}/{vbyte:#x} not beat aligned')
    spans = sorted((p['vmem'], p['vmem'] + p['size']) for p in case['positions'])
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        problems.append('position VMEM buffers overlap')
    if any(a <= spec.RESULT_VMEM < b for a, b in spans):
        problems.append('a VMEM buffer overlaps the result words')
    if case['kind'] == 'mess':
        if [a for a, _ in result['stores']] != [spec.RESULT_VMEM, spec.RESULT_VMEM + 4]:
            problems.append(f'Mess stream stores {result["stores"]}, expected the two result words')
    elif case['kind'] == 'rt':
        if [a for a, _ in result['stores']] != [spec.RT_VMEM + 4 * k for k in range(case['samples'])]:
            problems.append(f'd1 stream stores {len(result["stores"])} words, expected {case["samples"]} round trips')
        if any(a <= spec.RT_VMEM < b or spec.RT_VMEM <= a < spec.RT_VMEM + 4 * case['samples'] for a, b in spans):
            problems.append('a VMEM buffer overlaps the round-trip words')
    elif result['stores']:
        problems.append('a sweep stream stores to VMEM')
    moved = {d: sum(op[5] for op in trace if op[0] == 'dma' and op[2] == d) for d in ('load', 'store')}
    if (moved['load'], moved['store']) != (case['read_bytes'], case['write_bytes']):
        problems.append(f'stream moves {moved}, case requests {case["read_bytes"]}/{case["write_bytes"]}')
    return problems, result['executed']


def line_estimate(case, pmu=True):
    """Characters of the case's UART line with the counter magnitudes of the hub model at the pessimistic latency
    (the larger numbers of the two models; every field printed)."""
    pred = spec.simulate(case, 'hub', spec.PESSIMISTIC_LATENCY)
    window = int(pred['window_cycles'])
    nbytes = case['read_bytes'] + case['write_bytes']
    beats = nbytes // spec.BEAT
    fields = [('W', window), ('rb', case['read_bytes']), ('wb', case['write_bytes'])]
    if pmu:
        lat = int(pred['latency_mean'] * beats)
        fields += [('ti', beats), ('rc', case['read_bytes'] // spec.BEAT), ('wc', case['write_bytes'] // spec.BEAT),
                   ('ac', window), ('oc', window), ('rw', lat), ('bp', window), ('sat', 0), ('lim', 0),
                   ('rl', lat), ('wl', lat)]
        if case['kind'] == 'rt':
            fields += [('h', f'0,0,0,0,0,{case["samples"]},0,0'), ('lat', '1023.0')]
    if case['kind'] == 'mess':
        fields += [('pr', int(pred['probe_cycles'])), ('ph', int(pred['phase_cycles']))]
    if case['kind'] == 'rt':
        fields += [('rt', '1026.0'), ('sd', '100.0'), ('min', 1026), ('p50', 1026), ('max', 10260)]
    text = f'DP {case["index"]} {case["name"]}' + ''.join(f' {k}={v}' for k, v in fields) + ' ok\n'
    return len(text)


def budget(cases, build_line_chars=60):
    """The run's UART and cycle budget, with the arithmetic."""
    rows = []
    for case in cases:
        rows.append({'case': case['name'], 'bytes': case['read_bytes'] + case['write_bytes'],
                     'pessimistic_cycles': spec.pessimistic_cycles(case), 'uart_chars': line_estimate(case)})
    fixed_chars = build_line_chars + 60 + 15        # START line, COMPLETE line, ATLAS COMPLETE
    chars = fixed_chars + sum(r['uart_chars'] for r in rows)
    data = sum(r['pessimistic_cycles'] for r in rows if not r['case'].startswith('d1.'))
    d1 = sum(r['pessimistic_cycles'] for r in rows if r['case'].startswith('d1.'))
    uart = chars * UART_CYCLES_PER_CHAR
    host = HOST_CYCLES_PER_CASE * len(cases)
    total = data + d1 + uart + host + BOOT_CYCLES
    groups = {}
    for r in rows:
        g = groups.setdefault(r['case'].split('.')[0], {'cases': 0, 'bytes': 0, 'pessimistic_cycles': 0.0, 'uart_chars': 0})
        g['cases'] += 1
        g['bytes'] += r['bytes']
        g['pessimistic_cycles'] += r['pessimistic_cycles']
        g['uart_chars'] += r['uart_chars']
    return {'uart_chars': chars, 'uart_char_limit': UART_CHAR_LIMIT, 'uart_cycles_per_char': UART_CYCLES_PER_CHAR,
            'uart_cycles': uart, 'data_cycles': data, 'd1_cycles': d1, 'host_cycles': host, 'boot_cycles': BOOT_CYCLES,
            'total_cycles': total, 'cycle_limit': CYCLE_LIMIT, 'bytes': sum(r['bytes'] for r in rows),
            'pessimistic_rate': spec.PESSIMISTIC_RATE, 'pessimistic_latency': spec.PESSIMISTIC_LATENCY,
            'fpga_stop_cycle': FPGA_STOP_CYCLE, 'fpga_deadline_cycle': FPGA_DEADLINE_CYCLE,
            'arithmetic': (f'UART {chars} chars x {UART_CYCLES_PER_CHAR} = {uart / 1e6:.1f} M; data '
                           f'{data / 1e6:.1f} M; d1 {d1 / 1e6:.2f} M; host {host / 1e6:.1f} M; boot '
                           f'{BOOT_CYCLES / 1e6:.0f} M; total {total / 1e6:.1f} M of {CYCLE_LIMIT / 1e6:.0f} M'),
            'groups': groups, 'cases': rows}


def timeout(case):
    """Per-case wait: 4x the pessimistic estimate, at least 5 M cycles."""
    return int(max(5e6, 4 * spec.pessimistic_cycles(case)))


def header(cases, words):
    out = ['/* Generated by gen_program.py (TL100 DMA probe); do not edit. */',
           '#ifndef DMA_PROBE_PROGRAMS_H', '#define DMA_PROBE_PROGRAMS_H', '#include <stdint.h>', '',
           f'#define DMA_PROBE_CHANNELS {spec.CHANNELS}u', f'#define DMA_PROBE_BEAT_BYTES {spec.BEAT}u',
           f'#define DMA_PROBE_CASES {len(cases)}u', f'#define DMA_PROBE_RESULT_VMEM 0x{spec.RESULT_VMEM:x}u',
           f'#define DMA_PROBE_RESULT_SENTINEL 0x{spec.RESULT_SENTINEL:08x}u',
           f'#define DMA_PROBE_RT_VMEM 0x{spec.RT_VMEM:x}u',
           f'#define DMA_PROBE_RT_MAX {max([c.get("samples", 0) for c in cases] + [1])}u',
           f'#define DMA_PROBE_STOP_CYCLE UINT64_C({FPGA_STOP_CYCLE})',
           f'#define DMA_PROBE_DEADLINE_CYCLE UINT64_C({FPGA_DEADLINE_CYCLE})', '',
           'typedef struct {', '  uint8_t channel, is_load;', '  uint16_t size;            /* bytes per transfer */',
           '  uint32_t vmem;            /* VMEM byte offset of the buffer */',
           '  uint32_t step;            /* DRAM bytes between this position\'s transfers */',
           '  uint32_t count;           /* transfers on this position */',
           '  uint64_t dram;            /* DRAM address of its first transfer */', '} dma_probe_position;', '',
           'typedef struct {', '  const char *name;', '  unsigned kind;             /* 0 sweep, 1 Mess, 2 d1 (timed) */',
           '  unsigned samples;          /* d1: transfers the stream times */',
           '  unsigned histogram;        /* 1: print read latency buckets, 2: write */',
           '  const uint32_t *words;', '  unsigned word_count;', '  const dma_probe_position *positions;',
           '  unsigned position_count;', '  unsigned commands;', '  uint64_t read_bytes, write_bytes;',
           '  uint64_t read_lo, read_span, write_lo, write_span;   /* DRAM ranges for atlas_host buffers */',
           '  uint64_t timeout;          /* cycles */', '} dma_probe_case;', '']
    rows = []
    for case, w in zip(cases, words):
        i = case['index']
        out.append(c_array(f'dma_probe_w{i}', w))
        pos = ',\n  '.join(f'{{{p["channel"]}u, {int(p["dir"] == "load")}u, {p["size"]}u, 0x{p["vmem"]:x}u, '
                           f'{p["step"]}u, {p["count"]}u, UINT64_C(0x{p["dram"]:x})}}' for p in case['positions'])
        out.append(f'static const dma_probe_position dma_probe_p{i}[{len(case["positions"])}] = {{\n  {pos}\n}};\n')
        span = {}
        for d in ('load', 'store'):
            blocks = [(p['dram'], spec.last_block(p) + p['size']) for p in case['positions'] if p['dir'] == d]
            span[d] = (min(a for a, _ in blocks), max(b for _, b in blocks)) if blocks else (0, 0)
        hist = (1 if case['direction'] == 'read' else 2) if case['kind'] == 'rt' else 0
        commands = case['load_transfers'] + case['store_transfers']
        kind = {'sweep': 0, 'mess': 1, 'rt': 2}[case['kind']]
        rows.append(f'  {{"{case["name"]}", {kind}u, {case.get("samples", 0)}u, {hist}u, dma_probe_w{i}, {len(w)}u, '
                    f'dma_probe_p{i}, {len(case["positions"])}u, {commands}u, UINT64_C({case["read_bytes"]}), '
                    f'UINT64_C({case["write_bytes"]}), UINT64_C(0x{span["load"][0]:x}), '
                    f'UINT64_C({span["load"][1] - span["load"][0]}), UINT64_C(0x{span["store"][0]:x}), '
                    f'UINT64_C({span["store"][1] - span["store"][0]}), UINT64_C({timeout(case)})}},')
    out.append('static const dma_probe_case dma_probe_cases[DMA_PROBE_CASES] = {\n' + '\n'.join(rows) + '\n};\n')
    out.append('#endif')
    return '\n'.join(out) + '\n'


def describe(case):
    """The case-table row (parameters and the static predictions at the prior latencies)."""
    row = {k: case[k] for k in ('index', 'name', 'group', 'kind', 'direction', 'size', 'slots', 'stride',
                                'read_bytes', 'write_bytes', 'load_transfers', 'store_transfers')}
    if case['kind'] == 'mess':
        row.update({k: case[k] for k in ('rd', 'bg', 'probe', 'program', 'repeats', 'background_bytes')})
    row['link_cap_B_per_cycle'] = spec.cap(case)
    row['predicted'] = {}
    for latency in spec.PRIOR_LATENCIES:
        p = spec.predictions(case, latency)
        row['predicted'][str(latency)] = {m: {k: round(v, 6) for k, v in p[m].items()} for m in ('hub', 'link')}
    return row


def generate(args):
    opt, emit = tools(args.atlas_bin)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cases = spec.cases(args.profile)
    all_words, verify = [], {}
    for case in cases:
        text = stream_of(case).mlir(
            {'atlas.dma_probe': f'"{case["name"]}"'})
        mlir = out / f'{case["name"]}.mlir'
        mlir.write_text(text)
        words, program = encode(mlir, opt, emit)
        problems, executed = check_case(case, words, program['instructions'])
        if problems:
            raise SystemExit(f'{case["name"]}: ' + '; '.join(problems[:5]))
        (out / f'{case["name"]}.program.json').write_text(json.dumps(program, indent=1) + '\n')
        binary = struct.pack(f'<{len(words)}I', *words)
        (out / f'{case["name"]}.bin').write_bytes(binary)
        case.update(words=len(words), sha256=hashlib.sha256(binary).hexdigest(),
                    mlir_sha256=hashlib.sha256(text.encode()).hexdigest(), executed=executed,
                    dma_instructions=sum(r['operation'] == 'atlas.dma' for r in program['instructions']))
        all_words.append(words)
        verify[case['name']] = {'status': 'PASS', 'words': len(words), 'instructions_executed': executed}
    (out / 'dma_probe_programs.h').write_text(header(cases, all_words))
    tool = run([opt, '--version']).split('\n')
    plan = budget(cases)
    meta = {'schema': 'atlascc.dma_probe.programs', 'profile': args.profile, 'channels': spec.CHANNELS,
            'atlas_bin': str(args.atlas_bin), 'atlas_opt_version': ' '.join(x.strip() for x in tool if x.strip()),
            'command': ' '.join([os.path.basename(sys.argv[0])] + sys.argv[1:]),
            'link_cap_B_per_cycle': spec.LINK_CAP, 'link_cap_mixed_B_per_cycle': spec.LINK_CAP_MIXED,
            'hub_trackers': spec.TRACKERS, 'line_bytes': spec.LINE_BYTES, 'prior_latencies': spec.PRIOR_LATENCIES,
            'budget': plan,
            'cases': [dict(describe(c), positions=c['positions'], rounds=c.get('rounds'), words=c['words'],
                           sha256=c['sha256'], mlir_sha256=c['mlir_sha256'], timeout=timeout(c),
                           dma_instructions=c['dma_instructions']) for c in cases]}
    (out / 'programs.json').write_text(json.dumps(meta, indent=1) + '\n')
    status = check_budget(plan, args.profile)
    (out / 'verify.json').write_text(json.dumps({'schema': 'atlascc.dma_probe.verify', 'status': status['status'],
                                                 'budget': status, 'cases': verify}, indent=1) + '\n')
    for c in cases:
        print(f'{c["index"]:3} {c["name"]:13} {c["words"]:4} words  read {c["read_bytes"]:8} B  write '
              f'{c["write_bytes"]:8} B  {c["load_transfers"] + c["store_transfers"]:5} commands  {c["sha256"][:12]}')
    print(plan['arithmetic'])
    print(f'UART {plan["uart_chars"]} of {UART_CHAR_LIMIT} characters; verify {status["status"]}')
    return 0 if status['status'] == 'PASS' else 1


def check_budget(plan, profile):
    problems = []
    if profile in ('tl100', 'quick'):
        if plan['uart_chars'] > UART_CHAR_LIMIT:
            problems.append(f'UART {plan["uart_chars"]} > {UART_CHAR_LIMIT} characters')
        if plan['total_cycles'] > CYCLE_LIMIT:
            problems.append(f'{plan["total_cycles"]:.3g} cycles > {CYCLE_LIMIT:.3g}')
    return {'status': 'PASS' if not problems else 'FAIL', 'problems': problems, 'arithmetic': plan['arithmetic']}


def verify_dir(args):
    """Re-verify GEN: rebuild each case from the specification and check the files against it."""
    opt, emit = tools(args.atlas_bin)
    gen = args.gen
    meta = json.loads((gen / 'programs.json').read_text())
    cases = spec.cases(meta['profile'])
    header_text = (gen / 'dma_probe_programs.h').read_text()
    report, failed = {}, 0
    if [c['name'] for c in cases] != [c['name'] for c in meta['cases']]:
        raise SystemExit('programs.json does not list the specification\'s cases')
    all_words = []
    for case, recorded in zip(cases, meta['cases']):
        mlir = gen / f'{case["name"]}.mlir'
        problems = []
        expected = stream_of(case).mlir(
            {'atlas.dma_probe': f'"{case["name"]}"'})
        if mlir.read_text() != expected:
            problems.append('MLIR differs from the generator\'s output')
        words, program = encode(mlir, opt, emit)
        binary = (gen / f'{case["name"]}.bin').read_bytes()
        if struct.pack(f'<{len(words)}I', *words) != binary or hashlib.sha256(binary).hexdigest() != recorded['sha256']:
            problems.append('.bin or its digest differs from atlas-emit')
        if c_array(f'dma_probe_w{case["index"]}', words) not in header_text:
            problems.append('header words differ from atlas-emit')
        more, executed = check_case(case, words, program['instructions'])
        problems += more
        all_words.append(words)
        report[case['name']] = {'status': 'PASS' if not problems else 'FAIL', 'problems': problems,
                                'words': len(words), 'instructions_executed': executed}
        failed += bool(problems)
    if header(cases, all_words) != header_text:
        failed += 1
        report['header'] = {'status': 'FAIL', 'problems': ['dma_probe_programs.h differs from the specification']}
    plan = budget(cases)
    status = check_budget(plan, meta['profile'])
    failed += status['status'] != 'PASS'
    doc = {'schema': 'atlascc.dma_probe.verify', 'gen': str(gen), 'status': 'PASS' if not failed else 'FAIL',
           'budget': status, 'cases': report}
    (gen / 'verify.json').write_text(json.dumps(doc, indent=1) + '\n')
    for name, row in report.items():
        if row['status'] != 'PASS':
            print(name, row['problems'][:3])
    print(plan['arithmetic'])
    print(f'verify {doc["status"]}: {len(cases)} cases, UART {plan["uart_chars"]} characters')
    return 0 if not failed else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    default_bin = os.environ.get('ATLAS_OOT_BIN_DIR')
    if argv[:1] == ['verify']:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument('gen', type=Path)
        ap.add_argument('--atlas-bin', type=Path, default=default_bin)
        return verify_dir(ap.parse_args(argv[1:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--profile', choices=spec.PROFILES, default='tl100')
    ap.add_argument('--atlas-bin', type=Path, default=default_bin,
                    help='atlas-mlir build/bin with atlas-opt and atlas-emit (default $ATLAS_OOT_BIN_DIR)')
    return generate(ap.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
