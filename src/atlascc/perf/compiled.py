"""Compiled-program analysis: executed work, DMA traffic, launches and per-dispatch intensity of a compiled Atlas
program, read from the program itself.

One tile program (`analyze_program`: `compiled/oot/tile-N/compiled/` with `program.bin`, `compile.json`, `abi.json`,
`machine.mlir`, or its `program.bin` or `compile.json`):

- `program.bin` is decoded word by word with the ISA tables of the design it was compiled for: each mode's mask, match
  and operand fields, first match in priority order (Merlin `contracts.isa.decode`). The tables come from a design
  directory (`merlin.contracts.load_design`) or an exported ISA view (JSON or JSON.gz). Their digest, sha256 of the
  canonical JSON `{"target", "isa"}`, must equal `compile.json` `device_image.isa_sha256`. Without ISA tables the
  program is read from `machine.mlir` alone, and the result says so.
- The scalar registers are followed through the program: LUI and the RV32I ALU instructions are evaluated; any other
  write to a scalar register (the ISA's `register_operands`) makes it unknown. `DMA_LOAD_ANY` / `DMA_STORE_ANY` take
  their size from the low 13 bits of the size register (RTL `DmaParams.transferSizeBits = log2(max transfer) + 1`) and
  move `dma.beat_bytes * floor(size / dma.beat_bytes)` bytes: what the PMU counts as `dma.{read,write}.bytes_completed`.
  Straight-line programs only: a branch, a jump or a transfer of unknown size is refused. Execution ends at the first
  ECALL or EBREAK, which halts the core without retiring (`ScalarCore.scala`).
- Checks: the image's sha256, word count and decoded instruction counts equal `compile.json`; `machine.mlir` decodes to
  the same mnemonics and transfers, each equal to its `atlas.virtual_tile_contract` entry; the loads cover `abi.json`'s
  inputs and the stores its outputs.

A deployment (`analyze_deployment`, a Merlin `compiled/` directory): `deployment.json` records each accelerator call's
launches but not which tile program each launch runs. The generated dispatch source (`application/handoff/`) launches
`atlas_tile_<t>` inside counted `for` loops with literal bounds in every `atlas_phase_<call>`, and `tile_image_<t>`
names the image by sha256. Launch counts are the loop trip-count products (any other control flow is refused) and
must equal `launches_per_invocation` call by call. Totals are launches x per-launch counts. `analyze_elf` checks that
a linked ELF embeds exactly the deployment's tile programs.

Output (schema `atlas.perf.binary`): executed matmuls and MACs per MXU, VPU and XLU instructions by class, DMA transfers
and bytes, the PMU counters this predicts (`compare()` lines them up with a run), a census (`atlas.perf.census`,
evidence `counted`) and the traffic model `program` (`Q_program`). VPU instructions are classed as `VectorFSM.scala`
issues them (`VPU_OPS`): one-slot element-wise ops, binary ops and reductions are element ops of `vpu.tile_elements`
BF16 elements each (`V_executed.1`, `V_executed.2`, `V_executed.r`); moves, conversions and immediates are not.

Census (`graph_census`): the PMU has no MAC counter, so model and executed MACs per MXU come from a static census.
Atlas custom-op nodes of a graph run on Atlas and every other matmul-class node on the host; a graph without Atlas ops
is assumed to run every matmul-class node on Atlas (evidence `estimated`). `Q_per_dispatch` is the traffic the
placement implies: every Atlas dispatch reads its inputs and writes its output once. `merge_census` takes the executed
work from the
compiled program and what only the graph knows (W_model_atlas, W_model_host, element-op placement) from the graph.

Dispatches (`dispatches`, schema `atlas.perf.dispatches`): FLOP and bytes of every device call (one Atlas op, run as
launches of tile programs) and host node, identical dispatches grouped, under named byte models (`DEFINITIONS`):
`compulsory` (first touch, adds up to Q_compulsory), `per_dispatch` (Q_per_dispatch), `once`, `expected` (the tiling
closed form, `expected_bytes`), `expected_padded` and `program` (decoded DMA,
                                                                 Q_program); loads per operand role (from each tile's
`atlas.virtual_cfg_contract`) against the expected loads. Totals are ratios of sums, never means of intensities.
"""

import gzip
import hashlib
import itertools
import json
import os
import re
import struct
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from math import prod
from pathlib import Path

from . import platform as plat
from . import traffic as traf

SCHEMA = 'atlas.perf.binary'
CENSUS_SCHEMA = 'atlas.perf.census'
DISPATCH_SCHEMA = 'atlas.perf.dispatches'
EVIDENCE = 'static analysis of the compiled program'
CONTROL = frozenset({'BEQ', 'BNE', 'BLT', 'BGE', 'BLTU', 'BGEU', 'JAL', 'JALR'})
STOP = frozenset({'ECALL', 'EBREAK'})
DMA = {'DMA_LOAD_ANY': 'read', 'DMA_STORE_ANY': 'write'}
ALU_IMM = frozenset({'ADDI', 'SLTI', 'SLTIU', 'XORI', 'ORI', 'ANDI', 'SLLI', 'SRLI', 'SRAI'})
ALU_REG = frozenset({'ADD', 'SUB', 'SLL', 'SLT', 'SLTU', 'XOR', 'SRL', 'SRA', 'OR', 'AND'})
COUNTERS = ('dma.read.bytes_completed', 'dma.write.bytes_completed', 'dma.read.transactions_completed',
            'dma.write.transactions_completed', 'dma.beats_completed', 'dma.beats_issued',
            'dma.read.transactions_issued', 'dma.write.transactions_issued', 'dma.commands', 'mxu0.commands',
            'mxu1.commands', 'vpu.commands', 'xlu.commands', 'core.instructions_retired', 'lsu.vload_commands',
            'lsu.vstore_commands', 'lsu.vload_lines_issued', 'lsu.vload_rows_written', 'lsu.vstore_lines_written',
            'lsu.vstore_rows_read', 'lsu.vload_active_cycles', 'lsu.vstore_active_cycles', 'xlu.active_cycles',
            'xlu.mreg_write_rows', 'mreg.read_rows', 'mreg.write_rows', 'vmem.read_lines', 'vmem.write_lines')
"""Counts the static analysis predicts exactly for a straight-line program; the mreg and vmem ones are sums of the
per-bank counters (`SUMS`)."""
TIMING_COUNTERS = ('mxu0.compute_cycles', 'mxu1.compute_cycles', 'mxu0.data_cycles', 'mxu1.data_cycles')
"""Busy counters predicted for commands that do not overlap: an isolated matmul keeps computeBusy high L cycles (94 on
MXU0, 34 on MXU1) and a push or pop holds dataBusy 32. The scalar core has no scoreboard, so overlap depends on the
compiler's DELAYs (TL100's MXU1 tiles never overlap; pmu_check overlaps a push and a pop on MXU0). Each prediction
carries the range overlap allows."""
SUMS = {'mreg.read_rows': ('mreg', 'read_cycles'), 'mreg.write_rows': ('mreg', 'write_cycles'),
        'vmem.read_lines': ('vmem', 'read_cycles'), 'vmem.write_lines': ('vmem', 'write_cycles')}
VPU_OPS = {
    # mnemonic: (class, timing key, issue slots, shared-logic group, MREG rows read, MREG rows written), from
    # VectorFSM.scala and the lane boxes. Two-slot ops hold both slots; a one-slot op pairs with the other slot's op
    # unless they share a group (an ungrouped op shares only with itself). Timing keys resolve through `_hardware`.
    **{m: ('binary', 'elementwise', 2, None, 128, 64) for m in ('VADD_BF16', 'VSUB_BF16', 'VMUL_BF16', 'VMIN_BF16',
                                                                 'VMAX_BF16')},
    'VREDSUM_ROW_BF16': ('reduction', 'row_sum', 2, None, 64, 64),
    'VREDMAX_ROW_BF16': ('reduction', 'row_maxmin', 2, None, 64, 64),
    'VREDMIN_ROW_BF16': ('reduction', 'row_maxmin', 2, None, 64, 64),
    **{m: ('one_slot', 'elementwise', 1, m, 64, 64) for m in ('VRECIP_BF16', 'VSQRT', 'VLOG2', 'VTANH', 'VRELU')},
    'VEXP': ('one_slot', 'elementwise', 1, 'exp', 64, 64), 'VEXP2': ('one_slot', 'elementwise', 1, 'exp', 64, 64),
    'VSIN': ('one_slot', 'elementwise', 1, 'sincos', 64, 64), 'VCOS': ('one_slot', 'elementwise', 1, 'sincos', 64, 64),
    'VSQUARE_BF16': ('one_slot', 'elementwise', 1, 'squarecube', 64, 64),
    'VCUBE_BF16': ('one_slot', 'elementwise', 1, 'squarecube', 64, 64),
    'VREDSUM_BF16': ('reduction', 'col', 1, 'csum', 128, 64), 'VREDMAX_BF16': ('reduction', 'col', 1, 'cmax', 128, 64),
    'VREDMIN_BF16': ('reduction', 'col', 1, 'cmin', 128, 64),
    'VMOV': ('move', 'elementwise', 1, 'VMOV', 64, 64),
    'VFP8PACK': ('move', 'elementwise', 1, 'VFP8PACK', 64, 32),
    'VFP8UNPACK': ('move', 'fp8unpack', 1, 'VFP8UNPACK', 32, 64),
    'VLI_ALL': ('move', 'vli_pair', 1, 'vli', 0, 64), 'VLI_ROW': ('move', 'vli_pair', 1, 'vli', 0, 64),
    'VLI_COL': ('move', 'vli_single', 1, 'vli', 0, 32), 'VLI_ONE': ('move', 'vli_single', 1, 'vli', 0, 32),
}
VPU_CLASSES = ('one_slot', 'binary', 'reduction', 'move')
VPU_SYMBOL = {'one_slot': 'V_executed.1', 'binary': 'V_executed.2', 'reduction': 'V_executed.r'}
XLU_OPS = ('VTRPOSE_XLU',)
GRAPH_VPU_CLASS = {'unary': '1', 'transcendental': '1', 'binary': '2', 'reduction': 'r'}
FORMAT_BYTES = {'E4M3': 1, 'E5M2': 1, 'FP8': 1, 'INT8': 1, 'BF16': 2, 'FP16': 2, 'FP32': 4}
DTYPE_BYTES = {'uint8': 1, 'int8': 1, 'float8_e4m3fn': 1, 'float8_e5m2': 1, 'bfloat16': 2, 'float16': 2,
               'int16': 2, 'float32': 4, 'int32': 4, 'int64': 8, 'float64': 8}


class Refused(ValueError):
    """The program's counts cannot be derived statically (control flow, unknown transfer size)."""


def _ceil(a, b):
    return -(-int(a) // int(b))


def _div(a, b):
    return a / b if a is not None and b else None


def _json_file(path):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def _hardware(platform):
    """The platform quantities the analysis uses, from its facts."""
    p = plat.load(platform) if isinstance(platform, str) else platform
    d = plat.derived(p)
    v = lambda key, default=None: plat.value(p, key, default)
    beat, largest, rows = plat.value(p, 'dma.beat_bytes'), plat.value(p, 'dma.max_transfer_bytes'), v('mreg.rows')
    fmt = lambda key, default: FORMAT_BYTES.get(str(v(key, default)).upper(), FORMAT_BYTES[default])
    return {'id': p['id'], 'beat': beat, 'max_transfer': largest, 'size_bits': (largest - 1).bit_length() + 1,
            'tile_macs': d['mxu.tile_macs']['value'], 'vpu_elements': d['vpu.tile_elements']['value'],
            'vpu_peaks': {'one_slot': d['vpu.peak_ops_per_cycle']['value'],
                          'binary': d['vpu.peak_binary_ops_per_cycle']['value'],
                          'reduction': d['vpu.peak_reduction_ops_per_cycle']['value']},
            'rows': rows, 'tile_cycles': v('mxu.tile_cycles'), 'lsu_busy': v('lsu.busy_cycles'),
            'xlu_busy': v('xlu.busy_cycles'),
            'mxu_busy': {'mxu0': v('mxu.matmul_busy_cycles_mxu0'), 'mxu1': v('mxu.matmul_busy_cycles_mxu1')},
            'vpu_cycles': {'elementwise': v('vpu.tile_op_cycles'), 'row_sum': v('vpu.row_reduction_cycles'),
                           'row_maxmin': v('vpu.row_maxmin_cycles'), 'col': v('vpu.col_reduction_cycles'),
                           'fp8unpack': v('vpu.fp8unpack_cycles'), 'vli_pair': 2 * rows, 'vli_single': rows},
            'tile': (v('mxu.accum_rows', 32), v('mxu.rows', 32), v('mxu.cols', 32)),
            'formats': (v('mxu.input_format', 'E4M3'), v('mxu.accum_format', 'BF16')),
            'a_bytes': fmt('mxu.input_format', 'E4M3'), 'c_bytes': fmt('mxu.accum_format', 'BF16')}


# ISA tables and decoding ---------------------------------------------------------------------------------------------

def isa_view(source):
    """The ISA view {target, isa} of a design directory (needs Merlin's `merlin.contracts` importable) or of an
    exported view (`.json` or `.json.gz`, written as `json.dumps(isa_view(design))`)."""
    path = Path(source)
    if path.is_dir():
        try:
            from merlin.contracts import load_design
        except ImportError as error:
            raise ValueError(f'{path}: reading a design directory needs Merlin (merlin.contracts) on PYTHONPATH; '
                             f'or pass an exported ISA view JSON') from error
        design = load_design(path)
        return {'target': design.name, 'isa': design.isa}
    data = path.read_bytes()
    view = json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)
    if not isinstance(view, dict) or set(view) != {'target', 'isa'} or 'instructions' not in view['isa']:
        raise ValueError(f'{path}: not an ISA view (expected {{"target", "isa": {{"instructions", ...}}}})')
    return view


def isa_digest(view):
    """sha256 of the canonical JSON of the view: Merlin's `isa_digest`, recorded as compile.json `isa_sha256`."""
    return hashlib.sha256(json.dumps(view, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=8)
def _view(source):
    view = isa_view(source)
    return view, isa_digest(view)


def _isa(record, folder, isa):
    """(view, source, digest) for a program, or (None, why, None). An explicit `isa` must match the program's recorded
    digest; the defaults ($MERLIN_OOT_DESIGN, then the design Merlin copied beside the tile) are tried in order and
    skipped when they do not match."""
    want = (record or {}).get('device_image', {}).get('isa_sha256')
    if isa is not None:
        view, digest = _view(str(Path(isa).resolve()))
        if want and digest != want:
            raise ValueError(f'{isa}: isa_sha256 {digest} differs from the program\'s {want}')
        return view, str(isa), digest
    candidates = [os.environ.get('MERLIN_OOT_DESIGN')]
    if record and record.get('design_sha256'):
        candidates.append(folder.parent / 'lowered' / 'designs' / record['design_sha256'])
    tried = []
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            view, digest = _view(str(Path(candidate).resolve()))
        except ValueError as error:
            tried.append(str(error))
            continue
        if want is None or digest == want:
            return view, str(candidate), digest
        tried.append(f'{candidate}: isa_sha256 {digest[:12]} is not the program\'s {want[:12]}')
    return None, '; '.join(tried) or ('no ISA tables found (pass --isa DESIGN_DIR or an ISA view .json/.json.gz, or '
                                      'set MERLIN_OOT_DESIGN)'), None


def _writes(mode):
    return tuple(r['field'] for r in mode.get('register_operands', ())
                 if r['register_file'] == 'scalar_register' and r['access'] in ('write', 'read_write'))


def decode(binary, view):
    """[(mnemonic, fields)] for every word of `binary`; signed single-field immediates are sign-extended."""
    if len(binary) % 4:
        raise ValueError('program binary has a partial instruction word')
    modes = view['isa']['instructions']
    signed = {}
    for m in modes:
        widths = {f['name']: f['width'] for f in m.get('operands', ())}
        signed[m['id']] = {d['fields'][0]: widths[d['fields'][0]] for d in m.get('operand_domains', ())
                           if d.get('signed') and len(d.get('fields', ())) == 1 and d['fields'][0] in widths}
    out = []
    for index, (word,) in enumerate(struct.iter_unpack('<I', binary)):
        mode = next((m for m in modes if word & m['mask'] == m['match']), None)
        if mode is None:
            raise ValueError(f'word {index} ({word:08x}): no instruction of the ISA matches')
        fields = {f['name']: (word >> f['offset']) & ((1 << f['width']) - 1) for f in mode.get('operands', ())}
        for name, width in signed[mode['id']].items():
            if fields[name] >> (width - 1):
                fields[name] -= 1 << width
        out.append((mode['id'], fields))
    return out


# Machine IR: one attribute reader for the ops, the tile contract and the cfg and source-memory contracts.

_IR_OP = re.compile(r'^\s*%\d+ = "atlas\.(\w+)"\([^)]*\)\s*(?:<\{(.*?)\}>)?\s*(?:\{(.*)\})?\s*:\s*\(', re.M)
_FIELD = re.compile(r'([\w.]+) = (array<\w+(?::\s*([-\d,\s]*))?>|"(?:[^"\\]|\\.)*"|-?\d+|true|false)')
_PUSH = {'weight_fp8': 'W', 'acc_fp8': 'AFP8', 'acc_bf16': 'ABF16'}


def _attrs(text):
    out = {}
    for key, value, array in _FIELD.findall(text or ''):
        if value.startswith('array'):
            out[key] = [int(x) for x in array.split(',')] if array.strip() else []
        elif value.startswith('"'):
            out[key] = value[1:-1]
        else:
            out[key] = value == 'true' if value in ('true', 'false') else int(value)
    return out


def _close(text, start, opening, closing):
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == opening) - (text[i] == closing)
        if depth == 0:
            return i
    raise ValueError(f'unbalanced {opening}{closing}')


def _attribute(text, name):
    """The first `{...}` or `[...]` value of an attribute `name = ...` in MLIR text, or None."""
    m = re.search(rf'(?<![\w.]){re.escape(name)} = ([\[{{])', text)
    if m is None:
        return None
    i = m.start(1)
    return text[i:_close(text, i, text[i], {'{': '}', '[': ']'}[text[i]]) + 1]


def _records(text, key):
    """The flat records `{a = 1 : i32, b = "x", c = array<i32: 1, 2>}` of the list attribute `key` in `text`."""
    return [_attrs(m) for m in re.findall(r'\{([^{}]*)\}', _attribute(text, key) or '')]


def _ir_instruction(op, a):
    """(mnemonic, fields) of one machine-IR op in the ISA's operand names, or (None, {}) when it has no mapping here
    (the cross-check then skips that word)."""
    if op == 'alu_imm':
        name = a['kind'].upper()
        return name, {'rd': a['dst'], 'rs1': a['src'],
                      ('shift' if name in ('SLLI', 'SRLI', 'SRAI') else 'immediate'): a['immediate']}
    if op == 'alu_reg':
        return a['kind'].upper(), {'rd': a['dst'], 'rs1': a['lhs'], 'rs2': a['rhs']}
    if op == 'upper':
        return a['kind'].upper(), {'rd': a['dst'], 'upper_immediate': a['immediate'] & 0xfffff}
    if op == 'dma':
        return ('DMA_LOAD_ANY' if a['direction'] == 'load' else 'DMA_STORE_ANY'), {
            'channel': a['channel'], 'host_address_register': a['dram'], 'local_address_register': a['reg'],
            'size_register': a['size']}
    if op == 'dma_config':
        return 'DMA_CONFIG_ANY', {'channel': a['channel'], 'host_base_register': a['base_reg']}
    if op == 'dma_wait':
        return 'DMA_WAIT_ANY', {'channel': a['channel']}
    if op == 'mxu_push' and a.get('kind') in _PUSH:
        return f'VMATPUSH_{_PUSH[a["kind"]]}_MXU{a["unit"]}', {}
    if op == 'mxu_matmul':
        return f'VMATMUL{"_ACC" if a.get("accumulate") else ""}_MXU{a["unit"]}', {}
    if op == 'mxu_pop':
        return f'VMATPOP_{a["format"].upper()}_MXU{a["unit"]}', {}
    if op == 'csr':
        return 'CS' + a['kind'].upper(), {'rd': a['dst']}
    if op in ('trap', 'branch', 'jump'):
        return a['kind'].upper(), {'rd': a['dst']} if 'dst' in a else {}
    if op in ('vload', 'vstore', 'delay'):
        return op.upper(), {}
    return None, {'rd': a['dst']} if op == 'scalar_load' else {}


def machine_ir(text):
    """The machine IR as [(mnemonic, fields, tile contract entry or None)], one per emitted word, and the
    `atlas.virtual_tile_contract` entries by id."""
    contract = {a['id']: a for a in _records(text, 'atlas.virtual_tile_contract') if 'id' in a}
    out = []
    for op, props, discardable in _IR_OP.findall(text):
        if op != 'start':
            name, fields = _ir_instruction(op, _attrs(props))
            command = _attrs(discardable).get('atlas.virtual_tile_command')
            out.append((name, fields, contract.get(command) if command is not None else None))
    return out, contract


# Execution -----------------------------------------------------------------------------------------------------------

def _alu(name, a, b, mask, xlen):
    if a is None or b is None:
        return None
    signed = lambda v: v - (1 << xlen) if v >> (xlen - 1) else v
    b &= mask
    ops = {'ADD': lambda: a + b, 'SUB': lambda: a - b, 'XOR': lambda: a ^ b, 'OR': lambda: a | b, 'AND': lambda: a & b,
           'SLL': lambda: a << (b & (xlen - 1)), 'SRL': lambda: a >> (b & (xlen - 1)),
           'SRA': lambda: signed(a) >> (b & (xlen - 1)), 'SLT': lambda: int(signed(a) < signed(b)),
           'SLTU': lambda: int(a < b)}
    return ops[name]() & mask


def execute(program, writes, xlen=32, beat=32, size_bits=13):
    """Run a decoded straight-line program symbolically. `program` is [(mnemonic, fields)]; `writes(mnemonic)` names
    the scalar-register fields an instruction writes. Returns {instructions, executed, retired, transfers, mxu,
    trailing_words}; raises `Refused` on control flow, a missing terminator or a statically unknown transfer size."""
    mask = (1 << xlen) - 1
    regs = [0] + [None] * 31
    base = 0
    counts, mxu, transfers = Counter(), {}, []

    def put(register, value):
        if register:
            regs[register] = None if value is None else value & mask

    for index, (name, f) in enumerate(program):
        counts[name] += 1
        if name in STOP:
            return {'instructions': dict(sorted(counts.items())), 'executed': index + 1, 'retired': index,
                    'transfers': transfers, 'mxu': mxu, 'trailing_words': len(program) - index - 1}
        if name in CONTROL:
            raise Refused(f'word {index}: {name}: the program has control flow; its transfer and matmul counts '
                          f'depend on trip counts this static analysis does not derive')
        if name == 'LUI':
            put(f['rd'], f['upper_immediate'] << 12)
        elif name in ALU_IMM:
            a = regs[f['rs1']]
            if name in ('SLLI', 'SRLI', 'SRAI'):
                put(f['rd'], _alu(name[:3], a, f['shift'], mask, xlen))
            elif name == 'SLTIU':
                put(f['rd'], _alu('SLTU', a, f['immediate'] & mask, mask, xlen))
            else:
                put(f['rd'], _alu(name[:-1], a, f['immediate'], mask, xlen))
        elif name in ALU_REG:
            put(f['rd'], _alu(name, regs[f['rs1']], regs[f['rs2']], mask, xlen))
        elif name == 'DMA_CONFIG_ANY':
            base = regs[f['host_base_register']]
        elif name in DMA:
            size = regs[f['size_register']]
            if size is None:
                raise Refused(f'word {index}: {name}: the size register x{f["size_register"]} is not statically known')
            size &= (1 << size_bits) - 1
            host, local = regs[f['host_address_register']], regs[f['local_address_register']]
            transfers.append({'word': index, 'direction': DMA[name], 'channel': f['channel'], 'size': size,
                              'bytes': size // beat * beat, 'host_address': None if host is None or base is None
                              else (base << 32) | host, 'local_address': local})
        else:
            for field in writes(name):
                put(f.get(field), None)
        unit = name.rsplit('_', 1)[-1]
        if name.startswith('VMAT') and unit.startswith('MXU'):
            u = mxu.setdefault(unit.lower(), {'matmuls': 0, 'pushes': 0, 'pops': 0})
            u[{'VMATMUL': 'matmuls', 'VMATPUS': 'pushes', 'VMATPOP': 'pops'}[name[:7]]] += 1
    raise Refused('the program has no terminating ECALL or EBREAK')


# One program ---------------------------------------------------------------------------------------------------------

def _folder(path):
    path = Path(path)
    if path.is_file():
        return path.parent, path if path.name != 'compile.json' else path.parent / 'program.bin'
    for folder in (path, path / 'compiled'):
        if (folder / 'program.bin').is_file():
            return folder, folder / 'program.bin'
    raise ValueError(f'{path}: no program.bin (pass a tile compiled/ directory, its program.bin or compile.json)')


def _same_transfers(a, b):
    keys = ('direction', 'channel', 'size', 'bytes', 'host_address', 'local_address')
    return [{k: t[k] for k in keys} for t in a] == [{k: t[k] for k in keys} for t in b]


def analyze_program(path, isa=None, platform='tl100'):
    """Static analysis of one tile program: per-launch executed matmuls per MXU, DMA transfers and bytes, the PMU
    counters one launch predicts, and the checks against compile.json, machine.mlir and abi.json."""
    folder, image = _folder(path)
    record = _json_file(folder / 'compile.json')
    abi = _json_file(folder / 'abi.json')
    machine = folder / 'machine.mlir'
    hw = _hardware(platform)
    binary = image.read_bytes()
    view, isa_source, digest = _isa(record, folder, isa)
    checks, problems = {}, []
    ir = machine_ir(machine.read_text()) if machine.is_file() else None
    modes = {m['id']: m for m in view['isa']['instructions']} if view else {}
    writes = (lambda name: _writes(modes[name]) if name in modes else ('rd',))
    xlen = view['isa'].get('xlen', 32) if view else 32
    run = lambda program: execute(program, writes, xlen, hw['beat'], hw['size_bits'])
    if view is not None:
        program, source = decode(binary, view), 'program.bin'
    elif ir is not None:
        program = [(name or 'UNMAPPED', fields) for name, fields, _ in ir[0]]
        source = 'machine.mlir (no ISA tables: ' + isa_source + ')'
    else:
        raise ValueError(f'{folder}: cannot decode program.bin ({isa_source}) and there is no machine.mlir')
    result = run(program)
    image_info = (record or {}).get('device_image', {})
    sha = hashlib.sha256(binary).hexdigest()
    checks['program.bin'] = (f'decoded with the ISA tables of {isa_source}' + (
        ', isa_sha256 verified' if digest == image_info.get('isa_sha256') else
        ', no isa_sha256 recorded to verify against') if view is not None else
        f'not decoded ({isa_source}); counts read from machine.mlir')
    if record is not None:
        bad = [k for k, ok in (('sha256', image_info.get('sha256') == sha),
                               ('word_count', image_info.get('word_count') == len(binary) // 4)) if not ok]
        decoded = dict(sorted(Counter(n for n, _ in program).items()))
        if 'UNMAPPED' not in decoded and image_info.get('instruction_counts') != decoded:
            bad.append('instruction_counts')
        checks['compile.json'] = 'pass' if not bad else 'FAIL: ' + ', '.join(bad) + ' differ from the image'
    if ir is not None:
        names = [n for n, _, _ in ir[0]]
        why, matched = [], []
        if len(names) != len(binary) // 4:
            why.append(f'{len(names)} IR ops for {len(binary) // 4} words')
        elif view is not None:
            first = next((i for i, (a, (b, _)) in enumerate(zip(names, program)) if a is not None and a != b), None)
            if first is not None:
                why.append(f'word {first}: IR {names[first]}, binary {program[first][0]}')
            elif not _same_transfers(run([(n or 'UNMAPPED', f) for n, f, _ in ir[0]])['transfers'],
                                     result['transfers']):
                why.append('the transfers the IR implies differ from the binary\'s')
            else:
                matched.append('mnemonics and transfers')
        contract = [(t, c) for t, c in zip(result['transfers'], [c for n, _, c in ir[0] if n in DMA]) if c]
        wrong = [t['word'] for t, c in contract if c.get('bytes') != t['bytes']
                 or c.get('kind') != {'read': 'dma_load', 'write': 'dma_store'}[t['direction']]]
        if wrong:
            why.append(f'atlas.virtual_tile_contract bytes differ at words {wrong[:5]}')
        elif contract:
            matched.append(f'{len(contract)} transfers equal to atlas.virtual_tile_contract')
        checks['machine.mlir'] = 'FAIL: ' + '; '.join(why) if why else 'pass: ' + ', '.join(matched or ['op count'])
    if abi is not None:
        ports = {d: {p['address']: p['bytes'] for p in abi.get(key, ())} for d, key in (('read', 'inputs'),
                                                                                       ('write', 'outputs'))}
        moved = {d: Counter() for d in ports}
        outside = []
        for t in result['transfers']:
            port = next((a for a, n in ports[t['direction']].items()
                         if t['host_address'] is not None and a <= t['host_address'] < a + n), None)
            if port is None:
                outside.append(t['word'])
            else:
                moved[t['direction']][port] += t['bytes']
        why = [f'transfers at words {outside[:5]} are outside the ABI ports'] if outside else []
        why += [f'{d}: port {a:#x} has {n} B, the program moves {moved[d][a]} B' for d in ports
                for a, n in ports[d].items() if moved[d][a] != n]
        checks['abi.json'] = 'pass: every ABI port is moved exactly once' if not why else 'differs: ' + '; '.join(why[:4])
    for t in result['transfers']:
        if t['size'] > hw['max_transfer'] or t['size'] % hw['beat']:
            problems.append(f'word {t["word"]}: transfer size {t["size"]} is not a multiple of {hw["beat"]} B up to '
                            f'{hw["max_transfer"]} B')
    if result['trailing_words']:
        problems.append(f'{result["trailing_words"]} words after the terminating '
                        f'{program[result["executed"] - 1][0]} never run')
    problems += [f'{k}: {v}' for k, v in checks.items() if v.startswith('FAIL')]
    out = _summary(result, hw)
    if view is None and result['instructions'].get('UNMAPPED'):
        # machine-IR ops without a mnemonic mapping here (VPU, XLU, scalar memory): their counts are unknown, not 0
        out['vpu'] = None
        for k in ('vpu.commands', 'xlu.commands', 'xlu.active_cycles', 'xlu.mreg_write_rows', 'mreg.read_rows',
                  'mreg.write_rows'):
            out['counters'].pop(k)
        for k in ('xlu_commands', 'vpu_paired_cycles', 'vpu_serial_cycles', 'unit_commands'):
            out['issue'].pop(k)
    out.update({
        'schema': SCHEMA, 'evidence': EVIDENCE, 'input': 'program', 'platform': hw['id'],
        'program': {'path': str(image), 'sha256': sha, 'words': len(binary) // 4,
                    'design_sha256': (record or {}).get('design_sha256'), 'isa_sha256': image_info.get('isa_sha256')},
        'isa': {'source': isa_source if view is not None else None, 'digest': digest,
                'verified': view is not None and digest == image_info.get('isa_sha256')},
        'decoded_from': source, 'instructions': result['instructions'], 'transfers': result['transfers'],
        'checks': checks, 'problems': problems, 'check': 'pass' if not problems else 'FAIL',
    })
    return _attach(out, launches=1, basis=f'{EVIDENCE}: one launch of {image.name} (decoded from {source})',
                   extra={**_partial_sums({'program': (folder, out['dma'])}, {'program': 1}),
                          'launch_profile': [_launch_profile(out, 1, hw['tile_macs'])]})


def _launch_profile(program, launches, tile_macs):
    """What one launch of a tile program issues, for the per-launch speed of light (`metrics._dispatch_cycles`): MACs
    and commands by port kind per MXU (`MXU_PORTS`), VPU paired cycles, LSU and XLU commands, retired instructions, DMA
    bytes, commands and waits."""
    issue, kinds = program['issue'], program['issue'].get('mxu_kinds') or {}
    profile = {'launches': launches, 'vpu': issue.get('vpu_paired_cycles'), 'vload': issue['vload_commands'],
               'vstore': issue['vstore_commands'], 'xlu': issue.get('xlu_commands'),
               'instructions': issue['instructions_retired'], 'read': program['dma']['read']['bytes'],
               'write': program['dma']['write']['bytes'],
               'dma_reads': program['dma']['read']['transfers'], 'dma_writes': program['dma']['write']['transfers'],
               'dma_commands': program['dma']['read']['transfers'] + program['dma']['write']['transfers'],
               'dma_waits': program['instructions'].get('DMA_WAIT_ANY', 0)}
    for u in ('mxu0', 'mxu1'):
        k = kinds.get(u, {})
        profile[u] = program['mxu'][u]['matmuls'] * tile_macs
        profile[f'{u}_ports'] = {'compute': program['mxu'][u]['matmuls'], 'weight': k.get('push_w', 0),
                                 'push_fp8': k.get('push_afp8', 0), 'push_bf16': k.get('push_abf16', 0),
                                 'pop_fp8': k.get('pop_fp8', 0), 'pop_bf16': k.get('pop_bf16', 0)}
    return profile


MXU_PORTS = {'compute': ((0,),), 'push_bf16': ((0, 1),), 'weight': ((1,), (0,)), 'push_fp8': ((1,), (0,)),
             'pop_fp8': ((2,),), 'pop_bf16': ((2, 3),)}
"""Sequencer ports each MXU command kind can take, in order of preference (read ports 0 and 1, write ports 2 and 3);
each holds them for mxu.tile_cycles. Weight pushes and accumulator pushes each write through one path, one at a time.
As npu_model b97b2f5 npu_model/hardware/mxu.py PORT_CHOICES and _push_path, which follow the RTL sequencers."""


def mxu_port_cycles(kinds, hold):
    """The fewest cycles one MXU needs for its commands {kind: count} (`MXU_PORTS`): over every set of ports, the port
    cycles its commands must hold there spread over the set, and each push path's pushes one at a time. A copy of npu_model
    b97b2f5 npu_performance/speed_of_light.py mxu_cycles."""
    ports = sorted({port for choices in MXU_PORTS.values() for choice in choices for port in choice})
    cycles = 0
    for size in range(1, len(ports) + 1):
        for group in itertools.combinations(ports, size):
            held = sum(count * min(len(set(c) & set(group)) for c in MXU_PORTS[kind]) for kind, count in kinds.items())
            cycles = max(cycles, -(-held * hold // size))
    weight = kinds.get('weight', 0)
    accumulator = kinds.get('push_fp8', 0) + kinds.get('push_bf16', 0)
    return max(cycles, weight * hold, accumulator * hold)


def _partial_sums(programs, launches):
    """{'Q_partial_sums': bytes} of K-split partial sums: each seed a launch reads (`tile_roles`) was written by an earlier
    launch, so the partial sums move twice the seed bytes; {} when a program's operand roles are unavailable."""
    total = 0
    for name, (folder, dma) in programs.items():
        roles = tile_roles(folder, dma)['roles']
        if roles is None:
            return {}
        total += 2 * launches[name] * roles['seed']
    return {'Q_partial_sums': total}


def vpu_summary(instructions, elements):
    """{class: {instructions, elements}} for the VPU classes and `transpose` (XLU). `elements` are model-style element
    ops: `vpu.tile_elements` per one-slot, binary or reduction instruction, none for moves and transposes."""
    out = {c: {'instructions': 0, 'elements': 0} for c in VPU_CLASSES}
    for op, (cls, *_) in VPU_OPS.items():
        n = instructions.get(op, 0)
        out[cls]['instructions'] += n
        out[cls]['elements'] += 0 if cls == 'move' else n * elements
    out['transpose'] = {'instructions': sum(instructions.get(m, 0) for m in XLU_OPS), 'elements': 0}
    return out


def vpu_timing(instructions, hw):
    """VPU time of a program's ops from VPU_OPS and the RTL op cycles: `serial` = every op in turn; `paired` = two-slot
    ops in turn plus the one-slot ops on two slots, never two of one shared-logic group at once (max of half their time
    and the busiest group's time, as npu_model b97b2f5 npu_performance/speed_of_light.py vpu_cycles): the speed of light
    of the executed VPU work. Also the MREG rows the VPU reads and writes."""
    double = single = reads = writes = 0
    groups = Counter()
    for op, (_, timing, slots, group, r, w) in VPU_OPS.items():
        n = instructions.get(op, 0)
        cycles = n * hw['vpu_cycles'][timing] if n else 0
        if slots == 2:
            double += cycles
        else:
            single += cycles
            groups[group] += cycles
        reads, writes = reads + n * r, writes + n * w
    return {'serial': double + single, 'paired': double + max(-(-single // 2), max(groups.values(), default=0)),
            'mreg_reads': reads, 'mreg_writes': writes}


def _summary(result, hw):
    """Per-launch executed work, DMA and predicted PMU counters of a program."""
    dma = {d: {'transfers': sum(t['direction'] == d for t in result['transfers']),
               'bytes': sum(t['bytes'] for t in result['transfers'] if t['direction'] == d)} for d in ('read', 'write')}
    mxu = {u: dict(result['mxu'].get(u, {'matmuls': 0, 'pushes': 0, 'pops': 0})) for u in ('mxu0', 'mxu1')}
    ins = result['instructions']
    vpu = vpu_summary(ins, hw['vpu_elements'])
    rows, beat = hw['rows'], hw['beat']
    loads, stores, transposes = ins.get('VLOAD', 0), ins.get('VSTORE', 0), sum(ins.get(m, 0) for m in XLU_OPS)
    reads, writes = dma['read']['bytes'] // beat, dma['write']['bytes'] // beat
    kinds = {u: {k: ins.get(f'VMAT{op}_{u.upper()}', 0) for k, op in (
        ('push_w', 'PUSH_W'), ('push_afp8', 'PUSH_AFP8'), ('push_abf16', 'PUSH_ABF16'), ('pop_fp8', 'POP_FP8'),
        ('pop_bf16', 'POP_BF16'))} for u in mxu}
    timing = vpu_timing(ins, hw)
    counters = {'dma.read.bytes_completed': dma['read']['bytes'], 'dma.write.bytes_completed': dma['write']['bytes'],
                'dma.read.transactions_completed': reads, 'dma.write.transactions_completed': writes,
                'dma.beats_completed': reads + writes, 'dma.beats_issued': reads + writes,
                'dma.read.transactions_issued': reads, 'dma.write.transactions_issued': writes,
                'dma.commands': dma['read']['transfers'] + dma['write']['transfers'],
                'mxu0.commands': sum(mxu['mxu0'].values()), 'mxu1.commands': sum(mxu['mxu1'].values()),
                'vpu.commands': sum(vpu[c]['instructions'] for c in VPU_CLASSES),
                'xlu.commands': vpu['transpose']['instructions'], 'core.instructions_retired': result['retired'],
                'lsu.vload_commands': loads, 'lsu.vstore_commands': stores,
                'lsu.vload_lines_issued': rows * loads, 'lsu.vload_rows_written': rows * loads,
                'lsu.vstore_lines_written': rows * stores, 'lsu.vstore_rows_read': rows * stores,
                'lsu.vload_active_cycles': hw['lsu_busy'] * loads, 'lsu.vstore_active_cycles': hw['lsu_busy'] * stores,
                'xlu.active_cycles': hw['xlu_busy'] * transposes, 'xlu.mreg_write_rows': rows * transposes,
                'vmem.read_lines': writes + rows * loads, 'vmem.write_lines': reads + rows * stores}
    # MREG rows: a weight or FP8 accumulator push reads one register (32 rows), a BF16 accumulator push two, a matmul
    # its 32 activation rows; an FP8 pop writes one register, a BF16 pop two; VLOAD writes one, VSTORE reads one; each
    # VPU op and transpose as in VPU_OPS (MregFile bank counters, checked on every TL100 run and pmu_check).
    counters['mreg.read_rows'] = rows * stores + rows * transposes + timing['mreg_reads'] + sum(
        rows * (k['push_w'] + k['push_afp8'] + mxu[u]['matmuls']) + 2 * rows * k['push_abf16'] for u,
        k in kinds.items())
    counters['mreg.write_rows'] = rows * loads + rows * transposes + timing['mreg_writes'] + sum(
        rows * k['pop_fp8'] + 2 * rows * k['pop_bf16'] for k in kinds.values())
    for u in mxu:
        counters[f'{u}.compute_cycles'] = hw['mxu_busy'][u] * mxu[u]['matmuls']
        counters[f'{u}.data_cycles'] = hw['tile_cycles'] * (mxu[u]['pushes'] + mxu[u]['pops'])
    issue = {'vload_commands': loads, 'vstore_commands': stores, 'xlu_commands': transposes,
             'instructions_retired': result['retired'], 'vpu_paired_cycles': timing['paired'],
             'vpu_serial_cycles': timing['serial'], 'mxu_kinds': kinds,
             'unit_commands': sum(counters[k] for k in ('mxu0.commands', 'mxu1.commands', 'vpu.commands',
                                                        'xlu.commands',
                                                        'lsu.vload_commands', 'lsu.vstore_commands', 'dma.commands'))}
    return {'mxu': mxu, 'vpu': vpu, 'dma': dma, 'counters': counters, 'tile_macs': hw['tile_macs'],
            'vpu_peaks': hw['vpu_peaks'], 'issue': issue, 'tile_cycles': hw['tile_cycles']}


def _attach(out, launches, basis, extra=None):
    """Add the census, the `program` traffic model and OI_program_executed built from the `mxu` and `dma` totals."""
    executed = {u: out['mxu'][u]['matmuls'] * out['tile_macs'] for u in ('mxu0', 'mxu1')}
    w = sum(executed.values())
    q_read, q_write = out['dma']['read']['bytes'], out['dma']['write']['bytes']
    q = q_read + q_write
    vpu = {VPU_SYMBOL[c]: out['vpu'][c]['elements'] for c in VPU_SYMBOL} if out.get('vpu') else {}
    out['census'] = {'schema': CENSUS_SCHEMA, 'evidence': 'counted', 'basis': basis, 'W_executed': w,
                     'W_executed.mxu0': executed['mxu0'], 'W_executed.mxu1': executed['mxu1'],
                     'mxus_used': [u for u in ('mxu0', 'mxu1') if executed[u]], **vpu, 'launches_recorded': launches,
                     'program': {k: v for k, v in (out.get('issue') or {}).items() if k != 'mxu_kinds'},
                     **(extra or {})}
    peaks = out['vpu_peaks']
    out['vpu_peak_cycles'] = sum(out['vpu'][c]['elements'] / peaks[c] for c in VPU_SYMBOL) if out.get('vpu') else None
    out['traffic'] = {'program': {
        'bytes': q, 'read_bytes': q_read, 'write_bytes': q_write, 'kind': 'counted', 'evidence': EVIDENCE,
        'definition': 'DMA bytes the compiled program moves: every DMA_LOAD_ANY and DMA_STORE_ANY of every launch, '
                      'sized from the program\'s own registers'}}
    out['intensity'] = {'program_executed': {'flop_per_byte': _div(2 * w, q), 'mac_per_byte': _div(w, q),
                                             'kind': 'counted',
                                     'formula': '2 * W_executed / Q_program'}}
    return out


# A deployment --------------------------------------------------------------------------------------------------------

_FUNCTION = re.compile(r'^int (atlas_phase_(\d+))\s*\(void \*context[^)]*\)\s*\{', re.M)
_IMAGE = re.compile(r'^#define tile_image_(\d+) atlas_image_([0-9a-f]{64})\s*$', re.M)
_SCAN = re.compile(r'\b(for|if|else|while|do|switch)\b|[{};]|\batlas_tile_(\d+)\s*\(')
_SPACE = re.compile(r'\s*')
_FOR = re.compile(r'^\s*size_t\s+(\w+)\s*=\s*(\d+)[uU]?\s*;\s*(\w+)\s*<\s*(\d+)[uU]?\s*;\s*'
                  r'(?:\+\+\s*(\w+)|(\w+)\s*\+\+|(\w+)\s*\+=\s*(\d+)[uU]?)\s*$')


def _strip(source):
    return re.sub(r'/\*.*?\*/|//[^\n]*|"(?:[^"\\\n]|\\.)*"', lambda m: ' ' * len(m.group(0)) if m.group(0)[0] != '"'
                  else '""', source, flags=re.S)


def _trips(header):
    """Trip count of `size_t v = A; v < B; v += C` (or ++v, v++) with literal bounds, else None."""
    m = _FOR.match(header)
    if not m:
        return None
    var, start, cond, stop = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    step = int(m.group(8)) if m.group(8) else 1
    if cond != var or (m.group(5) or m.group(6) or m.group(7)) != var or step <= 0:
        return None
    return max(0, -(-(stop - start) // step))


def dispatch_launches(body):
    """{tile index: launches} of one generated phase function body. A launch must sit only inside `for` loops with
    literal bounds; under any other control flow it raises ValueError."""
    counts = Counter()
    stack = []                        # multiplier per open block: int, or None (conditional / not counted)
    pending = []                      # multipliers of brace-less statements: [(multiplier, depth)]
    pos = 0
    while (m := _SCAN.search(body, pos)) is not None:
        keyword, tile = m.group(1), m.group(2)
        pos = m.end()
        if keyword:
            mult = None
            if keyword in ('for', 'if', 'while', 'switch'):
                open_ = body.index('(', pos)
                close = _close(body, open_, '(', ')')
                if keyword == 'for':
                    mult = _trips(body[open_ + 1:close])
                pos = close + 1
            nxt = _SPACE.match(body, pos).end()
            if body.startswith('{', nxt):
                stack.append(mult)
                pos = nxt + 1
            else:
                pending.append((mult, len(stack)))
            continue
        token = m.group(0)
        if token == '{':
            stack.append(1)
        elif token == '}':
            stack.pop()
            pending = [p for p in pending if p[1] < len(stack)]
        elif token == ';':
            pending = [p for p in pending if p[1] < len(stack)]
        elif tile is not None:
            factors = stack + [p[0] for p in pending]
            if any(f is None for f in factors):
                raise ValueError(f'atlas_tile_{tile} is launched under control flow without a literal trip count')
            counts[int(tile)] += prod(factors)
    return counts


def _dispatch(compiled, record, programs):
    """Per call: {program name: launches}, from the generated dispatch source; with one tile program and no source,
    every launch runs it. Returns (per call, basis)."""
    calls = record['calls']
    by_sha = {p['program']['sha256']: name for name, p in programs.items()}
    handoff = Path(compiled, 'application', 'handoff')
    source = handoff / (_json_file(handoff / 'abi.json') or {}).get('source', 'capsule_combined.c')
    if not source.is_file():
        if len(programs) != 1:
            raise ValueError(f'{compiled}: deployment.json records launches per call but not which of the '
                             f'{len(programs)} tile programs each launch runs, and the dispatch source {source} is '
                             f'missing')
        (name,) = programs
        return {i: {name: c['launches_per_invocation']} for i, c in enumerate(calls)
                if c.get('placement') == 'accelerator'}, 'single tile program: every launch runs it'
    text = _strip(source.read_text(errors='replace'))
    images = {int(t): sha for t, sha in _IMAGE.findall(text)}
    unknown = sorted(t for t, sha in images.items() if sha not in by_sha)
    if unknown:
        raise ValueError(f'{source}: tile images {unknown} are not among the compiled tile programs')
    provider = {i: row.get('sha256') for i, row in enumerate(record.get('provider', {}).get('images', ()))}
    if provider and any(provider.get(t) != sha for t, sha in images.items()):
        raise ValueError(f'{source}: tile_image_<t> and deployment.json provider.images disagree')
    per_call, problems = {}, []
    for m in _FUNCTION.finditer(text):
        start = m.end() - 1
        try:
            counts = dispatch_launches(text[start + 1:_close(text, start, '{', '}')])
        except ValueError as error:
            raise Refused(f'{source}: {m.group(1)}: {error}') from None
        if counts:
            missing = sorted(set(counts) - set(images))
            if missing:
                raise ValueError(f'{source}: {m.group(1)} launches atlas_tile_{missing[0]}, which names no image')
            per_call[int(m.group(2))] = {by_sha[images[t]]: n for t, n in sorted(counts.items())}
    for i, call in enumerate(calls):
        found = sum(per_call.get(i, {}).values())
        recorded = call.get('launches_per_invocation', 0) if call.get('placement') == 'accelerator' else 0
        if found != recorded:
            problems.append(f'call {i}: {found} launches in atlas_phase_{i}, {recorded} recorded')
    extra = sorted(set(per_call) - set(range(len(calls))))
    if extra:
        problems.append(f'phase functions {extra[:5]} have no deployment call')
    if problems:
        raise ValueError(f'{source} and deployment.json disagree: ' + '; '.join(problems[:5]))
    return per_call, (f'dispatch source {source.name}: literal loop trip counts per atlas_phase_<call>, equal to '
                      f'deployment.json launches_per_invocation call by call')


def analyze_deployment(compiled_dir, isa=None, platform='tl100'):
    """Static analysis of a whole compiled Merlin deployment: executed work, DMA bytes and the PMU counters of one
    `merlin_deployment_run()` (every launch of every accelerator call)."""
    compiled = Path(compiled_dir)
    record = _json_file(compiled / 'application' / 'deployment.json')
    if record is None:
        raise ValueError(f'{compiled}: no application/deployment.json (pass the deployment\'s compiled/ directory)')
    folders = sorted(compiled.glob('oot/tile-*/compiled'), key=lambda p: int(p.parent.name.split('-')[-1]))
    if not folders:
        raise ValueError(f'{compiled}: no oot/tile-*/compiled tile programs')
    programs = {f.parent.name: analyze_program(f, isa=isa, platform=platform) for f in folders}
    per_call, basis = _dispatch(compiled, record, programs)
    launches = Counter()
    for counts in per_call.values():
        launches.update(counts)
    hw = _hardware(platform)
    first = next(iter(programs.values()))
    scaled = lambda key: {u: {k: sum(launches[n] * p[key][u][k] for n, p in programs.items()) for k in first[key][u]}
                          for u in first[key]}
    total = lambda part, keys: {k: sum(launches[n] * programs[n][part][k] for n in programs) for k in keys
                                if all(k in p[part] for p in programs.values())}
    problems = [f'{name}: {p}' for name, p in programs.items() for p in p['problems']]
    calls = sum(c.get('placement') == 'accelerator' for c in record['calls'])
    out = {'schema': SCHEMA, 'evidence': EVIDENCE, 'input': 'deployment', 'platform': hw['id'],
           'compiled_dir': str(compiled), 'tile_macs': hw['tile_macs'], 'vpu_peaks': hw['vpu_peaks'],
           'tile_cycles': hw['tile_cycles'], 'mxu': scaled('mxu'), 'dma': scaled('dma'),
           'vpu': scaled('vpu') if all(p['vpu'] for p in programs.values()) else None,
           'counters': total('counters', COUNTERS + TIMING_COUNTERS),
           'issue': total('issue', ('vload_commands', 'vstore_commands', 'xlu_commands', 'instructions_retired',
                                    'vpu_paired_cycles', 'vpu_serial_cycles', 'unit_commands')),
           'launches': {'total': sum(launches.values()), 'by_program': {n: launches[n] for n in programs},
                        'calls': len(per_call), 'basis': basis},
           'calls': [{'index': i, 'launches': c} for i, c in sorted(per_call.items())],
           'programs': {n: {k: p[k] for k in ('program', 'isa', 'decoded_from', 'mxu', 'vpu', 'dma', 'counters',
                                               'checks', 'instructions', 'issue')} for n, p in programs.items()},
           'problems': problems, 'check': 'pass' if not problems else 'FAIL'}
    per_launch = ', '.join(f'{n}: {launches[n]} x ({p["dma"]["read"]["bytes"]} B in, {p["dma"]["write"]["bytes"]} B '
                           f'out, {sum(c["matmuls"] for c in p["mxu"].values())} matmuls)' for n, p in programs.items())
    partial = _partial_sums({n: (Path(p['program']['path']).parent, p['dma']) for n, p in programs.items()}, launches)
    profile = [_launch_profile(p, launches[n], hw['tile_macs']) for n, p in programs.items() if launches[n]]
    return _attach(out, launches=sum(launches.values()), basis=f'{EVIDENCE}: {per_launch}',
                   extra={'calls': calls, 'check': out['check'], 'compiled_dir': str(compiled), **partial,
                          'launch_profile': profile})


def steps_per_launch(result):
    """Tile matmuls per launch of the compiled program's longest tile: the K chunk of one launch."""
    programs = result.get('programs') or {'program': result}
    return max((c['matmuls'] for p in programs.values() for c in p['mxu'].values()), default=1) or 1


_ELF_IMAGE = re.compile(r'^atlas_image_([0-9a-f]{64})$')


def elf_images(path):
    """The Atlas images a linked ELF embeds: symbols `atlas_image_<sha256>` (the dispatch source's image arrays, linked
    into `.atlas_images`), each read from the file and checked against the sha256 in its name."""
    with open(path, 'rb') as f:
        header = f.read(64)
        if header[:4] != b'\x7fELF' or header[4] != 2 or header[5] != 1:
            raise ValueError(f'{path}: not a little-endian ELF64 file')
        shoff, = struct.unpack_from('<Q', header, 40)
        shentsize, shnum, shstrndx = struct.unpack_from('<HHH', header, 58)
        f.seek(shoff)
        raw = f.read(shentsize * shnum)
        sections = [struct.unpack_from('<IIQQQQIIQQ', raw, i * shentsize) for i in range(shnum)]

        def read(offset, size):
            f.seek(offset)
            return f.read(size)

        names = read(sections[shstrndx][4], sections[shstrndx][5])
        symtab = next((s for s in sections if s[1] == 2), None)
        if symtab is None:
            raise ValueError(f'{path}: no symbol table (a stripped ELF does not name its images)')
        strings = read(sections[symtab[6]][4], sections[symtab[6]][5])
        table = read(symtab[4], symtab[5])
        images = []
        for i in range(0, len(table), 24):
            st_name, _, _, shndx, value, size = struct.unpack_from('<IBBHQQ', table, i)
            m = _ELF_IMAGE.match(strings[st_name:strings.index(b'\0', st_name)].decode(errors='replace'))
            if not m or not 0 < shndx < len(sections):
                continue
            s = sections[shndx]
            data = read(s[4] + value - s[3], size)
            if hashlib.sha256(data).hexdigest() != m.group(1):
                raise ValueError(f'{path}: image atlas_image_{m.group(1)[:12]}... does not hash to its name')
            images.append({'sha256': m.group(1), 'address': value, 'bytes': size,
                           'section': names[s[0]:names.index(b'\0', s[0])].decode(), 'data': data})
    return sorted(images, key=lambda r: r['address'])


def analyze_elf(path, compiled_dir, isa=None, platform='tl100'):
    """`analyze_deployment(compiled_dir)`, checked against the images a linked ELF embeds. The ELF carries the device
    images but not the launch counts (loop bounds compiled into host code); the compiled directory records them as
    data, so it is the input and the ELF only proves it runs the same programs."""
    result = analyze_deployment(compiled_dir, isa=isa, platform=platform)
    images = elf_images(path)
    found = {r['sha256'] for r in images}
    want = {p['program']['sha256'] for p in result['programs'].values()}
    problems = [f'the ELF does not embed {sha[:12]}...' for sha in sorted(want - found)]
    problems += [f'the ELF embeds {sha[:12]}..., which is not a tile program of the deployment'
                 for sha in sorted(found - want)]
    result['elf'] = {'path': str(path), 'images': [{k: v for k, v in r.items() if k != 'data'} for r in images],
                     'check': 'pass: the ELF embeds exactly the deployment\'s tile '
                              'programs' if not problems else 'FAIL'}
    result['problems'] = result['problems'] + problems
    result['check'] = result['census']['check'] = 'pass' if not result['problems'] else 'FAIL'
    return result


def analyze(path, isa=None, elf=None, platform='tl100'):
    """A compiled-program analysis from PATH: a `compiled -o` JSON, a compiled deployment directory (it holds
    application/deployment.json; with `elf`, checked against the images the linked ELF embeds) or one tile program
    (its directory, program.bin or compile.json)."""
    path = Path(path)
    if path.suffix == '.json' and path.name != 'compile.json':
        doc = json.loads(path.read_text())
        if doc.get('schema') != SCHEMA:
            raise ValueError(f'{path}: expected a compiled-program analysis (schema {SCHEMA}, written by atlascc perf '
                             f'compiled -o), not {doc.get("schema")!r}')
        return doc
    if (path / 'application' / 'deployment.json').is_file():
        return analyze_elf(elf, path, isa, platform) if elf else analyze_deployment(path, isa, platform)
    if elf:
        raise ValueError('--elf needs the compiled deployment directory (the one with application/deployment.json)')
    return analyze_program(path, isa, platform)


def files(result, given):
    """The files an analysis read (for its receipt): `given` itself for a binary JSON."""
    if str(given).endswith('.json') and Path(given).name != 'compile.json':
        return [str(given)]
    out = [p['program']['path'] for p in (result.get('programs') or {'_': result}).values()]
    if result.get('compiled_dir'):
        out.append(str(Path(result['compiled_dir']) / 'application' / 'deployment.json'))
    return out


# Against a run -------------------------------------------------------------------------------------------------------

def _measured(counters, key):
    if key in SUMS:
        unit, what = SUMS[key]
        names = [k for k in counters if k.startswith(f'{unit}.bank_') and k.endswith(f'.{what}')]
        return sum(counters[k] for k in names) if names else None
    return counters.get(key)


def _timing_bounds(result, key):
    """(low, high) a timing counter can take when the program's commands overlap: computeBusy of n matmuls lies in
    [tile_cycles x n + (L - tile_cycles), L x n]; dataBusy of p pushes and q pops in [32 ceil((p + q) / 4), 32 (p + q)]
    (two push ports and two pop ports)."""
    c = result['mxu'][key.split('.')[0]]
    predicted = result['counters'][key]
    if key.endswith('compute_cycles'):
        n = c['matmuls']
        if not n:
            return 0, 0
        latency, tile = predicted // n, result.get('tile_cycles', 32)
        return tile * n + latency - tile, predicted
    commands = c['pushes'] + c['pops']
    return (predicted // commands if commands else 0) * -(-commands // 4), predicted


def compare(result, measurement):
    """Predicted against measured PMU counters: [{counter, predicted, measured, difference, kind}] for every counter
    both sides have. `kind` is `count` (must be exact) or `timing` (exact when commands do not overlap; `bounds` gives
    the range overlap allows). `measurement` is a `pmu.load()` dict of a run of the same program(s)."""
    measured = measurement.get('counters', {})
    rows = []
    for kind, keys in (('count', COUNTERS), ('timing', TIMING_COUNTERS)):
        for k in keys:
            value = _measured(measured, k)
            if value is None or k not in result['counters']:
                continue
            row = {'counter': k, 'predicted': result['counters'][k], 'measured': value,
                   'difference': value - result['counters'][k], 'kind': kind}
            if kind == 'timing':
                row['bounds'] = _timing_bounds(result, k)
            rows.append(row)
    return rows


def points(result, label, platform):
    """The roofline point of a compiled program, hollow at its device-scope bound under each DRAM roof (`bounds`). With
    the graph's W_model_atlas in the census: x = 2 W_model_atlas / Q_program, traffic `program` (model FLOP); without
    it: x = 2 W_executed / Q_program, traffic `program_executed`, and the bound is of executed FLOP."""
    from . import metrics as mx
    from . import roofline as rl
    census, q = dict(result['census']), result['traffic']['program']['bytes']
    model = census.get('W_model_atlas') is not None
    if not model:
        census['W_model_atlas'] = census['W_executed']           # the executed-FLOP basis, said by the traffic name
    w = census['W_model_atlas']
    if not q or not w:
        return []
    ctx = mx.context(platform, traffic=result['traffic'], census=census)
    bounds, kinds = rl._bounds(platform, ctx, 'program')
    kind = mx._kind({ctx['Q_program'][1], ctx['W_model_atlas'][1]})
    return [{'label': label, 'traffic': 'program' if model else 'program_executed', 'intensity': 2 * w / q,
             'kind': kind,
             'flops': 2 * w, 'bytes': q, 'batch': None, 'basis': 'model FLOP' if model else 'executed FLOP',
             'bounds': bounds, 'kinds': {n: mx._kind({k, kind}) for n, k in kinds.items()}, 'note': EVIDENCE}]


def text(result, rows=None):
    """Plain-text summary (and, with `compare()` rows, the predicted-against-measured table)."""
    c, t, v = result['census'], result['traffic']['program'], result.get('vpu')
    vpu = ('VPU        not counted (read from machine.mlir without ISA tables: pass --isa)' if v is None else
           f'VPU        {", ".join(f"{k.replace("_", "-")} {v[k]["instructions"]:,}" for k in VPU_CLASSES)} '
           f'instructions; {sum(c.get(s, 0) for s in VPU_SYMBOL.values()):,} element ops executed '
           f'({result.get("vpu_peak_cycles") or 0:,.0f} cycles at peak); XLU transposes '
           f'{v["transpose"]["instructions"]:,}')
    lines = [f'input      {result["input"]} ({result.get("compiled_dir") or result["program"]["path"]}); {EVIDENCE}',
             f'launches   {c["launches_recorded"]:,}' + (f'  {result["launches"]["by_program"]}'
                                                         if 'launches' in result else ''),
             'matmuls    ' + ', '.join(f'{u} {result["mxu"][u]["matmuls"]:,}' for u in ('mxu0', 'mxu1')) +
             f'  W_executed {c["W_executed"]:,} MAC', vpu,
             f'DMA        read {result["dma"]["read"]["bytes"]:,} B in {result["dma"]["read"]["transfers"]:,} '
             f'transfers, write {result["dma"]["write"]["bytes"]:,} B in {result["dma"]["write"]["transfers"]:,}; Q_program '
             f'{t["bytes"]:,} B',
             f'intensity  {result["intensity"]["program_executed"]["flop_per_byte"] or 0:,.4f} FLOP/B '
             f'OI_program_executed '
             f'(2 W_executed / Q_program)', *([f'elf        {result["elf"]["check"]}'] if 'elf' in result else []),
             f'check      {result["check"]}' + ''.join(f'\n  {p}' for p in result['problems'])]
    if rows:
        lines.append(f'\n{"counter":34} {"predicted":>16} {"measured":>16} {"difference":>12}')
        lines += [f'{r["counter"]:34} {r["predicted"]:>16,} {r["measured"]:>16,} {r["difference"]:>12,}' for r in rows]
    return '\n'.join(lines)


# Census --------------------------------------------------------------------------------------------------------------

def device_nodes(work):
    """(device nodes, host matmul-class nodes, basis) of a counted graph."""
    mxu = [n for n in work['nodes'] if n['unit'] == 'mxu']
    atlas = [n for n in mxu if n['op'].startswith('atlas.')]
    if atlas:
        return atlas, [n for n in mxu if not n['op'].startswith('atlas.')], \
            'atlas custom-op nodes run on the MXUs; other matmul-class nodes run on the host'
    return mxu, [], 'assumption: every matmul-class node runs on the MXUs (graph has no placement information)'


def launches(gemms, k_steps=1, tile=(32, 32, 32)):
    """Launches the compiled program makes for these GEMMs: one per m x n output tile and per K chunk of `k_steps` tile
    matmuls."""
    tm, tk, tn = tile
    return sum(g['batch'] * _ceil(g['m'], tm) * _ceil(g['n'], tn) * _ceil(_ceil(g['k'], tk), k_steps) for g in gemms)


def padded_node_bytes(node, tile, tensors=None):
    """(read, write) DMA bytes of one device call with its operands padded to the MXU tile: A (M x K), B (K x N) and the
    output (M x N) to whole tiles, each scaled from the bytes the graph gives it; other reads (scales, a bias) are
    unchanged. A quantized operand read as one (codes, scale exponents) tuple pads its codes only (the codes are the
    tuple's first tensor, sized from `tensors`). A node with several GEMMs or an opaque one keeps its graph bytes.
    `Q_per_dispatch_padded` sums this over the device calls."""
    reads, out = dict(node.get('reads', {})), node['out_bytes']
    gemms = [g for g in node.get('gemms', ()) if not g.get('opaque')]
    if len(gemms) != 1 or len(node.get('gemms', ())) != 1 or not all(gemms[0][d] for d in 'mkn'):
        return sum(reads.values()), out
    g, (tm, tk, tn) = gemms[0], tile
    pad = lambda x, t: _ceil(x, t) * t
    scale = {'a': pad(g['m'], tm) * pad(g['k'], tk) / (g['m'] * g['k']),
             'b': pad(g['k'], tk) * pad(g['n'], tn) / (g['k'] * g['n'])}
    for role in ('a', 'b'):
        name = g.get(role)
        if name in reads:
            t = (tensors or {}).get(name) or {}
            first = _first_tensor_bytes(t)
            codes = reads[name] if first is None else min(reads[name], first)
            reads[name] = round(codes * scale[role]) + reads[name] - codes
    return sum(reads.values()), round(out * pad(g['m'], tm) * pad(g['n'], tn) / (g['m'] * g['n']))


def _first_tensor_bytes(tensor):
    """Bytes of the first tensor of a tuple-valued node (its shape and dtype are the first one's), or None."""
    size = DTYPE_BYTES.get(tensor.get('dtype'))
    return prod(tensor['shape']) * size if size and tensor.get('shape') is not None else None


def graph_census(works, mxu=None):
    """Graph-only census for one window made of `works` [(work, count)]. `mxu` names the MXU all device work uses when
    known ('mxu0' or 'mxu1'); otherwise the per-MXU split is left unavailable. Placement: with Atlas ops in any phase,
    the device runs exactly those nodes (a phase without matmul-class nodes runs on the host); without them every
    matmul-class node and element op is assumed to run on the device (evidence `estimated`). Without a compiled program
    `W_executed` is the device nodes' padded MACs, an estimate. `evidence_of` gives each symbol's evidence."""
    w_dev = w_pad = w_host = 0
    q = dict.fromkeys(('read', 'write', 'pad_read', 'pad_write'), 0)
    padded_known = True
    v_dev, v_all = dict.fromkeys('12r', 0), 0
    placed = any(n['op'].startswith('atlas.') for work, _ in works for n in work['nodes'] if n['unit'] == 'mxu')
    basis = None
    for work, count in works:
        device, host, why = device_nodes(work)
        if placed and not any(n['op'].startswith('atlas.') for n in device):
            device, host = [], host + device          # a phase without Atlas ops runs on the host
        else:
            basis = why
        for n in (work['nodes'] if not placed else device):
            for cls, ops in n.get('vpu_ops', {}).items():
                v_dev[GRAPH_VPU_CLASS[cls]] += count * ops
        v_all += count * sum(sum(n.get('vpu_ops', {}).values()) for n in work['nodes'])
        w_dev += count * sum(n['macs'] for n in device)
        w_pad += count * sum(n['padded_macs'] for n in device)
        w_host += count * sum(n['macs'] for n in host)
        q['read'] += count * sum(sum(n.get('reads', {}).values()) for n in device)
        q['write'] += count * sum(n['out_bytes'] for n in device)
        padded_known &= all('reads' in n for n in device)
        for n in device if padded_known else ():
            r, w = padded_node_bytes(n, work['tile'], work.get('tensors'))
            q['pad_read'], q['pad_write'] = q['pad_read'] + count * r, q['pad_write'] + count * w
    placement = 'counted' if placed else 'estimated'
    q_dev = q['read'] + q['write']
    census = {'schema': CENSUS_SCHEMA, 'evidence': placement, 'basis': basis,
              'W_executed': w_pad, 'W_padded_atlas': w_pad, 'W_model_host': w_host, 'W_model_atlas': w_dev,
              'Q_per_dispatch': q_dev,
              'Q_per_dispatch_read': q['read'], 'Q_per_dispatch_write': q['write'],
              **({'Q_per_dispatch_padded': q['pad_read'] + q['pad_write'], 'Q_per_dispatch_padded_read': q['pad_read'],
                  'Q_per_dispatch_padded_write': q['pad_write']} if padded_known and q_dev else {}),
              **{f'V_model_atlas.{c}': v for c, v in v_dev.items()}, 'V_model_host': v_all - sum(v_dev.values()),
              'evidence_of': {'W_executed': 'estimated'}}
    if mxu:
        other = 'mxu0' if mxu == 'mxu1' else 'mxu1'
        census.update({f'W_executed.{mxu}': w_pad, f'W_model.{mxu}': w_dev, f'W_executed.{other}': 0,
                       f'W_model.{other}': 0})
        census['evidence_of'].update({f'W_executed.{mxu}': 'estimated', f'W_executed.{other}': 'estimated'})
    return census


FROM_PROGRAM = ('W_executed', 'W_executed.mxu0', 'W_executed.mxu1', 'mxus_used', 'launches_recorded', 'V_executed.1',
                'V_executed.2', 'V_executed.r', 'program', 'calls', 'Q_partial_sums', 'launch_profile')


def merge_census(census, result):
    """A census from a graph census and a compiled-program analysis. Issued work (MACs per MXU, VPU element ops,
    launches, calls, partial sums, the program's LSU, XLU and scalar counts) comes from the program and is `counted`;
    the graph census keeps what only the graph knows (W_model_atlas, W_model_host, element ops by placement,
                                                      Q_per_dispatch). Issued MACs
    per MXU and launches must agree for the placement to count as confirmed; on any difference the graph's values are
    `estimated` and the program's stay exact. Returns (census, problems)."""
    issued = result['census']
    if not census:
        return dict(issued), []
    problems = [f'{key}: census {census[key]:,}, compiled program {issued[key]:,}'
                for key in ('W_executed', 'W_executed.mxu0', 'W_executed.mxu1', 'launches_recorded')
                if census.get(key) is not None and census[key] != issued[key]]
    merged = dict(census, **{k: issued[k] for k in FROM_PROGRAM if k in issued})
    merged['basis'] = f'{census.get("basis")}; executed work read from the compiled program'
    merged['evidence'] = 'estimated' if problems else census.get('evidence', 'counted')
    merged['evidence_of'] = {k: 'counted' for k in FROM_PROGRAM if k in issued}
    used = issued.get('mxus_used') or []
    if len(used) == 1 and census.get('W_model_atlas') is not None and not problems:
        merged.setdefault(f'W_model.{used[0]}', census['W_model_atlas'])
        merged.setdefault(f'W_model.{"mxu0" if used[0] == "mxu1" else "mxu1"}', 0)
    return merged, problems


def from_deployment(result, works):
    """Census of a deployment (its `analyze_deployment`) whose window runs `works` [(work, count)]: the graph census
    merged with the program's executed work, and the launches the graph's GEMM shapes predict checked against the
    program's."""
    used = result['census']['mxus_used']
    census, problems = merge_census(graph_census(works, mxu=used[0] if len(used) == 1 else None), result)
    steps = steps_per_launch(result)
    predicted = sum(count * launches(n['gemms'], steps) for work, count in works for n in device_nodes(work)[0])
    if predicted != census['launches_recorded']:
        problems.append(f'{predicted:,} launches predicted from the graphs, {census["launches_recorded"]:,} compiled')
    census.update(max_matmuls_per_launch=steps, launches_predicted=predicted, problems=problems,
                  check='pass' if not problems else 'FAIL', compiled_dir=result.get('compiled_dir'))
    return census


# Calls and trace windows ---------------------------------------------------------------------------------------------

def _device_node_list(works):
    """[(phase, work, node)] of the device nodes in execution order, each phase repeated `count` times."""
    out = []
    for index, (work, count) in enumerate(works):
        phase = work['workload'].get('phase') or f'phase{index}'
        out += [(phase, work, n) for _ in range(count) for n in device_nodes(work)[0]]
    return out


def calls(result, program_json, works):
    """Per deployment call: placement, the FX node it executes and its MACs, checked launch by launch.

    Merlin's program (`program.json`) lists one region per deployment call, in call order; each device region holds one
    Atlas operation. The device regions are matched in order with the Atlas matmul nodes of the phases' FX graphs
    (`works` [(work, count)] in execution order); the op kinds must agree one to one and each call's recorded launches
    must equal the launches its node's GEMM shapes predict (`launches`)."""
    program = json.loads(Path(program_json).read_text())
    deployment = json.loads(Path(result['compiled_dir'], 'application', 'deployment.json').read_text())
    instructions = {i['key']: i for i in program['instructions']}
    steps, nodes = steps_per_launch(result), _device_node_list(works)
    matmuls = {n: sum(c['matmuls'] for c in p['mxu'].values()) for n, p in (result.get('programs') or {}).items()}
    executed = {c['index']: result['tile_macs'] * sum(k * matmuls[t] for t, k in c['launches'].items())
                for c in result.get('calls') or ()}
    out, problems = [], []
    if len(program['regions']) != len(deployment['calls']):
        problems.append(f'{len(program["regions"])} program regions but {len(deployment["calls"])} deployment calls')
    device = 0
    for index, (region, call) in enumerate(zip(program['regions'], deployment['calls'])):
        entry = {'index': index, 'placement': region['target'], 'macs': 0, 'executed_macs': 0}
        if region['target'] == 'device':
            if device >= len(nodes):
                problems.append(f'call {index}: more device calls than Atlas nodes')
                break
            phase, _, node = nodes[device]
            device += 1
            ops = [instructions[o]['op'] for o in region['operations'] if instructions[o]['target'] == 'device']
            if ops != [f'atlas.{node["op"].split(".")[1]}']:
                problems.append(f'call {index}: program runs {ops}, graph node {node["name"]} is {node["op"]}')
            predicted = launches(node['gemms'], steps)
            if predicted != call.get('launches_per_invocation'):
                problems.append(f'call {index}: {call.get("launches_per_invocation")} launches recorded, {predicted} '
                                f'predicted')
            entry.update(op=node['op'], node=node['name'], phase=phase, macs=node['macs'],
                         executed_macs=executed.get(index, 0), launches=call.get('launches_per_invocation'))
        out.append(entry)
    if device != len(nodes):
        problems.append(f'{len(nodes) - device} Atlas nodes have no device call')
    return {'calls': out, 'problems': problems, 'check': 'pass' if not problems else 'FAIL'}


def window_work(call_map, windows, peak):
    """Measured per-window rates from a region trace: [{first, next, cycles}] + the call map. Each window runs calls
    first..next-1. MACs are the device calls' model MACs (graph) and executed MACs (compiled program), while the
    window's cycles include its host calls, so the rates `window_utilization_model_atlas` and `window_utilization_executed`
    (MACs / (P_mxu2 x window cycles)) are neither an mfu of Atlas alone nor an hfu (host MACs are not in them)."""
    rows, entries = [], call_map['calls']
    for w in windows:
        last = w['next'] if w['next'] is not None else len(entries)
        part = entries[w['first']:last]
        macs, executed = sum(c['macs'] for c in part), sum(c['executed_macs'] for c in part)
        rows.append(dict(w, last_call=last - 1, device_calls=sum(c['placement'] == 'device' for c in part),
                         host_calls=sum(c['placement'] == 'host' for c in part), device_macs=macs,
                         executed_macs=executed, phases=list(dict.fromkeys(c['phase'] for c in part if c.get('phase'))),
                         window_utilization_model_atlas=_div(macs, peak * w['cycles']),
                         window_utilization_executed=_div(executed, peak * w['cycles']), kind='measured'))
    return rows


def phase_totals(rows, peak):
    """Totals of `window_work` rows: per phase over the windows that hold one phase only, per phase crossing (e.g.
    'prefill+decode') for a window that spans two, and over all windows (last)."""
    totals = {}
    for r in rows:
        for key in ('+'.join(r['phases']), 'all windows'):
            agg = totals.setdefault(key, {'windows': 0, 'calls': 0, 'cycles': 0, 'device_macs': 0, 'executed_macs': 0,
                                          'first_call': r['first'], 'last_call': r['last_call'], 'kind': 'measured'})
            agg['windows'] += 1
            agg['calls'] += r['device_calls'] + r['host_calls']
            for k in ('cycles', 'device_macs', 'executed_macs'):
                agg[k] += r[k]
            agg['last_call'] = r['last_call']
    if 'all windows' in totals:
        totals['all windows'] = totals.pop('all windows')
    for agg in totals.values():
        agg['window_utilization_model_atlas'] = _div(agg['device_macs'], peak * agg['cycles'])
        agg['window_utilization_executed'] = _div(agg['executed_macs'], peak * agg['cycles'])
    return totals


def trace(result, program_json, works, run, platform='tl100'):
    """Per-window measured rates of a region-traced run (schema `atlas.perf.trace`): the call map (`calls`), each
    window between region markers (`window_work`; PROGRAM_RETURNED closes the last one, which stays open in a run cut
    off) and the totals per phase (`phase_totals`). `run` is the `pmu.load()` of the run's UART log."""
    from . import pmu
    call_map = calls(result, program_json, works)
    p = plat.load(platform) if isinstance(platform, str) else platform
    peak = plat.derived(p)['mxu.peak_macs_per_cycle']['value']
    stages = run.get('stages') or {}
    rows = window_work(call_map, pmu.region_windows(run.get('regions') or [], stages.get('PROGRAM_RETURNED')), peak)
    phases = phase_totals(rows, peak)
    for agg in phases.values():
        agg['seconds'] = agg['cycles'] / plat.value(p, 'clock.core_hz')
    return {'schema': 'atlas.perf.trace', 'platform': p['id'], 'check': call_map['check'],
            'problems': call_map['problems'], 'windows': rows, 'phases': phases,
            'complete': run.get('complete'), 'status': run.get('status'), 'cycles': run.get('cycles'), 'stages': stages,
            'kind': 'measured: guest rdcycle cycles at region markers over counted MACs (graph model MACs and the '
                    'compiled program\'s executed MACs of the calls in each window)',
            'rate': 'window_utilization_model_atlas = W_model_atlas / (P_mxu2 x window cycles), '
                    'window_utilization_executed = W_executed / (P_mxu2 x window cycles): Atlas work over windows that '
                    'include the host calls between them'}


# Kernel traffic ------------------------------------------------------------------------------------------------------

def pattern_traffic(kernel, read_per_matmul, write_per_tile, source):
    """Traffic model `program_pattern` (estimated) of a kernel: DMA bytes per executed 32x32x32 matmul and per output tile (one
    VMATPOP each) observed on a compiled program or a run, applied to the kernel's matmuls and output tiles."""
    tm, tk, tn = kernel['tile']
    gemms = [g for n in kernel['nodes'] for g in n.get('gemms', ()) if not g.get('opaque')]
    matmuls = sum(g['batch'] * _ceil(g['m'], tm) * _ceil(g['k'], tk) * _ceil(g['n'], tn) for g in gemms)
    tiles = sum(g['batch'] * _ceil(g['m'], tm) * _ceil(g['n'], tn) for g in gemms)
    read, write = round(read_per_matmul * matmuls), round(write_per_tile * tiles)
    return {'bytes': read + write, 'read_bytes': read, 'write_bytes': write, 'kind': 'estimated', 'source': str(source),
            'definition': f'{source}: {read_per_matmul:,.6g} B read per executed 32x32x32 matmul and '
                          f'{write_per_tile:,.6g} B written per output tile, applied to this kernel\'s {matmuls:,} '
                          f'matmuls and {tiles:,} output tiles'}


def kernel_traffic(kernel, result, source):
    """A kernel's DMA traffic as compiled: ('program', Q_program) when the program executes exactly the kernel's padded
    MACs (it is this kernel's program); else ('program_pattern', ...) from the program's bytes per matmul and per pop."""
    if result['census']['W_executed'] == kernel['totals']['padded_macs']:
        return 'program', dict(result['traffic']['program'], source=str(source))
    matmuls = sum(c['matmuls'] for c in result['mxu'].values())
    pops = sum(c['pops'] for c in result['mxu'].values())
    if not matmuls or not pops:
        raise ValueError(f'{source}: no matmul to take a traffic pattern from (the program issues {matmuls} matmuls '
                         f'and {pops} pops)')
    return 'program_pattern', pattern_traffic(kernel, result['dma']['read']['bytes'] / matmuls,
                                      result['dma']['write']['bytes'] / pops, source)


# Dispatches ----------------------------------------------------------------------------------------------------------

DEVICE_MODELS = ('compulsory', 'per_dispatch', 'once', 'expected', 'expected_padded', 'program')
HOST_MODELS = ('compulsory', 'touched')
DEFINITIONS = {
    'compulsory': 'first touch with unbounded on-chip memory: weights, buffers and graph inputs charged to their '
             'first reader in the phase, graph outputs to their writer, intermediates free (adds up to Q_compulsory)',
    'per_dispatch': 'each device call reads its graph inputs and writes its graph output once, graph sizes '
                    '(Q_per_dispatch)',
    'once': 'each GEMM operand loaded once and the output stored once, unpadded, at the MXU formats: the algorithmic '
            'minimum of one dispatch when nothing persists between dispatches',
    'expected': '|A| ceil(N/n) + |B| ceil(M/m) + |C| + (c - 1) seed reads + (c - 1) extra writes of C for K in c '
                'chunks, unpadded, at the MXU formats',
    'expected_padded': 'expected with M, K and N rounded up to the MXU tile',
    'program': 'DMA bytes of every launch, decoded from the tile programs (Q_program)',
    'touched': 'a host node reads its inputs and writes its output once (its share of Q_unfused)',
    'pmu': 'PMU dma.read.bytes_completed + dma.write.bytes_completed over the run (whole run only)',
}
KINDS = {'compulsory': 'counted', 'per_dispatch': 'counted', 'once': 'counted', 'expected': 'counted',
         'expected_padded': 'counted', 'program': 'counted', 'touched': 'estimated', 'unfused': 'estimated',
         'pmu': 'measured'}
ROLE = {'atlas.virtual_mxu_load_weight': 'B', 'atlas.virtual_mxu_reset': 'A', 'atlas.virtual_mxu_accumulate': 'A',
        'atlas.virtual_mxu_load_acc_bf16': 'seed', 'atlas.virtual_mxu_load_acc_fp8': 'seed'}
ROLES = ('A', 'B', 'seed', 'C')


def expected_bytes(m, k, n, batch=1, tile=(32, 32, 32), k_steps=None, a_bytes=1, b_bytes=1, c_bytes=2, padded=False):
    """Bytes of C[M,N] = A[M,K] B[K,N] (x batch) under output-stationary m x n tiles with K streamed: |A| ceil(N/n) +
    |B| ceil(M/m) + c |C| + (c - 1) |C|, c = ceil(ceil(K/k_t) / k_steps) K chunks (1 when `k_steps` is None): the final
    store, c - 1 extra partial-sum writes and c - 1 seed reads. Returns {total, A, B, C, seed, chunks, loads, once,
    rereads, seeds, tensor}."""
    tm, tk, tn = tile
    if padded:
        m, k, n = _ceil(m, tm) * tm, _ceil(k, tk) * tk, _ceil(n, tn) * tn
    a, b, c_out = m * k * a_bytes, k * n * b_bytes, m * n * c_bytes
    chunks = _ceil(_ceil(k, tk), k_steps) if k_steps else 1
    loads = {'A': _ceil(n, tn), 'B': _ceil(m, tm), 'C': chunks, 'seed': chunks - 1}
    out = {'A': batch * a * loads['A'], 'B': batch * b * loads['B'], 'C': batch * c_out * chunks,
           'seed': batch * c_out * (chunks - 1)}
    out.update(total=sum(out.values()), chunks=chunks, loads=loads, once=batch * (a + b + c_out),
               rereads=batch * (a * (loads['A'] - 1) + b * (loads['B'] - 1)), seeds=batch * 2 * c_out * (chunks - 1),
               tensor={'A': batch * a, 'B': batch * b, 'C': batch * c_out})
    return out


def tile_roles(folder, dma=None):
    """Per-launch DMA bytes of one tile program by operand role {A, B, seed, C}, from its machine.mlir contracts: each
    `atlas.virtual_input_*` op's DMA effect is charged to the role of the MXU op that consumes its result, and each
    `atlas.virtual_output_*` effect to C. `dma` ({read: {bytes}, write: {bytes}}) is checked against the sums. Returns
    {roles, basis, check}."""
    path = Path(folder) / 'machine.mlir'
    if not path.is_file():
        return {'roles': None, 'basis': f'{path} missing', 'check': 'unavailable'}
    text = path.read_text()
    cfg, memory = _attribute(text, 'atlas.virtual_cfg_contract'), _attribute(text,
                                                                             'atlas.virtual_source_memory_contract')
    if cfg is None or memory is None:
        return {'roles': None, 'basis': f'{path.name} has no virtual cfg or source-memory contract',
                'check': 'unavailable'}
    operations = _records(cfg, 'operations')
    consumers = defaultdict(set)
    for op in operations:
        for value in op.get('operands', ()):
            consumers[value].add(op.get('name'))
    role_of = {}
    for op in operations:
        name = op.get('name', '')
        if name.startswith('atlas.virtual_input'):
            roles = {ROLE.get(c, '?') for r in op.get('results', ()) for c in consumers[r]}
            role_of[op['id']] = roles.pop() if len(roles) == 1 else '?'
        elif name.startswith('atlas.virtual_output'):
            role_of[op['id']] = 'C'
    roles, unknown = dict.fromkeys(ROLES, 0), 0
    for e in _records(memory, 'effects'):
        role = role_of.get(e.get('source'), '?')
        if role == '?' or (role == 'C') != bool(e.get('write')):
            unknown += e.get('bytes', 0)
        else:
            roles[role] += e.get('bytes', 0)
    problems = [f'{unknown} B of DMA effects have no single operand role'] if unknown else []
    if dma is not None:
        if roles['A'] + roles['B'] + roles['seed'] != dma['read']['bytes']:
            problems.append(f'roles read {roles["A"] + roles["B"] + roles["seed"]} B, the program '
                            f'{dma["read"]["bytes"]} B')
        if roles['C'] != dma['write']['bytes']:
            problems.append(f'roles write {roles["C"]} B, the program {dma["write"]["bytes"]} B')
    return {'roles': roles, 'basis': f'{path.name}: atlas.virtual_cfg_contract consumers of each '
                                     f'atlas.virtual_source_memory_contract effect',
            'check': 'pass' if not problems else 'FAIL: ' + '; '.join(problems)}


def first_touch(work):
    """{node name: bytes} of `Q_compulsory` charged per node: each stored tensor read (sized as `traffic.compulsory` sizes it) to
    the first compute node that reads it, each graph output to the node that writes it; bytes with no node go to the
    key None. The values add up to `traffic.compulsory(work)['bytes']`."""
    tensors = work['tensors']
    parts, first = defaultdict(list), {}
    for node in work['nodes']:
        if node['class'] in ('view', 'create'):
            continue
        for name, size in node.get('reads', {}).items():
            if tensors.get(name, {}).get('kind') in traf.STORAGE:
                parts[name].append(size)
                first.setdefault(name, node['name'])
    charged = Counter()
    for name, sizes in parts.items():
        full = tensors[name]['bytes']
        charged[first[name]] += full if max(sizes) >= full else min(full, sum(sizes))
    names = {n['name'] for n in work['nodes']}
    for o in work['outputs']:
        if tensors.get(o['name'], {}).get('kind') not in traf.STORAGE:
            charged[o['name'] if o['name'] in names else None] += o['bytes']
    return dict(charged)


def _leaf(node):
    scope = node.get('scope') or ''
    return scope.rsplit('.', 1)[-1] if scope else node['name']


def _gemm_node(call, tile, tiles_info, gemm):
    """A device call of a deployment without a graph, as a node: the given GEMM, or, for one launch of one tile program,
    one output tile with K = 32 x its matmuls (None otherwise: model FLOP unknown)."""
    if gemm is not None:
        g, source = {'m': gemm[0], 'k': gemm[1], 'n': gemm[2], 'batch': gemm[3] if len(gemm) > 3 else 1}, 'given'
    elif len(call['launches']) == 1 and sum(call['launches'].values()) == 1:
        (t,) = call['launches']
        g = {'m': tile[0], 'k': tile[1] * tiles_info[t]['matmuls'], 'n': tile[2], 'batch': 1}
        source = 'inferred: one launch of one tile program is one output tile, K = 32 x its matmuls'
    else:
        return None
    macs = g['batch'] * g['m'] * g['k'] * g['n']
    padded = g['batch'] * prod(_ceil(g[d], t) * t for d, t in zip('mkn', tile))
    return {'name': f'call{call["index"]}', 'op': 'gemm', 'scope': '', 'gemms': [dict(g, macs=macs,
                                                                                      padded_macs=padded)],
            'macs': macs, 'padded_macs': padded, 'reads': None, 'out_bytes': None, 'gemm_source': source}


def dispatches(works=(), result=None, program=None, measurement=None, gemm=None, platform='tl100', k_steps=None):
    """Per-dispatch intensity of a workload (schema `atlas.perf.dispatches`).

    `works`: [(work, count)] in execution order (one per phase; a work needs its node records). `result`: the
    `analyze_deployment` of the compiled program. `program`: the deployment's program.json, which checks each device
    call against its graph node (`calls`); without it calls and nodes are matched in order, launches checked. `gemm`:
    (M, K, N[, batch]) of the device calls of a deployment without a graph. `measurement`: a `pmu.load()` dict of a run
    of the program. `k_steps`: tile matmuls per launch for the K split of the expected formula (default: the compiled
    program's largest; none without one)."""
    hw = _hardware(platform)
    tile, works = hw['tile'], list(works)
    checks, problems, tiles_info = OrderedDict(), [], {}
    if result is not None:
        checks['compiled program'] = result['check'] + (f': {result["problems"][:3]}' if result['problems'] else '')
        roles = {}
        for name, p in result['programs'].items():
            r = roles[name] = tile_roles(Path(p['program']['path']).parent, p['dma'])
            tiles_info[name] = {'read': p['dma']['read']['bytes'], 'write': p['dma']['write']['bytes'],
                                'matmuls': sum(c['matmuls'] for c in p['mxu'].values()),
                                'units': [u for u, c in p['mxu'].items() if c['matmuls']], 'roles': r['roles'],
                                'roles_check': r['check']}
            if not r['check'].startswith(('pass', 'unavailable')):
                problems.append(f'{name}: operand roles {r["check"]}')
        checks['operand roles'] = 'pass' if all(r['check'] == 'pass' for r in roles.values()) else \
            '; '.join(f'{n}: {r["check"]}' for n, r in roles.items() if r['check'] != 'pass')
        k_steps = k_steps or max((t['matmuls'] for t in tiles_info.values()), default=None)
    calls_ = list(result['calls']) if result is not None else []
    nodes = _device_node_list(works)
    if result is not None and works:
        if program is not None:
            call_map = calls(result, program, works)
            checks['call map'] = call_map['check'] + (f': {call_map["problems"][:3]}' if call_map['problems'] else '')
            problems += call_map['problems'][:5]
        else:
            bad = [f'{len(calls_)} device calls but {len(nodes)} device nodes'] if len(calls_) != len(nodes) else []
            bad += [f'call {c["index"]}: {sum(c["launches"].values())} launches, {n["name"]} predicts '
                    f'{launches(n["gemms"], k_steps, tile)}' for c, (_, _, n) in zip(calls_, nodes)
                    if launches(n['gemms'], k_steps, tile) != sum(c['launches'].values())]
            checks['call map'] = ('pass (in order, launches checked; no program.json to check op kinds)' if not bad
                                  else 'FAIL: ' + '; '.join(bad[:3]))
            problems += bad[:5]
        pairs = [(c, ph, w, n) for c, (ph, w, n) in zip(calls_, nodes)]
    elif result is not None:
        pairs = [(c, None, None, _gemm_node(c, tile, tiles_info, gemm)) for c in calls_]
        checks['call map'] = ('no graph: device calls grouped by tile programs only (model FLOP unknown)'
                              if gemm is None and any(n is None for *_, n in pairs) else
                              'no graph: GEMM ' + ('given' if gemm is not None else 'inferred from the tile program'))
    else:
        pairs = [(None, ph, w, n) for ph, w, n in nodes]
        checks['call map'] = 'no compiled program: device = ' + (device_nodes(works[0][0])[2] if works else 'none')
    ideal_of = {id(w): first_touch(w) for w, _ in works}
    records = [_device_record(c, ph, w, n, hw, tiles_info, k_steps, ideal_of) for c, ph, w, n in pairs]
    groups = _group(records)
    host = _host_groups(works, ideal_of, nodes)
    totals = _totals(records, host, works, measurement, result)
    for g in groups:
        for model, value in g['total']['bytes'].items():
            if value is not None and totals['atlas']['bytes'].get(model):
                g.setdefault('share', {})[model] = value / totals['atlas']['bytes'][model]
    groups.sort(key=lambda g: -(g['total']['bytes'].get('program') or g['total']['bytes'].get('per_dispatch') or 0))
    host.sort(key=lambda g: -g['total']['bytes']['touched'])
    for i, g in enumerate(groups):
        g['id'] = f'd{i}'
    _consistency(checks, problems, totals, works, result, records)
    return {'schema': DISPATCH_SCHEMA, 'platform': hw['id'], 'evidence': 'counted (graph and compiled program); '
            'measured: the run\'s DMA bytes', 'tile': list(tile),
            'formats': {'A': hw['formats'][0], 'B': hw['formats'][0], 'C': hw['formats'][1]}, 'k_steps': k_steps,
            'definitions': {m: DEFINITIONS[m] for m in (*DEVICE_MODELS, 'touched', 'pmu')}, 'kinds': KINDS,
            'compiled_dir': (result or {}).get('compiled_dir'), 'phases': _phase_totals(records, host, works),
            'groups': groups, 'host': host, 'totals': totals, 'tiles': tiles_info, 'checks': checks,
            'problems': problems, 'check': 'pass' if not problems else 'FAIL',
            'aggregation': 'totals are sum(count x FLOP) / sum(count x bytes) per byte model, never a mean of '
                           'per-dispatch intensities'}


def _device_record(call, phase, work, node, hw, tiles_info, k_steps, ideal_of):
    """One device dispatch (a call, or a graph node without a compiled program): FLOP, bytes per model, loads."""
    rec = {'index': call['index'] if call else None, 'phase': phase, 'node': node['name'] if node else None,
           'tile': hw['tile'],
           'op': node['op'].removesuffix('.default') if node else None, 'leaf': _leaf(node) if node else None,
           'launches': dict(call['launches']) if call else None}
    units = sorted({u for t in (call or {}).get('launches', {}) for u in tiles_info[t]['units']})
    rec['unit'] = '+'.join(units) if units else ('mxu (assumed)' if call is None else None)
    gemms = [g for g in (node or {}).get('gemms', ()) if not g.get('opaque')]
    rec['gemms'] = [{k: g[k] for k in ('batch', 'm', 'k', 'n')} for g in gemms]
    kind = (work or {}).get('tensors', {}).get(gemms[0].get('b'), {}).get('kind') if len(gemms) == 1 else None
    rec['b_kind'] = None if len(gemms) != 1 else ('weight' if kind in ('parameter', 'buffer', 'constant') else
                                                  'input' if kind == 'input' else 'activation')
    if node and node.get('gemm_source'):
        rec['gemm_source'] = node['gemm_source']
    flop_useful = 2 * node['macs'] if node else None
    flop_issued = 2 * node['padded_macs'] if node else None
    compiled = roles = None
    if call:
        launched = call['launches'].items()
        compiled = sum(n * (tiles_info[t]['read'] + tiles_info[t]['write']) for t, n in launched)
        issued = 2 * hw['tile_macs'] * sum(n * tiles_info[t]['matmuls'] for t, n in launched)
        if flop_issued is not None and flop_issued != issued:
            rec['executed_mismatch'] = f'graph padded {flop_issued // 2:,} MACs, tiles execute {issued // 2:,}'
        flop_issued = issued
        if all(tiles_info[t]['roles'] for t in call['launches']):
            roles = {r: sum(n * tiles_info[t]['roles'][r] for t, n in launched) for r in ROLES}
        rec['tiles'] = {t: {'launches': n, 'read': n * tiles_info[t]['read'], 'write': n * tiles_info[t]['write'],
                            **({'roles': {r: n * v for r, v in tiles_info[t]['roles'].items()}}
                               if tiles_info[t]['roles'] else {})} for t, n in launched}
    rec['flop'] = {'model': flop_useful, 'executed': flop_issued}
    fmt = dict(tile=hw['tile'], k_steps=k_steps, a_bytes=hw['a_bytes'], b_bytes=hw['a_bytes'], c_bytes=hw['c_bytes'])
    exp = [expected_bytes(g['m'], g['k'], g['n'], g['batch'], **fmt) for g in gemms]
    pad = [expected_bytes(g['m'], g['k'], g['n'], g['batch'], padded=True, **fmt) for g in gemms]
    have = bool(gemms) and len(gemms) == len((node or {}).get('gemms', ()))
    sizes = ideal_of.get(id(work)) if work is not None else None
    graph_bytes = sum(node['reads'].values()) + node['out_bytes'] if node and node.get('reads') is not None else None
    once = sum(e['once'] for e in exp) if have else None
    rec['bytes'] = {'compulsory': sizes.get(node['name'], 0) if sizes is not None else once,
                    'per_dispatch': graph_bytes if graph_bytes is not None else once, 'once': once,
                    'expected': sum(e['total'] for e in exp) if have else None,
                    'expected_padded': sum(e['total'] for e in pad) if have else None, 'program': compiled}
    if sizes is None and once is not None:
        rec['bytes_note'] = 'no graph: compulsory and per_dispatch are the GEMM operands and output once at the MXU formats'
    if have:
        rec['extra'] = {'rereads': sum(e['rereads'] for e in exp), 'seeds': sum(e['seeds'] for e in exp),
                        'padding': rec['bytes']['expected_padded'] - rec['bytes']['expected'],
                        'unexplained': None if compiled is None else compiled - rec['bytes']['expected_padded']}
        rec['chunks'] = exp[0]['chunks'] if len(exp) == 1 else [e['chunks'] for e in exp]
    if len(exp) == 1:
        e, p = exp[0], pad[0]
        rec['loads'] = {r: {'tensor_bytes': e['tensor'][key], 'padded_tensor_bytes': p['tensor'][key],
                            'expected': e['loads'][r], 'expected_bytes': e[r],
                            'actual_bytes': roles[r] if roles else None,
                            'actual': _div(roles[r], e['tensor'][key]) if roles else None,
                            'actual_of_padded': _div(roles[r], p['tensor'][key]) if roles else None}
                        for r, key in (('A', 'A'), ('B', 'B'), ('C', 'C'), ('seed', 'C'))}
    rec['reload_factor'] = _div(compiled, rec['bytes']['expected'])
    rec['why'] = _why(rec)
    return rec


def _why(rec):
    """Where the bytes above `once` come from, and why compiled exceeds expected."""
    extra, loads, out = rec.get('extra'), rec.get('loads') or {}, []
    if not extra:
        return []
    if extra['rereads']:
        parts = [f'{r} x{loads[r]["expected"]}' for r in ('A', 'B') if r in loads and loads[r]['expected'] > 1]
        out.append('tiling re-reads' + (f' ({", ".join(parts)})' if parts else ''))
    if extra['seeds']:
        out.append(f'K split in {rec["chunks"]} chunks (partial-sum seeds and extra writes)')
    if extra['padding']:
        g, what = (rec['gemms'] or [None])[0], []
        tm, tk, tn = rec['tile']
        if g and g['m'] % tm:
            what.append(f'M = {g["m"]} moved as {_ceil(g["m"], tm) * tm} rows')
        if g and (g['k'] % tk or g['n'] % tn):
            what.append(f'K or N padded to {tk} or {tn}')
        out.append('DMA padding' + (f' ({", ".join(what)})' if what else ''))
    if extra.get('unexplained'):
        out.append(('re-reads beyond the tiling formula' if extra['unexplained'] > 0 else
                    'fewer bytes than the formula (reuse across launches)') + f' ({extra["unexplained"]:+,} B)')
    return out


def _add(a, b):
    return None if a is None or b is None else a + b


def _group(records):
    groups = OrderedDict()
    for r in records:
        key = (r['op'], json.dumps(r['gemms']), json.dumps(sorted((r['launches'] or {}).items())), r['unit'])
        g = groups.get(key)
        if g is None:
            label = ('tiles ' + ' + '.join(f'{t} x{n}' for t, n in r['launches'].items()) if r['op'] is None else
                     f'{r["op"].split(".")[-1]} ' + ', '.join(f'{x["m"]}x{x["k"]}x{x["n"]}' + (
                         f' b{x["batch"]}' if x['batch'] > 1 else '') for x in r['gemms']))
            g = groups[key] = {'label': label.strip(), 'placement': 'device', 'unit': r['unit'], 'op': r['op'],
                               'gemms': r['gemms'], 'b_kind': r['b_kind'], 'launches': r['launches'], 'names': [],
                               'phases': [], 'count': 0, 'calls': [], 'flop': r['flop'], 'bytes': dict(r['bytes']),
                               'loads': r.get('loads'), 'extra': r.get('extra'), 'chunks': r.get('chunks'),
                               'reload_factor': r['reload_factor'], 'why': r['why'], 'tiles': {},
                               'total': {'flop_model': 0, 'flop_executed': 0, 'bytes': dict.fromkeys(DEVICE_MODELS, 0)}}
            g.update({k: r[k] for k in ('gemm_source', 'bytes_note', 'executed_mismatch') if r.get(k)})
        g['count'] += 1
        if r['index'] is not None:
            g['calls'].append(r['index'])
        for attr, value in (('names', r['leaf']), ('phases', r['phase'])):
            if value is not None and value not in g[attr]:
                g[attr].append(value)
        t = g['total']
        for f in ('model', 'executed'):
            t[f'flop_{f}'] = _add(t[f'flop_{f}'], r['flop'][f])
        for m in DEVICE_MODELS:
            t['bytes'][m] = _add(t['bytes'][m], r['bytes'][m])
            if r['bytes'][m] != g['bytes'][m]:
                g.setdefault('varies', set()).add(m)
        for name, tile in (r.get('tiles') or {}).items():
            acc = g['tiles'].setdefault(name, {'launches': 0, 'read': 0, 'write': 0, 'roles': dict.fromkeys(ROLES, 0)})
            for k in ('launches', 'read', 'write'):
                acc[k] += tile[k]
            for role, v in (tile.get('roles') or {}).items():
                acc['roles'][role] += v
    for g in groups.values():
        n = g['count']
        if g.get('varies'):           # members differ (first touch differs between calls): the group mean
            g['varies'] = sorted(g['varies'])
            for m in g['varies']:
                g['bytes'][m] = _div(g['total']['bytes'][m], n)
        g['tiles_per_dispatch'] = {t: v['launches'] // n for t, v in g['tiles'].items()} or None
        g['intensity'] = _intensities(g['flop'], g['bytes'])
        g['intensity_total'] = _intensities({'model': g['total']['flop_model'],
                                             'executed': g['total']['flop_executed']},
                                            g['total']['bytes'])
    return list(groups.values())


def _intensities(flop, nbytes):
    """FLOP/B per byte model: model FLOP over each model's bytes (over the program's bytes, OI_program); executed FLOP
    over the program's bytes, OI_program_executed."""
    out = {m: _div(flop.get('model'), nbytes.get(m)) for m in DEVICE_MODELS}
    out['program_executed'] = _div(flop.get('executed'), nbytes.get('program'))
    return out


def _host_groups(works, ideal_of, device_list):
    device = {id(n) for _, _, n in device_list}
    groups = OrderedDict()
    for index, (work, count) in enumerate(works):
        phase = work['workload'].get('phase') or f'phase{index}'
        sizes = ideal_of[id(work)]
        dev = device | {id(n) for n in device_nodes(work)[0]}
        for node in work['nodes']:
            if node['class'] == 'view' or id(node) in dev:
                continue
            touched = node['out_bytes'] + (0 if node['class'] == 'create' else sum(node.get('reads', {}).values()))
            shapes = [{k: g[k] for k in ('batch', 'm', 'k', 'n')} for g in node['gemms'] if not g.get('opaque')]
            key = (node['op'], json.dumps(shapes) if shapes else json.dumps(node.get('shape')), phase)
            g = groups.get(key)
            if g is None:
                g = groups[key] = {'label': node['op'].removesuffix('.default') + (' ' + ', '.join(
                    f'{s["m"]}x{s["k"]}x{s["n"]}' for s in shapes) if shapes else ''), 'placement': 'host',
                    'op': node['op'], 'gemms': shapes, 'shape': node.get('shape'), 'phase': phase, 'count': 0,
                    'names': [], 'flop': 2 * node['macs'], 'vpu_ops': sum(node['vpu_ops'].values()),
                    'bytes': {'compulsory': sizes.get(node['name'], 0), 'touched': touched},
                    'total': {'flop': 0, 'vpu_ops': 0, 'bytes': {'compulsory': 0, 'touched': 0}}}
            if _leaf(node) not in g['names'] and len(g['names']) < 8:
                g['names'].append(_leaf(node))
            g['count'] += count
            g['total']['flop'] += count * 2 * node['macs']
            g['total']['vpu_ops'] += count * sum(node['vpu_ops'].values())
            g['total']['bytes']['compulsory'] += count * sizes.get(node['name'], 0)
            g['total']['bytes']['touched'] += count * touched
            if sizes.get(node['name'], 0) != g['bytes']['compulsory'] or touched != g['bytes']['touched']:
                g['varies'] = True
        if sizes.get(None):
            g = groups.setdefault(('(graph outputs)', None, phase), {
                'label': '(graph outputs without a producer node)', 'placement': 'host', 'op': None, 'gemms': [],
                'phase': phase, 'count': 0, 'names': [], 'flop': 0, 'vpu_ops': 0,
                'bytes': {'compulsory': sizes[None], 'touched': 0},
                'total': {'flop': 0, 'vpu_ops': 0, 'bytes': {'compulsory': 0, 'touched': 0}}})
            g['count'] += count
            g['total']['bytes']['compulsory'] += count * sizes[None]
    for g in groups.values():
        if g.get('varies'):
            g['bytes'] = {m: v / g['count'] for m, v in g['total']['bytes'].items()}
    return list(groups.values())


def _sum(records, *path):
    total = 0
    for r in records:
        for p in path:
            r = r[p]
        if r is None:
            return None
        total += r
    return total


def _totals(records, host, works, measurement, result):
    flop_model, flop_executed = _sum(records, 'flop', 'model'), _sum(records, 'flop', 'executed')
    dbytes = {m: _sum(records, 'bytes', m) for m in DEVICE_MODELS}
    device = {'scope': 'device calls: the only traffic Atlas DMA moves', 'dispatches': len(records),
              'launches': sum(sum(r['launches'].values()) for r in records if r['launches']) if result else None,
              'flop_model': flop_model, 'flop_executed': flop_executed, 'bytes': dbytes}
    c = (measurement or {}).get('counters', {})
    read, write = c.get('dma.read.bytes_completed'), c.get('dma.write.bytes_completed')
    if read is not None and write is not None:
        dbytes['pmu'] = read + write
        device['pmu'] = {'read': read, 'write': write, 'bytes': read + write, 'program': dbytes['program'],
                              'difference': None if dbytes['program'] is None else read + write - dbytes['program']}
        if result is not None:
            device['pmu'].update(program_read=result['dma']['read']['bytes'],
                                      program_write=result['dma']['write']['bytes'],
                                      read_difference=read - result['dma']['read']['bytes'],
                                      write_difference=write - result['dma']['write']['bytes'])
    device['intensity'] = _intensities({'model': flop_model, 'executed': flop_executed}, dbytes)
    device['intensity'].update(pmu=_div(flop_model, dbytes.get('pmu')),
                               pmu_executed=_div(flop_executed, dbytes.get('pmu')))
    device['catalog'] = {'per_dispatch': 'OI_per_dispatch = 2 W_model_atlas / Q_per_dispatch',
                         'program': 'OI_program = 2 W_model_atlas / Q_program',
                         'program_executed': 'OI_program_executed = 2 W_executed / Q_program',
                         'pmu': 'OI_pmu = 2 W_model_atlas / Q_pmu',
                         'pmu_executed': 'OI_pmu_executed = 2 W_executed / Q_pmu'}
    h_flop = sum(g['total']['flop'] for g in host)
    h_bytes = {m: sum(g['total']['bytes'][m] for g in host) for m in HOST_MODELS}
    totals = {'atlas': device, 'host': {'scope': 'host nodes of the graph: no Atlas DMA', 'flop': h_flop,
                                         'nodes': sum(g['count'] for g in host if g['op']), 'bytes': h_bytes,
                                         'vpu_ops': sum(g['total']['vpu_ops'] for g in host)}}
    if works:
        flop = (flop_model or 0) + h_flop
        q_ideal, q_unfused = (dbytes['compulsory'] or 0) + h_bytes['compulsory'], (dbytes['per_dispatch'] or 0) + h_bytes['touched']
        totals['workload'] = {'scope': 'whole workload: device calls and host nodes', 'flop': flop,
                              'bytes': {'compulsory': q_ideal, 'unfused': q_unfused},
                              'intensity': {'compulsory': _div(flop, q_ideal), 'unfused': _div(flop, q_unfused)},
                              'catalog': {'compulsory': 'OI_compulsory = 2 W_model / Q_compulsory',
                                          'unfused': 'OI_unfused = 2 W_model / Q_unfused'}}
    return totals


def _phase_totals(records, host, works):
    out = OrderedDict()
    for index, (work, count) in enumerate(works):
        out[work['workload'].get('phase') or f'phase{index}'] = {
            'count': count, 'device_dispatches': 0, 'flop_model': 0, 'flop_executed': 0,
            'bytes': dict.fromkeys(DEVICE_MODELS, 0), 'host_flop': 0, 'host_bytes': {'compulsory': 0, 'touched': 0}}
    for r in records:
        p = out.get(r['phase'])
        if p is not None:
            p['device_dispatches'] += 1
            for f in ('model', 'executed'):
                p[f'flop_{f}'] = _add(p[f'flop_{f}'], r['flop'][f])
            for m in DEVICE_MODELS:
                p['bytes'][m] = _add(p['bytes'][m], r['bytes'][m])
    for g in host:
        p = out.get(g['phase'])
        if p is not None:
            p['host_flop'] += g['total']['flop']
            for m in HOST_MODELS:
                p['host_bytes'][m] += g['total']['bytes'][m]
    for p in out.values():
        p['intensity'] = _intensities({'model': p['flop_model'], 'executed': p['flop_executed']}, p['bytes'])
        flop = (p['flop_model'] or 0) + p['host_flop']
        p['workload_intensity'] = {'compulsory': _div(flop,
                                                      (p['bytes']['compulsory'] or 0) + p['host_bytes']['compulsory']),
                                   'unfused': _div(flop,
                                                   (p['bytes']['per_dispatch'] or 0) + p['host_bytes']['touched'])}
    return out


def _consistency(checks, problems, totals, works, result, records):
    """The sums against the tools that compute the same totals another way."""
    d = totals['atlas']['bytes']
    if result is not None and d['program'] is not None:
        q, w, f = result['traffic']['program']['bytes'], 2 * result['census']['W_executed'], totals['atlas']['flop_executed']
        checks['sum program = Q_program'] = 'pass' if d['program'] == q else f'FAIL: {d["program"]:,} vs {q:,}'
        checks['sum executed FLOP = 2 W_executed'] = 'pass' if f == w else f'FAIL: {f:,} vs {w:,}'
    mismatch = [r['index'] for r in records if r.get('executed_mismatch')]
    if mismatch:
        checks['executed MACs per call'] = f'FAIL: graph padded MACs differ from the tiles at calls {mismatch[:5]}'
    if works and all(w.get('nodes') for w, _ in works):
        census, wl = graph_census(works), totals['workload']['bytes']
        for name, got, want in (('sum compulsory = Q_compulsory', wl['compulsory'],
                                 sum(c * traf.compulsory(w)['bytes'] for w, c in works)),
                                ('sum per_dispatch + touched = Q_unfused', wl['unfused'],
                                 sum(c * traf.unfused(w)['bytes'] for w, c in works)),
                                ('sum per_dispatch = Q_per_dispatch', d['per_dispatch'], census['Q_per_dispatch']),
                                ('sum model FLOP = 2 W_model_atlas', totals['atlas']['flop_model'],
                                 2 * census['W_model_atlas'])):
            checks[name] = 'pass' if got == want else f'FAIL: {got:,} vs {want:,}'
    m = totals['atlas'].get('pmu')
    if m and m['difference'] is not None:
        checks['PMU - program DMA bytes'] = f'{m["difference"]:+,} B'
    problems += [f'{name}: {value}' for name, value in checks.items()
                 if value.startswith('FAIL') and not any(p.startswith(name) for p in problems)]


def _n(value, spec=',.0f', width=0):
    return f'{"-":>{width}}' if value is None else f'{value:>{width}{spec}}'


def _ai(value, width=8):
    return f'{"-":>{width}}' if value is None else (f'{value:>{width}.4g}' if value < 1000 else f'{value:>{width},.0f}')


def _loads(g, role):
    l = (g.get('loads') or {}).get(role)
    if not l:
        return '-'
    a = l['actual']
    return f'{l["expected"]}/' + ('-' if a is None else f'{a:.0f}' if abs(a - round(a)) < 1e-9 else f'{a:.2f}')


def dispatch_text(result, top=12):
    """The printed report: the top groups by bytes, the totals, the host groups and the phases."""
    t = result['totals']
    d = t['atlas']
    lines = [f'platform   {result["platform"]}; tile {"x".join(map(str, result["tile"]))}; A, B '
             f'{result["formats"]["A"]}, C {result["formats"]["C"]}; K chunk {result["k_steps"] or "not split"} tile '
             f'matmuls per launch',
             'checks     ' + '; '.join(f'{k}: {v}' for k, v in result['checks'].items()),
             f'device     {d["dispatches"]:,} dispatches in {len(result["groups"])} groups'
             + (f', {d["launches"]:,} launches' if d.get('launches') else '') + '; bytes per dispatch (counted): '
             'once = operands and output once, expected = tiling formula, program = decoded DMA', '',
             f'{"group":30} {"phase":8} {"count":>5} {"MFLOP":>9} {"once B":>11} {"expected B":>11} {"program B":>11} '
             f'{"share":>6} {"A exp/act":>10} {"B exp/act":>10} {"seeds":>5} {"reload":>6} {"AI once":>8} '
             f'{"AI prog":>8} {"AI exec":>8}  why']
    for g in result['groups'][:top] if top else result['groups']:
        b, ai, share = g['bytes'], g['intensity'], g.get('share') or {}
        seeds = (g.get('loads') or {}).get('seed')
        name = g['label'] + (' ' + '/'.join(g['names'][:2]) if g['names'] and g['op'] else '')
        lines.append(
            f'{name[:30]:30} {",".join(g["phases"])[:8]:8} {g["count"]:>5,} '
            f'{_n(_div(g["flop"]["model"], 1e6), ",.1f", 9)} '
            f'{_n(b["once"], ",.0f", 11)} {_n(b["expected"], ",.0f", 11)} {_n(b["program"], ",.0f", 11)} '
            f'{_n(share.get("program", share.get("per_dispatch")), ".1%", 6)} {_loads(g, "A"):>10} '
            f'{("W" if g.get("b_kind") == "weight" else "B") + " " + _loads(g, "B"):>10} '
            f'{(f"{seeds["actual"]:.0f}" if seeds and seeds["actual"] is not None and seeds["expected"] else "-"):>5} '
            f'{_n(g["reload_factor"], ".3f", 6)} {_ai(ai["once"])} {_ai(ai["program"])} {_ai(ai["program_executed"])}  '
            f'{"; ".join(g["why"])}')
    if top and len(result['groups']) > top:
        lines.append(f'... {len(result["groups"]) - top} more groups in the JSON')
    lines += ['', 'totals (ratio of sums: sum(count x FLOP) / sum(count x bytes); never a mean of intensities)',
              f'  Atlas scope    FLOP model {_n(d["flop_model"])}, executed {_n(d["flop_executed"])}']
    names = {'compulsory': 'compulsory (first touch, Atlas share)', 'per_dispatch': 'per dispatch (Q_per_dispatch)',
             'once': 'once',
             'expected': 'expected (tiling formula)', 'expected_padded': 'expected, padded',
             'program': 'program (Q_program)', 'pmu': 'PMU (Q_pmu)'}
    ai = d['intensity']
    for m in (*DEVICE_MODELS, 'pmu'):
        if d['bytes'].get(m) is not None:
            extra = (f'  executed {_ai(ai["program_executed"], 0)} FLOP/B (OI_program_executed)' if m == 'program'
                     else f'  executed {_ai(ai["pmu_executed"], 0)} FLOP/B (OI_pmu_executed)' if m == 'pmu' else '')
            lines.append(f'  {names[m]:36} {d["bytes"][m]:>16,} B  model {_ai(ai.get(m), 0)} FLOP/B{extra}  '
                         f'[{KINDS[m]}]')
    m = d.get('pmu')
    if m:
        lines.append(f'  PMU DMA        read {m["read"]:,} B, write {m["write"]:,} B; program {_n(m["program"])} B; '
                     f'PMU - program {m["difference"]:+,} B')
    if 'workload' in t:
        w = t['workload']
        lines += [f'  whole workload FLOP {w["flop"]:,} (device {_n(d["flop_model"])} + host {t["host"]["flop"]:,})',
                  f'  {"compulsory, summed over phases":36} {w["bytes"]["compulsory"]:>16,} B  '
                  f'{_ai(w["intensity"]["compulsory"], 0)} FLOP/B (OI_compulsory)  [counted]',
                  f'  {"unfused (per dispatch + touched)":36} {w["bytes"]["unfused"]:>16,} B  '
                  f'{_ai(w["intensity"]["unfused"], 0)} FLOP/B (OI_unfused)  [estimated]']
    if result['host']:
        h = t['host']
        lines += ['', f'host       {h["nodes"]:,} graph nodes in {len(result["host"])} groups, no Atlas DMA: FLOP '
                      f'{h["flop"]:,}, element ops {h["vpu_ops"]:,}, first-touch {h["bytes"]["compulsory"]:,} B, '
                      f'touched {h["bytes"]["touched"]:,} B']
        for g in [g for g in result['host'] if g['flop']] + [g for g in result['host'] if not g['flop']][:5]:
            lines.append(f'  {g["label"][:40]:40} {g["phase"]:8} x{g["count"]:<5} FLOP {g["total"]["flop"]:>14,}  '
                         f'compulsory {g["total"]["bytes"]["compulsory"]:>13,} B  touched '
                         f'{g["total"]["bytes"]["touched"]:>13,} B'
                         f'  [host]')
    if len(result['phases']) > 1 or any(p['count'] > 1 for p in result['phases'].values()):
        lines += ['', 'phases (per-phase dispatch totals x phase count)']
        for name, p in result['phases'].items():
            pi = p['intensity']
            lines.append(f'  {name:14} x{p["count"]:<3} {p["device_dispatches"]:>5} device dispatches  FLOP '
                         f'{_n(p["flop_model"])}  per dispatch {_n(p["bytes"]["per_dispatch"])} B '
                         f'({_ai(pi["per_dispatch"], 0)} FLOP/B)  '
                         f'program {_n(p["bytes"]["program"])} B ({_ai(pi["program"], 0)} model, '
                         f'{_ai(pi["program_executed"], 0)} executed FLOP/B)  whole-phase compulsory '
                         f'{_ai(p["workload_intensity"]["compulsory"], 0)} FLOP/B')
    if result['problems']:
        lines += [''] + ['problem    ' + p for p in result['problems']]
    return '\n'.join(lines)
