"""Measurements: Atlas tile PMU readouts, run receipts, region traces and npu_model statistics.

Every measurement is normalized to one dict (schema `atlas.perf.measurement`):

    {schema, source, platform, cycles, window, counters: {pmu name: value}, regions: [...], provenance}

`cycles` is the host window `C`: the Shuttle `rdcycle` delta around `merlin_deployment_run()` that the
deployment harness prints as `ATLAS STATUS <rc> CYCLES <n>` (atlas-mlir `deployment_link.py`). The host
and the Atlas tile share the 500 MHz system-bus clock, so these are Atlas cycles. The harness clears and
enables the PMU immediately before that span and disables it immediately after, so the counters cover the
same window. PMU `event` counters only advance while Atlas execution is enabled (`execRun`); `alwaysEvent`
counters (all DMA and IMEM events, and `core.instructions_retired`) advance whenever the PMU is enabled (atlas-npu
`AtlasCore.scala`). `identities` lists what a complete readout must satisfy and `window_check` compares the PMU span
with `C`.
"""

import hashlib
import json
import re
from pathlib import Path

from . import platform as _platform

SCHEMA = 'atlas.perf.measurement'
HEADER = 'pmu/tile_pmu_platform.h'      # the generated event list: an id in platforms/rtl-sources.json
_EVENT = re.compile(r'X\((\w+), (\d+), "([^"]+)", "([^"]+)"\)')
_STATUS = re.compile(r'^(\w+) STATUS (-?\d+) CYCLES (\d+)\s*$')
_PMU = re.compile(r'^(\w+) PMU (\S+) (\d+)\s*$')
_HASH = re.compile(r'^(\w+) HASH (\S+) (\S+) ([0-9a-f]{64})\s*$')
# Trace markers carry any tag: TL100 FireSim harnesses print `TL100 TRACE ...`, a board or RTL-sim harness may print
# `ATLAS TRACE ...`. They are read whatever the status tag is.
_TRACE = re.compile(r'^(\w+) TRACE REGION (\d+) CYCLE (\d+)\s*$')
_STAGE = re.compile(r'^(\w+) TRACE ([A-Z_]+) CYCLE (\d+)\s*$')


def events(header=None):
    """The PMU event list generated from this elaboration: [{id, symbol, name, unit}] in id order. It is read from the
    header `tile_pmu_platform.h` (a file path, or by default its RTL source: see platform.resolve)."""
    text = Path(header).read_text() if header else _platform.source_text(HEADER)
    header = header or HEADER
    found = [{'id': int(i), 'symbol': s, 'name': n, 'unit': u} for s, i, n, u in _EVENT.findall(text)]
    if [e['id'] for e in found] != list(range(len(found))):
        raise ValueError(f'{header}: event ids are not 0..{len(found) - 1}')
    return found


def units(header=None):
    return {e['name']: e['unit'] for e in events(header)}


def _provenance(path):
    data = Path(path).read_bytes()
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def parse_uart(text, tag='ATLAS'):
    """Parse a guest UART log. Returns {status, cycles, counters, hashes, regions, stages, complete, statuses,
    trace_tags}.

    `regions` are `<TAG> TRACE REGION n CYCLE c` markers (region n starts at cycle c); `stages` are the
    harness's other `<TAG> TRACE <STAGE> CYCLE c` markers, such as BOUND and PROGRAM_RETURNED. Trace markers are
    read with any tag (`TL100`, `ATLAS`, ...); `trace_tags` lists the ones seen. `statuses` holds every
    `<tag> STATUS` line in order; `status` and `cycles` are the last one's."""
    out = {'status': None, 'cycles': None, 'counters': {}, 'hashes': [], 'regions': [], 'stages': {},
           'complete': False, 'statuses': [], 'trace_tags': []}
    for line in text.splitlines():
        line = line.strip()
        if (m := _STATUS.match(line)) and m.group(1) == tag:
            out['status'], out['cycles'] = int(m.group(2)), int(m.group(3))
            out['statuses'].append({'status': out['status'], 'cycles': out['cycles']})
        elif (m := _PMU.match(line)) and m.group(1) == tag:
            out['counters'][m.group(2)] = int(m.group(3))
        elif (m := _HASH.match(line)) and m.group(1) == tag:
            out['hashes'].append({'name': m.group(2), 'role': m.group(3), 'sha256': m.group(4)})
        elif m := _TRACE.match(line):
            out['regions'].append({'region': int(m.group(2)), 'cycle': int(m.group(3))})
            out['trace_tags'] += [m.group(1)] if m.group(1) not in out['trace_tags'] else []
        elif m := _STAGE.match(line):
            out['stages'][m.group(2)] = int(m.group(3))
            out['trace_tags'] += [m.group(1)] if m.group(1) not in out['trace_tags'] else []
        elif line == f'{tag} COMPLETE':
            out['complete'] = True
    return out


def bank_sum(counters, unit, what):
    """Sum of one per-bank counter over the banks of `unit` (vmem or mreg), e.g. bank_sum(c, 'vmem', 'read_cycles')."""
    return sum(v for k, v in counters.items() if k.startswith(f'{unit}.bank_') and k.endswith(f'.{what}'))


def _facts(platform):
    """The platform numbers the identities use: rows per LSU command, LSU busy cycles per command, the busy cycles of
    one isolated matmul per MXU, the cycles of one push or pop and of one transpose."""
    from . import platform as plat
    p = plat.load(platform or 'tl100') if isinstance(platform, (str, type(None))) else platform
    value = lambda key, default: plat.value(p, key, default)
    rows = value('mreg.rows', 32)
    return {'rows': rows, 'beat': value('dma.beat_bytes', 32), 'lsu_busy': value('lsu.busy_cycles', rows + 2),
            'mxu_busy': {'mxu0': value('mxu.matmul_busy_cycles_mxu0', None),
                         'mxu1': value('mxu.matmul_busy_cycles_mxu1', None)},
            'data': value('mxu.tile_cycles', rows), 'xlu': value('xlu.transpose_cycles', None)}


def identities(counters, platform=None):
    """Every identity a complete PMU readout must satisfy, with no program or census needed:
    [{name, holds, lhs, rhs, relation, affects, describe}]. `affects` lists the symbol prefixes (`pmu.<unit>.`) whose
    metrics a failure makes inconsistent. They hold exactly on every recorded TL100 run (K32, K64, TinyLlama and the
    pmu_check program). A failure means a dropped command, a transaction crossing the window edge, a gating loss or
    an illegal bank conflict."""
    c, f = counters, _facts(platform)
    rows, out = f['rows'], []

    def add(name, lhs, rhs, affects, describe, relation='=='):
        holds = lhs == rhs if relation == '==' else lhs <= rhs
        out.append({'name': name, 'holds': holds, 'lhs': lhs, 'rhs': rhs, 'relation': relation,
                    'affects': list(affects), 'describe': describe})

    for d in ('read', 'write'):
        add(f'dma.{d}.bytes_completed = {f["beat"]} x dma.{d}.transactions_completed', c[f'dma.{d}.bytes_completed'],
            f['beat'] * c[f'dma.{d}.transactions_completed'], ('pmu.dma.',), 'every DMA transaction is one 32 B beat')
        buckets = sum(v for k, v in c.items() if k.startswith(f'dma.{d}.latency_') and not k.endswith('_sum'))
        add(f'dma.{d} latency histogram sums to transactions_completed', buckets,
            c[f'dma.{d}.transactions_completed'], ('pmu.dma.',), 'every completed transaction lands in one bucket')
        add(f'dma.{d}.transactions_issued = dma.{d}.transactions_completed', c[f'dma.{d}.transactions_issued'],
            c[f'dma.{d}.transactions_completed'], ('pmu.dma.',),
            'window edge: no transaction is still in flight when the PMU stops')
    add('dma.beats_completed = read + write transactions', c['dma.beats_completed'],
        c['dma.read.transactions_completed'] + c['dma.write.transactions_completed'], ('pmu.dma.',),
        'a beat completes as a read or a write')
    add('dma.beats_issued = dma.beats_completed', c['dma.beats_issued'], c['dma.beats_completed'], ('pmu.dma.',),
        'window edge: every issued beat completed inside the window')
    add('dma.response_wait_beat_cycles = read + write latency sums', c['dma.response_wait_beat_cycles'],
        c['dma.read.latency_cycles_sum'] + c['dma.write.latency_cycles_sum'], ('pmu.dma.',),
        'Little\'s law as an identity: in-flight beats summed over cycles equal the summed latencies (DMA.scala: '
        'in flight rises the cycle after A fires and falls the cycle after D fires; MemoryPerf latency = D - A). It '
        'fails only when a transaction crosses the window edge')
    add('dma.fence_wait_cycles <= dma.active_cycles', c['dma.fence_wait_cycles'], c['dma.active_cycles'],
        ('pmu.dma.',), 'the core waits on a fence only while a DMA command is live', '<=')
    for unit in ('mxu0', 'mxu1', 'vpu', 'xlu'):
        key = f'{unit}.compute_cycles' if unit.startswith('mxu') else f'{unit}.active_cycles'
        add(f'{key} <= core.run_cycles', c[key], c['core.run_cycles'], (f'pmu.{unit}.',),
            'event counters are gated by execRun', '<=')
    for path, lines, rows_key, cmd in (('vload', 'vload_lines_issued', 'vload_rows_written', 'vload_commands'),
                                       ('vstore', 'vstore_lines_written', 'vstore_rows_read', 'vstore_commands')):
        add(f'lsu.{lines} = {rows} x lsu.{cmd}', c[f'lsu.{lines}'], rows * c[f'lsu.{cmd}'], ('pmu.lsu.',),
            f'a {path.upper()} moves one {rows}-row register')
        add(f'lsu.{rows_key} = lsu.{lines}', c[f'lsu.{rows_key}'], c[f'lsu.{lines}'], ('pmu.lsu.',),
            'one MREG row per VMEM line')
        add(f'lsu.{path}_active_cycles = {f["lsu_busy"]} x lsu.{cmd}', c[f'lsu.{path}_active_cycles'],
            f['lsu_busy'] * c[f'lsu.{cmd}'], ('pmu.lsu.',),
            f'the LSU accepts a command only when idle and is busy {f["lsu_busy"]} cycles per command (LSU.scala), so '
            'a shortfall is a dropped command')
    add('sum vmem.bank_NN.write_cycles = dma.read.transactions_completed + lsu.vstore_lines_written',
        bank_sum(c, 'vmem', 'write_cycles'), c['dma.read.transactions_completed'] + c['lsu.vstore_lines_written'],
        ('pmu.vmem.', 'pmu.dma.'), 'DMA reads and VSTOREs are the only VMEM writers in the window. VMEM bank '
        'counters are gated by execRun and DMA counters are always on, so a beat landing outside execRun breaks it')
    add('sum vmem.bank_NN.read_cycles = dma.write.transactions_completed + lsu.vload_lines_issued',
        bank_sum(c, 'vmem', 'read_cycles'), c['dma.write.transactions_completed'] + c['lsu.vload_lines_issued'],
        ('pmu.vmem.', 'pmu.dma.'), 'DMA writes and VLOADs are the only VMEM readers in the window')
    add('sum vmem.bank_NN.contended_cycles = dma.vmem_stall_cycles', bank_sum(c, 'vmem', 'contended_cycles'),
        c['dma.vmem_stall_cycles'], ('pmu.vmem.',),
        'error flag: VMEM contention the DMA stalls do not explain is an LSU-LSU conflict (illegal) or a host access')
    add('sum mreg.bank_NN.*_contended_cycles = 0', bank_sum(c, 'mreg', 'read_contended_cycles')
        + bank_sum(c, 'mreg', 'write_contended_cycles'), 0, ('pmu.mreg.',),
        'error flag: an MREG bank conflict is asserted illegal (MregFile.scala) and the losing port\'s access is lost')
    add('imem.load_overlap_cycles = imem.host_write_words_while_running', c['imem.load_overlap_cycles'],
        c['imem.host_write_words_while_running'], ('pmu.imem.',),
        'both counters are wired to the same signal (AtlasCore.scala): one is a duplicate')
    for unit in ('mxu0', 'mxu1'):
        add(f'{unit}.data_cycles <= {f["data"]} x {unit}.commands', c[f'{unit}.data_cycles'],
            f['data'] * c[f'{unit}.commands'], (f'pmu.{unit}.',),
            f'a push or pop holds the data path {f["data"]} cycles and a matmul none', '<=')
        if f['mxu_busy'][unit]:
            add(f'{unit}.compute_cycles <= {f["mxu_busy"][unit]} x {unit}.commands', c[f'{unit}.compute_cycles'],
                f['mxu_busy'][unit] * c[f'{unit}.commands'], (f'pmu.{unit}.',),
                f'an isolated matmul keeps computeBusy high {f["mxu_busy"][unit]} cycles; overlap only shortens it',
                '<=')
    if f['xlu']:
        add(f'xlu.active_cycles = {f["xlu"]} x xlu.commands', c['xlu.active_cycles'], f['xlu'] * c['xlu.commands'],
            ('pmu.xlu.',), 'the XLU accepts a transpose only when idle and holds it a fixed number of cycles')
    return out


def check_counters(counters, header=None, platform=None):
    """Problems with a PMU readout: missing or unknown names, then every failing identity (`identities`)."""
    names = [e['name'] for e in events(header)]
    problems = [f'missing counter {n}' for n in names if n not in counters]
    problems += [f'unknown counter {n}' for n in counters if n not in names]
    if problems:
        return problems
    return [f'{i["name"]}: {i["lhs"]:,} {"vs" if i["relation"] == "==" else "above"} {i["rhs"]:,} ({i["describe"]})'
            for i in identities(counters, platform) if not i['holds']]


def window_check(measurement, slack=1024):
    """The PMU span against the host window: `0 <= imem.observation_cycles - C < slack`. The harness enables the
    PMU just before the first rdcycle and disables it just after the second, each a fenced MMIO write, so the PMU
    sees a few cycles more than C (32 on K32 and TinyLlama, 516 on K64). None when it cannot be checked."""
    counters, cycles = measurement.get('counters') or {}, measurement.get('cycles')
    if cycles is None or 'imem.observation_cycles' not in counters:
        return None
    gap = counters['imem.observation_cycles'] - cycles
    return {'gap': gap, 'holds': 0 <= gap < slack,
            'describe': f'imem.observation_cycles - C = {gap:,} (expected 0 <= gap < {slack})'}


_LISTING = re.compile(r'^\s*pmu\s+(\d+)\s+(\S+)\s+(\d+)\s+\S')
_LISTING_TOTAL = re.compile(r'^PMU: (\d+) of (\d+) counters non-zero')
_ATLAS_CSRS = re.compile(r'Atlas: result=(-?\d+) .*instret=(\d+) cycles=(\d+)')


def parse_listing(text, header=None):
    """The tile PMU listing of the image owner's `pmu_check` program: `  pmu <id> <name> <value> <unit>` for each
    non-zero counter, then `PMU: <n> of <count> counters non-zero`. Returns {counters (every name, zero-filled when the
    total line confirms the listing is complete), nonzero, count, complete, atlas: {result, instret, cycles}}. The
    listing has no host window, so `C` is unknown; only the PMU span (`imem.observation_cycles`) is."""
    names = [e['name'] for e in events(header)]
    found, total, atlas = {}, None, None
    for line in text.splitlines():
        if m := _LISTING.match(line):
            if names[int(m.group(1))] != m.group(2):
                raise ValueError(f'pmu listing: counter {m.group(1)} is {m.group(2)}, the header says '
                                 f'{names[int(m.group(1))]}')
            found[m.group(2)] = int(m.group(3))
        elif m := _LISTING_TOTAL.match(line.strip()):
            total = (int(m.group(1)), int(m.group(2)))
        elif m := _ATLAS_CSRS.search(line):
            atlas = {'result': int(m.group(1)), 'instret': int(m.group(2)), 'cycles': int(m.group(3))}
    complete = total == (len(found), len(names))
    counters = {n: found.get(n, 0) for n in names} if complete else found
    return {'counters': counters, 'nonzero': len(found), 'count': len(names), 'complete': complete, 'atlas': atlas}


def measurement(source, *, platform, cycles, counters=None, regions=None, provenance=None, window=None, **extra):
    m = {'schema': SCHEMA, 'source': source, 'platform': platform, 'cycles': cycles,
         'window': window or 'host rdcycle delta around merlin_deployment_run(); PMU enabled over the same span',
         'counters': counters or {}, 'regions': regions or [], 'provenance': provenance or []}
    m.update(extra)
    return m


def from_receipt(path):
    """A Merlin/atlascc TL100 run receipt (`check_tl100_run.py` output)."""
    data = json.loads(Path(path).read_text())
    counters = {name: entry['value'] for name, entry in data.get('pmu', {}).items()}
    hardware = data.get('hardware', {})
    return measurement('firesim', platform='tl100', cycles=data['guest_cycles'], counters=counters,
                       provenance=[_provenance(path)], status=data.get('status'), elf_sha256=data.get('elf_sha256'),
                       hardware=hardware, firesim=data.get('firesim'))


def from_uart(path, platform='tl100', tag='ATLAS'):
    """A raw guest UART log (FireSim `uartlog` or a board console capture)."""
    parsed = parse_uart(Path(path).read_text(errors='replace'), tag)
    if parsed['cycles'] is None and not parsed['regions']:
        raise ValueError(f'{path}: no "{tag} STATUS" line and no region trace')
    return measurement('firesim' if platform == 'tl100' else platform, platform=platform, cycles=parsed['cycles'],
                       counters=parsed['counters'], regions=parsed['regions'], provenance=[_provenance(path)],
                       status=parsed['status'], complete=parsed['complete'], hashes=parsed['hashes'],
                       stages=parsed['stages'])


def from_npu_model(path):
    """npu_model statistics emitted by `atlascc.perf.npu_model_stats` (schema atlas.perf.npu_model)."""
    data = json.loads(Path(path).read_text())
    if data.get('schema') != 'atlas.perf.npu_model':
        raise ValueError(f'{path}: not an atlas.perf.npu_model file')
    dma = data.get('dma', {})
    # npu_model's DMA bytes have the PMU's meaning (payload completed between DRAM and VMEM), so they fill the
    # same two counters; nothing else is mapped, because npu_model's unit busy differs from the RTL's.
    counters = {'dma.read.bytes_completed': dma['read_bytes'], 'dma.write.bytes_completed': dma['write_bytes']} \
        if 'read_bytes' in dma else {}
    return measurement('npu-model', platform='npu-model', cycles=data['cycles'], counters=counters,
                       provenance=[_provenance(path)], window=data.get('window', 'whole program'),
                       launches=data.get('launches', {}), dma=dma, census=data.get('census'),
                       speed_of_light=data.get('speed_of_light'), program=data.get('program'))


def load(path, platform=None):
    """Load any supported measurement file and normalize it."""
    path = Path(path)
    if path.suffix == '.json':
        data = json.loads(path.read_text())
        if data.get('schema') == SCHEMA:
            return data
        if data.get('schema') == 'atlas.perf.npu_model':
            return from_npu_model(path)
        if 'guest_cycles' in data and 'pmu' in data:
            return from_receipt(path)
        raise ValueError(f'{path}: unrecognized measurement JSON')
    return from_uart(path, platform or 'tl100')


def region_windows(regions, end_cycle=None):
    """Turn a region trace [{region, cycle}] into windows [{first, next, start, end, cycles}].

    Each trace line marks the cycle at which region `n` started; a window runs to the next marker
    (or `end_cycle`, normally the PROGRAM_RETURNED stage marker, which closes the last window)."""
    marks = sorted(regions, key=lambda r: r['cycle'])
    out = []
    for i, mark in enumerate(marks):
        end = marks[i + 1]['cycle'] if i + 1 < len(marks) else end_cycle
        if end is None:
            break
        nxt = marks[i + 1]['region'] if i + 1 < len(marks) else None
        out.append({'first': mark['region'], 'next': nxt, 'start': mark['cycle'], 'end': end,
                    'cycles': end - mark['cycle']})
    return out
