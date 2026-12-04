"""Evaluate the metric catalog for one window: platform + work + traffic + census + measurement.

`evaluate()` is the only place utilization numbers are computed. It builds the symbol context the catalog uses
(see `catalog.py`), evaluates every entry, checks that the inputs belong together (`consistency`), and labels each
result with the evidence its inputs carry, a closed set (`KINDS`; any other label raises):

    measured     FPGA cycles and PMU counters from a run receipt or UART log; a bandwidth with its probe's receipt
    simulated    npu_model cycles and parameters, RTL simulation
    counted      exact counts from the FX graph or the compiled program (MACs, element ops, bytes, launches)
    derived      computed from RTL sources and counts only (peaks, roofs)
    estimated    a model with assumptions: Q_unfused, Q_vmem_estimate, an assumed placement, batch-scaled work, a bandwidth
                 without a receipt
    recorded     a value copied from a record, not read from its source (`--use-recorded`)

A value's `kind` is the weakest among its inputs, ranked estimated < recorded < simulated < measured < derived <
counted. A metric whose inputs are missing is `unavailable` with the reason. A metric whose inputs contradict each
other (a census that cannot have produced the run, a PMU readout that breaks an identity, a ratio above 1) is
`inconsistent`: its value is kept for diagnosis, the reason is given, and the run is listed in `problems`. Every
bound-like value (an `attainable` entry, a reference rate) also carries a `role`: `bound`, `estimate` or
`reference`.

Windows. `C_run` is the host rdcycle span around `merlin_deployment_run()`. `C_atlas` (Atlas-active) is
`pmu.core.run_cycles`. `C_kernel` (kernel) is `pmu.core.run_cycles` when the compiled program shows the window makes
exactly one device call; otherwise kernel scope is refused. Each result names the window it divides by.

The result also carries `units` (busy next to utilization per unit), `scope` (the level the window is reported
at), `windows`, `attainable` (bounds and estimates per traffic model and DRAM roof, in workload or Atlas scope;
`attainable_unavailable` says why the others are missing), `reference_rates` (observed rates that are not roofs) and
`consistency`.
"""

import textwrap

from . import catalog as cat
from . import platform as plat
from . import pmu as pmu_
from . import traffic as traf

SCHEMA = 'atlas.perf.metrics'
SCOPES = ('application', 'phase', 'kernel')
ATTAINABLE_TRAFFIC = ('compulsory', 'compulsory_per_phase', 'vmem_estimate', 'unfused', 'program_pattern',
                      'per_dispatch', 'program')
ATLAS_TRAFFIC = ('per_dispatch', 'program')
ESTIMATE_TRAFFIC = ('vmem_estimate', 'unfused', 'program_pattern')
"""Traffic models that are schedule estimates: their attainable rows are estimates, never bounds."""
LATENCY_BUCKETS = ('0_15', '16_31', '32_63', '64_127', '128_255', '256_511', '512_1023', '1024_plus')
KINDS = ('estimated', 'recorded', 'simulated', 'measured', 'derived', 'counted')
"""The evidence kinds, weakest first; a value's kind is the weakest among its inputs."""
WORK_SIDE = ('W_', 'V_', 'Q_', 'T_sol', 'launches', 'calls', 'N_vload', 'N_vstore', 'N_xlu', 'N_instr', 'N_cmd',
             'T_vpu_issued')
MXU0_CAVEAT = ('MXU0 (systolic array) reaches its peak only with alternating accumulators: a matmul on the accumulator '
               'another is filling waits for the registered row-0 writeback, a 64-cycle stride '
               '(mxu.sa_same_accumulator_stride), so a single accumulator chain (a K loop with M <= 32) runs at 50 % '
               'of the MXU0 peak (read from SystolicArraySequencer.scala, not measured on a run). MXU1 sustains its '
               'peak on one accumulator')

VPU_SYMBOLS = ('V_model_1', 'V_model_2', 'V_model_r', 'P_vpu', 'P_vpu2', 'P_vpu_red')
V_ATLAS = ('V_model_atlas.1', 'V_model_atlas.2', 'V_model_atlas.r')
V_EXECUTED = ('V_executed.1', 'V_executed.2', 'V_executed.r')


def vpu_cycles(ctx, prefix='V_model_', sep=''):
    """Peak-equivalent VPU cycles of element ops (`catalog.vpu_cycles`) from a context: `prefix`/`sep` select the graph
    (`V_model_1`), Atlas (`V_model_atlas.1`) or executed (`V_executed.1`) counts."""
    return cat.vpu_cycles({k: v[0] for k, v in ctx.items()}, prefix, sep)


def _status_evidence(status):
    """The evidence kind of a platform status (platform.STATUS_ORDER)."""
    return {'rtl': 'derived', 'derived': 'derived', 'software': 'derived', 'model': 'simulated', 'measured': 'measured',
            plat.RECORDED: 'recorded', 'unconfirmed': 'estimated'}[status]


PLATFORM_SYMBOLS = (
    ('P_mxu2', 'mxu.peak_macs_per_cycle'), ('P_mxu1', 'mxu.peak_macs_per_cycle_each'),
    ('P_vpu', 'vpu.peak_ops_per_cycle'), ('P_vpu2', 'vpu.peak_binary_ops_per_cycle'),
    ('P_vpu_red', 'vpu.peak_reduction_ops_per_cycle'), ('B_link_raw', 'dram.link_raw_bytes_per_cycle'),
    ('B_link_framed_read', 'dram.link_read_bytes_per_cycle'), ('B_link_framed_write',
                                                               'dram.link_write_bytes_per_cycle'),
    ('B_vmem', 'vmem.lsu_bytes_per_cycle'), ('B_vload', 'lsu.vload_bytes_per_cycle'),
    ('B_vstore', 'lsu.vstore_bytes_per_cycle'), ('link.ratio', 'serial_tl.core_cycles_per_link_cycle'),
    ('link.msg', 'serial_tl.message_link_cycles'), ('link.hdr', 'serial_tl.header_link_cycles'),
    ('tile_macs', 'mxu.tile_macs'), ('line', 'vmem.line_bytes'),
)
FACT_SYMBOLS = (
    ('T_lsu', 'lsu.vload_cycles'), ('T_vstore', 'lsu.vstore_cycles'), ('T_lsu_busy', 'lsu.busy_cycles'),
    ('T_xlu', 'xlu.transpose_cycles'), ('T_xlu_busy', 'xlu.busy_cycles'), ('beat', 'dma.beat_bytes'),
    ('N_hub', 'coherence.broadcast_trackers'),
    ('N_banks.vmem', 'vmem.banks'), ('N_banks.mreg', 'mreg.banks'),
    ('L.mxu0', 'mxu.matmul_busy_cycles_mxu0'), ('L.mxu1', 'mxu.matmul_busy_cycles_mxu1'),
    ('T_tile', 'mxu.tile_cycles'),
)
MEASURED_SYMBOLS = (('L_unloaded', 'dma.unloaded_round_trip_cycles'),)
"""Platform measurements (a probe run with its receipt) that some metrics need; unavailable until recorded. The
round trip also gives L_unloaded_read and L_unloaded_write."""
CENSUS_SYMBOLS = ('W_executed', 'W_model_host', 'W_executed.mxu0', 'W_executed.mxu1', 'W_model.mxu0', 'W_model.mxu1',
                  'W_model_atlas',
                  'W_padded_atlas', *V_ATLAS, *V_EXECUTED)
PROGRAM_SYMBOLS = (('N_vload', 'vload_commands'), ('N_vstore', 'vstore_commands'), ('N_xlu', 'xlu_commands'),
                   ('N_instr', 'instructions_retired'), ('N_cmd', 'unit_commands'), ('T_vpu_issued',
                                                                                     'vpu_paired_cycles'))


def sustained_evidence(sustained):
    """(value, evidence) of a sustained DRAM bandwidth: a dict {value, receipt} or a platform measurement is
    `measured` only with a receipt (a probe run); a bare number is `estimated`."""
    if isinstance(sustained, dict):
        value = sustained.get('value')
        return (value, 'measured' if sustained.get('receipt') else 'estimated') if value is not None else (None, None)
    return (float(sustained), 'estimated') if sustained is not None else (None, None)


def context(platform, work=None, traffic=None, census=None, measurement=None, sustained_bandwidth=None,
            scope='application'):
    """Symbol table {symbol: (value, evidence)} for one window."""
    ctx = {}

    def put(symbol, value, evidence):
        if value is not None:
            ctx[symbol] = (value, evidence)

    d = plat.derived(platform)
    for symbol, name in PLATFORM_SYMBOLS:
        entry = d.get(name)
        if entry and entry['value'] is not None:
            put(symbol, entry['value'], _status_evidence(entry['status']))
    for symbol, key in FACT_SYMBOLS:
        fact = platform['facts'].get(key) or {}
        put(symbol, fact.get('value'), _status_evidence(fact.get('status', 'unconfirmed')))
    for symbol, quantity in MEASURED_SYMBOLS:
        m = next((m for m in platform['measurements'] if m.get('quantity') == quantity and m.get('receipt')), None) or {}
        put(symbol, m.get('value'), 'measured')
        for direction in ('read', 'write'):
            put(f'{symbol}_{direction}', m.get(direction), 'measured')
    if platform['kind'] == 'model':
        for symbol, name in (('B_dram_model_read', 'dram.model_read_bytes_per_cycle'),
                             ('B_dram_model_write', 'dram.model_write_bytes_per_cycle')):
            entry = d.get(name)
            if entry and entry['value'] is not None:
                put(symbol, entry['value'], _status_evidence(entry['status']))
    core = platform['facts'].get('clock.core_hz', {})
    put('f', core.get('value'), _status_evidence(core.get('status', 'unconfirmed')))
    sustained = sustained_bandwidth
    if sustained is None:
        sustained = next((m for m in platform['measurements'] if m.get('quantity') == 'dram.sustained_bytes_per_cycle'
                          and m.get('value') is not None), None)
    if sustained is not None:
        value, evidence = sustained_evidence(sustained)
        put('B_sustained', value, evidence)
        if isinstance(sustained, dict) and value is not None:
            put('B_sustained_read', sustained.get('read'), evidence)
            put('B_sustained_write', sustained.get('write'), evidence)
            if sustained.get('description'):
                ctx['B_sustained.basis'] = (sustained['description'], evidence)
    elif platform['kind'] == 'model' and 'B_dram_model_read' in ctx:
        # npu_model's read and write paths are separate, so the larger curve peak bounds any mix from above.
        put('B_sustained', max(ctx['B_dram_model_read'][0], ctx.get('B_dram_model_write', ctx['B_dram_model_read'])[0]),
            'simulated')
        ctx['B_sustained.basis'] = ('upper bound from npu_model parameters: the larger of its read and write curve '
                                    'peaks',
                              'simulated')

    if work is not None:
        # batch-scaled work is derived from the batch-1 graph: an estimate, never a count
        exact = 'estimated' if (work.get('workload') or {}).get('batch_scaled') else 'counted'
        t = work['totals']
        put('W_model', t['macs'], exact)
        put('W_padded', t['padded_macs'], exact)
        ops = t['vpu_ops']
        put('V_model_1', ops.get('unary', 0) + ops.get('transcendental', 0), exact)
        put('V_model_2', ops.get('binary', 0), exact)
        put('V_model_r', ops.get('reduction', 0), exact)
        if traffic is None and work.get('nodes'):
            traffic = traf.traffic(work)
    else:
        exact = 'counted'
    if traffic is not None:
        for name, model in traffic.items():
            kind = 'estimated' if exact == 'estimated' and name not in ATLAS_TRAFFIC else model['kind']
            put(f'Q_{name}', model['bytes'], kind)
            put(f'Q_{name}_read', model.get('read_bytes'), kind)
            put(f'Q_{name}_write', model.get('write_bytes'), kind)
    if census is not None:
        evidence, of = census.get('evidence', 'counted'), census.get('evidence_of') or {}
        for key in CENSUS_SYMBOLS:
            put(key, census.get(key), of.get(key, evidence))
        for symbol, key in (('Q_per_dispatch', 'Q_per_dispatch'), ('Q_per_dispatch_padded', 'Q_per_dispatch_padded')):
            for suffix in ('', '_read', '_write'):
                put(symbol + suffix, census.get(key + suffix), of.get(key, evidence))
        put('Q_partial_sums', census.get('Q_partial_sums'), of.get('Q_partial_sums', 'counted'))
        put('launches', census.get('launches_recorded'), 'counted')
        put('calls', census.get('calls'), 'counted')
        for symbol, key in PROGRAM_SYMBOLS:
            put(symbol, (census.get('program') or {}).get(key), 'counted')
        if census.get('launch_profile'):
            ctx['launch_profile'] = (census['launch_profile'], 'counted')
    if measurement is not None:
        _measurement_symbols(ctx, put, measurement, scope)
    _device_element_ops(ctx)
    roof = _sustained_roof(ctx)
    resident_kernel = scope == 'kernel' and ctx.get('resident', (False,))[0]
    compulsory = 'compulsory' if 'Q_compulsory' in ctx else 'compulsory_per_phase'
    for name, traffic_model in (('T_sol_overlap', compulsory), ('T_sol_vmem_estimate', 'vmem_estimate')):
        if f'Q_{traffic_model}' not in ctx or (roof is None and not resident_kernel):
            continue
        # a resident kernel window loads its operands from VMEM: the LSU term stays, the DRAM term does not apply
        entry = _bound(ctx, 'workload', traffic_model, None if resident_kernel else roof)
        if entry is not None and 'cycles' in entry:
            put(name, entry['cycles'][entry['bound']], tuple(entry['evidence']))
            ctx[f'{name}.bound'] = (entry['bound'], 'derived')
            ctx[f'{name}.parts'] = (entry['cycles'], 'derived')
    return ctx


def _measurement_symbols(ctx, put, measurement, scope):
    problem = measurement_problem(measurement)
    if problem:
        ctx['measurement.problem'] = (problem, 'measured')
        return
    counters = measurement.get('counters', {})
    if measurement.get('source') == 'npu-model':
        # npu_model simulates the device program alone: its cycles are an Atlas-active window, never the host span C_run
        put('C_atlas', measurement.get('cycles'), 'simulated')
        ctx['C_atlas.basis'] = ('npu_model simulates the device program alone', 'simulated')
        for name, value in counters.items():
            put(f'pmu.{name}', value, 'simulated')
        if measurement.get('speed_of_light'):
            ctx['sim.speed_of_light'] = (measurement['speed_of_light'], 'simulated')
        for key, value in (measurement.get('overlap') or {}).items():
            put(f'sim.overlap.{key}', value, 'simulated')
        if scope == 'kernel' and 'C_atlas' in ctx:
            put('C_kernel', ctx['C_atlas'][0], 'simulated')
            ctx['C_kernel.basis'] = ('npu_model simulates the device program alone: its window is the kernel window',
                                'simulated')
        return
    evidence = 'measured'
    put('C_run', measurement.get('cycles'), evidence)
    if measurement.get('window_override'):
        ctx['pmu.withheld'] = ('the PMU counters cover the whole run, not the window given with --window-cycles',
                               evidence)
        counters = {}
    for name, value in counters.items():
        put(f'pmu.{name}', value, evidence)
    if 'core.run_cycles' in counters:
        put('C_atlas', counters['core.run_cycles'], evidence)
    if all(k in counters for k in ('dma.commands', 'dma.beats_issued', 'imem.host_write_words')):
        put('resident', counters['dma.commands'] == 0 and counters['dma.beats_issued'] == 0
            and counters['imem.host_write_words'] == 0, evidence)
    if all(k in counters for k in ('dma.read.transactions_issued', 'dma.read.bytes_completed')):
        put('inputs_resident', counters['dma.read.transactions_issued'] == 0
            and counters['dma.read.bytes_completed'] == 0, evidence)
    if scope != 'kernel':
        return
    calls = ctx.get('calls', (None,))[0]
    if measurement.get('kernel_cycles') is not None:
        put('C_kernel', measurement['kernel_cycles'], evidence)
        ctx['C_kernel.basis'] = ('region markers around the device call', evidence)
    elif 'C_atlas' not in ctx:
        ctx['C_kernel.problem'] = ('kernel scope needs pmu.core.run_cycles (or region markers around the call)',
                                   evidence)
    elif calls is None:
        ctx['C_kernel.problem'] = ('kernel scope needs the compiled program (pass it) to show the window makes one '
                                   'device call, or region markers around the call', evidence)
    elif calls != 1:
        ctx['C_kernel.problem'] = (f'the deployment makes {calls:,} device calls; kernel scope needs exactly one, or '
                                   'region markers around the call', evidence)
    else:
        put('C_kernel', ctx['C_atlas'][0], evidence)
        ctx['C_kernel.basis'] = ('one device call: C_kernel = pmu.core.run_cycles', evidence)


def _device_element_ops(ctx):
    """Settle V_model_atlas and V_model_host. Atlas cannot run more element ops than it executes: with no VPU command
    in the window (PMU) or none in the compiled program, V_model_atlas is 0 whatever the graph placed on Atlas nodes.
    V_model_host is then the rest of the graph's element ops. Disagreements are recorded in `placement.problems`."""
    problems = []
    zero = None
    if ctx.get('pmu.vpu.commands', (None,))[0] == 0:
        zero = ('the PMU counted no VPU command in the window', ctx['pmu.vpu.commands'][1])
    elif all(k in ctx for k in V_EXECUTED) and not sum(ctx[k][0] for k in V_EXECUTED):
        zero = ('the compiled program issues no VPU element op', ctx[V_EXECUTED[0]][1])
    if zero:
        placed = sum(ctx[k][0] for k in V_ATLAS if k in ctx)
        if placed:
            problems.append(f'the graph places {placed:,} element ops on device nodes, but {zero[0]}: '
                            f'counted as host or MXU work')
        for k in V_ATLAS:
            ctx[k] = (0, zero[1])
        if zero[0].startswith('the PMU'):
            for k in V_EXECUTED:
                ctx.setdefault(k, (0, zero[1]))
    if all(k in ctx for k in V_ATLAS + ('V_model_1', 'V_model_2', 'V_model_r')):
        found = set().union(*(evidences(ctx[k][1]) for k in V_ATLAS + ('V_model_1', 'V_model_2', 'V_model_r')))
        ctx['V_model_host'] = (ctx['V_model_1'][0] + ctx['V_model_2'][0] + ctx['V_model_r'][0] - sum(ctx[k][0] for k in V_ATLAS),
                         tuple(sorted(found)))
    if problems:
        ctx['placement.problems'] = (problems, 'counted')


def evidences(value):
    """A symbol's evidence as a set (T_sol carries several)."""
    return set(value) if isinstance(value, (tuple, list, set)) else {value}


def measurement_problem(measurement):
    """Why a measurement cannot be used, or None. A run that failed or did not finish yields no measured metric; a log
    with PMU lines that stops before COMPLETE may hold a partial readout, whatever its source."""
    status = measurement.get('status')
    if status not in (None, 0, 'PASS'):
        return f'run status {status!r}'
    if measurement.get('cycles') is None:
        return 'no completed window (no STATUS/CYCLES record)'
    if measurement.get('complete') is False and measurement.get('counters'):
        return 'run did not reach COMPLETE: the PMU readout may be partial'
    return None


class _View(dict):
    """ctx[symbol] -> value, with helper callables for histogram and bank metrics."""

    def __init__(self, ctx):
        super().__init__({k: v[0] for k, v in ctx.items()})
        self['histogram'] = self._histogram
        self['percentile'] = self._percentile
        self['conflicts'] = self._conflicts
        self['bank_sum'] = self._bank_sum
        self['banks_used'] = self._banks_used
        self['max_share'] = self._max_share

    def _histogram(self, d):
        return {b: self[f'pmu.dma.{d}.latency_{b}'] for b in LATENCY_BUCKETS}

    def _percentile(self, d, q):
        """The bucket holding quantile q, or None when no transaction completed or the quantile is in the open
        1024+ bucket (saturated: the histogram cannot place it)."""
        hist = self._histogram(d)
        total = sum(hist.values())
        if not total:
            return None
        seen = 0
        for bucket, n in hist.items():
            seen += n
            if seen >= q * total:
                return None if bucket == '1024_plus' else bucket.replace('_', '-')
        return None

    def _loads(self, unit, banks):
        return [self[f'pmu.{unit}.bank_{b:02d}.read_cycles'] + self[f'pmu.{unit}.bank_{b:02d}.write_cycles']
                for b in range(banks)]

    def _bank_sum(self, unit, what):
        return sum(v for k, v in self.items() if k.startswith(f'pmu.{unit}.bank_') and k.endswith(f'.{what}'))

    def _banks_used(self, unit, banks):
        return sum(1 for load in self._loads(unit, banks) if load)

    def _max_share(self, unit, banks, kinds):
        contended = sum(self[f'pmu.{unit}.bank_{b:02d}.{k}'] for b in range(banks) for k in kinds)
        loads = self._loads(unit, banks)
        return max(loads) / sum(loads) if contended and sum(loads) else None

    def _conflicts(self, unit, banks, kinds):
        access = sum(self._loads(unit, banks))
        contended = sum(self[f'pmu.{unit}.bank_{b:02d}.{k}'] for b in range(banks) for k in kinds)
        return contended / access if access else None


def _kind(found):
    """The kind of a value from the evidence of its inputs: the weakest present (KINDS, weakest first). An unknown
    label raises: the vocabulary is closed."""
    found = evidences(found) if not isinstance(found, set) else found
    unknown = found - set(KINDS)
    if unknown:
        raise ValueError(f'unknown evidence {sorted(unknown)}; the kinds are {", ".join(KINDS)}')
    return next((k for k in KINDS if k in found), 'counted')


def _work_side(symbols):
    return any(s.startswith(WORK_SIDE) for s in symbols)


def _run_side(symbols):
    return any(s in ('C_run', 'C_atlas', 'C_kernel', 'resident',
                     'inputs_resident') or s.startswith('pmu.') for s in symbols)


def evaluate(platform, work=None, traffic=None, census=None, measurement=None, sustained_bandwidth=None,
             families=None, scope='application', comparison=None):
    """Evaluate the catalog. Returns a metrics dict (schema `atlas.perf.metrics`). `scope` says what the window is:
    the whole application, one phase, or one kernel (see `scope_block`). `comparison` is `compiled.compare()` of the
    compiled program against this run, when both are given: its rows join the consistency checks."""
    if scope not in SCOPES:
        raise ValueError(f'scope must be one of {", ".join(SCOPES)}, not {scope!r}')
    ctx = context(platform, work, traffic, census, measurement, sustained_bandwidth, scope=scope)
    view = _View(ctx)
    results = {}
    for entry in cat.CATALOG:
        if families and entry['family'] not in families:
            continue
        base = {'value': None, 'status': 'unavailable', 'unit': entry['unit'], 'family': entry['family'],
                'scope': entry['scope'], 'window': cat.window_of(entry)}
        if entry.get('scopes') and scope not in entry['scopes']:
            results[entry['name']] = dict(base,
                                          reason=f'defined for a {" or ".join(entry["scopes"])} window only (pass '
                                                       f'--scope {entry["scopes"][0]} when the window is one)')
            continue
        if entry.get('window_by_scope') and scope == 'kernel':
            entry = dict(entry, inputs=['C_kernel' if x == 'C_run' else x for x in entry['inputs']],
                         fn=lambda c, fn=entry['fn']: fn(dict(c, C_run=c['C_kernel'])))
            base['window'] = 'C_kernel'
        missing = [s for s in entry['inputs'] if s not in ctx]
        if missing:
            results[entry['name']] = dict(base, reason=_missing_reason(entry, missing, ctx))
            continue
        found = set().union(*(evidences(ctx[s][1]) for s in entry['inputs']))
        try:
            value = entry['fn'](view)
        except (KeyError, ZeroDivisionError, TypeError) as error:
            results[entry['name']] = dict(base, reason=f'{type(error).__name__}: {error}')
            continue
        result = dict(base, value=value, status='ok' if value is not None else 'unavailable', kind=_kind(found),
                      evidence=sorted(found))
        if value is None:
            result['reason'] = entry.get('none', 'its denominator is 0 in this window')
        results[entry['name']] = result
    att, unavailable = attainable(platform, ctx, scope, reasons=True)
    checks = consistency(ctx, results, att, comparison, platform)
    _mark_inconsistent(results, checks)
    failed = [c for c in checks if c['status'] == 'fail']
    out = {
        'schema': SCHEMA,
        'platform': {'id': platform['id'], 'name': platform['name'], 'kind': platform['kind'],
                     'sources': platform['sources']},
        'workload': (work or {}).get('workload', {}),
        'window': None if measurement is None else {
            'cycles': measurement.get('cycles'), 'source': measurement.get('source'),
            'definition': measurement.get('window'), 'provenance': measurement.get('provenance', [])},
        'windows': windows_block(ctx, measurement),
        'census': census,
        'metrics': results,
        'attainable': att,
        'attainable_unavailable': unavailable,
        'reference_rates': reference_rates(platform, ctx),
        'accounting': {u: accounting(ctx, u) for u in ('mxu0', 'mxu1')},
        'inputs': {k: {'value': v[0], 'evidence': sorted(evidences(v[1]))} for k, v in ctx.items()
                   if not isinstance(v[0], (dict, list)) and not k.startswith('pmu.') and not k.endswith(_NOTES)},
        'measurement_problem': ctx.get('measurement.problem', (None,))[0],
        'consistency': {'checks': checks, 'failed': len(failed)},
        'problems': ctx.get('placement.problems',
                            ([],))[0] + [f'inconsistent: {c["name"]}: {c["detail"]}' for c in failed],
    }
    out['units'] = units(out['metrics'], ctx)
    out['scope'] = scope_block(out['metrics'], scope, ctx)
    if 'T_sol_overlap.parts' in ctx:
        out['speed_of_light'] = {'parts_cycles': ctx['T_sol_overlap.parts'][0], 'bound': ctx['T_sol_overlap.bound'][0]}
    return out


def _missing_reason(entry, missing, ctx):
    withheld = [s for s in missing if s.startswith('pmu.') or s in ('C_atlas', 'resident', 'inputs_resident')]
    if withheld and 'pmu.withheld' in ctx:
        return ctx['pmu.withheld'][0]
    if 'C_kernel' in missing and 'C_kernel.problem' in ctx:
        return ctx['C_kernel.problem'][0]
    return 'needs ' + ', '.join(missing)


def windows_block(ctx, measurement):
    """The windows this result uses: {symbol: {cycles, definition, evidence} or {reason}}."""
    if measurement is None:
        return {}
    out = {}
    for symbol in ('C_run', 'C_atlas', 'C_kernel'):
        if symbol in ctx:
            basis = ctx.get(f'{symbol}.basis', (None,))[0]
            definition = cat.WINDOWS[symbol]
            if symbol == 'C_run' and measurement.get('window'):
                definition = f'C_run: {measurement["window"]}'
            out[symbol] = {'cycles': ctx[symbol][0], 'definition': definition + (f' ({basis})' if basis else ''),
                           'evidence': sorted(evidences(ctx[symbol][1]))}
        elif symbol == 'C_kernel' and 'C_kernel.problem' in ctx:
            out[symbol] = {'reason': ctx['C_kernel.problem'][0]}
    return out


# Consistency --------------------------------------------------------------------------------------------------------

def _check(name, status, detail, affects=('work', 'run'), only=None):
    """One consistency check. `affects` says which results a failure marks inconsistent: ('work', 'run') every
    metric that combines work-side inputs (W, V, Q, census) with run-side ones (C_run, C_atlas, C_kernel,
                                                                                PMU); a list of symbol
    prefixes ('pmu.lsu.') any metric using one of them; `only` restricts it to named results."""
    return {'name': name, 'status': status, 'detail': detail, 'affects': list(affects), 'only': only}


def consistency(ctx, results, att, comparison=None, platform=None):
    """Checks that the window's inputs belong together. Failures make the affected metrics `inconsistent` and put the
    run in `problems`:

    - PMU identities (`pmu.identities`): dropped commands, window-edge crossings, gating losses, illegal conflicts.
    - The PMU span against C: 0 <= imem.observation_cycles - C < 1024.
    - Census work against the PMU, per MXU with n = W_executed.mxuN / tile MACs matmuls: n <= mxuN.commands,
      tile_cycles x n <= mxuN.compute_cycles <= L_mxuN x n (= when the matmuls do not overlap).
    - The compiled program against the run (`comparison`): every predicted count exact; timing counters
      (compute_cycles, data_cycles) between their overlap bounds, exact when the commands do not overlap.
    - Work: W_model = W_model_atlas + W_model_host; model <= executed (W_model_atlas, W_model.mxuN, V_model_atlas);
      hfu - mfu = padding_loss.
    - Traffic: read + write = total for every traffic model a direction-aware roof uses.
    - Units: utilization <= busy x issue interval / busy duration (1 for the MXUs and the VPU; 35/34 for the LSU and
      66/65 for the XLU, whose issue interval exceeds their busy time).
    - Every bounded ratio at most 1, and every measured utilization at most each bound of its scope and window."""
    checks = []
    v = lambda k: ctx[k][0]
    has = lambda *keys: all(k in ctx for k in keys)
    counters = {k[4:]: x[0] for k, x in ctx.items() if k.startswith('pmu.') and k != 'pmu.withheld'}
    if counters and len(counters) == len(pmu_.events()):
        for i in pmu_.identities(counters, platform):
            checks.append(_check(f'PMU identity {i["name"]}', 'pass' if i['holds'] else 'fail',
                                 f'{i["lhs"]:,} {"=" if i["relation"] == "==" else "<="} {i["rhs"]:,} expected; '
                                 f'{i["describe"]}', i['affects']))
        if 'C_run' in ctx:
            w = pmu_.window_check({'counters': counters, 'cycles': ctx['C_run'][0]})
            checks.append(_check('PMU span against C', 'pass' if w['holds'] else 'fail',
                                 w['describe'], ('pmu.', 'C_atlas', 'C_kernel')))
    tile = ctx.get('tile_macs', (None,))[0]
    t_tile = ctx.get('T_tile', (None,))[0]
    for u in ('mxu0', 'mxu1'):
        if f'W_executed.{u}' not in ctx or f'pmu.{u}.compute_cycles' not in ctx or not tile or not t_tile:
            continue
        n = ctx[f'W_executed.{u}'][0] / tile
        compute, commands = ctx[f'pmu.{u}.compute_cycles'][0], ctx.get(f'pmu.{u}.commands', (None,))[0]
        latency = ctx.get(f'L.{u}', (None,))[0]
        low, high = t_tile * n, (latency * n if latency else None)
        ok = (commands is None or n <= commands) and compute >= low and (high is None or compute <= high)
        detail = (f'the census issues {n:,.0f} matmuls on {u} (W_executed.{u} / {tile:,}); the PMU counted '
                  + (f'{commands:,} commands and ' if commands is not None else '')
                  + f'{compute:,} compute cycles, so {t_tile} x n = {low:,.0f} <= compute'
                  + (f' <= {latency} x n = {high:,.0f}' if high is not None else '') + ' and n <= commands must hold')
        checks.append(_check(f'{u} census work against the PMU', 'pass' if ok else 'fail', detail))
        if ok and high is not None:
            checks.append(_check(f'{u} isolated-matmul identity', 'pass' if compute == high else 'note',
                                 f'compute_cycles {compute:,} {"=" if compute == high else "!="} {latency} x {n:,.0f} '
                                 f'matmuls' + ('' if compute == high else ': some matmuls overlapped (allowed)')))
    for row in comparison or ():
        if row.get('kind', 'count') == 'count':
            ok = row['difference'] == 0
            checks.append(_check(f'compiled program predicts {row["counter"]}', 'pass' if ok else 'fail',
                                 f'predicted {row["predicted"]:,}, measured {row["measured"]:,}'))
        else:
            low, high = row.get('bounds', (row['predicted'], row['predicted']))
            inside = low <= row['measured'] <= high
            status = 'pass' if row['difference'] == 0 else ('note' if inside else 'fail')
            checks.append(_check(f'compiled program predicts {row["counter"]}', status,
                                 f'predicted {row["predicted"]:,} with commands not overlapping, measured '
                                 f'{row["measured"]:,}; overlap allows {low:,} to {high:,}'))
    if has('W_model', 'W_model_atlas', 'W_model_host'):
        ok = v('W_model') == v('W_model_atlas') + v('W_model_host')
        checks.append(_check('W_model = W_model_atlas + W_model_host', 'pass' if ok else 'fail',
                             f'{v("W_model"):,} vs {v("W_model_atlas"):,} + {v("W_model_host"):,}: the work and the '
                             f'census describe different graphs' if not ok else f'{v("W_model"):,} MACs'))
    pairs = [('W_model_atlas', 'W_executed')] + [(f'W_model.{u}', f'W_executed.{u}') for u in ('mxu0', 'mxu1')]
    pairs += [(' + '.join(V_ATLAS), ' + '.join(V_EXECUTED))]
    for model, executed in pairs:
        keys = model.split(' + ') + executed.split(' + ')
        if has(*keys):
            a, b = sum(v(k) for k in model.split(' + ')), sum(v(k) for k in executed.split(' + '))
            checks.append(_check(f'{model} <= {executed}', 'pass' if a <= b else 'fail',
                                 f'{a:,} model against {b:,} executed: Atlas cannot run more model work than it '
                                 f'executes'))
    m = {k: r['value'] for k, r in results.items() if r['status'] == 'ok'}
    if all(k in m for k in ('hfu', 'mfu', 'padding_loss')):
        ok = abs(m['hfu'] - m['mfu'] - m['padding_loss']) <= 1e-12 * max(1.0, m['hfu'])
        checks.append(_check('hfu - mfu = padding_loss', 'pass' if ok else 'fail',
                             f'{m["hfu"]:.6g} - {m["mfu"]:.6g} vs {m["padding_loss"]:.6g}', only=['hfu',
                                                                                                  'padding_loss']))
    for e in att.values():
        name = e.get('traffic')
        if name and e['mode'] != 'combined' and has(f'Q_{name}', f'Q_{name}_read', f'Q_{name}_write'):
            ok = v(f'Q_{name}_read') + v(f'Q_{name}_write') == v(f'Q_{name}')
            if not ok:
                checks.append(_check(f'Q_{name} read + write = total', 'fail',
                                     f'{v(f"Q_{name}.read"):,} + {v(f"Q_{name}.write"):,} vs {v(f"Q_{name}"):,}',
                                     only=['roofline_efficiency']))
    checks += _simulated_checks(ctx)
    for util, busy, interval, duration in UTIL_BUSY:
        if util in m and busy in m:
            factor = v(interval) / v(duration) if interval and has(interval, duration) else 1.0
            ok = m[util] <= m[busy] * factor * (1 + 1e-9)
            checks.append(_check(f'{util} <= {busy}' + (f' x {interval} / {duration}' if interval else ''),
                                 'pass' if ok else 'fail', f'{m[util]:.6g} against {m[busy]:.6g} x {factor:.6g}',
                                 only=[util]))
    for name, r in results.items():
        entry = _ENTRIES.get(name)
        if r['status'] == 'ok' and entry and cat.is_bounded(entry) and isinstance(r['value'], (int, float)) \
                and not isinstance(r['value'], bool) and r['value'] > 1 + 1e-9:
            checks.append(_check(f'{name} at most 1', 'fail', f'{name} = {r["value"]:.6g}: a utilization or share '
                                 'above 1 means the inputs do not describe the same run', only=[name]))
    for key, e in att.items():
        achieved = m.get(e.get('measured'))
        if e['role'] != 'bound' or not e.get('applies', True) or achieved is None:
            continue
        ok = achieved <= e['utilization'] * (1 + 1e-9)
        checks.append(_check(f'{e["measured"]} <= bound {key}', 'pass' if ok else 'fail',
                             f'{achieved:.6g} measured over {e["window"]} against the bound {e["utilization"]:.6g}'
                             + ('' if ok else ': the bound or its inputs are wrong'), only=['roofline_efficiency']))
    return checks


def _simulated_checks(ctx):
    """The compiled program's counted speed-of-light terms against npu_model's `speed_of_light` resources for the same
    program (npu_model stats given with the compiled program): MXUs (compute) must match, else the counts are wrong;
    the VPU, XLU, LSU paths and S1 are compared as notes (npu_model's timing of them is its own)."""
    if 'sim.speed_of_light' not in ctx or 'launch_profile' not in ctx or 'T_tile' not in ctx:
        return []
    launches, v = ctx['launch_profile'][0], lambda k: ctx[k][0] if k in ctx else None
    total = lambda key: sum(launch['launches'] * (launch.get(key) or 0) for launch in launches)
    counted = {'MXU0': mxu_ports(ctx, 'mxu0', launches), 'MXU1': mxu_ports(ctx, 'mxu1', launches), 'VPU': total('vpu'),
               'XLU': total('xlu') * (v('T_xlu') or 0), 'VLOAD path': total('vload') * (v('T_lsu') or 0),
               'VSTORE path': total('vstore') * (v('T_vstore') or 0), 'S1': total('instructions')}
    out = []
    for r in ctx['sim.speed_of_light'][0].get('resources', ()):
        if r['name'] not in counted:
            continue
        ok, compute = counted[r['name']] == r['cycles'], r['name'].startswith('MXU')
        out.append(_check(f'counted {r["name"]} = npu_model {r["name"]}', 'pass' if ok else 'fail' if compute else 'note',
                          f'{counted[r["name"]]:,.0f} counted from the compiled program, {r["cycles"]:,} in npu_model\'s '
                          'speed of light' + ('' if ok or not compute else ': a counting bug'), ('W_executed',)))
    return out


UTIL_BUSY = (    # utilization, busy, issue interval, busy duration (None: utilization <= busy)
    ('mxu0.utilization_executed', 'mxu0.busy', None, None),
    ('mxu1.utilization_executed', 'mxu1.busy', None, None),
    ('vpu.utilization_executed', 'vpu.busy', None, None),
    ('lsu.vload.utilization_executed', 'lsu.vload.busy', 'T_lsu', 'T_lsu_busy'),
    ('lsu.vstore.utilization_executed', 'lsu.vstore.busy', 'T_vstore', 'T_lsu_busy'),
    ('xlu.utilization_executed', 'xlu.busy', 'T_xlu', 'T_xlu_busy'),
)


_ENTRIES = {e['name']: e for e in cat.CATALOG}
_NOTES = ('.parts', '.bound', '.basis', '.problem', '.problems', '.withheld')


def _mark_inconsistent(results, checks):
    for check in checks:
        if check['status'] != 'fail':
            continue
        for name, r in results.items():
            if r['status'] != 'ok':
                continue
            inputs = _ENTRIES[name]['inputs'] if name in _ENTRIES else []
            if check['only'] is not None:
                hit = name in check['only']
            elif check['affects'] == ['work', 'run']:
                hit = _work_side(inputs) and _run_side(inputs)
            else:
                hit = any(s.startswith(p) or s == p for s in inputs for p in check['affects'])
            if hit:
                r['status'] = 'inconsistent'
                r['reason'] = f'inconsistent inputs: {check["name"]}'


# Bounds -------------------------------------------------------------------------------------------------------------

def _roofs(platform, ctx):
    """The DRAM roofs bounds are evaluated against: [{name, label, mode, read, write, evidence}]. `mode` says how a
    roof's directions combine: `link` (the serial link: data and request/acknowledgement messages per physical
    direction), `duplex` (independent directions, payload only), `shared` (one channel) or `combined` (one rate for
    all bytes). Every link roof is an upper bound the in-order DMA does not reach: it issues one command's beats at a
    time through the coherence hub, which keeps about two beats in flight (not drawn until the DMA probe measures it).
    Observed rates are reference rates, not roofs (`reference_rates`)."""
    out = []
    if 'B_link_raw' in ctx:
        out.append({'name': 'link_raw', 'label': 'serial-TL raw (upper bound, not reachable by the DMA)', 'mode': 'duplex',
                    'read': ctx['B_link_raw'][0], 'write': ctx['B_link_raw'][0],
                    'evidence': evidences(ctx['B_link_raw'][1])})
    for read, write, name, label in (('B_link_framed_read', 'B_link_framed_write', 'link_framed',
                                      'serial-TL framed (upper bound, not reachable by the DMA)'),
                                     ('B_dram_model_read', 'B_dram_model_write', 'dram_model', 'npu_model DRAM curve')):
        if read not in ctx or write not in ctx:
            continue
        link = name == 'link_framed' and all(k in ctx for k in LINK_SYMBOLS)
        found = evidences(ctx[read][1]) | evidences(ctx[write][1])
        for k in LINK_SYMBOLS if link else ():
            found |= evidences(ctx[k][1])
        out.append({'name': name, 'label': label,
                    'mode': 'shared' if name == 'dram_model' else 'link' if link else 'duplex',
                    'read': ctx[read][0], 'write': ctx[write][0], 'evidence': found})
    if 'B_sustained' in ctx:
        out.append(_sustained_roof(ctx))
    return out


LINK_SYMBOLS = ('link.ratio', 'link.msg', 'link.hdr', 'beat')


def _sustained_roof(ctx):
    """The sustained DRAM roof: with measured read and write streams (the DMA probe), `shared` (reads and writes take
    turns: read / B_sustained_read + write / B_sustained_write); with one rate, `combined`."""
    if 'B_sustained' not in ctx:
        return None
    basis = ctx.get('B_sustained.basis', (None,))[0]
    split = 'B_sustained_read' in ctx and 'B_sustained_write' in ctx
    read, write = (ctx['B_sustained_read'][0], ctx['B_sustained_write'][0]) if split else (ctx['B_sustained'][0],) * 2
    return {'name': 'sustained', 'label': 'sustained DRAM bandwidth' + (f' ({basis})' if basis else ''),
            'mode': 'shared' if split else 'combined', 'read': read, 'write': write,
            'evidence': evidences(ctx['B_sustained'][1])}


def link_cycles(ctx, read_bytes, write_bytes):
    """(T_in, T_out) core cycles of the serial link for that traffic: per beat, a read is a header-only request out and
    a data message in, a write the reverse. The DMA issues commands in order through one A port, so reads and writes
    overlap only at command tails: max(T_in, T_out) is optimistic for a mix."""
    ratio, msg, hdr, beat = (ctx[k][0] for k in LINK_SYMBOLS)
    n_r, n_w = read_bytes / beat, write_bytes / beat
    return ratio * (msg * n_r + hdr * n_w), ratio * (msg * n_w + hdr * n_r)


def dram_cycles(ctx, read, write, roof):
    """DRAM time of `read` and `write` bytes under one roof, honoring how its directions combine; None when the roof
    needs the read/write split and it is not known."""
    mode, read_bw, write_bw = roof['mode'], roof['read'], roof['write']
    if mode == 'combined':
        return (read + write) / read_bw if read is not None and write is not None else None
    if read is None or write is None:
        return None
    if mode == 'link':
        return max(link_cycles(ctx, read, write))
    if mode == 'duplex':
        return max(read / read_bw, write / write_bw)
    return read / read_bw + write / write_bw


def _split(ctx, model):
    """(read, write) bytes of traffic model `model`; (None, None) when the split is not known. A combined total
    without a split is (total, 0) only for a combined roof, which `dram_cycles` handles."""
    r, w = ctx.get(f'Q_{model}_read', (None,))[0], ctx.get(f'Q_{model}_write', (None,))[0]
    return (r, w) if r is not None and w is not None else (None, None)


def _terms(ctx, scope, traffic):
    """Speed-of-light terms (cycles) of one scope, without the DRAM term: {name: cycles}, the one-MXU MXU term, the
    numerator (W_model or W_model_atlas), every symbol read (for the kind) and why a term is missing. None when a needed input is
    missing.

    workload: mxu W_padded / P_mxu2, vpu T_vpu of the graph, lsu every DRAM byte through the LSU once (reads by VLOAD, writes
    by VSTORE). atlas, Q_per_dispatch: mxu W_padded_atlas / P_mxu2, vpu T_vpu of V_model_atlas, lsu as above. atlas, Q_program: the
    compiled program: mxu the busier MXU's executed MACs at P_mxu1, vpu its executed ops (paired across unit groups), lsu
    its VLOADs and VSTOREs at T_lsu each, xlu its transposes at T_xlu, scalar one cycle per retired instruction (its
    no-overlap share drops the instructions that issue a unit command, already in that unit's term)."""
    has = lambda *keys: all(k in ctx for k in keys)
    v = lambda k: ctx[k][0]
    terms, serial = {}, {}
    if scope == 'workload':
        if not has('W_model', 'W_padded', 'P_mxu2', 'P_mxu1'):
            return None
        num, mxu, one, used = v('W_model'), v('W_padded') / v('P_mxu2'), v('W_padded') / v('P_mxu1'), ['W_model', 'W_padded', 'P_mxu2', 'P_mxu1']
        if has(*VPU_SYMBOLS):
            terms['vpu'] = vpu_cycles(ctx)
            used += VPU_SYMBOLS
    elif traffic == 'per_dispatch':
        if not has('W_model_atlas', 'W_padded_atlas', 'P_mxu2', 'P_mxu1'):
            return None
        num, mxu, one = v('W_model_atlas'), v('W_padded_atlas') / v('P_mxu2'), v('W_padded_atlas') / v('P_mxu1')
        used = ['W_model_atlas', 'W_padded_atlas', 'P_mxu2', 'P_mxu1']
        if has(*V_ATLAS, 'P_vpu', 'P_vpu2', 'P_vpu_red'):
            terms['vpu'] = vpu_cycles(ctx, 'V_model_atlas', '.')
            used += [*V_ATLAS, 'P_vpu', 'P_vpu2', 'P_vpu_red']
    else:
        if not has('W_model_atlas', 'W_executed', 'P_mxu2', 'P_mxu1'):
            return None
        num, used = v('W_model_atlas'), ['W_model_atlas', 'W_executed', 'P_mxu2', 'P_mxu1']
        if 'launch_profile' in ctx and 'T_tile' in ctx:
            mxu = max(mxu_ports(ctx, u, ctx['launch_profile'][0]) for u in ('mxu0', 'mxu1'))
            used += ['launch_profile', 'T_tile']
        elif has('W_executed.mxu0', 'W_executed.mxu1'):
            mxu = max(v('W_executed.mxu0'), v('W_executed.mxu1')) / v('P_mxu1')
            used += ['W_executed.mxu0', 'W_executed.mxu1']
        else:
            mxu = v('W_executed') / v('P_mxu2')
        one = v('W_executed') / v('P_mxu1')
        if 'T_vpu_issued' in ctx:
            terms['vpu'] = v('T_vpu_issued')
            used.append('T_vpu_issued')
        elif has(*V_EXECUTED, 'P_vpu', 'P_vpu2', 'P_vpu_red'):
            terms['vpu'] = vpu_cycles(ctx, 'V_executed', '.')
            used += [*V_EXECUTED, 'P_vpu', 'P_vpu2', 'P_vpu_red']
        if has('N_vload', 'N_vstore', 'T_lsu', 'T_vstore'):
            terms['lsu'] = max(v('N_vload') * v('T_lsu'), v('N_vstore') * v('T_vstore'))
            serial['lsu'] = v('N_vload') * v('T_lsu') + v('N_vstore') * v('T_vstore')
            used += ['N_vload', 'N_vstore', 'T_lsu', 'T_vstore']
        if has('N_xlu', 'T_xlu'):
            terms['xlu'] = v('N_xlu') * v('T_xlu')
            used += ['N_xlu', 'T_xlu']
        if 'N_instr' in ctx:
            terms['scalar'] = v('N_instr')
            serial['scalar'] = max(0, v('N_instr') - ctx.get('N_cmd', (0,))[0])
            used += ['N_instr'] + (['N_cmd'] if 'N_cmd' in ctx else [])
    missing = None
    if 'lsu' not in terms and has(f'Q_{traffic}', 'B_vload', 'B_vstore', 'T_lsu', 'T_vstore'):
        r, w = _split(ctx, traffic)
        if r is None:
            missing = f'the LSU term needs the read/write split of Q_{traffic}'
        else:
            load, store = r / v('B_vload'), w / v('B_vstore')
            terms['lsu'], serial['lsu'] = max(load, store), load + store
            used += [f'Q_{traffic}_read', f'Q_{traffic}_write', 'B_vload', 'B_vstore', 'T_lsu', 'T_vstore']
    pooled = v('W_executed' if traffic == 'program' else 'W_padded_atlas' if traffic == 'per_dispatch' else 'W_padded')
    return {'num': num, 'mxu': mxu, 'one': one, 'terms': terms, 'no_overlap': serial, 'used': used, 'missing': missing,
            'mxu_terms': {'any_placement': pooled / v('P_mxu2'), 'this_program': mxu if traffic == 'program' else None}}


def mxu_ports(ctx, unit, launches):
    """Cycles MXU `unit` needs for the commands of `launches` (launch profiles, each times its count): sequencer ports
    and push paths at mxu.tile_cycles per command (`compiled.mxu_port_cycles`)."""
    from .compiled import mxu_port_cycles
    kinds = {}
    for launch in launches:
        for kind, count in launch[f'{unit}_ports'].items():
            kinds[kind] = kinds.get(kind, 0) + launch['launches'] * count
    return mxu_port_cycles(kinds, ctx['T_tile'][0])


def _bound(ctx, scope, traffic, roof=None):
    """One bound: {cycles (overlapped terms), bound, utilization, no_overlap {cycles, parts, utilization}, per_dispatch,
    one_mxu, evidence}, or {reason} when it cannot be evaluated (a missing read/write split,
                                                                 no work). T_sol_overlap = the
    largest term (every resource overlapped: the bound). T_sol_no_overlap = their sum (no two resources at once, as
    today's fenced programs run; the ECM no-overlap limit, an estimate, not a bound). T_sol_per_dispatch (Atlas scope with
    the compiled program's launches) = the sum over launches of each launch's largest term: launches run one after
    another, every resource overlapping inside one (Gables, serialized IPs); a bound for that execution order."""
    t = _terms(ctx, scope, traffic)
    if t is None or 'P_mxu2' not in ctx:
        return None
    if t['missing']:
        return {'reason': t['missing']}
    parts = {'mxu': t['mxu'], **t['terms']}
    serial = dict(parts, **t['no_overlap'])
    evidence = set()
    for symbol in t['used']:
        evidence |= evidences(ctx[symbol][1])
    if roof is not None:
        r, w = _split(ctx, traffic) if roof['mode'] != 'combined' or f'Q_{traffic}_read' in ctx else \
            (ctx[f'Q_{traffic}'][0], 0)
        cycles = dram_cycles(ctx, r, w, roof)
        if cycles is None:
            return {'reason': f'the {roof["label"]} needs the read/write split of Q_{traffic}'}
        parts['dram'] = serial['dram'] = cycles
        evidence |= roof['evidence'] | evidences(ctx[f'Q_{traffic}'][1])
        if roof['mode'] == 'link':
            evidence |= {e for k in LINK_SYMBOLS for e in evidences(ctx[k][1])}
    bound = max(parts, key=parts.get)
    if not parts[bound] or not t['num']:
        return {'reason': 'the window has no work or no time to bound (no MACs, or T_sol_overlap = 0)'}
    p = ctx['P_mxu2'][0]
    one_parts = dict(parts, mxu=t['one'])
    one_bound = max(one_parts, key=one_parts.get)
    total = sum(serial.values())
    out = {'cycles': parts, 'bound': bound, 'utilization': t['num'] / (p * parts[bound]),
           'no_overlap': {'cycles': total, 'parts': serial, 'utilization': t['num'] / (p * total),
                      'role': 'estimate (no overlap between resources; not a bound)'},
           'one_mxu': {'utilization': t['num'] / (ctx['P_mxu1'][0] * one_parts[one_bound]), 'bound': one_bound,
                       'cycles': one_parts},
           'mxu_terms': t['mxu_terms'], 'evidence': sorted(evidence)}
    if traffic == 'program' and 'launch_profile' in ctx and roof is not None:
        cycles = _dispatch_cycles(ctx, roof)
        if cycles is not None:
            out['per_dispatch'] = {'cycles': cycles, 'utilization': t['num'] / (p * cycles),
                               'role': 'bound for launches run one after another (the harness waits for each)'}
    return out


def _dispatch_cycles(ctx, roof):
    """T_sol_per_dispatch: sum over the compiled program's launches of each launch's largest term (`_terms`, Atlas
    scope with Q_program, per launch)."""
    v = lambda k: ctx[k][0]
    if not all(k in ctx for k in ('T_tile', 'T_lsu', 'T_vstore', 'T_xlu')):
        return None
    total = 0
    for launch in ctx['launch_profile'][0]:
        one = dict(launch, launches=1)
        terms = [max(mxu_ports(ctx, u, [one]) for u in ('mxu0', 'mxu1')), launch.get('vpu') or 0,
                 max(launch['vload'] * v('T_lsu'), launch['vstore'] * v('T_vstore')),
                 (launch.get('xlu') or 0) * v('T_xlu'), launch['instructions'],
                 dram_cycles(ctx, launch['read'], launch['write'], roof)]
        if terms[-1] is None:
            return None
        total += launch['launches'] * max(terms)
    return total


BOUND_BASIS = {'workload': 'W_model over W_padded, the graph\'s element ops and its traffic',
               'atlas': 'W_model_atlas over W_padded_atlas, V_model_atlas and Q_per_dispatch',
               'program': 'W_model_atlas over the compiled program\'s executed work and Q_program'}


def attainable(platform, ctx, scope='application', reasons=False):
    """Bounds of the window against every DRAM roof of the platform, per traffic model, in two scopes:

    - workload (`compulsory`, `compulsory_per_phase`, `vmem_estimate`, `unfused`, `program_pattern`): W_model over
      W_padded, the graph's element ops and its traffic; the
      roofline efficiency divides by C_run.
    - atlas (`per_dispatch` = Q_per_dispatch,
             `program` = Q_program): W_model_atlas over Atlas's padded or executed work, its element
      ops and its traffic; the roofline efficiency divides by C_atlas (Atlas-active cycles).

    In kernel scope both divide by the kernel window C_kernel, and `resident` bounds a kernel whose operands are already
    in VMEM: no DRAM term, the LSU loading every operand once. A measured resident window (no DMA, no IMEM load) is
    capped by `resident` only; a streamed one by the DRAM bounds only (`applies` False on the others).

    Each entry: utilization (T_sol_overlap, every resource overlapped), `no_overlap` (T_sol_no_overlap, an estimate) and
    with the program's launches `per_dispatch` (T_sol_per_dispatch, a bound), the
    bounding resource, the terms, a one-MXU value with P_mxu1, its scope, window, basis, the condition under which it
    holds, `role` (`bound`, or `estimate` for the estimated traffic models), the measured metric it
    caps, the kind (the weakest of its inputs, the roof's evidence included) and, given a measured window, the
    roofline efficiency T_sol / window. Observed rates (K64) are not roofs: see `reference_rates`. With `reasons`,
    returns (entries, {key: why a bound is unavailable})."""
    out, unavailable = {}, {}
    co = _bound(ctx, 'workload', None)
    if co is not None and 'cycles' in co:
        out['compute_only'] = {'scope': 'workload', 'utilization': co['utilization'], 'bound': co['bound'],
                               'cycles': co['cycles'],
                               'padding_bound': ctx['W_model'][0] / ctx['W_padded'][0] if ctx['W_padded'][0] else None,
                               'kind': _kind(set(co['evidence'])), 'evidence': co['evidence'], 'role': 'bound',
                               'one_mxu': {k: co['one_mxu'][k] for k in ('utilization', 'bound')},
                               'condition': 'operands already on chip: no DRAM and no LSU term', 'caveat': MXU0_CAVEAT}
    elif co is not None:
        unavailable['compute_only'] = co['reason']
    kernel = scope == 'kernel'
    resident = kernel and ctx.get('resident', (False,))[0]
    measured = (lambda s: 'kernel_utilization_resident' if resident else 'kernel_utilization_streamed') if kernel else \
        (lambda s: 'mfu_atlas' if s == 'atlas' else 'mfu')
    if kernel and 'Q_compulsory' in ctx:
        e = _bound(ctx, 'workload', 'compulsory')
        if e is not None and 'cycles' in e:
            entry = out['resident'] = _entry(ctx, e, 'workload', 'compulsory', None, 'C_kernel',
                                             'kernel_utilization_resident',
                                             'operands resident in VMEM: no DRAM term; the LSU loads each operand once')
            if 'resident' in ctx and not resident:
                entry['applies'] = False
                entry['condition'] += '; does not apply to this window: it streams from DRAM'
    roofs = _roofs(platform, ctx)
    for traffic in ATTAINABLE_TRAFFIC:
        if f'Q_{traffic}' not in ctx:
            continue
        bound_scope = 'atlas' if traffic in ATLAS_TRAFFIC else 'workload'
        window = 'C_kernel' if kernel else ('C_atlas' if bound_scope == 'atlas' else 'C_run')
        for roof in roofs:
            key = f'{traffic}@{roof["name"]}'
            e = _bound(ctx, bound_scope, traffic, roof)
            if e is None:
                continue
            if 'reason' in e:
                unavailable[key] = e['reason']
                continue
            condition = ('every resource overlapped; ' + ('a schedule estimate of the traffic, not a bound'
                                                          if traffic in ESTIMATE_TRAFFIC else
                                                          'the traffic is the least the schedule can move'))
            entry = _entry(ctx, e, bound_scope, traffic, roof, window, measured(bound_scope), condition)
            if resident:
                entry['applies'] = False
                entry['condition'] += '; does not apply to this window: its operands were resident in VMEM'
            out[key] = entry
    if 'launch_profile' in ctx and 'Q_program' in ctx:
        e = _fenced_bound(ctx)
        if 'reason' in e:
            unavailable['program@fenced_dma'] = e['reason']
        else:
            out['program@fenced_dma'] = _entry(ctx, e, 'atlas', 'program', e['roof'], 'C_kernel' if kernel else 'C_atlas',
                                               measured('atlas'), e['condition'])
    return (out, unavailable) if reasons else out


def _fenced_bound(ctx):
    """The fenced-DMA bound of the compiled program: when every DMA command is waited for before the next issues, a
    command takes at least the unloaded round trip of its direction for its first beat plus its other bytes at the
    measured sustained rate of that direction (L + (bytes - beat) / B per command), so a launch takes at least the
    larger of that and its other terms (`_dispatch_cycles`), launches one after another. {reason} without the DMA
    probe's case D1 round trips, or when the program does not fence every command."""
    launches = ctx['launch_profile'][0]
    if any(launch['dma_waits'] < launch['dma_commands'] for launch in launches):
        return {'reason': 'the program does not wait for every DMA command: the fenced-DMA term is no bound'}
    if 'L_unloaded_read' not in ctx or 'L_unloaded_write' not in ctx:
        return {'reason': 'needs the D1 round trip (L_unloaded_read, L_unloaded_write: the DMA probe\'s case D1)'}
    if not all(k in ctx for k in ('B_sustained_read', 'B_sustained_write', 'T_tile', 'T_lsu', 'T_vstore', 'T_xlu',
                                  'beat')):
        return {'reason': 'needs the measured read and write streams (B_sustained_read, B_sustained_write)'}
    v = lambda k: ctx[k][0]
    roof = {'name': 'fenced_dma', 'label': 'fenced DMA: unloaded round trip + bytes at the measured streams',
            'mode': 'fenced', 'read': v('B_sustained_read'), 'write': v('B_sustained_write'),
            'evidence': evidences(ctx['L_unloaded'][1]) | evidences(ctx['B_sustained'][1])}
    total = dram = 0
    for launch in launches:
        one = dict(launch, launches=1)
        fenced = (launch['dma_reads'] * v('L_unloaded_read') + launch['dma_writes'] * v('L_unloaded_write')
                  + (launch['read'] - launch['dma_reads'] * v('beat')) / roof['read']
                  + (launch['write'] - launch['dma_writes'] * v('beat')) / roof['write'])
        terms = [max(mxu_ports(ctx, u, [one]) for u in ('mxu0', 'mxu1')), launch.get('vpu') or 0,
                 max(launch['vload'] * v('T_lsu'), launch['vstore'] * v('T_vstore')),
                 (launch.get('xlu') or 0) * v('T_xlu'), launch['instructions'], fenced]
        total, dram = total + launch['launches'] * max(terms), dram + launch['launches'] * fenced
    p, num = v('P_mxu2'), v('W_model_atlas') if 'W_model_atlas' in ctx else v('W_executed')
    cycles = {'fenced_dma': dram, 'per_launch': total}
    return {'cycles': cycles, 'bound': 'per_launch', 'utilization': num / (p * total), 'roof': roof,
            'no_overlap': {'cycles': total, 'parts': cycles, 'utilization': num / (p * total), 'role': 'estimate'},
            'one_mxu': {'utilization': num / (v('P_mxu1') * total), 'bound': 'per_launch', 'cycles': cycles},
            'mxu_terms': {'any_placement': v('W_executed') / p, 'this_program': None},
            'evidence': sorted({'counted', 'derived'} | roof['evidence']),
            'condition': 'every DMA command waited for before the next issues (DMA_WAIT per command); launches one '
                         'after another'}


def _entry(ctx, e, scope, traffic, roof, window, measured, condition):
    entry = {'scope': scope, 'traffic': traffic, 'roof': roof['label'] if roof else 'none (resident in VMEM)',
             'mode': roof['mode'] if roof else 'none',
             'bytes_per_cycle': {'read': roof['read'], 'write': roof['write']} if roof else None, 'window': window,
             'basis': BOUND_BASIS['program' if traffic == 'program' else scope], 'condition': condition,
             'role': 'estimate' if traffic in ESTIMATE_TRAFFIC else 'bound', 'measured': measured,
             'utilization': e['utilization'], 'bound': e['bound'], 'cycles': e['cycles'], 'no_overlap': e['no_overlap'],
             'one_mxu': e['one_mxu'], 'mxu_terms': e['mxu_terms'], 'kind': _kind(set(e['evidence'])),
             'evidence': e['evidence']}
    if 'per_dispatch' in e:
        entry['per_dispatch'] = e['per_dispatch']
    if window in ctx:
        ev = set(e['evidence']) | evidences(ctx[window][1])
        entry['roofline_efficiency'] = {'value': e['cycles'][e['bound']] / ctx[window][0], 'window': window,
                                        'no_overlap': e['no_overlap']['cycles'] / ctx[window][0],
                                        'evidence': sorted(ev),
                                        'kind': _kind(ev)}
        if 'per_dispatch' in e:
            entry['roofline_efficiency']['per_dispatch'] = e['per_dispatch']['cycles'] / ctx[window][0]
    return entry


def reference_rates(platform, ctx):
    """Observed DRAM rates recorded on the platform (quantity `dram.observed_bytes_per_cycle`, e.g. K64's DMA rate).
    Each is a lower bound on the sustained bandwidth, never a roof (role `reference`): a workload can and does run
    faster. With traffic, the cycles the traffic would take at that rate are given for comparison, labelled `not a
    bound`."""
    out = []
    for m in platform['measurements']:
        if m.get('quantity') != 'dram.observed_bytes_per_cycle' or not m.get('value'):
            continue
        entry = {'name': f'measured.{m["id"]}', 'label': f'{m.get("description", m["id"])}', 'role': 'reference',
                 'note': 'a lower bound on the sustained bandwidth, not a roof', 'bytes_per_cycle': m['value'],
                 'evidence': ['measured'], 'at_rate': {}}
        for traffic in ATTAINABLE_TRAFFIC:
            if f'Q_{traffic}' not in ctx:
                continue
            scope = 'atlas' if traffic in ATLAS_TRAFFIC else 'workload'
            t = _terms(ctx, scope, traffic)
            cycles = ctx[f'Q_{traffic}'][0] / m['value']
            if t is None or not t['num'] or not max(cycles, t['mxu']):
                continue
            entry['at_rate'][traffic] = {'scope': scope, 'cycles': cycles, 'role': 'reference',
                                         'utilization': t['num'] / (ctx['P_mxu2'][0] * max(cycles, t['mxu'])),
                                         'one_mxu': t['num'] / (ctx['P_mxu1'][0] * max(cycles, t['one'])),
                                         'note': 'not a bound: the sustained bandwidth can be higher'}
        out.append(entry)
    return out


def accounting(ctx, unit):
    """Definition 6: partition of one MXU's window cycles. Sums exactly to C_run when every part is available."""
    if 'C_run' not in ctx or 'P_mxu1' not in ctx:
        return None
    c, peak = ctx['C_run'][0], ctx['P_mxu1'][0]
    out = {'window_cycles': c}
    compute = ctx.get(f'pmu.{unit}.compute_cycles', (None,))[0]
    executed = ctx.get(f'W_executed.{unit}', (None,))[0]
    model = ctx.get(f'W_model.{unit}', (None,))[0]
    if compute is None:
        return {'window_cycles': c, 'status': 'unavailable', 'reason': f'needs pmu.{unit}.compute_cycles'}
    out['not_computing'] = c - compute
    if executed is not None:
        out['overhead'] = compute - executed / peak
        if model is not None:
            out['model'] = model / peak
            out['padding'] = (executed - model) / peak
        else:
            out['executed'] = executed / peak
            out['note'] = f'model/padding split needs W_model.{unit}'
    else:
        out['computing'] = compute
        out['note'] = f'model/padding/overhead split needs W_executed.{unit}'
    out['fractions'] = {k: v / c for k, v in out.items() if isinstance(v, (int, float)) and k != 'window_cycles'}
    return out


# Units, scope and ladder --------------------------------------------------------------------------------------------

UNIT_ROWS = (
    # unit, busy, other metrics shown beside it, executed utilization, model utilization, model and executed per busy
    ('mxu0', 'mxu0.busy', ('mxu0.data_busy', 'mxu0.push_pop_pressure'), 'mxu0.utilization_executed',
     'mxu0.utilization_model', 'mxu0.model_per_busy', 'mxu0.executed_per_busy'),
    ('mxu1', 'mxu1.busy', ('mxu1.data_busy', 'mxu1.push_pop_pressure'), 'mxu1.utilization_executed',
     'mxu1.utilization_model', 'mxu1.model_per_busy', 'mxu1.executed_per_busy'),
    ('mxu (both)', 'mxu.busy', ('mxu.data_busy',), 'mxu.utilization_executed', 'mxu.utilization_model',
     'mxu.model_per_busy',
     'mxu.executed_per_busy'),
    ('vpu', 'vpu.busy', (), 'vpu.utilization_executed', 'vpu.utilization_model', 'vpu.model_per_busy',
     'vpu.executed_per_busy'),
    ('xlu', 'xlu.busy', (), 'xlu.utilization_executed', None, None, None),
    ('lsu.vload', 'lsu.vload.busy', (), 'lsu.vload.utilization_executed', None, None, None),
    ('lsu.vstore', 'lsu.vstore.busy', (), 'lsu.vstore.utilization_executed', None, None, None),
    ('vmem ports', None, ('vmem.banks_used',), 'vmem.port_utilization', None, None, None),
    ('dma (any channel)', 'dma.busy', ('dma.outstanding', 'dma.read.bytes', 'dma.write.bytes',
                                       'dma.write.inflight_share',
                                         'dma.request_backpressure_share', 'dma.link_in.atlas_occupancy',
                                         'dma.link_out.atlas_occupancy'),
     'dma.link_occupancy', None, None, 'dma.link_occupancy_per_busy'),
    ('core', 'atlas_enabled', ('core.executing', 'core.dma_fence_stall', 'core.other_stall'), 'core.issue_utilization',
     None, None, None),
)
UNIT_COLUMNS = ('busy', 'executed', 'model', 'model_per_busy', 'executed_per_busy')


def units(metrics, ctx=None):
    """Busy next to utilization for every unit: [{unit, busy, also, executed, model, model_per_busy,
    executed_per_busy}], each cell {metric, value, kind, unit, window} (value None with the reason when unavailable).

    Busy is the fraction of the window the unit's busy signal is high (PMU). Utilization is work over peak x window:
    executed counts what the hardware executed (padding included), model only model work. `model_per_busy` and
    `executed_per_busy` are those utilizations over busy. The DMA engine moves bytes, not model work: its utilization is
    Atlas DMA's occupancy of the busier serial-link direction. The core row's busy is `atlas_enabled`, and its stall
    attribution (`core.dma_fence_stall`, `core.executing`, `core.other_stall`) replaces an IPC cell."""
    def cell(name):
        if name is None:
            return None
        r = metrics.get(name)
        if r is None:
            return None
        out = {'metric': name, 'value': r['value'] if r['status'] == 'ok' else None, 'kind': r.get('kind'),
               'unit': r['unit'], 'window': r.get('window'), 'status': r['status']}
        if r['status'] != 'ok':
            out['reason'] = r.get('reason')
            if r['status'] == 'inconsistent':
                out['inconsistent_value'] = r['value']
        return out

    rows = []
    for unit, busy, also, executed, model, model_busy, executed_busy in UNIT_ROWS:
        row = {'unit': unit, 'busy': cell(busy), 'also': [cell(a) for a in also], 'executed': cell(executed),
               'model': cell(model), 'model_per_busy': cell(model_busy), 'executed_per_busy': cell(executed_busy)}
        if unit.startswith('dma') and ctx is not None and all(k in ctx for k in ('link.ratio', 'link.msg', 'link.hdr')):
            row['roof'] = {'label': 'serial-link model', 'ratio': ctx['link.ratio'][0], 'msg': ctx['link.msg'][0],
                           'hdr': ctx['link.hdr'][0]}
        rows.append(row)
    return rows


def scope_block(metrics, scope, ctx=None):
    """The level the window is reported at, the metric that answers it and the window it divides by.

    application: mfu over C_run. phase: mfu over one phase's window. kernel: one device call's window C_kernel; resident
    (no DMA command,
     beat or IMEM load) gives kernel_utilization_resident, otherwise kernel_utilization_streamed. Kernel scope
    is refused unless the window makes exactly one device call (or region markers bracket it). `atlas_enabled`
    (C_atlas / C_run) is printed beside every level."""
    ctx = ctx or {}
    enabled = metrics.get('atlas_enabled', {})
    extra = {'atlas_enabled': enabled.get('value') if enabled.get('status') == 'ok' else None}
    if scope == 'kernel':
        if 'C_kernel.problem' in ctx:
            return dict({'scope': scope, 'level': 'kernel', 'metric': None, 'value': None, 'window': 'C_kernel',
                         'reason': ctx['C_kernel.problem'][0]}, **extra)
        if metrics.get('kernel_utilization_resident', {}).get('status') == 'ok':
            level, metric = 'kernel resident', 'kernel_utilization_resident'
        elif metrics.get('kernel_utilization_streamed', {}).get('status') in ('ok', 'inconsistent'):
            level, metric = 'kernel streamed', 'kernel_utilization_streamed'
            if ctx.get('inputs_resident', (False,))[0]:
                level = 'kernel streamed (inputs resident, writes stream out)'
        else:
            reason = metrics.get('kernel_utilization_streamed', {}).get('reason', '')
            return dict({'scope': scope, 'level': 'kernel', 'metric': None, 'value': None, 'window': 'C_kernel',
                         'reason': reason if reason.startswith(('needs', 'kernel', 'the deployment'))
                         and 'resident' not in reason else
                         'needs the PMU DMA and IMEM counters to tell a resident window from a streamed one'}, **extra)
    else:
        level, metric = scope, 'mfu'
    r = metrics.get(metric, {})
    out = dict({'scope': scope, 'level': level, 'metric': metric,
                'value': r.get('value') if r.get('status') == 'ok' else None,
                'kind': r.get('kind'), 'window': r.get('window')}, **extra)
    if r.get('status') != 'ok':
        out['reason'] = r.get('reason')
    one = metrics.get(f'{metric}.one_mxu')
    if one and one.get('status') == 'ok':
        out['one_mxu'] = {'metric': f'{metric}.one_mxu', 'value': one['value'], 'kind': one['kind']}
    if scope != 'kernel' and metrics.get('mfu_atlas', {}).get('status') == 'ok':
        a = metrics['mfu_atlas']
        out['mfu_atlas'] = {'metric': 'mfu_atlas', 'value': a['value'], 'kind': a['kind'], 'window': 'C_atlas'}
    return out


def _roof_short(entry):
    label = entry['roof'].split(',')[0].split(' (')[0] if entry['bytes_per_cycle'] else entry['roof']
    bw = entry['bytes_per_cycle']
    if bw is None:
        return label
    rate = f'{bw["read"]:.4g}' if bw['read'] == bw['write'] else f'{bw["read"]:.4g}/{bw["write"]:.4g}'
    return f'{label} {rate} B/cycle'


def ladder(result):
    """The levels of utilization for one window, from the top (METHODOLOGY, "The ladder of levels"), as rows
    {level, name, scope, window, one_mxu, both, no_overlap, bound, kind,
     role}; a measured level without its window carries
    `reason` instead.

    Kernel scope: 1 peak, 2 compute-only attainable, 3 compute utilization (resident, C_kernel), 4 kernel attainable per
    DRAM roof, 5 streamed kernel utilization (C_kernel). Application and phase scope: 1, 2, 6 attainable per DRAM roof in
    workload scope (caps 7 mfu over C_run) and in Atlas scope (caps 7 mfu_atlas over C_atlas). Schedule estimates
    (vmem, unfused, pattern traffic) are rows with level None and role `estimate`: they are not bound levels. Reference
    rates are not bounds and are not in the ladder."""
    m = result['metrics']
    att = result.get('attainable') or {}
    scope = (result.get('scope') or {}).get('scope', 'application')
    rows = [{'level': 1, 'name': 'peak', 'scope': 'workload', 'one_mxu': 1.0, 'both': 1.0, 'kind': 'derived',
             'role': 'bound'}]
    co = att.get('compute_only')
    if co:
        rows.append({'level': 2, 'name': 'compute-only attainable (padding, VPU)', 'scope': 'workload',
                     'both': co['utilization'], 'one_mxu': co.get('one_mxu',
                                                                  {}).get('utilization'), 'bound': co['bound'],
                     'kind': co['kind'], 'role': 'bound'})

    def measured(level, name, metric, need, row_scope='workload'):
        r = m.get(metric, {})
        if r.get('status') == 'ok':
            return {'level': level, 'name': name, 'metric': metric, 'scope': row_scope, 'window': r.get('window'),
                    'both': r['value'], 'kind': r['kind'], 'one_mxu': (m.get(f'{metric}.one_mxu') or {}).get('value')}
        return {'level': level, 'name': name, 'metric': metric, 'scope': row_scope, 'reason': r.get('reason') or need}

    def roofs(level, what, which):
        return [{'level': level if e['role'] == 'bound' else None, 'role': e['role'],
                 'name': f'{what}, {e["traffic"]} traffic, {_roof_short(e)}'
                         + ('' if e.get('applies', True) else ' (does not apply: resident window)'),
                 'scope': e['scope'], 'window': e['window'], 'both': e['utilization'],
                 'no_overlap': e['no_overlap']['utilization'], 'one_mxu': e['one_mxu']['utilization'],
                 'bound': e['bound'],
                 'kind': e['kind'], 'attainable': key}
                for key, e in att.items() if key != 'compute_only' and e['scope'] == which]

    if scope == 'kernel':
        rows.append(measured(3, 'compute utilization (resident kernel)', 'kernel_utilization_resident',
                             'needs a measured kernel window with no DMA'))
        rows += roofs(4, 'kernel attainable', 'workload') + roofs(4, 'kernel attainable (Atlas scope)', 'atlas')
        rows.append(measured(5, 'streamed kernel utilization', 'kernel_utilization_streamed',
                             'needs a measured kernel window with DMA'))
    else:
        rows += roofs(6, f'{scope} attainable', 'workload')
        rows.append(measured(7, f'{scope} MFU', 'mfu', 'needs a measured window'))
        rows += roofs(6, 'Atlas attainable', 'atlas')
        rows.append(measured(7, 'mfu_atlas (W_model_atlas over C_atlas)', 'mfu_atlas',
                             'needs W_model_atlas and pmu.core.run_cycles', 'atlas'))
    return rows


def headline(result):
    """The headline numbers and their kinds, for tables."""
    m = result['metrics']
    keys = ('mfu', 'hfu', 'mfu_atlas', 'kernel_utilization_resident', 'attainable_utilization', 'roofline_efficiency')
    return {k: {'value': m[k]['value'], 'kind': m[k].get('kind'), 'reason': m[k].get('reason')} for k in keys if k in m}


# Text ---------------------------------------------------------------------------------------------------------------

HEADLINE = ('mfu', 'hfu', 'mfu_atlas', 'kernel_utilization_resident', 'kernel_utilization_streamed',
            'attainable_utilization', 'roofline_efficiency')
HINTS = {    # what to pass when a headline input is missing
    'W_model': 'pass --work', 'W_padded': 'pass --work', 'Q_compulsory': 'pass --work', 'C_run': 'pass --measure',
    'W_executed': 'pass --census, or a --work that carries one',
    'W_model_atlas': 'pass a census or the compiled program',
    'resident': 'needs the PMU DMA and IMEM counters (--measure)', 'C_atlas': 'needs pmu.core.run_cycles (--measure)',
    'B_sustained': 'sustained DRAM bandwidth is not measured on this platform: pass --sustained B/cycle with '
             '--sustained-receipt (a DMA probe run), or read the per-roof attainable block',
    'L_unloaded': 'the DMA probe measures the unloaded round trip (case D1)'}
UNITS_NOTE = ('busy = fraction of C_run the unit is busy (PMU); utilization = work / (peak x C_run), executed counts '
              'padding, model only model work; model/busy and executed/busy = those utilizations over busy')


def fmt(value, unit=''):
    """A value for print: a ratio as a percentage, an integer with thousands separators, a float to 4 significant
    digits, a dict as key:value pairs; '-' for none."""
    if value is None:
        return '-'
    if isinstance(value, dict):
        return ', '.join(f'{k}:{v}' for k, v in value.items())
    if isinstance(value, (bool, str)):
        return str(value)
    if unit == 'ratio':
        return f'{value:.4%}'
    return (f'{value:,}' if isinstance(value, int) else f'{value:,.4g}') + (f' {unit}' if unit else '')


def table(header, rows, markdown=False):
    """Lines of a table: aligned columns (the last one unpadded), or Markdown."""
    rows = [[str(x) for x in r] for r in rows]
    if markdown:
        return [f'| {" | ".join(header)} |', '|' + ' --- |' * len(header)] + [f'| {" | ".join(r)} |' for r in rows]
    widths = [max(map(len, col)) for col in zip(header, *rows)]
    return ['  ' + '  '.join(f'{x:<{w}}' for x, w in zip(r, widths)).rstrip() for r in [header, *rows]]


def _cell(c):
    """`value kind` of a units-table cell: '-' when unavailable, INCONSISTENT when its inputs contradict each other."""
    if c is not None and c.get('status') == 'inconsistent':
        return 'INCONSISTENT'
    return '-' if c is None or c.get('value') is None else f'{fmt(c["value"], c["unit"])} {c.get("kind") or ""}'


def _unavailable(result, name):
    """Why a metric is unavailable, with what to pass for each missing input (T_sol spelled out)."""
    reason = result['metrics'][name].get('reason') or 'unavailable'
    if not reason.startswith('needs '):
        return reason
    groups = {}
    for symbol in reason.removeprefix('needs ').split(', '):
        if symbol == 'T_sol_overlap':
            for s in ('W_padded', 'B_sustained'):
                if s not in result.get('inputs', {}):
                    groups.setdefault(HINTS[s], []).append(f'{s} (for T_sol_overlap)' if s == 'B_sustained' else s)
        else:
            groups.setdefault(HINTS.get(symbol, ''), []).append(symbol)
    return 'needs ' + '; '.join(', '.join(dict.fromkeys(s)) + (f' ({hint})' if hint else '') for hint,
                                s in groups.items())


def scope_text(result):
    """The scope line: the level, the metric that answers it and its window, and atlas_enabled."""
    s = result.get('scope') or {}
    enabled = f'; atlas_enabled (C_atlas / C_run) {fmt(s["atlas_enabled"], "ratio")}' if s.get('atlas_enabled') is not None else ''
    if s.get('metric') is None or s.get('value') is None:
        return f'{s.get("level", s.get("scope"))}: unavailable: {s.get("reason")}{enabled}'
    return (f'{s["level"]}: {s["metric"]} {fmt(s["value"], "ratio")} {s.get("kind")} over {s.get("window") or "-"}'
            + (f' (one MXU: {fmt(s["one_mxu"]["value"], "ratio")})' if s.get('one_mxu') else '')
            + (f'; mfu_atlas {fmt(s["mfu_atlas"]["value"], "ratio")} over C_atlas' if s.get('mfu_atlas') else '')
            + enabled)


def tables(result, markdown=False, families=None, unavailable=False):
    """A metrics result as [(title, lines)], aligned text or Markdown: the units, the headline metrics (a value or why
    not, with what to pass), attainable per roof, the reference rates and every other metric."""
    out = []
    units = [r for r in result.get('units') or [] if any(r[k] and r[k].get('value') is not None for k in ('busy', 'executed'))]
    if units:
        lines = table(['unit', 'busy', 'executed util.', 'model util.', 'model/busy', 'executed/busy'],
                      [[r['unit']] + [_cell(r[k]) for k in UNIT_COLUMNS] for r in units], markdown)
        notes = [f'{r["unit"]}: ' + '; '.join(f'{a["metric"]} {fmt(a["value"], a["unit"])}' for a in r['also'] if a
                                               and a.get('value') is not None) for r in units]
        roof = next((r['roof'] for r in units if isinstance(r.get('roof'), dict)), None)
        if roof:
            notes.append(f'dma utilization = Atlas DMA occupancy of the busier serial-link direction: per 32 B '
                         f'transaction {roof["msg"]:g} link cycles of data one way and {roof["hdr"]:g} of request or '
                         f'acknowledgement the other, {roof["ratio"]:g} core cycles per link cycle; host traffic on the link is not '
                         f'counted')
        lines += [''] * markdown + [line for n in notes if not n.endswith(': ') for line in (
            [f'- {n}'] if markdown else textwrap.wrap(n, 110, initial_indent='  ', subsequent_indent='  '))]
        out.append((f'units ({UNITS_NOTE})', lines))
    rows = []
    for name in HEADLINE:
        r = result['metrics'].get(name)
        if r is None or (r['status'] == 'unavailable' and name == 'kernel_utilization_streamed'
                         and 'defined for a kernel' in (r.get('reason') or '')):
            continue
        label = f'{name} [{r["window"]}]' if r.get('window') else name
        if r['status'] == 'ok':
            rows.append([label, fmt(r['value'], r['unit']), r['kind'], ', '.join(r['evidence'])])
        elif r['status'] == 'inconsistent':
            rows.append([label, f'INCONSISTENT ({fmt(r["value"], r["unit"])})', '-', r['reason']])
        else:
            rows.append([label, 'unavailable', '-', _unavailable(result, name)])
    out.append(('headline (kind: measured, simulated, counted, derived, estimated or recorded; window: C_run, C_atlas '
                'or C_kernel; '
                'see docs/perf/METHODOLOGY.md)', table(['metric', 'value', 'kind', 'evidence or reason'], rows,
                                                       markdown)))
    att = result.get('attainable') or {}
    co = att.get('compute_only')
    rows = [[key, e['scope'], e['role'] + ('' if e.get('applies', True) else ' (n/a)'), fmt(e['utilization'], 'ratio'),
             fmt(e.get('per_dispatch', {}).get('utilization'), 'ratio'), fmt(e['no_overlap']['utilization'], 'ratio'),
             fmt(e['one_mxu']['utilization'], 'ratio'), e['bound'], e['kind'],
             f'{e["roofline_efficiency"]["value"]:.4%} overlap, {e["roofline_efficiency"]["no_overlap"]:.4%} no '
             f'overlap, over {e["window"]} ({e["roofline_efficiency"]["kind"]})' if isinstance(e.get('roofline_efficiency'), dict)
             else '-'] for key, e in att.items() if key != 'compute_only']
    if co or rows:
        lines = [f'compute only: {co["utilization"]:.4%} (one MXU {co["one_mxu"]["utilization"]:.4%}), bound '
                 f'{co["bound"]}, {co["kind"]}; padding bound {fmt(co["padding_bound"], "ratio")}'] if co else []
        if rows:
            lines += table(['traffic@roof', 'scope', 'role', 'overlap', 'per dispatch', 'no overlap', 'one MXU',
                            'bound', 'kind',
                            'roofline efficiency'], rows, markdown)
        lines += [f'{"- " if markdown else "  "}{k}: unavailable: {why}'
                  for k, why in (result.get('attainable_unavailable') or {}).items()]
        out.append(('attainable (traffic@roof; overlap = T_sol_overlap, every resource overlapped, a bound; per '
                    'dispatch = T_sol_per_dispatch, launches one after another, a bound; no overlap = T_sol_no_overlap, an '
                    'estimate; workload scope over C_run, Atlas scope over C_atlas)',
                    lines))
    for ref in result.get('reference_rates') or ():
        at = ', '.join(f'{t} {v["utilization"]:.4%}' for t, v in ref['at_rate'].items())
        out.append((f'reference rate, not a roof: {ref["label"]}, {ref["bytes_per_cycle"]:.4g} B/cycle'
                    + (f'; utilization at that rate (not a bound): {at}' if at else ''), []))
    rows = [[name, r['unit'], r.get('window') or '-', r.get('kind', '-'),
             'INCONSISTENT' if r['status'] == 'inconsistent' else f'unavailable ({r.get("reason")})'
             if r['status'] != 'ok' else fmt(r['value'], 'ratio' if r['unit'] == 'ratio' else '')]
            for name, r in result['metrics'].items() if name not in HEADLINE
            and (unavailable or r['status'] != 'unavailable') and (not families or r['family'] in families)]
    out.append(('all available metrics' + (' and why the others are unavailable' if unavailable else
                                           ' (--all also lists the unavailable ones)'),
                table(['metric', 'unit', 'window', 'kind', 'value'], rows, markdown)))
    return out
