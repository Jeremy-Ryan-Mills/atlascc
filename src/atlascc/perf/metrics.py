"""Evaluate the metric catalog for one window: platform + work + traffic + census + measurement.

`evaluate()` is the only place utilization numbers are computed. It builds the symbol context the catalog uses
(see `catalog.py`), evaluates every entry, checks that the inputs belong together (`consistency`), and labels each
result with the evidence its inputs carry:

    measured     window cycles and PMU counters from a run receipt or UART log
    counted      exact counts from the FX graph or the compiled program (MACs, element ops, launches)
    theoretical  compulsory traffic (Q.ideal, Q.device)
    estimated    a schedule estimate (Q.unfused, Q.vmem), an assumed placement, a census the program contradicts,
                 a bandwidth given without a receipt
    derived      a platform quantity computed from RTL facts
    model-param  a platform parameter taken from npu_model and not yet confirmed in RTL
    simulated    window cycles produced by the npu_model cycle model

A metric's `kind` is the weakest kind among its inputs, ranked estimated < model-param < simulated < measured;
exact inputs (counted, theoretical, derived) do not weaken it, and a metric with only exact inputs is
`analytical`. A metric whose inputs are missing is `unavailable` with the reason. A metric whose inputs contradict
each other (a census that cannot have produced the run, a PMU readout that breaks an identity, a ratio above 1) is
`inconsistent`: its value is kept for diagnosis, the reason is given, and the run is listed in `problems`.

Windows. `C` is the host rdcycle span around `merlin_deployment_run()`. `C_a` (Atlas-active) is
`pmu.core.run_cycles`. `C_k` (kernel) is `pmu.core.run_cycles` when the compiled program shows the window makes
exactly one device call; otherwise kernel scope is refused. Each result names the window it divides by.

The result also carries `units` (busy next to utilization per unit), `scope` (the level the window is reported
at), `windows`, `attainable` (bounds per traffic model and DRAM roof, in workload or device scope),
`reference_rates` (observed rates that are not roofs) and `consistency`.
"""

import textwrap

from . import catalog as cat
from . import platform as plat
from . import pmu as pmu_
from . import traffic as traf

SCHEMA = 'atlas.perf.metrics'
SCOPES = ('application', 'phase', 'kernel')
ATTAINABLE_TRAFFIC = ('ideal', 'vmem', 'unfused', 'pattern', 'device', 'issued')
DEVICE_TRAFFIC = ('device', 'issued')
LATENCY_BUCKETS = ('0_15', '16_31', '32_63', '64_127', '128_255', '256_511', '512_1023', '1024_plus')
WEAK_KINDS = ('estimated', 'model-param', 'simulated', 'measured')
"""Evidence that weakens a metric, weakest first; the weakest present is the metric's kind."""
WORK_SIDE = ('W', 'V_', 'Q.', 'T_sol', 'launches', 'calls', 'N_vload', 'N_vstore', 'N_xlu', 'N_instr', 'T_vpu_issued')
MXU0_CAVEAT = ('MXU0 (systolic array) reaches its peak only with alternating accumulators: a matmul on the accumulator '
               'another is filling waits for the registered row-0 writeback, a 64-cycle stride '
               '(mxu.sa_same_accumulator_stride), so a single accumulator chain (a K loop with M <= 32) runs at 50 % '
               'of the MXU0 peak (read from SystolicArraySequencer.scala, not measured on a run). MXU1 sustains its '
               'peak on one accumulator')

VPU_SYMBOLS = ('V_1', 'V_2', 'V_r', 'P_vpu', 'P_vpu2', 'P_vpu_red')
V_DEVICE = ('V_device.1', 'V_device.2', 'V_device.r')
V_ISSUED = ('V_issued.1', 'V_issued.2', 'V_issued.r')


def vpu_cycles(ctx, prefix='V_', sep=''):
    """Peak-equivalent VPU cycles of element ops (`catalog.vpu_cycles`) from a context: `prefix`/`sep` select the graph
    (`V_1`), device (`V_device.1`) or issued (`V_issued.1`) counts."""
    return cat.vpu_cycles({k: v[0] for k, v in ctx.items()}, prefix, sep)


def _status_evidence(status):
    return {'rtl': 'derived', 'derived': 'derived', 'software': 'derived', 'model': 'model-param',
            'measured': 'measured'}.get(status, status)


PLATFORM_SYMBOLS = (
    ('P', 'mxu.peak_macs_per_cycle'), ('P_each', 'mxu.peak_macs_per_cycle_each'),
    ('P_vpu', 'vpu.peak_ops_per_cycle'), ('P_vpu2', 'vpu.peak_binary_ops_per_cycle'),
    ('P_vpu_red', 'vpu.peak_reduction_ops_per_cycle'), ('B_raw', 'dram.link_raw_bytes_per_cycle'),
    ('B_read', 'dram.link_read_bytes_per_cycle'), ('B_write', 'dram.link_write_bytes_per_cycle'),
    ('B_vmem', 'vmem.lsu_bytes_per_cycle'), ('B_vload', 'lsu.vload_bytes_per_cycle'),
    ('B_vstore', 'lsu.vstore_bytes_per_cycle'), ('link.ratio', 'serial_tl.core_cycles_per_link_cycle'),
    ('link.msg', 'serial_tl.message_link_cycles'), ('link.hdr', 'serial_tl.header_link_cycles'),
    ('tile_macs', 'mxu.tile_macs'),
)
FACT_SYMBOLS = (
    ('T_lsu', 'lsu.vload_cycles'), ('T_xlu', 'xlu.transpose_cycles'),
    ('N_inflight', 'dma.max_in_flight'), ('beat', 'dma.beat_bytes'), ('N_banks.vmem', 'vmem.banks'),
    ('L.mxu0', 'mxu.matmul_busy_cycles_mxu0'), ('L.mxu1', 'mxu.matmul_busy_cycles_mxu1'),
    ('T_tile', 'mxu.tile_cycles'),
)
CENSUS_SYMBOLS = ('W_issued', 'W_host', 'W_issued.mxu0', 'W_issued.mxu1', 'W.mxu0', 'W.mxu1', 'W_device',
                  'W_pad_device', *V_DEVICE, *V_ISSUED)
PROGRAM_SYMBOLS = (('N_vload', 'vload_commands'), ('N_vstore', 'vstore_commands'), ('N_xlu', 'xlu_commands'),
                   ('N_instr', 'instructions_retired'), ('T_vpu_issued', 'vpu_paired_cycles'))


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
    if platform['kind'] == 'model':
        for symbol, name in (('B_read', 'dram.model_read_bytes_per_cycle'), ('B_write', 'dram.model_write_bytes_per_cycle')):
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
        put('B_sus', *sustained_evidence(sustained))
    elif platform['kind'] == 'model' and 'B_read' in ctx:
        put('B_sus', min(ctx['B_read'][0], ctx.get('B_write', ctx['B_read'])[0]), 'model-param')

    if work is not None:
        t = work['totals']
        put('W', t['macs'], 'counted')
        put('W_pad', t['padded_macs'], 'counted')
        ops = t['vpu_ops']
        put('V_1', ops.get('unary', 0) + ops.get('transcendental', 0), 'counted')
        put('V_2', ops.get('binary', 0), 'counted')
        put('V_r', ops.get('reduction', 0), 'counted')
        if traffic is None and work.get('nodes'):
            traffic = traf.traffic(work)
    if traffic is not None:
        for name, model in traffic.items():
            put(f'Q.{name}', model['bytes'], model['kind'])
            put(f'Q.{name}.read', model.get('read_bytes'), model['kind'])
            put(f'Q.{name}.write', model.get('write_bytes'), model['kind'])
    if census is not None:
        evidence = census.get('evidence', 'counted')
        for key in CENSUS_SYMBOLS:
            put(key, census.get(key), evidence)
        exact = 'theoretical' if evidence == 'counted' else evidence
        put('Q.device', census.get('Q_device'), exact)
        put('Q.device_padded', census.get('Q_device_padded'), exact)
        put('launches', census.get('launches_recorded'), 'counted')
        put('calls', census.get('calls'), 'counted')
        for symbol, key in PROGRAM_SYMBOLS:
            put(symbol, (census.get('program') or {}).get(key), 'counted')
    if measurement is not None:
        _measurement_symbols(ctx, put, measurement, scope)
    _device_element_ops(ctx)
    for name, traffic_model in (('T_sol', 'ideal'), ('T_sol.vmem', 'vmem')):
        roof = _sustained_roof(ctx)
        if roof is None or f'Q.{traffic_model}' not in ctx:
            continue
        entry = _bound(ctx, 'workload', traffic_model, roof)
        if entry is not None:
            put(name, entry['cycles'][entry['bound']], tuple(entry['evidence']))
            ctx[f'{name}.bound'] = (entry['bound'], 'derived')
            ctx[f'{name}.parts'] = (entry['cycles'], 'derived')
    return ctx


def _measurement_symbols(ctx, put, measurement, scope):
    problem = measurement_problem(measurement)
    if problem:
        ctx['measurement.problem'] = (problem, 'measured')
        return
    evidence = 'measured' if measurement.get('source') != 'npu-model' else 'simulated'
    put('C', measurement.get('cycles'), evidence)
    counters = measurement.get('counters', {})
    if measurement.get('window_override'):
        ctx['pmu.withheld'] = ('the PMU counters cover the whole run, not the window given with --window-cycles', evidence)
        counters = {}
    for name, value in counters.items():
        put(f'pmu.{name}', value, evidence)
    if 'core.run_cycles' in counters:
        put('C_a', counters['core.run_cycles'], evidence)
    if all(k in counters for k in ('dma.commands', 'dma.beats_issued', 'imem.host_write_words')):
        put('resident', counters['dma.commands'] == 0 and counters['dma.beats_issued'] == 0
            and counters['imem.host_write_words'] == 0, evidence)
    if all(k in counters for k in ('dma.read.transactions_issued', 'dma.read.bytes_completed')):
        put('inputs_resident', counters['dma.read.transactions_issued'] == 0
            and counters['dma.read.bytes_completed'] == 0, evidence)
    if scope != 'kernel':
        return
    calls = ctx.get('calls', (None,))[0]
    if measurement.get('source') == 'npu-model' and 'C' in ctx:
        put('C_k', ctx['C'][0], evidence)
        ctx['C_k.basis'] = ('npu_model simulates the device program alone: its window is the kernel window', evidence)
    elif measurement.get('kernel_cycles') is not None:
        put('C_k', measurement['kernel_cycles'], evidence)
        ctx['C_k.basis'] = ('region markers around the device call', evidence)
    elif 'C_a' not in ctx:
        ctx['C_k.problem'] = ('kernel scope needs pmu.core.run_cycles (or region markers around the call)', evidence)
    elif calls is None:
        ctx['C_k.problem'] = ('kernel scope needs the compiled program (pass it) to show the window makes one device '
                              'call, or region markers around the call', evidence)
    elif calls != 1:
        ctx['C_k.problem'] = (f'the deployment makes {calls:,} device calls; kernel scope needs exactly one, or region '
                              'markers around the call', evidence)
    else:
        put('C_k', ctx['C_a'][0], evidence)
        ctx['C_k.basis'] = ('one device call: C_k = pmu.core.run_cycles', evidence)


def _device_element_ops(ctx):
    """Settle V_device and V_host. The device cannot execute more element ops than it issues: with no VPU command
    in the window (PMU) or none in the compiled program, V_device is 0 whatever the graph placed on device nodes.
    V_host is then the rest of the graph's element ops. Disagreements are recorded in `placement.problems`."""
    problems = []
    zero = None
    if ctx.get('pmu.vpu.commands', (None,))[0] == 0:
        zero = ('the PMU counted no VPU command in the window', ctx['pmu.vpu.commands'][1])
    elif all(k in ctx for k in V_ISSUED) and not sum(ctx[k][0] for k in V_ISSUED):
        zero = ('the compiled program issues no VPU element op', ctx[V_ISSUED[0]][1])
    if zero:
        placed = sum(ctx[k][0] for k in V_DEVICE if k in ctx)
        if placed:
            problems.append(f'the graph places {placed:,} element ops on device nodes, but {zero[0]}: '
                            f'counted as host or MXU work')
        for k in V_DEVICE:
            ctx[k] = (0, zero[1])
        if zero[0].startswith('the PMU'):
            for k in V_ISSUED:
                ctx.setdefault(k, (0, zero[1]))
    if all(k in ctx for k in V_DEVICE + V_ISSUED):
        device, issued = sum(ctx[k][0] for k in V_DEVICE), sum(ctx[k][0] for k in V_ISSUED)
        if device > issued:
            problems.append(f'the graph places {device:,} element ops on the device, more than the {issued:,} the '
                            f'compiled program issues')
    if all(k in ctx for k in V_DEVICE + ('V_1', 'V_2', 'V_r')):
        found = set().union(*(evidences(ctx[k][1]) for k in V_DEVICE + ('V_1',)))
        ctx['V_host'] = (ctx['V_1'][0] + ctx['V_2'][0] + ctx['V_r'][0] - sum(ctx[k][0] for k in V_DEVICE),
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
    """The kind of a value from the evidence of its inputs: the weakest of estimated < model-param < simulated <
    measured present, else analytical (counted, theoretical and derived inputs are exact)."""
    found = evidences(found) if not isinstance(found, set) else found
    return next((k for k in WEAK_KINDS if k in found), 'analytical')


def _work_side(symbols):
    return any(s.startswith(WORK_SIDE) for s in symbols)


def _run_side(symbols):
    return any(s in ('C', 'C_a', 'C_k', 'resident', 'inputs_resident') or s.startswith('pmu.') for s in symbols)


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
            results[entry['name']] = dict(base, reason=f'defined for a {" or ".join(entry["scopes"])} window only (pass '
                                                       f'--scope {entry["scopes"][0]} when the window is one)')
            continue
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
    att = attainable(platform, ctx, scope)
    checks = consistency(ctx, results, att, comparison, platform)
    _mark_inconsistent(results, checks)
    failed = [c for c in checks if c['status'] == 'fail']
    out = {
        'schema': SCHEMA,
        'platform': {'id': platform['id'], 'name': platform['name'], 'kind': platform['kind'], 'sources': platform['sources']},
        'workload': (work or {}).get('workload', {}),
        'window': None if measurement is None else {
            'cycles': measurement.get('cycles'), 'source': measurement.get('source'),
            'definition': measurement.get('window'), 'provenance': measurement.get('provenance', [])},
        'windows': windows_block(ctx, measurement),
        'census': census,
        'metrics': results,
        'attainable': att,
        'reference_rates': reference_rates(platform, ctx),
        'accounting': {u: accounting(ctx, u) for u in ('mxu0', 'mxu1')},
        'inputs': {k: {'value': v[0], 'evidence': sorted(evidences(v[1]))} for k, v in ctx.items()
                   if not isinstance(v[0], (dict, list)) and not k.startswith('pmu.') and not k.endswith(_NOTES)},
        'measurement_problem': ctx.get('measurement.problem', (None,))[0],
        'consistency': {'checks': checks, 'failed': len(failed)},
        'problems': ctx.get('placement.problems', ([],))[0] + [f'inconsistent: {c["name"]}: {c["detail"]}' for c in failed],
    }
    out['units'] = units(out['metrics'], ctx)
    out['scope'] = scope_block(out['metrics'], scope, ctx)
    if 'T_sol.parts' in ctx:
        out['speed_of_light'] = {'parts_cycles': ctx['T_sol.parts'][0], 'bound': ctx['T_sol.bound'][0]}
    return out


def _missing_reason(entry, missing, ctx):
    withheld = [s for s in missing if s.startswith('pmu.') or s in ('C_a', 'resident', 'inputs_resident')]
    if withheld and 'pmu.withheld' in ctx:
        return ctx['pmu.withheld'][0]
    if 'C_k' in missing and 'C_k.problem' in ctx:
        return ctx['C_k.problem'][0]
    return 'needs ' + ', '.join(missing)


def windows_block(ctx, measurement):
    """The windows this result uses: {symbol: {cycles, definition, evidence} or {reason}}."""
    if measurement is None:
        return {}
    out = {}
    for symbol in ('C', 'C_a', 'C_k'):
        if symbol in ctx:
            basis = ctx.get(f'{symbol}.basis', (None,))[0]
            definition = cat.WINDOWS[symbol]
            if symbol == 'C' and measurement.get('window'):
                definition = f'C: {measurement["window"]}'
            out[symbol] = {'cycles': ctx[symbol][0], 'definition': definition + (f' ({basis})' if basis else ''),
                           'evidence': sorted(evidences(ctx[symbol][1]))}
        elif symbol == 'C_k' and 'C_k.problem' in ctx:
            out[symbol] = {'reason': ctx['C_k.problem'][0]}
    return out


# Consistency --------------------------------------------------------------------------------------------------------

def _check(name, status, detail, affects=('work', 'run'), only=None):
    """One consistency check. `affects` says which results a failure marks inconsistent: ('work', 'run') every
    metric that combines work-side inputs (W, V, Q, census) with run-side ones (C, C_a, C_k, PMU); a list of symbol
    prefixes ('pmu.lsu.') any metric using one of them; `only` restricts it to named results."""
    return {'name': name, 'status': status, 'detail': detail, 'affects': list(affects), 'only': only}


def consistency(ctx, results, att, comparison=None, platform=None):
    """Checks that the window's inputs belong together. Failures make the affected metrics `inconsistent` and put the
    run in `problems`:

    - PMU identities (`pmu.identities`): dropped commands, window-edge crossings, gating losses, illegal conflicts.
    - The PMU span against C: 0 <= imem.observation_cycles - C < 1024.
    - Census work against the PMU, per MXU with n = W_issued.mxuN / tile MACs matmuls: n <= mxuN.commands,
      tile_cycles x n <= mxuN.compute_cycles <= L_mxuN x n (= when the matmuls do not overlap).
    - The compiled program against the run (`comparison`): every predicted count exact; timing counters
      (compute_cycles, data_cycles) between their overlap bounds, exact when the commands do not overlap.
    - Every bounded ratio at most 1, and every bound no slower than the measured window it caps."""
    checks = []
    counters = {k[4:]: v[0] for k, v in ctx.items() if k.startswith('pmu.') and k != 'pmu.withheld'}
    if len(counters) == len(pmu_.events()):
        for i in pmu_.identities(counters, platform):
            checks.append(_check(f'PMU identity {i["name"]}', 'pass' if i['holds'] else 'fail',
                                 f'{i["lhs"]:,} {"=" if i["relation"] == "==" else "<="} {i["rhs"]:,} expected; '
                                 f'{i["describe"]}', i['affects']))
        if 'C' in ctx:
            w = pmu_.window_check({'counters': counters, 'cycles': ctx['C'][0]})
            checks.append(_check('PMU span against C', 'pass' if w['holds'] else 'fail',
                                 w['describe'], ('pmu.', 'C_a', 'C_k')))
    tile = ctx.get('tile_macs', (None,))[0]
    t_tile = ctx.get('T_tile', (None,))[0]
    for u in ('mxu0', 'mxu1'):
        if f'W_issued.{u}' not in ctx or f'pmu.{u}.compute_cycles' not in ctx or not tile or not t_tile:
            continue
        n = ctx[f'W_issued.{u}'][0] / tile
        compute, commands = ctx[f'pmu.{u}.compute_cycles'][0], ctx.get(f'pmu.{u}.commands', (None,))[0]
        latency = ctx.get(f'L.{u}', (None,))[0]
        low, high = t_tile * n, (latency * n if latency else None)
        ok = (commands is None or n <= commands) and compute >= low and (high is None or compute <= high)
        detail = (f'the census issues {n:,.0f} matmuls on {u} (W_issued.{u} / {tile:,}); the PMU counted '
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
    for name, r in results.items():
        entry = _ENTRIES.get(name)
        if r['status'] == 'ok' and entry and cat.is_bounded(entry) and isinstance(r['value'], (int, float)) \
                and not isinstance(r['value'], bool) and r['value'] > 1 + 1e-9:
            checks.append(_check(f'{name} at most 1', 'fail', f'{name} = {r["value"]:.6g}: a utilization or share '
                                 'above 1 means the inputs do not describe the same run', only=[name]))
    preloaded = ctx.get('resident', (False,))[0] or ctx.get('inputs_resident', (False,))[0]
    for key, e in att.items():
        eff = e.get('roofline_efficiency')
        # operands preloaded before the window never crossed DRAM inside it: a DRAM bound does not cap such a window
        if isinstance(eff, dict) and eff['value'] > 1 + 1e-9 and _kind(set(e['evidence'])) != 'estimated' \
                and not (preloaded and e['bound'] == 'dram'):
            checks.append(_check(f'bound {key} no slower than the run', 'fail',
                                 f'its speed of light {eff["value"]:.4g} x the measured window {e["window"]}: the '
                                 'bound or its inputs are wrong', only=['roofline_efficiency']))
    return checks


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
    all bytes). Observed rates are reference rates, not roofs (`reference_rates`)."""
    out = []
    if 'B_raw' in ctx:
        out.append({'name': 'dram.link_raw_bytes_per_cycle', 'label': 'serial-TL raw', 'mode': 'duplex',
                    'read': ctx['B_raw'][0], 'write': ctx['B_raw'][0], 'evidence': evidences(ctx['B_raw'][1])})
    if 'B_read' in ctx and 'B_write' in ctx:
        model = platform['kind'] == 'model'
        link = not model and all(k in ctx for k in ('link.ratio', 'link.msg', 'link.hdr'))
        out.append({'name': 'dram.model' if model else 'dram.link_protocol',
                    'label': 'npu_model DRAM curve' if model else 'serial-TL protocol ceiling',
                    'mode': 'shared' if model else ('link' if link else 'duplex'),
                    'read': ctx['B_read'][0], 'write': ctx['B_write'][0], 'evidence': evidences(ctx['B_read'][1])})
    if 'B_sus' in ctx:
        out.append(_sustained_roof(ctx))
    return out


def _sustained_roof(ctx):
    if 'B_sus' not in ctx:
        return None
    return {'name': 'sustained', 'label': 'sustained DRAM bandwidth', 'mode': 'combined', 'read': ctx['B_sus'][0],
            'write': ctx['B_sus'][0], 'evidence': evidences(ctx['B_sus'][1])}


def link_cycles(ctx, read_bytes, write_bytes):
    """(T_in, T_out) core cycles of the serial link for that traffic: per 32 B beat, a read is a header-only request
    out and a data message in, a write the reverse. The DMA issues commands in order through one A port, so reads and
    writes overlap only at command tails: max(T_in, T_out) is optimistic for a mix."""
    beat = ctx.get('beat', (32,))[0]
    ratio, msg, hdr = (ctx[k][0] for k in ('link.ratio', 'link.msg', 'link.hdr'))
    n_r, n_w = read_bytes / beat, write_bytes / beat
    return ratio * (msg * n_r + hdr * n_w), ratio * (msg * n_w + hdr * n_r)


def _dram_cycles(ctx, model, roof):
    """DRAM time of traffic model `model` under one roof, honoring how the roof's directions combine."""
    q = ctx[f'Q.{model}'][0]
    r = ctx.get(f'Q.{model}.read', (None,))[0]
    w = ctx.get(f'Q.{model}.write', (None,))[0]
    mode, read_bw, write_bw = roof['mode'], roof['read'], roof['write']
    split = r is not None and w is not None
    if mode == 'link':
        return max(link_cycles(ctx, r, w)) if split else max(link_cycles(ctx, q, 0))
    if mode == 'duplex' and split:
        return max(r / read_bw, w / write_bw)
    if mode == 'shared' and split:
        return r / read_bw + w / write_bw
    return q / read_bw


def _terms(ctx, scope, traffic):
    """Speed-of-light terms (cycles) of one scope, without the DRAM term: {name: cycles}, the one-MXU MXU term, the
    numerator (W or W_device) and the work-side symbols used. None when a needed input is missing.

    workload: mxu W_pad / P, vpu T_vpu of the graph, lsu every DRAM byte through the LSU once (reads by VLOAD, writes
    by VSTORE). device, Q.device: mxu W_pad_device / P, vpu T_vpu of V_device, lsu as above. device, Q.issued: the
    compiled program: mxu the busier MXU's issued MACs at P_each, vpu its issued ops (paired across unit groups), lsu
    its VLOADs and VSTOREs at T_lsu each, xlu its transposes at T_xlu, scalar one cycle per retired instruction."""
    has = lambda *keys: all(k in ctx for k in keys)
    v = lambda k: ctx[k][0]
    terms, used = {}, []
    if scope == 'workload':
        if not has('W', 'W_pad', 'P', 'P_each'):
            return None
        num, mxu, one, used = v('W'), v('W_pad') / v('P'), v('W_pad') / v('P_each'), ['W', 'W_pad']
        if has(*VPU_SYMBOLS):
            terms['vpu'] = vpu_cycles(ctx)
    elif traffic == 'device':
        if not has('W_device', 'W_pad_device', 'P', 'P_each'):
            return None
        num, mxu, one = v('W_device'), v('W_pad_device') / v('P'), v('W_pad_device') / v('P_each')
        used = ['W_device', 'W_pad_device']
        if has(*V_DEVICE, 'P_vpu', 'P_vpu2', 'P_vpu_red'):
            terms['vpu'] = vpu_cycles(ctx, 'V_device', '.')
    else:
        if not has('W_device', 'W_issued', 'P', 'P_each'):
            return None
        num, used = v('W_device'), ['W_device', 'W_issued']
        if has('W_issued.mxu0', 'W_issued.mxu1'):
            mxu = max(v('W_issued.mxu0'), v('W_issued.mxu1')) / v('P_each')
        else:
            mxu = v('W_issued') / v('P')
        one = v('W_issued') / v('P_each')
        if 'T_vpu_issued' in ctx:
            terms['vpu'] = v('T_vpu_issued')
        elif has(*V_ISSUED, 'P_vpu', 'P_vpu2', 'P_vpu_red'):
            terms['vpu'] = vpu_cycles(ctx, 'V_issued', '.')
        if has('N_vload', 'N_vstore', 'T_lsu'):
            terms['lsu'] = (v('N_vload'), v('N_vstore'))
        if has('N_xlu', 'T_xlu'):
            terms['xlu'] = v('N_xlu') * v('T_xlu')
        if 'N_instr' in ctx:
            terms['scalar'] = v('N_instr')
    if 'lsu' not in terms and has(f'Q.{traffic}', 'B_vload', 'B_vstore'):
        r, w = ctx.get(f'Q.{traffic}.read', (None,))[0], ctx.get(f'Q.{traffic}.write', (None,))[0]
        if r is None or w is None:
            r, w = v(f'Q.{traffic}'), 0
        terms['lsu'] = (r / v('B_vload') / v('T_lsu'), w / v('B_vstore') / v('T_lsu')) if 'T_lsu' in ctx else None
        if terms['lsu'] is None:
            del terms['lsu']
    return {'num': num, 'mxu': mxu, 'one': one, 'terms': terms, 'used': used}


def _bound(ctx, scope, traffic, roof=None, one_mxu=False):
    """One bound: {cycles (overlap terms), bound, utilization, serial {cycles, utilization}, one_mxu, evidence}.
    T_sol.max = max of the terms (hardware overlaps every resource); T_sol.serial = their sum (no two resources at
    once, as today's fenced programs run)."""
    t = _terms(ctx, scope, traffic)
    if t is None or 'P' not in ctx:
        return None
    lsu_cmds = t['terms'].get('lsu')
    t_lsu = ctx.get('T_lsu', (None,))[0]
    parts = {'mxu': t['mxu']}
    serial = {'mxu': t['mxu']}
    for name, value in t['terms'].items():
        if name == 'lsu':
            load, store = lsu_cmds
            parts['lsu'], serial['lsu'] = max(load, store) * t_lsu, (load + store) * t_lsu
        else:
            parts[name] = serial[name] = value
    evidence = {'counted'} | evidences(ctx['P'][1])
    for symbol in t['used']:
        evidence |= evidences(ctx[symbol][1])
    if roof is not None:
        parts['dram'] = serial['dram'] = _dram_cycles(ctx, traffic, roof)
        evidence |= roof['evidence'] | evidences(ctx[f'Q.{traffic}'][1])
    bound = max(parts, key=parts.get)
    p = ctx['P'][0]
    one_parts = dict(parts, mxu=t['one'])
    one_bound = max(one_parts, key=one_parts.get)
    total = sum(serial.values())
    return {'cycles': parts, 'bound': bound, 'utilization': t['num'] / (p * parts[bound]),
            'serial': {'cycles': total, 'parts': serial, 'utilization': t['num'] / (p * total)},
            'one_mxu': {'utilization': t['num'] / (ctx['P_each'][0] * one_parts[one_bound]), 'bound': one_bound,
                        'cycles': one_parts},
            'evidence': sorted(evidence)}


def attainable(platform, ctx, scope='application'):
    """Bounds of the window against every DRAM roof of the platform, per traffic model, in two scopes:

    - workload (`ideal`, `vmem`, `unfused`, `pattern`): W over W_pad, the graph's element ops and its traffic; the
      roofline efficiency divides by C.
    - device (`device` = Q.device, `issued` = Q.issued): W_device over the device's padded or issued work, its element
      ops and its traffic; the roofline efficiency divides by C_a (Atlas-active cycles).

    In kernel scope both divide by the kernel window C_k.

    Each entry: utilization (T_sol.max, hardware overlap) and `serial` (T_sol.serial, the sum: today's fenced
    software), the bounding resource, the terms, a one-MXU value with P_each, the kind (the weakest of its inputs,
    the roof's evidence included) and, given a measured window, the roofline efficiency T_sol / window. Observed
    rates (K64) are not roofs: see `reference_rates`."""
    out = {}
    co = _bound(ctx, 'workload', None)
    if co is not None:
        out['compute_only'] = {'scope': 'workload', 'utilization': co['utilization'], 'bound': co['bound'],
                               'cycles': co['cycles'], 'padding_bound': ctx['W'][0] / ctx['W_pad'][0] if ctx['W_pad'][0] else None,
                               'kind': _kind(set(co['evidence'])), 'evidence': co['evidence'],
                               'one_mxu': {k: co['one_mxu'][k] for k in ('utilization', 'bound')},
                               'caveat': MXU0_CAVEAT}
    roofs = _roofs(platform, ctx)
    for traffic in ATTAINABLE_TRAFFIC:
        if f'Q.{traffic}' not in ctx:
            continue
        bound_scope = 'device' if traffic in DEVICE_TRAFFIC else 'workload'
        window = 'C_k' if scope == 'kernel' else ('C_a' if bound_scope == 'device' else 'C')
        for roof in roofs:
            e = _bound(ctx, bound_scope, traffic, roof)
            if e is None:
                continue
            entry = {'scope': bound_scope, 'traffic': traffic, 'roof': roof['label'], 'mode': roof['mode'],
                     'bytes_per_cycle': {'read': roof['read'], 'write': roof['write']}, 'window': window,
                     'utilization': e['utilization'], 'bound': e['bound'], 'cycles': e['cycles'], 'serial': e['serial'],
                     'one_mxu': e['one_mxu'], 'kind': _kind(set(e['evidence'])), 'evidence': e['evidence']}
            if window in ctx:
                ev = set(e['evidence']) | evidences(ctx[window][1])
                entry['roofline_efficiency'] = {'value': e['cycles'][e['bound']] / ctx[window][0], 'window': window,
                                                'serial': e['serial']['cycles'] / ctx[window][0], 'evidence': sorted(ev),
                                                'kind': _kind(ev)}
            out[f'{traffic}@{roof["name"]}'] = entry
    return out


def reference_rates(platform, ctx):
    """Observed DRAM rates recorded on the platform (quantity `dram.observed_bytes_per_cycle`, e.g. K64's DMA rate).
    Each is a lower bound on the sustained bandwidth, never a roof: a workload can and does run faster (TinyLlama
    moved 0.108 B/cycle while outstanding, 25 % above K64). With traffic, the cycles the traffic would take at that
    rate are given for comparison, labelled `not a bound`."""
    out = []
    for m in platform['measurements']:
        if m.get('quantity') != 'dram.observed_bytes_per_cycle' or not m.get('value'):
            continue
        entry = {'name': f'measured.{m["id"]}', 'label': f'{m.get("description", m["id"])}', 'role':
                 'reference rate (lower bound on sustained), not a roof', 'bytes_per_cycle': m['value'],
                 'evidence': ['measured'], 'at_rate': {}}
        for traffic in ATTAINABLE_TRAFFIC:
            if f'Q.{traffic}' not in ctx:
                continue
            scope = 'device' if traffic in DEVICE_TRAFFIC else 'workload'
            t = _terms(ctx, scope, traffic)
            if t is None:
                continue
            cycles = ctx[f'Q.{traffic}'][0] / m['value']
            entry['at_rate'][traffic] = {'scope': scope, 'cycles': cycles,
                                         'utilization': t['num'] / (ctx['P'][0] * max(cycles, t['mxu'])),
                                         'one_mxu': t['num'] / (ctx['P_each'][0] * max(cycles, t['one'])),
                                         'note': 'not a bound: the sustained bandwidth can be higher'}
        out.append(entry)
    return out


def accounting(ctx, unit):
    """Definition 6: partition of one MXU's window cycles. Sums exactly to C when every part is available."""
    if 'C' not in ctx or 'P_each' not in ctx:
        return None
    c, peak = ctx['C'][0], ctx['P_each'][0]
    out = {'window_cycles': c}
    compute = ctx.get(f'pmu.{unit}.compute_cycles', (None,))[0]
    issued = ctx.get(f'W_issued.{unit}', (None,))[0]
    useful = ctx.get(f'W.{unit}', (None,))[0]
    if compute is None:
        return {'window_cycles': c, 'status': 'unavailable', 'reason': f'needs pmu.{unit}.compute_cycles'}
    out['not_computing'] = c - compute
    if issued is not None:
        out['overhead'] = compute - issued / peak
        if useful is not None:
            out['useful'] = useful / peak
            out['padding'] = (issued - useful) / peak
        else:
            out['issued'] = issued / peak
            out['note'] = f'useful/padding split needs W.{unit}'
    else:
        out['computing'] = compute
        out['note'] = f'useful/padding/overhead split needs W_issued.{unit}'
    out['fractions'] = {k: v / c for k, v in out.items() if isinstance(v, (int, float)) and k != 'window_cycles'}
    return out


# Units, scope and ladder --------------------------------------------------------------------------------------------

UNIT_ROWS = (
    # unit, busy, other metrics shown beside it, issued utilization, useful utilization, useful per busy, issued per busy
    ('mxu0', 'mxu0.compute_busy', ('mxu0.data_busy', 'mxu0.push_pop_pressure'), 'mxu0.issued_utilization',
     'mxu0.useful_utilization', 'mxu0.useful_per_busy', 'mxu0.issued_per_busy'),
    ('mxu1', 'mxu1.compute_busy', ('mxu1.data_busy', 'mxu1.push_pop_pressure'), 'mxu1.issued_utilization',
     'mxu1.useful_utilization', 'mxu1.useful_per_busy', 'mxu1.issued_per_busy'),
    ('mxu (both)', 'mxu.compute_busy', ('mxu.data_busy',), 'hfu', 'mxu.useful_utilization', 'mxu.useful_per_busy',
     'mxu.issued_per_busy'),
    ('vpu', 'vpu.active', (), 'vpu.issued_utilization', 'vpu.useful_utilization', 'vpu.useful_per_busy',
     'vpu.issued_per_busy'),
    ('xlu', 'xlu.active', (), 'xlu.utilization', None, None, None),
    ('lsu.vload', 'lsu.vload_active', (), 'lsu.vload_utilization', None, None, None),
    ('lsu.vstore', 'lsu.vstore_active', (), 'lsu.vstore_utilization', None, None, None),
    ('vmem ports', None, ('vmem.banks_used',), 'vmem.port_utilization', None, None, None),
    ('dma (any channel)', 'dma.active', ('dma.outstanding', 'dma.read.bytes', 'dma.write.bytes', 'dma.write.inflight_share',
                                         'dma.request_backpressure_share', 'dma.link_in.atlas_occupancy',
                                         'dma.link_out.atlas_occupancy'),
     'dma.link_occupancy', None, None, 'dma.link_occupancy_per_busy'),
    ('core', 'atlas_enabled', ('core.executing', 'core.dma_fence_stall', 'core.other_stall'), 'core.issue_utilization',
     None, None, None),
)
UNIT_COLUMNS = ('busy', 'issued', 'useful', 'useful_per_busy', 'issued_per_busy')


def units(metrics, ctx=None):
    """Busy next to utilization for every unit: [{unit, busy, also, issued, useful, useful_per_busy, issued_per_busy}],
    each cell {metric, value, kind, unit, window} (value None with the reason when unavailable).

    Busy is the fraction of the window the unit's busy signal is high (PMU). Utilization is work over peak x window:
    issued counts what the hardware executed (padding included), useful only model work. `useful_per_busy` and
    `issued_per_busy` are those utilizations over busy. The DMA engine moves bytes, not model work: its utilization is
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
    for unit, busy, also, issued, useful, per_busy, issued_busy in UNIT_ROWS:
        row = {'unit': unit, 'busy': cell(busy), 'also': [cell(a) for a in also], 'issued': cell(issued),
               'useful': cell(useful), 'useful_per_busy': cell(per_busy), 'issued_per_busy': cell(issued_busy)}
        if unit.startswith('dma') and ctx is not None and all(k in ctx for k in ('link.ratio', 'link.msg', 'link.hdr')):
            row['roof'] = {'label': 'serial-link model', 'ratio': ctx['link.ratio'][0], 'msg': ctx['link.msg'][0],
                           'hdr': ctx['link.hdr'][0]}
        rows.append(row)
    return rows


def scope_block(metrics, scope, ctx=None):
    """The level the window is reported at, the metric that answers it and the window it divides by.

    application: mfu over C. phase: mfu over one phase's window. kernel: one device call's window C_k; resident
    (no DMA command, beat or IMEM load) gives compute_utilization, otherwise streamed_kernel_utilization. Kernel scope
    is refused unless the window makes exactly one device call (or region markers bracket it). `atlas_enabled`
    (C_a / C) is printed beside every level."""
    ctx = ctx or {}
    enabled = metrics.get('atlas_enabled', {})
    extra = {'atlas_enabled': enabled.get('value') if enabled.get('status') == 'ok' else None}
    if scope == 'kernel':
        if 'C_k.problem' in ctx:
            return dict({'scope': scope, 'level': 'kernel', 'metric': None, 'value': None, 'window': 'C_k',
                         'reason': ctx['C_k.problem'][0]}, **extra)
        if metrics.get('compute_utilization', {}).get('status') == 'ok':
            level, metric = 'kernel resident', 'compute_utilization'
        elif metrics.get('streamed_kernel_utilization', {}).get('status') in ('ok', 'inconsistent'):
            level, metric = 'kernel streamed', 'streamed_kernel_utilization'
            if ctx.get('inputs_resident', (False,))[0]:
                level = 'kernel streamed (inputs resident, writes stream out)'
        else:
            reason = metrics.get('streamed_kernel_utilization', {}).get('reason', '')
            return dict({'scope': scope, 'level': 'kernel', 'metric': None, 'value': None, 'window': 'C_k',
                         'reason': reason if reason.startswith(('needs', 'kernel', 'the deployment'))
                         and 'resident' not in reason else
                         'needs the PMU DMA and IMEM counters to tell a resident window from a streamed one'}, **extra)
    else:
        level, metric = scope, 'mfu'
    r = metrics.get(metric, {})
    out = dict({'scope': scope, 'level': level, 'metric': metric, 'value': r.get('value') if r.get('status') == 'ok' else None,
                'kind': r.get('kind'), 'window': r.get('window')}, **extra)
    if r.get('status') != 'ok':
        out['reason'] = r.get('reason')
    one = metrics.get(f'{metric}.one_mxu')
    if one and one.get('status') == 'ok':
        out['one_mxu'] = {'metric': f'{metric}.one_mxu', 'value': one['value'], 'kind': one['kind']}
    if scope != 'kernel' and metrics.get('atlas_active_mfu', {}).get('status') == 'ok':
        a = metrics['atlas_active_mfu']
        out['atlas_active'] = {'metric': 'atlas_active_mfu', 'value': a['value'], 'kind': a['kind'], 'window': 'C_a'}
    return out


def _roof_short(entry):
    label = entry['roof'].split(',')[0].split(' (')[0]
    bw = entry['bytes_per_cycle']
    rate = f'{bw["read"]:.4g}' if bw['read'] == bw['write'] else f'{bw["read"]:.4g}/{bw["write"]:.4g}'
    return f'{label} {rate} B/cycle'


def ladder(result):
    """The levels of utilization for one window, from the top (METHODOLOGY, "The ladder of levels"), as rows
    {level, name, scope, window, one_mxu, both, serial, bound, kind}; a measured level without its window carries
    `reason` instead.

    Kernel scope: 1 peak, 2 compute-only attainable, 3 compute utilization (resident, C_k), 4 kernel attainable per
    DRAM roof, 5 streamed kernel utilization (C_k). Application and phase scope: 1, 2, 6 attainable per DRAM roof in
    workload scope (caps 7 MFU over C) and in device scope (caps 7 Atlas-active MFU over C_a). Reference rates are not
    bounds and are not in the ladder."""
    m = result['metrics']
    att = result.get('attainable') or {}
    scope = (result.get('scope') or {}).get('scope', 'application')
    rows = [{'level': 1, 'name': 'peak', 'scope': 'workload', 'one_mxu': 1.0, 'both': 1.0, 'kind': 'derived'}]
    co = att.get('compute_only')
    if co:
        rows.append({'level': 2, 'name': 'compute-only attainable (padding, VPU)', 'scope': 'workload',
                     'both': co['utilization'], 'one_mxu': co.get('one_mxu', {}).get('utilization'), 'bound': co['bound'],
                     'kind': co['kind']})

    def measured(level, name, metric, need, row_scope='workload'):
        r = m.get(metric, {})
        if r.get('status') == 'ok':
            return {'level': level, 'name': name, 'metric': metric, 'scope': row_scope, 'window': r.get('window'),
                    'both': r['value'], 'kind': r['kind'], 'one_mxu': (m.get(f'{metric}.one_mxu') or {}).get('value')}
        return {'level': level, 'name': name, 'metric': metric, 'scope': row_scope, 'reason': r.get('reason') or need}

    def roofs(level, what, which):
        return [{'level': level, 'name': f'{what}, {e["traffic"]} traffic, {_roof_short(e)}', 'scope': e['scope'],
                 'window': e['window'], 'both': e['utilization'], 'serial': e['serial']['utilization'],
                 'one_mxu': e['one_mxu']['utilization'], 'bound': e['bound'], 'kind': e['kind'], 'attainable': key}
                for key, e in att.items() if key != 'compute_only' and e['scope'] == which]

    if scope == 'kernel':
        rows.append(measured(3, 'compute utilization (resident kernel)', 'compute_utilization',
                             'needs a measured kernel window with no DMA'))
        rows += roofs(4, 'kernel attainable', 'workload') + roofs(4, 'kernel attainable (compiled program)', 'device')
        rows.append(measured(5, 'streamed kernel utilization', 'streamed_kernel_utilization',
                             'needs a measured kernel window with DMA'))
    else:
        rows += roofs(6, f'{scope} attainable', 'workload')
        rows.append(measured(7, f'{scope} MFU', 'mfu', 'needs a measured window'))
        rows += roofs(6, 'device attainable', 'device')
        rows.append(measured(7, 'Atlas-active MFU (device MACs)', 'atlas_active_mfu',
                             'needs device MACs and pmu.core.run_cycles', 'device'))
    return rows


def headline(result):
    """The headline numbers and their kinds, for tables."""
    m = result['metrics']
    keys = ('mfu', 'hfu', 'atlas_active_mfu', 'compute_utilization', 'attainable_utilization', 'roofline_efficiency')
    return {k: (m[k]['value'], m[k].get('kind'), m[k].get('reason')) for k in keys if k in m}


# Text ---------------------------------------------------------------------------------------------------------------

HEADLINE = ('mfu', 'hfu', 'atlas_active_mfu', 'compute_utilization', 'streamed_kernel_utilization',
            'attainable_utilization', 'roofline_efficiency')
HINTS = {    # what to pass when a headline input is missing
    'W': 'pass --work', 'W_pad': 'pass --work', 'Q.ideal': 'pass --work', 'C': 'pass --measure',
    'W_issued': 'pass --census, or a --work that carries one', 'W_device': 'pass a census or the compiled program',
    'resident': 'needs the PMU DMA and IMEM counters (--measure)', 'C_a': 'needs pmu.core.run_cycles (--measure)',
    'B_sus': 'sustained DRAM bandwidth is not measured on this platform: pass --sustained B/cycle with '
             '--sustained-receipt (a DMA probe run), or read the per-roof attainable block'}
UNITS_NOTE = ('busy = fraction of C the unit is busy (PMU); utilization = work / (peak x C), issued counts padding, '
              'useful only model work; useful/busy and issued/busy = those utilizations over busy')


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
        if symbol == 'T_sol':
            for s in ('W_pad', 'Q.ideal', 'B_sus'):
                if s not in result.get('inputs', {}):
                    groups.setdefault(HINTS[s], []).append(f'T_sol.{s}' if s == 'B_sus' else s)
        else:
            groups.setdefault(HINTS.get(symbol, ''), []).append(symbol)
    return 'needs ' + '; '.join(', '.join(dict.fromkeys(s)) + (f' ({hint})' if hint else '') for hint, s in groups.items())


def scope_text(result):
    """The scope line: the level, the metric that answers it and its window, and atlas_enabled."""
    s = result.get('scope') or {}
    enabled = f'; atlas_enabled (C_a / C) {fmt(s["atlas_enabled"], "ratio")}' if s.get('atlas_enabled') is not None else ''
    if s.get('metric') is None or s.get('value') is None:
        return f'{s.get("level", s.get("scope"))}: unavailable: {s.get("reason")}{enabled}'
    return (f'{s["level"]}: {s["metric"]} {fmt(s["value"], "ratio")} {s.get("kind")} over {s.get("window") or "-"}'
            + (f' (one MXU: {fmt(s["one_mxu"]["value"], "ratio")})' if s.get('one_mxu') else '')
            + (f'; atlas_active_mfu {fmt(s["atlas_active"]["value"], "ratio")} over C_a' if s.get('atlas_active') else '')
            + enabled)


def tables(result, markdown=False, families=None, unavailable=False):
    """A metrics result as [(title, lines)], aligned text or Markdown: the units, the headline metrics (a value or why
    not, with what to pass), attainable per roof, the reference rates and every other metric."""
    out = []
    units = [r for r in result.get('units') or [] if any(r[k] and r[k].get('value') is not None for k in ('busy', 'issued'))]
    if units:
        lines = table(['unit', 'busy', 'issued util.', 'useful util.', 'useful/busy', 'issued/busy'],
                      [[r['unit']] + [_cell(r[k]) for k in UNIT_COLUMNS] for r in units], markdown)
        notes = [f'{r["unit"]}: ' + '; '.join(f'{a["metric"]} {fmt(a["value"], a["unit"])}' for a in r['also'] if a
                                               and a.get('value') is not None) for r in units]
        roof = next((r['roof'] for r in units if isinstance(r.get('roof'), dict)), None)
        if roof:
            notes.append(f'dma utilization = Atlas DMA occupancy of the busier serial-link direction: per 32 B transaction '
                         f'{roof["msg"]:g} link cycles of data one way and {roof["hdr"]:g} of request or acknowledgement '
                         f'the other, {roof["ratio"]:g} core cycles per link cycle; host traffic on the link is not counted')
        lines += [''] * markdown + [line for n in notes if not n.endswith(': ') for line in (
            [f'- {n}'] if markdown else textwrap.wrap(n, 110, initial_indent='  ', subsequent_indent='  '))]
        out.append((f'units ({UNITS_NOTE})', lines))
    rows = []
    for name in HEADLINE:
        r = result['metrics'].get(name)
        if r is None or (r['status'] == 'unavailable' and name == 'streamed_kernel_utilization'
                         and 'defined for a kernel' in (r.get('reason') or '')):
            continue
        label = f'{name} [{r["window"]}]' if r.get('window') else name
        if r['status'] == 'ok':
            rows.append([label, fmt(r['value'], r['unit']), r['kind'], ', '.join(r['evidence'])])
        elif r['status'] == 'inconsistent':
            rows.append([label, f'INCONSISTENT ({fmt(r["value"], r["unit"])})', '-', r['reason']])
        else:
            rows.append([label, 'unavailable', '-', _unavailable(result, name)])
    out.append(('headline (kind: measured, simulated, model-param, analytical or estimated; window: C, C_a or C_k; see '
                'docs/perf/METHODOLOGY.md)', table(['metric', 'value', 'kind', 'evidence or reason'], rows, markdown)))
    att = result.get('attainable') or {}
    co = att.get('compute_only')
    rows = [[key, e['scope'], fmt(e['utilization'], 'ratio'), fmt(e['serial']['utilization'], 'ratio'),
             fmt(e['one_mxu']['utilization'], 'ratio'), e['bound'], e['kind'],
             f'{e["roofline_efficiency"]["value"]:.4%} max, {e["roofline_efficiency"]["serial"]:.4%} serial over '
             f'{e["window"]} ({e["roofline_efficiency"]["kind"]})' if isinstance(e.get('roofline_efficiency'), dict)
             else '-'] for key, e in att.items() if key != 'compute_only']
    if co or rows:
        lines = [f'compute only: {co["utilization"]:.4%} (one MXU {co["one_mxu"]["utilization"]:.4%}), bound '
                 f'{co["bound"]}, {co["kind"]}; padding bound {fmt(co["padding_bound"], "ratio")}'] if co else []
        if rows:
            lines += table(['traffic@roof', 'scope', 'max', 'serial', 'one MXU', 'bound', 'kind', 'roofline efficiency'],
                           rows, markdown)
        out.append(('attainable (traffic@roof; max = hardware overlap, serial = no overlap; workload scope over C, '
                    'device scope over C_a)', lines))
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
