"""Characterize TinyLlama and SmolVLA on the Atlas platforms with `atlascc.perf`.

Produces, under OUT:
  work/*.json            work, traffic and intensity per workload (model level, with per-layer tables)
  metrics/*.json         every metric per (workload, platform); counted or derived unless a measurement is given
  summary.json, summary.md

Inputs are paths on the machine that has the models (all optional; missing ones are skipped):
  --tinyllama-config DIR     Hugging Face config dir of TinyLlama-1.1B-Chat (reference graphs)
  --tinyllama-graphs DIR     deployed TL100 graphs: DIR/{prefill,decode}/model.pt2
  --tinyllama-compiled DIR   the deployment's compiled/ directory (issued-work census, the compiled program)
  --tinyllama-program FILE   the deployment's program.json (trace call map; default: beside the compiled/ directory)
  --tinyllama-run FILE       TL100 run receipt or UART log of that deployment (measured window)
  --smolvla-graphs DIR       deployed SmolVLA graphs: DIR/{prefix,denoise,action_decode}/model.pt2
  --receipt FILE[=COMPILED] ...  other TL100 run receipts to evaluate (for example the K32 and K64 kernels), each with
                             its compiled deployment when given (issued work, Q_program and the predicted counters)

Every number this writes is labelled by kind (measured, simulated, counted, derived, estimated) and every bound-like
number by role (bound, estimate, reference). Nothing here turns an estimate into a measurement: measured metrics
need --tinyllama-run or --receipt. summary.json's receipt lists every input file with its sha256.
"""

import argparse
from pathlib import Path

from atlascc.perf import artifacts
from atlascc.perf import compiled as cp
from atlascc.perf import metrics as mx
from atlascc.perf import models
from atlascc.perf import platform as plat
from atlascc.perf import pmu
from atlascc.perf import receipt
from atlascc.perf import traffic as traf

BATCHES = (1, 4, 16, 64)
INPUTS = []                     # every input file read, for summary.json's receipt


def _read(*paths):
    for path in paths:
        if path and str(path) not in INPUTS:
            INPUTS.append(str(path))
    return [p for p in paths if p]


def _slim(work):
    out = {k: v for k, v in work.items() if k not in ('nodes', 'tensors')}
    if 'vmem_estimate' in out.get('traffic', {}):
        out['traffic'] = {k: dict(v) for k, v in out['traffic'].items()}
    return out


def _record(out, name, work, inputs, census=None):
    work['traffic'] = work.get('traffic') or traf.traffic(work)
    work['intensity'] = traf.intensity(work, work['traffic'])
    if census is not None:
        work['census'] = census
    receipt.write(out / 'work' / f'{name}.json', receipt.stamp(_slim(work), inputs, 'examples/perf/characterize.py'))
    return work


def _evaluate(out, name, platform_id, work, measurement=None, census=None, inputs=(), compiled=None):
    """Every metric of one workload on one platform; with the compiled program, its issued work and traffic join
    the census and the traffic models, and its predicted PMU counters are checked against the run."""
    p = plat.load(platform_id)
    traffic, census = dict(work['traffic']), census or work.get('census')
    comparison = None
    if compiled is not None:
        traffic['program'] = compiled['traffic']['program']
        census, _ = cp.merge_census(census, compiled)
        if measurement is not None:
            comparison = cp.compare(compiled, measurement)
    result = mx.evaluate(p, work=work, traffic=traffic, census=census, measurement=measurement, comparison=comparison)
    receipt.write(out / 'metrics' / f'{name}@{platform_id}.json', receipt.stamp(result, inputs,
                                                                                'examples/perf/characterize.py'))
    return result


def tinyllama_reference(out, config, rows):
    _read(Path(config) / 'config.json')
    works = {}
    for seq in (32, 128, 512):
        w = models.huggingface_causal_lm(config, phase='prefill', seq=seq)
        works[f'tinyllama-ref-prefill-s{seq}'] = _record(out, f'tinyllama-ref-prefill-s{seq}', w, [])
    for context in (32, 512):
        base = models.huggingface_causal_lm(config, phase='decode', seq=1, context=context)
        for batch in BATCHES:
            w = models.scale_batch(base, batch) if batch > 1 else base
            name = f'tinyllama-ref-decode-c{context}-b{batch}'
            works[name] = _record(out, name, w, [])
    for name, w in works.items():
        rows.append(_row(name, w))
    return works


def _row(name, work, metrics=None):
    """One summary row: each value with its kind. A batch-scaled row is estimated (derived from batch 1)."""
    t, oi, tr = work['totals'], work['intensity'], work['traffic']
    exact = 'estimated' if work['workload'].get('batch_scaled') else 'counted'
    compulsory = 'compulsory' if 'compulsory' in tr else 'compulsory_per_phase'
    census = work.get('census') or {}
    device = census['W_model_atlas'] / census['W_padded_atlas'] if census.get('W_padded_atlas') else None
    row = {'workload': name, 'batch_scaled': exact == 'estimated', 'compulsory': compulsory,
           'macs': t['macs'], 'padded_macs': t['padded_macs'], 'padding_efficiency': t['padding_efficiency'],
           'padding_efficiency_atlas': device, 'vpu_ops': t['vpu_ops_total'],
           'Q_compulsory': tr[compulsory]['bytes'], 'Q_vmem_estimate': tr['vmem_estimate']['bytes'],
           'OI_compulsory': oi[compulsory]['flop_per_byte'], 'OI_vmem_estimate': oi['vmem_estimate']['flop_per_byte'],
           'kinds': {'macs': exact, 'padded_macs': exact, 'padding_efficiency': exact, 'vpu_ops': exact,
                     'padding_efficiency_atlas': census.get('evidence_of', {}).get('W_model_atlas',
                                                                                   census.get('evidence'))
                     if device is not None else None, 'Q_compulsory': exact, 'OI_compulsory': exact,
                     'Q_vmem_estimate': 'estimated', 'OI_vmem_estimate': 'estimated'}}
    if metrics:
        row.update(metrics)
    return row


def _attainable(result):
    out = {}
    for key, entry in result['attainable'].items():
        out[key] = {'utilization': entry['utilization'], 'bound': entry['bound'], 'kind': entry['kind'],
                    'role': entry['role'], 'scope': entry.get('scope',
                                                              'workload'), 'applies': entry.get('applies', True)}
        if 'no_overlap' in entry:
            out[key]['no_overlap'] = {'utilization': entry['no_overlap']['utilization'], 'role': 'estimate'}
        if 'per_dispatch' in entry:
            out[key]['per_dispatch'] = {'utilization': entry['per_dispatch']['utilization'], 'role': 'bound'}
        if (entry.get('mxu_terms') or {}).get('this_program') is not None:
            out[key]['mxu_terms'] = entry['mxu_terms']
        if 'roofline_efficiency' in entry:
            r = entry['roofline_efficiency']
            out[key]['roofline_efficiency'] = {'value': r['value'], 'kind': r['kind'], 'window': r['window']}
            out[key]['window'] = r['window']
    return out


# Whole-window catalog metrics shown in summary.md next to the headline (all in metrics/*.json).
MEASURED_DETAIL = ('atlas_enabled', 'padding_efficiency_atlas', 'core.dma_fence_stall', 'core.executing',
                   'core.other_stall',
                   'mxu0.busy', 'mxu1.busy', 'mxu1.busy_atlas', 'mxu1.utilization_model',
                   'mxu1.utilization_executed', 'mxu1.padding_efficiency', 'mxu1.executed_per_busy',
                   'mxu1.model_per_busy',
                   'mxu1.data_busy', 'mxu1.push_pop_pressure', 'vpu.busy', 'lsu.vload.utilization_executed',
                   'dma.bytes',
                   'dma.bandwidth', 'dma.bandwidth_outstanding', 'dma.busy', 'dma.link_occupancy',
                   'dma.link_in.atlas_occupancy', 'dma.link_out.atlas_occupancy', 'dma.read.payload_vs_stream_ceiling',
                   'dma.request_backpressure_share', 'dma.write.inflight_share', 'dma.read.mean_latency',
                   'dma.read.latency_share_1024_plus', 'dma.mean_inflight_beats', 'dma.concurrency_ceiling',
                   'vmem.port_utilization', 'imem.host_busy', 'imem.words_per_launch', 'OI_per_dispatch',
                   'OI_pmu', 'OI_pmu_executed', 'traffic.prediction', 'traffic.partial_sums', 'traffic.rereads',
                   'traffic.dma_padding', 'traffic.amplification', 'host_mac_share', 'pmu.window_agreement')


def _compiled(path):
    """The static analysis of a compiled deployment, decoded with the artifact's ISA view when it is one."""
    return cp.analyze_deployment(path, isa=artifacts.isa_for(Path(path))) if path else None


def tinyllama_deployed(out, graphs, compiled, run, rows, summary, program=None):
    prefill = models.analyze_graph(Path(graphs) / 'prefill' / 'model.pt2', {'model': 'tinyllama', 'phase': 'prefill',
                                                                            'graph': 'deployed'})
    decode = models.analyze_graph(Path(graphs) / 'decode' / 'model.pt2', {'model': 'tinyllama', 'phase': 'decode',
                                                                          'graph': 'deployed'})
    inputs = _read(Path(graphs) / 'prefill' / 'model.pt2', Path(graphs) / 'decode' / 'model.pt2')
    analysis = _compiled(compiled)
    if analysis:
        _read(*cp.files(analysis, compiled))
    works = [(prefill, 1), (decode, 1)]
    census = cp.from_deployment(analysis, works) if analysis else cp.graph_census(works)
    used = (analysis or {}).get('census', {}).get('mxus_used') or []
    parts = []
    for name, w in (('prefill', prefill), ('decode', decode)):
        _record(out, f'tinyllama-tl100-{name}', w, inputs, cp.graph_census([(w, 1)],
                                                                           mxu=used[0] if len(used) == 1 else None))
        rows.append(_row(f'tinyllama-tl100-{name}', w))
        parts.append((name, w, w['traffic'], 1))
    window, traffic = models.combine(parts, 'tinyllama prefill+decode (TL100 deployment)')
    window['traffic'] = traffic
    window['intensity'] = traf.intensity(window, traffic)
    window['census'] = census
    receipt.write(out / 'work' / 'tinyllama-tl100-window.json', receipt.stamp(window, inputs,
                                                                              'examples/perf/characterize.py'))
    rows.append(_row('tinyllama-tl100-window', window))
    summary['tinyllama_census'] = census
    measurement = pmu.load(_read(run)[0]) if run else None
    if measurement is not None and measurement.get('regions') and analysis:
        summary['tinyllama_trace'] = trace_summary(out, analysis, works, measurement, run, program)
    if measurement is not None and measurement.get('cycles') is None:
        measurement = None          # trace only: no completed window yet
    for platform_id in ('tl100', 'npu-model'):
        result = _evaluate(out, 'tinyllama-tl100-window', platform_id, window,
                           measurement=measurement if platform_id == 'tl100' else None, census=census,
                           inputs=inputs + ([run] if run and platform_id == 'tl100' else []), compiled=analysis)
        summary.setdefault('attainable', {})[f'tinyllama-tl100-window@{platform_id}'] = _attainable(result)
        if measurement is not None and platform_id == 'tl100':
            summary['tinyllama_measured'] = mx.headline(result)
            m = result['metrics']
            summary['tinyllama_measured_detail'] = {
                k: {'value': m[k]['value'], 'kind': m[k].get('kind'), 'unit': m[k].get('unit')}
                for k in MEASURED_DETAIL if k in m}
            summary['tinyllama_measured_cycles'] = measurement['cycles']
    return {'tinyllama-tl100-prefill': prefill, 'tinyllama-tl100-decode': decode, 'tinyllama-tl100-window': window}


def trace_summary(out, analysis, works, measurement, run, program=None):
    """Measured per-window rates of a region-traced run, and the totals of the complete windows by phase."""
    program = Path(program) if program else Path(analysis['compiled_dir']).parent / 'program.json'
    _read(program)
    doc = cp.trace(analysis, program, works, measurement)
    receipt.write(out / 'tinyllama-trace.json', receipt.stamp(doc, [run, program], 'examples/perf/characterize.py'))
    return {'check': doc['check'], 'windows': len(doc['windows']), 'phases': doc['phases']}


def smolvla_deployed(out, graphs, rows, summary):
    works = {}
    phases = {}
    for phase in ('prefix', 'denoise', 'action_decode'):
        path = Path(graphs) / phase / 'model.pt2'
        _read(path)
        w = models.analyze_graph(path, {'model': 'smolvla', 'phase': phase, 'graph': 'deployed'})
        phases[phase] = (w, path)
    for batch in BATCHES:
        parts = []
        for phase, count in (('prefix', 1), ('denoise', 10), ('action_decode', 1)):
            w = models.scale_batch(phases[phase][0], batch) if batch > 1 else phases[phase][0]
            w['traffic'] = traf.traffic(w)
            w['intensity'] = traf.intensity(w, w['traffic'])
            if batch == 1:
                _record(out, f'smolvla-{phase}', w, [phases[phase][1]], cp.graph_census([(w, 1)]))
                rows.append(_row(f'smolvla-{phase}', w))
                works[f'smolvla-{phase}'] = w
            parts.append((phase, w, w['traffic'], count))
        window, traffic = models.combine(parts, f'smolvla inference (batch {batch})')
        window['traffic'] = traffic
        window['intensity'] = traf.intensity(window, traffic)
        window['workload'].update(batch=batch, batch_scaled=batch > 1)
        window['census'] = cp.graph_census([(w, c) for _, w, _, c in parts])
        name = f'smolvla-inference-b{batch}'
        receipt.write(out / 'work' / f'{name}.json', receipt.stamp(window, [p[1] for p in phases.values()],
                                                                   'examples/perf/characterize.py'))
        rows.append(_row(name, window))
        works[name] = window
        for platform_id in ('tl100', 'npu-model'):
            result = _evaluate(out, name, platform_id, window, inputs=[p[1] for p in phases.values()])
            summary.setdefault('attainable', {})[f'{name}@{platform_id}'] = _attainable(result)
    return works


def receipts(out, paths, summary):
    for item in paths:
        path, _, compiled_dir = item.partition('=')
        m = pmu.load(path)
        compiled = _compiled(compiled_dir) if compiled_dir else None
        _read(path, *(cp.files(compiled, compiled_dir) if compiled else ()))
        census = compiled['census'] if compiled else None
        traffic = compiled['traffic'] if compiled else None
        result = mx.evaluate(plat.load('tl100'), census=census, traffic=traffic, measurement=m,
                             comparison=cp.compare(compiled, m) if compiled else None)
        name = {'receipt': Path(path).parents[2].name}.get(Path(path).stem, Path(path).name.split('.')[0])
        name = {'k32-matmul': 'merlin-k32', 'k64-matmul': 'merlin-k64'}.get(name, name)
        inputs = [path] + ([str(Path(compiled_dir) / 'application' / 'deployment.json')] if compiled_dir else [])
        receipt.write(out / 'metrics' / f'{name}@tl100.json', receipt.stamp(result, inputs,
                                                                            'examples/perf/characterize.py'))
        keep = ('dma.bytes', 'dma.bandwidth_outstanding', 'dma.mean_inflight_beats', 'dma.read.mean_latency',
                'dma.write.mean_latency', 'dma.request_backpressure_share', 'mxu0.busy', 'mxu1.busy',
                'atlas_enabled', 'core.dma_fence_stall', 'hfu_atlas', 'pmu.window_agreement')
        summary.setdefault('receipts', {})[name] = {
            'cycles': m['cycles'], 'kind': 'measured', 'pmu_check': pmu.check_counters(m['counters']),
            'metrics': {k: {'value': result['metrics'][k]['value'], 'kind': result['metrics'][k]['kind']}
                        for k in keep if result['metrics'][k]['status'] == 'ok'}}


def _pct(cell, digits=5):
    return 'unavailable' if cell['value'] is None else f'{cell["value"]:.{digits}%}'


def markdown(rows, summary):
    budget = traf.default_budget()
    lines = ['# TinyLlama and SmolVLA on Atlas: work, traffic and intensity', '',
             'Generated by `examples/perf/characterize.py`. MACs and element ops are exact counts of the FX graphs '
             '[counted]; `Q_compulsory` is compulsory traffic [counted] (a multi-phase row sums its phases, each '
             f'reading its weights again: `Q_compulsory_per_phase`); `Q_vmem_estimate` is an estimate ({budget // 1024:,} KiB '
             f'VMEM window) [estimated]. Rows marked '
             '`batch_scaled` are derived from the batch-1 graphs [estimated]. Padding efficiency: graph is `W_model / '
             'W_padded` over every matmul, host ones included; Atlas is `W_model_atlas / W_padded_atlas` over the Atlas calls.',
             '',
             '| Workload | W_model (MAC) | Padding eff. (graph) | Padding eff. (Atlas) | Q_compulsory (B) | '
             'OI_compulsory (FLOP/B) '
             '| Q_vmem_estimate (B) | OI_vmem_estimate (FLOP/B) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    dev = lambda r: '-' if r['padding_efficiency_atlas'] is None else f'{r["padding_efficiency_atlas"]:.4f}'
    for r in rows:
        name = r['workload'] + (' (batch_scaled)' if r['batch_scaled'] else '')
        pad = '-' if r['padding_efficiency'] is None else f'{r["padding_efficiency"]:.4f}'
        lines.append(f'| {name} | {r["macs"]:,} | {pad} | {dev(r)} | {r["Q_compulsory"]:,} | '
                     f'{r["OI_compulsory"]:,.1f} | '
                     f'{r["Q_vmem_estimate"]:,} | {r["OI_vmem_estimate"]:,.1f} |')
    lines += ['', '## Attainable utilization', '',
              '`compulsory@roof` and `compulsory_per_phase@roof` use compulsory traffic, `vmem_estimate@roof` the '
              'VMEM-capacity '
              'estimate (workload scope); `per_dispatch@roof` the traffic of the placement and `program@roof` the '
              'compiled program\'s own traffic and work (Atlas scope). Overlap is the speed of light with every resource '
              'overlapped (a '
              'bound, T_sol_overlap), per dispatch the same per launch with launches one after another (a bound, '
              'T_sol_per_dispatch), no overlap the sum of the terms (an estimate, never a bound, T_sol_no_overlap). '
              'Rows with role `estimate` use estimated traffic and are not bounds. The bound '
              'names the resource that sets the speed-of-light time. The K64 rate is a reference rate, not a roof, and '
              'is not listed.', '',
              '| Workload @ platform | Traffic @ roof | Scope | Role | Overlap | Per dispatch | No overlap | Bound | '
              'Kind |',
              '| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |']
    mxu = {}
    for key, entries in summary.get('attainable', {}).items():
        for roof, e in entries.items():
            if 'mxu_terms' in e:
                mxu.setdefault(key, e['mxu_terms'])
            serial = f'{e["no_overlap"]["utilization"]:.3%}' if 'no_overlap' in e else '-'
            dispatch = f'{e["per_dispatch"]["utilization"]:.3%}' if 'per_dispatch' in e else '-'
            lines.append(f'| {key} | {roof} | {e.get("scope", "workload")} | {e["role"]} | {e["utilization"]:.3%} | '
                         f'{dispatch} | {serial} | {e["bound"]} | {e["kind"]} |')
    if mxu:
        lines += ['', 'MXU term of the compiled program\'s bounds (`program@roof`): any placement is its executed MACs '
                  'over both MXUs\' peak; this program times each MXU\'s own commands (compute, weight push and pop at '
                  'mxu.tile_cycles each, sequencer ports and push paths as the RTL) and takes the busier MXU.', '',
                  '| Workload @ platform | Any placement (cycles) | This program (cycles) | Tighter by |',
                  '| --- | ---: | ---: | ---: |']
        lines += [f'| {k} | {t["any_placement"]:,.0f} | {t["this_program"]:,.0f} | '
                  f'{t["this_program"] / t["any_placement"]:.3g}x |' for k, t in mxu.items()]
    if summary.get('tinyllama_trace'):
        t = summary['tinyllama_trace']
        lines += ['', '## Measured: TinyLlama on TL100, region-traced run', '',
                  f'Call map check: {t["check"]}. Closed 32-call windows grouped by phase; the window that crosses '
                  'from one phase into the next is listed on its own, and `all windows` sums every closed window. Each '
                  'window\'s cycles include its host calls; its MACs are those of its device calls (the LM head runs '
                  'on the host), so neither rate is an MFU or an hfu. Device model MACs come from the graphs, executed '
                  'MACs from the compiled program [measured cycles over counted MACs].', '',
                  '| Phase | Calls | Windows | Cycles | Seconds | W_model_atlas (MAC) | W_executed (MAC) | '
                  '`window_utilization_model_atlas` | `window_utilization_executed` |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for phase, a in t['phases'].items():
            lines.append(f'| {phase} | {a["first_call"]}-{a["last_call"]} | {a["windows"]} | {a["cycles"]:,} | '
                         f'{a["seconds"]:.2f} | {a["device_macs"]:,} | {a["executed_macs"]:,} | '
                         f'{a["window_utilization_model_atlas"]:.5%} | {a["window_utilization_executed"]:.5%} |')
    if summary.get('tinyllama_measured'):
        lines += ['', '## Measured: TinyLlama on TL100, whole deployment window', '',
                  '| Metric | Value | Kind | Note |',
                  '| --- | ---: | --- | --- |']
        for k, c in summary['tinyllama_measured'].items():
            lines.append(f'| `{k}` | {_pct(c)} | {c["kind"] or "-"} | {c["reason"] or ""} |')
        for k, c in summary.get('tinyllama_measured_detail', {}).items():
            text = _pct(c) if c['unit'] == 'ratio' or c['value'] is None else f'{c["value"]:,.6g} {c["unit"]}'
            lines.append(f'| `{k}` | {text} | {c["kind"] or "-"} | |')
        att = summary.get('attainable', {}).get('tinyllama-tl100-window@tl100', {})
        rows = [(roof, e) for roof, e in att.items() if 'roofline_efficiency' in e]
        if rows:
            lines += ['',
                      f'Roofline efficiency of the measured window (C = {summary["tinyllama_measured_cycles"]:,} '
                      f'cycles) '
                      'against each bound and estimate: `T_sol / window`. Workload-scope rows divide by C, '
                      'device-scope rows by C_atlas (Atlas-active cycles). Against an estimate it is not a fraction of a bound.', '',
                      '| Traffic @ roof | Scope | Role | Attainable | Bound | Window | Roofline efficiency | Kind |',
                      '| --- | --- | --- | ---: | --- | --- | ---: | --- |']
            for roof, e in rows:
                r = e['roofline_efficiency']
                lines.append(f'| {roof} | {e.get("scope", "workload")} | {e["role"]} | {e["utilization"]:.4%} | '
                             f'{e["bound"]} | {r["window"]} | {r["value"]:.3%} | {r["kind"]} |')
    if summary.get('receipts'):
        lines += ['', '## Measured kernels (TL100 FireSim PMU)', '', '| Receipt | Cycles | Metric | Value | Kind |',
                  '| --- | ---: | --- | ---: | --- |']
        for name, r in summary['receipts'].items():
            for k, c in r['metrics'].items():
                lines.append(f'| {name} | {r["cycles"]:,} | `{k}` | {c["value"]:,.6g} | {c["kind"]} |')
    lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tinyllama-config')
    parser.add_argument('--tinyllama-graphs')
    parser.add_argument('--tinyllama-compiled')
    parser.add_argument('--tinyllama-program')
    parser.add_argument('--tinyllama-run')
    parser.add_argument('--smolvla-graphs')
    parser.add_argument('--receipt', nargs='*', default=[])
    parser.add_argument('-o', dest='out', required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    rows, summary = [], {}
    if args.tinyllama_config:
        tinyllama_reference(out, args.tinyllama_config, rows)
    if args.tinyllama_graphs:
        tinyllama_deployed(out, args.tinyllama_graphs, args.tinyllama_compiled, args.tinyllama_run, rows, summary,
                           args.tinyllama_program)
    if args.smolvla_graphs:
        smolvla_deployed(out, args.smolvla_graphs, rows, summary)
    receipts(out, args.receipt, summary)
    summary['rows'] = rows
    receipt.write(out / 'summary.json', receipt.stamp(summary, INPUTS, 'examples/perf/characterize.py'))
    (out / 'summary.md').write_text(markdown(rows, summary))
    print(out / 'summary.md')


if __name__ == '__main__':
    main()
