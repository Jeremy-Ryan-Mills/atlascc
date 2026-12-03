"""Characterize TinyLlama and SmolVLA on the Atlas platforms with `atlascc.perf`.

Produces, under OUT:
  work/*.json            work, traffic and intensity per workload (model level, with per-layer tables)
  metrics/*.json         every metric per (workload, platform); analytical unless a measurement is given
  summary.json, summary.md

Inputs are paths on the machine that has the models (all optional; missing ones are skipped):
  --tinyllama-config DIR     Hugging Face config dir of TinyLlama-1.1B-Chat (reference graphs)
  --tinyllama-graphs DIR     deployed TL100 graphs: DIR/{prefill,decode}/model.pt2
  --tinyllama-compiled DIR   the deployment's compiled/ directory (issued-work census, the compiled program)
  --tinyllama-program FILE   the deployment's program.json (trace call map; default: beside the compiled/ directory)
  --tinyllama-run FILE       TL100 run receipt or UART log of that deployment (measured window)
  --smolvla-graphs DIR       deployed SmolVLA graphs: DIR/{prefix,denoise,action_decode}/model.pt2
  --receipt FILE[=COMPILED] ...  other TL100 run receipts to evaluate (for example the K32 and K64 kernels), each with
                             its compiled deployment when given (issued work, Q.issued and the predicted counters)

Every number this writes is labelled by kind (analytical, estimated, measured, simulated). Nothing here
turns an estimate into a measurement: measured metrics need --tinyllama-run or --receipt.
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


def _slim(work):
    out = {k: v for k, v in work.items() if k not in ('nodes', 'tensors')}
    if 'vmem' in out.get('traffic', {}):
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
        traffic['issued'] = compiled['traffic']['issued']
        census, _ = cp.merge_census(census, compiled)
        if measurement is not None:
            comparison = cp.compare(compiled, measurement)
    result = mx.evaluate(p, work=work, traffic=traffic, census=census, measurement=measurement, comparison=comparison)
    receipt.write(out / 'metrics' / f'{name}@{platform_id}.json', receipt.stamp(result, inputs, 'examples/perf/characterize.py'))
    return result


def tinyllama_reference(out, config, rows):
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
    t, oi = work['totals'], work['intensity']
    row = {'workload': name, 'macs': t['macs'], 'padded_macs': t['padded_macs'],
           'padding_efficiency': t['padding_efficiency'], 'vpu_ops': t['vpu_ops_total'],
           'Q_ideal': work['traffic']['ideal']['bytes'], 'Q_vmem': work['traffic']['vmem']['bytes'],
           'OI_ideal': oi['ideal']['flop_per_byte'], 'OI_vmem': oi['vmem']['flop_per_byte']}
    if metrics:
        row.update(metrics)
    return row


def _attainable(result):
    out = {}
    for key, entry in result['attainable'].items():
        out[key] = {'utilization': entry['utilization'], 'bound': entry['bound'], 'kind': entry['kind'],
                    'scope': entry.get('scope', 'workload')}
        if 'serial' in entry:
            out[key]['serial'] = entry['serial']['utilization']
        if 'roofline_efficiency' in entry:
            out[key]['roofline_efficiency'] = entry['roofline_efficiency']['value']
            out[key]['window'] = entry['roofline_efficiency']['window']
    return out


# Whole-window catalog metrics shown in summary.md next to the headline (all in metrics/*.json).
MEASURED_DETAIL = ('atlas_enabled', 'atlas_active_mfu', 'core.dma_fence_stall', 'core.executing', 'core.other_stall',
                   'mxu0.compute_busy', 'mxu1.compute_busy', 'mxu1.compute_busy_active', 'mxu1.useful_utilization',
                   'mxu1.issued_utilization', 'mxu1.padding_efficiency', 'mxu1.issued_per_busy', 'mxu1.useful_per_busy',
                   'mxu1.data_busy', 'mxu1.push_pop_pressure', 'vpu.active', 'lsu.vload_utilization', 'dma.bytes',
                   'dma.bandwidth', 'dma.bandwidth_outstanding', 'dma.active', 'dma.link_occupancy',
                   'dma.link_in.atlas_occupancy', 'dma.link_out.atlas_occupancy', 'dma.read.payload_vs_stream_ceiling',
                   'dma.request_backpressure_share', 'dma.write.inflight_share', 'dma.read.mean_latency',
                   'dma.read.latency_share_1024_plus', 'dma.mean_inflight_beats', 'dma.latency_bound_ceiling',
                   'vmem.port_utilization', 'imem.host_busy', 'imem.words_per_launch', 'intensity.device',
                   'intensity.measured', 'intensity.issued', 'traffic.prediction', 'traffic.rereads',
                   'traffic.dma_padding', 'traffic.amplification', 'host_mac_share', 'pmu.window_agreement')


def _compiled(path):
    """The static analysis of a compiled deployment, decoded with the artifact's ISA view when it is one."""
    return cp.analyze_deployment(path, isa=artifacts.isa_for(Path(path))) if path else None


def tinyllama_deployed(out, graphs, compiled, run, rows, summary, program=None):
    prefill = models.analyze_graph(Path(graphs) / 'prefill' / 'model.pt2', {'model': 'tinyllama', 'phase': 'prefill', 'graph': 'deployed'})
    decode = models.analyze_graph(Path(graphs) / 'decode' / 'model.pt2', {'model': 'tinyllama', 'phase': 'decode', 'graph': 'deployed'})
    inputs = [Path(graphs) / 'prefill' / 'model.pt2', Path(graphs) / 'decode' / 'model.pt2']
    analysis = _compiled(compiled)
    works = [(prefill, 1), (decode, 1)]
    census = cp.from_deployment(analysis, works) if analysis else cp.graph_census(works)
    parts = []
    for name, w in (('prefill', prefill), ('decode', decode)):
        _record(out, f'tinyllama-tl100-{name}', w, inputs, cp.graph_census([(w, 1)], mxu='mxu1'))
        rows.append(_row(f'tinyllama-tl100-{name}', w))
        parts.append((name, w, w['traffic'], 1))
    window, traffic = models.combine(parts, 'tinyllama prefill+decode (TL100 deployment)')
    window['traffic'] = traffic
    window['intensity'] = traf.intensity(window, traffic)
    window['census'] = census
    receipt.write(out / 'work' / 'tinyllama-tl100-window.json', receipt.stamp(window, inputs, 'examples/perf/characterize.py'))
    rows.append(_row('tinyllama-tl100-window', window))
    summary['tinyllama_census'] = census
    measurement = pmu.load(run) if run else None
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
                k: (m[k]['value'], m[k].get('kind'), m[k].get('unit')) for k in MEASURED_DETAIL if k in m}
            summary['tinyllama_measured_cycles'] = measurement['cycles']
    return {'tinyllama-tl100-prefill': prefill, 'tinyllama-tl100-decode': decode, 'tinyllama-tl100-window': window}


def trace_summary(out, analysis, works, measurement, run, program=None):
    """Measured per-window rates of a region-traced run, and the totals of the complete windows by phase."""
    program = Path(program) if program else Path(analysis['compiled_dir']).parent / 'program.json'
    doc = cp.trace(analysis, program, works, measurement)
    for agg in doc['phases'].values():
        agg['seconds_at_500MHz'] = agg['cycles'] / 5e8
    receipt.write(out / 'tinyllama-trace.json', receipt.stamp(doc, [run, program], 'examples/perf/characterize.py'))
    return {'check': doc['check'], 'windows': len(doc['windows']), 'phases': doc['phases']}


def smolvla_deployed(out, graphs, rows, summary):
    works = {}
    phases = {}
    for phase in ('prefix', 'denoise', 'action_decode'):
        path = Path(graphs) / phase / 'model.pt2'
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
        receipt.write(out / 'work' / f'{name}.json', receipt.stamp(window, [p[1] for p in phases.values()], 'examples/perf/characterize.py'))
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
        census = compiled['census'] if compiled else None
        traffic = compiled['traffic'] if compiled else None
        result = mx.evaluate(plat.load('tl100'), census=census, traffic=traffic, measurement=m,
                             comparison=cp.compare(compiled, m) if compiled else None)
        name = {'receipt': Path(path).parents[2].name}.get(Path(path).stem, Path(path).name.split('.')[0])
        name = {'k32-matmul': 'merlin-k32', 'k64-matmul': 'merlin-k64'}.get(name, name)
        inputs = [path] + ([str(Path(compiled_dir) / 'application' / 'deployment.json')] if compiled_dir else [])
        receipt.write(out / 'metrics' / f'{name}@tl100.json', receipt.stamp(result, inputs, 'examples/perf/characterize.py'))
        keep = ('dma.bytes', 'dma.bandwidth_outstanding', 'dma.mean_inflight_beats', 'dma.latency_bound_ceiling',
                'dma.read.mean_latency', 'dma.write.mean_latency', 'dma.request_backpressure_share', 'mxu0.compute_busy',
                'mxu1.compute_busy', 'atlas_enabled', 'core.dma_fence_stall', 'atlas_active_hfu', 'pmu.window_agreement')
        summary.setdefault('receipts', {})[name] = {
            'cycles': m['cycles'], 'pmu_check': pmu.check_counters(m['counters']),
            'metrics': {k: result['metrics'][k]['value'] for k in keep if result['metrics'][k]['status'] == 'ok'}}


def markdown(rows, summary):
    lines = ['# TinyLlama and SmolVLA on Atlas: work, traffic and intensity', '',
             'Generated by `examples/perf/characterize.py`. MACs and element ops are exact counts of the FX graphs; '
             '`Q_ideal` is theoretical compulsory traffic; `Q_vmem` is an estimate (768 KiB VMEM window). '
             'Batch > 1 rows are derived from the batch-1 graphs (`batch_scaled`).', '',
             '| Workload | MACs | Padding eff. | Q_ideal (B) | OI_ideal (FLOP/B) | Q_vmem (B) | OI_vmem (FLOP/B) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f'| {r["workload"]} | {r["macs"]:,} | {r["padding_efficiency"] or 0:.4f} | {r["Q_ideal"]:,} | '
                     f'{r["OI_ideal"]:,.1f} | {r["Q_vmem"]:,} | {r["OI_vmem"]:,.1f} |')
    lines += ['', '## Attainable utilization (analytical / estimated)', '',
              '`ideal@roof` uses compulsory traffic, `vmem@roof` the VMEM-capacity estimate (workload scope); '
              '`issued@roof` the compiled program\'s own traffic and work (device scope). Max is the speed of light '
              'with every resource overlapped, serial with none overlapped. The bound names the resource that sets '
              'the speed-of-light time. The K64 rate is a reference rate, not a roof, and is not listed.', '',
              '| Workload @ platform | Roof | Scope | Max | Serial | Bound | Kind |', '| --- | --- | --- | ---: | ---: | --- | --- |']
    for key, entries in summary.get('attainable', {}).items():
        for roof, e in entries.items():
            serial = f'{e["serial"]:.3%}' if 'serial' in e else '-'
            lines.append(f'| {key} | {roof} | {e.get("scope", "workload")} | {e["utilization"]:.3%} | {serial} | '
                         f'{e["bound"]} | {e["kind"]} |')
    if summary.get('tinyllama_trace'):
        t = summary['tinyllama_trace']
        lines += ['', '## Measured: TinyLlama on TL100, region-traced run', '',
                  f'Call map check: {t["check"]}. Closed 32-call windows grouped by phase; the window that crosses '
                  'from one phase into the next is listed on its own, and `all windows` sums every closed window. '
                  'MFU counts device MACs only (the LM head runs on the host).', '',
                  '| Phase | Calls | Windows | Cycles | Seconds at 500 MHz | Device MACs | Window MFU (device MACs) | HFU |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for phase, a in t['phases'].items():
            lines.append(f'| {phase} | {a["first_call"]}-{a["last_call"]} | {a["windows"]} | {a["cycles"]:,} | '
                         f'{a["seconds_at_500MHz"]:.2f} | {a["device_macs"]:,} | {a["window_mfu_device_macs"]:.5%} | {a["hfu"]:.5%} |')
    if summary.get('tinyllama_measured'):
        lines += ['', '## Measured: TinyLlama on TL100, whole deployment window', '', '| Metric | Value | Kind | Note |',
                  '| --- | ---: | --- | --- |']
        for k, (v, kind, reason) in summary['tinyllama_measured'].items():
            lines.append(f'| `{k}` | {f"{v:.5%}" if v is not None else "unavailable"} | {kind or "-"} | {reason or ""} |')
        for k, (v, kind, unit) in summary.get('tinyllama_measured_detail', {}).items():
            text = 'unavailable' if v is None else f'{v:.5%}' if unit == 'ratio' else f'{v:,.6g} {unit}'
            lines.append(f'| `{k}` | {text} | {kind or "-"} | |')
        att = summary.get('attainable', {}).get('tinyllama-tl100-window@tl100', {})
        rows = [(roof, e) for roof, e in att.items() if 'roofline_efficiency' in e]
        if rows:
            lines += ['', f'Roofline efficiency of the measured window (C = {summary["tinyllama_measured_cycles"]:,} cycles) '
                      'against each roof: `T_sol / window` (measured cycles over an analytical or estimated bound). '
                      'Workload-scope bounds divide by C, device-scope bounds by C_a (Atlas-active cycles).', '',
                      '| Traffic @ roof | Scope | Attainable | Bound | Window | Roofline efficiency |',
                      '| --- | --- | ---: | --- | --- | ---: |']
            for roof, e in rows:
                lines.append(f'| {roof} | {e.get("scope", "workload")} | {e["utilization"]:.4%} | {e["bound"]} | '
                             f'{e.get("window", "C")} | {e["roofline_efficiency"]:.3%} |')
    if summary.get('receipts'):
        lines += ['', '## Measured kernels (TL100 FireSim PMU)', '', '| Receipt | Cycles | Metric | Value |', '| --- | ---: | --- | ---: |']
        for name, r in summary['receipts'].items():
            for k, v in r['metrics'].items():
                lines.append(f'| {name} | {r["cycles"]:,} | `{k}` | {v:,.6g} |')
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
    receipt.write(out / 'summary.json', receipt.stamp(summary, [], 'examples/perf/characterize.py'))
    (out / 'summary.md').write_text(markdown(rows, summary))
    print(out / 'summary.md')


if __name__ == '__main__':
    main()
