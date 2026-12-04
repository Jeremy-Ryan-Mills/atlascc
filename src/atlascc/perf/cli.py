"""`atlascc perf`: platforms, operational intensity, utilization and rooflines for Atlas.

    atlascc perf platforms [--show ID] [--markdown] [--verify] [--fetch [--offline]] [--metrics]
    atlascc perf intensity TARGET [--level model|layer|op] [-o work.json]
    atlascc perf intensity TARGET --op REGEX|--layer REGEX [--deployment COMPILED] [-o kernel.json]
    atlascc perf compiled COMPILED [--measure RUN] [--graphs G...] [--program program.json] [--dispatches] [-o JSON]
    atlascc perf utilization INPUT... [--scope application|phase|kernel] [--markdown] [-o metrics.json]
    atlascc perf utilization COMPILED RUN --trace --program program.json --graphs G... [-o trace.json]
    atlascc perf roofline INPUT... [--label TEXT] -o roofline.png
    atlascc perf log RUN [--platform ID] [--source SOURCE] [--elf ELF|SHA256]
    atlascc perf artifacts list|show NAME|check [NAME]|fetch NAME [--from DIR|URL]|path NAME [PATH]
    atlascc perf artifacts add NAME --from PATH [--run LOG] [--store] ...

The platform is tl100 unless --platform says otherwise. Inputs are recognized by their path: a `.pt2` FX graph or a
`.mlir` program, a compiled deployment (a directory with `application/deployment.json`) or tile program (with
`program.bin`), a UART log, run receipt or FireSim results directory (a run), or a JSON file by its schema (work,
census, compiled program, metrics). TARGET is a graph, a Python factory (`pkg.mod:factory` returning `(module, args)`), a Hugging
Face causal LM (`hf:<config dir or hub id>`) or a workload spec (`*.json`). `@NAME` names an artifact of artifacts/:
the input of the kind the command wants, its compiled program or its latest run (`@NAME/runs/<id>` one run), with its
files in $ATLASCC_ARTIFACT_STORE checked by sha256. Every number printed carries its kind and every JSON written a
receipt. Platform facts are read from the RTL sources at load time: --rtl-root REPO=PATH checkouts, the
`platforms --fetch` cache ($ATLASCC_CACHE) or the build archive (--rtl-archive,
                                                                 $ATLASCC_RTL_ARCHIVE); --use-recorded (or
ATLASCC_USE_RECORDED=1) takes the recorded values of sources not available.
"""

import argparse
import json
import sys
from pathlib import Path

from . import artifacts
from . import catalog
from . import compiled as cp
from . import metrics as mx
from . import models
from . import platform as plat
from . import pmu
from . import receipt
from . import roofline as rl
from . import runlog
from . import traffic as traf
from . import workload as wl

TRAFFIC = ('compulsory', 'unfused', 'vmem_estimate')
SCHEMA_KIND = {'atlas.perf.work': 'work', 'atlas.perf.census': 'census', 'atlas.perf.binary': 'binary',
               'atlas.perf.measurement': 'measure', 'atlas.perf.npu_model': 'measure', 'atlas.perf.metrics': 'metrics'}


# Inputs ---------------------------------------------------------------------------------------------------------------

def _json(path):
    return json.loads(Path(path).read_text())


def _ref(value, kind):
    """VALUE itself, or for an artifact reference (`@NAME`, `@NAME/runs/<id>`) the artifact's input of that kind:
    binary (its compiled program), measure (its run directory), elf or work."""
    if value is None or not artifacts.is_ref(str(value)):
        return value
    return artifacts.resolve(str(value), 'run' if kind == 'measure' else kind)


def _measurement(path, platform):
    """`pmu.load` of a run, after runlog checks that its source fits the platform; warnings go to stderr."""
    measurement, report = runlog.measurement(_ref(path, 'measure'), platform)
    for warning in report['warnings']:
        print(f'atlascc perf: warning: {warning}', file=sys.stderr)
    return measurement


def _analysis(path, args, elf=None):
    """(path, analysis) of a compiled program: a binary JSON, a deployment or tile directory, or @NAME; decoded with
    --isa, else the Merlin design matching its artifact's isa_sha256."""
    path = _ref(path, 'binary')
    isa = getattr(args, 'isa', None) or artifacts.isa_for(path)
    return path, cp.analyze(path, isa=isa, elf=_ref(elf, 'elf'), platform=getattr(args, 'platform', 'tl100'))


def input_kind(path):
    """What an input is, from its path: work (a graph or work JSON), census, binary (a compiled deployment or tile
    program, or a binary JSON) or measure (a run receipt, npu_model stats, a UART log, a FireSim results directory or an
    artifact run). `@NAME` is `artifact` (several kinds); `@NAME/runs/<id>` is measure."""
    if artifacts.is_ref(str(path)):
        return 'measure' if artifacts.parse_ref(str(path))[1] else 'artifact'
    p = Path(path)
    if runlog.is_run_dir(p):
        return 'measure'
    if p.is_dir() or p.name in ('program.bin', 'compile.json'):
        return 'binary'
    if models.is_graph_file(p):
        return 'work'
    if p.suffix == '.json':
        doc = _json(p)
        if doc.get('schema') in SCHEMA_KIND:
            return SCHEMA_KIND[doc['schema']]
        if 'guest_cycles' in doc and 'pmu' in doc:
            return 'measure'
        raise ValueError(f'{path}: unknown JSON (schema {doc.get("schema")!r}); pass a work file (intensity -o), a '
                         f'census, a compiled-program analysis (compiled -o), metrics, a run receipt or npu_model '
                         f'stats')
    if not p.exists():
        raise ValueError(f'{path}: no such file or directory')
    return 'measure'


def _gather(args):
    """{kind: path} from the positional inputs and the explicit options (an option names its kind)."""
    found = {}
    given = [(p, input_kind(p)) for p in args.inputs]
    given += [(getattr(args, k), k) for k in ('work', 'measure', 'census', 'binary') if getattr(args, k)]
    for path, kind in given:
        for kind, value in (artifacts.inputs(str(path)) if kind == 'artifact' else {kind: _ref(path, kind)}).items():
            if found.get(kind, value) != value:
                raise ValueError(f'two {kind} inputs ({found[kind]}, {value}); pass one of each')
            found[kind] = value
    return found


def _counted(work, budget=None, mxu=None, works=None):
    """WORK with its traffic models, their intensities and its graph census, as `intensity -o` writes it."""
    work['traffic'] = work.get('traffic') or traf.traffic(work, budget)
    work['intensity'] = traf.intensity(work, work['traffic'])
    work['census'] = cp.graph_census(works or [(work, 1)], mxu=mxu)
    return work


def _load_work(path):
    """A work dict from a work JSON (intensity -o) or straight from a .pt2 or .mlir graph."""
    if models.is_graph_file(path):
        return _counted(models.analyze_file(path, {'graph': str(path)}))
    work = _json(path)
    if work.get('schema') != wl.SCHEMA:
        raise ValueError(f'{path}: expected a work file (schema {wl.SCHEMA}, written by atlascc perf intensity -o) or '
                         f'a .pt2 or .mlir graph, not {work.get("schema")!r}')
    return work


def _phase_works(graphs=(), spec=None):
    """([(work, count)], files) of phase graphs or work files with node records (each run once, the phase named by
    its folder or its work file), or of a workload spec."""
    phases = [(p['graph'], p['name'], p.get('count', 1)) for p in models.load_spec(spec)['phases']] if spec else []
    phases += [(g, Path(g).parent.name, 1) for g in graphs or ()]
    works = []
    for g, name, count in phases:
        work = _load_work(g) if str(g).endswith('.json') else models.analyze_file(g, {'phase': name})
        if not work.get('nodes'):
            raise ValueError(f'{g}: needs node records (count it with intensity --level op)')
        works.append((work, count))
    return works, ([spec] if spec else []) + [g for g, _, _ in phases]


def _save(args, doc, inputs):
    if getattr(args, 'out', None):
        receipt.write(args.out, receipt.stamp(doc, [str(i) for i in inputs if i], ' '.join(sys.argv)))


def _traffic_list(text):
    """`--traffic compulsory,vmem_estimate` (or the option repeated): one value per option, so it never swallows input files."""
    names = [t for t in text.split(',') if t]
    if not names or any(t not in TRAFFIC for t in names):
        raise argparse.ArgumentTypeError(f'traffic model must be {", ".join(TRAFFIC)} (comma-separated), not {text!r}')
    return names


def _label(doc, path):
    """A roofline or report name: the workload's label, else model or name plus phase, else the factory, else the
    file; a binary analysis is named after its artifact or folder."""
    if doc.get('schema') == cp.SCHEMA:
        source = Path(doc.get('compiled_dir') or doc.get('program', {}).get('path') or path)
        owner, _ = artifacts.owner(source)
        return f'{owner or (source.parent if doc.get("compiled_dir") else source.parents[1]).name} compiled'
    w = doc.get('workload') or {}
    name = w.get('model') or w.get('name') or (w['target'].partition(':')[2] if w.get('target') else None)
    return w.get('label') or ' '.join(str(x) for x in (name, w.get('phase')) if x) or \
        Path(path).name.removesuffix('.json').removesuffix('.metrics').removesuffix('.work')


# Commands -------------------------------------------------------------------------------------------------------------

def _platforms(args):
    if args.verify:                   # every fact read from its source, with where it was read; FAIL on a difference
        failed = False
        for name in plat.names():
            p, problems = plat.read(name)
            by_file = {}
            for key, fact in sorted(p['facts'].items()):
                if fact.get('read_from'):
                    by_file.setdefault(fact['rtl']['file'], []).append(key)
            unchecked = sum(f.get('status') == plat.RECORDED for f in p['facts'].values())
            print(f'{name}: ' + ('FAIL' if problems else 'ok' + (f' ({unchecked} facts not checked: sources '
                                                                 f'unavailable)'
                                                                 if unchecked else '')))
            print(f'  {sum(map(len, by_file.values()))} facts read from {len(by_file)} files, '
                  f'{sum(1 for f in p["facts"].values() if f.get("check"))} computed by their check, '
                  f'{sum(1 for f in p["facts"].values() if not f.get("check") and not f.get("rtl"))} kept as recorded '
                  f'(unconfirmed or read by inspection)')
            for file, keys in sorted(by_file.items()):
                got = p['facts'][keys[0]]['read_from']
                where = (('cache, ' + (f'{got["repo"]}@{got["ref"][:12]}' if got['published'] else 'unpublished'))
                         if got['from'] == 'cache' else f'{got["from"]} {got["where"]}' if got['from'] else got['reason'])
                print(f'  {file}: {where}\n    ' + ' '.join(f'{k}={p["facts"][k]["value"]!r}' for k in keys))
            print(''.join(f'  FAIL {problem}\n' for problem in problems), end='')
            failed |= bool(problems)
        return int(failed)
    if args.fetch:
        outcomes = plat.fetch(network=not args.offline)
        print(''.join(f'{file_id}: {outcome}\n' for file_id, outcome in outcomes), end='')
        failed = [f for f, outcome in outcomes if outcome.startswith('failed')]
        private = [f for f, outcome in outcomes if outcome == 'archive only']
        print(f'cache {plat.cache_dir()}: {len(outcomes) - len(failed) - len(private)} of {len(outcomes)} files'
              + (f'; {len(failed)} failed' if failed else '')
              + (f'; {", ".join(private)} only in the build archive: pass --rtl-archive TAR, or --use-recorded '
                 f'(ATLASCC_USE_RECORDED=1) to use the recorded values of their facts' if private else ''))
        return int(bool(failed))
    if args.metrics:
        print(catalog.markdown() if args.markdown else
              '\n'.join(f'{e["name"]:42} {e["unit"]:10} {e["formula"]}' for e in catalog.CATALOG))
    elif args.show:
        p = plat.load(args.show)
        print(plat.markdown(p) if args.markdown else json.dumps({'platform': p, 'derived': plat.derived(p)}, indent=1))
    elif args.markdown:
        print('# Atlas platforms\n\nGenerated by `atlascc perf platforms --markdown` from '
              '`src/atlascc/perf/platforms/*.json`. Do not edit by hand.\n')
        for name in plat.names():
            print(plat.markdown(plat.load(name)))
    else:
        for name in plat.names():
            p = plat.load(name)
            roofs = {k: ', '.join(f'{r["label"]} {r["bytes_per_cycle"]:.4g} B/cycle' for r in plat.roofs(p)
                                  if r['kind'] == k) for k in ('dram', 'reference')}
            print(f'{name:10} {p["kind"]:9} peak {plat.derived(p)["mxu.peak_macs_per_cycle"]["value"]:,.0f} MAC/cycle; '
                  f'DRAM roofs: {roofs["dram"] or "none confirmed"}'
                  + (f'; reference rates (not roofs): {roofs["reference"]}' if roofs['reference'] else ''))
    return 0


def _intensity(args):
    target, common = args.target, dict(tile=tuple(args.tile), policy=args.policy, layer_pattern=args.layer_pattern)
    if args.batch is not None and not (target.startswith('hf:') or models.is_factory(target)):
        raise ValueError('--batch exports at batch B and needs an hf: or pkg.mod:factory target; a saved graph (.pt2, '
                         '.mlir) or spec has a fixed batch (record it with --batch-label, derive B with --scale-batch '
                         'B)')
    if args.deployment and not (args.op or args.layer):
        raise ValueError('--deployment gives a kernel its compiled traffic: pass --op or --layer')
    scaled = lambda w: models.scale_batch(w, args.scale_batch, args.budget) if args.scale_batch > 1 else w
    if target.endswith('.json') and (args.op or args.layer):
        work, works, inputs = _load_work(target), None, [target]
    elif target.endswith('.json'):
        spec, parts, works, inputs = models.load_spec(target), [], [], [target]
        for phase in spec['phases']:
            w = scaled(models.analyze_file(phase['graph'], {'model': spec.get('name'), 'phase': phase['name']},
                                           **common))
            parts.append((phase['name'], w, traf.traffic(w, args.budget), phase.get('count', 1)))
            works.append((w, phase.get('count', 1)))
            inputs.append(phase['graph'])
        work, combined = models.combine(parts, spec.get('name', Path(target).stem))
        work['traffic'] = combined
        work['workload'].update(batch=spec.get('batch', 1) * args.scale_batch, spec=target,
                                batch_scaled=args.scale_batch > 1)
    else:
        labels = {k: v for k, v in (('model', args.name), ('phase', args.phase_label), ('batch',
                                                                                        args.batch_label)) if v}
        work, inputs = models.count(target, labels, batch=args.batch, phase=args.phase, seq=args.seq,
                                    context=args.context, **common)
        work, works = scaled(work), None
    if args.op or args.layer:
        return _kernel(args, work, inputs)
    work = _counted(work, args.budget, args.mxu, works)
    nodes = [n for n in work['nodes'] if n['macs']]
    if args.level != 'op':
        work['nodes'], work['tensors'] = [], {}
    if args.level == 'model':
        work['layers'] = {}
        for model in work['traffic'].values():
            model.pop('layers', None)
    _save(args, work, inputs)
    t, shown = work['totals'], list(dict.fromkeys(args.traffic or ['compulsory', 'vmem_estimate']))
    print(f'workload   {json.dumps(work["workload"])}\nMACs       {t["macs"]:,}  (padded to the '
          f'{"x".join(map(str, work["tile"]))} tile: {t["padded_macs"]:,}; padding efficiency '
          f'{mx.fmt(t["padding_efficiency"])})\nVPU ops    {t["vpu_ops_total"]:,}  {t["vpu_ops"]}')
    for model, oi in work['intensity'].items():
        print(f'{model:20} {work["traffic"][model]["bytes"]:>16,} B  {mx.fmt(oi["flop_per_byte"]):>10} FLOP/B  '
              f'{mx.fmt(oi["mac_per_byte"]):>10} MAC/B  ({oi["kind"]})')
    if work.get('unclassified'):
        print(f'unclassified ops (counted as 0 work): {work["unclassified"]}')
    ai = lambda macs, q: mx.fmt(2 * macs / q if q else None)
    if work.get('phases'):
        print('\n' + '\n'.join(mx.table(['phase', 'count', 'MACs (one run)'] + [f'FLOP/B {m}' for m in shown], [
            [p['name'], p['count'], f'{p["macs"]:,}'] + [mx.fmt(p['intensity'].get(m, {}).get('flop_per_byte'))
                                                          for m in shown] for p in work['phases']])))
    if args.level != 'model' and work.get('layers'):
        q = lambda m, name: work['traffic'][m].get('layers', {}).get(name, {}).get('bytes') or 0
        rows = [[name, f'{l["macs"]:,}', mx.fmt(l['padding_efficiency'])] +
                [x for m in shown for x in (f'{q(m, name):,}', ai(l['macs'], q(m, name)))] +
                ([work['traffic']['vmem_estimate'].get('layers', {}).get(name, {}).get('fits', '')]
                 if 'vmem_estimate' in shown else [])
                for name, l in work['layers'].items() if l['macs'] or any(q(m, name) for m in shown)]
        print('\n' + '\n'.join(mx.table(['layer', 'MACs', 'pad eff'] + [x for m in shown for x in (f'Q_{m} B',
                                                                                                   'FLOP/B')]
                                      + (['fits VMEM'] if 'vmem_estimate' in shown else []), rows)))
        print('(per layer: Q_compulsory charges a stored tensor to its first reader, once for the graph; '
              'Q_vmem_estimate charges '
              'every layer the stored tensors it reads; Q_unfused charges each node to its layer)')
    if args.level == 'op' and nodes:
        top = sorted(nodes, key=lambda n: -n['macs'])[:args.top] if args.top else nodes
        print('\n' + '\n'.join(mx.table(['op (node)', 'layer', 'MACs', 'pad eff', 'in+out B', 'FLOP/B', 'M x K x N'], [[
            wl.op_name(n['op']) + ('' if wl.op_name(n['op']) == n['name'] else f' ({n["name"]})'), n['layer'][-28:],
            f'{n["macs"]:,}', mx.fmt(n['macs'] / n['padded_macs'] if n['padded_macs'] else None),
            f'{n["in_bytes"] + n["out_bytes"]:,}', ai(n['macs'], n['in_bytes'] + n['out_bytes']),
            ', '.join('x'.join(str(g[d]) for d in (('m', 'k', 'n') if g['batch'] == 1 else ('batch', 'm', 'k', 'n')))
                      for g in n['gemms'] if not g.get('opaque'))] for n in top])))
        if len(top) < len(nodes):
            print(f'... {len(nodes) - len(top)} more matmul-class ops (--top 0 lists all; every node is in the -o '
                  f'JSON)')
    return 0


def _kernel(args, work, inputs):
    """`intensity --op|--layer`: the matching nodes as a standalone kernel and its ladder of bounds, no run needed."""
    p = plat.load(args.platform)
    kernel = wl.extract_kernel(work, op=args.op, layer=args.layer)
    kernel['traffic'] = traf.traffic(kernel, args.budget)
    if args.deployment:
        path, result = _analysis(args.deployment, args)
        name, model = cp.kernel_traffic(kernel, result, path)
        kernel['traffic'][name] = model
        inputs += cp.files(result, path)
    kernel = _counted(kernel, mxu=args.mxu)
    result = mx.evaluate(p, work=kernel, traffic=kernel['traffic'], census=kernel['census'], scope='kernel')
    kernel['kernel'] = {'selector': kernel['workload']['kernel'], 'nodes': [n['name'] for n in kernel['nodes']],
                        'platform': p['id'], 'ladder': mx.ladder(result)}
    _save(args, kernel, inputs)
    t, n0 = kernel['totals'], kernel['nodes'][0]
    shapes = ', '.join(f'{g["m"]} x {g["k"]} x {g["n"]}' + (f' x{g["batch"]}' if g['batch'] > 1 else '')
                       for n in kernel['nodes'] for g in n.get('gemms', ()) if not g.get('opaque'))
    print(f'kernel     {kernel["workload"]["label"]}' + (f' ({n0["op"]}) in {n0["scope"]}' if len(kernel['nodes']) == 1
                                                         else f': {", ".join(kernel["kernel"]["nodes"][:6])}'))
    print(f'work       {t["macs"]:,} MACs, padded {t["padded_macs"]:,} (padding efficiency '
          f'{mx.fmt(t["padding_efficiency"])})' + (f'; M x K x N {shapes}' if shapes else '')
          + (f'; {t["vpu_ops_total"]:,} element ops' if t['vpu_ops_total'] else ''))
    same = {m for m in ('unfused',
                        'vmem_estimate') if kernel['traffic'][m]['bytes'] == kernel['traffic']['compulsory']['bytes']}
    for name, model in kernel['traffic'].items():
        if name not in same:          # the same bytes as compulsory: in the JSON, not repeated here
            print(f'traffic    {name:15} {model["bytes"]:>14,} B (read {model.get("read_bytes", 0):,}, write '
                  f'{model.get("write_bytes", 0):,})  {mx.fmt(kernel["intensity"][name]["flop_per_byte"]):>9} FLOP/B  '
                  f'{model["kind"]}' + (f'\n           {model["definition"]}' if name in ('program',
                                                                                          'program_pattern') else ''))
    print(f'\nladder of bounds for this kernel on {p["id"]} (no run; levels 3 and 5 need a measured kernel window; '
          f'est. = a schedule estimate, not a bound; no overlap = T_sol_no_overlap, an estimate)')
    pct = lambda v: '-' if v is None else f'{v:.2%}'
    print('\n'.join(mx.table(['', 'level', 'one MXU', 'both MXUs', 'no overlap (est.)', 'bound', 'kind'], [
        [r['level'] if r.get('level') is not None else 'est.', r['name']] + (
            [pct(r.get('one_mxu')), pct(r.get('both')), pct(r.get('no_overlap')), r.get('bound', ''), r.get('kind', '')]
            if r.get('one_mxu') is not None or r.get('both') is not None else ['', '', '', '', r.get('reason', '')])
        for r in kernel['kernel']['ladder'] if r.get('attainable', '').partition('@')[0] not in same])))
    for ref in result.get('reference_rates') or ():
        for name, v in ref['at_rate'].items():
            if name not in same:
                print(f'    at the {ref["label"]} ({ref["bytes_per_cycle"]:.4g} B/cycle), {name} traffic: '
                      f'{pct(v["one_mxu"])} one MXU, {pct(v["utilization"])} both: {v["note"]}')
    if args.out:
        print(f'\nwrote {args.out} (roofline: atlascc perf roofline {args.out} -o roofline.png)')
    return 0


def _compiled_program(args):
    path, result = _analysis(args.path, args, elf=args.elf)
    works, files = _phase_works(args.graphs, args.spec)
    measurement = _measurement(args.measure, args.platform) if args.measure else None
    rows = cp.compare(result, measurement) if measurement else None
    if rows is not None:
        result['comparison'] = rows
    program = args.program
    if program is None and works and result.get('compiled_dir') and (Path(path).parent / 'program.json').is_file():
        program = str(Path(path).parent / 'program.json')
    if (program or args.dispatches) and not result.get('compiled_dir'):
        raise ValueError('--program and --dispatches need a compiled deployment (a directory with '
                         'application/deployment.json)')
    failed = result['check'] != 'pass' or any(r['difference'] for r in rows or ())
    if works:                         # the graph census merged with the program's executed work, launches checked
        result['census'] = cp.from_deployment(result, works)
        failed |= result['census']['check'] != 'pass'
    if program and works and not args.dispatches:
        result['call_map'] = cp.calls(result, program, works)
        failed |= result['call_map']['check'] != 'pass'
    if args.dispatches:
        if args.gemm and len(args.gemm) not in (3, 4):
            raise ValueError('--gemm takes M K N or M K N BATCH')
        result['dispatches'] = cp.dispatches(works, result=result, program=program, measurement=measurement,
                                             gemm=args.gemm, platform=args.platform, k_steps=args.k_steps)
        failed |= result['dispatches']['check'] != 'pass'
    _save(args, result, cp.files(result, path) + files + [_ref(args.elf, 'elf'), _ref(args.measure, 'measure'),
                                                          program])
    print(cp.text(result, rows))
    off = [r['counter'] for r in rows or () if r['difference']]
    if off:
        print(f'\n{len(off)} predicted counters differ from the run: {", ".join(off)}')
    if works:
        c = result['census']
        print(f'census     W_model_atlas {c["W_model_atlas"]:,} MAC, W_model_host {c["W_model_host"]:,} MAC, '
              f'Q_per_dispatch {c["Q_per_dispatch"]:,} B; '
              f'launches {c["launches_predicted"]:,} predicted from the graphs, {c["launches_recorded"]:,} compiled: '
              f'check {c["check"]}' + ''.join(f'\n  {x}' for x in c['problems']))
    if 'call_map' in result:
        print(f'call map   {result["call_map"]["check"]} {result["call_map"]["problems"][:3]}')
    if args.dispatches:
        print('\n' + cp.dispatch_text(result['dispatches'], top=args.top))
    return int(bool(failed))


def _render(doc, path, markdown=False, families=None, unavailable=False, name=None):
    """A metrics result as text, or as Markdown with what METHODOLOGY.md asks a reported number to state: platform,
    workload, window, scope, the compiled program's check, consistency, notes, problems and receipt, then the tables
    (`metrics.tables`). PATH is where the result is written (None: not written); NAME names it when it has no
    workload."""
    window, w, b = doc.get('window') or {}, doc.get('workload') or {}, doc.get('binary')
    workload = '; '.join(f'{k} {",".join(map(str, v)) if isinstance(v, list) else v}' for k, v in w.items() if k in (
        'model', 'name', 'label', 'phase', 'phases', 'batch', 'seq', 'context', 'target', 'graph', 'spec', 'kernel')
        and v not in (None, '')) + ('; batch_scaled (derived from batch 1)' if w.get('batch_scaled') else '')
    items = [('workload', workload or 'none (no work file)'),
             ('window', (f'{window["cycles"]:,} cycles ({window.get("source")})' if window.get('cycles') else
                         'none (no measurement: counted and derived numbers only)')
              + (f'; PMU readout check: {"; ".join(doc["pmu_check"][:3]) or "ok"}' if 'pmu_check' in doc else ''))]
    items += [(symbol, f'{x["cycles"]:,} ({x["definition"].split(": ", 1)[1]})' if 'cycles' in x else
               f'unavailable: {x["reason"]}') for symbol, x in (doc.get('windows') or {}).items()]
    items += [('not used', doc['measurement_problem'])] if doc.get('measurement_problem') else []
    items += [('scope', mx.scope_text(doc))] if doc.get('scope') else []
    if b:
        off = [r['counter'] for r in b.get('comparison') or () if r['difference']]
        items.append(('compiled', f'{b["input"]}: check {b["check"]}' + (
            f'; predicted PMU counters: {len(b["comparison"]) - len(off)} of {len(b["comparison"])} exact'
            if b.get('comparison') else '') + (f' ({", ".join(off[:4])} differ)' if off else '')))
    checks = (doc.get('consistency') or {}).get('checks', [])
    failed, notes = [c for c in checks if c['status'] == 'fail'], [c for c in checks if c['status'] == 'note']
    if checks:
        items.append(('consistent', (f'no: {len(failed)} of {len(checks)} checks fail' if failed else
                                     f'yes ({len(checks)} checks)') + (f'; {len(notes)} notes' if notes else '')))
    items += [('note', f'{c["name"]}: {c["detail"]}') for c in notes] + [('problem',
                                                                          x) for x in doc.get('problems') or ()]
    tool, files = (doc.get('receipt') or {}).get('tool'), (doc.get('receipt') or {}).get('inputs', [])
    if tool:
        items.append(('receipt', (f'`{path}`' if path else 'not written (-o writes it)') +
                      f' (atlascc.perf {(tool.get("commit") or "?")[:12]}'
                                 f'{" dirty" if tool.get("dirty") else ""}; inputs: '
                                 f'{", ".join(Path(i["path"]).name for i in files) or "none"})'))
    if markdown:
        lines = [f'### {_label(doc, name or path or "-")} on `{doc["platform"]["id"]}`', '']
        lines += [f'- {k[0].upper()}{k[1:]}: {v}' for k, v in items]
        for title, table in mx.tables(doc, markdown=True):
            lines += ['', f'{title[0].upper()}{title[1:]}.'] + ([''] + table if table else [])
        return '\n'.join(lines) + '\n'
    lines = [f'{"platform":10} {doc["platform"]["id"]}'] + [f'{k:10} {v}' for k, v in items]
    for title, table in mx.tables(doc, families=families, unavailable=unavailable):
        lines += ['', title] + table
    return '\n'.join(lines)


def _utilization(args):
    shown = [p for p in args.inputs if input_kind(p) == 'metrics']
    if shown:                         # metrics files (utilization -o) are shown as written
        if len(shown) != len(args.inputs) or args.trace:
            raise ValueError('metrics files are shown as written: pass them alone')
        print('\n\n'.join(_render(_json(p), p, args.markdown, args.family, args.all) for p in shown))
        return 0
    given = _gather(args)
    if args.trace:
        return _trace(args, given)
    p = plat.load(args.platform)
    if not given:
        raise ValueError('nothing to evaluate: pass a work file or .pt2 graph, a run (UART log or receipt) and, '
                         'optionally, the compiled deployment, e.g. utilization work.json run.uartlog compiled/')
    work = _load_work(given['work']) if 'work' in given else None
    measurement = _measurement(given['measure'], args.platform) if 'measure' in given else None
    if measurement is not None and args.window_cycles:
        measurement.update(cycles=args.window_cycles, window_override=True,
                           window=f'given with --window-cycles ({args.window_cycles:,} cycles); PMU counters withheld')
    census = _json(given['census']) if 'census' in given else ((measurement or {}).get('census') or
                                                              (work or {}).get('census'))
    traffic = dict((work or {}).get('traffic') or {}) or None
    problems, compiled, comparison = [], None, None
    inputs = [given.get(k) for k in ('work', 'measure', 'census')] + [args.sustained_receipt]
    if 'binary' in given:
        path, compiled = _analysis(given['binary'], args)
        traffic = dict(traffic or {}, program=compiled['traffic']['program'])
        census, problems = cp.merge_census(census, compiled)
        problems = [f'compiled program vs graph census: {x} (census downgraded to estimated)' for x in problems]
        if measurement is not None and not measurement.get('window_override'):
            comparison = cp.compare(compiled, measurement)
        inputs += cp.files(compiled, path)
    if args.sustained is None and args.sustained_receipt:
        raise ValueError('--sustained-receipt needs --sustained B/cycle')
    if args.sustained_receipt and not Path(args.sustained_receipt).is_file():
        raise ValueError(f'{args.sustained_receipt}: no such receipt')
    sustained = None if args.sustained is None else {'value': args.sustained, 'receipt': args.sustained_receipt}
    scope = args.scope or ('kernel' if (work or {}).get('kernel') else 'application')
    result = mx.evaluate(p, work=work, traffic=traffic, census=census, measurement=measurement,
                         sustained_bandwidth=sustained, scope=scope, comparison=comparison)
    result['problems'] = problems + result['problems']
    if compiled is not None:
        result['binary'] = {'input': str(given['binary']), 'check': compiled['check'], 'problems': compiled['problems'],
                            **({'comparison': comparison} if comparison is not None else {})}
    if work is not None and work.get('kernel'):
        result['kernel'] = {k: work['kernel'][k] for k in ('selector', 'nodes') if k in work['kernel']}
    counters = (measurement or {}).get('counters')
    if counters and not measurement.get('window_override'):
        result['pmu_check'] = pmu.check_counters(counters) if len(counters) == len(pmu.events()) else \
            ['partial counter set']
    doc = receipt.stamp(result, [str(i) for i in inputs if i], ' '.join(sys.argv))
    if args.out:
        receipt.write(args.out, doc)
    print(_render(doc, args.out, args.markdown, args.family, args.all, given.get('work') or given.get('measure')))
    return int(bool(result['consistency']['failed']))


def _trace(args, given):
    """`utilization --trace`: per-window measured rates of a region-traced run (`compiled.trace`)."""
    if not (args.program and args.graphs) or not {'binary', 'measure'} <= set(given):
        raise ValueError('--trace needs the compiled deployment and its run (for example @NAME), --program and '
                         '--graphs')
    works, files = _phase_works(args.graphs)
    uart = given['measure']
    if Path(uart).is_dir():
        uart = runlog.files(uart)['uart'] or uart
    doc = cp.trace(_analysis(given['binary'], args)[1], args.program, works, pmu.load(uart, args.platform),
                   args.platform)
    _save(args, doc, [uart, args.program, *files])
    print(f'call map: {doc["check"]} {doc["problems"][:3]}\nkind: {doc["kind"]}\nrates: {doc["rate"]}')
    rate = lambda r: [f'{r["device_macs"]:,}', f'{r["window_utilization_model_atlas"]:.5%}',
                      f'{r["window_utilization_executed"]:.5%}']
    print('\n'.join(mx.table(['calls', 'cycles', 'dev', 'host', 'device MACs', 'model rate', 'executed rate',
                              'phases'], [
        [f'{r["first"]}-{r["last_call"]}', f'{r["cycles"]:,}', r['device_calls'], r['host_calls'], *rate(r),
         ','.join(r['phases'])] for r in doc['windows']] + [
        [f'{a["first_call"]}-{a["last_call"]}', f'{a["cycles"]:,}', f'{a["windows"]} windows', '', *rate(a), key]
        for key, a in doc['phases'].items()])))
    return int(doc['check'] != 'pass')


def _roofline(args):
    p = plat.load(args.platform)
    if len(args.label or ()) > len(args.inputs):
        raise ValueError(f'{len(args.label)} --label options for {len(args.inputs)} inputs')
    docs = []                         # (path, label, doc); @NAME gives its compiled program and its run's metrics
    for i, item in enumerate(args.inputs):
        path, sep, label = item.partition('=')
        path, label = (path, label) if sep and not Path(item).exists() else (item, None)
        label = (args.label or [])[i] if i < len(args.label or ()) else label
        if not artifacts.is_ref(path):
            if Path(path).suffix != '.json':
                raise ValueError(f'{path}: roofline takes JSON files: work (intensity -o), metrics (utilization -o) '
                                 f'or a compiled-program analysis (compiled -o)')
            docs.append((path, label, _json(path)))
            continue
        name, run = artifacts.parse_ref(path)
        compiled = _analysis(f'@{name}', args)[1]
        if not run:
            docs.append((path, label, compiled))
        run = run or artifacts.latest_run(artifacts.load(name))
        if run:
            doc = mx.evaluate(p, traffic=compiled['traffic'], census=compiled['census'],
                              measurement=_measurement(f'@{name}/runs/{run}', args.platform))
            doc['workload'] = {'label': f'{name} {run}'}
            docs.append((f'@{name}/runs/{run}', label, doc))
    names = [label or _label(doc, path) for path, label, doc in docs]
    for key in ('seq', 'context'):    # inputs that would share a label are told apart by these
        for base in set(names):
            group = [i for i, n in enumerate(names) if n == base and not docs[i][1]]
            if len(group) > 1 and len({(docs[i][2].get('workload') or {}).get(key) for i in group}) > 1:
                for i in group:
                    value = (docs[i][2].get('workload') or {}).get(key)
                    names[i] += f', {key} {value}' if value is not None else ''
    points, runs = [], []
    for (path, _, doc), label in zip(docs, names):
        schema = doc.get('schema')
        if schema == mx.SCHEMA:
            found, why = rl.points_from_metrics(doc, label), 'no measured intensity or rate (needs a window, ' \
                                                             'Q_pmu and W or W_executed)'
            runs.append((label, doc))
        elif schema == wl.SCHEMA and 'traffic' in doc:
            shown = [('compulsory_per_phase' if m == 'compulsory' and m not in doc['traffic'] else m)
                     for m in args.traffic or ['compulsory', 'vmem_estimate']]
            shown = list(dict.fromkeys(shown + [m for m in ('program', 'program_pattern') if m in doc['traffic']]))
            found = rl.points_from_work(doc, doc['traffic'], label, models=shown, platform=p)
            why = 'no MACs or no bytes under the chosen traffic models'
        elif schema == cp.SCHEMA:
            found, why = cp.points(doc, label, p), 'the compiled program issues no matmul or moves no DMA byte'
        else:
            raise ValueError(f'{path}: roofline takes work files (intensity -o), metrics files (utilization -o) and '
                             f'compiled-program analyses (compiled -o), not {schema!r}')
        if not found:
            print(f'atlascc perf: {path}: nothing to plot: {why}', file=sys.stderr)
        points += found
    if not points:
        raise ValueError('no input gave a roofline point')
    data = rl.plot(p, points, args.out, title=args.title, simple=args.simple, references=not args.no_references,
                   runs=runs)
    if args.data:
        receipt.write(args.data, receipt.stamp(data, [d[0] for d in docs], ' '.join(sys.argv)))
    print(args.out)
    return 0


def _log(args):
    path, elf = args.path, args.elf
    if artifacts.is_ref(str(elf or '')):
        elf = artifacts.elf_sha256(artifacts.load(artifacts.parse_ref(elf)[0]))
    if artifacts.is_ref(str(path)):
        elf = elf or artifacts.elf_sha256(artifacts.load(artifacts.parse_ref(path)[0]))
        path = artifacts.resolve(path, 'run')
    report = runlog.check(path, platform=args.platform, source=args.source, simulator=args.simulator, elf=elf,
                          tag=args.tag)
    _save(args, report, report['files'].values())
    print(runlog.text(report))
    return int(not report['usable'])


def _artifacts(args):
    if args.action == 'list':
        print(artifacts.table())
    elif args.action == 'show':
        print(artifacts.show(args.name))
    elif args.action == 'path':
        print(artifacts.materialize(args.name, args.path))
    elif args.action == 'check':
        failed = False
        for name, result in artifacts.check(args.name).items():
            absent = result['unavailable']
            print(f'{name}: ' + ('FAIL' if result['problems'] else 'ok') + (
                f' ({len(absent)} of {result["files"]} files not available here: manifest checked, not their hashes)'
                if absent else ''))
            print(''.join(f'  {x}\n' for x in result['problems']) + ''.join(f'  not available here: {x}\n'
                                                                           for x in absent), end='')
            failed |= bool(result['problems'])
        return int(failed)
    elif args.action == 'fetch':
        result = artifacts.fetch(args.name, args.source)
        print(f'{args.name}: {len(result["fetched"])} fetched, {len(result["present"])} already in the store '
              f'{artifacts.store() / args.name}' + (f'; {len(result["missing"])} not '
                                                    f'found' if result['missing'] else ''))
        print(''.join(f'  not found: {x}\n' for x in result['missing']), end='')
        return int(bool(result['missing']))
    else:
        if args.add_run and args.sources:
            raise ValueError('--add-run adds a run to an existing artifact; --from creates one')
        if args.add_run and not args.run_log:
            raise ValueError('--add-run needs --run LOG|DIR')
        if not args.add_run:
            manifest, notes = artifacts.add(args.name, args.sources, kind=args.kind, description=args.describe,
                                            workload=args.workload, command=args.command,
                                            commits=dict(c.split('=', 1) for c in args.commit) or None,
                                            copy_to_store=args.store)
            if args.platform:
                manifest['build']['platform'] = args.platform
                artifacts._write_manifest(artifacts.root() / args.name, manifest)
            print(f'added {args.name}: a manifest of {len(manifest["files"])} files, '
                  f'{sum(f["bytes"] for f in manifest["files"]):,} B'
                  + (f', copied into the store {artifacts.store() / args.name}' if args.store else ''))
            print(''.join(f'  {note}\n' for note in notes), end='')
        if args.run_log:
            run_id, run, report = artifacts.add_run(
                args.name, args.run_log, platform=args.platform, date=args.date, source=args.source,
                simulator=args.simulator, board=args.board, clock_hz=args.clock_hz, results=args.results,
                notes=args.notes, copy_to_store=args.store)
            print(f'added run {args.name}/runs/{run_id}: {run["source"]} on {run["platform"]}, status '
                  f'{run["exit_status"]}, window {report["cycles"]:,} cycles')
            print(''.join(f'  warning: {w}\n' for w in report['warnings']), end='')
        problems = artifacts.check_one(args.name)
        print(''.join(f'  problem: {x}\n' for x in problems), end='')
        return int(bool(problems))
    return 0


# Parser ---------------------------------------------------------------------------------------------------------------

SHARED = {    # option groups several commands take
    'platform': [('--platform', {'default': 'tl100', 'help': 'platform id (default tl100; see platforms)'})],
    'isa': [('--isa', {'help': 'ISA tables: a Merlin design directory or an ISA view .json(.gz) (default: '
                               '$MERLIN_OOT_DESIGN, the artifact\'s design, the design beside the tile)'})],
    'counting': [('--policy', {'choices': ('atlas', 'captured'), 'help': 'dtype policy (default captured for Atlas '
                                                                         'graphs)'}),
                 ('--budget', {'type': int, 'help': 'VMEM budget of Q_vmem_estimate in bytes (default: tl100\'s '
                                                    'vmem.compiler_window_bytes, the compiler\'s data window)'}),
                 ('--tile', {'type': int, 'nargs': 3, 'default': (32, 32, 32), 'metavar': ('M', 'K', 'N')}),
                 ('--mxu', {'choices': ('mxu0', 'mxu1'), 'help': 'MXU the device work runs on, when known'})],
    'traffic': [('--traffic', {'type': _traffic_list, 'action': 'extend', 'metavar': 'MODEL[,MODEL]',
                               'help': 'traffic models shown: compulsory, unfused, vmem_estimate (default '
                                       'compulsory,vmem_estimate)'})],
    'out': [('-o', {'dest': 'out', 'help': 'write the result as JSON, with a receipt'})],
}
COMMANDS = (    # name, handler, help, example, options (flags..., {argparse keywords}) or a SHARED group name
    ('platforms', _platforms, 'the platforms and their facts, read from the RTL sources; the metric catalog',
     'platforms --show tl100 --markdown', ('--show', {'metavar': 'ID', 'help': 'one platform: every fact and derived '
                                                                               'quantity'}),
     ('--markdown', {'action': 'store_true', 'help': 'PLATFORMS.md, one platform, or with --metrics METRICS.md'}),
     ('--verify', {'action': 'store_true', 'help': 'read every fact from its RTL source and say where it was read'}),
     ('--fetch', {'action': 'store_true', 'help': 'fill the RTL source cache ($ATLASCC_CACHE)'}),
     ('--offline', {'action': 'store_true', 'help': '--fetch: only copy from the build archive'}),
     ('--metrics', {'action': 'store_true', 'help': 'print the metric catalog'})),
    ('intensity', _intensity, 'work, traffic and operational intensity of a graph, a factory or a model; with --op or '
     '--layer, one op or layer as a kernel with its bounds on each roof', 'intensity prefill/model.pt2 --level op -o '
     'prefill.json',
     ('target', {'help': '.pt2 or .mlir graph, pkg.mod:factory, hf:<model>, a workload spec .json, or (with --op or '
                         '--layer) a work file written with --level op'}),
     ('--phase', {'default': 'prefill', 'choices': ('prefill', 'decode'), 'help': 'hf: phase'}),
     ('--seq', {'type': int, 'help': 'hf: new tokens per sample (default 32 for prefill, 1 for decode)'}),
     ('--context', {'type': int, 'default': 0, 'help': 'hf: decode KV-cache length'}),
     ('--batch', {'type': int, 'help': 'hf: and factories: export at batch B'}),
     ('--scale-batch', {'type': int, 'default': 1, 'help': 'derive batch B from the batch-1 graph'}),
     ('--name', {'help': 'model name to record'}), ('--phase-label', {'help': 'phase name to record'}),
     ('--batch-label', {'type': int, 'help': 'batch of a saved graph, to record'}),
     ('--layer-pattern', {'help': 'regex naming a layer within a module path'}), 'counting',
     ('--level', {'choices': ('model', 'layer', 'op'), 'default': 'layer',
                  'help': 'layer (default) per-layer table; op also every node; model totals only'}), 'traffic',
     ('--top', {'type': int, 'default': 25, 'help': '--level op: the N ops with the most MACs (0: all)'}),
     ('--op', {'help': 'kernel: a node name or the end of its module path, as a regex'}),
     ('--layer', {'help': 'kernel: the end of a layer name, as a regex'}),
     ('--deployment', {'help': 'kernel: compiled program to take the traffic from (directory, compiled -o JSON or '
                               '@NAME)'}), 'isa', 'platform', 'out'),
    ('compiled', _compiled_program,
     'executed work, DMA bytes and launches of a compiled program, checked against a run, '
     'its graphs and program.json; per-dispatch intensity', 'compiled f2-deployment/compiled --measure run.uartlog '
     '-o compiled.json',
     ('path', {'help': 'compiled deployment or tile program, a compiled -o JSON or @NAME'}), 'isa',
     ('--elf', {'help': 'linked ELF: check that it embeds exactly the deployment\'s tile programs'}),
     ('--measure', {'help': 'a run of the same program: compare the predicted PMU counters'}),
     ('--graphs', {'nargs': '+', 'help': 'phase graphs (or work files written with --level op) in execution order: the '
                                         'census, launches checked against the graphs'}),
     ('--spec', {'help': 'workload spec: phase graphs with their counts'}),
     ('--program', {'help': 'program.json of the deployment (default: beside compiled/): checks each call'}),
     ('--dispatches', {'action': 'store_true', 'help': 'FLOP and bytes per dispatch, expected against actual loads'}),
     ('--gemm', {'type': int, 'nargs': '+', 'metavar': 'N',
                 'help': '--dispatches: M K N [BATCH] of the calls of a kernel '
                                                                    'without a graph'}),
     ('--k-steps', {'type': int, 'help': '--dispatches: tile matmuls per launch (default: the largest compiled)'}),
     ('--top', {'type': int, 'default': 12, 'help': '--dispatches: groups printed, largest first (0: all)'}),
     'platform', 'out'),
    ('utilization', _utilization, 'every metric for one window: units busy and utilized, headline, attainable; or the '
     'windows of a region trace', 'utilization work.json run.uartlog f2-deployment/compiled -o metrics.json',
     ('inputs', {'nargs': '*', 'metavar': 'INPUT', 'help': 'work file or graph, run, census, compiled program or '
                                                           '@NAME, recognized by path; or metrics files to show'}),
     'platform',
     ('--scope', {'choices': mx.SCOPES, 'help': 'what the window is (default application; kernel for a kernel file)'}),
     ('--work', {}), ('--measure', {}), ('--census', {}), ('--binary', {}), 'isa',
     ('--sustained', {'type': float, 'help': 'sustained DRAM bandwidth in B/cycle (estimated without a receipt)'}),
     ('--sustained-receipt', {'metavar': 'FILE', 'help': 'the DMA probe run behind --sustained (makes it measured)'}),
     ('--window-cycles', {'type': int, 'help': 'override the window (every PMU-based metric is then unavailable)'}),
     ('--family', {'nargs': '*', 'help': 'list only these metric families'}),
     ('--all', {'action': 'store_true', 'help': 'also list unavailable metrics and why'}),
     ('--markdown', {'action': 'store_true', 'help': 'Markdown tables, with what a reported number must state'}),
     ('--trace', {'action': 'store_true',
                  'help': 'per-window rates of a region-traced run (needs --program, --graphs)'}),
     ('--program', {'help': '--trace: program.json of the deployment'}),
     ('--graphs', {'nargs': '+', 'help': '--trace: phase graphs in execution order'}), 'out'),
    ('roofline', _roofline, 'plot work, kernel, metrics and compiled-program files on a platform roofline',
     'roofline prefill.json decode.json=decode metrics.json -o roofline.png',
     ('inputs', {'nargs': '+', 'metavar': 'INPUT', 'help': 'JSON file or @NAME, optionally FILE=LABEL'}), 'platform',
     ('--label', {'action': 'append', 'help': 'label of the next input, in order'}), 'traffic', 'isa', ('--title', {}),
     ('--simple', {'action': 'store_true', 'help': 'only the peak and the primary roof'}),
     ('--no-references', {'action': 'store_true', 'help': 'leave out the reference rates'}),
     ('--data', {'help': 'also write the roofline numbers as JSON'}), ('-o', {'dest': 'out', 'required': True})),
    ('log', _log, 'check a run (UART log, receipt, FireSim results directory) against the log contract',
     'log f2-trace/run --platform tl100', ('path', {'metavar': 'RUN', 'help': 'a run file or directory, or '
                                                                             '@NAME[/runs/<id>]'}),
     ('--platform', {'help': 'platform (default: the one of the run\'s source)'}),
     ('--source', {'choices': runlog.SOURCES, 'help': 'where the run came from, when the log does not say'}),
     ('--simulator', {'choices': runlog.SIMULATORS, 'help': 'RTL simulator, when the log does not say'}),
     ('--elf', {'help': 'the ELF the run should come from: a path, its sha256, or @NAME'}),
     ('--tag', {'default': 'ATLAS', 'help': 'tag of the STATUS, PMU and HASH lines'}), 'out'),
    ('artifacts', _artifacts, 'artifact manifests in artifacts/ and their files in the store, used as @NAME',
     'artifacts fetch k64-matmul --from merlin/out/experiments/atlas/tl100'),
)
ARTIFACT_ACTIONS = (    # action, help, options
    ('list', 'one line per artifact'), ('show', 'an artifact\'s manifest and runs', ('name', {})),
    ('check', 'manifests and, for the files here, hashes and runs; exit 1 on any problem', ('name', {'nargs': '?'})),
    ('fetch', 'copy an artifact\'s files into the store, checked by sha256', ('name', {}),
     ('--from', {'dest': 'source', 'metavar': 'DIR|URL', 'help': 'a directory holding the files or an https:// URL '
                                                                 '(default: the manifest\'s locations)'})),
    ('path', 'the store path of an artifact\'s file or folder, fetched when missing', ('name', {}),
     ('path', {'nargs': '?', 'default': ''})),
    ('add', 'write an artifact\'s manifest (--from) or add a run to one (--add-run)', ('name', {}),
     ('--from', {'dest': 'sources', 'action': 'append', 'default': [], 'metavar': 'PATH', 'help': 'a file or folder '
                 'of the artifact (repeat)'}), ('--kind', {'choices': artifacts.KINDS, 'default': 'kernel'}),
     ('--describe', {'default': '', 'metavar': 'TEXT'}), ('--workload', {'metavar': 'TEXT'}),
     ('--command', {'metavar': 'TEXT', 'help': 'the command that built it'}),
     ('--store', {'action': 'store_true', 'help': 'also copy the files into the store'}),
     ('--commit', {'action': 'append', 'default': [], 'metavar': 'REPO=SHA', 'help': 'a build commit (repeat)'}),
     ('--add-run', {'action': 'store_true', 'help': 'add --run to the existing artifact NAME'}),
     ('--run', {'dest': 'run_log', 'metavar': 'LOG|DIR', 'help': 'the run to record'}), ('--platform', {}),
     ('--date', {'help': 'YYYYMMDD (default: from the log)'}), ('--source', {'choices': runlog.SOURCES}),
     ('--simulator', {'choices': runlog.SIMULATORS}), ('--board', {}), ('--clock-hz', {'type': int}),
     ('--results', {'metavar': 'LOCATION', 'help': 'where the full results live'}), ('--notes', {'metavar': 'TEXT'})),
)


def _options(p, options):
    for option in options:
        for *flags, keywords in SHARED.get(option, ()) if isinstance(option, str) else [option]:
            p.add_argument(*flags, **keywords)


def _parser():
    parser = argparse.ArgumentParser(prog='atlascc perf', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')
    for name, run, help, example, *options in COMMANDS:
        p = sub.add_parser(name, help=help, description=help, epilog=f'example:\n  atlascc perf {example}',
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        g = p.add_argument_group('RTL sources (platform facts are read from them at load time)')
        g.add_argument('--rtl-root', action='append', default=[], metavar='REPO=PATH',
                       help='a checkout of REPO (for example ucb-bar/atlas-npu=../atlas-npu); repeat per repository')
        g.add_argument('--rtl-archive', metavar='TAR', help='the build archive (default $ATLASCC_RTL_ARCHIVE)')
        g.add_argument('--use-recorded', action='store_true', default=None,
                       help='use recorded values for facts whose source is not available (ATLASCC_USE_RECORDED=1)')
        _options(p, options)
        p.set_defaults(run=run)
    actions = sub.choices['artifacts'].add_subparsers(dest='action', required=True, metavar='ACTION')
    for action, help, *options in ARTIFACT_ACTIONS:
        _options(actions.add_parser(action, help=help), options)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else [str(a) for a in argv]
    args = _parser().parse_args(argv)
    try:
        roots = {}
        for item in args.rtl_root:
            repo, sep, path = item.partition('=')
            if not sep or not repo or not path:
                raise ValueError(f'--rtl-root {item!r}: expected REPO=PATH, for example ucb-bar/atlas-npu=../atlas-npu')
            roots[repo] = path
        plat.configure(roots=roots, archive=args.rtl_archive, use_recorded=args.use_recorded)
        if getattr(args, 'platform', None) not in (None, *plat.names()):
            raise ValueError(f'unknown platform {args.platform!r}; have {", ".join(plat.names())}')
        return args.run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f'atlascc perf: {error}', file=sys.stderr)
        return 1
    finally:
        recorded = plat.recorded_used()
        if recorded and not getattr(args, 'verify', False):
            print(f'atlascc perf: warning: {len(recorded)} platform facts use recorded values, source not read '
                  f'({", ".join(recorded[:3])}{", ..." if len(recorded) > 3 else ""}): {plat.NOT_CHECKED}',
                  file=sys.stderr)


if __name__ == '__main__':
    raise SystemExit(main())
