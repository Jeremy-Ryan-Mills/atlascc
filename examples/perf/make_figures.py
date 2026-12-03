"""Seven figures of Atlas performance for slides and papers, drawn from the committed results.

    python examples/perf/make_figures.py [OUT_DIR]          (default docs/perf/figures)

Reads docs/perf/results/{work,metrics}/*.json (written by examples/perf/reproduce_results.sh), docs/perf/results/tinyllama-trace.json and the platform files. The
layer figure also counts the SmolVLA prefix graph named in the receipt of work/smolvla-prefix.json (its sha256 is
checked; PREFIX_GRAPH names a copy elsewhere), so it needs torch. Writes NN-name-slide.png (10 x 5.6 in) and
NN-name-paper.png (3.5 in wide) per figure, and figures.json: every plotted number with its kind, and the files read.
The fill of a mark carries its evidence: hollow is an analytical bound, filled is measured, hatched is estimated,
dashed grey is at a reference rate (not a bound).
"""

import functools
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path

from atlascc.perf import compiled, models, platform as plat, roofline as rl, traffic, workload
from atlascc.perf import metrics as mx

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'docs' / 'perf' / 'results'
BLUE, ORANGE, GREEN, VIOLET, YELLOW, MAGENTA = '#2a78d6', '#eb6834', '#199e70', '#4a3aa7', '#eda100', '#e87ba4'
RUN = 'tinyllama-tl100-window@tl100'
NOTE = 'FireSim TL100, Atlas 500 MHz.'
WORKLOADS = (('TinyLlama prefill', 'tinyllama-tl100-prefill', BLUE), ('TinyLlama decode', 'tinyllama-tl100-decode', BLUE),
             ('SmolVLA prefix', 'smolvla-prefix', ORANGE), ('SmolVLA denoise step', 'smolvla-denoise', ORANGE),
             ('SmolVLA inference', 'smolvla-inference-b1', ORANGE))
READ = {}                                   # path -> sha256 of every input read
logging.getLogger('torch.export.pt2_archive._package').setLevel(logging.ERROR)   # one warning per empty buffer


def load(rel):
    path = RESULTS / f'{rel}.json'
    READ[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def pct(value, digits=3):
    """0.4851 -> '48.5 %', 9.48e-05 -> '0.00948 %' (digits significant figures)."""
    v = value * 100
    if v >= 99.95:
        return '100 %'
    return f'{v:.{max(0, digits - 1 - math.floor(math.log10(abs(v)))) if v else 0}f} %'


def entry(label, value, unit, kind, **extra):
    return dict(label=label, value=value, unit=unit, kind=kind, **extra)


def gflops(p, scale):
    y = p['achieved_flop_per_cycle'] if p.get('achieved_flop_per_cycle') is not None else p['attainable_flop_per_cycle']
    return y * scale / 1e9


def point_values(data):
    return [entry(p['label'] + (f' ({p["traffic"]})' if p['traffic'] not in ('ideal', 'measured') else ''),
                  p['intensity'], 'FLOP/B', p['kind'] if p.get('achieved_flop_per_cycle') is not None else 'analytical',
                  traffic=p['traffic'], gflops=gflops(p, data['scale'])) for p in data['points']]


def ideal_points(specs):
    points = []
    for label, name, color in specs:
        work = load(f'work/{name}')
        points += [dict(p, color=color) for p in rl.points_from_work(work, work['traffic'], label, models=('ideal',))]
    return points


# -- horizontal bars on a log axis (ladder, layer) -------------------------------------------------------------------

def bar(ax, y, x0, x1, kind, color, fs, height=0.44):
    from matplotlib.patches import Rectangle
    box = dict(xy=(x0, y - height / 2), width=x1 - x0, height=height, joinstyle='miter')
    if kind == 'measured':
        ax.add_patch(Rectangle(**box, fc=color, ec=color, lw=0, zorder=3))
    elif kind == 'estimated':
        ax.add_patch(Rectangle(**box, fc=rl.tint(color, 0.22), ec=rl.tint(color, 0.85), lw=0, hatch='////', zorder=3))
        ax.add_patch(Rectangle(**box, fc='none', ec=color, lw=fs * 0.15, zorder=4))
    else:
        reference = kind == 'reference'
        ax.add_patch(Rectangle(**box, fc=rl.SURFACE, ec=rl.SUBTLE if reference else color, lw=fs * 0.15, zorder=3,
                               ls=(0, (3, 2)) if reference else '-'))


def hbars(ax, labels, values, kinds, color, texts, fs):
    n, lo = len(values), 10 ** math.floor(math.log10(min(values)))
    ax.set_xscale('log')
    ax.set_xlim(lo, 1)
    ax.set_ylim(n - 0.5, -0.5)
    rl.log_axis(ax.xaxis, lo, 1, lambda v: f'{v * 100:g} %')
    ax.spines['left'].set_visible(False)
    ax.grid(True, axis='x', color=rl.GRID, lw=fs * 0.075)
    ax.set_yticks(range(n), labels, fontsize=fs, color=rl.TEXT)
    rl.fit(ax)
    renderer = ax.figure.canvas.get_renderer()
    for i, (v, kind, text) in enumerate(zip(values, kinds, texts)):
        bar(ax, i, lo, v, kind, color, fs)
        t = ax.annotate(text, (v, i), xytext=(-fs * 0.6, 0), textcoords='offset points', ha='right', va='center',
                        fontsize=fs, zorder=6, color=rl.SURFACE if kind == 'measured' else rl.TEXT)
        inside = t.get_window_extent(renderer).x0 > ax.transData.transform((lo, i))[0] + fs * 2.4 * renderer.dpi / 72
        if kind == 'estimated' or not inside:                # beside the bar instead
            t.xyann = (fs * 0.6, 0)
            t.set_ha('left')
            t.set_color(rl.TEXT)
    return ax


# -- the seven figures: each draw(width, fs, paper) -> (figure, values) ----------------------------------------------

def roofline_figure(width, height, fs, paper):
    points = ideal_points(WORKLOADS)
    points += [dict(p, color=BLUE) for p in rl.points_from_metrics(load(f'metrics/{RUN}'), 'TinyLlama run, device rate')]
    fig, ax = rl.figure(width, height, 'Every model phase is bound by the serial link',
                        'TL100 roofline at ideal DRAM traffic' if paper else
                        'Atlas on FireSim TL100: roofline at ideal DRAM traffic, both MXUs, FP8',
                        f'{NOTE} Hollow: analytical bound at ideal traffic. Filled: measured run, device FLOP over '
                        'measured DMA bytes, per Atlas-active cycle.', fs)
    data = rl.draw(ax, plat.load('tl100'), points, simple=True)
    return fig, point_values(data)


def ladder(width, height, fs, paper):
    run = load(f'metrics/{RUN}')
    att, m = run['attainable'], run['metrics']
    link = att['ideal@dram.link_protocol']
    steps = [('Peak, both MXUs', 1.0, 'analytical', None),
             ('Compute-only bound', att['compute_only']['utilization'], att['compute_only']['kind'], 'tile padding'),
             ('Serial-link bound, workload', link['utilization'], link['kind'], 'serial-link bandwidth, ideal traffic'),
             ('HFU (issued MACs over C)', m['hfu']['value'], m['hfu']['kind'], 'implementation: host time, one MXU'),
             ('MFU (model MACs over C)', m['mfu']['value'], m['mfu']['kind'], 'padding inside issued tiles')]
    fig, ax = rl.figure(width, height, 'From peak to achieved: TinyLlama on TL100',
                        'Share of both-MXU FP8 peak, prefill + decode window C (log scale)',
                        f'{NOTE} Hollow: analytical bound for the whole workload at ideal traffic; filled: measured '
                        'over C.', fs)
    hbars(ax, [s[0] for s in steps], [s[1] for s in steps], [s[2] for s in steps], BLUE,
          [pct(s[1]) for s in steps], fs)
    renderer = fig.canvas.get_renderer()
    for i in range(1, len(steps)):
        ratio = steps[i - 1][1] / steps[i][1]
        t = ax.annotate(f'÷{ratio:,.0f}  {steps[i][3]}' if ratio >= 10 else f'÷{ratio:.2g}  {steps[i][3]}',
                        (steps[i][1], i - 0.5), xytext=(fs * 0.3, 0), textcoords='offset points', va='center',
                        fontsize=fs * 0.9, color=rl.SUBTLE)
        if t.get_window_extent(renderer).x1 > ax.get_window_extent(renderer).x1:   # past the axes: end at its edge
            t.xy, t.xyann = (1.0, i - 0.5), (0, 0)
            t.set_ha('right')
    return fig, [entry(s[0], s[1], 'ratio of both-MXU peak', s[2], cause=s[3]) for s in steps]


def batch(width, height, fs, paper):
    points = ideal_points([('TinyLlama decode, 512 context', f'tinyllama-ref-decode-c512-b{b}', BLUE) for b in
                           (1, 4, 16, 64)] + [('SmolVLA inference', f'smolvla-inference-b{b}', ORANGE) for b in
                                              (1, 4, 16, 64)])
    fig, ax = rl.figure(width, height, 'Batching raises intensity, but not past the ridge',
                        'Batch B = 1, 4, 16, 64 on the TL100 serial-link roof, ideal DRAM traffic',
                        f'{NOTE} Hollow: analytical bound at ideal traffic. Batches above 1 are derived from the '
                        'batch-1 graphs.', fs)
    data = rl.draw(ax, plat.load('tl100'), points, simple=True)
    return fig, [dict(v, label=f'{v["label"]} B={p["batch"]}') for v, p in zip(point_values(data), data['points'])]


def memory(width, height, fs, paper):
    platforms = (('tl100', 'ideal@dram.link_protocol', 'TL100 serial link'),
                 ('npu-model', 'ideal@dram.model', 'npu_model DRAM'))
    rows = []
    for label, name, color in WORKLOADS:
        work = load(f'work/{name}')
        cells = []
        for pid, key, _ in platforms:
            p = plat.load(pid)
            e = mx.attainable(p, mx.context(p, work=work, traffic=work['traffic'], census=work.get('census')))[key]
            cells.append(e)
        rows.append((label, color, cells))
    roofs = {pid: {r['name']: r['bytes_per_cycle'] for r in plat.roofs(plat.load(pid))} for pid, _, _ in platforms}
    fig, ax = rl.figure(width, height, 'Same models, different memory systems',
                        'Attainable share of both-MXU peak at ideal traffic (log scale)',
                        f'Hollow: analytical bounds. TL100: serial link, '
                        f'{roofs["tl100"]["dram.link_read_bytes_per_cycle"]:.3g} B/cycle each way. npu_model: DRAM curve, '
                        f'{roofs["npu-model"]["dram.model_read_bytes_per_cycle"]:.3g} read and '
                        f'{roofs["npu-model"]["dram.model_write_bytes_per_cycle"]:.3g} write B/cycle, shared.', fs)
    lo = min(c['utilization'] for _, _, cells in rows for c in cells) / 20
    ax.set_xscale('log')
    ax.set_xlim(lo, 1)
    ax.set_ylim(len(rows) - 0.5, -1.0)
    rl.log_axis(ax.xaxis, lo, 1, lambda v: f'{v * 100:g} %')
    ax.spines['left'].set_visible(False)
    ax.grid(True, axis='x', color=rl.GRID, lw=fs * 0.075)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=fs, color=rl.TEXT)
    rl.fit(ax)
    ms, gap = fs * 0.86, fs * 0.43 + fs * 0.6
    for i, (label, color, (a, b)) in enumerate(rows):
        ax.plot([a['utilization'], b['utilization']], [i, i], color=rl.tint(color, 0.45), lw=fs * 0.15, zorder=3)
        for e, shape, sign in ((a, 'o', -1), (b, 'D', 1)):
            ax.plot([e['utilization']], [i], ls='', marker=shape, ms=ms * (0.86 if shape == 'D' else 1), mew=fs * 0.15,
                    mec=color, mfc=rl.SURFACE, zorder=5)
            ax.annotate(pct(e['utilization'], 2), (e['utilization'], i), xytext=(sign * gap, 0),
                        textcoords='offset points', ha='left' if sign > 0 else 'right', va='center', fontsize=fs * 0.9,
                        color=rl.TEXT)
            if i == 0:                      # the platforms, named once above the first row
                ax.annotate(platforms[sign > 0][2], (e['utilization'], 0), xytext=(-sign * ms / 2, gap),
                            textcoords='offset points', ha='right' if sign < 0 else 'left', va='bottom',
                            fontsize=fs * 0.9, color=rl.SUBTLE)
    return fig, [entry(f'{label} @ {pid}', e['utilization'], 'ratio of both-MXU peak', e['kind'], bound=e['bound'])
                 for label, _, cells in rows for (pid, _, _), e in zip(platforms, cells)]


def epilogue_estimate(trace, census, works):
    """Estimated cycles of the host epilogues (final norm, lm_head, KV outputs; once per phase) from the trace windows,
    as docs/perf/results/README.md derives them. A window more than 5 times the median holds an epilogue; its other
    calls are charged at their phase's typical cost per call (from the phase's single-phase windows without one), and
    the rest is the epilogue. In a window that spans two phases, the first phase's calls are its device calls not in
    its single-phase windows, times its calls per device call (both phases run the same Atlas nodes: checked)."""
    windows = trace['windows']
    cycles = sorted(w['cycles'] for w in windows)
    median = (cycles[(len(cycles) - 1) // 2] + cycles[len(cycles) // 2]) / 2
    epilogue = [w for w in windows if w['cycles'] > 5 * median]
    phases = list(dict.fromkeys(p for w in windows for p in w['phases']))
    if len({works[p]['census']['W_issued'] for p in phases}) != 1 or census['calls'] % len(phases):
        raise ValueError('phases differ in Atlas work: cannot split device calls evenly')
    per_call, per_device, single = {}, {}, {}
    for p in phases:
        own = [w for w in windows if w not in epilogue and w['phases'] == [p]]
        calls = sum(w['device_calls'] + w['host_calls'] for w in own)
        per_call[p], per_device[p] = sum(w['cycles'] for w in own) / calls, calls / sum(w['device_calls'] for w in own)
        single[p] = sum(w['device_calls'] for w in windows if w['phases'] == [p])
    total = 0
    for w in epilogue:
        others = w['device_calls'] + w['host_calls'] - 1
        if len(w['phases']) == 1:
            split = {w['phases'][0]: others}
        else:
            first, second = w['phases']
            n = round((census['calls'] // len(phases) - single[first]) * per_device[first])
            split = {first: n, second: others - n}
        total += w['cycles'] - sum(n * per_call[p] for p, n in split.items())
    return total


def time_split(width, height, fs, paper):
    from matplotlib.patches import Rectangle
    run, trace = load(f'metrics/{RUN}'), load('tinyllama-trace')
    c, m = run['window']['cycles'], run['metrics']
    atlas, fence = m['atlas_enabled']['value'], m['core.dma_fence_stall']['value']
    epi = epilogue_estimate(trace, run['census'], {p: load(f'work/tinyllama-tl100-{p}') for p in ('prefill', 'decode')}) / c
    other, clock = 1 - atlas - epi, plat.load('tl100')['facts']['clock.core_hz']['value']
    fig, ax = rl.figure(width, height, "Where TinyLlama's time goes on TL100",
                        f'Prefill + decode window: {c / 1e9:,.1f} G cycles, {c / clock:,.0f} s at {clock / 1e6:,.0f} MHz',
                        f'{NOTE} Solid: measured. Hatched: estimated from the 32-call trace windows.', fs)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    ax.axis('off')
    rl.fit(ax)
    box = ax.get_window_extent(fig.canvas.get_renderer())
    per_pt = 2 / (box.height / fig.dpi * 72)                # data units per point, vertically
    h, gap = (0.24 if paper else 0.8) * 72 * per_pt, fs * 0.15 / 72 / (box.width / fig.dpi)
    mid = -0.25                                             # the bar a little low: three lines of text above it
    ax.add_patch(Rectangle((0, mid - h / 2), atlas - gap / 2, h, fc=GREEN, lw=0, zorder=3))
    for x0, x1, fill, ink, hatch in ((atlas, atlas + epi, 0.30, 0.95, '////'), (atlas + epi, 1.0, 0.13, 0.55, '\\\\')):
        ax.add_patch(Rectangle((x0 + gap / 2, mid - h / 2), x1 - x0 - gap, h, fc=rl.tint(VIOLET, fill),
                               ec=rl.tint(VIOLET, ink), lw=0, hatch=hatch, zorder=3))
    y0, y1 = mid + h / 2 + fs * 0.6 * per_pt, mid + h / 2 + fs * 1.4 * per_pt
    for x0, x1 in ((0, atlas - gap / 2), (atlas + gap / 2, 1.0)):            # brackets: Atlas against the host
        ax.plot([x0, x0, x1, x1], [y0, y1, y1, y0], color=rl.AXIS, lw=fs * 0.08, clip_on=False)
    text = dict(textcoords='offset points', fontsize=fs, color=rl.TEXT, linespacing=1.3)
    ax.annotate(f'Atlas enabled\n{pct(atlas)}, measured;\n{pct(fence, 2)} of it waits on DMA', (0, y1),
                xytext=(0, fs * 0.5), ha='left', va='bottom', **text)
    ax.annotate(f'Host CPU\n{pct(1 - atlas)}, measured', ((atlas + 1) / 2, y1), xytext=(0, fs * 0.5), ha='center',
                va='bottom', **text)
    for x0, x1, name, value in ((atlas, atlas + epi, 'LM-head epilogues', epi), (atlas + epi, 1, 'Other host work', other)):
        ax.annotate(f'{name}\n≈{pct(value)}, estimated', ((x0 + x1) / 2, mid - h / 2), xytext=(0, -fs), ha='center',
                    va='top', **text)
    return fig, [entry('Atlas enabled', atlas, 'share of window', m['atlas_enabled']['kind']),
                 entry('Atlas executing (no DMA fence)', m['core.executing']['value'], 'share of window',
                       m['core.executing']['kind']),
                 entry('Atlas waiting on DMA (share of enabled)', fence, 'share of Atlas-enabled cycles',
                       m['core.dma_fence_stall']['kind']),
                 entry('Host LM-head epilogues', epi, 'share of window', 'estimated', cycles=epi * c),
                 entry('Other host work', other, 'share of window', 'estimated'),
                 entry('Host CPU, total', 1 - atlas, 'share of window', m['atlas_enabled']['kind'])]


@functools.lru_cache
def layer_bounds():
    """The first SigLIP q_proj of the SmolVLA prefix as a standalone kernel on TL100: compute only, ideal traffic on
    the protocol ceiling, ideal traffic at the K64 reference rate (not a bound) and the compiler's traffic, estimated
    from the TinyLlama run's DMA bytes per issued matmul and per output tile (one per launch)."""
    recorded = load('work/smolvla-prefix')['receipt']['inputs'][0]
    graph = Path(os.environ.get('PREFIX_GRAPH') or recorded['path'])
    digest = hashlib.sha256(graph.read_bytes()).hexdigest()
    if digest != recorded['sha256']:
        raise ValueError(f'{graph}: sha256 {digest[:12]} is not that of the graph the results counted')
    READ[str(graph)] = digest
    kernel = workload.extract_kernel(models.analyze_graph(graph, keep_nodes=True), op='qlinear_1')
    flows = traffic.traffic(kernel)
    run = load(f'metrics/{RUN}')
    tm, tk, tn = kernel['tile']
    flows['pattern'] = compiled.pattern_traffic(
        kernel, run['metrics']['dma.read.bytes']['value'] / (run['census']['W_issued'] / (tm * tk * tn)),
        run['metrics']['dma.write.bytes']['value'] / run['census']['launches_recorded'], 'TinyLlama TL100 run')
    result = mx.evaluate(plat.load('tl100'), work=kernel, traffic=flows,
                         census=compiled.graph_census([(kernel, 1)], mxu='mxu1'), scope='kernel')
    att = result['attainable']
    k64 = next(r for r in result['reference_rates'] if r['name'] == 'measured.k64_dma')['at_rate']['ideal']
    g = next(g for n in kernel['nodes'] for g in n['gemms'] if not g.get('opaque'))
    bounds = [(label, short, att[key]['one_mxu']['utilization'], att[key]['utilization'], att[key]['kind'])
              for key, label, short in (('compute_only', 'Resident in VMEM (compute only)', 'Resident in VMEM'),
                                        ('ideal@dram.link_protocol', 'Streamed, ideal traffic, link ceiling',
                                         'Streamed, ideal, link'))]
    bounds.append(('At the K64 reference rate, ideal traffic (not a bound)', 'K64 rate, ideal (not a bound)',
                   k64['one_mxu'], k64['utilization'], 'reference'))
    e = att['pattern@dram.link_protocol']
    bounds.append(("Streamed, the compiler's traffic, link ceiling", "Streamed, compiler's traffic",
                   e['one_mxu']['utilization'], e['utilization'], e['kind']))
    return g, bounds


def layer(width, height, fs, paper):
    g, bounds = layer_bounds()
    fig, ax = rl.figure(width, height, 'One layer: resident against streamed',
                        f'SigLIP q_proj, {g["m"]}x{g["k"]}x{g["n"]}, share of one MXU' if paper else
                        f'SigLIP vision q_proj, M={g["m"]} K={g["k"]} N={g["n"]}: share of one MXU\'s peak',
                        f'{NOTE} Hollow: analytical bound; dashed: at the K64 reference rate, not a bound; hatched: '
                        "estimated from TinyLlama's DMA per tile. Against both MXUs the streamed values halve.", fs)
    hbars(ax, [b[1] if paper else b[0] for b in bounds], [b[2] for b in bounds], [b[4] for b in bounds], ORANGE,
          [pct(b[2], 2 if b[4] == 'estimated' else 3) for b in bounds], fs)
    return fig, [entry(b[0], b[2], 'ratio of one-MXU peak', b[4], both_mxus=b[3]) for b in bounds]


def roofline_full(width, height, fs, paper):
    """Every ceiling and roof of TL100, npu_model's DRAM roof and the reference rates (slide only), and each workload
    at every traffic model it has; the measured window also at its compiled traffic and as the run itself."""
    run, tl = load(f'metrics/{RUN}'), plat.load('tl100')
    points = []
    short = {'TinyLlama decode': 'TL decode', 'TinyLlama run, prefill + decode': 'TL run', 'SmolVLA prefix': 'VLA prefix',
             'SmolVLA inference': 'VLA inference', 'TinyLlama prefill': 'TL prefill',
             'SmolVLA denoise step': 'VLA denoise'}
    for label, name, color in (('TinyLlama decode', 'tinyllama-tl100-decode', MAGENTA),
                               ('TinyLlama run, prefill + decode', 'tinyllama-tl100-window', BLUE),
                               ('SmolVLA prefix', 'smolvla-prefix', ORANGE), ('SmolVLA inference', 'smolvla-inference-b1', GREEN),
                               ('TinyLlama prefill', 'tinyllama-tl100-prefill', VIOLET),
                               ('SmolVLA denoise step', 'smolvla-denoise', YELLOW)):
        work = load(f'work/{name}')
        label = short[label] if paper else label
        pts = rl.points_from_work(work, work['traffic'], label, models=('ideal', 'vmem'))
        if RUN.startswith(f'{name}@'):
            device, issued = run['census']['W_device'], run['inputs']['Q.issued']['value']
            pts.append({'label': label, 'traffic': 'compiled', 'intensity': 2 * device / issued, 'kind': 'counted',
                        'flops': 2 * device, 'bytes': issued})
            pts += rl.points_from_metrics(run, label)
        points += [dict(p, color=color) for p in pts]
    npu = next(m for m in rl.ceilings(plat.load('npu-model'))['memory'] if m['name'] == 'dram.model_read_bytes_per_cycle')
    fig, ax = rl.figure(width, height, 'Under every roof and traffic model, the link binds',
                        'TL100, FP8: serial-TL roofs, every traffic model' if paper else
                        'Atlas on FireSim TL100, FP8. DRAM roofs: the serial-TL link, raw and through its protocol',
                        f'{NOTE} Hollow: bound on the read-only protocol roof at that traffic (ideal and compiled: '
                        'analytical; VMEM: estimated). Filled: the measured run, device FLOP per Atlas-active cycle.'
                        + (' \u25cb ideal, \u25a1 VMEM estimate, \u25c7 compiled, \u25cf measured. TL: TinyLlama; VLA: '
                           'SmolVLA. Not drawn at this size: npu_model roof, reference rates.' if paper
                           else ' Dotted: observed rates, not bounds.'), fs)
    data = rl.draw(ax, tl, points, references=not paper, runs=[('TinyLlama run', run)], key=not paper,
                   extra=() if paper else [{'value': npu['value'], 'name': 'npu_model DRAM', 'style': 'other'}])
    peak = data['ceilings']['compute'][0]['value']
    values = [entry(c['label'], c['value'], 'FLOP/cycle', 'analytical') for c in data['ceilings']['compute']]
    values += [entry(m['label'], m['value'], 'B/cycle', 'analytical', ridge_flop_per_byte=peak / m['value'])
               for m in data['ceilings']['memory']]
    values.append(entry(npu['label'], npu['value'], 'B/cycle', 'model-param', platform='npu-model'))
    values += [entry(r['label'], r['value'], 'B/cycle', 'reference') for r in data['ceilings']['reference']]
    return fig, values + point_values(data)


FIGURES = (('roofline', roofline_figure, 2.75), ('ladder', ladder, 2.2), ('batch', batch, 2.75),
           ('memory', memory, 2.35), ('time', time_split, 2.0), ('layer', layer, 2.4),
           ('roofline-full', roofline_full, 4.4))
KINDS = {'analytical': 'exact counts and RTL-derived peaks and roofs; a bound, not a run',
         'measured': 'cycles or PMU counters of a TL100 FireSim run', 'estimated': 'depends on an estimate',
         'reference': 'at an observed rate that is a lower bound on the sustained bandwidth; not a bound',
         'model-param': 'a bound on a model parameter (npu_model\'s DRAM curve)'}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {'schema': 'atlas.perf.figures', 'kinds': KINDS, 'figures': {}}
    for n, (name, draw, paper_height) in enumerate(FIGURES, 1):
        for size, (width, height, fs) in (('slide', (10.0, 5.6, 11)), ('paper', (3.5, paper_height, 6.6))):
            fig, values = draw(width, height, fs, size == 'paper')
            title = fig.texts[0].get_text()
            rl.save(fig, out / f'{n:02d}-{name}-{size}.png')
            if size == 'slide':
                doc['figures'][name] = {'files': f'{n:02d}-{name}-{{slide,paper}}.png', 'title': title, 'values': values}
    doc['inputs'] = [{'path': k, 'sha256': v} for k, v in sorted(READ.items())]
    (out / 'figures.json').write_text(json.dumps(doc, indent=1) + '\n')
    print(out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'docs' / 'perf' / 'figures')
