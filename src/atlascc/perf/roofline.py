"""Roofline data and plots for an Atlas platform.

`data()` returns the roofline as plain numbers (compute roofs, memory roofs, ridge points, points) and `ceilings()`
every line a roofline of the platform can draw. `plot()` draws one to a file with matplotlib (imported lazily, so
counting and metrics work without it); `figure()`, `fit()`, `draw()` and `save()` are its parts, also used by
examples/perf/make_figures.py.

x is operational intensity in FLOP per DRAM byte (1 MAC = 2 FLOP), y FLOP per second when the platform's core clock
is confirmed and FLOP per cycle otherwise; both log scale. An observed rate (K64's DMA) is a lower bound on the
sustained bandwidth, not a roof: it is drawn dotted and lighter and sets no ridge. Analytical points sit on one stated
DRAM roof (`primary_roof`: the serial-TL protocol ceiling, else the model curve, else the raw link) and are hollow;
measured or simulated points sit at the achieved rate and are filled; the marker shape is the traffic model. A
measured point's y is device FLOP over the Atlas-active window C_a when the run has it, since x counts device
traffic only.
"""

import math

from . import platform as plat

SERIES = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948')
MAX_GROUPS = len(SERIES)


def data(platform, points=(), include_onchip=True, primary=None):
    """The roofline as numbers: {unit, scale, compute: [...], memory: [...], ridges: [...], points: [...]}."""
    d = plat.derived(platform)
    peak = d['mxu.peak_flops_per_cycle']['value']
    f = platform['facts'].get('clock.core_hz', {}).get('value')
    scale = f if f else 1
    compute = [{'name': 'mxu', 'label': 'both MXUs, FP8 dense', 'flop_per_cycle': peak, 'status': d['mxu.peak_flops_per_cycle']['status']},
               {'name': 'mxu_one', 'label': 'one MXU', 'flop_per_cycle': peak / 2, 'status': d['mxu.peak_flops_per_cycle']['status']}]
    memory = [r for r in plat.roofs(platform) if include_onchip or r['kind'] != 'onchip']
    ridges = [{'roof': r['name'], 'flop_per_byte': peak / r['bytes_per_cycle']} for r in memory if r['kind'] != 'reference']
    primary = primary_roof(memory, primary)
    out_points = []
    for p in points:
        q = dict(p)
        bandwidth = primary['bytes_per_cycle'] if primary else None
        q.setdefault('attainable_flop_per_cycle', min(peak, p['intensity'] * bandwidth) if bandwidth else peak)
        q.setdefault('on_roof', primary['name'] if primary else None)
        out_points.append(q)
    return {'platform': platform['id'], 'unit': 'FLOP/s' if f else 'FLOP/cycle', 'scale': scale,
            'compute': compute, 'memory': memory, 'missing': plat.missing_roofs(platform), 'ridges': ridges,
            'primary_roof': primary['name'] if primary else None, 'points': out_points}


def ceilings(platform, runs=()):
    """Every line a roofline of `platform` can draw, as data: {platform, unit, scale, compute, memory, reference}.

    - compute: ceilings in FLOP/cycle: both MXUs (P), one MXU (P_each), MXU0 with one accumulator chain.
    - memory: roofs that are bounds, in B/cycle: the raw serial link per direction, the protocol ceiling for read-only,
      write-only and balanced traffic (balanced counts both directions together, each 32 B transaction paying a
      request or acknowledgement the other way), a measured sustained bandwidth when the platform has one, the
      npu_model DRAM curve (read, write), and the on-chip VMEM through the LSU (VLOAD and VSTORE paths together).
    - reference: observed rates that are not bounds (lower bounds on the sustained bandwidth): the platform's (K64)
      and, for each run in `runs` [(label, metrics result)], its `dma.bandwidth_outstanding`.

    Each entry: {name, label, value, unit, kind (`bound` or `reference`), status (rtl-derived, model, measured ...),
    scope (`compute`, `dram`, `onchip`)}. `scale` (Hz) converts per-cycle values to per-second when the clock is
    confirmed."""
    d = plat.derived(platform)
    f = platform['facts'].get('clock.core_hz', {}).get('value')

    def entry(name, label, key=None, value=None, unit='B/cycle', kind='bound', scope='dram', status=None):
        if key is not None:
            e = d.get(key)
            if not e or e['value'] is None:
                return None
            value, status = e['value'], e['status']
        return {'name': name, 'label': label, 'value': value, 'unit': unit, 'kind': kind, 'status': status,
                'scope': scope}

    peak = d['mxu.peak_flops_per_cycle']['value']
    status = d['mxu.peak_flops_per_cycle']['status']
    compute = [entry('mxu', 'both MXUs, FP8 dense', value=peak, unit='FLOP/cycle', scope='compute', status=status),
               entry('mxu_one', 'one MXU', value=peak / 2, unit='FLOP/cycle', scope='compute', status=status)]
    single = d.get('mxu.mxu0_single_accumulator_fraction')
    if single and single['value'] is not None:
        compute.append(entry('mxu0_single_accumulator', 'MXU0, one accumulator chain', value=peak / 2 * single['value'],
                             unit='FLOP/cycle', scope='compute', status=single['status']))
    memory = [entry('dram.link_raw_bytes_per_cycle', 'serial-TL raw, per direction', 'dram.link_raw_bytes_per_cycle'),
              entry('dram.link_read_bytes_per_cycle', 'serial-TL protocol, read-only stream',
                    'dram.link_read_bytes_per_cycle'),
              entry('dram.link_write_bytes_per_cycle', 'serial-TL protocol, write-only stream',
                    'dram.link_write_bytes_per_cycle'),
              entry('serial_tl.balanced_bytes_per_cycle', 'serial-TL protocol, balanced read and write (both directions)',
                    'serial_tl.balanced_bytes_per_cycle'),
              entry('dram.model_read_bytes_per_cycle', 'npu_model DRAM curve, reads', 'dram.model_read_bytes_per_cycle'),
              entry('dram.model_write_bytes_per_cycle', 'npu_model DRAM curve, writes', 'dram.model_write_bytes_per_cycle'),
              entry('vmem.lsu_bytes_per_cycle', 'VMEM via LSU (VLOAD + VSTORE)', 'vmem.lsu_bytes_per_cycle', scope='onchip')]
    reference = []
    for name, e in d.items():
        if name.startswith('measured.') and e['value'] is not None:
            target = memory if e.get('role') == 'roof' else reference
            target.append(entry(name, e.get('description') or name, value=e['value'], status='measured',
                                kind='bound' if e.get('role') == 'roof' else 'reference'))
    for label, result in runs:
        r = (result.get('metrics') or {}).get('dma.bandwidth_outstanding', {})
        if r.get('status') == 'ok':
            reference.append(entry(f'run.{label}', f'{label}: measured DMA rate while outstanding', value=r['value'],
                                   status='measured', kind='reference'))
    return {'platform': platform['id'], 'unit': 'FLOP/s' if f else 'FLOP/cycle', 'scale': f or 1, 'compute': compute,
            'memory': [m for m in memory if m], 'reference': reference}


PRIMARY_ORDER = ('dram.link_read_bytes_per_cycle', 'dram.model_read_bytes_per_cycle', 'dram.link_raw_bytes_per_cycle')


def primary_roof(memory, name=None):
    """The DRAM roof analytical points are placed on: `name` if given, else the serial-TL protocol ceiling,
    else the model curve, else the raw link. Measured lower bounds are never the default."""
    dram = {r['name']: r for r in memory if r['kind'] == 'dram'}
    if name and name in {r['name'] for r in memory if r['kind'] == 'reference'}:
        raise ValueError(f'{name} is a reference rate (a lower bound on the sustained bandwidth), not a roof')
    if name:
        if name not in dram:
            raise ValueError(f'no DRAM roof {name!r}; have {", ".join(dram)}')
        return dram[name]
    return next((dram[n] for n in PRIMARY_ORDER if n in dram), next(iter(dram.values()), None))


def points_from_work(work, traffic, label, models=('ideal', 'vmem')):
    """Analytical points for one workload: one per traffic model (with the workload's batch, when stated)."""
    flops = 2 * work['totals']['macs']
    batch = work.get('workload', {}).get('batch')
    return [{'label': label, 'traffic': m, 'intensity': flops / traffic[m]['bytes'], 'kind': traffic[m]['kind'],
             'flops': flops, 'bytes': traffic[m]['bytes'], 'batch': batch}
            for m in models if traffic.get(m, {}).get('bytes') and flops]


def _weaker(*metrics):
    """The kind of a point from the metrics that place it: the weakest kind over the evidence of its x (intensity) and
    its y (rate). An estimated placement makes the point estimated even when the window was measured."""
    from .metrics import _kind
    found = set()
    for m in metrics:
        found |= set((m or {}).get('evidence') or [])
    return _kind(found) if found else next((m['kind'] for m in metrics if m and m.get('kind')), 'measured')


def points_from_metrics(result, label):
    """A measured (or simulated) point: measured intensity and achieved FLOP/cycle.

    `intensity.measured` covers device work only (2 W_device / Q_measured), so with a census the y value is the device
    FLOP rate 2 W_device / C over the same window; without one it is the model rate `achieved_flops_per_cycle`. The
    point's kind is the weaker of its two coordinates' kinds: a measured window with an assumed placement (no
    compiled program) is an estimated point."""
    m = result['metrics']
    oi = m.get('intensity.measured', {}).get('value') if m.get('intensity.measured', {}).get('status') == 'ok' else None
    achieved = m.get('achieved_flops_per_cycle', {}).get('value')
    w_device = (result.get('census') or {}).get('W_device')
    windows = result.get('windows') or {}
    cycles = (result.get('window') or {}).get('cycles')
    window = 'C'
    if w_device and windows.get('C_a', {}).get('cycles'):
        cycles, window = windows['C_a']['cycles'], 'C_a'
    if w_device and cycles:
        achieved = 2 * w_device / cycles
    batch = (result.get('workload') or {}).get('batch')
    if oi is None or achieved is None:
        # Without model MACs (no work file, for example an npu_model run) the issued MACs still give a consistent
        # point: x = 2 W_issued / Q_measured, y = 2 W_issued / C, labelled as issued work.
        issued = m.get('intensity.issued', {})
        w_issued = (result.get('census') or {}).get('W_issued')
        if issued.get('status') != 'ok' or not w_issued or not cycles:
            return []
        if windows.get('C_a', {}).get('cycles'):
            cycles, window = windows['C_a']['cycles'], 'C_a'
        return [{'label': label, 'traffic': 'issued', 'intensity': issued['value'], 'kind': _weaker(issued),
                 'achieved_flop_per_cycle': 2 * w_issued / cycles, 'batch': batch, 'window': window}]
    kind = _weaker(m['intensity.measured'], m['achieved_flops_per_cycle'])
    return [{'label': label, 'traffic': 'measured', 'intensity': oi, 'achieved_flop_per_cycle': achieved, 'kind': kind,
             'batch': batch, 'window': window,
             'note': 'y: device FLOP over ' + ('the Atlas-active window C_a' if window == 'C_a' else 'the window C')}]


# -- drawing ---------------------------------------------------------------------------------------------------------

SURFACE, INK, TEXT, SUBTLE, GRID, AXIS, REFERENCE = ('#ffffff', '#1d1d1b', '#3b3a37', '#6b6a66', '#e8e7e3', '#c9c8c2',
                                                     '#a19f99')
STYLE = {'font.family': 'DejaVu Sans', 'axes.edgecolor': AXIS, 'axes.labelcolor': TEXT, 'xtick.color': AXIS,
         'ytick.color': AXIS, 'xtick.labelcolor': SUBTLE, 'ytick.labelcolor': SUBTLE, 'axes.unicode_minus': False,
         'hatch.linewidth': 0.8, 'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'path.simplify': False}
HALO = dict(boxstyle='square,pad=0.12', fc=SURFACE, ec='none')
SHAPES = {'ideal': 'o', 'vmem': 's', 'compiled': 'D', 'issued': 'D', 'pattern': 'D', 'unfused': '^', 'device': 'v',
          'measured': 'o'}
SHAPE_NAMES = {'ideal': 'ideal traffic', 'vmem': 'VMEM estimate', 'compiled': 'compiled traffic',
               'issued': 'compiled program', 'pattern': 'compiled pattern (est.)', 'unfused': 'unfused, op by op',
               'device': 'device calls (placement)', 'measured': 'measured'}
LINES = {'peak': (INK, 1.0, '-'), 'ceiling': (TEXT, 0.62, '-'), 'primary': (INK, 1.0, '-'), 'bound': (TEXT, 0.62, '-'),
         'other': (SUBTLE, 0.62, (0, (7, 2.5, 1.5, 2.5))), 'reference': (REFERENCE, 0.85, (0, (1, 1.7)))}
KEY_LINES = {'primary': 'bound: compute ceiling or memory roof', 'other': "another platform's roof",
             'reference': 'reference rate, not a bound'}
SHORT = {'dram.link_raw_bytes_per_cycle': 'raw link', 'dram.link_read_bytes_per_cycle': 'read',
         'dram.link_write_bytes_per_cycle': 'write', 'serial_tl.balanced_bytes_per_cycle': 'balanced',
         'dram.model_read_bytes_per_cycle': 'npu_model DRAM, read',
         'dram.model_write_bytes_per_cycle': 'npu_model DRAM, write', 'vmem.lsu_bytes_per_cycle': 'VMEM via LSU'}
PRIMARY_NAME = {'dram.link_read_bytes_per_cycle': 'Serial-link ceiling', 'dram.link_raw_bytes_per_cycle': 'Raw link',
                'dram.model_read_bytes_per_cycle': 'npu_model DRAM'}
ORDER = ('below-right', 'above-left', 'right', 'left', 'below', 'above', 'above-right', 'below-left')
DIRECTIONS = {'below-right': (0.75, -0.75, 'left', 'top'), 'right': (1, 0, 'left', 'center'),
              'above-left': (-0.75, 0.75, 'right', 'bottom'), 'below': (0, -1, 'center', 'top'),
              'left': (-1, 0, 'right', 'center'), 'above': (0, 1, 'center', 'bottom'),
              'above-right': (0.75, 0.75, 'left', 'bottom'), 'below-left': (-0.75, -0.75, 'right', 'top')}


def tint(color, amount):
    """`color` mixed with white: amount 1 is the color, 0 is white."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(255 - (255 - c) * amount):02x}' for c in rgb)


def figure(width, height, title=None, subtitle=None, note=None, fs=10):
    """A width x height in figure with a title, a grey subtitle and a wrapped footnote, and axes filling the rest
    (`fit` then makes room for the tick labels). `fs` is the text size in points; titles, marks and lines follow it."""
    import textwrap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(width, height), dpi=200)
    pad = min(0.3, 0.03 * width)
    y = height - pad
    big = width > 5                     # slide sizes; a paper column gets smaller titles
    for text, size, color in ((title, fs * (1.55 if big else 1.29), INK), (subtitle, fs * (1.1 if big else 1.03), SUBTLE)):
        if text:
            fig.text(pad / width, y / height, text, fontsize=size, color=color, va='top')
            y -= size / 72 * 1.3
    bottom = pad
    if note:
        lines = textwrap.wrap(note, int((width - 2 * pad) * 72 / (fs * 0.82 * 0.55)))
        fig.text(pad / width, pad / height, '\n'.join(lines), fontsize=fs * 0.82, color=SUBTLE, va='bottom',
                 linespacing=1.3)
        bottom += (len(lines) + 0.7) * fs * 0.82 / 72 * 1.3
    ax = fig.add_axes([0, 0, 1, 1])
    ax._box, ax._fs = (pad, bottom, width - pad, y - fs / 72), fs
    fit(ax)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(labelsize=fs * 0.9, length=0, pad=fs * 0.45)
    ax.set_axisbelow(True)
    return fig, ax


def fit(ax):
    """Place `ax` inside its box, shrunk so that its tick labels and axis titles fit (call before data labels)."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    x0, y0, x1, y1 = ax._box
    w, h, dpi = fig.get_figwidth(), fig.get_figheight(), fig.dpi
    grow = [0.0] * 4
    for _ in range(3):                  # tick labels move with the axes: three passes settle them
        ax.set_position([(x0 + grow[0]) / w, (y0 + grow[1]) / h, (x1 - x0 - grow[0] - grow[2]) / w,
                         (y1 - y0 - grow[1] - grow[3]) / h])
        tight, pos = ax.get_tightbbox(renderer), ax.get_window_extent(renderer)
        grow = [max(0.0, d) / dpi for d in (pos.x0 - tight.x0, pos.y0 - tight.y0, tight.x1 - pos.x1, tight.y1 - pos.y1)]


def log_axis(axis, lo, hi, fmt):
    """Decade ticks from lo to hi, labelled by `fmt`, no minor ticks."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axis.set_major_locator(FixedLocator([10.0 ** e for e in range(math.ceil(math.log10(lo) - 1e-9),
                                                                    math.floor(math.log10(hi) + 1e-9) + 1)]))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _p: fmt(v)))


def save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, facecolor=SURFACE, metadata={'Software': None} if str(path).endswith('.png') else None)
    plt.close(fig)


def _rect(box):
    from matplotlib.path import Path
    x0, y0, x1, y1 = box if isinstance(box, tuple) else box.extents
    return Path([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], closed=True)


class _Space:
    """Room for labels on the axes: text and marks (polygons) and lines (polylines) to keep clear of, in pixels."""

    def __init__(self, ax):
        self.ax, self.r = ax, ax.figure.canvas.get_renderer()
        self.solid, self.lines = [], []

    def px(self, points):
        return points * self.ax.figure.dpi / 72

    def add_line(self, artist):
        from matplotlib.path import Path
        path = artist.get_transform().transform_path(artist.get_path())
        found = [Path(p) for p in path.to_polygons(closed_only=False) if len(p) > 1]
        self.lines += found
        return found

    def add_box(self, box):
        self.solid.append(_rect(box))

    def add_mark(self, x, y, diameter):
        px, py = self.ax.transData.transform((x, y))
        r = self.px(diameter / 2)
        self.solid.append(_rect((px - r, py - r, px + r, py + r)))

    def cost(self, poly, skip=()):
        """How crowded the polygon is: 0 when free; a line it crosses counts 1, text or a mark it covers 3, leaving the
        axes 100."""
        inside = self.ax.get_window_extent(self.r)
        out = not all(inside.x0 <= x <= inside.x1 and inside.y0 <= y <= inside.y1 for x, y in poly.vertices)
        return (100 * out + 3 * sum(poly.intersects_path(s, filled=True) for s in self.solid)
                + sum(poly.intersects_path(line, filled=False) for line in self.lines if not any(line is k for k in skip)))

    def free(self, poly, skip=()):
        return self.cost(poly, skip) == 0

    def place(self, make, tries, skip=()):
        """The first of `tries` whose artist `make(try)` -> (artist, polygon) is free, else the least crowded."""
        best = None
        for n, attempt in enumerate(tries):
            artist, poly = make(attempt)
            cost = self.cost(poly, skip)
            if cost == 0:
                break
            artist.remove()
            best = min(best or (cost, n), (cost, n))
        else:
            artist, poly = make(tries[best[1]])
        self.solid.append(poly)
        return artist

    def label(self, x, y, text, order, fs, color=TEXT, mark=True):
        """Label the point (x, y) in the first direction of `order` that is free, one label distance out, else
        two to four (with a leader)."""
        from matplotlib.text import Text
        base = fs * 1.05 if mark else fs * 0.5

        def make(attempt):
            k, d = attempt
            dx, dy, ha, va = DIRECTIONS[d]
            t = self.ax.annotate(text, (x, y), xytext=(dx * base * k, dy * base * k), textcoords='offset points', ha=ha,
                                 va=va, fontsize=fs, color=color, zorder=8, bbox=HALO, linespacing=1.15,
                                 arrowprops=dict(arrowstyle='-', color=AXIS, lw=fs * 0.07, shrinkA=0,
                                                 shrinkB=fs * 0.5) if k > 1 else None)
            t.update_positions(self.r)
            return t, _rect(Text.get_window_extent(t, self.r))
        return self.place(make, [(k, d) for k in (1, 2, 3, 4) for d in order])

    def along(self, x0, x1, y_of, texts, fs, color, skip=(), beside=True):
        """Label the line from x0 to x1 (straight on the log axes) along its direction at the first free place from
        its lower end: on the line (a halo breaks it), else just above or below it; else (`beside`) horizontal past its
        end or below the line; each with the first of `texts`, then the shorter ones."""
        from matplotlib.path import Path
        ax = self.ax
        p0, p1 = (ax.transData.transform((x, y_of(x))) for x in (x0, x1))
        theta = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        c, s = math.cos(theta), math.sin(theta)

        def make(attempt):
            text, f, side = attempt
            if f is None:                   # horizontal: past the end of the line, else below it
                at, dy = side
                x = x0 * (x1 / x0) ** at
                t = ax.annotate(text, (x, y_of(x)), xytext=(fs * 0.4 if at == 1 else 0, dy * fs), ha='left',
                                textcoords='offset points', va='center', fontsize=fs, color=color, zorder=6, bbox=HALO)
                return t, _rect(t.get_window_extent(self.r))
            x = x0 * (x1 / x0) ** f
            t = ax.text(x, y_of(x), text, ha='left', va='center', fontsize=fs, color=color, zorder=6, bbox=HALO,
                        rotation_mode='anchor')
            box, pad = t.get_window_extent(self.r), self.px(fs * 0.15)
            half = box.height / 2 + pad
            ox, oy = ax.transData.transform((x, y_of(x)))
            ox, oy = ox - s * side * (half + pad), oy + c * side * (half + pad)
            t.set_position(ax.transData.inverted().transform((ox, oy)))
            t.set_rotation(math.degrees(theta))
            corners = [(-pad, -half), (box.width + pad, -half), (box.width + pad, half), (-pad, half)]
            return t, Path([(ox + c * u - s * v, oy + s * u + c * v) for u, v in corners + corners[:1]], closed=True)
        ends = [(1.0, dy) for dy in (0, 1.3, -1.3, 2.6, -2.6)] + [(f, dy) for f in (0.6, 0.45, 0.3) for dy in (-3, -4.5)]
        ends = ends if beside else []
        return self.place(make, [(text, f, side) for text in texts for f, side in
                                 [(n / 25, side) for n in range(2, 24) for side in (0, 1, -1)]
                                 + [(None, end) for end in ends]], skip)

    def rows(self, items, y, fs, color):
        """Labels (x, text) centred above height y, each raised row by row until it overlaps no other: [(x, box,
        row)]."""
        from matplotlib.text import Text
        out = []
        for x, text in sorted(items):
            for row in range(4):
                t = self.ax.annotate(text, (x, y), xytext=(0, fs * (0.35 + 1.2 * row)), textcoords='offset points',
                                     ha='center', va='bottom', fontsize=fs, color=color, zorder=7)
                t.update_positions(self.r)
                box = Text.get_window_extent(t, self.r)
                if row == 3 or not any(box.overlaps(b.expanded(1.15, 1.0)) for _, b, _ in out):
                    break
                t.remove()
            out.append((x, box, row))
            self.add_box(box)
        return out


def _number(x):
    return f'{x / 1000:.3g}k' if x >= 1000 else f'{x:,.0f}' if x >= 100 else f'{x:.3g}'


def draw(ax, platform, points, simple=False, references=True, runs=(), extra=(), key=True):
    """Draw the roofline of `platform` with `points` on axes from `figure()`; return `data()` with `ceilings`.

    Every compute ceiling and memory roof (`simple`: the peak and the primary roof only), reference rates (with each
    run's measured DMA rate, `runs` [(label, metrics result)]) and `extra` roofs [{value, name}] of another platform;
    one colour (a point's `color`, else the series) and one direct label per label group, arrows along a batch sweep.
    Not `simple`: arcs to a group's other traffic models, intensity guides, drops from achieved points to their bound,
    ridge values and (`key`) a key."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    fs = ax._fs
    ms, lw, thin, small = 0.86 * fs, 0.15 * fs, 0.08 * fs, 0.75 * fs
    rl = data(platform, points)
    ceil = rl['ceilings'] = ceilings(platform, runs=runs)
    k = rl['scale'] / 1e9 if rl['scale'] != 1 else 1.0
    y_of = lambda flop_per_cycle: flop_per_cycle * k             # noqa: E731
    peak = ceil['compute'][0]['value']
    primary = rl['primary_roof']
    roofs = []
    for m in ceil['memory'] + (ceil['reference'] if references and not simple else []):
        if simple and m['name'] != primary:
            continue
        style = 'reference' if m['kind'] == 'reference' else 'primary' if m['name'] == primary else 'bound'
        name = PRIMARY_NAME.get(m['name'], 'Memory roof') if simple else SHORT.get(m['name']) or (
            m['name'][4:] + ' DMA' if m['name'].startswith('run.') else m['label'].split(',')[0])
        same = next((r for r in roofs if style != 'reference' != r['style'] and r['value'] == m['value']), None)
        if same:
            same['name'] += f' or {name}'
            same['style'] = 'primary' if 'primary' in (style, same['style']) else same['style']
        else:
            roofs.append({'value': m['value'], 'name': name, 'style': style})
    roofs += [dict(r, style=r.get('style', 'other')) for r in extra]
    groups = []
    for p in rl['points']:
        g = next((g for g in groups if g['label'] == p['label']), None)
        if g is None:
            groups.append(g := {'label': p['label'], 'points': [],
                                'color': p.get('color') or SERIES[len(groups) % len(SERIES)]})
        achieved = p.get('achieved_flop_per_cycle')
        g['points'].append(dict(p, filled=achieved is not None,
                                y=achieved if achieved is not None else p['attainable_flop_per_cycle']))
    if len(groups) > MAX_GROUPS:
        raise ValueError(f'{len(groups)} workloads on one roofline; at most {MAX_GROUPS} (split the plot)')

    xs, ys = [p['intensity'] for p in rl['points']], [p['y'] for g in groups for p in g['points']]
    bounds = [r for r in roofs if r['style'] != 'reference']
    ridge = max([peak / r['value'] for r in bounds] or [peak])
    lo, hi = 10 ** math.floor(math.log10(min(xs + [ridge]) / 1.5)), 10 ** math.ceil(math.log10(ridge * 2))
    bw = next((r['value'] for r in roofs if r['style'] == 'primary'), None)
    ylo, yhi = min(ys + [lo * (bw or peak / ridge)]) / (5 if simple else 4), peak * (2.6 if simple else 4.6)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(y_of(ylo), y_of(yhi))
    log_axis(ax.xaxis, lo, hi, lambda v: f'{v / 1000:g}k' if v >= 1000 else f'{v:g}')
    log_axis(ax.yaxis, y_of(ylo), y_of(yhi), lambda v: f'{v:,g}')
    ax.grid(True, color=GRID, lw=0.075 * fs, zorder=0)
    ax.set_xlabel('Operational intensity (FLOP per DRAM byte)', fontsize=fs, labelpad=fs * 0.5)
    tall = ax._box[3] - ax._box[1] > 3
    ax.set_ylabel(('Performance (GFLOP/s at %s MHz)' % f'{rl["scale"] / 1e6:,.0f}' if tall else 'GFLOP/s') if k != 1
                  else 'Performance (FLOP/cycle)', fontsize=fs, labelpad=fs * 0.5)
    fit(ax)
    space = _Space(ax)

    def line(x, y, style, zorder=3, obstacle=True):
        color, width, dash = LINES[style]
        artist, = ax.plot(x, [y_of(v) for v in y], color=color, lw=lw * width, ls=dash, zorder=zorder,
                          solid_capstyle='butt', dash_capstyle='butt')
        return space.add_line(artist) if obstacle else ()

    compute = [(peak, 'peak')] + ([] if simple else [(peak / 2, 'ceiling')])
    for value, style in compute:
        line([lo, hi], [value, value], style)
    far, spans = (max(xs) * 3 if xs else hi), []
    for r in roofs:
        b = r['value']
        x0, x1 = max(lo, ylo / b), min(far if r['style'] == 'reference' else peak / b, hi)
        spans.append((r, x0, x1, line([x0, x1], [x0 * b, x1 * b], r['style'], 2.6 if r['style'] == 'reference' else 3,
                                      obstacle=r['style'] != 'reference')))
    ridges = sorted(peak / r['value'] for r in bounds if peak / r['value'] <= hi)
    ax.plot(ridges, [y_of(peak)] * len(ridges), ls='', marker='o', ms=ms * 0.42, color=INK, zorder=4)
    for x in ridges:
        space.add_mark(x, y_of(peak), ms * 0.42)

    for g in groups:
        pts = g['points']
        g['sweep'] = sorted((p for p in pts if p.get('batch') is not None), key=lambda p: p['batch'])
        if len({p['batch'] for p in g['sweep']}) < 2:
            g['sweep'] = []
        pairs = list(zip(g['sweep'], g['sweep'][1:])) if g['sweep'] else [] if simple else \
            [(pts[0], p) for p in pts[1:] if not p['filled'] and p['traffic'] != pts[0]['traffic']]
        for a, b in pairs:
            pa, pb = (a['intensity'], y_of(a['y'])), (b['intensity'], y_of(b['y']))
            if math.dist(ax.transData.transform(pa), ax.transData.transform(pb)) > space.px(ms * 1.6):
                arrow = FancyArrowPatch(pa, pb, connectionstyle='arc3,rad=0.32', arrowstyle='-|>', lw=thin,
                                        mutation_scale=ms * 0.8, color=g['color'], zorder=5, shrinkA=ms / 2 + 2,
                                        shrinkB=ms / 2 + 2)
                ax.add_patch(arrow)             # thin: labels may cross it on their halo
        for p in pts:
            shape = SHAPES.get(p['traffic'], 'o')
            size, x, y = ms * {'s': 0.9, 'D': 0.8}.get(shape, 1.0), p['intensity'], y_of(p['y'])
            ax.plot([x], [y], ls='', marker=shape, ms=size + lw * 2.2, mew=0, mfc=SURFACE, zorder=6.5)
            ax.plot([x], [y], ls='', marker=shape, ms=size, mew=lw, mec=g['color'],
                    mfc=g['color'] if p['filled'] else SURFACE, zorder=7)
            space.add_mark(x, y, size + lw * 2.2)
    drops = []
    for g in groups if bw and not simple else ():
        for p in g['points']:
            bound = min(peak, p['intensity'] * bw)
            if p['filled'] and bound > p['y'] * 1.25:      # a gap worth a drop
                space.add_line(ax.plot([p['intensity']] * 2, [y_of(p['y']), y_of(bound)], color=g['color'], lw=thin,
                                       zorder=4.5)[0])
                drops.append((p['intensity'], y_of((p['y'] * bound) ** 0.5), f'÷{bound / p["y"]:#.2g}'))

    if simple:
        unit = 'GFLOP/s' if k != 1 else 'FLOP/cycle'
        for text, x, dx, ha in ((f'Compute peak: {y_of(peak):,.0f} {unit}', lo, 1, 'left'),
                                (f'Ridge: {ridge:,.0f} FLOP/B', ridge, -1, 'right')):
            t = ax.annotate(text, (x, y_of(peak)), xytext=(dx * fs * 0.5, fs * 0.4), textcoords='offset points',
                            ha=ha, va='bottom', fontsize=fs * 0.9, color=SUBTLE, zorder=6)
            space.add_box(t.get_window_extent(space.r))
    else:
        for x, box, row in space.rows([(x, _number(x)) for x in ridges], y_of(peak), small, SUBTLE):
            if row:
                top = ax.transData.inverted().transform((0, box.y0 - space.px(1)))[1]
                ax.plot([x, x], [y_of(peak), top], color=AXIS, lw=thin * 0.8, zorder=3)
        texts = [f'{ceil["compute"][0]["label"][:1].upper()}{ceil["compute"][0]["label"][1:]}: {peak:,.0f} FLOP/cycle',
                 f'One MXU: {peak / 2:,.0f}']
        for (value, style), text, rows in zip(compute, texts, ((0.4, 1.6, 2.8), (-0.4, 0.4))):
            def make(dy, value=value, style=style, text=text):
                t = ax.annotate(text, (hi, y_of(value)), xytext=(-fs * 0.5, dy * fs), textcoords='offset points',
                                ha='right', va='bottom' if dy > 0 else 'top', fontsize=fs * 0.9, zorder=6, bbox=HALO,
                                color=TEXT if style == 'peak' else SUBTLE)
                return t, _rect(t.get_window_extent(space.r))
            space.place(make, rows)
        handles = []
        seen = {(p['traffic'], p['filled']) for g in groups for p in g['points']}
        for traffic, shape in SHAPES.items():
            for filled in (False, True):
                if (traffic, filled) in seen and not (traffic == 'measured' and not filled):
                    name = SHAPE_NAMES[traffic] + (', achieved' if filled and traffic != 'measured' else '')
                    handles.append(Line2D([], [], ls='', marker=shape, ms=ms * 0.75, mew=lw * 0.8, mec=SUBTLE,
                                          mfc=SUBTLE if filled else 'none', label=name))
        for style, text in KEY_LINES.items():
            if style in {r['style'] for r in roofs} | {'primary'}:
                color, width, dash = LINES[style]
                handles.append(Line2D([], [], color=color, lw=lw * width, ls=dash, label=text))
        for n, loc in enumerate(('lower right', 'upper left', 'lower right') if key else ()):
            legend = ax.legend(handles=handles, loc=loc, frameon=False, fontsize=small, labelcolor=TEXT,
                               handlelength=2.0, borderaxespad=0.5, labelspacing=0.35)
            box = legend.get_window_extent(space.r)
            if n == 2 or space.free(_rect(box)):
                space.add_box(box)
                break
        guides = sorted((p['intensity'], p['y'], g['color']) for g in groups for p in g['points']
                        if p['traffic'] == g['points'][0]['traffic'] and not p['filled'])
        for (x, box, _), (_, y, color) in zip(space.rows([(x, _number(x)) for x, _, _ in guides], y_of(ylo), fs * 0.9,
                                                         TEXT), guides):
            start = ax.transData.inverted().transform((0, box.y1 + space.px(1)))[1]
            ax.plot([x, x], [start, y_of(y)], color=tint(color, 0.6), lw=thin, zorder=2)
        for x, y, text in drops:
            space.label(x, y, text, ('right', 'left'), fs * 0.9, mark=False)

    def roof_labels(references):
        for r, x0, x1, own in spans:
            if (r['style'] == 'reference') == references:
                name, value = r['name'], f'{r["value"]:.3g}'
                text = f'{name}: {value} B/cycle' + {'reference': ', reference',
                                                     'other': ', another platform'}.get(r['style'], '')
                space.along(x0, x1, lambda x, b=r['value']: y_of(x * b), (text, f'{name}: {value}', f'{value} B/cycle'),
                            small, TEXT if r['style'] in ('primary', 'bound') else SUBTLE, own,
                            beside=simple or r['style'] == 'reference')

    if not simple:                          # dense: the roofs first; simple: the points first
        roof_labels(False)
    for g in groups:
        for p in (g['sweep'][0], g['sweep'][-1]) if g['sweep'] else ():
            space.label(p['intensity'], y_of(p['y']), f'B={p["batch"]}', ('above-left', 'below-right', 'left', 'above'),
                        small, SUBTLE)
    for g in groups:
        pts = g['points']
        p = next((p for p in pts if p['filled']), None) or (g['sweep'][1] if g['sweep'] else pts[0])
        space.label(p['intensity'], y_of(p['y']), g['label'], ORDER, fs)
    if simple:
        roof_labels(False)
    roof_labels(True)
    return rl


def plot(platform, points, path, title=None, simple=False, references=True, runs=(), subtitle=None, note=None,
         size=(12.0, 7.0), fs=10, **options):
    """Draw the roofline to `path` (PNG, SVG or PDF by extension) and return the data dict (with `ceilings`): a
    `figure()` of `size` inches with `title`, `subtitle` and `note` (default: what the marks mean) around `draw()`,
    which gets `simple`, `references`, `runs` and `options` (extra, key)."""
    if note is None:
        rl = data(platform, points)
        roof = next((r['label'] for r in rl['memory'] if r['name'] == rl['primary_roof']), 'the compute peak')
        note = (f'{platform["name"]}. Hollow: attainable, placed on {roof} at that traffic. Filled: achieved, measured or '
                'simulated.' + ('' if simple or not references else ' Dotted: observed rates, not bounds.'))
        if rl['missing']:
            note += ' Not drawn (unconfirmed inputs): ' + '; '.join(f'{k} ({v})' for k, v in rl['missing'].items()) + '.'
    fig, ax = figure(*size, title or f'Roofline: {platform["name"]}', subtitle, note, fs)
    rl = draw(ax, platform, points, simple=simple, references=references, runs=runs, **options)
    save(fig, path)
    return rl
