#!/usr/bin/env python3
"""Analyze a DMA-probe UART log: measured rate beside the hub and link predictions, the verdicts, and JSON.

    python3 split_uart.py UARTLOG [--json SUMMARY.json] [--programs GEN/programs.json]
                                  [--npu-predictions probe_predictions.json]
                                  [--latency L | --latency-read L --latency-write L]

Each case is one `DP <i> <name> W=... rb=... ...` line (probe.c). The case parameters come from the build's
programs.json (`--programs`) or, without it, from probe_spec.cases('tl100'), and must match the bytes the PMU
counted. Both models (probe_spec.simulate) are evaluated at the unloaded round trip the run itself measured: the
mean d1.r read latency (rl/rc) for loads and the d1.w write latency (wl/wc) for stores, unless given.

The table has, per case: measured B/cycle (PMU bytes over the rdcycle window), the hub and link predictions,
which one is closer (`=` when they agree within 5 %, so the case cannot tell them apart), mean beats in flight
(response_wait_beat_cycles / outstanding_cycles), mean latency, request-backpressure share of the window, and
the saturated and limit-blocked cycles. The verdicts:

  d3     rate(stride 64 B) / rate(stride 32 B) and rate(4 KiB) / rate(32 B), per direction: hub predicts ~2 (less
         where the link caps it), link predicts 1. The closer prediction wins when within 25 % of the measurement.
  d2     spread of the rate across slot counts at sizes >= 1 KiB (hub: flat), mixed over single-direction rate
         (hub: ~1, link: up to 1.67), and the count of discriminating points closer to each model.
  cap    every point at or below the serial-TL framing ceiling (0.2133 B/cycle per direction).
  d1     the unloaded round trip, read and write, at sequential addresses and at a 4 KiB stride: the PMU mean
         (A-fire to D-fire, `lat`), the stream's own per-transfer timing (mean, sd, min, median, max) and the
         latency histogram (expected: 256-1023 cycles).

--npu-predictions takes npu_model's TL100 runs of the corner streams (npu_model results/
probe_predictions.json: keys `<read|write|mixed>/<config>`) and prints them beside the measured B/active, beats in
flight and latencies of the corners' stand-ins d2.r.4k.s8, d2.w.4k.s7 and d2.m.4k.s7 (B__cal is the calibrated hub,
A__cal the calibrated link-only model).

--json writes the machine-readable summary for atlascc perf and npu_model. `cases` rows carry `case` (the corners'
stand-ins as `read`, `write`, `mixed`, the names npu_model's compare_probe.py looks up; every other case by its probe name,
also in `name`), the counters, `total_B_per_dma_active_cycle`, `beats_in_flight_mean`, `read_latency_mean`,
`write_latency_mean`, the predictions, and for Mess cases the probe and phase cycles. `mess_points` lists the
Mess points (timed probe latency and delivered background bandwidth). `measurements` holds the corners' stand-ins as
platform measurements (`dram.sustained_bytes_per_cycle` for the read stream: B_sus), with this log and its sha256 as receipt.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_spec as spec  # noqa: E402

START = re.compile(r'^DMA PROBE START build=(\S+)(.*)$')
LINE = re.compile(r'^DP (\d+) (\S+)((?: \w+=\S+)*) (ok|FAIL)(.*)$')
COMPLETE = re.compile(r'^DMA PROBE COMPLETE (PASS|FAIL)(.*)$')
STOP = re.compile(r'^DP STOP (\d+)')
KV = re.compile(r'(\w+)=(\S+)')
FIELDS = ('W', 'rb', 'wb', 'ti', 'rc', 'wc', 'oc', 'rw', 'bp', 'sat', 'lim', 'rl', 'wl', 'pr', 'ph')
AGREE, CONSISTENT = 0.05, 0.25
CAP_TOLERANCE = 0.01        # window edges: rdcycle brackets the launch, so a true rate can only read lower
# The first probe's corners (4 KiB x 8 outstanding, measured on TL100) are stood in for by the 4 KiB points with the
# most outstanding; compare_probe.py looks them up as `read`, `write` and `mixed`.
CORNER_CASE = {'d2.r.4k.s8': 'read', 'd2.w.4k.s7': 'write', 'd2.m.4k.s7': 'mixed'}
NPU_CONFIGS = ('B__cal', 'A__cal', 'B', 'A')


def ratio(a, b):
    return a / b if b else None


def parse(text):
    doc = {'start': None, 'complete': None, 'atlas_complete': False, 'stopped_at': None, 'lines': {}, 'details': []}
    for raw in text.splitlines():
        line = raw.strip()
        if m := START.match(line):
            doc['start'] = {'build': m.group(1), **{k: int(v) for k, v in KV.findall(m.group(2))}}
        elif m := LINE.match(line):
            fields = {}
            for k, v in KV.findall(m.group(3)):
                fields[k] = [int(x) for x in v.split(',')] if k == 'h' else (float(v) if '.' in v else int(v))
            fail = {k: int(v) for k, v in KV.findall(m.group(5))}
            doc['lines'][m.group(2)] = {'index': int(m.group(1)), 'name': m.group(2), 'check': 'PASS' if m.group(4) == 'ok' else 'FAIL',
                                        'fields': fields, 'failure': fail}
        elif m := COMPLETE.match(line):
            doc['complete'] = {'status': m.group(1), **{k: int(v) for k, v in KV.findall(m.group(2))}}
        elif m := STOP.match(line):
            doc['stopped_at'] = int(m.group(1))
        elif line.startswith('DP PMU ') or line.startswith('DP DATA '):
            doc['details'].append(line)
        elif line == 'ATLAS COMPLETE':
            doc['atlas_complete'] = True
    return doc


def closer(measured, hub, link):
    if measured is None or not hub or not link:
        return None
    if abs(hub - link) <= AGREE * max(hub, link):
        return '='
    return 'hub' if abs(math.log(measured / hub)) < abs(math.log(measured / link)) else 'link'


def analyze(doc, cases, latency):
    rows, pmu = [], bool(doc['start'] and doc['start'].get('pmu', 1))
    for case in cases:
        got = doc['lines'].get(case['name'])
        row = {'case': CORNER_CASE.get(case['name'], case['name'])}
        row.update({k: case[k] for k in ('index', 'name', 'group', 'direction', 'size', 'slots', 'stride',
                                         'read_bytes', 'write_bytes')})
        row['link_cap_B_per_cycle'] = spec.cap(case)
        if case['kind'] == 'mess':
            row.update({k: case[k] for k in ('rd', 'bg', 'probe', 'program', 'background_bytes')})
        if got is None:
            row['check'] = 'MISSING'
            rows.append(row)
            continue
        f = got['fields']
        window = f.get('W')
        rb, wb = f.get('rb', 0), f.get('wb', 0)
        row.update(check=got['check'], failure=got['failure'] or None, counters=f, window_cycles=window,
                   measured_B_per_cycle=ratio(rb + wb, window), read_B_per_cycle=ratio(rb, window),
                   write_B_per_cycle=ratio(wb, window))
        if (rb, wb) != (case['read_bytes'], case['write_bytes']):
            row['bytes_mismatch'] = [rb, wb]
        if pmu:
            row.update(total_B_per_dma_active_cycle=ratio(rb + wb, f.get('ac')),
                       beats_in_flight=ratio(f.get('rw', 0), f.get('oc')),
                       latency_mean=ratio(f.get('rl', 0) + f.get('wl', 0), f.get('rc', 0) + f.get('wc', 0)),
                       read_latency_mean=ratio(f.get('rl', 0), f.get('rc')),
                       write_latency_mean=ratio(f.get('wl', 0), f.get('wc')),
                       backpressure_fraction=ratio(f.get('bp', 0), window),
                       saturated_cycles=f.get('sat'), limit_blocked_cycles=f.get('lim'))
            row['beats_in_flight_mean'] = row['beats_in_flight']
            if 'h' in f:
                row['latency_buckets'] = dict(zip(spec.BUCKETS, f['h']))
        if case['kind'] == 'rt':
            row['round_trip'] = {'pmu_mean': f.get('lat'), 'stream_mean': f.get('rt'), 'stream_sd': f.get('sd'),
                                 'stream_min': f.get('min'), 'stream_p50': f.get('p50'), 'stream_max': f.get('max'),
                                 'samples': case['samples'], 'stride': case['stride']}
        if case['kind'] == 'mess':
            row.update(probe_cycles=f.get('pr'), phase_cycles=f.get('ph'),
                       background_B_per_cycle=ratio(case['background_bytes'], f.get('ph')))
        if latency:
            p = spec.predictions(case, latency)
            row['predicted'] = {m: {k: round(v, 6) for k, v in p[m].items() if k != 'counters'} for m in ('hub', 'link')}
            row['closer'] = closer(row['measured_B_per_cycle'], p['hub']['B_per_cycle'], p['link']['B_per_cycle'])
        rows.append(row)
    return rows


def verdicts(rows, latency):
    by = {r['name']: r for r in rows}
    rate = lambda n: by.get(n, {}).get('measured_B_per_cycle')  # noqa: E731
    pred = lambda n, m: by.get(n, {}).get('predicted', {}).get(m, {}).get('B_per_cycle')  # noqa: E731
    out = {'d3': None, 'd3_detail': {}, 'd2': {}, 'cap': {}, 'd1': {}}
    votes = []
    for d in ('r', 'w'):
        for stride in ('64', '4k'):
            m = ratio(rate(f'd3.{d}.{stride}'), rate(f'd3.{d}.32'))
            hub = ratio(pred(f'd3.{d}.{stride}', 'hub'), pred(f'd3.{d}.32', 'hub'))
            link = ratio(pred(f'd3.{d}.{stride}', 'link'), pred(f'd3.{d}.32', 'link'))
            entry = {'measured_ratio': m, 'hub_ratio': hub, 'link_ratio': link}
            if m and hub and link:
                best = 'hub' if abs(math.log(m / hub)) < abs(math.log(m / link)) else 'link'
                ref = hub if best == 'hub' else link
                entry['closer'] = best
                entry['consistent'] = abs(m / ref - 1) <= CONSISTENT
                votes.append(best if entry['consistent'] else 'neither')
            out['d3_detail'][f'{d}.{stride}/32'] = entry
    if votes:
        out['d3'] = votes[0] if len(set(votes)) == 1 else 'inconclusive (' + ', '.join(votes) + ')'
    d2 = [r for r in rows if r['group'] == 'd2' and r.get('measured_B_per_cycle')]
    spreads = {}
    for d in ('read', 'write', 'mixed'):
        for size in (1024, 4096):
            values = [r['measured_B_per_cycle'] for r in d2 if r['direction'] == d and r['size'] == size]
            if values:
                spreads[f'{d}.{size}'] = max(values) / min(values)
    mixed = {}
    for r in d2:
        if r['direction'] == 'mixed':
            single = by.get(f'd2.r.{spec.SIZE_TAG[r["size"]]}.s{r["slots"]}', {}).get('measured_B_per_cycle')
            mixed[f'{spec.SIZE_TAG[r["size"]]}.s{r["slots"]}'] = ratio(r['measured_B_per_cycle'], single)
    counts = {'hub': 0, 'link': 0, '=': 0}
    for r in d2:
        if r.get('closer'):
            counts[r['closer']] += 1
    out['d2'] = {'slot_spread_at_1k_4k': spreads, 'mixed_over_read': mixed, 'closer_counts': counts}
    over = []
    for r in rows:
        for side in ('read', 'write'):
            v = r.get(f'{side}_B_per_cycle')
            if v is not None and v > spec.LINK_CAP * (1 + CAP_TOLERANCE):
                over.append({'case': r['name'], 'direction': side, 'B_per_cycle': v})
    out['cap'] = {'per_direction_B_per_cycle': spec.LINK_CAP, 'violations': over,
                  'saturated_nonzero': [r['name'] for r in rows if r.get('saturated_cycles')],
                  'limit_blocked_nonzero': [r['name'] for r in rows if r.get('limit_blocked_cycles')]}
    for r in rows:
        if r['group'] != 'd1' or 'round_trip' not in r:
            continue
        entry = dict(r['round_trip'])
        b = r.get('latency_buckets')
        if b:
            entry.update(buckets=b, share_256_1023=ratio(b['256_511'] + b['512_1023'], sum(b.values())))
        out['d1'][r['name']] = entry
    # d3.x.32 and d2.x.32.s<most> run the same stream: their ratio is the run's own repeatability
    out['repeatability'] = {d: ratio(rate(f'd3.{d}.32'), rate(f'd2.{d}.32.s{spec.SLOTS[spec.DIRS[d]][-1]}'))
                            for d in ('r', 'w')}
    out['unloaded_latency'] = latency
    return out


def npu_block(rows, predictions):
    """npu_model's corner predictions beside the measured values (attached to the rows, and printed)."""
    metrics = (('total_B_per_dma_active_cycle', 'rate', 4), ('beats_in_flight_mean', 'inflight', 2),
               ('read_latency_mean', 'rdlat', 0), ('write_latency_mean', 'wrlat', 0))
    configs = [c for c in NPU_CONFIGS if any(k.endswith('/' + c) for k in predictions)]
    lines = []
    for r in rows:
        if r['case'] not in ('read', 'write', 'mixed'):
            continue
        r['npu_model'] = {c: predictions.get(f'{r["case"]}/{c}') for c in configs}
        lines.append(f'{r["name"]} ({r["case"]}, {r["slots"]} outstanding)   ' + '   '.join(
            f'{c}' for c in configs))
        for key, pk, digits in metrics:
            got = r.get(key)
            cells = []
            for c in configs:
                v = (predictions.get(f'{r["case"]}/{c}') or {}).get(pk)
                cells.append('-' if v is None else f'{v:.{digits}f}' + (f' ({100 * (v - got) / got:+.0f}%)' if got else ''))
            lines.append(f'  {key:30} {("-" if got is None else f"{got:.{digits}f}"):>10}  ' + '  '.join(f'{c:>16}' for c in cells))
    return configs, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('uart', type=Path)
    ap.add_argument('--json', type=Path, help='write the machine-readable summary here')
    ap.add_argument('--programs', type=Path, help="the build's gen/programs.json (default: the tl100 case table)")
    ap.add_argument('--latency', type=float, help='unloaded round trip for both directions (default: measured d1)')
    ap.add_argument('--latency-read', type=float)
    ap.add_argument('--latency-write', type=float)
    ap.add_argument('--npu-predictions', type=Path, metavar='JSON',
                    help="npu_model's corner predictions (probe_predictions.json) to print beside the measurements")
    args = ap.parse_args(argv)
    raw = args.uart.read_bytes()
    doc = parse(raw.decode(errors='replace'))
    if args.programs:
        profile = json.loads(args.programs.read_text())['profile']
    else:                    # the TL100 profile whose case count the log's START line gives
        count = (doc['start'] or {}).get('cases')
        profile = next((p for p in ('tl100', 'quick') if len(spec.cases(p)) == count), 'tl100')
    cases = spec.cases(profile)
    if args.programs:
        recorded = [c['name'] for c in json.loads(args.programs.read_text())['cases']]
        if recorded != [c['name'] for c in cases]:
            raise SystemExit(f'{args.programs} lists other cases than probe_spec.cases({profile!r})')
    unknown = [n for n in doc['lines'] if n not in {c['name'] for c in cases}]
    lat_r = args.latency_read or args.latency
    lat_w = args.latency_write or args.latency
    d1r, d1w = doc['lines'].get('d1.r', {}).get('fields', {}), doc['lines'].get('d1.w', {}).get('fields', {})
    source = 'given'
    if lat_r is None and d1r.get('rc'):
        lat_r, source = d1r['rl'] / d1r['rc'], 'measured d1'
    if lat_w is None and d1w.get('wc'):
        lat_w, source = d1w['wl'] / d1w['wc'], 'measured d1'
    latency = {'load': lat_r, 'store': lat_w} if lat_r and lat_w else None
    rows = analyze(doc, cases, latency)
    verdict = verdicts(rows, latency)
    sha = hashlib.sha256(raw).hexdigest()
    fmt = lambda v, w=6, p=3: ('-' if v is None else f'{v:.{p}f}').rjust(w)  # noqa: E731
    print(f'build {doc["start"]["build"] if doc["start"] else "?"}  cases {len(doc["lines"])}/{len(cases)}  '
          f'unloaded latency read {fmt(lat_r, 1, 0)} write {fmt(lat_w, 1, 0)} cycles ({source})  '
          f'link cap {spec.LINK_CAP:.4f} B/cycle per direction')
    print(f'{"case":13} {"dir":5} {"size":>5} {"sl":>2} {"stride":>6} {"bytes":>8}  {"meas":>6} {"hub":>6} '
          f'{"link":>6} {"->":>4}  {"infl":>5} {"lat":>6} {"bp%":>5} {"sat":>4} {"lim":>4} chk')
    for r in rows:
        p = r.get('predicted', {})
        print(f'{r["name"]:13} {r["direction"][:5]:5} {r["size"]:>5} {r["slots"]:>2} {r["stride"]:>6} '
              f'{r["read_bytes"] + r["write_bytes"]:>8}  {fmt(r.get("measured_B_per_cycle"))} '
              f'{fmt(p.get("hub", {}).get("B_per_cycle"))} {fmt(p.get("link", {}).get("B_per_cycle"))} '
              f'{str(r.get("closer") or "-"):>4}  {fmt(r.get("beats_in_flight"), 5, 1)} {fmt(r.get("latency_mean"), 6, 0)} '
              f'{fmt(None if r.get("backpressure_fraction") is None else 100 * r["backpressure_fraction"], 5, 0)} '
              f'{str(r.get("saturated_cycles", "-")):>4} {str(r.get("limit_blocked_cycles", "-")):>4} {r.get("check")}'
              + (f'  pr={r["probe_cycles"]} ph={r["phase_cycles"]}' if r.get('probe_cycles') is not None else ''))
    print(f'd3 verdict: {verdict["d3"]}')
    for k, v in verdict['d3_detail'].items():
        print(f'  {k}: measured {fmt(v["measured_ratio"], 1, 2)}  hub {fmt(v["hub_ratio"], 1, 2)}  '
              f'link {fmt(v["link_ratio"], 1, 2)}  -> {v.get("closer")}{"" if v.get("consistent", True) else " (neither within 25 %)"}')
    print(f'd2: closer counts {verdict["d2"]["closer_counts"]}; slot spread at 1-4 KiB '
          + ', '.join(f'{k} {v:.2f}' for k, v in verdict['d2']['slot_spread_at_1k_4k'].items()))
    print('repeatability (d3.r.32 / d2.r.32.s8 and d3.w.32 / d2.w.32.s7, same streams): '
          + ', '.join(f'{k} {fmt(v, 1, 3)}' for k, v in verdict['repeatability'].items()))
    print(f'cap: {len(verdict["cap"]["violations"])} points above {spec.LINK_CAP:.4f} B/cycle; saturated nonzero '
          f'{verdict["cap"]["saturated_nonzero"] or "none"}; limit-blocked nonzero {verdict["cap"]["limit_blocked_nonzero"] or "none"}')
    for n, v in verdict['d1'].items():
        print(f'{n:8} round trip: PMU mean {fmt(v["pmu_mean"], 1, 1)} cycles; stream mean {fmt(v["stream_mean"], 1, 1)} '
              f'sd {fmt(v["stream_sd"], 1, 1)} min {v["stream_min"]} p50 {v["stream_p50"]} max {v["stream_max"]} '
              f'({v["samples"]} transfers, stride {v["stride"]} B)'
              + (f'; buckets {list(v["buckets"].values())}, share 256-1023 {fmt(v["share_256_1023"], 1, 2)}'
                 if v.get('buckets') else ''))
    if unknown:
        print(f'lines for unknown cases: {unknown}', file=sys.stderr)
    if args.npu_predictions:
        configs, lines = npu_block(rows, json.loads(args.npu_predictions.read_text()))
        print(f'npu_model TL100 predictions ({args.npu_predictions}; B__cal calibrated hub, A__cal calibrated link-only):')
        print('\n'.join(lines))
    mess_points = [{k: r.get(k) for k in ('name', 'program', 'rd', 'bg', 'size', 'probe', 'probe_cycles', 'phase_cycles',
                                          'background_bytes', 'background_B_per_cycle', 'check')}
                   for r in rows if r['group'] == 'ms']
    complete = bool(doc['complete'] and doc['complete']['status'] == 'PASS' and doc['atlas_complete'])
    if args.json:
        by = {r['name']: r for r in rows}
        receipt = f'{args.uart} (sha256 {sha})'
        measurements = []
        for name, quantity, what in (('d2.r.4k.s8', 'dram.sustained_bytes_per_cycle', 'read'),
                                     ('d2.w.4k.s7', 'dram.sustained_write_bytes_per_cycle', 'write'),
                                     ('d2.m.4k.s7', 'dram.sustained_mixed_bytes_per_cycle', 'mixed')):
            r = by.get(name, {})
            if r.get('check') == 'PASS' and r.get('measured_B_per_cycle'):
                measurements.append({
                    'id': f'dma_probe_{what}', 'quantity': quantity, 'value': round(r['measured_B_per_cycle'], 6),
                    'unit': 'B/cycle', 'status': 'measured',
                    'description': f'DMA probe {what} stream: 4 KiB commands, {r["slots"]} outstanding, streamed alone',
                    'formula': f'(dma.read.bytes_completed + dma.write.bytes_completed) / window cycles = '
                               f'{r["read_bytes"] + r["write_bytes"]} / {r["window_cycles"]}',
                    'conditions': f'mean {r["beats_in_flight"]:.2f} beats in flight; mean latency '
                                  f'{r["latency_mean"]:.0f} cycles; request backpressure '
                                  f'{100 * r["backpressure_fraction"]:.0f}% of the window' if r.get('beats_in_flight') else '',
                    'receipt': receipt})
        summary = {'schema': 'atlascc.dma_probe.summary', 'uart': str(args.uart), 'uart_sha256': sha,
                   'build': doc['start'], 'complete': complete, 'stopped_at': doc['stopped_at'],
                   'end': doc['complete'], 'profile': profile, 'unloaded_latency': latency,
                   'unloaded_latency_source': source if latency else None, 'verdict': verdict,
                   'link_cap_B_per_cycle': spec.LINK_CAP, 'measurements': measurements, 'cases': rows,
                   'mismatch_lines': doc['details'], 'mess_points': mess_points,
                   'npu_predictions': str(args.npu_predictions) if args.npu_predictions else None,
                   'evidence': 'whatever produced UARTLOG (FireSim F2 for a TL100 run)'}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=1) + '\n')
    if not doc['lines']:
        print('no DP case lines found', file=sys.stderr)
        return 1
    return 0 if complete and all(r.get('check') == 'PASS' for r in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
