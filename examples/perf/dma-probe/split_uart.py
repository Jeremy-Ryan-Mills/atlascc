#!/usr/bin/env python3
"""Split a DMA-probe UART log into one log per case and summarize the bandwidth of each.

    python3 split_uart.py UARTLOG [--out DIR]

`atlascc perf utilization --measure` reads one window per log (one `ATLAS STATUS` line and one counter set),
so the three cases need separate logs. Each case block runs from `DMA PROBE BEGIN <region> <case>` to
`DMA PROBE END <region> <case>` and is written to DIR/<case>.uart (DIR defaults to UARTLOG's directory).

By default the guest prints every dma.* and core.* counter and every nonzero counter, and reports how many
zero counters it left out (`DMA PROBE PMU ... omitted_zero=N`). When exactly N names of the image's
228-counter list (tile_pmu_platform.h, an atlascc RTL source) are missing from a block, the per-case log gets
`ATLAS PMU <name> 0` for each of them, so atlascc's PMU identity checks see the full set. Otherwise the
block is written as printed and the summary says the counter set is partial.

Writes DIR/summary.json and prints one row per case. Parsing uses atlascc.perf.pmu itself.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from atlascc.perf import pmu  # noqa: E402

BEGIN = re.compile(r'^DMA PROBE BEGIN (\d+) (\w+)\b(.*)$')
END = re.compile(r'^DMA PROBE END (\d+) (\w+)\s*$')
OMITTED = re.compile(r'^DMA PROBE PMU region=(\d+) printed=(\d+) omitted_zero=(\d+)\s*$')
CHECK = re.compile(r'^DMA PROBE CHECK (\d+) (\w+) (PASS|FAIL)\b(.*)$')


def ratio(a, b):
    return a / b if b else None


def summarize(name, region, parsed, check):
    c, n = parsed['counters'], parsed['cycles']
    rd, wr = c.get('dma.read.bytes_completed'), c.get('dma.write.bytes_completed')
    row = {'case': name, 'region': region, 'status': parsed['status'], 'cycles': n, 'check': check,
           'read_bytes': rd, 'write_bytes': wr, 'counters': len(c)}
    if rd is None or wr is None or not n:
        return row
    active, outstanding = c.get('dma.active_cycles'), c.get('dma.outstanding_cycles')
    row.update({
        'read_B_per_cycle': ratio(rd, n), 'write_B_per_cycle': ratio(wr, n), 'total_B_per_cycle': ratio(rd + wr, n),
        'total_B_per_dma_active_cycle': ratio(rd + wr, active),
        'read_latency_mean': ratio(c.get('dma.read.latency_cycles_sum', 0), c.get('dma.read.transactions_completed')),
        'write_latency_mean': ratio(c.get('dma.write.latency_cycles_sum', 0), c.get('dma.write.transactions_completed')),
        'beats_in_flight_mean': ratio(c.get('dma.response_wait_beat_cycles', 0), outstanding),
        'saturated_fraction': ratio(c.get('dma.saturated_cycles', 0), n),
        'request_backpressure_fraction': ratio(c.get('dma.request_backpressure_cycles', 0), n),
        'pmu_window_cycles': c.get('imem.observation_cycles'),
    })
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('uart', type=Path)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    out = args.out or args.uart.parent
    out.mkdir(parents=True, exist_ok=True)
    lines = [line.strip() for line in args.uart.read_text(errors='replace').splitlines()]
    names = [e['name'] for e in pmu.events()]
    complete = 'ATLAS COMPLETE' in lines
    rows, block, current = [], None, None
    for line in lines:
        if m := BEGIN.match(line):
            block, current = [line], (int(m.group(1)), m.group(2))
            continue
        if block is None:
            continue
        block.append(line)
        if (m := END.match(line)) and (int(m.group(1)), m.group(2)) == current:
            region, name = current
            text = '\n'.join(block)
            parsed = pmu.parse_uart(text)
            check = next((m.group(3) for m in map(CHECK.match, block) if m), None)
            omitted = next((int(m.group(3)) for m in map(OMITTED.match, block) if m), 0)
            missing = [n for n in names if n not in parsed['counters']]
            restored = 0
            if parsed['counters'] and omitted and len(missing) == omitted:
                text += f'\nDMA PROBE PMU RESTORED {omitted} counters the guest reported as zero\n'
                text += '\n'.join(f'ATLAS PMU {n} 0' for n in missing)
                parsed = pmu.parse_uart(text)
                restored = omitted
            if complete:
                text += '\nATLAS COMPLETE'
            (out / f'{name}.uart').write_text(text + '\n')
            row = summarize(name, region, parsed, check)
            row.update(restored_zero=restored, full_counter_set=len(parsed['counters']) == len(names),
                       log=str(out / f'{name}.uart'))
            if row['full_counter_set']:
                row['pmu_check'] = pmu.check_counters(parsed['counters'])
            rows.append(row)
            block = current = None
    doc = {'schema': 'atlascc.dma_probe.summary', 'uart': str(args.uart), 'complete': complete, 'cases': rows,
           'evidence': 'whatever produced UARTLOG (FireSim F2 for a TL100 run)'}
    (out / 'summary.json').write_text(json.dumps(doc, indent=1) + '\n')
    fmt = lambda v: '-' if v is None else f'{v:.6f}'
    print(f'{"case":6} {"check":5} {"cycles":>12} {"read B":>10} {"write B":>10} {"rd B/c":>9} {"wr B/c":>9} '
          f'{"tot B/c":>9} {"B/active":>9} {"rd lat":>8} {"inflight":>8}')
    for r in rows:
        print(f'{r["case"]:6} {str(r["check"]):5} {r["cycles"] or 0:>12} {r["read_bytes"] or 0:>10} '
              f'{r["write_bytes"] or 0:>10} {fmt(r.get("read_B_per_cycle")):>9} {fmt(r.get("write_B_per_cycle")):>9} '
              f'{fmt(r.get("total_B_per_cycle")):>9} {fmt(r.get("total_B_per_dma_active_cycle")):>9} '
              f'{fmt(r.get("read_latency_mean")):>8} {fmt(r.get("beats_in_flight_mean")):>8}')
    if not rows:
        print('no DMA PROBE case blocks found', file=sys.stderr)
        return 1
    return 0 if complete and all(r['check'] == 'PASS' for r in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
