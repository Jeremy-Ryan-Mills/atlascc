"""Run logs from any machine: what a log holds, where it came from, and which metrics it can support.

atlascc never launches a run: it reads what the run printed, on any FireSim manager, a board or an RTL simulator.
The log contract (one line each; every other line is ignored; TAG is ATLAS unless --tag says otherwise):

    <TAG> STATUS <rc> CYCLES <C>         the window: C cycles of the host rdcycle span; rc is the guest status
    <TAG> PMU <name> <value>             one tile PMU counter (all of tile_pmu_platform.h: 228 on TL100)
    <TAG> HASH <name> <role> <sha256>    an output hash
    <ANY> TRACE REGION <n> CYCLE <c>     region n starts at cycle c (any tag: TL100, ATLAS, ...)
    <ANY> TRACE <STAGE> CYCLE <c>        a harness stage, such as BOUND or PROGRAM_RETURNED
    <TAG> COMPLETE                       the guest finished

Parsing is `pmu.parse_uart` and `pmu.load`. This module adds the files of a run (`files`: a log, a receipt, a
FireSim results directory or an artifact run directory), where the log came from (`detect`), the check of that
source against the platform (`check_platform`), and the verdict (`check`). Headline metrics need a STATUS 0
window; the units table needs the platform's full PMU readout with its identities holding; trace windows need
region markers closed by a later marker or PROGRAM_RETURNED.

Sources (run.json `source`), detected from the log or given with --source:

    firesim-fpga     FireSim on an FPGA: `AFI ID for Slot N: agfi-...`, or a FireSim-f1/-f2 driver command line. The
                     AGFI and hardware config (log, HW_CFG_SUMMARY or receipt) must match the platform's bitstream.
    firesim-metasim  FireSim metasimulation: the FireSim driver's lines (`FireSim fingerprint`, `Commencing
                     simulation`) and no AFI. Same target RTL as the bitstream, FASED included: platform tl100.
    rtl-sim          chipyard RTL simulation: VCS (`Chronologic VCS simulator`), Verilator (`%Warning: System has
                     stack size`, `TestDriver.v:<n>: Verilog $finish`) or Xcelium (`xmsim`, `Xcelium`): tl100-rtl.
    board            silicon on the bring-up board. Its log has no banner, so the source must be given.
    npu-model        npu_model statistics (schema atlas.perf.npu_model).
"""

import hashlib
import json
import re
from pathlib import Path

from . import platform as plat
from . import pmu

SCHEMA = 'atlas.perf.log'
SOURCES = ('firesim-fpga', 'firesim-metasim', 'rtl-sim', 'board', 'npu-model')
SIMULATORS = ('vcs', 'verilator', 'xcelium')
DEFAULT_PLATFORM_KIND = {'firesim-metasim': 'fpga-sim', 'rtl-sim': 'rtl-sim', 'board': 'silicon', 'npu-model': 'model'}

_AFI = re.compile(r'AFI ID for Slot\s+(\d+):\s*(agfi-[0-9a-f]+)')
_FPGA_DRIVER = re.compile(r'\./(\S*-f[12])\s+\+permissive')
_DRIVER_LINES = ('FireSim fingerprint', 'Commencing simulation', 'entered simulation flow execution')
_METASIM_VERILATOR = re.compile(r'\./V\w+\s+\+permissive')
_VCS = re.compile(r'Chronologic VCS simulator')
_XCELIUM = re.compile(r'\bxmsim\b|\bXcelium\b')
_VERILATOR = re.compile(r'^%Warning: System has stack size|TestDriver\.v:\d+: Verilog \$finish', re.M)
_HARNESS = re.compile(r'chipyard\.harness\.TestHarness\.(\w+)')
_PROG = re.compile(r'\+prog0=(\S+)')
_STARTED = re.compile(r'^Script started on (\d{4}-\d{2}-\d{2})', re.M)
_SHA256 = re.compile(r'^[0-9a-f]{64}$')




def _line(text, m):
    """The whole line a match is on, stripped (evidence for `detect`)."""
    start = text.rfind('\n', 0, m.start()) + 1
    end = text.find('\n', m.end())
    return text[start:end if end >= 0 else len(text)].strip()[:160]


def detect(text):
    """Where a UART log came from: {source, simulator, evidence: [lines], agfi, elf_name, harness_config, date}.
    `source` is None when no banner identifies it (a board log has none)."""
    out = {'source': None, 'simulator': None, 'evidence': [], 'agfi': None, 'elf_name': None, 'harness_config': None,
           'date': None}
    if m := _PROG.search(text):
        out['elf_name'] = m.group(1)
    if m := _STARTED.search(text):
        out['date'] = m.group(1)
    if m := _HARNESS.search(text):
        out['harness_config'] = m.group(1)
    afi, fpga = _AFI.search(text), _FPGA_DRIVER.search(text)
    sims = [(name, m) for name, m in (('vcs', _VCS.search(text)), ('xcelium', _XCELIUM.search(text)),
                                      ('verilator', _VERILATOR.search(text) or _METASIM_VERILATOR.search(text))) if m]
    if sims:
        out['simulator'] = sims[0][0]
    if afi or fpga:
        out['source'] = 'firesim-fpga'
        out['agfi'] = afi.group(2) if afi else None
        out['evidence'] = ([_line(text, afi)] if afi else []) + ([f'FireSim driver ./{fpga.group(1)}'] if fpga else [])
        out['simulator'] = None
        return out
    driver = [s for s in _DRIVER_LINES if s in text]
    if driver:
        out['source'] = 'firesim-metasim'
        out['evidence'] = [f'FireSim driver lines ({", ".join(driver)}) and no AFI'] + [_line(text, m) for _, m in sims[:1]]
        return out
    if sims:
        out['source'] = 'rtl-sim'
        out['evidence'] = [_line(text, sims[0][1])]
    return out


def hw_cfg_summary(path):
    """FireSim's HW_CFG_SUMMARY: {hw_config, agfi, deploy_quintuplet, target_config}."""
    fields = {}
    for line in Path(path).read_text(errors='replace').splitlines():
        key, sep, value = line.partition(':')
        if sep:
            fields[key.strip()] = value.strip()
    quintuplet = fields.get('DeployQuintuplet')
    parts = quintuplet.split('-', 4) if quintuplet and quintuplet != 'None' else []
    return {'hw_config': fields.get('RuntimeHWConfig'), 'agfi': fields.get('AGFI') if fields.get('AGFI') != 'None' else None,
            'deploy_quintuplet': quintuplet, 'target_config': parts[3] if len(parts) == 5 else None}


def _one(folder, names, pattern, stem=None):
    """The single file of a kind in a run directory: one of `names`, else the one matching `pattern` (the one
    sharing `stem` when there are several)."""
    for name in names:
        if (folder / name).is_file():
            return folder / name
    found = sorted(p for p in folder.glob(pattern) if p.is_file())
    if stem and len(found) > 1:
        found = [p for p in found if p.name.startswith(stem + '.')] or found
    if len(found) > 1:
        raise ValueError(f'{folder}: several {pattern} files ({", ".join(p.name for p in found[:4])}); pass one of them')
    return found[0] if found else None


def is_run_dir(path):
    """True for a directory that holds one run: a FireSim results directory or an artifact run directory."""
    path = Path(path)
    return path.is_dir() and (any((path / n).is_file() for n in ('uart.log', 'uartlog', 'receipt.json', 'stats.json'))
                              or any(path.glob('*.uartlog')))


def files(path):
    """The files of one run at PATH: a UART log, a run receipt, npu_model stats or a measurement JSON; a FireSim
    results directory (`uartlog` or `*.uartlog`, `HW_CFG_SUMMARY` or `*.HW_CFG_SUMMARY`, optionally a receipt and
    `*.elf.sha256`); or an artifact run directory (uart.log, receipt.json or stats.json, run.json). A `NAME.uartlog`
    file brings the NAME.HW_CFG_SUMMARY, NAME.receipt.json and NAME.elf.sha256 beside it.
    Returns {measure, uart, receipt, stats, hw_cfg, elf_sha256, run_json}: paths or None; `measure` is what
    `pmu.load` reads (the UART log when there is one: it is the raw evidence)."""
    path = Path(path)
    out = dict.fromkeys(('measure', 'uart', 'receipt', 'stats', 'hw_cfg', 'elf_sha256', 'run_json'))
    if path.is_dir():
        out['uart'] = _one(path, ('uart.log', 'uartlog'), '*.uartlog')
        stem = out['uart'].name.removesuffix('.uartlog') if out['uart'] else None
        out['receipt'] = _one(path, ('receipt.json',), '*.receipt.json', stem)
        out['stats'] = _one(path, ('stats.json',), '*.stats.json', stem)
        out['hw_cfg'] = _one(path, ('HW_CFG_SUMMARY',), '*HW_CFG_SUMMARY', stem)
        out['elf_sha256'] = _one(path, ('elf.sha256',), '*.elf.sha256', stem)
        out['run_json'] = path / 'run.json' if (path / 'run.json').is_file() else None
        out['measure'] = out['uart'] or out['receipt'] or out['stats']
        if out['measure'] is None:
            raise ValueError(f'{path}: no run here (expected a uartlog or *.uartlog, uart.log, receipt.json or stats.json)')
        return out
    if not path.is_file():
        raise ValueError(f'{path}: no such file or directory')
    if path.suffix == '.json':
        data = json.loads(path.read_text())
        if data.get('schema') == 'atlas.perf.npu_model':
            out['stats'] = path
        elif 'guest_cycles' in data and 'pmu' in data:
            out['receipt'] = path
        elif data.get('schema') != pmu.SCHEMA:
            raise ValueError(f'{path}: not a run (expected a UART log, a run receipt, npu_model stats or a measurement)')
    else:
        out['uart'] = path
        if path.name.endswith('.uartlog'):
            # a job's log in a FireSim results directory: its HW_CFG_SUMMARY, receipt and ELF hash share its stem
            stem = path.name.removesuffix('.uartlog')
            for key, suffix in (('hw_cfg', '.HW_CFG_SUMMARY'), ('receipt', '.receipt.json'), ('elf_sha256', '.elf.sha256')):
                sibling = path.parent / (stem + suffix)
                out[key] = sibling if sibling.is_file() else None
    out['measure'] = path
    return out


def platform_for(source, hardware=None):
    """The platform a run of `source` belongs to by default: the one whose bitstream has the run's AGFI (or target
    config) for FireSim, else the first platform of the source's kind; None when no platform fits."""
    hardware = hardware or {}
    loaded = [plat.load(name) for name in plat.names()]
    if source in ('firesim-fpga', 'firesim-metasim'):
        for key in ('agfi', 'target_config'):
            if hardware.get(key):
                match = [p['id'] for p in loaded if (p.get('bitstream') or {}).get(key) == hardware[key]]
                return match[0] if match else None
        fpga = [p['id'] for p in loaded if p.get('bitstream')]
        return fpga[0] if fpga else None
    kind = DEFAULT_PLATFORM_KIND.get(source)
    match = [p['id'] for p in loaded if p.get('kind') == kind]
    return match[0] if match else None


def check_platform(source, platform, hardware=None):
    """(problems, warnings, notes) for a run of `source` on `platform` (a plat.load dict). `hardware` holds what
    the run recorded: agfi, hw_config, target_config."""
    hardware = hardware or {}
    bit = platform.get('bitstream') or {}
    pid, kind = platform['id'], platform.get('kind')
    problems, warnings, notes = [], [], []
    if source in ('firesim-fpga', 'firesim-metasim'):
        keys = (('agfi', 'AGFI'), ('hw_config', 'hw_config'), ('target_config', 'target config'))
        if source == 'firesim-metasim':
            keys = keys[2:]                       # metasim runs the target RTL, not a bitstream
        if not bit:
            fits = platform_for(source, hardware)
            problems.append(f'a {source} run belongs to a FireSim platform; {pid} has no bitstream'
                            + (f' (use --platform {fits})' if fits else ''))
        for key, label in keys:
            got, want = hardware.get(key), bit.get(key)
            if got and want and got != want:
                problems.append(f'{label} {got} in the run, {want} in platform {pid}\'s bitstream: the run is not on {pid}')
            elif got and want:
                notes.append(f'{label} {got} matches {pid}')
        if source == 'firesim-fpga' and bit and not hardware.get('agfi'):
            warnings.append(f'the run records no AGFI to check against {pid}\'s bitstream ({bit.get("agfi")})')
        if source == 'firesim-metasim' and bit:
            notes.append(f'metasim: the same target RTL as {pid}\'s bitstream ({bit.get("target_config")}), FASED '
                         f'included, cycle for cycle')
    elif source == 'rtl-sim':
        if kind != 'rtl-sim':
            rtl = [n for n in plat.names() if n != pid and plat.load(n).get('kind') == 'rtl-sim']
            why = (f'{pid}\'s DRAM side is FASED behind the bring-up host, a chipyard RTL simulation uses its harness '
                   f'memory model' if kind == 'fpga-sim' else f'{pid} is a {kind} platform')
            warnings.append(f'rtl-sim run on {pid}: {why}; DRAM-side numbers are not {pid}\'s'
                            + (f' (use --platform {rtl[0]})' if rtl else ''))
    elif source == 'board':
        if kind != 'silicon':
            warnings.append(f'board run on {pid}, a {kind} platform (board runs: --platform '
                            f'{platform_for("board") or "board"})')
    elif source == 'npu-model':
        if kind != 'model':
            problems.append(f'npu_model statistics on {pid}, a {kind} platform (use --platform '
                            f'{platform_for("npu-model") or "npu-model"})')
    return problems, warnings, notes


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _expected_elf(elf):
    if elf is None:
        return None
    if isinstance(elf, str) and _SHA256.match(elf):
        return elf
    return _sha256(elf)


def check(path, platform=None, source=None, simulator=None, elf=None, tag='ATLAS'):
    """Validate one run against the log contract and its platform. Returns a report (schema atlas.perf.log):
    files, source (detected or given, and how), platform and hardware checks, status and window, PMU counters
    found and missing, hashes, trace markers and windows, the ELF it ran, `verdict` {headline, units, trace,
    why} and `problems` (any problem, or no headline, makes the run unusable: `usable` false)."""
    f = files(path)
    declared = json.loads(f['run_json'].read_text()) if f['run_json'] else {}
    problems, warnings, notes = [], [], []
    text = f['uart'].read_text(errors='replace') if f['uart'] else ''
    found = detect(text) if f['uart'] else {'source': None, 'simulator': None, 'evidence': [], 'agfi': None,
                                             'elf_name': None, 'harness_config': None, 'date': None}
    hardware = {'agfi': found['agfi'], 'hw_config': None, 'target_config': None}
    receipt = json.loads(f['receipt'].read_text()) if f['receipt'] else None
    if receipt is not None:
        rh = receipt.get('hardware') or {}
        for key in ('agfi', 'hw_config'):
            if rh.get(key) and hardware.get(key) and rh[key] != hardware[key]:
                problems.append(f'{key}: the receipt says {rh[key]}, the UART log {hardware[key]}')
            hardware[key] = hardware.get(key) or rh.get(key)
        if found['source'] is None and rh.get('agfi'):
            found.update(source='firesim-fpga', evidence=[f'receipt hardware block: agfi {rh["agfi"]}'])
    if f['hw_cfg']:
        summary = hw_cfg_summary(f['hw_cfg'])
        for key in ('agfi', 'hw_config', 'target_config'):
            if summary.get(key) and hardware.get(key) and summary[key] != hardware[key]:
                problems.append(f'{key}: {f["hw_cfg"].name} says {summary[key]}, the log {hardware[key]}')
            hardware[key] = hardware.get(key) or summary.get(key)
        if found['source'] is None and summary.get('agfi'):
            found.update(source='firesim-fpga', evidence=[f'{f["hw_cfg"].name}: AGFI {summary["agfi"]}'])
    if f['stats'] and found['source'] is None:
        found.update(source='npu-model', evidence=['npu_model statistics (schema atlas.perf.npu_model)'])
    for key, declared_key in (('agfi', 'bitstream'), ('hw_config', 'hw_config')):
        if declared.get(declared_key) and hardware.get(key) and declared[declared_key] != hardware[key]:
            problems.append(f'run.json {declared_key} {declared[declared_key]}, the run recorded {hardware[key]}')
        hardware[key] = hardware.get(key) or declared.get(declared_key)

    given = source or declared.get('source')
    if given is not None and given not in SOURCES:
        raise ValueError(f'source must be one of {", ".join(SOURCES)}, not {given!r}')
    if given and found['source'] and given != found['source']:
        problems.append(f'the log looks like {found["source"]} ({"; ".join(found["evidence"])}), but {given} was given')
    src = given or found['source']
    how = ('given' + (f' and detected: {"; ".join(found["evidence"])}' if found['source'] == given else '')) if given \
        else ('detected: ' + '; '.join(found['evidence']) if src else None)
    sim = simulator or declared.get('simulator') or found['simulator']
    if src is None:
        warnings.append('source not detected (a board log has no banner): pass --source '
                        + '|'.join(s for s in SOURCES if s != 'npu-model'))

    pid = platform or declared.get('platform') or (platform_for(src, hardware) if src else None) or 'tl100'
    p = plat.load(pid)
    if src:
        a, b_, c = check_platform(src, p, hardware)
        problems, warnings, notes = problems + a, warnings + b_, notes + c
    if found['harness_config'] and (p.get('simulation') or {}).get('reference_config'):
        notes.append(f'harness {found["harness_config"]}; {pid} is {p["simulation"]["reference_config"]}')

    # The measurement, parsed by pmu.
    if f['uart']:
        parsed = pmu.parse_uart(text, tag)
        m = {'status': parsed['status'], 'cycles': parsed['cycles'], 'counters': parsed['counters'],
             'hashes': parsed['hashes'], 'regions': parsed['regions'], 'stages': parsed['stages'],
             'complete': parsed['complete'], 'statuses': parsed['statuses'], 'trace_tags': parsed['trace_tags']}
    else:
        loaded = pmu.load(f['measure'], pid)
        m = {'status': loaded.get('status'), 'cycles': loaded.get('cycles'), 'counters': loaded.get('counters') or {},
             'hashes': loaded.get('hashes') or [], 'regions': loaded.get('regions') or [],
             'stages': loaded.get('stages') or {}, 'complete': loaded.get('complete'),
             'statuses': [], 'trace_tags': []}
    if receipt is not None and f['uart'] and receipt.get('uart_sha256'):
        if receipt['uart_sha256'] != _sha256(f['uart']):
            problems.append(f'the receipt\'s uart_sha256 is not the sha256 of {f["uart"].name}')
        else:
            notes.append(f'the receipt was made from {f["uart"].name} (uart_sha256 matches)')
    if receipt is not None and f['uart'] and receipt.get('guest_cycles') not in (None, m['cycles']):
        problems.append(f'the receipt\'s guest_cycles {receipt["guest_cycles"]:,} differ from the log\'s {m["cycles"]}')
    if declared and 'exit_status' in declared and isinstance(m['status'], int) and declared['exit_status'] != m['status']:
        problems.append(f'run.json exit_status {declared["exit_status"]}, the log says STATUS {m["status"]}')
    if len(m['statuses']) > 1:
        warnings.append(f'{len(m["statuses"])} {tag} STATUS lines: the measurement is the last one '
                        f'({m["statuses"][-1]["cycles"]:,} cycles); split the log to use another window')

    # PMU readout against the generated header (an RTL source).
    expected = plat.value(p, 'pmu.count', None)
    names = [e['name'] for e in pmu.events()]
    counters = m['counters']
    missing = [n for n in names if n not in counters] if expected else []
    unknown = [n for n in counters if n not in names]
    identities = pmu.check_counters(counters) if expected and not missing and not unknown else []

    windows = pmu.region_windows(m['regions'], m['stages'].get('PROGRAM_RETURNED'))
    # a UART log must show STATUS 0 and a receipt PASS; npu_model stats and normalized measurements carry no status
    status_ok = m['status'] in (0, 'PASS') or (m['status'] is None and not f['uart'] and not f['receipt'])
    why = []
    headline = m['cycles'] is not None and status_ok
    if m['cycles'] is None:
        why.append(f'no window: no "{tag} STATUS <rc> CYCLES <C>" line')
    elif not status_ok:
        why.append(f'guest status {m["status"]}: not a successful run')
    units = bool(expected) and len(counters) == expected and not missing and not unknown and not identities
    if not expected:
        why.append(f'no units table: {pid} has no tile PMU')
    elif not units:
        why.append(f'no units table: {len(counters)} of {expected} PMU counters'
                   + (f', identities fail: {identities[0]}' if identities else ''))
    if not windows:
        why.append('no trace windows: ' + ('no TRACE REGION markers' if not m['regions'] else
                                           'region markers without a closing PROGRAM_RETURNED'))

    elf_sha = (receipt or {}).get('elf_sha256') or declared.get('elf_sha256')
    if f['elf_sha256'] and not elf_sha:
        elf_sha = f['elf_sha256'].read_text().split()[0]
    want = _expected_elf(elf)
    elf_report = {'name': found['elf_name'], 'sha256': elf_sha, 'expected': want,
                  'match': None if not (want and elf_sha) else want == elf_sha}
    if elf_report['match'] is False:
        problems.append(f'the run\'s ELF is {elf_sha[:12]}..., not the expected {want[:12]}...')

    report = {
        'schema': SCHEMA, 'path': str(path), 'files': {k: str(v) if v else None for k, v in f.items()},
        'source': {'id': src, 'simulator': sim, 'how': how, 'evidence': found['evidence'],
                   'harness_config': found['harness_config']},
        'platform': pid, 'hardware': hardware, 'date': found['date'] or declared.get('date'),
        'status': m['status'], 'cycles': m['cycles'], 'complete': m['complete'], 'statuses': m['statuses'],
        'pmu': {'found': len(counters), 'expected': expected, 'missing': missing, 'unknown': unknown,
                'identities': identities},
        'hashes': len(m['hashes']),
        'trace': {'regions': len(m['regions']), 'stages': m['stages'], 'windows': len(windows),
                  'tags': m['trace_tags']},
        'elf': elf_report,
        'verdict': {'headline': headline, 'units': units, 'trace': bool(windows), 'why': why},
        'problems': problems, 'warnings': warnings, 'notes': notes,
    }
    report['usable'] = headline and not problems
    return report


def text(report):
    """The report as plain text, one topic per line."""
    r = report
    fs = r['files']
    what = ', '.join(Path(fs[k]).name for k in ('uart', 'receipt', 'stats', 'hw_cfg', 'elf_sha256', 'run_json') if fs[k])
    s = r['source']
    lines = [f'log        {r["path"]} ({what})']
    if s['id']:
        sim = f' ({s["simulator"]})' if s['simulator'] else ''
        lines.append(f'source     {s["id"]}{sim}: {s["how"]}' + (f'; harness {s["harness_config"]}' if s['harness_config'] else ''))
    else:
        lines.append('source     not detected')
    hw = ', '.join(f'{k} {v}' for k, v in r['hardware'].items() if v)
    lines.append(f'platform   {r["platform"]}' + (f'; {hw}' if hw else ''))
    for note in r['notes']:
        lines.append(f'           {note}')
    if r['cycles'] is not None:
        lines.append(f'status     {"none" if r["status"] is None else r["status"]}, window {r["cycles"]:,} cycles'
                     + (', COMPLETE' if r['complete'] else '')
                     + (f' ({len(r["statuses"])} STATUS lines)' if len(r['statuses']) > 1 else ''))
    else:
        lines.append('status     none (no STATUS line)')
    p = r['pmu']
    if p['expected']:
        lines.append(f'pmu        {p["found"]} of {p["expected"]} counters'
                     + (f'; missing {len(p["missing"])}: {", ".join(p["missing"][:5])}' if p['missing'] and p['found'] else '')
                     + (f'; unknown {len(p["unknown"])}: {", ".join(p["unknown"][:5])}' if p['unknown'] else '')
                     + ('; identities hold' if p['found'] == p['expected'] and not p['identities'] and not p['missing'] else '')
                     + (f'; identities fail: {"; ".join(p["identities"][:2])}' if p['identities'] else ''))
    else:
        lines.append(f'pmu        {p["found"]} counters (no tile PMU on {r["platform"]})')
    lines.append(f'hashes     {r["hashes"]} output hashes')
    t = r['trace']
    lines.append(f'trace      {t["regions"]} REGION markers' + (f' ({", ".join(t["tags"])})' if t['tags'] else '')
                 + (f', stages {", ".join(t["stages"])}' if t['stages'] else '') + f': {t["windows"]} windows')
    e = r['elf']
    if e['name'] or e['sha256'] or e['expected']:
        state = {True: 'matches the expected ELF', False: 'is NOT the expected ELF',
                 None: 'no expected ELF to compare (pass --elf)' if e['sha256'] else
                 'the run records no ELF sha256 (a receipt, *.elf.sha256 or run.json has it)'}[e['match']]
        lines.append(f'elf        ' + ', '.join(x for x in (e['name'], e['sha256'] and f'sha256 {e["sha256"][:16]}...') if x)
                     + f': {state}')
    v = r['verdict']
    usable = [name for name, ok in (('headline metrics', v['headline']), ('units table', v['units']),
                                    ('trace windows', v['trace'])) if ok]
    lines.append('verdict    ' + (f'usable for {", ".join(usable)}' if r['usable'] else 'NOT usable'))
    lines += [f'           {why}' for why in v['why'] if not why.startswith('no trace') or v['headline']]
    lines += [f'warning    {w}' for w in r['warnings']]
    lines += [f'problem    {x}' for x in r['problems']]
    return '\n'.join(lines)


def measurement(path, platform, tag='ATLAS'):
    """`pmu.load` of a run at PATH (a file, a FireSim results directory or an artifact run directory), after
    checking its source against `platform`. Raises ValueError when they do not fit (another bitstream); returns
    (measurement, report), where report['warnings'] lists what to show (an RTL-sim run on tl100)."""
    report = check(path, platform=platform, tag=tag)
    if report['problems']:
        raise ValueError(f'{path}: ' + '; '.join(report['problems']))
    report['warnings'] = [w for w in report['warnings'] if not w.startswith('source not detected')]
    return pmu.load(report['files']['measure'], platform), report
