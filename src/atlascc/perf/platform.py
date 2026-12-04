"""Atlas platform definitions: load facts from their sources, derive peaks and roofs.

A platform file (`platforms/<id>.json`, schema `atlas.platform`) holds facts. Each fact has a value, a unit, a
status and a source. A fact read from a file also carries an extraction rule (`rtl`) over one file: the RTL the
bitstream was built from, or a file of another pinned repository (the compiler's VMEM window in atlas-mlir, the
npu_model DRAM curve). `load()` reads that file, parses the value with the rule and uses it. The value written in the
platform file is only the expected value: a difference is an error, and neither side wins silently.

`platforms/rtl-sources.json` (schema `atlas.rtl.sources`) names every such file: its repository, commit, path and
sha256, and its member of the image owner's build archive, which holds the files at no public commit. A file is read
from the first of:

1. a checkout given with `--rtl-root REPO=PATH` (`configure(roots=...)`): the file at its path in the repository;
2. the cache `platforms --fetch` fills ($ATLASCC_CACHE, default ~/.cache/atlascc/rtl), one file per sha256;
3. the build archive (`--rtl-archive PATH` or $ATLASCC_RTL_ARCHIVE), read in place, nested tarballs included.

Every copy must match the manifest's sha256. When no source has a file, `load()` fails, unless recorded values are
allowed (`--use-recorded` or ATLASCC_USE_RECORDED=1): each fact taken that way gets status
`recorded (source not read)`, and every quantity built on it carries that status.

Status values, from strongest to weakest: `rtl` (read from the RTL), `derived` (read from the RTL by inspection;
with a `check` formula over other facts it is computed from them at load time, and the written value is checked;
without one (`informational`) it keeps its written value), `software` (a compiler or runtime policy), `model` (from
the npu_model cycle model, not yet confirmed in RTL), `measured` (from a receipt), `unconfirmed` (no value we can
stand behind). Facts without an extraction rule or a check keep their written values. Every peak, ceiling and ridge
point is computed here, in `derived()`, from the loaded facts; nothing else in atlascc hard-codes a hardware number.
"""

import functools
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import urllib.request
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PLATFORM_DIR = PACKAGE / 'platforms'
SOURCES_FILE = PLATFORM_DIR / 'rtl-sources.json'
SCHEMA = 'atlas.platform'
SOURCES_SCHEMA = 'atlas.rtl.sources'
RECORDED = 'recorded (source not read)'
FILE_STATUSES = ('rtl', 'derived', 'software', 'model', 'measured', 'unconfirmed')
STATUS_ORDER = ('rtl', 'derived', 'software', 'model', 'measured', RECORDED, 'unconfirmed')
NOT_CHECKED = ('run atlascc perf platforms --fetch (files at public commits) or pass --rtl-archive TAR (files only '
               'in the build archive)')

_options = {'roots': {}, 'archive': None, 'use_recorded': None, 'sources': None}
_recorded_used = set()


class PlatformError(ValueError):
    """A platform cannot be loaded: a fact differs from its source, a copy differs from the manifest, or a source is
    not available and recorded values were not allowed."""


class SourceUnavailable(PlatformError):
    """An RTL source no checkout, cache or archive has. `raised` counts them (tests skip on it)."""
    raised = 0

    def __init__(self, *args):
        SourceUnavailable.raised += 1
        super().__init__(*args)


def configure(roots=None, archive=None, use_recorded=None, sources=None):
    """Set where RTL sources are read from for every later `load()`: roots {repo: checkout}, the build archive, whether
    recorded values may stand in for unavailable sources, and (tests) another sources manifest."""
    _options.update(roots=dict(roots or {}), archive=archive, use_recorded=use_recorded, sources=sources)


def recorded_used():
    """'platform:fact' of every fact loaded from its recorded value in this process (for the CLI warning)."""
    return sorted(_recorded_used)


def names():
    """Ids of the platforms shipped with atlascc."""
    return sorted(path.stem for path in PLATFORM_DIR.glob('*.json') if path != SOURCES_FILE)


def _read(name_or_path):
    path = Path(name_or_path)
    if not path.suffix:
        path = PLATFORM_DIR / f'{name_or_path}.json'
    if not path.is_file() or path == SOURCES_FILE:
        raise ValueError(f'unknown platform {name_or_path!r}; known: {", ".join(names())}')
    data = json.loads(path.read_text())
    if data.get('schema') != SCHEMA:
        raise ValueError(f'{path}: schema is {data.get("schema")!r}, expected {SCHEMA!r}')
    return path, data


def _written(name_or_path):
    """The platform as written, inheritance resolved: `inherits` names a parent whose facts are copied first; `facts`
    then override and `drop` removes facts that do not apply."""
    path, data = _read(name_or_path)
    sources = [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]
    facts = {}
    measurements = []
    if data.get('inherits'):
        parent = _written(data['inherits'])
        facts.update(parent['facts'])
        sources = parent['sources'] + sources
    facts.update(json.loads(json.dumps(data.get('facts', {}))))
    for key in data.get('drop', []):
        facts.pop(key, None)
    measurements.extend(data.get('measurements', []))
    platform = {key: value for key, value in data.items() if key not in ('facts', 'drop', 'measurements')}
    platform.update(facts=facts, measurements=measurements, sources=sources)
    return platform


# RTL sources -----------------------------------------------------------------------------------------------------------

def sources_manifest(path=None):
    """The RTL sources manifest (schema atlas.rtl.sources)."""
    path = Path(path or _options['sources'] or SOURCES_FILE)
    data = json.loads(path.read_text())
    if data.get('schema') != SOURCES_SCHEMA:
        raise ValueError(f'{path}: schema is {data.get("schema")!r}, expected {SOURCES_SCHEMA!r}')
    return data


def cache_dir():
    return Path(os.environ.get('ATLASCC_CACHE') or Path.home() / '.cache' / 'atlascc' / 'rtl')


def archive_path():
    return _options['archive'] or os.environ.get('ATLASCC_RTL_ARCHIVE') or None


def _use_recorded(flag=None):
    if flag is None:
        flag = _options['use_recorded']
    return bool(flag) if flag is not None else os.environ.get('ATLASCC_USE_RECORDED', '') not in ('', '0')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@functools.lru_cache(maxsize=256)
def _file_bytes(path, mtime_ns, size):
    return Path(path).read_bytes()


def _bytes(path):
    stat = Path(path).stat()
    return _file_bytes(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=256)
def _member_bytes(archive, mtime_ns, member):
    """One member of a tar archive, read in place; `member` is a tuple naming a member inside each nested tarball."""
    with tarfile.open(archive) as tar:
        data = tar.extractfile(member[0]).read()
    for name in member[1:]:
        with tarfile.open(fileobj=io.BytesIO(data)) as inner:
            data = inner.extractfile(name).read()
    return data


def archive_member(archive, member):
    """The bytes of `member` (a list: the path in the archive, then the path in each nested tarball)."""
    try:
        return _member_bytes(str(archive), Path(archive).stat().st_mtime_ns, tuple(member))
    except (KeyError, tarfile.TarError) as error:
        raise OSError(f'{archive}: no member {"!".join(member)} ({error})') from error


def _head(checkout):
    try:
        return subprocess.run(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=10).stdout.strip() or 'an unknown commit'
    except (OSError, subprocess.SubprocessError):
        return 'an unknown commit'


def _short(digest):
    return (digest or '?')[:12]


def describe(entry):
    """Where a manifest file comes from, in words: REPO@REF:PATH, or the archive member when it is unpublished."""
    if entry.get('published'):
        return f'{entry["repo"]}@{_short(entry["ref"])}:{entry["path_in_repo"]}'
    member = '!'.join(entry.get('archive_member') or ['?'])
    return f'unpublished, in the build archive at {member}'


def resolve(entry, roots=None, archive=None):
    """Find one manifest file. Returns {from, where, text, problem}: `from` is checkout, cache or archive (None when
    no source has it), `text` its content, `problem` a difference that must fail (a copy whose sha256 is not the
    manifest's). An unpublished file whose checkout copy differs falls through to the other sources."""
    roots = _options['roots'] if roots is None else roots
    archive = archive_path() if archive is None else archive
    want = entry['sha256']

    def found(origin, where, data):
        return {'from': origin, 'where': where, 'text': data.decode(), 'problem': None}

    def problem(text):
        return {'from': None, 'where': None, 'text': None, 'problem': text}

    checkout = roots.get(entry.get('repo')) if entry.get('repo') else None
    if checkout and entry.get('path_in_repo'):
        path = Path(checkout) / entry['path_in_repo']
        ref = f'manifest ref {_short(entry.get("ref"))}' if entry.get('published') else 'unpublished'
        if path.is_file():
            data = _bytes(path)
            if _sha(data) == want:
                return found('checkout', str(path), data)
            if entry.get('published'):
                return problem(f'checkout differs: {checkout} is at {_short(_head(checkout))} ({ref}); '
                               f'{entry["path_in_repo"]} sha256 {_short(_sha(data))}, expected {_short(want)}')
        elif entry.get('published'):
            return problem(f'checkout differs: {checkout} has no {entry["path_in_repo"]} ({ref})')
    path = cache_dir() / want
    if path.is_file():
        data = _bytes(path)
        if _sha(data) != want:
            return problem(f'cache copy {path} has sha256 {_short(_sha(data))}, expected {_short(want)}')
        return found('cache', str(path), data)
    if archive and entry.get('archive_member'):
        try:
            data = archive_member(archive, entry['archive_member'])
        except OSError as error:
            return problem(str(error))
        if _sha(data) != want:
            return problem(f'archive member {"!".join(entry["archive_member"])} has sha256 {_short(_sha(data))}, '
                           f'expected {_short(want)} (another archive than {sources_manifest()["archive"]["name"]}?)')
        return found('archive', f'{Path(archive).name}!{"!".join(entry["archive_member"])}', data)
    return {'from': None, 'where': None, 'text': None, 'problem': None}


def source_text(file_id):
    """The content of one manifest file (for example the PMU header), from the first source that has it."""
    entry = next((e for e in sources_manifest()['files'] if e['id'] == file_id), None)
    if entry is None:
        raise ValueError(f'{file_id} is not in {SOURCES_FILE.name}')
    got = resolve(entry)
    if got['problem']:
        raise PlatformError(f'{file_id}: {got["problem"]}')
    if got['text'] is None:
        raise SourceUnavailable(f'{file_id} ({describe(entry)}) is not available: {_hint([entry])}')
    return got['text']


def _hint(entries):
    """What to do to make these manifest files available."""
    public = [e for e in entries if e.get('published')]
    private = [e for e in entries if not e.get('published')]
    archive = f'pass --rtl-archive TAR ({sources_manifest()["archive"]["name"]}, the image owner\'s build archive)'
    if public and private:
        return f'run atlascc perf platforms --fetch (files at public commits) and {archive} for ' + \
            ', '.join(e['id'] for e in private)
    return 'run atlascc perf platforms --fetch' if public else archive


def fetch(archive=None, cache=None, network=True, opener=None):
    """Fill the cache with every manifest file: from the build archive when given, else from its public commit.
    Returns [(id, outcome)]; an outcome is `cached`, `fetched from URL`, `copied from ARCHIVE`, `archive only` (an
    unpublished file and no archive given) or `failed: ...`."""
    manifest = sources_manifest()
    cache = Path(cache or cache_dir())
    archive = archive or archive_path()
    opener = opener or (lambda url: urllib.request.urlopen(url, timeout=60).read())
    out = []
    for entry in manifest['files']:
        target = cache / entry['sha256']
        if target.is_file() and _sha(target.read_bytes()) == entry['sha256']:
            out.append((entry['id'], 'cached'))
            continue
        data, how, errors = None, None, []
        if archive and entry.get('archive_member'):
            try:
                data, how = archive_member(archive, entry['archive_member']), f'copied from {Path(archive).name}'
            except OSError as error:
                errors.append(str(error))
        if data is None and entry.get('published') and not network:
            errors.append('--offline: not fetched from its public commit')
        if data is None and entry.get('published') and network:
            url = manifest['fetch'].format(**entry)
            try:
                data, how = opener(url), f'fetched from {url}'
            except OSError as error:
                errors.append(f'{url}: {error}')
        if data is not None and _sha(data) != entry['sha256']:
            errors.append(f'{how.split(" ", 2)[-1]}: sha256 {_short(_sha(data))}, expected {_short(entry["sha256"])}')
            data = None
        if data is None:
            out.append((entry['id'], 'failed: ' + '; '.join(errors) if errors else 'archive only'))
            continue
        cache.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix('.partial')
        partial.write_bytes(data)
        partial.replace(target)
        out.append((entry['id'], how))
    return out


# Loading ---------------------------------------------------------------------------------------------------------------

def _parse(text, spec):
    kind = spec.get('parse', 'int')
    if kind == 'hex':
        number = int(text.replace('_', ''), 16)
    elif kind == 'int':
        number = int(text)
    elif kind == 'float':
        number = float(text)
    elif kind == 'str':
        return text
    else:
        raise ValueError(f'unknown parse kind {kind!r}')
    number = number * spec.get('scale', 1)
    return int(number) if float(number).is_integer() else number


def extract(spec, text):
    """Parse one fact out of a source file's text with its extraction rule."""
    if spec.get('count'):
        return len(re.findall(spec['regex'], text))
    match = re.search(spec['regex'], text)
    if match is None:
        raise ValueError(f'{spec["file"]}: pattern {spec["regex"]!r} not found')
    return _parse(match.group(1), spec)


_FACT = re.compile(r'[a-z_][a-z_0-9]*(?:\.[a-z_0-9]+)+')


def check_value(platform, expression):
    """Evaluate a derived fact's check: arithmetic over other facts' values (named by their dotted keys)."""
    try:
        text = _FACT.sub(lambda m: repr(platform['facts'][m.group(0)]['value']), expression)
        return eval(text, {'__builtins__': {}}, {})   # noqa: S307 (numbers and operators only)
    except (KeyError, NameError, SyntaxError, TypeError, ZeroDivisionError):
        return None


def _differs(found, written):
    if isinstance(found, (int, float)) and isinstance(written, (int, float)):
        return abs(found - written) > 1e-9 * max(1, abs(found))
    return found != written


def read(name_or_path, roots=None, archive=None):
    """Read a platform from its sources without failing. Returns (platform, problems).

    Every fact with an extraction rule takes its value from its source file, and its `read_from` records the file,
    where it was read (checkout, cache or archive), its sha256 and its repository and commit; the written value moves
    to `recorded`.
    A fact whose source is not available keeps its written value, gets status `recorded (source not read)` and a
    `read_from` with `from: None`. Derived facts with a check are then computed from the loaded values. `problems`
    lists every difference (fact against source, copy against manifest) and malformed fact."""
    platform = _written(name_or_path)
    files = {entry['id']: entry for entry in sources_manifest()['files']}
    facts, problems, resolved = platform['facts'], [], {}
    for key, fact in sorted(facts.items()):
        if fact.get('status') not in FILE_STATUSES:
            problems.append(f'{key}: unknown status {fact.get("status")!r}')
        spec = fact.get('rtl')
        if fact.get('status') == 'rtl' and spec is None:
            problems.append(f'{key}: status rtl without an extraction rule')
        if fact.get('status') == 'derived' and not fact.get('check') and not fact.get('informational'):
            problems.append(f'{key}: derived fact without a check formula')
        if spec is None:
            continue
        entry = files.get(spec['file'])
        if entry is None:
            problems.append(f'{key}: {spec["file"]} is not in {SOURCES_FILE.name}')
            continue
        if spec['file'] not in resolved:
            resolved[spec['file']] = resolve(entry, roots, archive)
        got = resolved[spec['file']]
        fact['recorded'] = fact.get('value')
        fact['read_from'] = {'file': spec['file'], 'from': got['from'], 'where': got['where'],
                             'sha256': entry['sha256'],
                             'repo': entry.get('repo'), 'ref': entry.get('ref'), 'published': entry.get('published')}
        if got['problem']:
            problems.append(f'{key}: {got["problem"]}')
        if got['text'] is None:
            fact['status'] = RECORDED
            fact['read_from']['reason'] = got['problem'] or f'not checked: {NOT_CHECKED}'
            continue
        try:
            found = extract(spec, got['text'])
        except ValueError as error:
            problems.append(f'{key}: {error}')
            continue
        fact['value'] = found
        if _differs(found, fact['recorded']):
            problems.append(f'{key}: platform says {fact["recorded"]!r}, source says {found!r} '
                            f'({spec["file"]}, {got["from"]})')
    for name, got in sorted(resolved.items()):
        if got['text'] is not None:
            platform['sources'].append({'path': name, 'sha256': files[name]['sha256'], 'from': got['from'],
                                        'repo': files[name].get('repo'), 'ref': files[name].get('ref')})
    pending = {key for key, fact in facts.items() if fact.get('check')}
    while pending:
        ready = [key for key in sorted(pending) if not set(_FACT.findall(facts[key]['check'])) & pending]
        for key in ready or sorted(pending):       # a cycle: evaluate the rest and let the check report it
            fact = facts[key]
            pending.discard(key)
            expected = check_value(platform, fact['check'])
            fact['recorded'] = fact.get('value')
            if expected is None or _differs(expected, fact['value']):
                problems.append(f'{key}: platform says {fact["value"]!r}, its check {fact["check"]!r} gives '
                                f'{expected!r}')
            if expected is not None:
                fact['value'] = expected
            inputs = [facts.get(k, {}).get('status') for k in _FACT.findall(fact['check'])]
            if RECORDED in inputs:
                fact['status'] = RECORDED
    return platform, problems


def load(name_or_path, use_recorded=None, roots=None, archive=None):
    """The platform with every fact read from its source and every checked derived fact computed from those.

    Raises PlatformError when a fact differs from its source or a copy from the manifest, and when a source is not
    available, unless recorded values are allowed (`use_recorded`, `configure(use_recorded=True)` or
    ATLASCC_USE_RECORDED=1). `platform['recorded']` lists the facts that kept their written values that way."""
    platform, problems = read(name_or_path, roots, archive)
    if problems:
        raise PlatformError(f'platform {platform["id"]}: ' + '; '.join(problems))
    missing = {}
    for key, fact in sorted(platform['facts'].items()):
        if fact.get('read_from') and fact['read_from']['from'] is None:
            missing.setdefault(fact['rtl']['file'], []).append(key)
    platform['recorded'] = sorted(k for k, f in platform['facts'].items() if f.get('status') == RECORDED)
    if missing and not _use_recorded(use_recorded):
        files = {e['id']: e for e in sources_manifest()['files']}
        names, count = sorted(missing), sum(map(len, missing.values()))
        raise SourceUnavailable(
            f'platform {platform["id"]}: {count} fact{"s are" if count > 1 else " is"} read from files not available '
            f'here ({", ".join(names[:2])}{f" and {len(names) - 2} more" if len(names) > 2 else ""}): '
            f'{_hint([files[n] for n in names])}, or pass --use-recorded (ATLASCC_USE_RECORDED=1) to use the '
            f'recorded values')
    _recorded_used.update(f'{platform["id"]}:{key}' for key in platform['recorded'])
    return platform


def value(platform, key, default=KeyError):
    """The value of fact `key`, or `default` when the fact is absent or has no confirmed value."""
    fact = platform['facts'].get(key)
    if fact is None or fact.get('value') is None:
        if default is KeyError:
            raise KeyError(f'platform {platform["id"]}: fact {key} is not available')
        return default
    return fact['value']


def _weakest(statuses):
    return max(statuses, key=STATUS_ORDER.index) if statuses else 'derived'


def _entry(platform, formula, unit, inputs, compute, describe):
    missing = [key for key in inputs if value(platform, key, None) is None]
    statuses = [platform['facts'][key].get('status', 'unconfirmed') for key in inputs if key in platform['facts']]
    status = _weakest(['derived' if s == 'rtl' else s for s in statuses])
    if missing:
        return {'value': None, 'unit': unit, 'formula': formula, 'inputs': inputs, 'status': 'unavailable',
                'reason': 'needs ' + ', '.join(missing), 'description': describe}
    return {'value': compute(*(value(platform, key) for key in inputs)), 'unit': unit, 'formula': formula,
            'inputs': inputs, 'status': status, 'description': describe}


def derived(platform):
    """Every peak, ceiling and ridge the methodology uses, computed from the platform's facts.

    Returns {name: {value, unit, formula, inputs, status, description}}. A value is None (status
    `unavailable`, with a reason) when an input fact is missing or unconfirmed."""
    d = {}

    def add(name, formula, unit, inputs, compute, describe):
        # A quantity whose inputs are not facts of this platform at all does not apply to it (for example the
        # npu_model DRAM curve on TL100); an input that is present but unconfirmed makes it unavailable.
        if all(key in platform['facts'] for key in inputs):
            d[name] = _entry(platform, formula, unit, inputs, compute, describe)

    add('mxu.tile_macs', 'mxu.accum_rows * mxu.rows * mxu.cols', 'MAC',
        ['mxu.accum_rows', 'mxu.rows', 'mxu.cols'], lambda m, k, n: m * k * n,
        'MACs in one 32x32x32 FP8 tile matmul (M = accumulator rows, K = array rows, N = array columns)')
    add('mxu.peak_macs_per_cycle_each', 'mxu.accum_rows * mxu.rows * mxu.cols / mxu.tile_cycles', 'MAC/cycle',
        ['mxu.accum_rows', 'mxu.rows', 'mxu.cols', 'mxu.tile_cycles'], lambda m, k, n, t: m * k * n / t,
        'Dense FP8 peak of one MXU (one tile matmul per tile_cycles, back to back)')
    add('mxu.peak_macs_per_cycle', 'mxu.count * peak_macs_per_cycle_each', 'MAC/cycle',
        ['mxu.count', 'mxu.accum_rows', 'mxu.rows', 'mxu.cols', 'mxu.tile_cycles'],
        lambda c, m, k, n, t: c * m * k * n / t, 'Dense FP8 peak of both MXUs: the utilization denominator P')
    add('mxu.peak_flops_per_cycle', '2 * mxu.peak_macs_per_cycle', 'FLOP/cycle',
        ['mxu.count', 'mxu.accum_rows', 'mxu.rows', 'mxu.cols', 'mxu.tile_cycles'],
        lambda c, m, k, n, t: 2 * c * m * k * n / t, 'Dense FP8 peak of both MXUs in FLOP (1 MAC = 2 FLOP)')
    add('mxu.peak_flops_per_s', 'mxu.peak_flops_per_cycle * clock.core_hz', 'FLOP/s',
        ['mxu.count', 'mxu.accum_rows', 'mxu.rows', 'mxu.cols', 'mxu.tile_cycles', 'clock.core_hz'],
        lambda c, m, k, n, t, f: 2 * c * m * k * n / t * f, 'Dense FP8 peak of both MXUs per second')
    add('vpu.tile_elements', 'mreg.rows * mreg.row_bytes', 'element',
        ['mreg.rows', 'mreg.row_bytes'], lambda r, b: r * b,
        'BF16 elements in one VPU operand: a register pair, 2 x rows x (row_bytes / 2)')
    add('vpu.peak_ops_per_cycle', 'vpu.issue_slots * vpu.tile_elements / vpu.tile_op_cycles', 'op/cycle',
        ['vpu.issue_slots', 'mreg.rows', 'mreg.row_bytes', 'vpu.tile_op_cycles'],
        lambda s, r, b, t: s * r * b / t, 'VPU peak for one-slot (unary, transcendental) BF16 ops, both slots busy')
    add('vpu.peak_binary_ops_per_cycle', 'vpu.tile_elements / vpu.tile_op_cycles', 'op/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'vpu.tile_op_cycles'], lambda r, b, t: r * b / t,
        'VPU peak for two-input ops, which hold both slots')
    add('vpu.peak_reduction_ops_per_cycle', 'vpu.tile_elements / vpu.row_maxmin_cycles', 'op/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'vpu.row_maxmin_cycles'], lambda r, b, t: r * b / t,
        'VPU peak for reductions: the fastest, a row max or min of a register pair (33 cycles, both slots). A row sum '
        'takes 38 and a column reduction 129 in one slot, so this keeps T_vpu a lower bound and per-busy ratios at '
        'most 1')
    add('vpu.row_sum_ops_per_cycle', 'vpu.tile_elements / vpu.row_reduction_cycles', 'op/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'vpu.row_reduction_cycles'], lambda r, b, t: r * b / t,
        'VPU rate of row sums (38 cycles per register pair, both slots)')
    add('vpu.col_reduction_ops_per_cycle', 'vpu.issue_slots * vpu.tile_elements / vpu.col_reduction_cycles', 'op/cycle',
        ['vpu.issue_slots', 'mreg.rows', 'mreg.row_bytes',
         'vpu.col_reduction_cycles'], lambda s, r, b, t: s * r * b / t,
        'VPU rate of column reductions, both slots busy with different ones (129 cycles each, one slot)')
    add('mxu.mxu0_single_accumulator_fraction', 'mxu.tile_cycles / mxu.sa_same_accumulator_stride', 'ratio',
        ['mxu.tile_cycles', 'mxu.sa_same_accumulator_stride'], lambda t, s: t / s,
        'Fraction of the MXU0 peak one accumulator chain reaches (a K loop with M <= 32); alternating accumulators '
        'reach 1')
    add('lsu.vload_bytes_per_cycle', 'mreg.rows * mreg.row_bytes / lsu.vload_cycles', 'B/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'lsu.vload_cycles'], lambda r, b, t: r * b / t,
        'VMEM to MREG bandwidth of the VLOAD path')
    add('lsu.vstore_bytes_per_cycle', 'mreg.rows * mreg.row_bytes / lsu.vstore_cycles', 'B/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'lsu.vstore_cycles'], lambda r, b, t: r * b / t,
        'MREG to VMEM bandwidth of the VSTORE path')
    add('vmem.lsu_bytes_per_cycle', 'lsu.vload_bytes_per_cycle + lsu.vstore_bytes_per_cycle', 'B/cycle',
        ['mreg.rows', 'mreg.row_bytes', 'lsu.vload_cycles', 'lsu.vstore_cycles'],
        lambda r, b, tl, ts: r * b / tl + r * b / ts, 'On-chip VMEM roof seen by compute (both LSU paths)')
    add('vmem.line_bytes', 'vmem.line_bits / 8', 'B', ['vmem.line_bits'], lambda w: w // 8,
        'Bytes of one VMEM line: what one LSU row transfer or one bank access moves')
    add('vmem.port_bytes_per_cycle', 'vmem.banks * vmem.line_bits / 8', 'B/cycle',
        ['vmem.banks', 'vmem.line_bits'], lambda n, w: n * w // 8,
        'Raw VMEM SRAM port bandwidth: one 1RW line per bank per cycle')
    add('dma.issue_bytes_per_cycle', 'dma.beat_bytes', 'B/cycle', ['dma.beat_bytes'], lambda b: b,
        'DMA issue limit: at most one 32 B beat per cycle')
    add('serial_tl.core_cycles_per_link_cycle', 'clock.core_hz / clock.serial_tl_hz', 'cycle',
        ['clock.core_hz', 'clock.serial_tl_hz'], lambda fc, fl: fc / fl,
        'Core cycles per serial-link cycle (link.ratio in the link model)')
    add('serial_tl.header_link_cycles', 'serial_tl.flits_per_beat * serial_tl.phits_per_flit', 'link cycle',
        ['serial_tl.flits_per_beat', 'serial_tl.phits_per_flit'], lambda f, p: f * p,
        'Link cycles of a header-only message: a read request (Get) or a write acknowledgement (link.hdr)')
    add('serial_tl.message_link_cycles', '(1 + dma.beat_bytes / serial_tl.beat_bytes) * serial_tl.header_link_cycles',
        'link cycle', ['dma.beat_bytes', 'serial_tl.beat_bytes', 'serial_tl.flits_per_beat',
                       'serial_tl.phits_per_flit'],
        lambda b, tb, f, p: (1 + b // tb) * f * p,
        'Link cycles of a 32 B data message: header plus 4 beats of 8 B (link.msg)')
    add('serial_tl.balanced_bytes_per_cycle',
        '2 * dma.beat_bytes / (core_cycles_per_link_cycle * (message_link_cycles + header_link_cycles))', 'B/cycle',
        ['dma.beat_bytes', 'serial_tl.beat_bytes', 'serial_tl.flits_per_beat', 'serial_tl.phits_per_flit',
         'clock.core_hz', 'clock.serial_tl_hz'],
        lambda b, tb, f, p, fc, fl: 2 * b / (fc / fl * ((1 + b // tb) * f * p + f * p)),
        'Atlas DMA payload rate of an even read and write mix: each direction carries one data message and one '
        'header per pair of transactions (optimistic: the DMA issues in order, so reads and writes overlap only at '
        'command tails)')
    add('dram.link_raw_bytes_per_cycle', 'serial_tl.phit_bits / 8 * clock.serial_tl_hz / clock.core_hz', 'B/cycle',
        ['serial_tl.phit_bits', 'clock.serial_tl_hz', 'clock.core_hz'], lambda w, fl, fc: w / 8 * fl / fc,
        'Raw serial-TL bit rate per direction, per core cycle (no protocol overhead)')
    add('dram.link_raw_total_bytes_per_cycle', '2 * dram.link_raw_bytes_per_cycle', 'B/cycle',
        ['serial_tl.phit_bits', 'clock.serial_tl_hz', 'clock.core_hz'], lambda w, fl, fc: 2 * w / 8 * fl / fc,
        'Read plus write bytes per core cycle with both link directions at their raw rate: the raw link\'s upper '
        'bound on total traffic')
    for direction in ('read', 'write'):
        add(f'dram.link_{direction}_bytes_per_cycle',
            f'dram.link_raw_bytes_per_cycle * serial_tl.{direction}_efficiency', 'B/cycle',
            ['serial_tl.phit_bits', 'clock.serial_tl_hz', 'clock.core_hz', f'serial_tl.{direction}_efficiency'],
            lambda w, fl, fc, e: w / 8 * fl / fc * e,
            f'Serial-TL payload ceiling for a pure {direction} stream (TileLink-over-serial framing included)')
        add(f'dram.model_{direction}_bytes_per_cycle', f'dram.{direction}_bytes_per_cycle', 'B/cycle',
            [f'dram.{direction}_bytes_per_cycle'], lambda b: b, f'Modelled DRAM {direction} bandwidth')
    add('dram.model_max_bytes_per_cycle', 'max(dram.read_bytes_per_cycle, dram.write_bytes_per_cycle)', 'B/cycle',
        ['dram.read_bytes_per_cycle', 'dram.write_bytes_per_cycle'], max,
        'npu_model\'s shared DRAM channel: total traffic cannot exceed its faster direction\'s rate')
    for m in platform['measurements']:
        if m.get('quantity', '').startswith('dram.') and m.get('value') is not None:
            d[f'measured.{m["id"]}'] = {'value': m['value'], 'unit': m['unit'], 'formula': m.get('formula', 'measured'),
                                         'inputs': [], 'status': 'measured', 'description': m.get('description', ''),
                                         'receipt': m.get('receipt'), 'role': measurement_role(m),
                                         **{k: m[k] for k in ('read', 'write', 'mixed') if k in m}}
    return d


def measurement_role(m):
    """`roof` for a sustained-bandwidth measurement (a streaming probe with a receipt becomes B_sustained), `reference`
    for an observed rate: a workload's achieved bandwidth is a lower bound on the sustained one, never a roof."""
    return 'roof' if m.get('quantity') == 'dram.sustained_bytes_per_cycle' else 'reference'


def roofs(platform):
    """DRAM roofs for a roofline whose x axis counts read plus write bytes: [{name, label, bytes_per_cycle, status,
    kind, basis, bounds}]. Each bound roof is the largest total rate of the metrics roof it stands for (`bounds`, a
    `metrics._roofs` name), so it caps every bound computed with that roof whatever the read/write mix. `kind` is `dram`
    or `reference` (an observed rate: a lower bound on the sustained bandwidth, drawn for comparison but never used as
    a bound). On-chip roofs are not DRAM roofs and are not listed. Roofs with no value (unconfirmed clocks, unmeasured
    bandwidth) are omitted; callers list them separately via `missing_roofs()`."""
    d = derived(platform)
    one_way = (d.get('dram.link_read_bytes_per_cycle') or {}).get('value')
    one = f'{one_way:.3g}' if one_way else 'less'
    table = [
        ('serial_tl.balanced_bytes_per_cycle', 'serial-TL framed', 'link_framed',
         f'upper bound on read + write bytes at a balanced mix; a one-way stream is capped at {one}. Not reachable by '
         'Atlas\'s in-order DMA through the coherence hub', f'upper bound, not reachable: balanced, {one} one-way'),
        ('dram.model_max_bytes_per_cycle', 'npu_model DRAM curve', 'dram_model',
         'the faster direction of its shared channel', 'faster direction'),
        ('dram.link_raw_total_bytes_per_cycle', 'serial-TL raw', 'link_raw',
         'both directions at the raw bit rate, no framing; not reachable by Atlas\'s in-order DMA through the coherence '
         'hub', 'upper bound, not reachable: both directions, no framing'),
    ]
    out = []
    for name, label, bounds, basis, short in table:
        entry = d.get(name)
        if entry and entry['value'] is not None:
            out.append({'name': name, 'label': label, 'bytes_per_cycle': entry['value'], 'status': entry['status'],
                        'kind': 'dram', 'basis': basis, 'short': short, 'bounds': bounds})
    for name, entry in d.items():
        if name.startswith('measured.') and entry['value'] is not None:
            roof = entry.get('role') == 'roof'
            streams = ', '.join(f'{entry[k]:.3g} {k}' for k in ('read', 'write', 'mixed') if k in entry)
            out.append({'name': name, 'label': entry.get('description') or name, 'bytes_per_cycle': entry['value'],
                        'status': 'measured', 'kind': 'dram' if roof else 'reference',
                        'basis': (f'measured sustained DMA streams ({streams}); reads and writes take turns, so no mix '
                                  'exceeds the faster stream' if streams else 'measured streaming rate') if roof else
                        'an observed rate: a lower bound on the sustained bandwidth, not a bound',
                        'short': streams if roof and streams else None,
                        'bounds': 'sustained' if roof else None})
    return out


def missing_roofs(platform):
    d = derived(platform)
    return {name: entry['reason'] for name, entry in d.items()
            if name.startswith('dram.link') and entry['value'] is None}


def _fmt(number):
    if isinstance(number, float):
        return f'{number:,.6g}'
    if isinstance(number, int):
        return f'{number:,}'
    return '—' if number is None else str(number)


def markdown(platform):
    """A Markdown card listing every fact with its source and every derived quantity with its formula."""
    lines = [f'## {platform["name"]} (`{platform["id"]}`)', '', platform.get('summary', ''), '']
    for section in ('bitstream', 'simulation', 'model', 'silicon'):
        if platform.get(section):
            lines += [f'**{section.capitalize()}**', '', '| Field | Value |', '| --- | --- |']
            lines += [f'| {k} | `{v}` |' for k, v in platform[section].items()]
            lines.append('')
    lines += ['**Facts**', '', '| Fact | Value | Unit | Status | Source |', '| --- | ---: | --- | --- | --- |']
    for key, fact in sorted(platform['facts'].items()):
        shown = _fmt(fact.get('value'))
        if fact.get('candidates'):
            shown += ' (candidates: ' + ', '.join(_fmt(c['value']) for c in fact['candidates']) + ')'
        lines.append(f'| `{key}` | {shown} | {fact["unit"]} | {fact["status"]} | {fact.get("source", "")} |')
    lines += ['', '**Derived**', '', '| Quantity | Value | Unit | Status | Formula |',
              '| --- | ---: | --- | --- | --- |']
    d = derived(platform)
    for name, entry in d.items():
        shown = _fmt(entry['value']) if entry['value'] is not None else f'unavailable ({entry["reason"]})'
        lines.append(f'| `{name}` | {shown} | {entry["unit"]} | {entry["status"]} | `{entry["formula"]}` |')
    other = [m for m in platform['measurements'] if f'measured.{m["id"]}' not in d]
    if other:
        lines += ['', '**Other measurements**', '', '| Measurement | Value | Unit | Status | Formula |',
                  '| --- | --- | --- | --- | --- |']
        for m in other:
            parts = [] if m.get('value') is None else [_fmt(m['value'])]
            for k in ('read', 'write', 'mixed'):
                x = m.get(k)
                if isinstance(x, dict):   # one level (key: value) or two (key: {key: value}, shown as key [values])
                    parts.append(f'{k} ' + ', '.join(
                        f'{key} [' + ' '.join(f'{_fmt(v)}' for v in value.values()) + ']' if isinstance(value, dict)
                        else f'{key}: {_fmt(value)}' for key, value in x.items()))
                elif x is not None:
                    parts.append(f'{k} {_fmt(x)}')
            lines.append(f'| `{m["quantity"]}` ({m["id"]}) | {"; ".join(parts)} | {m["unit"]} | {m["status"]} | '
                         f'`{m.get("formula", "")}` |')
    if platform.get('counters'):
        lines += ['', f'**Counters:** {platform["counters"]}']
    if platform.get('notes'):
        lines += [''] + [f'- {note}' for note in platform['notes']]
    lines.append('')
    return '\n'.join(lines)
