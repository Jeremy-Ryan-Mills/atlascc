"""Atlas artifacts: manifests kept in this repository, files fetched by sha256, used by name (`@NAME`).

    artifacts/<name>/artifact.json        the manifest (schema atlas.perf.artifact): what the artifact is, how it was
                                          built, and every file it uses as {path, bytes, sha256, locations}
    artifacts/<name>/runs/<id>/run.json   what ran each run (schema atlas.perf.run)

The repository holds only these. The files (compiled programs, ELFs, UART logs, receipts) were written by other tools
and are not copied here. They are read from the artifact store, $ATLASCC_ARTIFACT_STORE (default
~/.cache/atlascc/artifacts), laid out as <store>/<name>/<path>, or from the manifest entry's `locations`: a path
relative to $MERLIN_ROOT (default: the merlin checkout beside this one), an absolute path, an https:// URL (fetched
with curl) or an s3:// URL (listed, never fetched). A file is used only when its size and sha256 match the manifest.

`@NAME` (or `artifact:NAME`) resolves to the artifact's input of the kind a command wants (`resolve`): `binary` its
compiled program, `measure` the measurement of its latest run (uart.log, else receipt.json, else stats.json), `run`
that run's directory, `elf` its ELF, `work` its graph. `@NAME/runs/<id>` names one run. Resolution returns a path in
the store (`materialize`): a file missing there is copied in from the first location that holds it, and a file found
nowhere raises `Unavailable`. The manifests' root is `artifacts/` of this repository, or $ATLASCC_ARTIFACTS.
"""

import datetime
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import platform as plat
from . import runlog

SCHEMA = 'atlas.perf.artifact'
RUN_SCHEMA = 'atlas.perf.run'
KINDS = ('kernel', 'layer', 'model', 'probe')
REPO = Path(__file__).resolve().parents[3]
MANIFEST = 'artifact.json'
RUN_JSON = 'run.json'
STORE_ENV = 'ATLASCC_ARTIFACT_STORE'
MEASURE_FILES = ('uart.log', 'receipt.json', 'stats.json')
RUN_FILES = {'uart': 'uart.log', 'receipt': 'receipt.json', 'stats': 'stats.json', 'hw_cfg': 'HW_CFG_SUMMARY'}
PROGRAM_FILES = ('program.bin', 'compile.json', 'abi.json', 'machine.mlir')
SIBLING_REPOS = ('merlin', 'atlas-mlir', 'model2mlir')
MANIFEST_KEYS = ('schema', 'name', 'kind', 'description', 'workload', 'build', 'inputs', 'files', 'runs')
FILE_KEYS = ('path', 'bytes', 'sha256', 'locations')
RUN_REQUIRED = ('schema', 'platform', 'source', 'date', 'exit_status', 'results')
RUN_OPTIONAL = ('simulator', 'bitstream', 'hw_config', 'board', 'clock_hz', 'elf_sha256', 'notes')
_NAME = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
_SHA = re.compile(r'^[0-9a-f]{64}$')
_REF = re.compile(r'^(?:@|artifact:)([^/]+)(?:/runs/([^/]+))?/?$')
_DIGESTS = {}


class Unavailable(ValueError):
    """An artifact file is neither in the store nor at any of its locations."""


def root(path=None):
    """Where the manifests are: artifacts/ of this repository, or $ATLASCC_ARTIFACTS."""
    source = Path(os.environ.get('ATLASCC_SOURCE_ROOT') or REPO)
    return Path(path or os.environ.get('ATLASCC_ARTIFACTS') or source / 'artifacts')


def store(path=None):
    """The artifact store: $ATLASCC_ARTIFACT_STORE, default ~/.cache/atlascc/artifacts."""
    return Path(path or os.environ.get(STORE_ENV) or Path.home() / '.cache' / 'atlascc' / 'artifacts')


def merlin_root():
    """What relative locations are relative to: $MERLIN_ROOT, default the merlin checkout beside this one."""
    return Path(os.environ.get('MERLIN_ROOT') or REPO.parent / 'merlin')


def _sha256(path):
    """sha256 of a file, remembered per (path, size, mtime) so that a file is hashed once per process."""
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _DIGESTS:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        _DIGESTS[key] = h.hexdigest()
    return _DIGESTS[key]


def _mb(n):
    return f'{n / 1e9:.1f} GB' if n >= 1e9 else f'{n / 1e6:.1f} MB' if n >= 100_000 else f'{n / 1e3:.1f} kB'


# Names and references -----------------------------------------------------------------------------------------------

def is_ref(text):
    return isinstance(text, str) and bool(_REF.match(text))


def parse_ref(text):
    """(name, run id or None) of `@NAME`, `@NAME/runs/<id>` or `artifact:NAME[/runs/<id>]`."""
    m = _REF.match(text)
    if not m:
        raise ValueError(f'{text!r} is not an artifact reference (@NAME or @NAME/runs/<id>)')
    return m.group(1), m.group(2)


def names(base=None):
    base = root(base)
    return sorted(p.parent.name for p in base.glob(f'*/{MANIFEST}') if not p.parent.name.startswith('_'))


def load(name, base=None):
    path = root(base) / name / MANIFEST
    if not path.is_file():
        known = names(base)
        raise ValueError(f'no artifact {name!r} in {root(base)}' + (f' (known: {", ".join(known)})' if known else ''))
    return json.loads(path.read_text())


def _run_key(run_id):
    m = re.search(r'-(\d{8})(?:-(\d+))?$', run_id)
    return (m.group(1), int(m.group(2) or 1)) if m else ('', 0)


def latest_run(manifest):
    runs = sorted(manifest.get('runs') or [], key=_run_key)
    return runs[-1] if runs else None


def measure_file(run_dir):
    found = [Path(run_dir) / n for n in MEASURE_FILES if (Path(run_dir) / n).is_file()]
    if not found:
        raise ValueError(f'{run_dir}: no {", ".join(MEASURE_FILES)}')
    return found[0]


def _entry(manifest, path):
    return next((f for f in manifest.get('files', ()) if f['path'] == path), None)


def elf_sha256(manifest):
    """sha256 of the artifact's ELF, or None."""
    entry = _entry(manifest, (manifest.get('inputs') or {}).get('elf'))
    return entry['sha256'] if entry else None


# Finding files ------------------------------------------------------------------------------------------------------

def _local(location):
    """The local path a location names (relative to $MERLIN_ROOT unless absolute), or None for a URL."""
    if '://' in location:
        return None
    path = Path(location).expanduser()
    return path if path.is_absolute() else merlin_root() / path


def _location(path):
    """How a manifest records where a file is today: relative to $MERLIN_ROOT when under it or its parent (the
    folder that holds the checkouts), else absolute."""
    path = Path(path).resolve()
    top = merlin_root().resolve()
    for base, prefix in ((top, ''), (top.parent, '../')):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    return str(path)


def _holds(path, entry):
    """True when PATH is a file with the entry's size and sha256."""
    try:
        return Path(path).is_file() and Path(path).stat().st_size == entry['bytes'] and _sha256(path) == entry['sha256']
    except OSError:
        return False


def _place(dest, entry, write):
    """Write a file into the store through a temporary name: `write(tmp)` fills it, the sha256 is checked, then it is
    renamed to DEST. Returns False (and leaves nothing) when the bytes are not the entry's."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'{dest.name}.part-{os.getpid()}')
    try:
        if not write(tmp) or not _holds(tmp, entry):
            return False
        os.replace(tmp, dest)
        _sha256(dest)
        return True
    finally:
        if tmp.exists():
            tmp.unlink()


def _copy(source, dest, entry):
    return _place(dest, entry, lambda tmp: bool(shutil.copyfile(source, tmp)))


def _download(url, dest, entry):
    """Fetch a public https:// URL with curl into the store; False when it fails or the bytes differ."""
    if not url.startswith('https://'):
        return False

    def write(tmp):
        try:
            done = subprocess.run(['curl', '-fsSL', '--proto', '=https', '-o', str(tmp), url], capture_output=True)
        except OSError:
            return False
        return done.returncode == 0

    return _place(dest, entry, write)


def _ensure(name, entry, store_root=None):
    """True once the entry's file is in the store: already there, or copied from a local location or an https URL."""
    dest = store(store_root) / name / entry['path']
    if _holds(dest, entry):
        return True
    for location in entry.get('locations') or ():
        path = _local(location)
        if path is not None:
            if _holds(path, entry) and _copy(path, dest, entry):
                return True
        elif _download(location, dest, entry):
            return True
    return False


def _unavailable(name, missing, store_root=None):
    first = missing[0]
    more = f' and {len(missing) - 1} more file{"s" if len(missing) > 2 else ""}' if len(missing) > 1 else ''
    locations = first.get('locations') or []
    where = ', '.join(locations) or 'no locations'
    if any(_local(x) is not None and not Path(x).is_absolute() for x in locations):
        where += f' (relative to MERLIN_ROOT {merlin_root()})'
    if any(x.startswith('s3://') for x in locations):
        where += '; s3:// is not fetched automatically'
    return (f'artifact {name} needs {first["path"]} (sha256 {first["sha256"][:12]}...){more}: not in the store '
            f'{store(store_root) / name} or at {where}; run `atlascc perf artifacts fetch {name} --from DIR` or set '
            f'{STORE_ENV}')


def _entries(manifest, name, rel):
    """The manifest entries REL names: one file, or every file under a folder ('' for all of them)."""
    rel = rel.strip('/')
    files = manifest.get('files') or []
    exact = [f for f in files if f['path'] == rel]
    under = exact or [f for f in files if not rel or f['path'].startswith(rel + '/')]
    if not under:
        raise ValueError(f'artifact {name} has no file or folder {rel!r}')
    return under


def _run_json_to_store(name, run_id, base=None, store_root=None):
    """A store run folder also holds a copy of the run's run.json, so that it is a whole run directory."""
    source = root(base) / name / 'runs' / run_id / RUN_JSON
    dest = store(store_root) / name / 'runs' / run_id / RUN_JSON
    if source.is_file() and dest.parent.is_dir() and not (dest.is_file() and dest.read_bytes() == source.read_bytes()):
        tmp = dest.with_name(f'{RUN_JSON}.part-{os.getpid()}')
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)


def materialize(name, rel='', base=None, store_root=None):
    """The store path of artifact NAME's file or folder REL ('' for all of it), with every file it holds present and
    checked: a file missing from the store is copied in from its locations. Raises Unavailable when a file is found
    nowhere."""
    manifest = load(name, base)
    entries = _entries(manifest, name, rel)
    missing = [e for e in entries if not _ensure(name, e, store_root)]
    if missing:
        raise Unavailable(_unavailable(name, missing, store_root))
    for run_id in sorted({e['path'].split('/')[1] for e in entries if e['path'].startswith('runs/')}):
        _run_json_to_store(name, run_id, base, store_root)
    top = store(store_root) / name
    return top / rel.strip('/') if rel.strip('/') else top


def fetch(name, source=None, base=None, store_root=None):
    """Copy artifact NAME's files into the store, each checked against its sha256. SOURCE is a directory or an
    https:// URL; without it, the manifest's locations. A directory is searched for each file at DIR/<path>,
    DIR/<name>/<path>, DIR/<location> (relative ones), then anywhere below DIR by size and sha256; a URL serves
    URL/<path>. Returns {'fetched', 'present', 'missing'}: lists of paths."""
    manifest = load(name, base)
    top = store(store_root) / name
    files = manifest.get('files') or []
    present = [e for e in files if _holds(top / e['path'], e)]
    todo = [e for e in files if e not in present]
    out = {'fetched': [], 'present': [e['path'] for e in present], 'missing': []}
    if source is None:
        done = {e['path']: _ensure(name, e, store_root) for e in todo}
    elif str(source).startswith('https://'):
        done = {e['path']: _download(f'{str(source).rstrip("/")}/{e["path"]}', top / e['path'], e) for e in todo}
    else:
        folder = Path(source)
        if not folder.is_dir():
            raise ValueError(f'--from {source}: not a directory or an https:// URL')
        done, left = {}, []
        for e in todo:
            candidates = [folder / e['path'], folder / name / e['path']]
            candidates += [folder / x for x in e.get('locations') or () if '://' not in x and not Path(x).is_absolute()]
            hit = next((p for p in candidates if _holds(p, e)), None)
            if hit is None:
                left.append(e)
            else:
                done[e['path']] = _copy(hit, top / e['path'], e)
        hits = _search(folder, left) if left else {}
        for e in left:
            done[e['path']] = e['sha256'] in hits and _copy(hits[e['sha256']], top / e['path'], e)
    for path, ok in done.items():
        out['fetched' if ok else 'missing'].append(path)
    for run_id in manifest.get('runs') or []:
        _run_json_to_store(name, run_id, base, store_root)
    return out


def _search(folder, entries):
    """{sha256: path} of the files below FOLDER with the size and sha256 of one of the entries."""
    want = {}
    for e in entries:
        want.setdefault(e['bytes'], set()).add(e['sha256'])
    total = sum(len(s) for s in want.values())
    hits = {}
    for parent, _, files in os.walk(folder):
        for file in files:
            path = Path(parent, file)
            try:
                shas = want.get(path.stat().st_size) if path.is_file() else None
            except OSError:
                continue
            if shas:
                digest = _sha256(path)
                if digest in shas and digest not in hits:
                    hits[digest] = path
                    if len(hits) == total:
                        return hits
    return hits


# Inputs of the commands ---------------------------------------------------------------------------------------------

def resolve(text, kind, base=None):
    """The path an artifact reference stands for, for an input of `kind`: binary, measure, run, elf or work. The files
    are fetched into the store as needed (`materialize`)."""
    name, run_id = parse_ref(text)
    manifest = load(name, base)
    inputs = manifest.get('inputs') or {}
    if run_id and kind not in ('measure', 'run'):
        raise ValueError(f'{text} names a run; @{name} names the artifact\'s {kind} input')
    if kind in ('measure', 'run'):
        run_id = run_id or latest_run(manifest)
        if run_id is None:
            raise ValueError(f'artifact {name} has no run yet (add one: atlascc perf artifacts add {name} --add-run '
                             f'--run LOG)')
        if run_id not in manifest.get('runs', ()):
            raise ValueError(f'artifact {name} has no run {run_id} (runs: {", ".join(manifest.get("runs") or []) or "none"})')
        run_dir = materialize(name, f'runs/{run_id}', base)
        return str(run_dir if kind == 'run' else measure_file(run_dir))
    key = {'binary': 'compiled', 'elf': 'elf', 'work': 'graph'}.get(kind)
    if key is None:
        raise ValueError(f'unknown artifact input kind {kind!r}')
    if key not in inputs:
        held = ', '.join(sorted(inputs)) or 'no inputs'
        raise ValueError(f'artifact {name} has no {key} ({kind} input); it holds: {held}')
    return str(materialize(name, inputs[key], base))


def inputs(text, base=None):
    """{kind: path} of everything a bare reference supplies to `utilization`: its compiled program (binary), its
    latest run directory (measure) and its graph (work), whichever it has. `@NAME/runs/<id>` is only a measure."""
    name, run_id = parse_ref(text)
    if run_id:
        return {'measure': resolve(text, 'run', base)}
    manifest = load(name, base)
    out = {}
    have = manifest.get('inputs') or {}
    for kind, key in (('binary', 'compiled'), ('work', 'graph')):
        if key in have:
            out[kind] = resolve(text, kind, base)
    if manifest.get('runs'):
        out['measure'] = resolve(text, 'run', base)
    if not out:
        raise ValueError(f'artifact {name} has no compiled program, graph or run to use')
    return out


def owner(path, base=None, store_root=None):
    """(name, manifest) of the artifact whose store folder holds PATH, or (None, None)."""
    try:
        rel = Path(path).resolve().relative_to(store(store_root).resolve())
    except ValueError:
        return None, None
    if not rel.parts or not (root(base) / rel.parts[0] / MANIFEST).is_file():
        return None, None
    return rel.parts[0], load(rel.parts[0], base)


@functools.lru_cache(maxsize=16)
def _isa_digest(source):
    from . import compiled
    return compiled.isa_digest(compiled.isa_view(source))


def isa_source(name, base=None):
    """A Merlin design directory whose ISA digest is artifact NAME's build.isa_sha256, or None. Tried in order:
    $MERLIN_OOT_DESIGN, the copy of the design Merlin keeps beside each tile program (at the tile's location), and
    $MERLIN_ROOT/examples/designs/atlas/spec. Reading a design needs Merlin (merlin.contracts) importable."""
    manifest = load(name, base)
    build = manifest.get('build') or {}
    digest, design = build.get('isa_sha256'), build.get('design_sha256')
    if not digest:
        return None
    candidates = [os.environ.get('MERLIN_OOT_DESIGN')]
    for f in manifest.get('files') or []:
        if design and f['path'].endswith('/compiled/compile.json'):
            candidates += [p.parent.parent / 'lowered' / 'designs' / design
                           for p in map(_local, f.get('locations') or ()) if p is not None]
    candidates.append(merlin_root() / 'examples' / 'designs' / 'atlas' / 'spec')
    for candidate in dict.fromkeys(str(c) for c in candidates if c):
        if not Path(candidate).exists():
            continue
        try:
            if _isa_digest(str(Path(candidate).resolve())) == digest:
                return Path(candidate)
        except (OSError, ValueError):
            continue
    return None


def isa_for(path, base=None):
    """The design directory to decode the program at PATH with, when PATH is in an artifact's store folder; or None."""
    name, _ = owner(path, base)
    return isa_source(name, base) if name else None


# Checking -------------------------------------------------------------------------------------------------------------

def validate_run(run, run_id=None):
    """Problems with a run.json (schema atlas.perf.run): required fields, known values, platform and id."""
    problems = []
    missing = [k for k in RUN_REQUIRED if k not in run]
    unknown = [k for k in run if k not in RUN_REQUIRED + RUN_OPTIONAL]
    problems += [f'run.json: missing {", ".join(missing)}'] if missing else []
    problems += [f'run.json: unknown field {", ".join(unknown)} (fields: {", ".join(RUN_REQUIRED + RUN_OPTIONAL)})'] \
        if unknown else []
    if run.get('schema') != RUN_SCHEMA:
        problems.append(f'run.json: schema {run.get("schema")!r}, expected {RUN_SCHEMA!r}')
    if run.get('platform') not in plat.names():
        problems.append(f'run.json: platform {run.get("platform")!r} names no platforms/*.json ({", ".join(plat.names())})')
    source = run.get('source')
    if source not in runlog.SOURCES:
        problems.append(f'run.json: source {source!r} is not one of {", ".join(runlog.SOURCES)}')
    sim = run.get('simulator')
    if sim is not None and sim not in runlog.SIMULATORS:
        problems.append(f'run.json: simulator {sim!r} is not one of {", ".join(runlog.SIMULATORS)}')
    if source == 'rtl-sim' and not sim:
        problems.append('run.json: an rtl-sim run names its simulator (vcs, verilator or xcelium)')
    try:
        datetime.date.fromisoformat(str(run.get('date')))
    except ValueError:
        problems.append(f'run.json: date {run.get("date")!r} is not YYYY-MM-DD')
    if 'exit_status' in run and run['exit_status'] is not None and not isinstance(run['exit_status'], int):
        problems.append('run.json: exit_status is the guest status (an integer) or null')
    if run.get('clock_hz') is not None and not (isinstance(run['clock_hz'], int) and run['clock_hz'] > 0):
        problems.append('run.json: clock_hz is a positive integer (Hz), given only when not the platform default')
    if run.get('elf_sha256') is not None and not _SHA.match(str(run['elf_sha256'])):
        problems.append('run.json: elf_sha256 is 64 hex digits')
    for key in ('results', 'bitstream', 'hw_config', 'board', 'notes'):
        if run.get(key) is not None and not isinstance(run[key], str):
            problems.append(f'run.json: {key} is a string or null')
    if run.get('platform') in plat.names():
        p = plat.load(run['platform'])
        bit = p.get('bitstream') or {}
        if source == 'firesim-fpga' and not run.get('bitstream'):
            problems.append('run.json: a firesim-fpga run records its bitstream (the AGFI)')
        if source == 'firesim-fpga' and bit and run.get('bitstream') and run['bitstream'] != bit.get('agfi'):
            problems.append(f'run.json: bitstream {run["bitstream"]} is not platform {p["id"]}\'s {bit.get("agfi")}')
        if run_id is not None and isinstance(run.get('date'), str):
            stem = f'{run["platform"]}-{run["date"].replace("-", "")}'
            if not re.fullmatch(re.escape(stem) + r'(?:-[2-9]|-[1-9]\d+)?', run_id):
                problems.append(f'run id {run_id} is not {stem}[-<n>] (<platform>-<YYYYMMDD>[-<n>])')
    return problems


def _entry_problems(f):
    """Problems with one manifest file entry {path, bytes, sha256, locations}."""
    out = []
    missing = [k for k in FILE_KEYS if k not in f]
    unknown = [k for k in f if k not in FILE_KEYS]
    out += [f'missing {", ".join(missing)}'] if missing else []
    out += [f'unknown field {", ".join(unknown)} (fields: {", ".join(FILE_KEYS)})'] if unknown else []
    rel = f.get('path')
    if not isinstance(rel, str) or not rel or rel.startswith('/') or '..' in rel.split('/'):
        out.append('path is relative, inside the artifact')
    elif rel == MANIFEST or rel.endswith('/' + RUN_JSON):
        out.append(f'{MANIFEST} and run.json are kept in the repository, not referenced')
    if not isinstance(f.get('bytes'), int) or f['bytes'] < 0:
        out.append('bytes is the size in bytes')
    if not _SHA.match(str(f.get('sha256'))):
        out.append('sha256 is 64 hex digits')
    locations = f.get('locations')
    if not (isinstance(locations, list) and locations and all(isinstance(x, str) and x for x in locations)):
        out.append('locations is a non-empty list of paths or URLs')
    return out


def _run_dir(run_json, evidence):
    """A temporary run directory: the run's evidence files (linked) and its run.json, for runlog.check."""
    folder = Path(tempfile.mkdtemp(prefix='atlascc-run-'))
    for rel, path in evidence.items():
        os.symlink(Path(path).resolve(), folder / rel.rsplit('/', 1)[1])
    shutil.copyfile(run_json, folder / RUN_JSON)
    return folder


def examine(name, base=None, store_root=None):
    """Check one artifact. The manifest is always checked: schema, file entries, inputs, run.json of every run, and
    that the repository holds nothing else. A file found in the store or at a location is checked against its size
    and sha256, and a run whose files are all found is checked through runlog.check (it must support headline
    metrics). Returns {'problems', 'unavailable' (the files found nowhere here), 'files' (how many)}."""
    folder = root(base) / name
    try:
        manifest = load(name, base)
    except (ValueError, json.JSONDecodeError) as error:
        return {'problems': [str(error)], 'unavailable': [], 'files': 0}
    problems, unavailable = [], []
    missing = [k for k in MANIFEST_KEYS if k not in manifest]
    unknown = [k for k in manifest if k not in MANIFEST_KEYS]
    problems += [f'{MANIFEST}: missing {", ".join(missing)}'] if missing else []
    problems += [f'{MANIFEST}: unknown field {", ".join(unknown)}'] if unknown else []
    if manifest.get('schema') != SCHEMA:
        problems.append(f'{MANIFEST}: schema {manifest.get("schema")!r}, expected {SCHEMA!r}')
    if manifest.get('name') != name or not _NAME.match(name):
        problems.append(f'{MANIFEST}: name {manifest.get("name")!r} must be the directory name, lowercase-dashed')
    if manifest.get('kind') not in KINDS:
        problems.append(f'{MANIFEST}: kind {manifest.get("kind")!r} is not one of {", ".join(KINDS)}')
    if not manifest.get('description'):
        problems.append(f'{MANIFEST}: no description')
    build = manifest.get('build') or {}
    for key in ('design_sha256', 'isa_sha256'):
        if build.get(key) is not None and not _SHA.match(str(build[key])):
            problems.append(f'{MANIFEST}: build.{key} is 64 hex digits')
    listed = {}
    for f in manifest.get('files') or []:
        bad = _entry_problems(f)
        problems += [f'{f.get("path") or "files entry"}: {x}' for x in bad]
        if not bad:
            if f['path'] in listed:
                problems.append(f'{f["path"]}: listed twice')
            listed[f['path']] = f
    runs = manifest.get('runs') or []
    present = sorted(p.name for p in (folder / 'runs').glob('*') if p.is_dir()) if (folder / 'runs').is_dir() else []
    problems += [f'runs/{r}: not in the manifest' for r in present if r not in runs]
    for path in sorted(p for p in folder.rglob('*') if p.is_file()):
        rel = path.relative_to(folder).as_posix()
        parts = rel.split('/')
        if rel != MANIFEST and not (len(parts) == 3 and parts[0] == 'runs' and parts[2] == RUN_JSON):
            problems.append(f'{rel}: in the repository; an artifact folder holds only {MANIFEST} and runs/<id>/'
                            f'{RUN_JSON}, the files are referenced by sha256 and locations')
    have = manifest.get('inputs') or {}
    for key, rel in have.items():
        if key not in ('compiled', 'elf', 'graph'):
            problems.append(f'{MANIFEST}: unknown input {key!r} (compiled, elf, graph)')
        elif key == 'compiled' and not any(p.startswith(rel.rstrip('/') + '/') for p in listed):
            problems.append(f'{MANIFEST}: input compiled names {rel}, which holds no file')
        elif key != 'compiled' and rel not in listed:
            problems.append(f'{MANIFEST}: input {key} names {rel}, which is not in files')

    found = {}
    for rel, f in listed.items():
        copy = store(store_root) / name / rel
        if copy.exists():
            if _holds(copy, f):
                found[rel] = copy
            else:
                problems.append(f'{rel}: the store copy {copy} differs from the manifest (size or sha256); fetch it '
                                f'again')
            continue
        local = [p for p in map(_local, f['locations']) if p is not None and p.is_file()]
        hit = next((p for p in local if _holds(p, f)), None)
        if hit is not None:
            found[rel] = hit
        else:
            unavailable.append(rel + (f' ({_location(local[0])} holds other bytes)' if local else ''))
    digest = build.get('isa_sha256')
    for rel in sorted(p for p in found if p.endswith('compile.json')):
        try:
            recorded = json.loads(found[rel].read_text()).get('device_image', {}).get('isa_sha256')
        except (OSError, json.JSONDecodeError):
            continue
        if recorded and digest and recorded != digest:
            problems.append(f'{rel}: isa_sha256 {recorded[:12]}... is not build.isa_sha256 {digest[:12]}...')

    elf = elf_sha256(manifest)
    for run_id in runs:
        run_json = folder / 'runs' / run_id / RUN_JSON
        if not run_json.is_file():
            problems.append(f'runs/{run_id}: no {RUN_JSON}')
            continue
        run = json.loads(run_json.read_text())
        problems += [f'runs/{run_id}: {x}' for x in validate_run(run, run_id)]
        evidence = {rel: f for rel, f in listed.items() if rel.startswith(f'runs/{run_id}/')}
        if not any(rel.rsplit('/', 1)[1] in MEASURE_FILES for rel in evidence):
            problems.append(f'runs/{run_id}: none of {", ".join(MEASURE_FILES)} in files')
            continue
        if run.get('platform') not in plat.names() or run.get('source') not in runlog.SOURCES:
            continue
        if any(rel not in found for rel in evidence):
            continue                                            # not available here: listed in `unavailable`
        tmp = _run_dir(run_json, {rel: found[rel] for rel in evidence})
        try:
            report = runlog.check(tmp, elf=elf)
        except (OSError, ValueError, KeyError) as error:
            problems.append(f'runs/{run_id}: {error}')
            continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        problems += [f'runs/{run_id}: {x}' for x in report['problems']]
        if not report['verdict']['headline']:
            problems.append(f'runs/{run_id}: cannot support headline metrics: {"; ".join(report["verdict"]["why"][:1])}')
    return {'problems': problems, 'unavailable': unavailable, 'files': len(listed)}


def check_one(name, base=None, store_root=None):
    """Problems with one artifact (`examine`); files not available here are not problems."""
    return examine(name, base, store_root)['problems']


def check(name=None, base=None, store_root=None):
    """{name: examine(name)} for one artifact or every one."""
    return {n: examine(n, base, store_root) for n in ([name] if name else names(base))}


# Adding -------------------------------------------------------------------------------------------------------------

def _plan(path):
    """[(source file, path in the artifact)] and the inputs it provides, for one --from PATH."""
    p = Path(path)
    if p.is_dir() and (p / 'application' / 'deployment.json').is_file():
        files = [(p / 'application' / 'deployment.json', 'compiled/application/deployment.json')]
        handoff = p / 'application' / 'handoff'
        abi = handoff / 'abi.json'
        source = handoff / (json.loads(abi.read_text()).get('source', 'capsule_combined.c') if abi.is_file()
                            else 'capsule_combined.c')
        files += [(f, f'compiled/application/handoff/{f.name}') for f in (abi, source) if f.is_file()]
        tiles = sorted(p.glob('oot/tile-*/compiled'), key=lambda t: int(t.parent.name.split('-')[-1]))
        for tile in tiles:
            files += [(tile / n, f'compiled/oot/{tile.parent.name}/compiled/{n}') for n in PROGRAM_FILES
                      if (tile / n).is_file()]
        return files, {'compiled': 'compiled'}
    folder = p if p.is_dir() else (p.parent if p.name in ('program.bin', 'compile.json') else None)
    if folder is not None and not (folder / 'program.bin').is_file() and (folder / 'compiled' / 'program.bin').is_file():
        folder = folder / 'compiled'
    if folder is not None and (folder / 'program.bin').is_file():
        return [(folder / n, f'compiled/{n}') for n in PROGRAM_FILES if (folder / n).is_file()], {'compiled': 'compiled'}
    if p.is_dir():
        raise ValueError(f'{p}: not a compiled deployment (application/deployment.json) or tile program (program.bin)')
    if not p.is_file():
        raise ValueError(f'{p}: no such file')
    with open(p, 'rb') as f:
        magic = f.read(4)
    if magic == b'\x7fELF':
        return [(p, p.name)], {'elf': p.name}
    if p.suffix in ('.pt2', '.mlir'):
        return [(p, p.name)], {'graph': p.name}
    return [(p, p.name)], {}


def _provenance(files):
    """build fields read from the source records: compile.json (design and ISA digests), build.json (commits)."""
    build, commits = {}, {}
    designs, isas = set(), set()
    for src, rel in files:
        if src.name == 'compile.json':
            record = json.loads(src.read_text())
            designs.add(record.get('design_sha256'))
            isas.add(record.get('device_image', {}).get('isa_sha256'))
        elif src.name == 'build.json':
            record = json.loads(src.read_text())
            commits.update({k.removesuffix('_commit').replace('_', '-'): v for k, v in record.items()
                            if k.endswith('_commit') and isinstance(v, str)})
    designs.discard(None)
    isas.discard(None)
    if len(designs) == 1:
        build['design_sha256'] = designs.pop()
    if len(isas) > 1:
        raise ValueError(f'the tile programs were compiled for {len(isas)} different ISAs; one artifact holds one')
    if isas:
        build['isa_sha256'] = isas.pop()
    return build, commits


def _git_heads():
    heads = {}
    for name in SIBLING_REPOS:
        folder = REPO.parent / name
        if not (folder / '.git').exists():
            continue
        try:
            done = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                  timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0:
            heads[name] = done.stdout.strip()
    return heads


def _write_manifest(folder, manifest):
    manifest['files'] = sorted(manifest['files'], key=lambda f: f['path'])
    manifest['runs'] = sorted(manifest['runs'], key=_run_key)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1) + '\n')


def _file_entry(path, rel):
    """The manifest entry of the file at PATH, kept in the artifact as REL: its size, sha256 and location."""
    return {'path': rel, 'bytes': Path(path).stat().st_size, 'sha256': _sha256(path), 'locations': [_location(path)]}


def _to_store(name, pairs, store_root=None):
    """Copy [(source file, path in the artifact)] into the store, each checked against its sha256."""
    for src, rel in pairs:
        entry = _file_entry(src, rel)
        if not (_holds(store(store_root) / name / rel, entry) or _copy(src, store(store_root) / name / rel, entry)):
            raise ValueError(f'{src}: changed while it was copied into the store')


def add(name, sources=(), kind='kernel', description='', workload=None, command=None, commits=None, git=True,
        base=None, copy_to_store=False, store_root=None):
    """Create artifact NAME's manifest from the --from SOURCES (compiled deployment or tile directories, program.bin,
    an ELF, a graph, any file): each file is recorded with its size, sha256 and location, and copied into the store
    only with `copy_to_store`. Nothing is copied into the repository. Returns (manifest, notes)."""
    if not _NAME.match(name):
        raise ValueError(f'artifact name {name!r}: use lowercase words joined by dashes (k64-matmul)')
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {", ".join(KINDS)}')
    if not description:
        raise ValueError('describe the artifact in one line (--describe TEXT)')
    folder = root(base) / name
    if (folder / MANIFEST).exists():
        raise ValueError(f'artifact {name} exists; add a run with --add-run, or remove {folder} first')
    files, provided = [], {}
    for source in sources:
        planned, gives = _plan(source)
        files += planned
        for key, value in gives.items():
            if key in provided and provided[key] != value:
                raise ValueError(f'two --from inputs give a {key}')
            provided[key] = value
    seen = {}
    for src, rel in files:
        if rel in seen and seen[rel] != src:
            raise ValueError(f'{rel}: given twice ({seen[rel]}, {src})')
        seen[rel] = src
    build, recorded = _provenance(files)
    if commits:
        build['commits'], build['commits_from'] = dict(commits), 'given'
    elif recorded:
        build['commits'], build['commits_from'] = recorded, 'build.json'
    elif git:
        heads = _git_heads()
        if heads:
            build['commits'] = heads
            build['commits_from'] = f'HEAD of the sibling checkouts when added ({datetime.date.today()}); the build may predate them'
    build.setdefault('commits', None)
    build['command'] = command
    build['sources'] = [str(Path(s).resolve()) for s in sources]
    manifest = {'schema': SCHEMA, 'name': name, 'kind': kind, 'description': description, 'workload': workload,
                'build': build, 'inputs': provided, 'files': [_file_entry(src, rel) for src, rel in files], 'runs': []}
    folder.mkdir(parents=True)
    _write_manifest(folder, manifest)
    if copy_to_store:
        _to_store(name, files, store_root)
    notes = []
    if build.get('isa_sha256') and isa_source(name, base) is None:
        notes.append(f'no Merlin design with isa_sha256 {build["isa_sha256"][:12]}... found here ($MERLIN_OOT_DESIGN, '
                     f'the design beside the tiles, $MERLIN_ROOT/examples/designs/atlas/spec): binary falls back to '
                     f'machine.mlir')
    return manifest, notes


def add_run(name, run_path, platform=None, date=None, source=None, simulator=None, board=None, clock_hz=None,
            results=None, notes=None, tag='ATLAS', base=None, copy_to_store=False, store_root=None):
    """Record one run (a UART log, receipt, npu_model stats, a FireSim results directory) as runs/<platform>-
    <YYYYMMDD>[-<n>]: its run.json in the repository, its files in the manifest by size, sha256 and location (copied
    into the store only with `copy_to_store`). The run must pass runlog.check: its source fits the platform and it
    supports headline metrics. Returns (run id, run.json, report)."""
    manifest = load(name, base)
    folder = root(base) / name
    report = runlog.check(run_path, platform=platform, source=source, simulator=simulator,
                          elf=elf_sha256(manifest), tag=tag)
    if not report['usable']:
        why = report['problems'] + [w for w in report['verdict']['why'] if not report['verdict']['headline']]
        raise ValueError(f'{run_path}: not usable as a run: ' + '; '.join(why))
    src = report['source']['id']
    if src is None:
        raise ValueError(f'{run_path}: source not detected; pass --source ({", ".join(runlog.SOURCES)})')
    when = date or report['date']
    if when is None:
        raise ValueError(f'{run_path}: no date in the run; pass --date YYYYMMDD')
    when = str(when)
    when = f'{when[:4]}-{when[4:6]}-{when[6:]}' if re.fullmatch(r'\d{8}', when) else when
    datetime.date.fromisoformat(when)
    pid = report['platform']
    stem = f'{pid}-{when.replace("-", "")}'
    run_id, n = stem, 1
    while run_id in manifest['runs'] or (folder / 'runs' / run_id).exists():
        n += 1
        run_id = f'{stem}-{n}'
    picked = [(Path(report['files'][key]), f'runs/{run_id}/{dest}') for key, dest in RUN_FILES.items()
              if report['files'][key]]
    status = report['status'] if isinstance(report['status'], int) else None
    hw = report['hardware']
    run = {'schema': RUN_SCHEMA, 'platform': pid, 'source': src}
    if report['source']['simulator'] and src in ('rtl-sim', 'firesim-metasim'):
        run['simulator'] = report['source']['simulator']
    run.update({'date': when, 'exit_status': status})
    if src == 'firesim-fpga' and hw.get('agfi'):
        run['bitstream'] = hw['agfi']
    if hw.get('hw_config'):
        run['hw_config'] = hw['hw_config']
    if board:
        run['board'] = board
    if clock_hz:
        run['clock_hz'] = int(clock_hz)
    if report['elf']['sha256']:
        run['elf_sha256'] = report['elf']['sha256']
    run['results'] = results
    if notes:
        run['notes'] = notes
    bad = validate_run(run, run_id)
    if bad:
        raise ValueError('; '.join(bad))
    run_dir = folder / 'runs' / run_id
    run_dir.mkdir(parents=True)
    (run_dir / RUN_JSON).write_text(json.dumps(run, indent=1) + '\n')
    manifest['files'] += [_file_entry(path, rel) for path, rel in picked]
    manifest['runs'].append(run_id)
    _write_manifest(folder, manifest)
    if copy_to_store:
        _to_store(name, picked, store_root)
        _run_json_to_store(name, run_id, base, store_root)
    return run_id, run, report


# Text ---------------------------------------------------------------------------------------------------------------

def _in_store(name, entry, store_root=None):
    """True when the store holds a file of the entry's size (the sha256 is checked when it is used)."""
    path = store(store_root) / name / entry['path']
    try:
        return path.is_file() and path.stat().st_size == entry['bytes']
    except OSError:
        return False


def _summary(name, base=None):
    manifest = load(name, base)
    folder = root(base) / name
    platforms = []
    for run_id in manifest['runs']:
        run_json = folder / 'runs' / run_id / RUN_JSON
        if run_json.is_file():
            platforms.append(json.loads(run_json.read_text()).get('platform'))
    platforms = list(dict.fromkeys(p for p in platforms if p)) or \
        ([manifest['build'].get('platform')] if (manifest.get('build') or {}).get('platform') else [])
    return manifest, platforms


def table(base=None):
    """One line per artifact: name, kind, platforms, files and their size, how many are in the store, runs,
    description."""
    rows = []
    for name in names(base):
        manifest, platforms = _summary(name, base)
        files = manifest.get('files') or []
        stored = sum(_in_store(name, f) for f in files)
        rows.append((name, manifest['kind'], ','.join(platforms) or '-',
                     f'{len(files)} ({_mb(sum(f["bytes"] for f in files))})', f'{stored}/{len(files)}',
                     str(len(manifest['runs'])), manifest['description']))
    if not rows:
        return f'no artifacts in {root(base)}'
    head = ('name', 'kind', 'platform', 'files', 'in store', 'runs', 'description')
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(6)]
    lines = ['  '.join(f'{c:{w}}' for c, w in zip(head[:6], widths)) + '  ' + head[6]]
    for r in rows:
        lines.append('  '.join(f'{c:{w}}' for c, w in zip(r[:6], widths)) + '  ' + r[6][:80])
    lines.append(f'store: {store()}')
    return '\n'.join(lines)


def show(name, base=None):
    """The manifest in readable form: every file with its size, sha256, whether the store holds it and its first
    location, and every run's run.json."""
    manifest, platforms = _summary(name, base)
    folder = root(base) / name
    b = manifest.get('build') or {}
    files = manifest.get('files') or []
    lines = [f'{name}  ({manifest["kind"]})', f'  {manifest["description"]}']
    if manifest.get('workload'):
        lines.append(f'  workload      {manifest["workload"]}')
    lines.append('  inputs        ' + (', '.join(f'{k} {v}' for k, v in (manifest.get('inputs') or {}).items()) or 'none'))
    for key in ('design_sha256', 'isa_sha256', 'command'):
        if b.get(key):
            lines.append(f'  {key:13} {b[key]}')
    if b.get('isa_sha256'):
        design = isa_source(name, base)
        lines.append(f'  isa from      {design}' if design else '  isa from      no Merlin design with this digest here '
                     '(set MERLIN_OOT_DESIGN): binary falls back to machine.mlir')
    if b.get('commits'):
        lines.append('  commits       ' + ', '.join(f'{k} {v[:12]}' for k, v in b['commits'].items())
                     + (f'  ({b["commits_from"]})' if b.get('commits_from') else ''))
    stored = [f for f in files if _in_store(name, f)]
    lines.append(f'  files         {len(files)}, {sum(f["bytes"] for f in files):,} B; {len(stored)} in the store '
                 f'{store() / name}')
    for f in files:
        where = 'store' if f in stored else '-    '
        locations = f.get('locations') or []
        first = (locations[0] + (f' (+{len(locations) - 1})' if len(locations) > 1 else '')) if locations else ''
        lines.append(f'    {f["path"]:52} {f["bytes"]:>14,} B  {f["sha256"][:12]}  {where}  {first}')
    lines.append(f'  runs          {len(manifest["runs"])}' + (f' ({", ".join(platforms)})' if platforms else ''))
    for run_id in manifest['runs']:
        run_json = folder / 'runs' / run_id / RUN_JSON
        run = json.loads(run_json.read_text()) if run_json.is_file() else {}
        fields = ', '.join(f'{k} {v}' for k, v in run.items() if k != 'schema' and v is not None)
        lines.append(f'    {run_id}: {fields}')
    return '\n'.join(lines)
