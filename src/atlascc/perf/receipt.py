"""Receipts: every JSON the perf tools write records what produced it and from which inputs."""

import datetime
import hashlib
import json
import subprocess
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def tool_identity():
    """atlascc version and, when run from a checkout, its git commit and whether the tree is dirty."""
    identity = {'name': 'atlascc.perf'}
    try:
        from importlib.metadata import version
        identity['version'] = version('atlascc')
    except Exception:
        identity['version'] = None
    try:
        root = PACKAGE.parents[2]
        commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--', 'src/atlascc/perf'],
                               capture_output=True, text=True, timeout=10)
        if commit.returncode == 0:
            identity['commit'] = commit.stdout.strip()
            identity['dirty'] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return identity


def shown(path):
    """A path as receipts record it: relative to the directory holding this checkout when it lies there (its sibling
    checkouts), so that no machine path is recorded; else as given."""
    try:
        return str(Path(path).resolve().relative_to(PACKAGE.parents[3]))
    except ValueError:
        return str(path)


def file_entry(path):
    path = Path(path)
    return {'path': shown(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} if path.is_file() else \
        {'path': shown(path)}


def stamp(document, inputs=(), command=None):
    """Attach a `receipt` block (tool identity, UTC time, command, input hashes) to a result dict."""
    document = dict(document)
    document['receipt'] = {
        'tool': tool_identity(),
        'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'command': command,
        'inputs': [file_entry(p) for p in inputs],
    }
    return document


def write(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, default=_default) + '\n')
    return path


def _default(value):
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(f'{type(value).__name__} is not JSON serializable')
