"""Physical fit and live bench prerequisites. No transport is opened here."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
if __package__:
    from atlas_mlir.chiprunner.kit_manifest import physical, read_bytes, safe_path
else:
    from kit_manifest import physical, read_bytes, safe_path

# Each command prints what it finds and exits 1 when it finds nothing. macOS pgrep prints command lines only with -l
# and skips its own ancestors unless given -a (Linux pgrep never skips them); macOS lists a device's users with lsof -t.
PROCESS_CHECKS = {'linux': (['pgrep', '-fa'], ['fuser']), 'darwin': (['pgrep', '-afl'], ['lsof', '-t', '--'])}
# macOS names each serial port twice, /dev/cu.NAME and /dev/tty.NAME; a process holding either one owns the port.
SERIAL_TWINS = {'darwin': {'/dev/cu.': '/dev/tty.', '/dev/tty.': '/dev/cu.'}}


def listing(command):
    """One process or UART check; a missing tool refuses by name."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5)
    except FileNotFoundError:
        raise ValueError(command[0] + ' not found; the bench checks need it (on Linux, pgrep is in procps and fuser in psmisc)') from None


def serial_devices(serial):
    """The UART device and, where the host names it twice, its twin."""
    for prefix, other in SERIAL_TWINS.get(sys.platform, {}).items():
        if serial.startswith(prefix):
            return [serial, other + serial[len(prefix):]]
    return [serial]


def openocd_builds():
    """Declared exact executables or authenticated conda relocation inputs, and banners."""
    rows = json.loads(read_bytes(Path(__file__).with_name('openocd-builds.json')))
    # A banner identifies its build in a recorded log, so each is a distinct OpenOCD version line.
    if (not isinstance(rows, list) or not rows or any(not isinstance(row, dict) or set(row) not in ({'sha256', 'banner', 'package'}, {'sha256', 'banner', 'package', 'conda'})
            or not all(isinstance(value, str) and value for key, value in row.items() if key != 'conda')
            or ('conda' in row and not _valid_conda(row['conda']))
            or not re.fullmatch('[0-9a-f]{64}', row['sha256']) or not row['banner'].startswith('Open On-Chip Debugger ')
            for row in rows)
            or len({row['sha256'] for row in rows}) != len(rows) or len({row['banner'] for row in rows}) != len(rows)):
        raise ValueError('malformed OpenOCD build table')
    return rows


def _valid_conda(value):
    return (isinstance(value, dict)
            and set(value) == {'record', 'sha256', 'index_sha256', 'paths_sha256'}
            and all(isinstance(v, str) for v in value.values())
            and re.fullmatch(r'openocd-[a-zA-Z0-9_.-]+\.json', value['record'])
            and all(re.fullmatch('[0-9a-f]{64}', value[k])
                    for k in ('sha256', 'index_sha256', 'paths_sha256')))


def _conda_digest(executable, pin):
    """Reconstruct a conda prefix from pinned package metadata and cached bytes."""
    if executable.name != 'openocd' or executable.parent.name != 'bin':
        raise ValueError('conda OpenOCD must be PREFIX/bin/openocd')
    prefix = executable.parent.parent
    receipt = json.loads(read_bytes(prefix / 'conda-meta' / pin['record']))
    if receipt['sha256'] != pin['sha256']:
        raise ValueError('OpenOCD conda package differs')
    source = Path(receipt['link']['source'])
    if not source.is_absolute():
        raise ValueError('absolute conda package cache required')
    info = {}
    for name in ('index', 'paths'):
        raw = read_bytes(source / 'info' / (name + '.json'))
        if hashlib.sha256(raw).hexdigest() != pin[name + '_sha256']:
            raise ValueError('OpenOCD conda info hash differs')
        info[name] = json.loads(raw)
    index = info['index']
    if (index['subdir'] != 'linux-64' or index['name'] != 'openocd'
            or any(receipt[key] != index[key] for key in ('name', 'version', 'build', 'subdir'))
            or pin['record'] != '{name}-{version}-{build}.json'.format(**index)):
        raise ValueError('OpenOCD conda identity differs')
    paths = [p for p in info['paths']['paths'] if p['_path'] == 'bin/openocd']
    recorded = [p for p in receipt['paths_data']['paths'] if p['_path'] == 'bin/openocd']
    if len(paths) != 1 or len(recorded) != 1:
        raise ValueError('OpenOCD conda binary entry missing or duplicated')
    entry, installed = paths[0], recorded[0]
    keys = ('path_type', 'file_mode', 'prefix_placeholder', 'sha256', 'size_in_bytes')
    if (entry['path_type'] != 'hardlink' or entry['file_mode'] != 'binary'
            or any(installed[k] != entry[k] for k in keys)):
        raise ValueError('OpenOCD conda relocation record differs')
    raw = read_bytes(source / 'bin/openocd')
    if len(raw) != entry['size_in_bytes'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('OpenOCD conda original binary hash differs')
    # Conda binary_replace: replace within each NUL-terminated string, then pad
    # the end of that string by the total byte shrinkage. Preserve all offsets.
    placeholder = entry['prefix_placeholder']
    if not isinstance(placeholder, str) or not placeholder:
        raise ValueError('OpenOCD conda placeholder missing')
    for encoding in ('utf-8', 'utf-16-le', 'utf-16-be', 'utf-32-le', 'utf-32-be'):
        old, new, zero = placeholder.encode(encoding), str(prefix).encode(encoding), '\0'.encode(encoding)
        if len(new) > len(old):
            raise ValueError('OpenOCD conda install prefix too long')
        def replace(match):
            data = match.group()
            return data.replace(old, new) + b'\0' * ((len(old) - len(new)) * data.count(old))
        raw = re.sub(re.escape(old) + b'(?:(?!(?:' + zero + b')).)*' + zero,
                     replace, raw, flags=re.DOTALL)
    expected = hashlib.sha256(raw).hexdigest()
    if installed['sha256_in_prefix'] != expected:
        raise ValueError('OpenOCD conda installed digest record differs')
    return expected


def authenticate_openocd(executable):
    """Authenticate bytes without executing them; also usable by installer setup."""
    if not Path(executable).is_absolute():
        raise ValueError('absolute November OpenOCD path required')
    p = safe_path(executable)
    if not os.access(p, os.X_OK):
        raise ValueError('explicit executable November OpenOCD path required')
    digest = hashlib.sha256(read_bytes(p)).hexdigest()
    for row in openocd_builds():
        if digest == row['sha256']:
            return row
        if 'conda' in row:
            try:
                expected = _conda_digest(p, row['conda'])
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
            if expected == digest:
                return row
    raise ValueError('OpenOCD build is not declared: sha256 ' + digest)


def live(kit, executable, serial):
    physical(kit)
    bench(executable, serial)


def bench(executable, serial):
    """A declared OpenOCD build, no other bench process, and a free UART."""
    build = authenticate_openocd(executable)
    p = safe_path(executable)
    r = subprocess.run([str(p), '--version'], capture_output=True, text=True, timeout=10)
    if r.returncode or build['banner'] not in r.stdout.splitlines() + r.stderr.splitlines():
        raise ValueError('OpenOCD version banner differs from its declared build')
    processes, owners = PROCESS_CHECKS.get(sys.platform, PROCESS_CHECKS['linux'])
    r = listing(processes + ['[r]un_full|[c]hain22|[o]penocd'])
    others = [line for line in r.stdout.splitlines() if line.split()[0] != str(os.getpid())]
    if r.returncode not in (0, 1) or others:
        raise ValueError('bench process check is not empty: '+'; '.join(others))
    for device in serial_devices(serial):
        r = listing(owners + [device])
        if r.returncode != 1 or r.stdout.strip():
            raise ValueError('UART ownership check is not empty: ' + device)
