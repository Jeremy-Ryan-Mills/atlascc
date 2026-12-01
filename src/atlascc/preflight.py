"""Authenticate the packaged bench tools before invoking their dry checks."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from atlas_mlir.deploy import Refusal, digest, safe_path
from atlas_mlir.deployment_kit import owned_tools

from .runner import tools


def _member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise Refusal('invalid kit inventory member')
    path = safe_path(root / relative)
    if not path.is_file():
        raise Refusal('kit member missing: ' + str(relative))
    return path


def verify_tools(root):
    sources = owned_tools() | tools()
    paths = {name: _member(root, name) for name in sources}
    for name, source in sources.items():
        if digest(paths[name]) != digest(source):
            raise Refusal('runner offline contract changed: ' + name)
    return paths


def dry_preflight(bundle, runner, checker=None):
    """Execute only authenticated dry entry points; never supply live options."""
    bundle, runner = safe_path(bundle), safe_path(runner)
    checker = safe_path(checker) if checker is not None else _member(runner.parent, 'check_rung.py')
    paths = verify_tools(runner.parent)
    if {path.name for path in runner.parent.iterdir()} != paths.keys():
        raise Refusal('runner offline contract changed: unexpected tool directory member')
    if paths['run_kit.py'] != runner or paths['check_rung.py'] != checker:
        raise Refusal('runner and checker must share the staged tool directory')
    # Validate every path before the external inventory loader sees it.
    listed = set()
    for line in _member(bundle, 'SHA256SUMS').read_text().splitlines():
        try:
            expected, name = line.split('  ', 1)
        except ValueError:
            raise Refusal('malformed kit inventory') from None
        if name in listed or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise Refusal('malformed or duplicate kit inventory entry')
        listed.add(name)
        if digest(_member(bundle, name)) != expected:
            raise Refusal('kit integrity mismatch: ' + name)
    manifest = json.loads(_member(bundle, 'manifest.json').read_text())
    composed = 'composed' in manifest
    required = {'manifest.json'}
    if not composed:
        required |= {'chip.elf', 'window.bin', 'application/deployment.json',
                     'negative/chip.elf', 'negative/manifest.json', 'run.sh'}
    required |= {'bench/' + name for name in paths}
    if not required <= listed:
        raise Refusal('kit inventory omits required artifacts')
    commands = (
        ('runner', [str(runner), str(bundle), '--dry-run'],
         'KIT DRY PASS authenticated preflight; no execution'),
        ('checker', [str(checker), 'kit', '--bundle', str(bundle), '--dry-run'],
         'KIT CHECKER DRY PASS authenticated preflight; no execution evidence checked'),
        ('runner-negative', [str(runner), str(bundle), '--dry-run', '--elf', 'negative/chip.elf'],
         'KIT DRY PASS authenticated preflight; no execution'),
        ('checker-negative', [str(checker), 'kit', '--bundle', str(bundle), '--dry-run', '--negative'],
         'KIT CHECKER DRY PASS authenticated preflight; no execution evidence checked'),
    )
    if composed:
        commands = (
            ('runner', [str(runner), str(bundle), '--composed', '--dry-run'],
             'KIT DRY PASS authenticated composed plan; no execution'),
        )
    logs = {}
    for name, arguments, expected in commands:
        try:
            result = subprocess.run([sys.executable, '-E', '-s', '-B', *arguments],
                                    capture_output=True, text=True, timeout=60, cwd=bundle)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Refusal('kit ' + name + ' dry check failed: ' + str(error)) from error
        logs[name] = result.stdout + result.stderr
        if result.returncode or result.stdout.strip() != expected or result.stderr:
            raise Refusal('kit ' + name + ' dry check refused: ' + logs[name].strip())
    verify_tools(runner.parent)
    return logs


def require_ready(out):
    """Only a completed dry check of this inventory permits JTAG execution."""
    path = out / 'jtag-ready.json'
    try:
        receipt = json.loads(safe_path(path).read_text())
        valid = receipt == dict(schema='atlascc.jtag-ready.v1', inventory=digest(out / 'kit/SHA256SUMS'))
    except (OSError, ValueError):
        valid = False
    if not valid:
        raise Refusal('JTAG preflight incomplete or inventory changed')


def deployment_preflight(out):
    out = Path(out)
    bundle = out / 'kit'
    ready = out / 'jtag-ready.json'
    ready.unlink(missing_ok=True)
    temporary = None
    try:
        inventory = digest(bundle / 'SHA256SUMS')
        logs = dry_preflight(bundle, bundle / 'bench/run_kit.py')
        for name, log in logs.items():
            (out / ('kit-' + name + '-dry.log')).write_text(log)
        if digest(bundle / 'SHA256SUMS') != inventory:
            raise Refusal('inventory changed during JTAG preflight')
        path = out / 'kit-preflight.json'
        if path.exists():
            receipt = json.loads(path.read_text())
            receipt.update(dry_inventory=True, dry_static_preflight=True, checker_dry_run='checker' in logs)
            path.write_text(json.dumps(receipt, indent=2) + '\n')
        # Rename publishes readiness only after every required check and log succeeds.
        with NamedTemporaryFile(mode='w', dir=out, prefix='.jtag-ready-', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(dict(schema='atlascc.jtag-ready.v1', inventory=inventory), stream)
        temporary.replace(ready)
    except BaseException as error:
        ready.unlink(missing_ok=True)
        path = out / 'deploy-status.json'
        if path.exists():
            status = json.loads(path.read_text())
            status.update(status='INCOMPLETE', error=str(error))
            path.write_text(json.dumps(status, indent=2) + '\n')
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
