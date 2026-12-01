"""Per-step byte routing tests use explicit test transports, never hardware."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from atlascc.runner import run_kit, preflight, check_rung
from atlas_mlir.chiprunner.kit_manifest import load
from atlascc.runner.tcl_rpc import TransportError
from test_chiprunner import synthetic, inventory
from test_chiprunner_composed import fixture, inventory as composed_inventory


def composed_kit(root):
    """Composed fixture with one i8 observation and one i8 action."""
    fixture(root)
    manifest = json.loads((root/'manifest.json').read_text())
    manifest['deployment'] = dict(window=dict(address=0x200c0000, bytes=64), inputs=[
        dict(id='observation', index=0, address=0x200c0000, bytes=1, type=dict(dtype='i8', shape=[1]))],
        outputs=[dict(id='action', index=0, address=0x200c0002, bytes=1, type=dict(dtype='i8', shape=[1]),
                      source=dict(region='b', output='y'))])
    (root/'manifest.json').write_text(json.dumps(manifest))
    composed_inventory(root)
    return manifest


def live_kit(root):
    """Synthetic packaged kit with one i8 input and a qualified byte patch."""
    manifest = synthetic(root)
    dep = manifest['deployment']
    dep['inputs'] = [dict(id='x', index=0, address=0x200c0020, bytes=1, type=dict(dtype='i8', shape=[1]))]
    for row in dep['outputs']: row['type'] = dict(dtype='u8', shape=[2, 2])
    dep['allocations'].append(dict(name='input:x', role='public_input', address=0x200c0020, bytes=1))
    manifest['runner']['negative_patch'] = dict(address=0x200c0020, before_byte=1, after_byte=129)
    rewrite(root, manifest)
    return manifest


def published_out(out):
    from atlas_mlir.deployment_kit import owned_tools
    from atlascc.runner import tools

    bundle = out / 'kit'
    (bundle / 'bench').mkdir(parents=True)
    for name, source in (owned_tools() | tools()).items():
        (bundle / 'bench' / name).write_bytes(source.read_bytes())
    live_kit(bundle)
    for name, source in {
        'chip.elf': 'images/app.elf', 'window.bin': 'images/data.bin',
        'application/deployment.json': 'bound/layout.json',
        'negative/chip.elf': 'mutation/app.elf', 'negative/manifest.json': 'mutation/manifest.json',
        'run.sh': 'bench/capture_run.py',
    }.items():
        target = bundle / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((bundle / source).read_bytes())
    inventory(bundle)
    (out / 'deploy-status.json').write_text(json.dumps(dict(status='PACKAGED', transport='jtag')))


def rewrite(root, manifest):
    (root/'qualification').mkdir(exist_ok=True)
    (root/'qualification/check.json').write_text(json.dumps(dict(byte_flip=manifest['runner']['negative_patch'])))
    for name in ['manifest.json','images/manifest.json','mutation/manifest.json']:
        (root/name).write_text(json.dumps(manifest))
    (root/'bound/layout.json').write_text(json.dumps(manifest['deployment']))
    inventory(root)


def peers(manifest, *, status=0, write_outputs=True, fail_dump_after=None, corrupt=None):
    """In-memory Tcl, UART, and OpenOCD peers. Not hardware or ELF evidence.

    On resume the peer computes outputs from the input byte at 0x200c0020 and
    the resident parameter byte at 0x200c0030, so a reload or a lost window
    shows up in the bytes. A `load_image` at an address in `corrupt` leaves those bytes instead.
    """
    memory, log = {}, []

    class RPC:
        broken = False
        timeout = 1
        def __init__(self, **kwargs): pass
        def command(self, text):
            log.append(text)
            match = re.fullmatch(r'(load_image|dump_image) \{([^}]+)\}(?: (0x[0-9a-f]+) (bin|[0-9]+))?', text)
            if match and match[3]:
                op, name, address, tail = match.groups(); address = int(address, 16)
                if op == 'load_image':
                    for i, byte in enumerate((corrupt or {}).get(address, Path(name).read_bytes())): memory[address+i] = byte
                else:
                    if fail_dump_after is not None and sum(x.startswith('resume') for x in log) > fail_dump_after:
                        self.broken = True
                        raise TransportError('dump connection lost')
                    Path(name).write_bytes(bytes(memory[address+i] for i in range(int(tail))))
            if text.startswith('resume ') and write_outputs:
                start = memory[0x200c0020]
                first = 9 if start == 129 else start * memory[0x200c0030] % 256
                for i, byte in enumerate(bytes([first, 2, 3, 4, 5, 6, 7, 8])):
                    memory[0x200c0000 + (i//4)*8 + i%4] = byte
            return ''
        def close(self): pass

    class UART:
        def __init__(self, *args): pass
        def clear(self): pass
        def close(self): pass
        def records(self, timeout, console, tag):
            data = '%s STATUS %d CYCLES 9\n' % (tag, status)
            if status:
                console.write(data.encode()); raise run_kit.NumericalError('UART reported nonzero status')
            for row in manifest['deployment']['outputs']:
                raw = bytes(memory[row['address']+i] for i in range(row['bytes']))
                data += '%s HASH %s %s %s\n' % (tag, row['id'], row['role'], hashlib.sha256(raw).hexdigest())
            console.write((data + tag + ' COMPLETE\n').encode())

    class Process:
        def __init__(self, *args, **kwargs): kwargs['stdout'].write(preflight.openocd_builds()[0]['banner']+'\n')
        def poll(self): return None
        def terminate(self): pass
        def wait(self, **kwargs): return 0

    patches = [patch.object(preflight, 'live'), patch.object(run_kit, 'UART', UART),
               patch.object(run_kit, 'TclRPC', RPC), patch.object(run_kit.subprocess, 'Popen', Process)]
    return patches, log


class LiveTests(unittest.TestCase):
    """Synthetic packaged kit over in-memory peers; protocol, not ELF math."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.manifest = live_kit(self.root)

    def test_patch_is_selected_only_for_negative_and_bound_to_qualification(self):
        self.assertIsNone(load(self.root)['negative_patch'])
        self.assertEqual(load(self.root, 'negative/chip.elf')['negative_patch']['after_byte'], 129)
        (self.root/'qualification/check.json').write_text(json.dumps(dict(byte_flip={})))
        inventory(self.root)
        with self.assertRaisesRegex(ValueError, 'qualification'): load(self.root)

    def test_patch_outside_inputs_and_wrong_preimage_fail(self):
        for change in (dict(address=0x200c0010), dict(before_byte=2)):
            before = self.manifest['runner']['negative_patch'].copy()
            self.manifest['runner']['negative_patch'].update(change); rewrite(self.root, self.manifest)
            with self.assertRaises(ValueError): load(self.root, 'negative/chip.elf')
            self.manifest['runner']['negative_patch'] = before

    def test_transport_requires_explicit_gate(self):
        with patch.object(run_kit, 'UART', side_effect=AssertionError('transport opened')):
            self.assertEqual(run_kit.main([str(self.root), '--logs', str(self.root/'logs')]), 2)

    def test_negative_patch_executes_after_elf_verify_and_checker_accepts(self):
        import io
        from contextlib import ExitStack, redirect_stdout
        logs = self.root/'negative-20261117T000000Z'
        patches, _ = peers(self.manifest)
        output = io.StringIO()
        with ExitStack() as stack:
            for item in patches: stack.enter_context(item)
            stack.enter_context(redirect_stdout(output))
            rc = run_kit.main([str(self.root), '--logs', str(logs), '--allow-transport', '--elf', 'negative/chip.elf'])
        capture = logs/'terminal.txt'; capture.write_text(output.getvalue() + f'rc={rc}\n')
        self.assertEqual(rc, 1)
        self.assertEqual((logs/'negative-before.bin').read_bytes(), b'\x01')
        self.assertEqual((logs/'negative-patch.bin').read_bytes(), b'\x81')
        operations = json.loads((logs/'summary.json').read_text())['operations']
        self.assertEqual([r['operation'] for r in operations][:8],
            ['reset', 'load_image', 'load_image', 'verify_image', 'dump_image', 'load_image', 'resume', 'halt'])
        checked = check_rung.check(capture, logs, bundle=self.root, negative=True)
        self.assertEqual(checked.verdict, 'PASS', checked.checks)


if __name__ == '__main__':
    unittest.main()
