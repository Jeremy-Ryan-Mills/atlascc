"""Simulated staged deployment over an in-memory transport."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from atlas_mlir.chiprunner import composed_sim

BASE = 0x200c0000
X = b'\x01\x02\x03\x04'
U8 = dict(dtype='u8', numerical_policy='raw-bit-pattern')


class AddTransport:
    """Each step writes its input bytes plus one to its output."""
    def __init__(self, *args): self.mem = {}
    def write(self, address, data):
        for i, b in enumerate(data): self.mem[address + i] = b
    def read(self, address, size): return bytes(self.mem.get(address + i, 0) for i in range(size))
    def launch(self, region):
        row, = region['inputs']
        data = bytes((b + 1) & 0xff for b in self.read(row['address'], row['bytes']))
        for out in region['outputs']: self.write(out['address'], data[:out['bytes']])
    def wait(self, *args): pass
    def close(self): pass


def plus(data, n): return bytes((b + n) & 0xff for b in data)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(kit):
    files = sorted(p for p in kit.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (kit / 'SHA256SUMS').write_text(''.join(digest(p) + '  ' + str(p.relative_to(kit)) + '\n' for p in files))


def record(out, **change):
    """An evaluator-shaped record whose decision inputs are named by absolute paths under `out`, as the evaluator names them."""
    identities = {str(out / 'compiled/application/manifest.json'): '1' * 64, str(out / 'capture/capture_receipt.json'): '2' * 64}
    return dict(dict(status='EXPECTED', mode='source_capture', source_trace_sha256='3' * 64,
                     compiler_decision_inputs=dict(schema='atlas.source_selected_decisions.v1', identities=identities)), **change)


def staged_out(out):
    """A staged OUT as bind packages it: x (u8[4], file-backed) -> s0 -> m -> s1 -> f (deployment output 0, u8[2, 2]).

    The manifest's deployment declares only f's untyped range; each step's deployment record types its ranges; the
    deployment's own reference/reference.json is named by digest in the manifest, and the kit packages no record.
    """
    kit = out / 'kit'
    from atlas_mlir.deployment_kit import owned_tools
    from atlascc.runner import tools
    (kit / 'bench').mkdir(parents=True)
    for name, source in (owned_tools() | tools()).items():
        (kit / 'bench' / name).write_bytes(source.read_bytes())
    window = dict(address=BASE, bytes=4096)
    files = {'inputs/x.bin': X, 'negative/x.bin': b'\x01\x02\x83\x04', 'reference/f.bin': plus(X, 2), 'program.bin': b'stub'}
    for name, data in files.items():
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        (kit / name).write_bytes(data)
    def step(name, source, target):
        row_in = dict(id='i', address=BASE, bytes=4, source=dict(value=source, range=dict(offset=0, bytes=4, count=1, stride=0)))
        row_out = dict(id='o', address=BASE + 64, bytes=4, value=dict(id=target, range=dict(offset=0, bytes=4, count=1, stride=0)))
        deployment = 'application/steps/%s/deployment.json' % name
        rows = dict(inputs=[dict(id='i', index=0, address=BASE, bytes=4, type=dict(U8, shape=[4]))],
                    outputs=[dict(id='o', index=0, address=BASE + 64, bytes=4, type=dict(U8, shape=[2, 2]))])
        (kit / deployment).parent.mkdir(parents=True)
        (kit / deployment).write_text(json.dumps(rows))
        return dict(id=name, kind='device', program='program.bin', window=window, deployment=deployment, inputs=[row_in], outputs=[row_out])
    regions = [step('s0', 'x', 'm'), step('s1', 'm', 'f')]
    regions[1]['outputs'][0]['reference'] = 'reference/f.bin'
    values = [dict(id='x', bytes=4, file='inputs/x.bin'), dict(id='m', bytes=4), dict(id='f', bytes=4)]
    (out / 'reference').mkdir()
    (out / 'reference/reference.json').write_text(json.dumps(record(out)))
    manifest = dict(runner=dict(schema='atlas.kit.v1', record_tag='ATLAS'),
                    composed=dict(values=values, regions=regions, negative=dict(value='x', file='negative/x.bin')),
                    deployment=dict(outputs=[dict(index=0, id='f', address=BASE + 64, bytes=4, source=dict(region='s1', output='o'))]),
                    staged=dict(reference_sha256=digest(out / 'reference/reference.json')))
    (kit / 'manifest.json').write_text(json.dumps(manifest))
    inventory(kit)
    (out / 'deploy-status.json').write_text(json.dumps(dict(status='PACKAGED', transport='jtag')))
    return manifest


class StagedRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.out = self.work / 'out'
        staged_out(self.out)
        from atlascc.preflight import deployment_preflight
        deployment_preflight(self.out)
        stack = contextlib.ExitStack(); self.addCleanup(stack.close)
        stack.enter_context(patch.object(composed_sim, 'SimTransport', AddTransport))
        stack.enter_context(patch.object(composed_sim, 'runtime_identity', return_value={}))

    def run_front_door(self, *args):
        from atlascc import cli
        with contextlib.redirect_stdout(io.StringIO()) as output:
            rc = cli.main(['run', str(self.out), *args])
        return rc, output.getvalue()

    def test_without_frames_simulation_still_runs_the_plan_and_its_negative(self):
        rc, output = self.run_front_door('--simulate')
        self.assertEqual(rc, 0, output)
        logs = Path(output.splitlines()[-1].split('logs=')[1])
        self.assertEqual(sorted(path.parent.name for path in logs.glob('**/journal.json')), ['negative', 'positive'])

if __name__ == '__main__':
    unittest.main()
