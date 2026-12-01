"""Staged plans: whole values bound by byte ranges, step windows, and a declared negative."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from atlas_mlir.chiprunner.kit_manifest import sha
from atlas_mlir.chiprunner import composed
from atlascc.runner import run_kit

BASE = 0x200c0000


class CopyTransport:
    """Each region writes its inputs, concatenated and incremented, to its outputs."""
    def __init__(self, *args): self.mem = {}
    def write(self, address, data):
        for i, b in enumerate(data): self.mem[address + i] = b
    def read(self, address, size): return bytes(self.mem.get(address + i, 0) for i in range(size))
    def launch(self, region):
        data = b''.join(self.read(row['address'], row['bytes']) for row in region['inputs'])
        data = bytes((b + 1) & 0xff for b in data)
        for row in region['outputs']:
            self.write(row['address'], data[:row['bytes']]); data = data[row['bytes']:]
    def wait(self, *args): pass
    def close(self): pass


def whole(offset, size): return dict(offset=offset, bytes=size, count=1, stride=0)


def staged(root, *, middle=b'\x02\x03\x04\x05', final=b'\x03\x04\x05\x06'):
    """x (4 bytes) -> two column slices into m -> one strided read of m -> f."""
    files = {'x.bin': b'\x01\x02\x03\x04', 'x-negative.bin': b'\x01\x02\x83\x04', 'm.bin': middle, 'f.bin': final}
    for name, data in files.items(): (root / name).write_bytes(data)
    values = [dict(id='x', bytes=4, file='x.bin'), dict(id='m', bytes=4, reference='m.bin'), dict(id='f', bytes=4, reference='f.bin')]
    window = dict(address=BASE, bytes=4096)
    def step(name, source, target, size=2):
        return dict(id=name, kind='device', program='x.bin', window=window,
                    inputs=[dict(id='i', address=BASE, bytes=size, source=dict(value=source[0], range=source[1]))],
                    outputs=[dict(id='o', address=BASE + 64, bytes=size, value=dict(id=target[0], range=target[1]))])
    columns = lambda first: dict(offset=first, bytes=1, count=2, stride=2)
    regions = [step('s0', ('x', columns(0)), ('m', columns(0))), step('s1', ('x', columns(1)), ('m', columns(1))),
               step('s2', ('m', None), ('f', None), size=4)]
    plan = dict(values=values, regions=regions, negative=dict(value='x', file='x-negative.bin'))
    write(root, dict(composed=plan))


def write(root, manifest):
    (root / 'manifest.json').write_text(json.dumps(manifest))
    names = sorted(p.name for p in root.iterdir() if p.name != 'SHA256SUMS')
    (root / 'SHA256SUMS').write_text(''.join(hashlib.sha256((root / n).read_bytes()).hexdigest() + '  ' + n + '\n' for n in names))


class StagedValueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'bundle'; self.root.mkdir(); staged(self.root)
        self.logs = Path(self.tmp.name) / 'logs'

    def run_plan(self, **kw):
        return composed.execute(self.root, self.logs, backend='protocol-test', transport_factory=CopyTransport, **kw)

    def test_recheck_rebuilds_values_from_saved_outputs_and_refuses_changes(self):
        self.run_plan()
        self.assertEqual(composed.recheck(self.root, self.logs), dict(
            regions=3, completed=3, output_slices=3, referenced_values=2, compared_nonzero=2, differing=[], all_zero_references=[]))
        recheck = [str(self.root), '--composed', '--recheck', '--logs', str(self.logs)]
        with patch('sys.stdout'): self.assertEqual(run_kit.main(recheck), 0)
        journal_path = self.logs / 'journal.json'; journal = json.loads(journal_path.read_text())
        # A saved output whose bytes differ from its journal hash is refused, not compared.
        (self.logs / 's1-output-0.bin').write_bytes(b'\x03\x07')
        with self.assertRaisesRegex(ValueError, 'saved output differs from its journal hash: s1/o'): composed.recheck(self.root, self.logs)
        # A consistent journal and output that differ from the reference are a numerical mismatch of the rebuilt value.
        journal['completed'][1]['outputs']['o']['after'] = sha(b'\x03\x07'); journal_path.write_text(json.dumps(journal))
        with self.assertRaisesRegex(composed.BoundaryError, 'recheck mismatch: value m'): composed.recheck(self.root, self.logs)
        with patch('sys.stdout'): self.assertEqual(run_kit.main(recheck), 1)

if __name__ == '__main__':
    unittest.main()
