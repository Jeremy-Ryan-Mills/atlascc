"""artifacts/: the repository holds only manifests and run.json, and `check` validates every manifest whether or not
its files are here, and their hashes and runs where they are (through the artifact store)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from atlascc.perf import artifacts
from artifact_files import path

ARTIFACTS = Path(__file__).parents[1] / 'artifacts'
NAMES = {'k32-matmul', 'k64-matmul', 'tinyllama-tl100-tiles', 'tl100-dma-probe', 'tl100-dma-probe-d1d3',
         'tl100-dma-probe-sweep', 'tl100-pmu-check', 'tl100-resident-kernels'}


class ManifestTests(unittest.TestCase):
    def test_manifests_check_clean_without_the_files(self):
        for p in ARTIFACTS.rglob('*'):
            if p.is_file():
                self.assertRegex(p.relative_to(ARTIFACTS).as_posix(),
                                 r'^(README\.md|[a-z0-9-]+/artifact\.json|[a-z0-9-]+/runs/[^/]+/run\.json)$')
        self.assertEqual(set(artifacts.names()), NAMES)
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.dict(os.environ, {artifacts.STORE_ENV: empty, 'MERLIN_ROOT': str(Path(empty, 'none'))}):
            result = artifacts.check()
        self.assertEqual({n: r['problems'] for n, r in result.items() if r['problems']}, {})
        self.assertEqual(result['k64-matmul']['unavailable'], [f['path'] for f in artifacts.load('k64-matmul')['files']])

    def test_recorded_files_check_clean(self):
        for name in sorted(NAMES - {'tinyllama-tl100-tiles'}):        # TinyLlama's ELF alone is 1.3 GB
            with self.subTest(artifact=name):
                path(name)                                            # fetched into the store, or skipped
                result = artifacts.examine(name)
                self.assertEqual((result['problems'], result['unavailable']), ([], []))


if __name__ == '__main__':
    unittest.main()
