"""Authentication without executing the fixture binary or opening a transport."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from atlascc.runner import preflight


def sha(data):
    return hashlib.sha256(data).hexdigest()


class CondaBuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prefix = self.root / 'fresh-prefix'
        self.binary = self.prefix / 'bin/openocd'
        self.binary.parent.mkdir(parents=True)
        self.cache = self.root / 'package'
        (self.cache / 'info').mkdir(parents=True)
        (self.cache / 'bin').mkdir()
        self.placeholder = '/build/' + 'p' * 150
        self.raw = b'ELF\0' + self.placeholder.encode() + b'/lib\0TAIL'
        (self.cache / 'bin/openocd').write_bytes(self.raw)
        self.path = dict(_path='bin/openocd', path_type='hardlink', file_mode='binary',
                         prefix_placeholder=self.placeholder, sha256=sha(self.raw), size_in_bytes=len(self.raw))
        info = {'index.json': json.dumps(dict(name='openocd', version='0.12.0', build='test_0', subdir='linux-64')).encode(),
                'paths.json': json.dumps(dict(paths=[self.path], paths_version=1)).encode()}
        for name, data in info.items():
            (self.cache / 'info' / name).write_bytes(data)
        self.build = dict(sha256='0'*64, banner='Open On-Chip Debugger fixture', package='fixture',
                          conda=dict(sha256='1'*64, record='openocd-0.12.0-test_0.json',
                                     index_sha256=sha(info['index.json']), paths_sha256=sha(info['paths.json'])))
        self.installed = (b'ELF\0' + str(self.prefix).encode() + b'/lib\0' +
                          b'\0' * (len(self.placeholder.encode()) - len(str(self.prefix).encode())) + b'TAIL')
        self.binary.write_bytes(self.installed)
        self.binary.chmod(0o755)
        self.receipt = dict(name='openocd', version='0.12.0', build='test_0', subdir='linux-64', sha256='1'*64,
                            link=dict(source=str(self.cache)),
                            paths_data=dict(paths=[dict(self.path, sha256_in_prefix=sha(self.installed))]))
        (self.prefix / 'conda-meta').mkdir()
        self.write_receipt()

    def write_receipt(self):
        (self.prefix / 'conda-meta' / self.build['conda']['record']).write_text(json.dumps(self.receipt))

    def bench(self):
        with patch.object(preflight, 'openocd_builds', return_value=[self.build]), \
             patch.object(preflight.subprocess, 'run') as run, \
             patch.object(preflight, 'listing') as listing:
            run.return_value.returncode = 0
            run.return_value.stdout = self.build['banner']
            run.return_value.stderr = ''
            listing.return_value.returncode = 1
            listing.return_value.stdout = ''
            try:
                preflight.bench(str(self.binary), '/dev/fixture')
            except ValueError:
                run.assert_not_called()
                raise

    def test_relocated_binary_at_new_prefix_passes(self):
        self.assertNotEqual(sha(self.raw), sha(self.installed))
        self.bench()

    def test_modified_binary_refuses_even_with_updated_receipt(self):
        self.binary.write_bytes(self.installed + b'tampered')
        self.receipt['paths_data']['paths'][0]['sha256_in_prefix'] = sha(self.binary.read_bytes())
        self.write_receipt()
        with self.assertRaises(ValueError):
            self.bench()

    def test_different_package_refuses(self):
        self.receipt['sha256'] = '2'*64
        self.write_receipt()
        with self.assertRaises(ValueError):
            self.bench()

    def test_changed_cache_and_relocation_metadata_refuse(self):
        for name in ('info/index.json', 'info/paths.json', 'bin/openocd'):
            with self.subTest(name=name):
                p = self.cache / name
                original = p.read_bytes()
                p.write_bytes(original + b' ')
                with self.assertRaises(ValueError):
                    self.bench()
                p.write_bytes(original)
        self.receipt['paths_data']['paths'][0]['prefix_placeholder'] = '/forged'
        self.write_receipt()
        with self.assertRaises(ValueError):
            self.bench()

    def test_exact_digest_still_passes_without_conda_evidence(self):
        self.build['sha256'] = sha(self.installed)
        (self.prefix / 'conda-meta' / self.build['conda']['record']).unlink()
        self.bench()

    def test_malformed_conda_pin_refuses_table(self):
        for pin in (None, {}, dict(self.build['conda'], record='../escape.json'),
                    dict(self.build['conda'], paths_sha256='bad'), dict(self.build['conda'], extra='x')):
            with self.subTest(pin=pin), patch.object(preflight, 'read_bytes',
                    return_value=json.dumps([dict(self.build, conda=pin)]).encode()):
                with self.assertRaisesRegex(ValueError, 'malformed OpenOCD build table'):
                    preflight.openocd_builds()

    @unittest.skipUnless(os.environ.get('ATLAS_TEST_OPENOCD_RELOCATED'), 'select a relocated pinned Linux package')
    def test_real_pinned_linux_package_at_second_prefix(self):
        binary = Path(os.environ['ATLAS_TEST_OPENOCD_RELOCATED'])
        build = preflight.authenticate_openocd(binary)
        self.assertEqual(build['package'], 'conda-forge linux-64 openocd-0.12.0-h6376dc9_0')
        self.assertNotEqual(sha(binary.read_bytes()), build['sha256'])
