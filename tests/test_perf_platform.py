"""Platform facts are read from their RTL sources, and a recorded value that differs from its source is refused.

Needs the RTL the bitstream was built from (the cache `platforms --fetch` fills, or ATLASCC_RTL_ARCHIVE); skips without it.
"""
import json
import tempfile
import unittest
from pathlib import Path

from atlascc.perf import platform as plat

MISSING = [e['id'] for e in plat.sources_manifest()['files'] if plat.resolve(e)['text'] is None]


@unittest.skipIf(MISSING, f'needs RTL sources not available here ({", ".join(MISSING[:2])}): set ATLASCC_RTL_ARCHIVE '
                          'or run atlascc perf platforms --fetch')
class PlatformTests(unittest.TestCase):
    def test_every_rtl_fact_is_read_from_its_source(self):
        for name in plat.names():
            with self.subTest(platform=name):
                p, problems = plat.read(name)
                self.assertEqual(problems, [])
                for key, fact in p['facts'].items():
                    self.assertNotEqual(fact.get('status'), plat.RECORDED, key)
                    if fact.get('rtl'):
                        self.assertIn(fact['read_from']['from'], ('checkout', 'cache', 'archive'), key)
        tl100 = plat.load('tl100')
        self.assertEqual(plat.value(tl100, 'vmem.bytes'), 1572864)                       # ScalarCore.scala
        self.assertEqual(plat.derived(tl100)['mxu.peak_macs_per_cycle']['value'], 2048)  # 2 MXUs of 32 x 32
        self.assertAlmostEqual(plat.derived(tl100)['dram.link_read_bytes_per_cycle']['value'], 0.2133, places=4)

    def test_a_recorded_value_that_differs_from_its_source_is_refused(self):
        data = json.loads((plat.PLATFORM_DIR / 'tl100.json').read_text())
        data['facts']['vmem.bytes']['value'] = 1048576
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tl100.json'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(plat.PlatformError, r'vmem\.bytes: platform says 1048576, source says 1572864 '
                                                            r'\(atlas-npu/src/main/scala/atlas/scalar/ScalarCore\.scala'):
                plat.load(path)


if __name__ == '__main__':
    unittest.main()
