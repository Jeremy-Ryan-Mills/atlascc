"""Metrics on the recorded TL100 TinyLlama run (its committed work file, its compiled program and its UART log through
the artifact store): the headline numbers, two identities the run must satisfy, and a refused inconsistent input."""
import json
import unittest
from pathlib import Path

from atlascc.perf import compiled as cp
from atlascc.perf import metrics as mx
from atlascc.perf import platform as plat
from atlascc.perf import pmu
from artifact_files import isa, path

WORK = Path(__file__).parent / 'fixtures' / 'perf' / 'tinyllama-tl100-window.work.json'


class TinyLlamaRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """The window as `utilization WORK @tinyllama-tl100-tiles` evaluates it."""
        cls.work = json.loads(WORK.read_text())
        cls.measurement = pmu.load(path('tinyllama-tl100-tiles', 'runs/tl100-20261202/uart.log'))
        compiled = cp.analyze(path('tinyllama-tl100-tiles', 'compiled'), isa=isa())
        census, problems = cp.merge_census(cls.work['census'], compiled)
        assert not problems, problems
        cls.result = mx.evaluate(plat.load('tl100'), work=cls.work, census=census, measurement=cls.measurement,
                                 traffic=dict(cls.work['traffic'], issued=compiled['traffic']['issued']),
                                 comparison=cp.compare(compiled, cls.measurement))
        cls.m = {k: v['value'] for k, v in cls.result['metrics'].items()}

    def test_headline(self):
        self.assertEqual(round(self.m['mfu'] * 100, 4), 0.0049)
        self.assertEqual(round(self.m['atlas_active_mfu'] * 100, 4), 0.0424)
        self.assertEqual(round(self.m['core.dma_fence_stall'] * 100, 2), 99.31)
        self.assertEqual(self.result['metrics']['atlas_active_mfu']['window'], 'C_a')
        self.assertEqual(self.result['metrics']['mfu']['kind'], 'measured')

    def test_the_run_is_consistent(self):
        checks = self.result['consistency']['checks']
        self.assertEqual([c for c in checks if c['status'] == 'fail'], [])
        names = {c['name'] for c in checks}
        # every PMU identity holds, and the compiled program predicts each count of the run exactly
        self.assertIn('PMU identity lsu.vload_active_cycles = 34 x lsu.vload_commands', names)
        self.assertIn('compiled program predicts dma.read.bytes_completed', names)
        self.assertEqual(self.result['problems'], [])

    def test_another_run_is_refused(self):
        k32 = pmu.load(path('k32-matmul', 'runs/tl100-20261201/receipt.json'))
        r = mx.evaluate(plat.load('tl100'), work=self.work, traffic=self.work['traffic'], census=self.work['census'],
                        measurement=k32)
        self.assertIn('inconsistent: mxu1 census work against the PMU: the census issues 1,903,616 matmuls on mxu1',
                      r['problems'][0])
        for name in ('mfu', 'hfu', 'atlas_active_mfu'):
            self.assertEqual(r['metrics'][name]['status'], 'inconsistent', name)


if __name__ == '__main__':
    unittest.main()
