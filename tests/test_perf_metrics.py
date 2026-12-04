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
                                 traffic=dict(cls.work['traffic'], program=compiled['traffic']['program']),
                                 comparison=cp.compare(compiled, cls.measurement))
        cls.m = {k: v['value'] for k, v in cls.result['metrics'].items()}

    def test_headline(self):
        self.assertEqual(round(self.m['mfu'] * 100, 4), 0.0049)
        self.assertEqual(round(self.m['mfu_atlas'] * 100, 4), 0.0424)
        self.assertEqual(round(self.m['core.dma_fence_stall'] * 100, 2), 99.31)
        self.assertEqual(self.result['metrics']['mfu_atlas']['window'], 'C_atlas')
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
        for name in ('mfu', 'hfu', 'mfu_atlas'):
            self.assertEqual(r['metrics'][name]['status'], 'inconsistent', name)


class Bounds(unittest.TestCase):
    """No run needed: a window without work, the evidence vocabulary, and the roofline drawn from the bounds."""

    def test_zero_work_window_is_unavailable(self):
        work = {'workload': {}, 'totals': {'macs': 0, 'padded_macs': 0, 'vpu_ops': {}}}
        traffic = {'compulsory': {'bytes': 2048, 'read_bytes': 1024, 'write_bytes': 1024, 'kind': 'counted'}}
        r = mx.evaluate(plat.load('tl100'), work=work, traffic=traffic)
        self.assertEqual(r['metrics']['attainable_utilization']['status'], 'unavailable')
        self.assertEqual([k for k in r['attainable'] if k.startswith('compulsory@')], [])
        self.assertIn('compulsory@link_framed', r['attainable_unavailable'])

    def test_unknown_evidence_raises(self):
        self.assertEqual(mx._kind({'counted', 'derived', 'measured'}), 'measured')
        with self.assertRaises(ValueError):
            mx._kind({'counted', 'theoretical'})

    def test_roofline_points_sit_at_their_bounds(self):
        from atlascc.perf import roofline as rl
        work, p = json.loads(WORK.read_text()), plat.load('tl100')
        self.assertTrue(all(r['scope'] == 'dram' for r in rl.ceilings(p)['memory']))
        data = rl.data(p, rl.points_from_work(work, work['traffic'], 'window', ('compulsory_per_phase',
                                                                                'vmem_estimate'), platform=p))
        att = mx.attainable(p, mx.context(p, work=work, traffic=work['traffic'], census=work['census']))
        roof = next(r for r in data['memory'] if r['name'] == data['primary_roof'])
        peak = data['compute'][0]['flop_per_cycle']
        for point in data['points']:
            bound = att[f'{point["traffic"]}@{roof["bounds"]}']
            self.assertAlmostEqual(point['attainable_flop_per_cycle'], peak * bound['utilization'], delta=1e-12)
            self.assertLessEqual(point['attainable_flop_per_cycle'], point['intensity'] * roof['bytes_per_cycle'])

    def test_counted_terms_match_npu_model(self):
        """The program's per-MXU port term (compute, weight push and pop at 32 cycles) against npu_model's."""
        launch = {'launches': 1, 'vpu': 0, 'vload': 0, 'vstore': 0, 'xlu': 0, 'instructions': 300, 'read': 0, 'write': 0,
                  'dma_commands': 0, 'dma_waits': 0, 'mxu0': 0, 'mxu1': 64 * 32768, 'mxu0_ports': {},
                  'mxu1_ports': {'compute': 63, 'weight': 63, 'push_bf16': 1, 'pop_bf16': 1}}
        census = {'W_executed': 64 * 32768, 'launch_profile': [launch]}
        for cycles, status in ((2048, 'pass'), (2016, 'fail')):
            run = pmu.measurement('npu-model', platform='npu-model', cycles=5000,
                                  speed_of_light={'resources': [{'name': 'MXU1', 'cycles': cycles}]})
            checks = mx.evaluate(plat.load('npu-model'), census=census, measurement=run)['consistency']['checks']
            self.assertEqual([c['status'] for c in checks if c['name'] == 'counted MXU1 = npu_model MXU1'], [status])


if __name__ == '__main__':
    unittest.main()
