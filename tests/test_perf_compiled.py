"""Compiled-program analysis of the recorded TL100 programs (through the artifact store): every DMA byte of the
TinyLlama run is attributed to a dispatch and equals the PMU's, and the K32 and K64 kernels load exactly what the
tiling formula expects."""
import unittest

from atlascc.perf import compiled as cp
from atlascc.perf import pmu
from artifact_files import isa, path

PMU_READ, PMU_WRITE = 3_910_139_904, 73_531_392
SEED_BYTES = 2 * 22 * 128 * 2048      # 2 phases x 22 layers x 64 output tiles x 2 seeded chunks x 2 KiB BF16


class TinyLlama(unittest.TestCase):
    def test_dma_bytes_equal_the_pmu(self):
        result = cp.analyze(path('tinyllama-tl100-tiles', 'compiled'), isa=isa())
        run = pmu.load(path('tinyllama-tl100-tiles', 'runs/tl100-20261202/uart.log'))
        self.assertEqual(result['check'], 'pass', result['problems'])
        self.assertEqual([r for r in cp.compare(result, run) if r['difference']], [])
        d = cp.dispatches(result=result, measurement=run)
        self.assertEqual(d['check'], 'pass', d['problems'])
        tiles = [t for g in d['groups'] for t in g['tiles'].values()]
        self.assertEqual((sum(t['read'] for t in tiles), sum(t['write'] for t in tiles)), (PMU_READ, PMU_WRITE))
        roles = {k: sum(t['roles'][k] for t in tiles) for k in cp.ROLES}
        self.assertEqual((roles['A'] + roles['B'] + roles['seed'], roles['C'], roles['seed']),
                         (PMU_READ, PMU_WRITE, SEED_BYTES))
        device = d['totals']['device']
        self.assertEqual((device['measured']['difference'], device['dispatches'], device['launches']), (0, 396, 35904))


class Kernels(unittest.TestCase):
    def test_expected_loads_equal_compiled(self):
        for name, k in (('k32-matmul', 32), ('k64-matmul', 64)):
            with self.subTest(kernel=name):
                result = cp.analyze(path(name, 'compiled'), isa=isa())
                d = cp.dispatches(result=result, measurement=pmu.load(path(name, 'runs/tl100-20261201/receipt.json')))
                self.assertEqual(d['check'], 'pass', d['problems'])
                (g,) = d['groups']
                self.assertEqual(g['gemms'], [{'batch': 1, 'm': 32, 'k': k, 'n': 32}])
                self.assertEqual(g['bytes']['expected'], g['bytes']['compiled'])
                self.assertEqual(g['bytes']['compiled'], 2 * 32 * k + 2 * 32 * 32)
                for role in ('A', 'B', 'C'):
                    self.assertEqual(g['loads'][role]['actual'], g['loads'][role]['expected'], role)
                self.assertEqual(d['totals']['device']['measured']['difference'], 0)


if __name__ == '__main__':
    unittest.main()
