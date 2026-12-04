"""The MLIR frontend counts the same work and bytes as the FX frontend: on a fixture and, when its deploy-source is
here, on the TinyLlama TL100 decode step (in the Merlin checkout, or ATLASCC_PERF_TINYLLAMA_DECODE; loading it needs
atlas-torchao). Needs xdsl and torch."""
import os
import unittest
from pathlib import Path

from atlascc.perf import artifacts
from atlascc.perf import compiled as cp
from atlascc.perf import mlir as pm
from atlascc.perf import models
from atlascc.perf import workload as wl

try:
    import torch
except ImportError:
    torch = None
try:
    pm._parser()
    PARSER = True
except pm.MlirError:
    PARSER = False

FIXTURES = Path(__file__).parent / 'fixtures' / 'perf' / 'mlir'
TINYLLAMA_DECODE = Path(os.environ.get('ATLASCC_PERF_TINYLLAMA_DECODE') or
                        artifacts.merlin_root() / 'out/experiments/atlas/tl100/tinyllama-cpu-order/deploy-source/decode')
SAME = ('W_model', 'W_padded', 'V_model.binary', 'V_model.unary', 'V_model.transcendental', 'V_model.reduction',
        'Q_compulsory')


@unittest.skipUnless(PARSER and torch, 'needs xdsl and torch')
class FxEqualsMlirTests(unittest.TestCase):
    def test_fixture(self):
        class Matmuls(torch.nn.Module):          # tests/fixtures/perf/mlir/matmul.mlir: x @ w and x @ wt^T
            def __init__(self):
                super().__init__()
                self.w, self.wt = torch.nn.Parameter(torch.randn(100, 70)), torch.nn.Parameter(torch.randn(70, 100))

            def forward(self, x):
                return x @ self.w, x @ self.wt.T

        fx = wl.analyze(wl.export(Matmuls().eval(), (torch.randn(40, 100),), {}, decompose=False), policy='captured')
        mlir = pm.analyze_mlir(FIXTURES / 'matmul.mlir', policy='captured')
        rows = {r['quantity']: r for r in pm.compare(fx, mlir)}
        for key in SAME:
            self.assertEqual(rows[key]['fx'], rows[key]['mlir'], key)
        self.assertEqual((rows['W_model']['fx'], rows['Q_compulsory']['fx']), (2 * 40 * 100 * 70,
                                                                               4 * (4000 + 2 * 7000 + 2 * 2800)))

    @unittest.skipUnless((TINYLLAMA_DECODE / 'model.pt2').is_file() and
                         (TINYLLAMA_DECODE / 'model2mlir' / 'model.mlir').is_file(),
                         'TinyLlama decode deploy-source (model.pt2, model2mlir/model.mlir) not present')
    def test_tinyllama_decode(self):
        if models._register_atlas_ops() is None:
            self.skipTest(f'loading the deployed graph needs atlas-torchao: {models.ATLAS_TORCHAO_HINT}')
        fx = models.analyze_graph(TINYLLAMA_DECODE / 'model.pt2')
        mlir = pm.analyze_mlir(TINYLLAMA_DECODE / 'model2mlir' / 'model.mlir')
        rows = {r['quantity']: r for r in pm.compare(fx, mlir)}
        for key in ('W_model', 'W_padded', 'V_model.transcendental', 'V_model.reduction', 'Q_compulsory',
                    'Q_vmem_estimate'):
            self.assertEqual(rows[key]['fx'], rows[key]['mlir'], key)
        self.assertEqual(mlir['unclassified'], {})
        for name, layer in fx['layers'].items():
            self.assertEqual(mlir['layers'][name]['macs'], layer['macs'], name)
        census_fx, census_mlir = cp.graph_census([(fx, 1)]), cp.graph_census([(mlir, 1)])
        for key in ('W_model_atlas', 'W_model_host', 'W_executed'):
            self.assertEqual(census_fx[key], census_mlir[key], key)
        # the remaining differences are the decompositions model2MLIR makes (silu, mean) and FX's same-dtype copies
        explained = {'aten.to.dtype', 'atlas.quantize_act.default', 'aten.softmax.int', 'aten.silu.default',
                     'aten.mean.dim'}
        self.assertLessEqual({r['fx_op'] for r in pm.explain(fx, mlir)}, explained)


if __name__ == '__main__':
    unittest.main()
