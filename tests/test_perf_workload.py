"""FX work counts against torch's FlopCounterMode (a linear, attention and a Llama decoder layer), and the traffic of a
GEMM against its closed form. Needs torch; the Llama layer also needs transformers."""
import unittest

try:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode
except ImportError:
    torch = None

from atlascc.perf import traffic as traf
from atlascc.perf import workload as wl


def counted(module, *args):
    """(the tool's work, FlopCounterMode's MACs) of one module on these inputs, exported as `intensity pkg.mod:factory`
    exports it."""
    module = module.eval()
    work = wl.analyze(wl.export(module, args, {}, decompose=False))
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        module(*args)
    return work, counter.get_total_flops() // 2


@unittest.skipIf(torch is None, 'needs torch')
class WorkTests(unittest.TestCase):
    def test_linear(self):
        work, reference = counted(torch.nn.Linear(96, 80), torch.randn(40, 96))
        self.assertEqual(work['totals']['macs'], reference)
        self.assertEqual(reference, 40 * 96 * 80)
        self.assertEqual(work['totals']['padded_macs'], 64 * 96 * 96)       # M, K, N rounded up to the 32 tile
        self.assertEqual(work['totals']['vpu_ops'], {'binary': 40 * 80})     # the bias add
        self.assertEqual(work['unclassified'], {})

    def test_attention(self):
        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v)

        b, h, sq, skv, d = 2, 4, 24, 40, 16
        work, reference = counted(Attention(), torch.randn(b, h, sq, d), torch.randn(b, h, skv, d),
                                  torch.randn(b, h, skv, d))
        self.assertEqual(work['totals']['macs'], reference)
        self.assertEqual(reference, 2 * b * h * sq * skv * d)                # QK^T and PV
        scores = b * h * sq * skv                                            # scale, then softmax per score
        self.assertEqual(work['totals']['vpu_ops'], {'binary': 3 * scores, 'transcendental': scores,
                                                     'reduction': 2 * scores})

    def test_llama_decoder_layer(self):
        try:
            from transformers import DynamicCache, LlamaConfig
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
        except ImportError:
            self.skipTest('needs transformers')
        config = LlamaConfig(hidden_size=128, intermediate_size=352, num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=2, vocab_size=500)
        config._attn_implementation = 'sdpa'

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rotary, self.layer = LlamaRotaryEmbedding(config), LlamaDecoderLayer(config, 0)

            def forward(self, h, *kv):
                start = kv[0].shape[2] if kv else 0
                pos = torch.arange(start, start + h.shape[1]).unsqueeze(0).expand(h.shape[0], -1)
                cache = None
                if kv:
                    cache = DynamicCache(config=config)
                    cache.update(kv[0], kv[1], 0)
                out = self.layer(h, position_ids=pos, position_embeddings=self.rotary(h, pos), past_key_values=cache,
                                 use_cache=bool(kv))
                return out[0] if isinstance(out, tuple) else out

        kv = [torch.randn(2, 2, 40, 32) for _ in range(2)]
        for phase, args in (('prefill', (torch.randn(2, 24, 128),)), ('decode', (torch.randn(2, 1, 128), *kv))):
            with self.subTest(phase=phase):
                work, reference = counted(Layer(), *args)
                self.assertEqual(work['totals']['macs'], reference)
                self.assertEqual(work['unclassified'], {})

    def test_gemm_traffic_closed_form(self):
        m, k, n = 40, 96, 80
        work, _ = counted(torch.nn.Linear(k, n, bias=False), torch.randn(m, k))
        t = traf.traffic(work)
        w, x, y = n * k * 1, m * k * 2, m * n * 2           # E4M3 weight, BF16 activations (the atlas policy)
        self.assertEqual({name: t[name]['bytes'] for name in ('compulsory', 'unfused', 'vmem_estimate')},
                         {'compulsory': w + x + y, 'unfused': w + x + y,
                          'vmem_estimate': w + x + y})   # one node, fits VMEM
        self.assertEqual(traf.intensity(work, t)['compulsory']['flop_per_byte'], 2 * m * k * n / (w + x + y))

    def test_vmem_estimate_bounds(self):
        """Q_compulsory <= Q_vmem_estimate (a created graph output is written in both) and Q_vmem_estimate(B) <= B x Q_vmem_estimate(1)."""
        from atlascc.perf import models

        class Mlp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up, self.down = torch.nn.Linear(64, 256, bias=False), torch.nn.Linear(256, 64, bias=False)

            def forward(self, x):
                return self.down(torch.relu(self.up(x))), torch.zeros(32, 64)

        work, _ = counted(Mlp(), torch.randn(32, 64))
        budget = 20 * 1024                                   # the batch-1 intermediate (16 KiB) fits, batch 4 does not
        one = traf.traffic(work, budget)
        self.assertLessEqual(one['compulsory']['bytes'], one['vmem_estimate']['bytes'])
        four = traf.traffic(models.scale_batch(work, 4, budget), budget)
        self.assertLessEqual(four['compulsory']['bytes'], four['vmem_estimate']['bytes'])
        self.assertLessEqual(four['vmem_estimate']['bytes'], 4 * one['vmem_estimate']['bytes'])


if __name__ == '__main__':
    unittest.main()
