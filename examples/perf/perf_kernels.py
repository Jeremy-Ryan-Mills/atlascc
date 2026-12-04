"""Small modules for `atlascc perf intensity`, named as `perf_kernels:<factory>` targets (examples/perf on PYTHONPATH).

A factory returns `(module, args)`; `atlascc perf intensity` exports and counts it. A factory with a `batch`
parameter can be exported at batch B (`--batch B`); the K32/K64 kernels have fixed shapes.

    matmul         x[B, 64, 256] @ W[256, 512]: one GEMM with a weight
    decoder_layer  one Llama decoder layer at TinyLlama-1.1B width (needs transformers)
    k32, k64       the GEMMs of the recorded TL100 kernel runs (artifacts k32-matmul and k64-matmul): one 32x32x32
                   matmul, and a 32x64x32 matmul (two K steps)
"""

import torch


class MatMul(torch.nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n, k))

    def forward(self, x):
        return x @ self.weight.t()


def matmul(batch=1, m=64, k=256, n=512):
    return MatMul(k, n), (torch.randn(batch, m, k),)


def decoder_layer(batch=1, seq=32):
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
    config = LlamaConfig(hidden_size=2048, intermediate_size=5632, num_attention_heads=32, num_key_value_heads=4,
                         num_hidden_layers=1, vocab_size=32000)
    config._attn_implementation = 'sdpa'

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = LlamaDecoderLayer(config, 0)
            self.rope = LlamaRotaryEmbedding(config)

        def forward(self, x):
            position = torch.arange(x.shape[1]).unsqueeze(0).expand(x.shape[0], -1)
            out = self.layer(x, position_embeddings=self.rope(x, position), position_ids=position)
            return out[0] if isinstance(out, tuple) else out

    return Layer(), (torch.randn(batch, seq, config.hidden_size),)


def k32():
    return MatMul(32, 32), (torch.randn(32, 32),)


def k64():
    return MatMul(64, 32), (torch.randn(32, 64),)
