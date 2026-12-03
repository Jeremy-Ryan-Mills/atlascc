"""Factories for the roofline gallery (examples/perf/gallery/make_gallery.sh), named as `gallery_kernels:<name>`.

A factory returns `(module, args)`; `atlascc perf intensity gallery_kernels:<name>` exports and counts it. The
TinyLlama decoder layer of the gallery is `tour_kernels:decoder_layer` (examples/perf/tour).

    gemm_MxKxN           x[M, K] @ W[K, N] for any M, K and N, for example `gallery_kernels:gemm_1x2048x5632` (a
                         decode GEMV) or `gallery_kernels:gemm_33x100x77` (no dimension a multiple of 32). W is a
                         parameter, so under the atlas dtype policy it is an E4M3 weight (1 B) and x and the output
                         are BF16 (2 B).
    siglip_block         one SigLIP encoder block as SmolVLA's vision tower runs it: 1024 patch tokens (a 512x512
                         image in 16x16 patches), width 768, 12 heads, MLP 3072 (needs transformers)
"""

import re

import torch


class MatMul(torch.nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n, k))

    def forward(self, x):
        return x @ self.weight.t()


def gemm(batch=1, m=64, k=256, n=512):
    shape = (m, k) if batch == 1 else (batch, m, k)
    return MatMul(k, n), (torch.randn(shape),)


def __getattr__(name):
    """`gemm_MxKxN` names a GEMM factory with those dimensions (PEP 562 module attribute)."""
    match = re.fullmatch(r'gemm_(\d+)x(\d+)x(\d+)', name)
    if not match:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    m, k, n = map(int, match.groups())

    def factory(batch=1):
        return gemm(batch, m, k, n)

    factory.__name__ = name
    return factory


def siglip_block(batch=1, tokens=1024):
    from transformers import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer
    config = SiglipVisionConfig(hidden_size=768, intermediate_size=3072, num_attention_heads=12, image_size=512,
                                patch_size=16)
    config._attn_implementation = 'sdpa'

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = SiglipEncoderLayer(config)

        def forward(self, x):
            out = self.layer(x, attention_mask=None)
            return out[0] if isinstance(out, tuple) else out

    return Block(), (torch.randn(batch, tokens, config.hidden_size),)
