"""Write a small atlas-torchao bundle, Linear(32, 32) plus ReLU in BF16 with FP8 weights, to OUT_DIR.

Usage: python examples/export_k32.py OUT_DIR   (after source ./activate; OUT_DIR must not exist)

It uses the pinned atlas-torchao exporter that setup.sh fetched. Every prerequisite is checked, and a missing
one is an error, never a skip.
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate

PINNED_TORCH = "2.11.0+cpu"


class LinearRelu(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 32, bias=True)

    def forward(self, x):
        return torch.relu(self.linear(x))


def build32():
    return LinearRelu(32).to(torch.bfloat16)


def build64():
    return LinearRelu(64).to(torch.bfloat16)


def main(root, width=32):
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(f"export_k32: needs torch {PINNED_TORCH}, found {torch.__version__}; run ./setup.sh")
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    cases = [(torch.randn(32, width, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    factory = {32: build32, 64: build64}[width]
    result = export_module(factory, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    manifest = json.loads((root / "export/manifest.json").read_text())
    fresh = json.loads((root / "fx/fresh_process_verification.json").read_text())
    fx_manifest = json.loads((root / "fx/fx_manifest.json").read_text())
    checks = {
        "bundle verification": result["ok"] and result == json.loads((root / "verify_bundle.json").read_text()),
        "fresh-process capture": fresh["status"] == "passed" and fresh["cases"] == len(cases),
        "FP8 codes and scales preserved": fresh["code_scale_bytes_preserved"] and fresh["all_outputs_byte_identical"],
        "capture names this export": fx_manifest["provenance"]["export_manifest_sha256"]
        == hashlib.sha256((root / "export/manifest.json").read_bytes()).hexdigest(),
        "factory source recorded": manifest["model"]["factory_source_sha256"]
        == hashlib.sha256(inspect.getsource(factory).encode()).hexdigest(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("export_k32: failed " + ", ".join(failed))
    make_bundle_manifest(root)
    print(f"export_k32: wrote {root}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) == 3 else 32)
