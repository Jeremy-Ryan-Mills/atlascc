"""The atlascc front door that setup.sh installs in .atlascc/bin, run by the venv's Python.

It runs the pinned atlascc unchanged, except that `atlascc setup-capture`, however it is spelled, accepts only the
exporter and reference checkouts that pass tools/intake.py. The pinned command would otherwise clone the whole
exporter when its root is missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intake  # noqa: E402
import atlas_mlir.torchao as torchao  # noqa: E402
from atlas_mlir.toolchain import ToolchainError  # noqa: E402

check = torchao.check


def validated_setup():
    root = torchao.source_root()
    try:
        intake.check("atlas-torchao", root)
        for path in torchao.reference_submodules(root):
            intake.check(Path(path).name, root / path)
    except intake.IntakeError as error:
        raise ToolchainError(f"{error}; run ./setup.sh, which fetches the exporter with its allowlist") from error
    check(root)
    return root


torchao.setup = validated_setup
from atlas_mlir.cli import main  # noqa: E402

sys.exit(main())
