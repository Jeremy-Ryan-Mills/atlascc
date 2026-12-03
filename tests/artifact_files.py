"""Artifact files for tests: the recorded TL100 programs and runs, read through the artifact store.

The repository holds only the manifests (artifacts/README.md). `path(NAME, PATH)` is an artifact's file, fetched into
the store on first use; it raises unittest.SkipTest when $ATLASCC_ARTIFACT_STORE is not set (so that tests never fill
the default store in the home directory) or when the file is in neither the store nor its locations. `isa(NAME)` is
the Merlin design of the artifact's isa_sha256. Call them in setUpClass or a test, not at import.
"""
import os
import unittest
from pathlib import Path

from atlascc.perf import artifacts


def path(name, rel=''):
    if not os.environ.get(artifacts.STORE_ENV):
        raise unittest.SkipTest(f'needs artifact files: set {artifacts.STORE_ENV} (artifacts/README.md)')
    try:
        return Path(artifacts.materialize(name, rel))
    except artifacts.Unavailable as error:
        raise unittest.SkipTest(str(error)) from None


def isa(name='k64-matmul'):
    found = artifacts.isa_source(name)
    if found is None:
        raise unittest.SkipTest(f'no Merlin design with the ISA digest of {name} here (set MERLIN_OOT_DESIGN or '
                                f'MERLIN_ROOT, and put merlin/src on PYTHONPATH)')
    return found
