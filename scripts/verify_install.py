"""Verify the installed compiler and its pinned exporter."""
import os
import subprocess
import sys
from pathlib import Path

from atlas_mlir.provenance import environment_record
from atlas_mlir.torchao import activate
from exporter import atlas_fx_ops

if not Path(atlas_fx_ops.__file__).is_relative_to(sys.prefix):
    raise SystemExit('atlas-torchao operators must be importable from the compiler installation')
root = Path(os.environ['ATLASCC_SOURCE_ROOT'])
atlas_source = Path(os.environ['ATLAS_ROOT'])
revision = (atlas_source / 'SOURCE_REVISION').read_text().strip()
if atlas_source != Path(os.environ['ATLASCC_INSTALL_ROOT']) / 'atlas-source':
    raise SystemExit('unexpected Atlas compiler source directory')
if Path(os.environ['ATLAS_TORCHAO_ROOT']) != root / 'sources/atlas-torchao':
    raise SystemExit('unexpected atlas-torchao source directory')
exporter = activate()
print(f"atlas-torchao {exporter['revision']}")
for name in ('atlas-opt', 'atlas-emit'):
    subprocess.run([name, '--help'], check=True, stdout=subprocess.DEVNULL)
record = environment_record(capture=True)
if record['atlas-torchao']['revision'] != exporter['revision']:
    raise SystemExit('atlas-torchao checkout and compiler provenance revisions differ')
if record['atlas']['revision'] != revision:
    raise SystemExit('Atlas compiler source and wheel revisions differ')
