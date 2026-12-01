"""Require packaged and executed exactness evidence."""
import hashlib
import json
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise SystemExit(f'evidence check: {message}')


root = Path(sys.argv[1])
deployment = json.loads((root / 'deploy-status.json').read_text())
require(deployment['status'] == 'PACKAGED', 'deployment was not packaged')
if len(sys.argv) == 4:
    require(deployment['transport'] == sys.argv[3], 'unexpected deployment transport')
data = json.loads((root / 'check.json').read_text())
require(data['schema'] == 'atlas.model_check.v1' and data['status'] == 'PASS', 'model check did not pass')
require(data['byte_flip']['changed_byte_count'] == 1, 'expected a one-byte input mutation')

positive, negative = data['positive'], data['negative']
require(positive['result'] == 'EXACT', 'model did not report EXACT')
require(negative['result'] == 'MISMATCH' and negative['first_mismatch'] is not None,
        'model did not report MISMATCH')
require(any(row['mismatched_bytes'] > 0 for row in negative['outputs']), 'no output bytes differed')

for label, case in (('positive', positive), ('negative', negative)):
    require(case['launch_count'] > 0 and case['total_instructions'] > 0, f'{label} did not execute')
nonzero = False
outputs = positive['outputs']
require(outputs, 'no EXACT outputs')
for row in outputs:
    output = (root / 'exact' / 'positive' / row['path']).read_bytes()
    require(row['exact'] and len(output) == row['bytes'] > 0
            and hashlib.sha256(output).hexdigest() == row['sha256'] == row['expected_sha256'],
            'EXACT output length or digest differs')
    nonzero |= any(output)
require(nonzero, 'all-zero EXACT output')

log = Path(sys.argv[2]).read_text().splitlines()
markers = ['RUN SIM PASS']
# The JTAG simulator returns PASS only after executing and checking both ELFs.
# The DDR simulator also prints a verdict for each case.
if deployment['transport'] == 'spi':
    markers.extend(('POSITIVE EXACT', 'NEGATIVE MISMATCH'))
for marker in markers:
    require(any(line == marker or line.startswith(marker + ' ') for line in log),
            f'simulation did not report {marker}')
print(f"Model EXACT (nonzero output, {positive['launch_count']} launches), "
      f"MISMATCH ({negative['launch_count']} launches)")
