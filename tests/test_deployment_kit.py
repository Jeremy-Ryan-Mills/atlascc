"""Atlascc preflight against published deployment fixtures."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from atlascc import preflight, run
from atlas_mlir.deploy import Refusal
from test_chiprunner_inputs import published_out
from test_deployment_run_staged import staged_out

class KitTests(unittest.TestCase):
    def test_completion_is_required_and_interrupt_never_publishes_it(self):
        for staged in (False, True):
            with self.subTest(staged=staged), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                if staged:
                    staged_out(out)
                else:
                    published_out(out)
                with self.assertRaisesRegex(Refusal, 'preflight'):
                    run.execute(out, simulate=True)
                def interrupt(*args):
                    self.assertFalse((out / 'jtag-ready.json').exists())
                    with self.assertRaisesRegex(Refusal, 'preflight'):
                        run.execute(out, simulate=True)
                    raise KeyboardInterrupt
                with patch.object(preflight, 'dry_preflight', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    preflight.deployment_preflight(out)
                self.assertFalse((out / 'jtag-ready.json').exists())

    def test_receipt_is_bound_to_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            published_out(out)
            preflight.deployment_preflight(out)
            preflight.require_ready(out)
            with (out / 'kit/SHA256SUMS').open('a') as stream:
                stream.write('changed\n')
            with self.assertRaisesRegex(Refusal, 'preflight'):
                preflight.require_ready(out)
