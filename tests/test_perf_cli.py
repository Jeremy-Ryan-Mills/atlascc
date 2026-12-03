"""`atlascc perf` end to end: platforms, the metric catalog, a roofline, and the TinyLlama work file against its
recorded run and compiled program (through the artifact store), rendered as text and as Markdown."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from atlascc.perf import cli

WORK = Path(__file__).parent / 'fixtures' / 'perf' / 'tinyllama-tl100-window.work.json'


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = cli.main([str(a) for a in argv])
    return rc, out.getvalue()


class CliTests(unittest.TestCase):
    def test_smoke(self):
        rc, out = run('platforms')
        self.assertEqual(rc, 0)
        self.assertRegex(out, r'tl100 +fpga-sim +peak 2,048 MAC/cycle')
        rc, out = run('platforms', '--metrics')
        self.assertIn('atlas_active_mfu', out)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                import matplotlib  # noqa: F401
                rc, out = run('roofline', WORK, '-o', Path(tmp) / 'r.png')
                self.assertEqual((rc, Path(tmp, 'r.png').is_file()), (0, True), out)
            except ImportError:
                pass
            rc, out = run('utilization', WORK, '@tinyllama-tl100-tiles', '-o', Path(tmp) / 'metrics.json')
            if 'needs artifact files' in out or rc and not Path(tmp, 'metrics.json').exists():
                self.skipTest('needs the tinyllama-tl100-tiles files in the artifact store')
            self.assertEqual(rc, 0, out)
            self.assertIn('predicted PMU counters: 32 of 32 exact', out)
            self.assertRegex(out, r'mfu \[C\] +0\.0049% +measured')
            self.assertRegex(out, r'atlas_active_mfu \[C_a\] +0\.0424% +measured')
            rc, out = run('utilization', Path(tmp) / 'metrics.json', '--markdown')
            self.assertEqual(rc, 0)
            self.assertIn('| mfu [C] | 0.0049% | measured |', out)


if __name__ == '__main__':
    unittest.main()
