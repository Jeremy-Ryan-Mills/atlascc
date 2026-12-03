"""Run logs: the source is detected from the log (FireSim on an FPGA, metasimulation, RTL simulation, the board) and a
run on another bitstream (AGFI) is refused. The FireSim log is the recorded TinyLlama run, through the artifact store;
the others are short texts with the lines detection reads."""
import tempfile
import unittest
from pathlib import Path

from atlascc.perf import runlog
from artifact_files import path

TL100_AGFI = 'agfi-01801609946571cda'
METASIM_LOG = """Chronologic VCS simulator copyright 1991-2023
+permissive +fesvr-step-size=128 +permissive-off merlin-tl100-k64-chip.elf
FireSim fingerprint: 0x46697265
Commencing simulation.
ATLAS STATUS 0 CYCLES 456002
ATLAS COMPLETE
"""
VCS_LOG = """Chronologic VCS simulator copyright 1991-2023
ATLAS STATUS 0 CYCLES 4242
ATLAS COMPLETE
$finish called from file "generated-src/chipyard.harness.TestHarness.TetheredEE290Config/gen-collateral/TestDriver.v".
"""
VERILATOR_LOG = """%Warning: System has stack size 8192 kb which may be too small; suggest 'ulimit -c 25692'
ATLAS STATUS 0 CYCLES 99379
ATLAS COMPLETE
- generated-src/chipyard.harness.TestHarness.EE290SimConfig/gen-collateral/TestDriver.v:158: Verilog $finish
"""
BOARD_LOG = 'Penguin26 bring-up\nATLAS STATUS 0 CYCLES 98765\nATLAS COMPLETE\n'


class RunlogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text, name='run.log'):
        (Path(self.tmp.name) / name).write_text(text)
        return Path(self.tmp.name) / name

    def test_source_detection(self):
        for text, source, simulator, platform in ((METASIM_LOG, 'firesim-metasim', 'vcs', 'tl100'),
                                                  (VCS_LOG, 'rtl-sim', 'vcs', 'tl100-rtl'),
                                                  (VERILATOR_LOG, 'rtl-sim', 'verilator', 'tl100-rtl')):
            with self.subTest(source=source, simulator=simulator):
                r = runlog.check(self.write(text))
                self.assertEqual((r['source']['id'], r['source']['simulator'], r['platform']),
                                 (source, simulator, platform))
                self.assertTrue(r['usable'])
        board = self.write(BOARD_LOG)
        self.assertIsNone(runlog.check(board)['source']['id'])           # a board log has no banner: name it
        self.assertEqual(runlog.check(board, source='board')['platform'], 'board')

    def test_firesim_fpga_log_and_another_bitstream(self):
        log = path('tinyllama-tl100-tiles', 'runs/tl100-20261202/uart.log')
        found = runlog.detect(log.read_text(errors='replace'))
        self.assertEqual((found['source'], found['agfi']), ('firesim-fpga', TL100_AGFI))
        r = runlog.check(log)
        self.assertEqual((r['platform'], r['usable'], r['pmu']['found']), ('tl100', True, 228))
        other = self.write(log.read_text(errors='replace').replace(TL100_AGFI, 'agfi-0123456789abcdef0'), 'other.uartlog')
        r = runlog.check(other, platform='tl100')
        self.assertIn(f'AGFI agfi-0123456789abcdef0 in the run, {TL100_AGFI} in platform tl100\'s bitstream: the run is '
                      f'not on tl100', r['problems'])
        self.assertFalse(r['usable'])
        with self.assertRaisesRegex(ValueError, 'agfi-0123456789abcdef0'):
            runlog.measurement(other, 'tl100')


if __name__ == '__main__':
    unittest.main()
