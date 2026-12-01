"""Offline ladder control tests. These do not qualify hardware."""
import contextlib
import dis
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from atlascc import run as runner
from atlas_mlir.deploy import Refusal
from atlascc.preflight import deployment_preflight
from atlascc.runner import run_kit, check_rung


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        from test_chiprunner_inputs import published_out
        published_out(self.root)
        deployment_preflight(self.root)

    def test_public_lifecycle_cancellation_before_transfer(self):
        from test_chiprunner_live_steps import step_plan
        manifest = step_plan(self.root / 'kit')
        original = runner._Stop.lifecycle
        phases = []

        def lifecycle(stop, session, phase):
            original(stop, session, phase)
            phases.append(phase)
            if phase == 'opening':
                os.kill(os.getpid(), signal.SIGTERM)

        with patch.object(runner._Stop, 'lifecycle', lifecycle):
            self.live_step_rung(manifest, 'stopped by SIGTERM')
        self.assertEqual(phases, ['opening', 'closed'])

    def test_signal_during_live_step_cleanup_is_queued(self):
        from test_chiprunner_live_steps import step_plan
        manifest = step_plan(self.root / 'kit')
        terminal = self.live_step_rung(manifest, 'positive: runner stopped by SIGTERM',
                                      during_close=lambda: os.kill(os.getpid(), signal.SIGTERM))
        self.assertIn('KIT TRANSPORT_ERROR runner stopped by SIGTERM after the runner returned', terminal)

    def front_door(self, *args, **behavior):
        # `atlascc run OUT ARGS` over the in-memory Tcl, UART, and OpenOCD peers; never a real process or board.
        from atlascc import cli
        from test_chiprunner_inputs import peers
        patches, log = peers(json.loads((self.root / 'kit/manifest.json').read_text()))
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as output:
            mocks = {item.attribute: stack.enter_context(item) for item in patches}
            for name, item in behavior.items():
                stack.enter_context(patch.object(run_kit if name != 'Popen' else run_kit.subprocess, name, item))
            rc = cli.main(['run', str(self.root), *args])
        return rc, output.getvalue(), log, mocks['live']

    def test_live_run_needs_no_flag(self):
        (self.root / 'kit/bench/__pycache__').mkdir()
        rc, output, log, preflight = self.front_door()
        self.assertEqual(rc, 0)
        self.assertIn('RUN PASS logs=', output)
        preflight.assert_called_once()
        self.assertEqual(log[0], 'reset halt')
        terminal, = self.root.glob('run-*/positive-*-terminal.txt')
        self.assertEqual(terminal.read_text(), 'KIT PASS UART and dumped bytes match frozen reference\nrc=0\n')
        summary = terminal.parent / terminal.name.replace('-terminal.txt', '') / 'summary.json'
        self.assertEqual(json.loads(summary.read_text())['verdict'], 'PASS')

    def test_a_kit_with_blocked_steps_only_simulates(self):
        (self.root / 'deploy-status.json').write_text(json.dumps(dict(status='PACKAGED_BLOCKED', transport='jtag',
                                                                      blocked={'region_083': 'host window exceeded'})))
        with patch.object(run_kit, 'main') as raw, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(Refusal, 'only simulates: region_083'):
                runner.execute(self.root)
        raw.assert_not_called()

    def test_first_surprise_stops(self):
        for failure in (1, 2):
            with patch.object(run_kit, 'main', side_effect=[0, failure]) as raw, patch.object(check_rung, 'check') as checker, contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(Refusal):
                    runner.execute(self.root)
            self.assertEqual(raw.call_count, 2)
            checker.assert_not_called()
            self.assertIn('RUN FAIL logs=', output.getvalue())

    def test_simulation_never_falls_back_to_transport(self):
        with patch.object(run_kit, 'main') as raw, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(Refusal, 'requires declared image and call metadata'):
                runner.execute(self.root, simulate=True)
        raw.assert_not_called()

    def test_staged_runner_drift_refuses(self):
        (self.root / 'kit/bench/run_kit.py').write_text('raise RuntimeError()')
        with patch.object(run_kit, 'main') as raw, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(Refusal, 'contract changed'):
                runner.execute(self.root)
        raw.assert_not_called()

    def test_live_step_elf_plan_runs_one_rung_per_command(self):
        from test_chiprunner_live_steps import step_plan, peers
        manifest = step_plan(self.root / 'kit')
        patches, log, processes = peers(manifest, self.root / 'kit')
        deployment_preflight(self.root)
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as output:
            for item in patches: stack.enter_context(item)
            logs = runner.execute(self.root)
        self.assertIn('RUN PASS logs=', output.getvalue())
        self.assertEqual(sum(text.startswith('resume') for text in log), 2)
        self.assertEqual(json.loads((logs / 'positive/journal.json').read_text())['identity']['backend'], 'jtag')
        self.assertEqual(len(processes), 1)
        self.assertEqual((logs / 'positive-terminal.txt').read_text(),
                         'KIT PASS every step boundary matches its reference\nrc=0\n')

    def live_step_rung(self, manifest, message, **behavior):
        # One failing live step ELF rung through the front door over the in-memory peers; returns its terminal file.
        from test_chiprunner_live_steps import peers
        patches, log, processes = peers(manifest, self.root / 'kit', **behavior)
        handlers = [signal.getsignal(number) for number in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)]
        deployment_preflight(self.root)
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as output:
            for item in patches: stack.enter_context(item)
            with self.assertRaisesRegex(Refusal, message):
                runner.execute(self.root)
        logs = Path(output.getvalue().split('RUN FAIL logs=')[1].strip())
        self.assertEqual(handlers, [signal.getsignal(number) for number in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)])
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        self.assertTrue(processes[0].stopped)
        self.assertEqual(log[-2:], ['rpc closed', 'uart closed'])
        return (logs / 'positive-terminal.txt').read_text()

    def test_live_step_elf_rung_stops_on_the_cap_and_signals(self):
        # Two steps: 300 s, two 120 s plan timeouts, and 18 Tcl commands at 120 s each.
        from test_chiprunner_live_steps import step_plan
        manifest, armed = step_plan(self.root / 'kit'), []
        for number, reason in ((signal.SIGALRM, 'runner exceeded 2700 s and was stopped'), (signal.SIGTERM, 'runner stopped by SIGTERM'),
                               (signal.SIGINT, 'runner stopped by SIGINT')):
            with self.subTest(signal=number.name):
                def deliver():
                    armed.append(signal.getitimer(signal.ITIMER_REAL)[0])
                    os.kill(os.getpid(), number)
                terminal = self.live_step_rung(manifest, 'positive: ' + reason, during_records=deliver)
                self.assertEqual(terminal, 'KIT TRANSPORT_ERROR %s\nrc=2\n' % reason)
        self.assertTrue(all(2699 < seconds <= 2700 for seconds in armed), armed)

    def test_live_step_elf_rung_cleanup_runs_every_step_when_the_first_raises(self):
        from test_chiprunner_live_steps import step_plan
        terminal = self.live_step_rung(step_plan(self.root / 'kit'), 'positive: Tcl close failed', close_fails=True)
        self.assertEqual(terminal, 'KIT TRANSPORT_ERROR Tcl close failed\nrc=2\n')

    def test_live_step_elf_nonzero_uart_status_is_a_named_transport_error(self):
        from test_chiprunner_live_steps import step_plan
        terminal = self.live_step_rung(step_plan(self.root / 'kit'), 'positive: UART reported nonzero status', status=3)
        self.assertEqual(terminal, 'KIT TRANSPORT_ERROR UART reported nonzero status\nrc=2\n')



    def stops_entering_cleanup(self, code, rung, behaviors):
        """SIGTERM at each bytecode `code` runs after its outermost try body on each path that `rung(**behavior)`
        takes: the normal return, the exception unwinding, and the cleanup call itself. Every rung must end rc=2
        with its OpenOCD stopped and the handlers restored. `rung` returns (stdout, terminal text, peers stopped)."""
        end = try_body_end(code)
        handlers, delivered = lambda: [signal.getsignal(number) for number in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)], 0
        before = handlers()
        for behavior in behaviors:
            seen, marker = [], self.root / 'signalled'
            marker.unlink(missing_ok=True)
            with signal_at(code, lambda frame, event: event == 'opcode' and seen.append(frame.f_lasti), marker):
                rung(**behavior)
            offsets = sorted({offset for offset in seen if offset >= end})
            self.assertTrue(offsets, behavior)
            for offset in offsets:
                with self.subTest(behavior=behavior, offset=offset):
                    marker.unlink(missing_ok=True)
                    with signal_at(code, lambda frame, event: event == 'opcode' and frame.f_lasti == offset, marker):
                        output, terminal, stopped = rung(**behavior)
                    self.assertTrue(marker.exists())
                    self.assertIn('RUN FAIL logs=', output)
                    self.assertRegex(terminal, '(^|\n)KIT TRANSPORT_ERROR runner stopped by SIGTERM( after the runner returned)?\nrc=2\n$')
                    self.assertTrue(stopped)
                    self.assertEqual((handlers(), signal.getitimer(signal.ITIMER_REAL)[0]), (before, 0))
                    delivered += 1
        return delivered

    def test_live_stop_entering_cleanup_is_queued(self):
        from test_chiprunner_inputs import peers
        def rung(**behavior):
            patches, log = peers(json.loads((self.root / 'kit/manifest.json').read_text()), **behavior)
            processes, Process = [], next(item.new for item in patches if item.attribute == 'Popen')
            class Recorded(Process):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs); self.stopped = False; processes.append(self)
                def terminate(self): self.stopped = True
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as output:
                for item in patches: stack.enter_context(item)
                stack.enter_context(patch.object(run_kit.subprocess, 'Popen', Recorded))
                with contextlib.suppress(Refusal):
                    runner.execute(self.root)
            logs = Path(output.getvalue().split(' logs=')[1].strip())
            terminal = next(logs.glob('positive-*-terminal.txt'))
            summary = json.loads((logs / terminal.name.replace('-terminal.txt', '') / 'summary.json').read_text())
            return output.getvalue(), terminal.read_text(), len(processes) == 1 and processes[0].stopped and 'verdict' in summary
        self.assertGreater(self.stops_entering_cleanup(run_kit.execute.__code__, rung, ({}, dict(status=3))), 6)

    def test_live_step_elf_stop_before_the_openocd_handle_is_stored_is_queued(self):
        from atlascc.runner.composed_tcl import TclTransport
        from test_chiprunner_live_steps import step_plan
        manifest, code = step_plan(self.root / 'kit'), TclTransport.__init__.__code__
        offsets = {item.offset for item in dis.get_instructions(code) if item.opname == 'STORE_ATTR' and item.argval == 'process'}
        marker = self.root / 'signalled'
        # The first STORE_ATTR sets process to None; the stop lands at the second, after OpenOCD started and before it is stored.
        late = max(offsets)
        with signal_at(code, lambda frame, event: event == 'opcode' and frame.f_lasti == late, marker):
            terminal = self.live_step_rung(manifest, 'positive: runner stopped by SIGTERM')
        self.assertTrue(marker.exists())
        self.assertRegex(terminal, '(^|\n)KIT TRANSPORT_ERROR runner stopped by SIGTERM( after the runner returned)?\nrc=2\n$')

    def test_live_step_surprises_stop(self):
        from test_chiprunner_live_steps import step_plan, peers, write
        manifest = step_plan(self.root / 'kit')
        (self.root / 'kit/f.bin').write_bytes(b'\x03\x04\x05\x07'); write(self.root / 'kit', manifest)
        deployment_preflight(self.root)
        for behavior, message in (({}, 'positive: boundary mismatch: s1/o'), (dict(wrong_hash=True), 'dump differs')):
            patches, log, processes = peers(manifest, self.root / 'kit', **behavior)
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()) as output:
                for item in patches: stack.enter_context(item)
                with self.assertRaisesRegex(Refusal, message):
                    runner.execute(self.root)
            self.assertIn('RUN FAIL logs=', output.getvalue())

    def test_live_composed_plans_without_step_elves_refuse(self):
        from test_deployment_run_staged import staged_out
        with tempfile.TemporaryDirectory() as tmp:
            self.check_live_composed_plan(Path(tmp), staged_out)

    def check_live_composed_plan(self, out, staged_out):
        staged_out(out)
        deployment_preflight(out)
        with patch.object(run_kit, 'UART', side_effect=AssertionError('transport')):
            with self.assertRaisesRegex(Refusal, 'needs a linked step ELF for every region'):
                runner.execute(out)

class Hung:
    """UART peer that never completes; records the armed cap, writes one stderr line, and marks readiness."""
    marker = None
    def __init__(self, *args): pass
    def clear(self): pass
    def close(self): pass
    def records(self, timeout, console, tag):
        from atlascc.runner.tcl_rpc import TransportError
        print('peer waiting on UART', file=sys.stderr)
        Hung.marker.write_text(str(signal.getitimer(signal.ITIMER_REAL)[0]))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            time.sleep(.05)
        raise TransportError('UART completion timeout')


def live_rung(root, scenario):
    """One live positive rung over in-memory Tcl and the stub OpenOCD at NOV_OPENOCD (a real child process).

    `hang` uses a UART that never completes. The others signal SIGTERM
    themselves: `assign` after OpenOCD has started but before the session
    stores its process, `open` as the terminal file is opened, `cleanup` (a
    completed rung) as the runner leaves its try body for cleanup, `close` (a
    completed rung) while the runner closes the Tcl connection, and
    `restored` (a completed rung) once the handlers are restored. `double`
    sends SIGINT while the runner closes after a first stop, and `evidence`
    turns a stop into a numerical failure, as a UART hash mismatch would.
    """
    from test_chiprunner_inputs import peers
    patches, _ = peers(json.loads((root / 'kit/manifest.json').read_text()))
    keep = ('live', 'UART') if scenario == 'close' else ('live', 'UART', 'TclRPC') if scenario in ('restored', 'cleanup') else ('live', 'TclRPC')
    rpc = next(item.new for item in patches if item.attribute == 'TclRPC')
    class Closing(rpc):
        def close(self):
            os.kill(os.getpid(), signal.SIGINT if scenario == 'double' else signal.SIGTERM)
            time.sleep(.2)
    Hung.marker = root / 'waiting'
    extra = [patch.object(run_kit, 'UART', Hung)] if 'UART' not in keep else []
    extra += [patch.object(run_kit, 'TclRPC', Closing)] if scenario in ('close', 'double') else []
    extra += [patch.object(run_kit, 'numerical_evidence', lambda *args: 'output differs')] if scenario == 'evidence' else []
    marker = root / 'signalled'
    if scenario == 'assign':
        code = run_kit.Session.open.__code__
        offsets = {item.offset for item in dis.get_instructions(code) if item.opname == 'STORE_ATTR' and item.argval == 'process'}
        assert len(offsets) == 1, offsets
        extra.append(signal_at(code, lambda frame, event: event == 'opcode' and frame.f_lasti in offsets, marker))
    if scenario == 'open':
        extra.append(signal_at(Path.open.__code__, lambda frame, event: frame.f_locals['self'].name.endswith('-terminal.txt'), marker))
    if scenario == 'restored':
        extra.append(signal_at(runner._Stop.close.__code__, lambda frame, event: event == 'return', marker))
    if scenario == 'cleanup':
        end = try_body_end(run_kit.execute.__code__)
        extra.append(signal_at(run_kit.execute.__code__, lambda frame, event: event == 'opcode' and frame.f_lasti >= end, marker))
    with contextlib.ExitStack() as stack:
        for item in [item for item in patches if item.attribute in keep] + extra:
            stack.enter_context(item)
        return runner.execute(root)


def try_body_end(code):
    """The bytecode offset where `code`'s outermost try body ends; later offsets return, unwind, and clean up."""
    entries = dis.Bytecode(code).exception_entries
    return max(entry.end for entry in entries if entry.target == entries[0].target)


@contextlib.contextmanager
def signal_at(code, when, marker):
    """Deliver SIGTERM once, at the first trace event in `code` for which `when(frame, event)` holds.

    An `opcode` event fires before its bytecode executes; `return` fires as the function returns.
    """
    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        frame.f_trace_opcodes = True
        if not marker.exists() and when(frame, event):
            marker.write_text(event)
            os.kill(os.getpid(), signal.SIGTERM)
        return trace
    sys._getframe().f_trace_opcodes = True  # Python 3.12 enables opcode events only when set before settrace
    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(None)


class StopTests(unittest.TestCase):
    """Wall-clock cap and signal cleanup in a child process with a stub OpenOCD; never the real binary or a board."""
    setUp = RunTests.setUp

    def stub(self):
        stub = self.root / 'openocd-stub'
        stub.write_text('#!/bin/sh\necho $$ > "$0.pid"\nexec sleep 60\n')
        stub.chmod(0o755)
        return stub

    def openocd_stopped(self):
        deadline, written = time.monotonic() + 10, lambda: (self.root / 'openocd-stub.pid').exists() and (self.root / 'openocd-stub.pid').read_text()
        while not written() and time.monotonic() < deadline - 9:
            time.sleep(.05)
        # The child has exited; a stub it started and leaked would have written its pid by now. A stub stopped after its
        # shell created the pid file but before it wrote the pid leaves the file empty.
        if not written():
            return True
        pid = int((self.root / 'openocd-stub.pid').read_text())
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            stat = Path('/proc/%d/stat' % pid)  # an exited, not yet reaped stub is stopped
            if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                return True
            time.sleep(.05)
        os.kill(pid, signal.SIGKILL)
        return False

    def child(self, scenario, signum=None, returncode=1):
        for path in [self.root / 'waiting', self.root / 'signalled', self.root / 'openocd-stub.pid', *self.root.glob('run-*')]:
            subprocess.run(['rm', '-rf', str(path)], check=True)
        code = ('import sys, signal; sys.path.insert(0, sys.argv[1]); signal.signal(signal.SIGINT, signal.default_int_handler); '
                'import test_deployment_run as t; from pathlib import Path; t.live_rung(Path(sys.argv[2]), sys.argv[3])')
        process = subprocess.Popen([sys.executable, '-B', '-c', code, str(Path(__file__).parent), str(self.root), scenario],
                                   env=dict(os.environ, NOV_OPENOCD=str(self.stub())), stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if signum is not None:
            deadline = time.monotonic() + 60
            while not ((self.root / 'waiting').exists() and (self.root / 'openocd-stub.pid').exists()) and time.monotonic() < deadline:
                time.sleep(.05)
            process.send_signal(signum)
        output, _ = process.communicate(timeout=120)
        self.assertTrue(self.openocd_stopped(), output)
        self.assertEqual(process.returncode, returncode, output)
        capture = next(self.root.glob('run-*/positive-*-terminal.txt'), None)
        self.assertIsNotNone(capture, output)
        summary = capture.parent / capture.name.replace('-terminal.txt', '') / 'summary.json'
        if returncode == 1:
            self.assertIn('RUN FAIL logs=', output)
        return capture.read_text(), json.loads(summary.read_text())['verdict'] if summary.exists() else None

    def test_stub_stopped_before_writing_its_pid_counts_as_stopped(self):
        (self.root / 'openocd-stub.pid').write_text('')  # stopped between the shell's redirection and its echo
        self.assertTrue(self.openocd_stopped())

    def test_cap_stops_runner_and_openocd(self):
        # The child delivers the armed cap's SIGALRM early; the cap itself equals the run.sh bound for this kit.
        terminal, verdict = self.child('hang', signal.SIGALRM)
        self.assertTrue(1500 < float((self.root / 'waiting').read_text()) <= 1505)
        self.assertEqual(terminal, 'peer waiting on UART\nKIT TRANSPORT_ERROR runner exceeded 1505 s and was stopped\nrc=2\n')
        self.assertEqual(verdict, 'TRANSPORT_ERROR')

    def test_signals_stop_runner_and_openocd_and_keep_terminal(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signal=signum.name):
                terminal, verdict = self.child('hang', signum)
                self.assertEqual(terminal, 'peer waiting on UART\nKIT TRANSPORT_ERROR runner stopped by %s\nrc=2\n' % signum.name)
                self.assertEqual(verdict, 'TRANSPORT_ERROR')

    def test_signal_before_openocd_handle_is_stored_is_queued(self):
        # SIGTERM lands after Popen returned and before Session.open stores the process; cleanup must still own and stop it.
        terminal, verdict = self.child('assign')
        self.assertTrue((self.root / 'signalled').exists())
        self.assertTrue(terminal.endswith('KIT TRANSPORT_ERROR runner stopped by SIGTERM\nrc=2\n'), terminal)
        self.assertEqual(verdict, 'TRANSPORT_ERROR')

    def test_signal_as_terminal_opens_is_queued(self):
        terminal, _ = self.child('open')
        self.assertTrue((self.root / 'signalled').exists())
        self.assertRegex(terminal, '(^|\n)KIT TRANSPORT_ERROR runner stopped by SIGTERM\nrc=2\n$')

    def test_signal_entering_cleanup_is_queued(self):
        terminal, verdict = self.child('cleanup')
        self.assertTrue((self.root / 'signalled').exists())
        self.assertRegex(terminal, '^(KIT PASS UART and dumped bytes match frozen reference\n)?KIT TRANSPORT_ERROR runner stopped by SIGTERM( after the runner returned)?\nrc=2\n$')
        self.assertEqual(verdict, 'PASS')

    def test_second_interrupt_during_cleanup_is_ignored(self):
        # A user's double Ctrl-C: the second SIGINT lands while the runner closes after the first stop.
        terminal, verdict = self.child('double', signal.SIGINT)
        self.assertEqual(terminal, 'peer waiting on UART\nKIT TRANSPORT_ERROR runner stopped by SIGINT\nrc=2\n')
        self.assertEqual(verdict, 'TRANSPORT_ERROR')

    def test_stop_after_numerical_failure_is_rc_2(self):
        terminal, verdict = self.child('evidence', signal.SIGTERM)
        self.assertEqual(terminal, 'peer waiting on UART\nKIT FAIL output differs (then transport: runner stopped by SIGTERM)\nrc=2\n')
        self.assertEqual(verdict, 'FAIL')

    def test_terminal_is_complete_before_handlers_are_restored(self):
        # A SIGTERM after the handlers are restored ends the process as usual; the terminal file is already complete.
        terminal, verdict = self.child('restored', returncode=-signal.SIGTERM)
        self.assertTrue((self.root / 'signalled').exists())
        self.assertEqual(terminal, 'KIT PASS UART and dumped bytes match frozen reference\nrc=0\n')
        self.assertEqual(verdict, 'PASS')

    def test_cap_never_replaces_a_stop_queued_during_install(self):
        install = signal.signal
        def installing(number, handler):
            previous = install(number, handler)
            if number == signal.SIGTERM and handler != previous:
                os.kill(os.getpid(), signal.SIGTERM)
            return previous
        with patch.object(signal, 'signal', installing):
            stop = runner._Stop(1505)
        try:
            self.assertEqual(stop.reason, 'runner stopped by SIGTERM')
            self.assertLessEqual(signal.getitimer(signal.ITIMER_REAL)[0], .05)
        finally:
            stop.close()

    def test_close_never_rearms_the_timer(self):
        stray = signal.signal(signal.SIGALRM, lambda *args: None)  # a stray alarm must not end this test process
        try:
            stop, arm = runner._Stop(1505), signal.setitimer
            def cancelling(which, seconds, *rest):
                result = arm(which, seconds, *rest)
                if seconds == 0:
                    os.kill(os.getpid(), signal.SIGTERM)  # pending as the timer is cancelled
                return result
            with patch.object(signal, 'setitimer', cancelling):
                stop.close()
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
            self.assertIsNone(stop.reason)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, stray)

    def test_signal_during_cleanup_waits_for_openocd_stop(self):
        terminal, verdict = self.child('close')
        # The deferred stop lands after cleanup, inside or just after the runner; both end as a transport error.
        lines = terminal.splitlines()
        self.assertEqual((lines[0], lines[-1], len(lines)), ('KIT PASS UART and dumped bytes match frozen reference', 'rc=2', 3))
        self.assertRegex(lines[1], '^KIT TRANSPORT_ERROR runner stopped by SIGTERM')
        self.assertEqual(verdict, 'PASS')
