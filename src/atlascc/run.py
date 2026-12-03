"""Ordered, single-attempt entry point for an authenticated chip kit."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import signal
import tempfile

from atlas_mlir.chiprunner import composed as plan, step_inputs
from atlas_mlir.chiprunner.composed_sim import SimTransport
from atlas_mlir.chiprunner.kit_manifest import NumericalError, load
from atlas_mlir.deploy import Refusal, safe_path

from .runner import check_rung, composed_tcl, run_kit, tcl_rpc, transport_log
from .preflight import require_ready, verify_tools


def _bound(kit):
    # The kit's capture_run.py bound (run.sh): 180 s startup, the UART deadline, 120 s per RPC command, and cleanup.
    # Temporary copy of capture_run.py's formula, kept because sharing it edits a staged bench/ file and so every kit;
    # replacement: kit_manifest.bound(kit), called from both, at the next round that repackages kits.
    return 300 + kit['settings']['timeout'] + 120 * (8 + len(kit['dep']['hash_ranges']))


def _composed_bound(bundle, manifest):
    # Above the composed runner's own waits, as _bound is for one kit: 300 s for startup and cleanup, then per step its
    # plan timeout and 120 s per Tcl command it can issue (ELF load and verify, load and verify per input and weight row,
    # resume, halt, and one dump per output and hash range), plus the session's reset and final halt.
    # Temporary, like _bound; replacement: kit_manifest.bound(kit) for both kit kinds.
    regions, timeout, commands = manifest['composed']['regions'], manifest['composed'].get('timeout_seconds', 120), 2
    for region in regions:
        rows = json.loads(safe_path(bundle / region['deployment']).read_text())['hash_ranges']
        commands += 4 + 2 * (len(region.get('inputs', [])) + len(region.get('weights', []))) + len(region['outputs']) + len(rows)
    return 300 + len(regions) * timeout + 120 * commands


class _Stop:
    """Queue cancellation outside owned operations; never interrupt ownership or cleanup."""
    what = 'runner'

    def __init__(self, bound):
        self.bound, self.reason, self.raised, self.closed = bound, None, False, False
        self.active = False
        self.session_open = False
        self.install()

    def lifecycle(self, session, phase):
        self.session_open = phase == 'opening'

    def operation(self, function, *args, **kwargs):
        try:
            self.active = self.session_open
            if self.reason and not self.raised:
                self.raised = True
                raise tcl_rpc.TransportError(self.reason)
            return function(*args, **kwargs)
        finally:
            self.active = False

    def install(self):
        self.previous = {signal.SIGALRM: signal.signal(signal.SIGALRM, self.handle)}
        if self.bound is not None:
            signal.setitimer(signal.ITIMER_REAL, self.bound)  # armed first, so it never replaces a stop queued below
        for number in (signal.SIGTERM, signal.SIGINT):
            self.previous[number] = signal.signal(number, self.handle)

    def handle(self, number, frame):
        if self.raised or self.closed:
            return
        self.reason = self.reason or ('runner exceeded %d s and was stopped' % self.bound
                                      if number == signal.SIGALRM else f'{self.what} stopped by ' + signal.Signals(number).name)
        if not self.active:
            signal.setitimer(signal.ITIMER_REAL, .05)  # queue: deliver once the window ends
            return
        self.raised = True
        raise tcl_rpc.TransportError(self.reason)

    def close(self):
        self.closed = True  # a handler pending from here on cannot re-arm the timer
        signal.setitimer(signal.ITIMER_REAL, 0)
        for number, handler in self.previous.items():
            signal.signal(number, handler)


def _rung(bundle, logs):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory = logs / ('positive-' + stamp)
    arguments = [str(bundle), '--logs', str(directory), '--allow-transport']
    terminal = logs / (directory.name + '-terminal.txt')
    bound = _bound(load(bundle))
    # Like run.sh: stdout and stderr stream into the terminal file, which ends with rc before the handlers are restored.
    rc, stop = 2, _Stop(bound)
    try:
        with terminal.open('x') as stream:
            try:
                with redirect_stdout(stream), redirect_stderr(stream):
                    rc = run_kit.main(arguments, lifecycle=stop.lifecycle, operation=stop.operation)
            except tcl_rpc.TransportError as error:
                stream.write(f'KIT TRANSPORT_ERROR {error}\n')
            finally:
                if stop.reason:
                    rc = 2  # like run.sh, any stop is a transport error, even after a numerical failure
                    if not stop.raised:
                        stream.write(f'KIT TRANSPORT_ERROR {stop.reason} after the runner returned\n')
                stream.write(f'rc={rc}\n')
                stream.flush()
    finally:
        stop.close()
    if rc:
        raise Refusal(f'{directory.name}: runner returned {rc}, expected 0')
    result = check_rung.check(terminal, logs=directory, bundle=bundle,
                              run_stamp=stamp)
    (logs / (directory.name + '-checker.json')).write_text(json.dumps(result.checks, indent=2) + '\n')
    if result.verdict != 'PASS':
        raise Refusal(f'{directory.name}: checker {result.verdict}')


def _simulate_rung(bundle, logs, *, negative=False):
    inventory = safe_path(bundle / 'SHA256SUMS')
    snapshot = inventory.read_bytes()
    package = load(bundle, 'negative/chip.elf' if negative else 'chip.elf')
    if inventory.read_bytes() != snapshot:
        raise Refusal('package inventory changed during simulator preflight')
    listed = {line.split('  ', 1)[1] for line in snapshot.decode().splitlines()}
    manifest, deployment = package['manifest'], package['dep']
    label = 'negative' if negative else 'positive'
    provider, calls = deployment.get('provider'), deployment.get('calls')
    if not provider or not isinstance(provider.get('images'), list) or not isinstance(calls, list):
        raise Refusal('single-ELF simulation requires declared image and call metadata')
    images = []
    for row in provider['images']:
        path = Path('application') / row['path']
        image = dict(program=path.as_posix(), plan=path.with_name('execution_plan.json').as_posix())
        if not set(image.values()) <= listed:
            raise Refusal('simulator image or execution plan is absent from the package inventory')
        images.append(image)
    region = dict(id=label, kind='elf', elf=package['elf'].relative_to(bundle).as_posix(),
                  entry=manifest['bench']['entry_address'], window=deployment['window'],
                  deployment=package['paths']['deployment'], outputs=deployment['outputs'],
                  launches=sum(call.get('launches_per_invocation', 1)
                               for call in calls if call['placement'] == 'accelerator'),
                  images=images)
    transport = SimTransport(bundle, logs, manifest)
    try:
        transport.prepare({**region, 'outputs': []})
        transport.launch(region)
        transport.wait(region, package['settings']['timeout'])
        for result in package['negative'] if negative else package['references']:
            row = result['row']
            if transport.read(row['address'], row['bytes']) != result['data']:
                raise Refusal(f"{label}: simulated output differs for {row['id']}")
    finally:
        transport.close()


def _composed_rung(bundle, logs):
    """Run the linked step ELFs with the same signal handling as the single-ELF runner."""
    terminal = logs / 'positive-terminal.txt'
    bound = _composed_bound(bundle, plan.load_plan(bundle)[0])
    rc, failure, line, stop = 2, None, 'KIT TRANSPORT_ERROR runner raised an unexpected error', _Stop(bound)
    try:
        with terminal.open('x') as stream:
            try:
                with redirect_stdout(stream), redirect_stderr(stream):
                    bench = run_kit.arguments([str(bundle)])
                    def transport(root, work, manifest):
                        target = composed_tcl.TclTransport(root, work, manifest, bench=bench)
                        class Transport:
                            def close(self):
                                return target.close()
                            def __getattr__(self, name):
                                method = getattr(target, name)
                                return lambda *a, **kw: stop.operation(method, *a, **kw)
                        return Transport()
                    plan.execute(bundle, logs / 'positive', backend='jtag', transport_factory=transport, lifecycle=stop.lifecycle)
                rc, line = 0, 'KIT PASS every step boundary matches its reference'
            except plan.BoundaryError as error:
                rc, failure, line = 1, error, f'KIT FAIL {error}'
            except (tcl_rpc.TransportError, NumericalError, OSError, ValueError, KeyError) as error:
                # A step's nonzero UART status is not a boundary mismatch, and a cleanup error is a transport error
                # even after one, which it names.
                after = f' (after {error.__context__})' if isinstance(error.__context__, plan.BoundaryError) else ''
                rc, failure, line = 2, error, f'KIT TRANSPORT_ERROR {error}{after}'
            finally:
                stream.write(line + '\n')
                if stop.reason:
                    rc = 2  # any stop is a transport error, even after a numerical failure
                    if not stop.raised:
                        stream.write(f'KIT TRANSPORT_ERROR {stop.reason} after the runner returned\n')
                stream.write(f'rc={rc}\n')
                stream.flush()
    finally:
        stop.close()
    if rc:
        raise Refusal(f'positive: {failure if failure is not None else stop.reason}') from failure


def _board_ddr(out, *, simulate):
    """A board DDR deployment: chip.elf, then its expected-fail negative, loaded into DDR and run (runner/ddr.py).

    The deployment's declared transport chooses the link. Simulation runs both on the simulated board, whose DDR
    and load journal persist in OUT across runs.
    """
    from .runner import ddr
    if not simulate:
        raise Refusal('no SPI loader for this board yet; atlascc run OUT --simulate runs the deployment '
                      'on the simulated board')
    bundle = safe_path(out / 'kit')
    logs = Path(tempfile.mkdtemp(prefix='run-', dir=out))
    verdict = 'FAIL'
    try:
        from .runner.ddr_sim import SimulatedBoard
        target = ddr.plan(bundle, simulate=True)
        board = SimulatedBoard(out / 'simulated-board', bundle, target['board'], target['ddr'],
                               manifest_sha256=target['manifest_sha256'])

        def stop(number, frame):  # the finally below then stops the simulator and releases the board
            raise tcl_rpc.TransportError('run stopped by ' + signal.Signals(number).name)
        previous = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGINT)}
        try:
            for negative in (False, True):
                name = 'negative' if negative else 'positive'
                try:
                    record = ddr.execute(bundle, board, logs / name, negative=negative, simulate=True)
                except NumericalError:
                    record = (logs / name / 'run.json').is_file() and json.loads((logs / name / 'run.json').read_text())
                    if not negative or not record or record['verdict'] != 'MISMATCH':
                        raise  # only the negative's packaged output mismatch is its expected failure
                else:
                    if negative:
                        raise Refusal('negative: completed without an output mismatch')
                print(f'{name.upper()} {record["verdict"]} ({record["board"]["link"]} board) load '
                      + json.dumps(record['load'], sort_keys=True))
                if phases := record.get('phases'):
                    print(f'{name.upper()} PHASES ' + json.dumps(phases))
        finally:
            board.close()
            for number, handler in previous.items():
                signal.signal(number, handler)
        verdict = 'SIM PASS'
        return logs
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        (logs / 'failure.txt').write_text(str(error) + '\n')
        raise Refusal(str(error)) from error
    finally:
        print(f'RUN {verdict} logs={logs}')


def execute(out, *, simulate=False):
    out = safe_path(out)
    status_path = out / 'deploy-status.json'
    if not status_path.is_file():
        raise Refusal('deployment incomplete; no deployment status')
    status = json.loads(safe_path(status_path).read_text())
    if status.get('status') not in ('PACKAGED', 'PACKAGED_BLOCKED'):
        raise Refusal('deployment incomplete; bound EXACT, ELF, and packaging required')
    if status.get('transport') == 'spi' and status['status'] == 'PACKAGED':
        return _board_ddr(out, simulate=simulate)
    if status.get('transport') != 'jtag':
        raise Refusal(f'deployment declares transport {status.get("transport")!r}; atlascc run knows jtag and spi')
    if status['status'] == 'PACKAGED_BLOCKED' and not simulate:
        raise Refusal('blocked steps have no linked ELF, so the kit only simulates: ' + ', '.join(status.get('blocked', ())))
    require_ready(out)
    bundle = safe_path(out / 'kit')
    verify_tools(bundle / 'bench')
    manifest = json.loads(safe_path(bundle / 'manifest.json').read_text())
    logs = Path(tempfile.mkdtemp(prefix='run-', dir=out))
    verdict = 'FAIL'
    try:
        if 'composed' in manifest:
            plan.load_plan(bundle)
            if simulate:
                step_inputs.qualify(bundle, logs / 'qualification')
            else:
                if any(region['kind'] != 'elf' for region in manifest['composed']['regions']):
                    raise Refusal('live composed execution needs a linked step ELF for every region')
                _composed_rung(bundle, logs)
        elif simulate:
            _simulate_rung(bundle, logs)
            _simulate_rung(bundle, logs, negative=True)
        else:
            capture = io.StringIO()
            with redirect_stdout(capture):
                rc = run_kit.main([str(bundle), '--dry-run'])
            (logs / 'preflight.log').write_text(capture.getvalue())
            if rc:
                raise Refusal('fresh preflight failed')
            _rung(bundle, logs)
        verdict = 'SIM PASS' if simulate else 'PASS'
        return logs
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        (logs / 'failure.txt').write_text(str(error) + '\n')
        raise Refusal(str(error)) from error
    finally:
        print(f'RUN {verdict} logs={logs}')
