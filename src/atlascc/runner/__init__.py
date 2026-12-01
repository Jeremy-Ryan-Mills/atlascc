"""Board runners and standalone bench tools."""

from pathlib import Path


def tools() -> dict[str, Path]:
    root = Path(__file__).parent
    names = (
        'atlas-soc.cfg', 'openocd-builds.json', 'capture_run.py', 'check_rung.py',
        'composed_tcl.py', 'ddr.py', 'ddr_sim.py', 'preflight.py', 'run_kit.py',
        'tcl_rpc.py', 'transport_log.py',
    )
    return {name: root / name for name in names}
