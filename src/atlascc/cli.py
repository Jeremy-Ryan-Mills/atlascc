"""Deploy and run Atlas applications."""

import argparse
import subprocess
import sys

from atlas_mlir import deploy
from atlas_mlir.toolchain import ToolchainError, ToolFailure

from . import run
from .runner import tools
from .preflight import deployment_preflight


def _deploy_command(args):
    out = deploy.deploy(export=args.export, out=args.out, jtag=args.jtag,
                        allow_host_vector=args.allow_host_vector, cycles_only=args.cycles_only, runner_tools=tools())
    if args.jtag:
        deployment_preflight(out)
    print(out)
    return 0


def _run_command(args):
    run.execute(args.out, simulate=args.simulate)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='atlascc', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    dp = commands.add_parser('deploy', help='package an export for DDR or JTAG', allow_abbrev=False)
    dp.add_argument('export', metavar='EXPORT')
    dp.add_argument('-o', dest='out', metavar='OUT', required=True, help='fresh deployment directory')
    dp.add_argument('--jtag', action='store_true', help='place in scratchpad for JTAG (default: DDR)')
    dp.add_argument('--allow-host-vector', action='store_true', help='allow host vector code without Saturn qualification')
    dp.add_argument('--cycles-only', action='store_true', help='use the staged TL100 FireSim profile with guest timing and no PMU headers')
    dp.set_defaults(run=_deploy_command)
    rp = commands.add_parser('run', help='run in Spike or on a board with a supported transport', allow_abbrev=False)
    rp.add_argument('out', metavar='OUT')
    rp.add_argument('--simulate', action='store_true', help='run offline in Spike')
    rp.set_defaults(run=_run_command)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, subprocess.SubprocessError, ToolchainError, ToolFailure) as error:
        print(f'atlascc: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
