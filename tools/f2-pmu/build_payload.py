"""Build the PMU-enabled DDR payload for the F2 packaging scripts."""

import sys

from atlas_mlir.deploy import deploy

from atlascc.runner import tools


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: build_payload.py EXPORT OUT')
    print(deploy(sys.argv[1], out=sys.argv[2], f2_pmu=True, runner_tools=tools()))
