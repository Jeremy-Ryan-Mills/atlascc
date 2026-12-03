"""Run a program on npu_model and write its statistics for `atlascc perf utilization --platform npu-model`.

Run this with npu_model's own interpreter (Python >= 3.14), from an npu_model checkout:

    cd sources/npu_model && uv run python ../../examples/perf/npu_model_stats.py SmolvlaMatmulProgram -o stats.json

It uses npu_model's `npu_performance.speed_of_light.execute`, which runs the cycle model once and records
every launched instruction and every DMA beat, and writes schema `atlas.perf.npu_model`:

    cycles      the program's cycles on the cycle model (the window, `simulated`)
    launches    launched instructions by (unit, mnemonic)
    dma         read and write bytes (32 B per beat)
    census      issued MACs per MXU: launched vmatmul instructions x 32,768
    speed_of_light   npu_model's own per-resource bound, for comparison with atlascc's attainable model

Results are `simulated`: the DRAM model is npu_model's curve (untethered VCS EE290SimConfig), not TL100.

`--ceilings` runs no program. It writes npu_model's own machine peaks (schema `atlas.perf.npu_model.ceilings`):
`npu_performance.roofline.ceilings()`, the VPU peak per instruction class charged by
`speed_of_light.vpu_cycles` (the same charge `roofline.vpu_peak` maximizes), the MXU matmul rate charged by
`speed_of_light.mxu_cycles`, the LSU paths, and the DRAM curve's peaks and lead-offs. Each value names the
npu_model function and file:line it came from. `tests/test_perf_platform.py` compares the npu-model platform
against it. Regenerate `tests/fixtures/perf/npu-model-ceilings.json` from the atlascc root with the command
the fixture records; it has this shape (T is the task folder that holds atlascc and npu_model):

    UV_CACHE_DIR=T/.tmp/uv-cache UV_PYTHON_INSTALL_DIR=T/.tmp/uv-python \\
    UV_PROJECT_ENVIRONMENT=T/.tmp/npu-ceilings/venv TMPDIR=T/.tmp/npu-ceilings PYTHONDONTWRITEBYTECODE=1 \\
    uv run --project T/.tmp/plan-ref/npu_model --frozen --no-dev --managed-python \\
        python examples/perf/npu_model_stats.py --ceilings -o tests/fixtures/perf/npu-model-ceilings.json

UV_PROJECT_ENVIRONMENT keeps the venv out of the npu_model checkout and PYTHONDONTWRITEBYTECODE keeps
__pycache__ out of it, so the checkout stays read-only.
"""

import argparse
import inspect
import itertools
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import npu_model.hardware  # noqa: F401  (hardware before programs: npu_model import order)
import npu_model.configs.hardware as hardware_configs
from npu_model.isa import EXU
from npu_performance import speed_of_light as sol

TILE_MACS = 32 * 32 * 32
MXU_NAMES = {EXU.MATRIX_SYSTOLIC: 'mxu0', EXU.MATRIX_INNER: 'mxu1'}
CEILINGS_SCHEMA = 'atlas.perf.npu_model.ceilings'
UV_RUN = ['uv', 'run', '--frozen', '--no-dev', '--managed-python']
"""The uv flags of the documented recipe; the emitter cannot observe them, so the command records them as given."""
RECORDED_ENV = ('UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'UV_PROJECT_ENVIRONMENT', 'TMPDIR', 'PYTHONDONTWRITEBYTECODE')
STEADY = 1024
"""Instructions in the steady-state streams charged below; the charges are linear, so any count gives the same rate."""


def _git(root, *args):
    return subprocess.run(['git', '--no-optional-locks', '-C', str(root), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def _where(root, obj, note=''):
    """`file:line name` of an npu_model function or class, read from the code that ran."""
    path = Path(inspect.getsourcefile(obj)).resolve().relative_to(root)
    line = inspect.getsourcelines(obj)[1]
    return f'{path.as_posix()}:{line} {obj.__qualname__}' + (f' ({note})' if note else '')


def _const(root, module, name):
    """`file:line name` of a constant assigned at the left margin of a module, or as a class attribute."""
    path = Path(inspect.getsourcefile(module)).resolve()
    for number, text in enumerate(path.read_text().splitlines(), 1):
        if re.match(rf'\s*{re.escape(name.split(".")[-1])}\s*[:=]', text):
            return f'{path.relative_to(root).as_posix()}:{number} {name}'
    raise LookupError(f'{name} not found in {path}')


def _command(root, argv):
    env = [f'{key}={os.environ[key]}' for key in RECORDED_ENV if key in os.environ]
    run = UV_RUN[:2] + ['--project', str(root)] + UV_RUN[2:]
    return f'cd {shlex.quote(os.getcwd())} && ' + shlex.join(env + run + ['python'] + argv)


def ceilings(hardware_config, out):
    """npu_model's own peaks for `hardware_config`, with provenance, as schema `atlas.perf.npu_model.ceilings`."""
    import npu_model
    from npu_model.hardware import config as hardware_config_module, lsu, mxu, vpu
    from npu_model.hardware.lsu import LSU_OP_LATENCIES
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.hardware.vpu import VectorExecutionUnit
    from npu_performance import roofline

    root = Path(npu_model.__file__).resolve().parents[1]
    config = getattr(hardware_configs, hardware_config)()
    machine = roofline.ceilings(config)
    elements = roofline.vpu_elements(config)
    register = roofline.register_bytes(config)
    flops = sol.matmul_flops(config)
    backend = roofline.make_memory_backend(config)
    beat = config.dma_beat_bytes
    values = {}

    def put(key, value, unit, where):
        values[key] = {'value': value, 'unit': unit, 'source': where}

    ceilings_at = _where(root, roofline.ceilings)
    put('ceilings.mxus', machine.mxus, 'MXU', ceilings_at)
    put('ceilings.mxu_flops', machine.mxu_flops, 'FLOP/cycle', ceilings_at + ' = mxus * matmul_flops / mxu.PORT_CYCLES')
    put('ceilings.vpu_ops', machine.vpu_ops, 'op/cycle', ceilings_at + ' = vpu_peak: fastest arithmetic mix, one per slot')
    put('ceilings.dram', machine.dram, 'B/cycle', ceilings_at + ' = dram_bandwidth: curve peak over all read/write mixes')
    put('ceilings.vmem', machine.vmem, 'B/cycle', ceilings_at + ' = register / vload + register / vstore latency')

    put('mxu.matmul_flops', flops, 'FLOP', _where(root, sol.matmul_flops, 'one 32x32x32 FP8 tile, 2 FLOP per MAC'))
    put('mxu.port_cycles', mxu.PORT_CYCLES, 'cycle', _const(root, mxu, 'mxu.PORT_CYCLES'))
    # Per-resource speed of light: a steady stream of matmuls on one MXU, charged by its sequencer-port model.
    for exu, name in MXU_NAMES.items():
        if exu in sol.configured_mxus(config):
            cycles = sol.mxu_cycles(Counter({f'vmatmul.{name}': STEADY})) / STEADY
            put(f'speed_of_light.{name}_matmul_cycles', cycles, 'cycle',
                _where(root, sol.mxu_cycles, f'{STEADY} vmatmul.{name}, per matmul'))
            put(f'speed_of_light.{name}_flops_per_cycle', flops / cycles, 'FLOP/cycle',
                _where(root, sol.mxu_cycles, f'matmul_flops / per-matmul charge of vmatmul.{name}'))

    put('vpu.elements', elements, 'element', _where(root, roofline.vpu_elements, 'BF16 elements in a register pair'))
    put('vpu.issue_slots', vpu.ISSUE_SLOTS, 'slot', _const(root, vpu, 'vpu.ISSUE_SLOTS'))
    arithmetic = roofline.VPU_ARITHMETIC
    classes = {
        'one_slot': [m for m in arithmetic if not VectorExecutionUnit._double(m)],
        'two_input': [m for m in arithmetic if m in vpu._TWO_INPUT],
        'row_reduction': [m for m in arithmetic if m in vpu._ROW_REDUCE],
        'row_sum': ['vredsum.row.bf16'],
        'column_reduction': [m for m in arithmetic if m in vpu._COL_REDUCE],
    }
    rate_at = _where(root, sol.vpu_cycles)
    for name, members in classes.items():
        # roofline.vpu_peak's own search, restricted to one class: the best mix of ISSUE_SLOTS instructions.
        best, mix = max((len(mix) * elements / sol.vpu_cycles(Counter(mix)), mix)
                        for mix in itertools.combinations_with_replacement(sorted(members), vpu.ISSUE_SLOTS))
        values[f'vpu.peak.{name}'] = {'value': best, 'unit': 'op/cycle', 'mix': list(mix), 'members': members,
                                      'source': rate_at + ' (roofline.vpu_peak search over this class)'}
    values['vpu.instructions'] = {
        'unit': 'cycle', 'source': _where(root, vpu.issue_cycles, 'VPU_OP_LATENCIES - 1; slots 2 = holds both'),
        'value': {m: {'issue_cycles': vpu.issue_cycles(m), 'slots': 2 if VectorExecutionUnit._double(m) else 1}
                  for m in arithmetic}}

    lsu_at = _const(root, lsu, 'lsu.LSU_OP_LATENCIES')
    put('lsu.register_bytes', register, 'B', _where(root, roofline.register_bytes, 'mrf_depth * mrf_width'))
    for path in ('vload', 'vstore'):
        put(f'lsu.{path}_cycles', LSU_OP_LATENCIES[path], 'cycle', f'{lsu_at}[{path!r}]')
        put(f'lsu.{path}_bytes_per_cycle', register / LSU_OP_LATENCIES[path], 'B/cycle',
            f'{ceilings_at} (register / {lsu_at}[{path!r}])')

    put('dma.beat_bytes', beat, 'B', _const(root, hardware_config_module, 'HardwareConfig.dma_beat_bytes'))
    # The DMA engine's own cap: dram_bandwidth with a backend that never limits (fixed, one beat a cycle).
    unlimited = getattr(hardware_configs, hardware_config)()
    sol.configure_memory(unlimited, 'fixed', latency=1, cycles_per_beat=1)
    put('dma.issue_bytes_per_cycle', roofline.dram_bandwidth(unlimited), 'B/cycle',
        _where(root, roofline.dram_bandwidth, 'fixed backend at one beat a cycle: the DMA engine cap'))
    memory = {'backend': config.dma_memory_backend, 'params': config.dma_memory_params,
              'describe': sol.describe_memory(config)}
    if isinstance(backend, CurveMemoryBackend):
        memory.update(curve=Path(backend.path).relative_to(root).as_posix(), frequency_ghz=backend.frequency_ghz,
                      latency_mode=backend.latency_mode, enforce_peak=backend.enforce_peak)
        peak_at = _where(root, CurveMemoryBackend.curve_peak)
        lead_at = _where(root, CurveMemoryBackend.latency_at)
        for name, pct in (('load', 100.0), ('mixed', 50.0), ('store', 0.0)):
            put(f'dram.{name}_peak_bytes_per_cycle', backend.curve_peak(pct)[0] * beat, 'B/cycle',
                f'{peak_at} ({pct:g}% reads) x dma_beat_bytes')
        for name, pct in (('load', 100.0), ('store', 0.0)):
            put(f'dram.{name}_lead_off_cycles', backend.latency_at(0.0, pct), 'cycle',
                f'{lead_at} (0 bandwidth, {pct:g}% reads; the unloaded latency every beat pays)')

    commit = _git(root, 'rev-parse', 'HEAD')
    dirty = bool(_git(root, 'status', '--porcelain', '--untracked-files=no'))
    argv = [os.path.relpath(sys.argv[0])] + sys.argv[1:]
    doc = {
        'schema': CEILINGS_SCHEMA,
        'evidence': 'model',
        'description': 'npu_model\'s own machine peaks, per cycle. atlascc\'s npu-model platform is checked '
                       'against them in tests/test_perf_platform.py; the RTL stays the truth.',
        'npu_model': {'repo': 'ucb-ee194-tapeout/npu_model', 'commit': commit, 'dirty': dirty},
        'hardware_config': hardware_config,
        'python': platform.python_version(),
        'python_build': sys.version,
        'command': _command(root, argv),
        'memory': memory,
        'ceilings': asdict(machine),
        'values': values,
    }
    with open(out, 'w') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')
    print(json.dumps({'commit': commit, 'python': doc['python'], 'ceilings': doc['ceilings']}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('program', nargs='?', help='program class from npu_model.configs.programs, or a .S file')
    parser.add_argument('--ceilings', action='store_true', help="write npu_model's machine peaks instead (no program)")
    parser.add_argument('--hardware-config', default='DefaultHardwareConfig')
    parser.add_argument('--max-cycles', type=int, default=50_000_000)
    parser.add_argument('-o', dest='out', required=True)
    args = parser.parse_args(argv)
    if args.ceilings == bool(args.program):
        parser.error('give a program, or --ceilings without one')
    if args.ceilings:
        return ceilings(args.hardware_config, args.out)
    config = getattr(hardware_configs, args.hardware_config)()
    program = sol.load_program(args.program)
    run = sol.execute(program, config, args.max_cycles)
    report = sol.speed_of_light(program, config, args.max_cycles)
    matmuls = {'mxu0': 0, 'mxu1': 0}
    launches = {}
    for (exu, mnemonic), count in run.launches.items():
        launches[f'{exu.name}:{mnemonic}'] = count
        if exu in MXU_NAMES and mnemonic.startswith('vmatmul'):
            matmuls[MXU_NAMES[exu]] += count
    census = {'schema': 'atlas.perf.census', 'evidence': 'simulated',
              'basis': 'npu_model launched vmatmul instructions x 32x32x32 MACs',
              'W_issued': TILE_MACS * sum(matmuls.values()),
              'W_issued.mxu0': TILE_MACS * matmuls['mxu0'], 'W_issued.mxu1': TILE_MACS * matmuls['mxu1']}
    doc = {
        'schema': 'atlas.perf.npu_model', 'program': args.program, 'hardware_config': args.hardware_config,
        'cycles': run.cycles, 'window': 'whole program on the npu_model cycle model',
        'launches': launches, 'matmuls': matmuls,
        'dma': {'read_bytes': 32 * run.load_beats, 'write_bytes': 32 * run.store_beats},
        'census': census,
        'speed_of_light': {'bound': asdict(report.bound), 'resources': [asdict(r) for r in report.resources],
                           'measured': report.measured},
    }
    with open(args.out, 'w') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({k: doc[k] for k in ('program', 'cycles', 'matmuls', 'dma')}))


if __name__ == '__main__':
    main()
