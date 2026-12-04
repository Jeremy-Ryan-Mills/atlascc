"""Run a program on npu_model and write its statistics for `atlascc perf utilization --platform npu-model`.

Run this with npu_model's own interpreter (Python >= 3.14), from an npu_model checkout:

    cd sources/npu_model && uv run python ../../examples/perf/npu_model_stats.py SmolvlaMatmulProgram -o stats.json

It uses npu_model's `npu_performance.speed_of_light.execute`, which runs the cycle model once and records
every launched instruction and every DMA beat, and writes schema `atlas.perf.npu_model`:

    cycles      the program's cycles on the cycle model (the window, `simulated`)
    launches    launched instructions by (unit, mnemonic)
    dma         read and write bytes (DMA beats x the config's dma_beat_bytes)
    census      executed MACs per MXU: launched vmatmul instructions x the MACs of one tile matmul
    speed_of_light   npu_model's own per-resource bound; given with the compiled program, atlascc checks its counted
                terms against it (metrics._simulated_checks)
    overlap     cycles with at least 2 and at least 3 units busy at once, from the cycle model's timeline

Results are `simulated`: the DRAM model is npu_model's curve (untethered VCS EE290SimConfig), not TL100.
"""

import argparse
import json
import os
from dataclasses import asdict

import npu_model.hardware  # noqa: F401  (hardware before programs: npu_model import order)
import npu_model.configs.hardware as hardware_configs
from npu_model.isa import EXU
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_performance import speed_of_light as sol

MXU_NAMES = {EXU.MATRIX_SYSTOLIC: 'mxu0', EXU.MATRIX_INNER: 'mxu1'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('program', help='program class from npu_model.configs.programs, or a .S file')
    parser.add_argument('--hardware-config', default='DefaultHardwareConfig')
    parser.add_argument('--max-cycles', type=int, default=50_000_000)
    parser.add_argument('-o', dest='out', required=True)
    args = parser.parse_args(argv)
    config = getattr(hardware_configs, args.hardware_config)()
    program = sol.load_program(args.program)
    run = sol.execute(program, config, args.max_cycles)
    report = sol.speed_of_light(program, config, args.max_cycles)
    tile_macs = sol.matmul_flops(config) // 2        # one tile matmul, 2 FLOP per MAC
    matmuls = {'mxu0': 0, 'mxu1': 0}
    launches = {}
    for (exu, mnemonic), count in run.launches.items():
        launches[f'{exu.name}:{mnemonic}'] = count
        if exu in MXU_NAMES and mnemonic.startswith('vmatmul'):
            matmuls[MXU_NAMES[exu]] += count
    census = {'schema': 'atlas.perf.census', 'evidence': 'simulated',
              'basis': f'npu_model launched vmatmul instructions x {tile_macs} MACs',
              'W_executed': tile_macs * sum(matmuls.values()),
              'W_executed.mxu0': tile_macs * matmuls['mxu0'], 'W_executed.mxu1': tile_macs * matmuls['mxu1']}
    sim = Simulation(config, LoggerConfig(filename=os.devnull), program, verbose=False, record_timeline=True)
    try:
        sim.run(max_cycles=args.max_cycles)
        active = [sum(cycle.values()) for cycle in sim.timeline]
    finally:
        sim.close()
    doc = {
        'schema': 'atlas.perf.npu_model', 'program': args.program, 'hardware_config': args.hardware_config,
        'cycles': run.cycles, 'window': 'whole program on the npu_model cycle model',
        'launches': launches, 'matmuls': matmuls,
        'dma': {'read_bytes': config.dma_beat_bytes * run.load_beats, 'write_bytes': config.dma_beat_bytes * run.store_beats},
        'census': census,
        'speed_of_light': {'bound': asdict(report.bound), 'resources': [asdict(r) for r in report.resources],
                           'measured': report.measured},
        'overlap': {'cycles': len(active), 'units_2plus': sum(n >= 2 for n in active),
                    'units_3plus': sum(n >= 3 for n in active)},
    }
    with open(args.out, 'w') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({k: doc[k] for k in ('program', 'cycles', 'matmuls', 'dma')}))


if __name__ == '__main__':
    main()
