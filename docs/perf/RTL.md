# Sources of the platform facts

The FireSim image `agfi-01801609946571cda` (`FireSimTetheredPenguin26TL100Config`, hw config
`penguin26_rpmu_tethered_tl100_frfcfs_f2`) was built from RTL and configuration files that atlascc does not store.
[`platforms/rtl-sources.json`](../../src/atlascc/perf/platforms/rtl-sources.json) names each file the platform
facts are read from: its repository, commit and path, its sha256, and the facts read from it. Two files are not
RTL: the compiler's VMEM data window comes from atlas-mlir and the npu-model DRAM roofs from npu_model's DRAM curve,
each at the commit atlascc pins. The RTL and the
configuration of the bitstream are the source of truth: when another document disagrees (the npu_model spec, agentic
docs, slides), these files win.

## Where the files are

37 of the 39 files are at public commits:

| Files | Repository | Commit |
| --- | --- | --- |
| `atlas-npu/**` (27 files) | ucb-bar/atlas-npu | `bb5624f182a64237a4776a4f74c135d2ebeebe27` (branch `bu-pmu`, the PMU overlay) |
| `bringup-chipyard/AtlasConfigs.scala` | ucb-ee194-tapeout/bringup-chipyard, `generators/chipyard/src/main/scala/config/` | `245f2a9d203be685176cc01e26e28029c5593202` |
| `testchipip/*.scala` (5 files) | ucb-bar/testchipip, `src/main/scala/serdes/` | `c807cad815069bd8779dd700239242a5891498b4` |
| `pmu/tile_pmu.h`, `pmu/pmu_mmio.h` | ucb-bar/pmu, `software/` | `079b96f7b9a0cc5fe405f9bd713741bd64430fdc` |
| `atlas-mlir/penguin_sophialake.json` | ucb-bar/atlas-mlir, `python/atlas_mlir_native/` | `59b2a9331e5488b6c14bc6fdae04b69730756ed3` (atlascc's `sources/atlas-mlir`) |
| `npu_model/ee290sim_vcs_probe.json` | ucb-ee194-tapeout/npu_model, `npu_model/configs/memory_curves/` | `b97b2f5a97e432141c4ef8504bec396651d77a8f` (atlascc's `sources/npu_model`) |

The core clock (`clock.core_hz`) is read from `bringup-chipyard/AtlasConfigs.scala` at lines 153-158 (`EE290BaseConfig`:
every bus at 500 MHz, the Atlas tile on the system bus), not from a harness clock line.

Two are only in the image owner's build archive `share-rpmu-tl100.tar` (its sha256 is in the manifest):
`firechip/Penguin26Configs.scala` (the FireSim target configs, at `share-rpmu-tl100/src/`; the serial-TL clock) and
`pmu/tile_pmu_platform.h` (generated from this elaboration by ucb-bar/pmu `software/generate_platform_header.py`, at
`share-rpmu-tl100/sw/pmu_check-src/`). The archive also holds every atlas-npu file, inside
`src/atlas-npu/atlas-npu-src.tar.gz`. When one of the two is published, its manifest entry gets the repository and
commit.

## Reading them

Each time a platform is loaded, every fact with an extraction rule is parsed from its file, and that value is used. The
value written in `platforms/*.json` is the expected value, and a difference is an error. A file is read from the
first of these that has it, and every copy must match the manifest's sha256:

1. a checkout passed with `--rtl-root REPO=PATH`, for example `--rtl-root ucb-ee194-tapeout/npu_model=sources/npu_model`;
   a published file that differs there fails with "checkout differs" and both hashes;
2. the cache that `atlascc perf platforms --fetch` fills, one file per sha256 (`$ATLASCC_CACHE`, default
   `~/.cache/atlascc/rtl`);
3. the build archive, `--rtl-archive PATH` or `$ATLASCC_RTL_ARCHIVE`, read in place (nested tarballs included).

```bash
python -m atlascc.perf platforms --fetch --rtl-archive share-rpmu-tl100.tar   # public commits, plus the archive
python -m atlascc.perf platforms --verify                                    # every fact and where it was read
```

Without a source, loading fails and names the file. `--use-recorded` (or `ATLASCC_USE_RECORDED=1`) uses the recorded
values instead; those facts, and every quantity built on them, get status `recorded (source not read)`.
`platforms --verify` reports a missing source as "not checked" and fails only on a difference.

## The bitstream RTL versus the taped-out RTL

The overlay differs from the taped-out atlas-npu `0079c05` in these files only: `MemoryPerf.scala` (new),
`MregFile.scala`, `ScalarCore.scala`, `ScalarCoreBundles.scala`, `CSRFile.scala`, `DMA.scala`,
`InstrMem.scala`, `VMEM.scala`, `AtlasCore.scala`, `AtlasTile.scala`, `WithAtlasTile.scala` and
`AtlasCluster.scala`. Every change is performance instrumentation (PMU events, the DMA latency tracker, perf
wires out of the units). Compute and memory timing are those of the taped-out chip, so cycle counts measured on
TL100 carry over to the silicon apart from the DRAM path, whose clock differs (see `platforms/board.json`).

## Facts that need their conditions

The platform files record these with their sources; quote them with the condition:

- DMA "channels" are 8 command slots behind one in-order issue pointer: more slots add no bandwidth.
- The LSU issue contract is 35 cycles per command; the hardware accepts the next one at 34 (`lsu.busy_cycles`).
- On a contract violation the VPU overwrites the command in flight, while the MXU, LSU and XLU drop the new one.
- Column reductions run at 7.9 element ops per cycle per slot (129 cycles for 1,024 elements).
- 1,024 MAC/cycle per MXU is the minimum stride, sustained only under the conditions of `mxu.tile_cycles`
  (alternating accumulators on MXU0, weights reused on MXU1); 2,048 for both needs operands resident or reused in MREG.
- VMEM's 6 banks are contiguous 256 KiB blocks of the address space.
- PMU `event` counters stop at ECALL even while a unit is still busy; `core.instructions_retired`, the DMA and the
  IMEM counters are always on.

## Derived facts

Facts with status `derived` were read from these files by inspection: their sources (file and lines) and values are
in [PLATFORMS.md](PLATFORMS.md), generated from the platform files. Those with a check formula are computed from the
other facts at load time and the written value is checked; the others (`informational`, and the files' `inspected`
lists) keep their recorded values. [METHODOLOGY.md](METHODOLOGY.md) explains how the PMU counts them (gating,
`computeBusy` and `dataBusy`).
