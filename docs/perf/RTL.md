# RTL sources of the platform facts

The FireSim image `agfi-01801609946571cda` (`FireSimTetheredPenguin26TL100Config`, hw config
`penguin26_rpmu_tethered_tl100_frfcfs_f2`) was built from RTL and configuration files that atlascc does not store.
[`platforms/rtl-sources.json`](../../src/atlascc/perf/platforms/rtl-sources.json) names each file the platform
facts are read from: its repository, commit and path, its sha256, and the facts read from it. The RTL and the
configuration of the bitstream are the source of truth: when another document disagrees (the npu_model spec, agentic
docs, slides), these files win.

## Where the files are

35 of the 37 files are at public commits:

| Files | Repository | Commit |
| --- | --- | --- |
| `atlas-npu/**` (27 files) | ucb-bar/atlas-npu | `bb5624f182a64237a4776a4f74c135d2ebeebe27` (branch `bu-pmu`, the PMU overlay) |
| `bringup-chipyard/AtlasConfigs.scala` | ucb-ee194-tapeout/bringup-chipyard, `generators/chipyard/src/main/scala/config/` | `245f2a9d203be685176cc01e26e28029c5593202` |
| `testchipip/*.scala` (5 files) | ucb-bar/testchipip, `src/main/scala/serdes/` | `c807cad815069bd8779dd700239242a5891498b4` |
| `pmu/tile_pmu.h`, `pmu/pmu_mmio.h` | ucb-bar/pmu, `software/` | `079b96f7b9a0cc5fe405f9bd713741bd64430fdc` |

Two are only in the image owner's build archive `share-rpmu-tl100.tar` (its sha256 is in the manifest):
`firechip/Penguin26Configs.scala` (the FireSim target configs, at `share-rpmu-tl100/src/`) and
`pmu/tile_pmu_platform.h` (generated from this elaboration by ucb-bar/pmu `software/generate_platform_header.py`, at
`share-rpmu-tl100/sw/pmu_check-src/`). The archive also holds every atlas-npu file, inside
`src/atlas-npu/atlas-npu-src.tar.gz`. When one of the two is published, its manifest entry gets the repository and
commit.

## Reading them

Each time a platform is loaded, every fact with status `rtl` is parsed from its file, and that value is used. The
value written in `platforms/*.json` is the expected value, and a difference is an error. A file is read from the
first of these that has it, and every copy must match the manifest's sha256:

1. a checkout passed with `--rtl-root REPO=PATH`, for example `--rtl-root ucb-bar/atlas-npu=../atlas-npu`; a
   published file that differs there fails with "checkout differs" and both hashes;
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
wires out of the units), except that `InstrMem` also accepts TileLink `PutPartialData` host writes. Compute
and memory timing are those of the taped-out chip, so cycle counts measured on TL100 carry over to the
silicon apart from the DRAM path, whose clock differs (see `platforms/board.json`).

## Derived facts and where they were read

Facts with status `derived` were read from these files by inspection. Those with a check formula are computed from the `rtl` facts
at load time; the others keep their recorded values:

- `mxu.tile_cycles` (32): `SystolicArraySequencer.scala` and `InnerProductTreesSequencer.scala`; a 32x32x32
  matmul streams 32 activation rows; back-to-back matmuls latch without a bubble. MXU0 (62-cycle systolic
  pipeline) needs alternating accumulators for a 32-cycle stride; MXU1 (2-stage trees) sustains it on one.
- `mxu.compute_cycles` PMU semantics: `computeBusy = compBusy` covers issue plus fill and drain until the last
  result row is written (an isolated matmul: about 94 busy cycles on MXU0 and 33-34 on MXU1).
  `dataBusy = pushBusy || popBusy`; pushes and pops overlap compute.
- `vpu.issue_slots` (2), `vpu.tile_op_cycles` (65), `vpu.row_reduction_cycles` (38): `VectorFSM.scala`.
- VPU per op (`VectorFSM.scala:161-235,195-216`, lane boxes): every arithmetic lane box has one register stage
  (`numIntermediateStages = 1` in `MulRec.scala`, `ExpLane.scala`, `SinCosVec.scala`; read by `vpu.unit_latency`,
  `vpu.exp_latency`, `vpu.sincos_latency`), so an element-wise op holds its slot 64 + 1 = 65 cycles; VFP8UNPACK emits
  two beats per row and takes 66 (`FP8Unpack.scala`). Double ops (add, sub, mul, pairwise max and min, row
  reductions) take both slots; a single op pairs with another unless the two share logic (the same op, or one of the
  seven `opsShareLogic` groups). Row sum 38, row max and min 33, column reductions 129 cycles in one slot (the
  register pair is read twice, `readLim1 = 127`).
- `xlu.busy_cycles` (65), `xlu.transpose_cycles` (66): `XLU.scala` Idle, 32 read requests, the last response, 32
  writes (busy 65, issue to issue 66; the source comment's "64" is off by one). Commands are accepted only in Idle.
- `mxu.sa_pipeline_latency` (62): `SystolicArray.scala` delays the output valid by `rows + cols - 2`; an isolated
  MXU0 matmul is busy 32 + 62 = 94 cycles (`mxu.matmul_busy_cycles_mxu0`), and a same-accumulator matmul waits 64
  cycles (registered row-0 check), so one accumulator chain runs at 50 % of the MXU0 peak. `mxu.ipt_pipeline_latency`
  (2, `WithInnerProductTrees.scala pipelineDepth`): an isolated MXU1 matmul is busy 34 cycles.
- `lsu.busy_cycles` (34): `LSU.scala` busy covers cycles 1-34 of a command (registered); the next legal issue is 35
  (`lsu.vload_cycles`).
- `serial_tl.flits_per_beat` (3), `serial_tl.phits_per_flit` (2): `TLSerdes.scala` bundle widths (64-bit address,
  8-bit size and source) give an 86-bit A header, 88 bits with head and tail, 3 flits of 32 bit; a 1-phit channel id
  precedes every flit (`Serdes.scala`, 5 channels in `PeripheryTLSerial.scala`). A header-only message (a read
  request, a write acknowledgement) costs 6 link cycles and a 32 B data message 30.
- `lsu.vload_cycles`, `lsu.vstore_cycles` (35): `LSU.scala`.
- `serial_tl.*`: `PeripheryTLSerial.scala`, `TLSerdes.scala`, `TLChannelCompactor.scala`, `Serdes.scala`,
  `Bundles.scala`. A 32 B payload costs 30 link cycles (1 header + 4 data TileLink beats of 8 B, 3 flits of
  32 bit per beat, a 1-phit channel id before every flit); the link is full duplex.
- `coherence.broadcast_trackers` (4): rocket-chip `Broadcast.scala` through `EE290SimConfig`'s
  `WithBroadcastManager` (rocket-chip itself is not vendored here).
- PMU gating: `AtlasCore.scala` `event(...)` counters advance only while `csrfile.io.execRun`;
  `alwaysEvent(...)` counters (all DMA and IMEM events) advance whenever the PMU is enabled.
