# atlascc perf commands

Files under `docs/perf/results/` are written by `examples/perf/reproduce_results.sh`; they are not committed.
There are seven commands: `platforms`, `intensity`, `compiled`, `utilization`, `roofline`, `log` and `artifacts`. Each has below its purpose, its usage, one example and an excerpt of what the example printed in this repository. An old command name (`verify-platforms`, `fetch-sources`, `metrics`, `kernel`, `binary`, `census`, `dispatches`, `report`, `trace`) prints the command that replaces it. `python -m atlascc.perf CMD -h` lists every flag. The formulas behind the numbers are in [METHODOLOGY.md](METHODOLOGY.md), and [MEASURING.md](MEASURING.md) covers the run logs the measured commands read.

The examples run from the atlascc checkout after this setup. `@k32-matmul` and `@tinyllama-tl100-tiles` name artifacts in `artifacts/`: compiled programs with their recorded TL100 runs. An `@NAME` input stands for the input of the kind a command wants, the compiled program or the latest run. The repository holds their manifests; the files come from the artifact store (`$ATLASCC_ARTIFACT_STORE`) or the manifests' locations, checked by sha256 (`artifacts fetch NAME` fills the store). `TINYLLAMA_DEPLOY` is a Merlin deployment outside this repository, needed only for the graphs and `program.json` of `compiled --graphs` and `utilization --trace`.

```bash
export PYTHONPATH=src:examples/perf/tour
O=$(mktemp -d)
TINYLLAMA_DEPLOY=../merlin/out/experiments/atlas/tl100/tinyllama-cpu-order
```

## platforms

`platforms` lists each platform's peak and DRAM roofs, or every fact and derived quantity of one platform with `--show ID` (`--markdown` writes [PLATFORMS.md](PLATFORMS.md)). `--verify` reads every RTL fact from its source ([RTL.md](RTL.md)), prints each with where it was read, and fails on a difference; a source that is not available is reported as not checked. `--fetch` fills the source cache (`--offline`: from the build archive only). `--metrics` prints the catalog, one line per metric with its unit and formula (`--markdown` writes [METRICS.md](METRICS.md)).

`platforms [--show ID] [--markdown] [--verify] [--fetch [--offline]] [--metrics]`

```console
$ python -m atlascc.perf platforms
board      silicon   peak 2,048 MAC/cycle; DRAM roofs: none confirmed
npu-model  model     peak 2,048 MAC/cycle; DRAM roofs: npu_model DRAM curve, reads 1.363 B/cycle, npu_model DRAM curve, writes 1.477 B/cycle
tl100      fpga-sim  peak 2,048 MAC/cycle; DRAM roofs: serial-TL raw (32 bit x link clock) 0.8 B/cycle, serial-TL protocol ceiling, reads 0.2133 B/cycle; reference rates (not roofs): K64 DMA, 1 KiB fenced transfers: reference rate (lower bound on sustained) 0.08672 B/cycle
$ python -m atlascc.perf platforms --verify      # excerpt
tl100: ok
  41 rtl facts from 17 files, 19 computed by their check, 2 recorded (software, model, measured, unconfirmed or inspected)
  atlas-npu/src/main/scala/atlas/common/MxuParams.scala: cache, ucb-bar/atlas-npu@bb5624f182a6
    mxu.accum_format='BF16' mxu.accum_rows=32 mxu.cols=32 mxu.input_format='E4M3' mxu.rows=32 mxu.weight_slots=2
  firechip/Penguin26Configs.scala: archive share-rpmu-tl100.tar!share-rpmu-tl100/src/Penguin26Configs.scala
    clock.core_hz=500000000 clock.serial_tl_hz=100000000
tl100-rtl: ok
$ python -m atlascc.perf platforms --metrics
mfu                                        ratio      W / (P * C)
hfu                                        ratio      W_issued / (P * C)
```

## intensity

Counts the work and traffic of a graph and gives its operational intensity.

`intensity TARGET [--level model|layer|op] [--traffic ideal,unfused,vmem] [--batch B | --scale-batch B] [-o work.json]`

```console
$ python -m atlascc.perf intensity tour_kernels:decoder_layer --traffic ideal,unfused,vmem -o $O/layer.json
MACs       1,413,481,472  (padded to the 32x32x32 tile: 1,413,513,216; padding efficiency 1)
VPU ops    1,478,784  {'transcendental': 217152, 'binary': 1028160, 'reduction': 196608, 'unary': 36864}
ideal          44,310,592 B        63.8 FLOP/B        31.9 MAC/B  (theoretical)
unfused        52,561,216 B       53.78 FLOP/B       26.89 MAC/B  (estimated)
vmem           44,589,120 B        63.4 FLOP/B        31.7 MAC/B  (estimated)

  layer    MACs           pad eff  Q.ideal B   FLOP/B  Q.unfused B  FLOP/B  Q.vmem B    FLOP/B  fits VMEM
  rope     1,024          0.03125  64          32      8,512        0.2406  8,256       0.2481  True
  layer    1,413,480,448  1        44,310,528  63.8    52,552,448   53.79   44,580,864  63.41   False
```

`MACs` is `W`, the padded count is `W_pad` and their ratio the padding efficiency. `VPU ops` are the element ops by class. Each traffic line gives the bytes `Q.x`, `2 W / Q.x` in FLOP/B and MAC/B, and the kind. The layer table repeats that per layer, and `fits VMEM` says whether the layer's intermediates fit the `--budget` (default 768 KiB). `--level op` also lists the largest matmul ops and keeps every node in the JSON, which `compiled --graphs` and `--op` need. For an `hf:` target, `--phase prefill|decode`, `--seq` and `--context` set the shape. `--batch B` exports at batch B, and `--scale-batch B` derives batch B from the batch-1 graph. `--policy atlas|captured` sets tensor sizes.

### One op or layer as a kernel

With `--op` or `--layer`, `intensity` takes one op or layer out of the graph and gives its ladder of bounds on every roof, with no run.

`intensity TARGET --op REGEX | --layer REGEX [--deployment COMPILED] [--mxu mxu0|mxu1] [-o kernel.json]`

```console
$ python -m atlascc.perf intensity tour_kernels:decoder_layer --op q_proj --deployment @k32-matmul -o $O/q_proj.json
work       134,217,728 MACs, padded 134,217,728 (padding efficiency 1); M x K x N 32 x 2048 x 2048
traffic    ideal         4,456,448 B (read 4,325,376, write 131,072)      60.24 FLOP/B  theoretical
traffic    pattern       8,519,680 B (read 8,388,608, write 131,072)      31.51 FLOP/B  estimated
     level                                                                            one MXU  both MXUs  serial  bound  kind
  2  compute-only attainable (padding, VPU)                                           100.00%  100.00%    -       mxu    analytical
  3  compute utilization (resident kernel)                                                                               needs C_k, resident
  4  kernel attainable, ideal traffic, serial-TL protocol ceiling 0.2133 B/cycle      0.64%    0.32%      0.32%   dram   analytical
  4  kernel attainable, pattern traffic, serial-TL protocol ceiling 0.2133 B/cycle    0.33%    0.17%      0.16%   dram   estimated
```

`--op` matches a whole node name or the end of its module path; `--layer` matches the end of a layer name. The `ideal` traffic is what the kernel reads and writes once each. With `--deployment`, the compiled traffic is `issued` when the program is this kernel's, or `pattern` (estimated) when the program's bytes per matmul and per output tile are applied to this kernel. Each ladder row gives the level, one MXU, both MXUs, no overlap between resources (`serial`), the bound and the kind; levels 3 and 5 need a measured kernel window. TARGET may also be a work file written with `--level op`. The `-o` file is a work file for `utilization --scope kernel` and `roofline`.

## compiled

Reads a compiled program's issued matmuls, VPU instructions, DMA bytes and launches, and checks them against a run, the graphs it was compiled from and `program.json`. `--dispatches` adds the per-dispatch intensity.

`compiled COMPILED [--isa DESIGN|VIEW] [--elf chip.elf] [--measure RUN] [--graphs G... | --spec SPEC] [--program program.json] [--dispatches] [-o compiled.json]`

```console
$ python -m atlascc.perf compiled @k32-matmul --measure @k32-matmul -o $O/k32-compiled.json
matmuls    mxu0 0, mxu1 1  W_issued 32,768 MAC
DMA        read 2,048 B in 2 transfers, write 2,048 B in 2; Q.issued 4,096 B
intensity  16.0000 FLOP/B issued (2 W_issued / Q.issued)
dma.read.bytes_completed                      2,048            2,048            0
lsu.vload_active_cycles                          68               68            0
mreg.read_rows                                  128              128            0
mxu1.compute_cycles                              34               34            0
```

`COMPILED` is a deployment directory, one tile program, or a `compiled -o` JSON. With `--measure`, the table compares each predicted counter with the run and the difference: 28 counts (DMA, commands, instructions, LSU lines, rows and busy cycles, XLU, and the MREG and VMEM traffic summed over banks) and 4 busy counters (`mxuN.compute_cycles`, `mxuN.data_cycles`) predicted for commands that do not overlap. All 32 are exact on K32, K64 and TinyLlama. The exit status is 1 if any differs or a check fails. `--isa` decodes `program.bin` with ISA tables (a design directory or an ISA view); without it the tool tries the design of the artifact or beside the tile, then reads `machine.mlir`. `--elf` checks that a linked ELF embeds exactly the deployment's tile programs.

```console
$ for phase in prefill decode; do python -m atlascc.perf intensity $TINYLLAMA_DEPLOY/deploy-source/$phase/model.pt2 \
      --name tinyllama --phase-label $phase --level op -o $O/tinyllama-$phase.json; done
$ python -m atlascc.perf compiled @tinyllama-tl100-tiles --graphs $O/tinyllama-prefill.json $O/tinyllama-decode.json \
      --program $TINYLLAMA_DEPLOY/f2-deployment/program.json -o $O/tinyllama-compiled.json
census     W_device 32,163,495,936 MAC, W_host 131,072,000 MAC, Q.device 2,003,226,016 B; launches 35,904 predicted from the graphs, 35,904 compiled: check pass
call map   pass []
```

`--graphs` takes the phase graphs, or work files written with `--level op`, in execution order. They give the census: the graph's placement (`W_device`, `W_host`, `V_device`, `Q.device`) merged with the program's issued work, and the launches the graphs' GEMM shapes predict checked against the compiled ones. `--program` (default: `program.json` beside `compiled/`) matches each device call with its graph node in order. The `-o` JSON holds the analysis with that census; `utilization` takes it as the compiled program.

### Per-dispatch intensity

`compiled --dispatches` gives FLOP and bytes per dispatch under each memory model, the expected and actual loads of each operand, and the program totals as ratios of sums ([METHODOLOGY](METHODOLOGY.md#intensity-of-a-whole-program)).

`compiled COMPILED --dispatches [--graphs G... | --spec SPEC] [--program program.json] [--measure RUN] [--gemm M K N] [--k-steps N] [--top N]`

```console
$ python -m atlascc.perf compiled @tinyllama-tl100-tiles --program $TINYLLAMA_DEPLOY/f2-deployment/program.json \
      --graphs $TINYLLAMA_DEPLOY/deploy-source/{prefill,decode}/model.pt2 --measure @tinyllama-tl100-tiles --dispatches --top 4
group                          phase    count     MFLOP      once B  expected B  compiled B  share  A exp/act  B exp/act seeds reload  AI once  AI impl    AI hw  why
qlinear 32x2048x5632 gate_proj prefill     44     738.2  11,960,320  23,429,120  23,429,120  25.9%    176/176      W 1/1     -  1.000    61.72    31.51    31.51  tiling re-reads (A x176)
qlinear 1x2048x5632 gate_proj/ decode      44      23.1  11,547,648  11,906,048  23,429,120  25.9%   176/5632      W 1/1     -  1.968    1.998   0.9846    31.51  tiling re-reads (A x176); DMA padding (M = 1 moved as 32 rows)
qlinear 32x5632x2048 down_proj prefill     22     738.2  11,845,632  23,724,032  23,724,032  13.1%      64/64      W 1/1     2  1.000    62.32    31.12    31.12  tiling re-reads (A x64); K split in 3 chunks (partial-sum seeds and extra writes)
totals (ratio of sums: sum(count x FLOP) / sum(count x bytes); never a mean of intensities)
  device (Q.device)                       2,003,226,016 B  useful 32.11 FLOP/B  [analytical]
  compiled (Q.issued)                     3,983,671,296 B  useful 16.15 FLOP/B  issued 31.32 FLOP/B (intensity.compiled)  [analytical]
  measured DMA   read 3,910,139,904 B, write 73,531,392 B; compiled 3,983,671,296 B; measured - compiled +0 B
  ideal (first touch, Q.ideal)            2,203,464,664 B  29.31 FLOP/B (intensity.ideal)  [analytical]
```

A device dispatch is one accelerator call, grouped with the calls of the same op, GEMM shape and tile programs; `count` is how often the group runs. Bytes per dispatch: `once` is each operand and output once at the MXU formats, `expected` the tiling formula with K-split seeds, and `compiled` the DMA the launches move, decoded from the tile programs. `A exp/act` and `B exp/act` are the expected and actual loads of each operand (`W` when B is a stored weight), `seeds` the partial-sum reads, and `reload` is `compiled / expected`. `why` names what the bytes above `once` come from. AI is useful FLOP over `once` and over compiled bytes, and issued FLOP over compiled bytes. The totals divide summed FLOP by summed bytes per model, for the device calls and for the whole workload with host nodes. The host block lists host nodes with their FLOP and the bytes they touch; they move no Atlas DMA. `--spec` multiplies each phase by its count. Without graphs, `--gemm M K N` gives a kernel's shape (one launch of one tile is read as one output tile). The `-o` JSON holds every group, the per-tile operand bytes and the checks under `dispatches`.

## utilization

Evaluates every metric for one window: the windows it uses, the consistency checks, busy and utilization per unit, the headline metrics and every bound.

`utilization [WORK] [RUN] [CENSUS] [COMPILED] [--platform ID] [--scope application|phase|kernel] [--sustained B --sustained-receipt FILE] [--window-cycles N] [--all] [--markdown] [-o metrics.json]`

```console
$ python -m atlascc.perf utilization docs/perf/results/work/tinyllama-tl100-window.json @tinyllama-tl100-tiles -o $O/tinyllama.json
window     321,361,071,413 cycles (firesim); PMU readout check: ok
C_a        37,021,403,066 (Atlas-active window, pmu.core.run_cycles)
scope      application: mfu 0.0049% measured over C; atlas_active_mfu 0.0424% over C_a; atlas_enabled (C_a / C) 11.5202%
compiled   .../tinyllama-tl100-tiles/compiled: check pass; predicted PMU counters: 32 of 32 exact
consistent yes (67 checks)
  unit               busy               issued util.      useful util.      useful/busy        issued/busy
  mxu1               0.0201% measured   0.0190% measured  0.0098% measured  48.5294% measured  94.1176% measured
  dma (any channel)  11.4411% measured  5.7249% measured  -                 -                  50.0384% measured
  core: core.executing 0.0791%; core.dma_fence_stall 99.3133%; core.other_stall 0.5884%
  metric                     value        kind      evidence or reason
  mfu [C]                    0.0049%      measured  counted, derived, measured
  atlas_active_mfu [C_a]     0.0424%      measured  counted, derived, measured
  traffic@roof               scope     max      serial   one MXU  bound  kind        roofline efficiency
  ideal@dram.link_protocol   workload  0.1527%  0.1511%  0.3054%  dram   analytical  3.2130% max, 3.2478% serial over C (measured)
  issued@dram.link_protocol  device    0.0854%  0.0843%  0.1707%  dram   analytical  49.6948% max, 50.3254% serial over C_a (measured)
reference rate, not a roof: K64 DMA, 1 KiB fenced transfers: reference rate (lower bound on sustained), 0.08672 B/cycle; ...
```

Inputs are recognized by path ([README](README.md#inputs)); `--work`, `--measure`, `--census` and `--binary` (the compiled program) name them explicitly. The blocks are:

- `window`: `C`, `C_a` and, in kernel scope, `C_k` (or why kernel scope is refused), and the PMU readout check.
- `receipt`: where the JSON was written, the tool commit and the inputs it hashed.
- `scope`: the level, its metric and window, `atlas_active_mfu` and `atlas_enabled`.
- `compiled`: the program's check and how many predicted counters equal the run.
- `consistent`: the consistency checks ([METHODOLOGY](METHODOLOGY.md#consistency)). A failure prints `problem    inconsistent: ...`, shows the affected metrics as `INCONSISTENT` and makes the exit status 1. TinyLlama's work with K32's receipt fails.
- `units`: busy, issued and useful utilization, useful per busy and issued per busy for each unit; the lines below give the metrics shown beside each unit (the core's stall attribution, the DMA's per-direction bytes and link occupancy).
- `headline`: `mfu`, `hfu`, `atlas_active_mfu`, `compute_utilization` (and `streamed_kernel_utilization` in kernel scope), `attainable_utilization` and `roofline_efficiency`, each with its window, kind and evidence, or the reason it is unavailable and what to pass.
- `attainable`: compute only, then every bound per traffic model and DRAM roof with its scope (workload or device), `T_sol.max` and `T_sol.serial` utilizations, one MXU, the bound, the kind and the roofline efficiency over its window.
- `reference rate`: observed rates that are not roofs, with the utilization at that rate.

Last come all other available metrics with their unit, window, kind and value, or every metric with `--all` (`--family` keeps some families). `--sustained B` gives `B_sus` for the headline bound; it is `measured` only with `--sustained-receipt FILE`, the probe run that measured it, and `estimated` otherwise. `--window-cycles N` replaces `C`; the PMU counters cover the whole run, so every PMU-based metric is then unavailable. `--scope kernel` needs the compiled deployment, to show the window is one device call; `C_k` is then `pmu.core.run_cycles`.

### Markdown

`--markdown` prints the same result as Markdown: what [REPORTING.md](REPORTING.md) asks a number to state (platform, workload, window, scope, notes and receipt), then the units, the headline, attainable per roof, the reference rates and every other available metric. Given metrics files (`utilization -o`) alone, `utilization` shows each as it was written, in text or Markdown.

```console
$ python -m atlascc.perf utilization $O/tinyllama.json --markdown
- Window: 321,361,071,413 cycles (firesim); PMU readout check: ok
- Scope: application: mfu 0.0049% measured over C; atlas_active_mfu 0.0424% over C_a; atlas_enabled (C_a / C) 11.5202%
| mfu [C] | 0.0049% | measured | counted, derived, measured |
| ideal@dram.link_protocol | workload | 0.1527% | 0.1511% | 0.3054% | dram | analytical | 3.2130% max, 3.2478% serial over C (measured) |
```

### Trace windows

`utilization --trace` turns a run with region markers into measured cycles, device MACs, `window_mfu_device_macs` and HFU per 32-call window and per phase.

`utilization COMPILED RUN --trace --program program.json --graphs PHASE.pt2... [-o trace.json]`

```console
$ python -m atlascc.perf utilization @tinyllama-tl100-tiles --trace \
      --program $TINYLLAMA_DEPLOY/f2-deployment/program.json \
      --graphs $TINYLLAMA_DEPLOY/deploy-source/{prefill,decode}/model.pt2 -o $O/trace.json
call map: pass []
  calls      cycles           dev         host  device MACs     win. MFU dev  HFU       phases
  0-31       4,434,401,912    9           23    1,417,674,752   0.01561%      0.01561%  prefill
  0-639      92,159,362,569   20 windows        29,938,941,952  0.01586%      0.01586%  prefill
  640-671    87,157,601,144   1 windows         1,255,145,472   0.00070%      0.00079%  prefill+decode
  0-1320     321,360,958,106  42 windows        32,163,495,936  0.00489%      0.00948%  all windows
```

`call map: pass` means every device call matched the graph's Atlas nodes in order. Each window row gives the calls, the cycles, the device and host calls, the device MACs, `window_mfu_device_macs` (device MACs over `P` and the window, whose cycles include the host calls) and HFU, then the phases; the totals per phase and over all windows follow. The exit status is 1 if the call map fails.

## roofline

Plots work, kernel, metrics and compiled-program files on a platform's roofline.

`roofline INPUT[=LABEL]... [--platform ID] [--label TEXT]... [--traffic ideal,vmem,unfused] [--title TEXT] [--simple] [--no-references] [--data roofline.json] -o roofline.png`

```bash
python -m atlascc.perf roofline docs/perf/results/work/tinyllama-tl100-window.json $O/tinyllama.json=run \
    $O/q_proj.json --data $O/roofline.json -o $O/roofline.png
```

It prints the path of the PNG. x is FLOP per DRAM byte and y is GFLOP/s at the platform clock, or FLOP/cycle on `board`. The default view draws every line of `roofline.ceilings(platform, runs)`: both MXUs and one MXU, labelled at the right end; every memory roof, labelled on the line with its B/cycle (equal roofs, such as the read-only and write-only protocol ceilings, as one line); and a dot with its FLOP/B where each roof meets the peak. Reference rates (K64's DMA rate and each metrics input's DMA rate while outstanding) are dotted and lighter, end in open space and have no ridge: they are not bounds. Each workload gets one colour and one direct label. Each point is drawn at every traffic model it has: circle for ideal, square for the VMEM estimate, triangle for unfused, diamond for the compiled program, filled for an achieved rate (measured or simulated). A thin guide runs from the x axis to each point of the workload's first traffic model, with its intensity printed at the axis. A measured point more than 1.25 times below its bound has a drop line to the bound at the same intensity, labelled with the factor. Hollow points sit on the primary DRAM roof, which is the protocol ceiling on TL100. `--simple` draws only the peak and the primary roof. `--no-references` leaves out the reference rates. `--data` writes the numbers, including the ridge points (5,120 and 19,200 FLOP/B for the two TL100 DRAM roofs) and every ceiling under `ceilings`.

## log

Checks a run against the log contract of [MEASURING.md](MEASURING.md) and says which metrics it can support.

`log RUN [--platform ID] [--source SOURCE] [--elf ELF|SHA256] [--tag TAG]`

```console
$ python -m atlascc.perf log @tinyllama-tl100-tiles
status     0, window 321,361,071,413 cycles, COMPLETE
pmu        228 of 228 counters; identities hold
trace      42 REGION markers (TL100), stages MAIN, WINDOW_CLEARED, BOUND, PROGRAM_RETURNED, HASH_AND_PMU: 42 windows
verdict    usable for headline metrics, units table, trace windows
```

`RUN` is a UART log, a receipt, npu_model stats, a FireSim results directory or an artifact run. Earlier lines name the source it detected and check the AGFI and hardware config against the platform.

## artifacts

Lists, checks, fetches and adds artifacts ([artifacts/README.md](../../artifacts/README.md)). `artifacts/` holds a manifest per artifact and a `run.json` per run; each file is referenced by path, size, sha256 and locations, and read from the artifact store, `$ATLASCC_ARTIFACT_STORE` (default `~/.cache/atlascc/artifacts`), or copied there from its locations (a path relative to `$MERLIN_ROOT`, an absolute path, or an `https://` URL; `s3://` is listed only).

`artifacts list | show NAME | check [NAME] | fetch NAME [--from DIR|URL] | path NAME [PATH] | add NAME --from PATH [--run LOG|DIR] [--platform ID] [--store]`

`check` validates every manifest, and the hashes and runs of the files available here; the others are reported as not available here. `fetch` copies an artifact's files into the store, found at their locations or under `--from DIR` (by path, location, or size and sha256) or `URL/<path>`. `path` prints a store path for scripts. `add` writes a manifest (and a `run.json` with `--add-run`) and copies nothing into the repository; `--store` also copies the files into the store.

## From Python

```python
from atlascc.perf import models, traffic, metrics, platform
work = models.from_factory('tour_kernels:matmul')
work['traffic'] = traffic.traffic(work)
result = metrics.evaluate(platform.load('tl100'), work=work, traffic=work['traffic'])
print(result['attainable']['ideal@dram.link_protocol']['utilization'])    # 0.00494, DRAM-bound
```
