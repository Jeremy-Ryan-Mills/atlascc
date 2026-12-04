# TL100 DMA path probe

A bare-metal Penguin26 guest that tells, from one FireSim run of the TL100 image (`agfi-01801609946571cda`,
`FireSimTetheredPenguin26TL100Config`), what limits an Atlas DMA stream on the way to DRAM. It also measures
the sustained bandwidth `B_sus` that `atlascc perf` uses as the attainable DRAM roof (`--sustained`,
[METHODOLOGY.md](../../../docs/perf/METHODOLOGY.md)), and the Mess points npu_model needs for a TL100 memory curve.

## The question

Every DMA beat crosses the 32-bit serial TileLink to the 100 MHz bring-up side. Two explanations fit the
observed 0.08–0.11 B/cycle (K32 0.079, K64 0.087, TinyLlama 0.108):

- **hub.** Penguin26 uses rocket-chip's broadcast hub (`WithBroadcastManager`, 64 B lines; rocket-chip d4796e78
  `tilelink/Broadcast.scala`). It has one A input, served in order (lines 240-252), and one operation per 64 B line
  (lines 429-443). The DMA issues a command's 32 B beats in order. Two consecutive beats share a line, so the second
  waits a full round trip and blocks the input. About two beats are in flight: 64 B per round trip.
- **link.** The serial-TL framing binds: a 32 B data message takes 30 link cycles at 100 MHz, 0.2133 B/cycle per
  direction (0.3556 B/cycle for a 1:1 mix, which uses both directions).

## Cases

One ELF runs 72 cases back to back (the `quick` build: the 10 `d1` and `d3` cases). Each case is its own Atlas stream with its own PMU window, and prints one line.

| Group | Cases | What it settles |
| --- | --- | --- |
| `d1` | `d1.r`, `d1.w` (sequential 32 B addresses) and `d1.r.4k`, `d1.w.4k` (4 KiB apart): 256 isolated 32 B reads or writes each, every command waited for before the next | The unloaded round trip L in cycles, per direction. The PMU's mean A-to-D latency (`lat`), the stream's own timing of every transfer (mean, sd, min, median, max), and the PMU histogram (expected 256–1023 cycles). The fenced-DMA term of the run-time bound uses L |
| `d3` | `d3.{r,w}.{32,64,4k}`: one-beat 32 B commands, 8 outstanding for reads and 7 for writes, DRAM stride 32 B, 64 B, 4 KiB; 64 KiB each | The decisive test. hub: stride ≥ 64 B is about 2× stride 32 B (4 trackers, capped at 0.2133). link: equal rates |
| `d2` | `d2.r.{32,256,1k,4k}.s{1,2,4,8}` and `d2.{w,m}.{32,256,1k,4k}.s{1,2,4,7}`: 48 points, about 64 KiB each (16 KiB for 32 B × 1; 256 KiB for `d2.r.4k.s8`, `d2.w.4k.s7`, `d2.m.4k.s7`) | hub: flat across slots, and across sizes from 1 KiB up; mixed ≈ one direction. Every point ≤ 0.2133 per direction; saturated and limit-blocked 0; about 5 beats in flight |
| `ms` | npu_model's Mess points: `ms.ld`, `ms.st` (unloaded, load and store probe), and `ms.<rd>.<bg>.<size>` for rd {100, 50, 0} × bg {2, 7} × size {256, 4k} | A TL100 bandwidth-latency curve for npu_model's `CurveMemoryBackend` |

`d3.r.32` and `d2.r.32.s8` (likewise `d3.w.32` and `d2.w.32.s7`) are the same stream, run twice: their ratio is
the run's own repeatability.

The first probe's three corners (4 KiB × 8 outstanding, 16 MiB each) have run on TL100
(`merlin/out/experiments/atlas/tl100/dma-probe/run-merlin-tl100-20261204t0026`). The results:

- read 0.1132 B/cycle, with 5.73 beats in flight and a 1,619-cycle mean latency;
- write 0.1306 B/cycle, with 5.67 beats in flight and 1,390 cycles;
- mixed 0.1210 B/cycle;
- saturated and limit-blocked 0, and request backpressure 99.6 % of the window, in every corner.

This probe does not repeat them. The 4 KiB points with the most outstanding (`d2.r.4k.s8`, `d2.w.4k.s7`,
`d2.m.4k.s7`, 256 KiB each) stand in for them as an in-run cross-check.

The hub model reproduces the read corner at an unloaded round trip of 415 cycles: 0.1132 B/cycle, 5.73 beats in
flight, 1,619 cycles. The write corner needs about 340 cycles. Those are its predictions for `d1.r` and `d1.w`.

The DRAM addresses lie in the window the TL100 deployments already use for DMA (0x90000000–0xC0000000). Reads
sweep up from 0x90000000, writes from 0xA0000000, and mixed writes from 0xB0000000. Loads land in VMEM bank 0 and
stores read from bank 1. A sweep case's stream is one loop. It waits on channel c (`DMA.WAIT`) before reusing it, so
at most `slots` commands are outstanding. Mixed rounds alternate load and store commands; on 7 channels a round
has 14 commands.

The DMA engine's 8-entry command ring imposes two rules, and `probe_spec.check_ring` checks both on every executed
trace:

- **Overwrite.** A command goes into the next ring slot without a ready handshake (atlas-npu `DMA.scala`:
  `commandQueue`, `enqueueIdx`). Command k must therefore not be issued before command k−8 is known complete.
- **Stale store prefetch.** The VMEM read sequencer is enabled by
  `slotActive(requestIdx) && currentCmdIsStore && !vmemReadComplete`, without `!slotDispatched`. With 8 commands
  live, the issue pointer can wrap onto a store that is dispatched but not yet complete, and it reads that store's
  buffer again. Those beats, with `vmemReadComplete` set, feed the next store dispatched, possibly in a later
  launch. A different buffer then sends wrong data. A larger store hangs, because it waits for beats that are
  never read.

The first Verilator run of this probe hit the second rule. `d3.w.4k` stored `d3.w.64`'s marks in its first
block (the Verilator log of that run). Stores therefore stay at 7 outstanding, which is
atlas-mlir's limit (`kAtlasDMALaunchWindow` = slots − 1); reads keep 8.

npu_model's Mess programs `ms.0.7.*` issue 8 launches in their first round, the first a store. Its prefetched
beats are consumed by the same channel's identical store in the next round, so `check_ring` accepts them. They
are kept as written. atlas-mlir's timing verifier also rejects a DMA that is still in flight at a loop back edge,
so it refuses these deliberately untimed loops, as it refused the first probe's.

A Mess case is npu_model's `scripts/gen_dma_probe_programs.py` program, instruction for instruction. Channels
1..bg each re-issue a `size` B transfer 4 times; the first ceil(rd %) of them load. Channel 0 times one 32 B access,
issued after the first round, with the Atlas cycle CSR (0xC00). The only change is that the probe cycles and the
traffic-phase cycles are stored to VMEM with `SW`, because the raw launch reserves DBG0/DBG1 for its completion
marker. Background buffers are spaced by max(size, 1 KiB) in VMEM, as the original spaces them in DRAM.

## Files

| File | Role |
| --- | --- |
| `probe_spec.py` | The case table, each case's command trace, the stream interpreter, and the two models (`simulate`): beat-level runs of the trace through the DMA engine's rules and then the hub plus link, or the link alone. Constants come from the tl100 platform facts. |
| `gen_program.py` | Writes each case as Atlas machine IR, verifies it with `atlas-opt --verify-atlas-machine-stream`, and encodes it with `atlas-emit`; nothing is hand-encoded. It then runs the words and checks the trace against the case table, the ring rule, the bounds and the budget. `gen_program.py verify GEN` re-checks a generated directory. |
| `probe.c` | The guest harness (Baremetal-IDE glossy, penguin26 platform). |
| `chip_platform.py` | Makes the TL100 CHIP platform files with atlas-mlir's deployment code (`prepare`) and qualifies the linked ELF (`qualify`). |
| `dma_probe.cmake` | Adds the `dma_probe` target to a Baremetal-IDE build (`CMAKE_PROJECT_INCLUDE`). |
| `build.sh` | Generates and verifies the streams, prepares the platform, configures, builds, qualifies, and stages the workload. |
| `split_uart.py` | Analyzes the UART log: the table and verdicts, npu_model's corner predictions (`--npu-predictions`), and `--json` for `atlascc perf` and npu_model's `compare_probe.py`. |
| `spike_check.py` | Runs the ELF in Spike against a scripted Atlas and PMU double that plays either model. |
| `check_npu_model.py` | Runs the streams on npu_model, both functionally and on its cycle model. |

## Build

```bash
export ATLAS_MLIR=<atlas-mlir checkout> ATLAS_F2_PMU_PLATFORM=<the TL100 image's staged platform.json> RISCV=<riscv-tools prefix>
examples/perf/dma-probe/build.sh OUT        # ATLASCC=<atlascc> when the sources live outside atlascc
```

The toolchain and platform pieces are those of the first probe: Baremetal-IDE `076e2db`, the chipyard 1.14.0
toolchain, atlas-mlir `python/`, `runtime/` and `build/bin`, and the TL100 `platform.json`.
`chip_platform.py prepare` takes `crt0.S`, `trap.S`, `chip.ld`, the PMU headers and the board settings
(500 MHz, 115200 baud, tohost) from atlas-mlir, exactly as a deployment `chip.elf` gets them. `qualify` runs
the deployment startup check, then checks the stack bound, the entry, the loads and the linked clock, and writes
`OUT/qualification.json`.

`build.sh` writes `OUT/gen/` (streams, `programs.json` with the case table, static predictions and budget, and
`verify.json`). It also writes `OUT/dma_probe.elf` with its sha256, map and dump, `OUT/build.json`, and
`OUT/workloads/p26-chip-dma-probe{.json,/dma_probe.elf}`. The JSON is the image bundle's own
`p26-chip-pmu-check.json`, renamed. The build id printed at start-up is a digest of `probe.c`, the generated
programs, `probe_spec.py` and `gen_program.py`. `build.json` maps it to the ELF's sha256.

`PROFILE=quick build.sh DIR` builds the `d1` and `d3` cases alone. `PLATFORM=SIMS PMU=0 build.sh DIR` builds the `sims` profile for the EE290SimConfig Verilator simulation. It has
every stream shape with fewer bytes, glossy's defaults, an HTIF exit, and no PMU (that RTL has no PMU overlay).

## Run on TL100

Use AGFI `agfi-01801609946571cda` with hardware config `penguin26_rpmu_tethered_tl100_frfcfs_f2`, test
`dma-probe`, and plusargs `+max-cycles=2000000000 +fesvr-step-size=128`. Require `DMA PROBE COMPLETE PASS` and
`ATLAS COMPLETE`. The workload JSON and the ELF name are those of the first probe.

Expected guest time is about 0.59 G cycles (`programs.json` `budget`; the `quick` build about 0.11 G):

| Part | Arithmetic | Guest cycles |
| --- | --- | --- |
| UART | about 10,900 characters (at most 20,000) × 43,400 cycles | 0.47 G |
| Data | 4.4 MB at 0.08 B/cycle, or at the slower model rate when that is lower (L = 1023) | 0.08 G |
| d1 round trips | 1,024 × 1023 cycles | 0.001 G |
| Host and boot | 72 × 0.2 M + 20 M | 0.034 G |

No case starts after rdcycle 1.75 G. No case is waited for past 1.9 G, and a case that times out still prints its
PMU window. The run therefore always reports before the 2 G cap.

## UART records

```
DMA PROBE START build=<16 hex> cases=72 pmu=1
DP <i> <name> W=<window> rb= wb= ti= rc= wc= ac= oc= rw= bp= sat= lim= rl= wl= [h= lat= rt= sd= min= p50= max=] [pr= ph=] ok
...
DMA PROBE COMPLETE PASS failed=0 stopped=0 cycle=<rdcycle>
ATLAS COMPLETE
```

| Key | Counter |
| --- | --- |
| `W` | rdcycle window of the launch (500 MHz) |
| `rb`, `wb` | `dma.read.bytes_completed`, `dma.write.bytes_completed` |
| `ti` | `dma.read.transactions_issued` + `dma.write.transactions_issued` |
| `rc`, `wc` | `dma.read.transactions_completed`, `dma.write.transactions_completed` (the latency counts) |
| `ac` | `dma.active_cycles` (B/active, as npu_model reports it) |
| `oc`, `rw` | `dma.outstanding_cycles`, `dma.response_wait_beat_cycles` |
| `bp` | `dma.request_backpressure_cycles` |
| `sat`, `lim` | `dma.saturated_cycles`, `dma.limit_blocked_cycles` |
| `rl`, `wl` | `dma.read.latency_cycles_sum`, `dma.write.latency_cycles_sum` |
| `h` | d1 only: that direction's `latency_0_15` … `latency_1024_plus` |
| `lat` | d1 only: the round trip as the PMU counts it, mean A-fire to D-fire cycles (`rl/rc` or `wl/wc`), one decimal |
| `rt`, `sd`, `min`, `p50`, `max` | d1 only: the stream's timing of each transfer (cycle CSR before the command and after its `DMA.WAIT`, stored to VMEM with `SW`): mean, standard deviation, minimum, median, maximum, in cycles. It includes the command issue, about 3 cycles above `lat` |
| `pr`, `ph` | Mess only: the probe's and the traffic phase's cycles, measured by the stream |

The guest checks every case itself. It compares the PMU bytes, commands, issued and completed transactions, and
beats with what the stream requests. It checks the data of every load position's last block and every store
position's first and last block (marks written before the launch), and the Mess result words. A failing case
ends with `FAIL st=<atlas_host result> pmu=<n> data=<n>` and adds a `DP PMU …` or `DP DATA …` line per mismatch.
The tohost exit code is 0; or the number of failed cases (at most 99), plus 100 if the run stopped early or Atlas
did not finish; or 200 or 201 for a missing TL100 PMU or a failed `atlas_host_init`.

## Analyze

```bash
python3 split_uart.py dma-probe.uartlog --json summary.json [--npu-predictions <npu-tl100>/results/probe_predictions.json]
```

The table shows each case's measured B/cycle beside the hub and link predictions. Both predictions are evaluated
at the unloaded round trip that this run measured in `d1`. The table also gives the closer model (`=` where the
two agree within 5 %, so the case cannot separate them), beats in flight, mean latency, backpressure share,
saturated cycles and limit-blocked cycles. The verdicts follow the table:

- `d3`: the stride ratios against both predictions.
- `d2`: the slot spread at 1 KiB and above, mixed over read, and how many points each model wins.
- the link cap, and the saturated and limit-blocked counters.
- the `d1` histogram.
- repeatability.

`--npu-predictions` prints npu_model's TL100 runs of the corner streams beside the stand-ins' measured B/active,
beats in flight and latencies. The runs are the calibrated hub `B__cal`, the calibrated link-only `A__cal`, and the
uncalibrated `B` and `A`.

`summary.json` holds every counter, the derived metrics and the predictions. Its `cases` rows follow the first
probe's field names (`case`, `total_B_per_dma_active_cycle`, `beats_in_flight_mean`, `read_latency_mean`,
`write_latency_mean`; the stand-ins have `case` `read`, `write`, `mixed`), so npu_model's
`tools/compare_probe.py summary.json` reads them. `mess_points` holds the Mess points: probe and phase cycles,
and the delivered background B/cycle. `measurements` holds the stand-ins as platform measurements, in the form of
`platforms/tl100.json`'s `measurements`: `dram.sustained_bytes_per_cycle` for `d2.r.4k.s8` (`B_sus`), with this
log and its sha256 as the receipt. The first probe's 16 MiB read corner is the stronger receipt. Pass a rate as
`atlascc perf utilization --sustained B --sustained-receipt dma-probe.uartlog`, or add the measurement to the
platform.

## Validation without hardware

| Check | Command | What it shows |
| --- | --- | --- |
| Generator | `gen_program.py verify GEN` | atlas-opt and atlas-emit accept every stream; the words, JSON and header agree; the executed trace equals the case table; the ring rule, bounds and IMEM fit hold; the budget is within limits |
| npu_model | `PYTHONPATH=<npu_model> <npu_model python> check_npu_model.py GEN [--cycle-model]` | npu_model's semantics run the same words. Transfers match the table, the ring rule holds, data lands where expected, no store leaves its blocks, and the Mess result words are written. The cycle model halts cleanly with exactly the requested beats; its rates are those of EE290SimConfig, not TL100 |
| Spike | `spike_check.py ELF GEN --out DIR --model hub` (and `--model link`, `--inject-pmu-error d3.r.64`) | The FPGA ELF runs to `ATLAS COMPLETE` against a double that executes the words and reports the counters one model predicts. `split_uart.py` must reach that model's verdict. The negative run must fail exactly the injected case |
| Verilator RTL | `simulator-chipyard.harness-EE290SimConfig +permissive +max-cycles=400000000 +loadmem=ELF +permissive-off ELF` on the SIMS build | The real DMA engine RTL (the same command logic as the TL100 overlay) runs every stream shape with the guest's data checks. The bandwidth is that of EE290SimConfig with `mm_magic` memory (no serial TL) |

## Results on TL100

The full build (72 cases, build `dc0775d1a273294f`) ran on `agfi-0e5d7466c02e60734`, the same TL100 design built
again, on 2026-12-04. Every case passed its PMU and data checks (`DMA PROBE COMPLETE PASS failed=0`), and the run
took 0.445 G cycles. The ELF, the UART log and `summary.json` are in the artifact `tl100-dma-probe-sweep`, recorded
in `platforms/tl100.json` as measurement `dma_sweep`.

- `d3`: stride 64 B over stride 32 B is 1.83 for reads and 1.60 for writes (hub 1.90 and 1.65, link 1.00). The
  coherence hub's one-operation-per-line rule is what limits an in-order stream; with one beat per line the same
  engine reaches 0.207 B/cycle, 97 % of the framed link.
- `d2`: 44 of 48 points are closer to the hub model, none to the link model, and 4 cannot separate them. From
  1 KiB up the rate is flat across 1 to 8 outstanding commands (largest spread 3 %): read 0.110-0.113, write
  0.127-0.130, mixed 0.116-0.121 B/cycle. More outstanding DMA does not raise the roof.
- No point exceeds the framed link (0.2133 B/cycle per direction); saturated and limit-blocked cycles are 0 in every
  case. The repeated streams agree within 0.1 %.
- `d1`: unloaded round trip 421 cycles read and 344 write (PMU mean; medians 411 and 336), 464 and 390 at a 4 KiB
  stride.
- The corners' stand-ins match the first probe's 16 MiB corners within 0.3 %: read 0.1131, write 0.1304, mixed
  0.1207 B/cycle.
- Where the hub model is off: mixed 32 B commands with 4 or 7 outstanding reach 0.177-0.179 B/cycle against its
  0.212, and the unloaded Mess probes (`ms.ld`, `ms.st`, one 32 B access in a short window) run at half its rate.
- npu_model's calibrated hub (`B__cal`) matches the read stand-in within 1 % but predicts half the write rate
  (0.065 against 0.130 B/cycle, write latency 2,893 against 1,391 cycles) and 32 % too little for the mix.

The `dma_probe` bound (the three 16 MiB corners) came from the first version of this probe, whose sources are in
this directory's git history; its ELF and UART log are in the artifact `tl100-dma-probe`.

## Limits of the probe

- It measures the DMA engine through the hub, the serial TL and FASED, not the link alone. The verdict comes from
  how the rate moves with stride, slots, size and mix, at the unloaded latency the same run measured.
- The models are first-order. The hub model takes its queueing depth from the TL100 corners: 4 beats between the
  DMA port and the hub, so 5.7 beats in flight. It has no DRAM bank or refresh effects. Read the ratios first and
  the absolute predictions second.
- Host instruction fetches cross the same link. The guest prints only between cases, but its first poll of a case
  may miss in the instruction cache, about 10 k cycles at most. This is noticeable only in the short `d1` windows,
  whose latencies come from the PMU anyway.
- The engine dispatches commands strictly in order, a whole command at a time. Mixed cases therefore alternate
  directions per command, and loads and stores overlap only around command boundaries.
