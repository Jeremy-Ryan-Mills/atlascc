# TL100 DMA bandwidth probe

A bare-metal Penguin26 guest that measures the sustained Atlas DMA bandwidth `B_sus` of the FireSim
TL100 image (`agfi-01801609946571cda`, `FireSimTetheredPenguin26TL100Config`). `atlascc perf` uses
`B_sus` as the attainable DRAM roof (`--sustained`, [METHODOLOGY.md](../../../docs/perf/METHODOLOGY.md)).
On TL100 every DMA beat crosses the 32-bit serial TileLink to the 100 MHz bring-up side. The derived roofs
are 0.8 B/cycle raw and 0.213 B/cycle per direction after framing. K64 observed 0.087 B/cycle, but that
window included compute and 1 KiB fenced transfers. This probe streams DMA alone.

## What it runs

One ELF runs three cases back to back. Each case loads its own Atlas instruction stream and is timed
on its own.

| Case (region) | Direction | Bytes | Transfers | Channels | In flight |
| --- | --- | --- | --- | --- | --- |
| `read` (1) | DRAM 0x90000000 → VMEM bank 0 | 16 MiB read | 4,096 × 4 KiB | all 8 load | 8 commands queued; the engine caps beats in flight at 64 |
| `write` (2) | VMEM bank 1 → DRAM 0xA0000000 | 16 MiB written | 4,096 × 4 KiB | all 8 store | same |
| `mixed` (3) | even channels load from 0x90000000, odd channels store to 0xB0000000 | 8 MiB + 8 MiB | 2,048 + 2,048 × 4 KiB, alternating | 4 load + 4 store | same |

All DRAM addresses lie in the window the TL100 deployments already use for DMA (0x90000000–0xC0000000).

Each stream reuses a channel only after a `DMA.WAIT` on it, so 8 commands stay outstanding. The DMA engine
enqueues each command into the next slot of an 8-entry ring without a ready handshake (atlas-npu
`DMA.scala`: `commandQueue`, `enqueueIdx`), so a ninth outstanding command would overwrite a live slot. The
engine issues one command's beats in order and keeps up to 64 32-byte beats in flight
(`DmaParams.maxInFlight`). One 4 KiB command is 128 beats, so the engine's own in-flight limit is never
what holds it back. Only the memory path can be.

For each case the guest:

1. Loads the stream with atlas-mlir's raw launch (`runtime/atlas_host.c`, `atlas_host_load_raw`).
2. Clears and enables the tile PMU, reads `rdcycle`, starts Atlas, and polls every 256 cycles.
3. Reads `rdcycle` again, then disables and snapshots the PMU. The DMA counters are `alwaysEvent`s, so they
   count for the whole PMU window.
4. Prints the case. Then it checks the PMU against the request: read and write bytes, commands, issued and
   completed transactions, and beats. It also spot-checks the data:
   - for loads, the last block on each channel, marked in DRAM;
   - for stores, the first and last block on each channel, marked in VMEM.

## Files

| File | Role |
| --- | --- |
| `gen_program.py` | Writes each case as Atlas machine IR, verifies it with `atlas-opt --verify-atlas-machine-stream`, and encodes it with `atlas-emit`; nothing is hand-encoded. Emits `dma_probe_programs.h` (words plus case table) and `programs.json` (parameters and digests). |
| `probe.c` | The guest harness (Baremetal-IDE glossy, penguin26 platform). |
| `chip_platform.py` | Makes the TL100 CHIP platform files with atlas-mlir's deployment code (`prepare`) and qualifies the linked ELF (`qualify`). |
| `dma_probe.cmake` | Adds the `dma_probe` target to a Baremetal-IDE build (`CMAKE_PROJECT_INCLUDE`), in the deployment form on the CHIP route. |
| `build.sh` | Generates the streams, prepares the platform, configures and builds. It qualifies the ELF and stages the workload, and copies the ELF, map, dump, sha256 and `build.json` to the output directory. |
| `split_uart.py` | Splits a UART log into one log per case for `atlascc perf` and prints the bandwidth summary. |
| `check_npu_model.py` | Runs the streams on npu_model, functionally and on its cycle model. |
| `spike_check.py` | Runs the unchanged ELF in Spike against a scripted Atlas and PMU double (host-side end-to-end check). |

## Build

```bash
T=<folder holding atlascc, atlas-mlir and merlin>      # RISCV=<riscv-tools prefix> if not the default
atlascc/examples/perf/dma-probe/build.sh $T/.tmp/dma-probe/tl100
```

The build needs:

- Baremetal-IDE at atlascc's pin, `076e2db`. It is taken from `sources/Baremetal-IDE`, or from
  `BAREMETAL_IDE`.
- The chipyard 1.14.0 `riscv64-unknown-elf` toolchain (`RISCV_BIN`).
- atlas-mlir's `python/`, `runtime/` and `build/bin` (`ATLAS_OOT_BIN_DIR`).
- The TL100 platform profile, `ATLAS_F2_PMU_PLATFORM`. It defaults to merlin's
  `out/experiments/atlas/tl100/platform-ddr/platform.json`.

The ELF is built the way atlas-mlir's `deployment_link.objects` builds a TL100 deployment `chip.elf`, the same
recipe as `f2-trace/build_trace.py`'s relink. `chip_platform.py prepare` takes each piece from atlas-mlir:

| Piece | Source |
| --- | --- |
| Board settings | `board_settings('ddr', f2_pmu=True)`: 500 MHz, 115200 baud, tohost completion |
| `crt0.S` and `trap.S` | Glossy's sources with the deployment's scalar-entry edits |
| `chip.ld` | `_platform_linker`: host at 0x80000000 with an 8 KiB stack and no heap, window at 0x90000000 + 768 MiB, where the DMA sweeps run and nothing is linked |
| PMU headers | `stage_headers`, which checks the image's pinned digests |

`build.sh` then configures Baremetal-IDE with the deployment flags:

- `PLATFORM=CHIP CHIP=penguin26 RVV_TYPE=0 PENGUIN26_EXIT_TOHOST=ON`;
- `-DSYS_CLK_FREQ=500000000 -DMTIME_FREQ=500000 -DGLOSSY_NO_LBR_CSR`;
- deterministic archives.

It compiles with the deployment options (`-Os -ffunction-sections -fdata-sections -fstack-usage
-fcallgraph-info=su ...`) and links with `chip.ld` and `--gc-sections`. `chip_platform.py qualify` then runs
the deployment startup check: UART set up before main, a trap vector without the LBR CSR, and the core
errata. It also checks the generated-frame stack bound, the entry, the loads, the symbolic heap and stack,
and the linked clock.

`crt0.S`, `trap.S`, `chip.ld` and the PMU headers come out byte-identical to the K64 deployment's. The
linked `_start`, `trap_vector`, `__wrap_main` (tohost), `uart_init` and `_write` run the same instruction
sequences as K64's `chip.elf`.

`build.sh` stages `OUT/workloads/p26-chip-dma-probe.json` and `OUT/workloads/p26-chip-dma-probe/dma_probe.elf`.
The JSON is the image bundle's own `p26-chip-pmu-check.json`, renamed. `BYTES=<n>` changes the bytes per
case. `PMU_ALL=1` prints all 228 counters per case.

`PLATFORM=SIMS PMU=0 BYTES=262144 build.sh DIR` builds the harness for the EE290SimConfig Verilator
simulation instead. That build uses glossy's defaults, exits through HTIF and has no PMU, since the RTL
there is atlas-npu `main` without the PMU overlay.

## Run on TL100

Use the TL100 launcher, the image owner's us-east-1 FireSim manager. It takes AGFI `agfi-01801609946571cda`
and hardware config `penguin26_rpmu_tethered_tl100_frfcfs_f2`. The launcher stages
`workloads/p26-chip-<test>.json` and `workloads/p26-chip-<test>/*.elf` from its run root. To run the probe:

1. Copy merlin's `out/experiments/atlas/tl100/tinyllama-cpu-order/f2-trace/run/run.sh` and `cleanup.sh`.
2. Set the test to `dma-probe`.
3. Set the plusargs to `+max-cycles=2000000000 +fesvr-step-size=128`, as in the K64/DDR-probe run.
4. Make the run require `DMA PROBE COMPLETE PASS` and `ATLAS COMPLETE`.
5. Copy `OUT/workloads/` into the run root, then run `bash run.sh merlin-tl100-<YYYYMMDD>t<HHMM>`.

Do not use the installed `fpga-run-elf`. It goes to the us-west-2 manager, which targets a different SoC
and hardware configuration. On any other SoC the guest stops at its PMU identity check, or traps on the PMU
read.

The expected guest time is 0.9–1.3 G target cycles:

| Part | Guest cycles |
| --- | --- |
| UART output (7–9 K characters at 115200 baud with 2 stop bits) | about 0.4 G |
| Three DMA cases at 0.06–0.1 B/cycle | 0.5–0.85 G |
| Boot | about 0.02 G |

A case that has not finished after 450 M cycles still prints its PMU window, which is a valid
measurement, and then ends the run. This keeps the worst case under the 2^31 cap. The longest
UART silence is one case, about 20 s of FPGA time at the K64 run's 15 MHz effective rate.

## Analyze

```bash
python3 split_uart.py UARTLOG --out DIR        # DIR/read.uart, write.uart, mixed.uart, summary.json
PYTHONPATH=atlascc/src python3.14 -m atlascc.perf utilization --platform tl100 --measure DIR/read.uart
```

`atlascc perf` needs Python 3.12 or later.

The full log holds three `ATLAS STATUS` windows and three counter sets, and `--measure` keeps only the
last one. Always measure the per-case logs.

By default each case prints:

- every `dma.*` and `core.*` counter;
- `imem.observation_cycles`;
- every other counter that is nonzero.

A `DMA PROBE PMU ... omitted_zero=N` line states how many zero counters were left out. When exactly N
names are missing, `split_uart.py` writes them back as zeros, so `--measure` sees all 228 counters and
`pmu_check` runs.

In the summary table, `rd B/c`, `wr B/c` and `tot B/c` are PMU payload bytes over the case window
(`ATLAS STATUS ... CYCLES`). `B/active` uses `dma.active_cycles`. The summary also reports:

- mean read latency;
- mean beats in flight (`response_wait_beat_cycles / outstanding_cycles`);
- the saturated fraction;
- the request-backpressure fraction.

`B_sus` for `--sustained` is the read-stream `rd B/c`, or the direction that matches the workload. Pass the
probe's UART log with `--sustained-receipt`, or record it in the platform's `measurements` with its receipt: only
then is it measured (without a receipt `--sustained` is labelled estimated). Report it with the ELF sha256 and the
UART log.

UART records per case:

```
DMA PROBE BEGIN <region> <case> read_bytes=... write_bytes=... transfers=... transfer_bytes=4096 channels=8 words=...
TL100 TRACE REGION <region> CYCLE <rdcycle at start>
TL100 TRACE REGION 0 CYCLE <rdcycle at end>          (region 0 = host time between cases)
ATLAS STATUS <atlas_host result> CYCLES <window>
ATLAS PMU <name> <value>                             (one per counter)
DMA PROBE PMU region=<r> printed=<n> omitted_zero=<m>
DMA PROBE RESULT <region> <case> cycles=... read_bytes=... write_bytes=... read_B_per_cycle=... ...
DMA PROBE CHECK <region> <case> PASS|FAIL pmu_mismatches=<n> data_mismatches=<n>
DMA PROBE END <region> <case>
```

The log ends with these records:

- `TL100 TRACE PROGRAM_RETURNED CYCLE <c>`
- `DMA PROBE COMPLETE PASS|FAIL`
- `ATLAS COMPLETE`, only when every case passed.

The tohost exit code is 0, or the failed-case mask, plus 8 if Atlas did not finish.

## Validation without hardware

| Check | Command | What it shows |
| --- | --- | --- |
| npu_model, functional | `PYTHONPATH=<npu_model> <npu_model python> check_npu_model.py GEN_DIR` | The words decode with atlas-mlir's RTL inventory and re-encode identically in npu_model. Each stream halts at ECALL. Its transfers tile the requested DRAM ranges exactly, in order, with the requested byte totals. Data lands where expected, and no store leaves its range. |
| npu_model, cycle model | add `--cycle-model` | Simulated cycles and bandwidth on npu_model's DRAM curve (untethered VCS EE290SimConfig). This is not TL100. |
| Spike + device double | `spike_check.py ELF GEN_DIR --out DIR` (and `--inject-pmu-error write`) | The FPGA ELF itself runs to `ATLAS COMPLETE`: raw launch, PMU readout, guest checks and record format, and atlascc parses the log. The PMU values come from the double, not from hardware. The negative run must fail exactly the injected case. |
| Verilator RTL | `simulator-chipyard.harness-EE290SimConfig +permissive +max-cycles=200000000 +loadmem=ELF +permissive-off ELF` on the SIMS build | The real DMA engine RTL runs the same streams, at 256 KiB per case, with no RTL assertion. Data spot checks pass. The bandwidth is simulated for EE290SimConfig with `mm_magic` memory (no serial TL), so it is not TL100. |

## Limits of the probe

- **What it measures:** the DMA engine through the broadcast hub, the serial TL and FASED. It is not the
  link alone. `atlascc` records 4 hub trackers and one operation per 64-byte line, and K64 averaged
  5.1 beats in flight with about 2,000-cycle latency. Little's law then predicts a stream well below
  0.213 B/cycle. Compare `dma.saturated_cycles` (the engine's own limit) with
  `dma.request_backpressure_cycles` (the memory side refusing requests) to see which side limits the
  stream.
- **Mixed case:** the engine dispatches commands strictly in order, a whole command at a time. Loads and
  stores therefore alternate in 4 KiB units and overlap only around command boundaries, so the mixed case
  understates a beat-interleaved full-duplex stream. `gen_program.py --transfer-bytes` makes the
  interleave finer, but it also changes the read and write cases.
