# Measuring Atlas runs

atlascc never runs FireSim, a simulator or the board. A run happens wherever you like, its UART output is saved to a file, and `atlascc perf` reads that file. Any FireSim manager, the bring-up board, or a VCS or Verilator simulation can produce a usable log. [Sources](#sources) says what each source gives, where to capture it and which metrics follow.

## What a run prints

The parser (`src/atlascc/perf/pmu.py`) reads the lines below and ignores every other line. `<TAG>` is the kit's `record_tag`, `ATLAS` unless the kit says otherwise.

| Line | Meaning | Needed for |
| --- | --- | --- |
| `<TAG> STATUS <rc> CYCLES <C_run>` | `rc` is the deployment's return code. `C_run` is the host `rdcycle` delta around `merlin_deployment_run()`. It covers every host region, dispatch and DMA, the IMEM writes of every launch (the harness caches the programs and writes only the words that differ from the loaded image) and the trace markers printed inside the run, and excludes the one-time load and bind. | every measured metric |
| `<TAG> PMU <counter> <value>` | One line per tile PMU counter: all 228 on TL100, named as in `tile_pmu_platform.h` of this elaboration ([RTL.md](RTL.md)). The harness disables, clears and enables the PMU just before the window, disables it and takes one snapshot just after, then prints the snapshot. `core.run_cycles` is the Atlas-active window `C_atlas`. `event` counters advance only while Atlas execution is enabled and stop at ECALL even while a unit is still busy; the `alwaysEvent` counters (every DMA and IMEM event, and `core.instructions_retired`) advance whenever the PMU is enabled. | units, DMA and memory metrics |
| `<TAG> HASH <name> <role> <sha256>` | The SHA-256 of one output buffer. | optional; checks the outputs |
| `<TAG> COMPLETE` | The harness finished printing. A log with PMU lines but no `COMPLETE` is refused as possibly partial, whatever its source. | logs with PMU lines |
| `<ANY> TRACE REGION <n> CYCLE <c>` | Deployment call `n` starts at cycle `c`. The traced harness prints one before every 32nd call. | optional; `utilization --trace` |
| `<ANY> TRACE PROGRAM_RETURNED CYCLE <c>` | Closes the last trace window. Other `<ANY> TRACE <STAGE> CYCLE <c>` lines, such as `BOUND`, are kept as stages. | optional; `utilization --trace` |

Trace lines may use any tag (`TL100`, `ATLAS`, ...). If `rc` is not 0 the harness prints no PMU or HASH lines, and the run gives no measured metric. This excerpt of the TL100 TinyLlama run log shows each kind of line:

```
TL100 TRACE BOUND CYCLE 2496012749
TL100 TRACE REGION 0 CYCLE 2496125193
TL100 TRACE REGION 32 CYCLE 6930527105
TL100 TRACE PROGRAM_RETURNED CYCLE 323857083299
ATLAS STATUS 0 CYCLES 321361071413
ATLAS PMU core.instructions_retired 36393280
ATLAS PMU core.run_cycles 37021403066
ATLAS PMU dma.read.bytes_completed 3910139904
ATLAS HASH op7640_0 public_output a8c858f7bd5dd21707043bbc868fc654deb36291c99fed2520cbca2fbc783341
ATLAS COMPLETE
```

## Sources

A run source gives the measured inputs: the window and the PMU counters. The graph and the compiled program beside it give the counted ones (work, traffic, census), and the platform file the peaks and roofs.

| Source | What it gives | Where to capture it | Metrics that follow |
| --- | --- | --- | --- |
| FireSim on an FPGA (`tl100`) | `C_run`, cycle-exact, and all 228 tile PMU counters, one snapshot per run; trace windows with the traced harness | the job's `uartlog` (or the results directory with `HW_CFG_SUMMARY`), or Merlin's receipt | every measured metric: headline, units, DMA, memory and core; `B_sustained` from the DMA probe |
| FireSim metasimulation (`tl100`) | the same lines, cycle for cycle the FPGA image, thousands of times slower | the simulator's `uartlog` | the same as the FPGA, for small programs |
| chipyard RTL simulation (`tl100-rtl`) | `C_run`, and the PMU only when the simulated atlas-npu is the PMU overlay; waveforms for anything else | the simulator's stdout; VCS or Verilator waveforms | headline metrics; unit metrics with the PMU overlay; DRAM timing is the harness model, not FASED |
| bring-up board (`board`) | `C_run` and the 32-bit Atlas cycle and instret CSRs; no tile PMU, clocks unconfirmed | the serial console capture (name the source: a board log has no banner) | cycle-based headline metrics only: no units table, no seconds, no DRAM roof |
| npu_model (`npu-model`) | modelled cycles of the device program alone (an Atlas-active window, `C_atlas`), DMA bytes and the executed census of one or more tile programs | the stats JSON of `examples/perf/npu_model_stats.py` | simulated `hfu_atlas` and other metrics over `C_atlas`; no host time, so no `mfu` or `hfu` |
| compiled program (`compiled`) | exact executed work, DMA bytes and launches, and the 32 PMU counters a run must show | the deployment's `compiled/` directory (and the ELF, to check it embeds the same programs) | `W_executed`, `V_executed`, `Q_program`, `Q_partial_sums`, `OI_program_executed`, Atlas-scope bounds and `T_sol_per_dispatch`, kernel scope; checks every run |
| graph (`intensity`) | exact work, element ops and the traffic models; placement from the Atlas custom ops | the `.pt2` or `.mlir` the deployment was compiled from | `W_model`, `W_padded`, `Q_compulsory`, `Q_unfused`, `Q_vmem_estimate`, `Q_per_dispatch`, `mfu` (with a run), every workload-scope bound |

### What the PMU cannot measure

| Quantity | Where it can be measured |
| --- | --- |
| DMA and compute busy together; both MXUs at once | RTL waveforms of the tile programs, the npu_model timeline (its busy differs from the RTL's), or FireSim AutoCounter on a both-busy signal (rebuild) |
| Commands executed (the counters count what the core issued; on a contract violation the MXU, LSU and XLU drop the new command and the VPU overwrites the one in flight, silently) | RTL simulation with assertions (the FPGA image has no WithSynthAsserts); the PMU identities catch drops after the fact |
| Per-slot VPU occupancy, DELAY stalls (part of `core.other_stall`) | RTL waveforms or the npu_model timeline; the compiled program gives the executed mix |
| Unit metrics per trace region, layer or launch; host and device time per call | a harness that takes a PMU snapshot at each region marker, or markers on every call |
| Host (Shuttle, Saturn) traffic on the serial link, link and hub occupancy per direction | FireSim AutoCounter or printf synthesis (rebuild), FASED statistics, or the harness memory statistics in RTL simulation |
| DMA latency above 1024 cycles and its maximum; DMA busy per direction | the `atlas_dma_trace` printf in DMA.scala (not synthesized in this image) or RTL simulation |
| The unloaded round trip and the coherence hub's per-line serialization (the PMU's latency is loaded: queueing in front of the hub) | the DMA probe's isolated-transfer case (D1) and its stride case (D3), recorded as `dma_round_trip` and `hub_line_serialization` in `platforms/tl100.json` |
| Peak VMEM bytes a launch holds and its banks | the DMA local addresses the compiled program decodes (not computed yet) |
| Host CPU IPC, cache misses and stall causes | Shuttle HPM counters read by the harness, or TracerV |

## How to get such a log

The atlas-mlir deployment harness (`atlas_mlir/deployment_link.py`) prints all of these lines. Package the deployment with the PMU platform profile by setting `ATLAS_F2_PMU_PLATFORM` to the staged `platform.json` of the TL100 image; the harness then reads that image's 228-counter PMU (merlin `docs/atlas-tl100.md` and `examples/designs/atlas/sims/README.md`). In this checkout `tools/f2-pmu/build_payload.py EXPORT OUT` wraps that packaging. [examples/perf/dma-probe](../../examples/perf/dma-probe/README.md) is a smaller guest that prints the same records. Run the ELF on whatever you have and save its UART output to a file.

| Source | Platform | What to pass | What is checked |
| --- | --- | --- | --- |
| FireSim on an FPGA | `tl100` | the job's results directory (`uartlog` and `HW_CFG_SUMMARY`), or the `uartlog` | the AGFI and hardware config must match `platforms/tl100.json`; a mismatch is refused |
| FireSim metasimulation (VCS or Verilator running the FireSim target) | `tl100`, cycle for cycle | its `uartlog` | detected from the FireSim driver lines with no AFI |
| chipyard RTL simulation (VCS, Verilator or Xcelium on the chipyard TestHarness) | `tl100-rtl` | the simulator's stdout log | detected from the simulator banner |
| bring-up board | `board` | the serial console capture | nothing to detect; name the source. Clocks are unconfirmed, so only cycle-based metrics |
| npu_model | `npu-model` | the stats JSON from `examples/perf/npu_model_stats.py` | its schema (`atlas.perf.npu_model`) |

FireSim's bundled driver parses `+max-cycles` with `atoi` and narrows it to a signed 32-bit integer, so one run stops after about 2^31 target cycles. Our runs pass `+max-cycles=2000000000`; the image owner's pass 4000000000, which the driver narrows. Record the value a run used (`platforms/tl100.json` `bitstream.plusargs`). A longer run needs the manager's wall-clock watchdog and no cycle plusarg. `tl100-rtl` has the same chip and serial link as `tl100`, but the chipyard harness memory model replaces FASED. Measure `B_sustained` there with the DMA probe before quoting attainable numbers.

## Run metadata

Record next to the log the platform id, the clock if it differs from the platform's, the bitstream (AGFI) or board, the hardware config, the date and the exit status. In an artifact these go in `run.json`, the one file of a run kept in the repository: the log, receipt and `HW_CFG_SUMMARY` stay where the run wrote them and the manifest records their sha256 and locations ([artifacts/README.md](../../artifacts/README.md) defines both).

## Checking and using the log

```bash
atlascc perf log uart.log                                          # what the log supports
atlascc perf utilization work.json uart.log compiled/              # every metric of the window
atlascc perf artifacts add NAME --from compiled/ --run uart.log --platform tl100   # record it: a manifest and run.json
```

`log` names the source and lists which metrics the log can support. The headline needs a `STATUS 0` window (with several `STATUS` lines the last one is the window, as in the DMA probe's three cases), the units table needs the platform's full PMU readout with every identity holding (`pmu.identities`: dropped commands, window-edge crossings, gating losses and illegal bank conflicts break one), and trace windows need closed region markers. `utilization` takes a graph or work file, the log and, optionally, the compiled deployment, all recognized by path ([CLI.md](CLI.md#utilization)). With the compiled deployment it also checks the 32 counters the program predicts, and kernel scope becomes possible when the deployment makes one device call. `utilization` exits with status 1 when the inputs cannot describe the same run.

The image owner's `pmu_check` program prints its readout as a listing (`  pmu <id> <name> <value> <unit>` for each non-zero counter) with no `STATUS` window, so atlascc does not read it as a run. The `tl100-pmu-check` artifact keeps its log, by sha256: the only recorded run with MXU0, VPU and VMEM contention activity, and the evidence several derived platform facts cite.

## Receipt instead of a raw log

Merlin's checker (`examples/designs/atlas/sims/check_tl100_run.py PLATFORM_DIR KIT_DIR UARTLOG HW_CFG_SUMMARY --tested-elf-sha256 DIGEST`) verifies the image identity, one successful guest exit, every PMU event in order and the output hashes, and writes a JSON receipt. `utilization` and `compiled --measure` accept that receipt in place of the log. They read `guest_cycles` as `C_run`, `pmu` (counter name to `{value, unit}`) as the counters, `status` (`PASS`), `hardware` (AGFI, hardware config) and `firesim` (target cycles, FPGA wall time).

## Sustained DRAM bandwidth

`B_sustained` on `tl100` is measured, not derived. The DMA probe ([examples/perf/dma-probe](../../examples/perf/dma-probe/README.md)) streams 16 MiB per case in 4 KiB commands with 8 outstanding, DMA alone, and prints each case's PMU bytes and window. `platforms/tl100.json` records the read, write and mixed rates as measurement `dma_probe` (kind `measured`, role `bound`) with a receipt: the sha256 of the UART log and of the ELF, both in the artifact `tl100-dma-probe`. Bounds charge reads and writes in turn (`read / B_sustained_read + write / B_sustained_write`); the mixed case ran within 0.3 % of that. Record a new probe run the same way: `atlascc perf artifacts add NAME --from ELF --run RUN_DIR --platform tl100`, then the measurement with its receipt. The probe's cases D1 (unloaded round trip) and D3 (address strides) ran first on their own (artifact `tl100-dma-probe-d1d3`, recorded as `dma_round_trip` and `hub_line_serialization`). `examples/perf/dma-probe` now holds the second version of the probe, which runs all 72 cases in one ELF: D1, D3, the D2 sweep of command size against commands outstanding, npu_model's Mess points, and 256 KiB stand-ins for the three corners. Its TL100 run is the artifact `tl100-dma-probe-sweep`, recorded as `dma_sweep`. It repeats D1 and D3, and its stand-ins match `dma_probe` within 0.3 %. The first version, which measured the 16 MiB corners, is in the directory's git history.
