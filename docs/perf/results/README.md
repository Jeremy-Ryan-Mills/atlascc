# TinyLlama and SmolVLA on Atlas

This page says how the results are made and how to read them. It holds no numbers of its own: every number is in
files that `atlascc perf` writes. [`examples/perf/reproduce_results.sh`](../../../examples/perf/reproduce_results.sh)
regenerates them from the Merlin TL100 TinyLlama deployment, the atlas-mlir SmolVLA graphs, the TinyLlama Hugging Face
config and the recorded runs in `artifacts/` (the inputs are in its header).

| File | Committed | What it holds |
| --- | --- | --- |
| [summary.md](summary.md) | yes | every workload's work, traffic and intensity; every bound and estimate per roof; the measured TinyLlama run (headline, units, DMA, roofline efficiency); the trace windows by phase; the K32 and K64 receipts |
| [tinyllama-trace.txt](tinyllama-trace.txt) | yes | every 32-call trace window of the TinyLlama run |
| `summary.json` | no | the same as summary.md, each value with its kind (and role for bounds), and a receipt listing every input file with its sha256 (the Hugging Face `config.json` included) and the tool commit |
| `work/*.json`, `metrics/*.json`, `npu-model/`, `tinyllama-trace.json` | no | per-workload totals, per-layer tables, traffic and census; every catalog metric per workload and platform; npu_model runs; the trace windows, each with a receipt |

The definitions are in [METHODOLOGY.md](../METHODOLOGY.md). The kinds are `measured` (TL100 FireSim cycles and PMU
counters, the DMA probe), `counted` (exact graph and program counts), `derived` (RTL-derived peaks and roofs),
`estimated` (the VMEM schedule model, batch-scaled rows, an assumed placement) and `simulated` (npu_model). Every bound
carries a role: `bound` or `estimate`; reference rates carry `reference`.

## Setup

- Platform `tl100`: `FireSimTetheredPenguin26TL100Config` on `agfi-01801609946571cda` ([PLATFORMS.md](../PLATFORMS.md)).
  Its DRAM roof is the DMA probe's measured streams (`artifacts/tl100-dma-probe`); the serial-link roofs are derived
  upper bounds that Atlas's in-order DMA cannot reach through the coherence hub.
- TinyLlama-1.1B-Chat as Merlin deploys it: a 32-token prefill and one decode step, a 64-slot static KV cache, the LM
  head on the host. The measured run is `@tinyllama-tl100-tiles/runs/tl100-20261202`, a UART-instrumented run of the
  sealed deployment that ended with `ATLAS STATUS 0` and verified every output hash.
- SmolVLA: the prefix (SigLIP on a 512x512 image, then the language model), 10 flow-matching denoise steps and the
  action decode, counted from the graphs atlas-mlir prepares. It has not run on TL100 (below).
- Batch 1 unless a row says otherwise; batch-scaled rows are derived from the batch-1 graphs.

## Reading summary.md

| Question | Where |
| --- | --- |
| How much work and traffic, and at what intensity? | the first table: `W_model`, graph and Atlas padding efficiency, `Q_compulsory` and `Q_vmem_estimate` with their `OI` |
| What can any schedule reach? | "Attainable utilization": every bound (role `bound`) and estimate (role `estimate`) per traffic model and roof, with `T_sol_overlap`, `T_sol_per_dispatch` and `T_sol_no_overlap` |
| What did the TinyLlama run reach? | "Measured: whole deployment window": `mfu`, `hfu`, `mfu_atlas`, `attainable_utilization`, `roofline_efficiency`, then the unit, DMA and core metrics |
| How close is it to each bound? | the roofline-efficiency table under it: `T_sol / C_run` for workload bounds, `T_sol / C_atlas` for Atlas bounds |
| Where does the time go per phase? | "Measured: region-traced run": cycles, model and executed MACs per phase |
| What do the kernels show? | "Measured kernels": the K32 and K64 receipts |

## What the results show

1. Every TinyLlama and SmolVLA phase sits left of the TL100 DRAM ridge, so every phase is bound by DRAM traffic
   whatever the compute schedule ([figure 1](../figures/README.md)).
2. The TinyLlama run's `roofline_efficiency` against the workload bound at the measured roof is low because the host
   CPU takes most of the window: `atlas_enabled` is the share Atlas runs, and the host epilogues (`lm_head`, two
   trace windows) are the largest part of the rest ([figure 5](../figures/README.md)).
3. While Atlas runs it is DMA-bound: `core.dma_fence_stall` is close to the whole of `C_atlas`, and against its own
   compiled traffic at the measured roof (`program@sustained`, Atlas scope) the run is near its bound.
4. The deployment streams both operands of every 32x32x32 tile matmul from DRAM on one MXU (MXU1):
   `traffic.amplification` splits into `traffic.prediction` (the run executed the program and nothing else),
   `traffic.partial_sums` (K-split seeds), `traffic.rereads` (operands re-read per output tile) and
   `traffic.dma_padding` (a decode row moved as 32 rows).
5. Decode pads each tile from one row to 32: compare the graph and Atlas padding efficiency of the decode row with the
   prefill row. Batching fills the tile (the batch-scaled decode rows) and raises intensity, but not past the ridge
   ([figure 3](../figures/README.md)).
6. SmolVLA's compute-only bound is set by the VPU, not the MXUs (`compute_only` names its bounding resource).

## The measured TinyLlama run

`C_run` is the host `rdcycle` span around `merlin_deployment_run()` and `C_atlas` is `pmu.core.run_cycles`. The PMU
readout passes every identity, the compiled program predicts every counted PMU counter exactly, and the census agrees
with the PMU (`utilization ... @tinyllama-tl100-tiles` lists the checks). The trace windows (32 calls each) are mapped
to their calls by `atlascc perf utilization --trace`; a window's cycles include its host calls, so the trace rates
(`window_utilization_model_atlas`, `window_utilization_executed`) are neither an `mfu` nor an `hfu`.

The two windows that hold the `lm_head` epilogues are much longer than the others. The deployment's `program.mlir`
lowers `model.lm_head` on the host as a full transpose of the BF16 weight followed by a strided reduction over K per
output, and with no L2 each miss crosses the serial link. Reading the weight in its stored order would make the loads
sequential [inferred; the epilogue share in figure 5 is estimated from the trace windows].

## SmolVLA on TL100: not run yet

The current Merlin pipeline cannot build the SmolVLA deployment, so its rows are counted and derived only.

| Blocker | Where | Smallest change |
| --- | --- | --- |
| A boolean tensor (the vision patch mask) passes between host regions | merlin `src/merlin/runtime/abi.py` | Map `i1` to `uint8_t`, done on merlin `refactor/incremental-migration` (`4e61dfa30`). |
| FP32-in, FP32-out quantized linears in each denoise step (`action_in_proj`, `action_time_mlp_in`, `action_time_mlp_out`, `action_out_proj`) | atlas-mlir `python/atlas_mlir_native/authored_application.py` | Accept FP32 activations and results; `emit_pack` already handles FP32. |
| Host phases call `tanhf`, `sinf`, `cosf`, `powf` | atlas-mlir `python/atlas_mlir/deployment_link.py` allows only `expf` | Link one math library for the exactness gate and the guest, or precompute the fixed rotary tables. |
| No SmolVLA combine or deploy driver | atlas-mlir `examples/merlin_models/tiny_llama/{compose_native,deploy_f2}.py` are TinyLlama-specific | A driver that runs the prefix once, the denoise steps on the live prefix KV cache, then the action decode. |

## Simulated kernels

`npu-model/` holds npu_model runs of small SmolVLA and Gemma kernels (written by `examples/perf/npu_model_stats.py`,
evaluated with `--platform npu-model`). npu_model simulates the device program alone, so its cycles are `C_atlas`:
`hfu_atlas` is available and `mfu` and `hfu` are not. They exercise the simulated path and are not model results.
