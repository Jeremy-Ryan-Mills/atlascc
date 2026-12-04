# Atlas performance methodology

This page defines how `atlascc perf` counts work, bytes and cycles and turns them into utilization. Each formula is implemented once, in `src/atlascc/perf/metrics.py` and `catalog.py`. [METRICS.md](METRICS.md) lists every metric, [PLATFORMS.md](PLATFORMS.md) every platform fact with its RTL source, and [MEASURING.md](MEASURING.md#sources) which source can supply which input and metric. Five rules hold everywhere.

1. Platform numbers come from the RTL and configuration the bitstream was built from ([RTL.md](RTL.md)). Each `rtl` fact is parsed from its source file when a platform is loaded, and `derived` facts with a check are computed from those values. The values written in `platforms/*.json` are cross-checks: a difference is an error.
2. Utilization is a ratio of cycles and does not depend on the clock. The clock only converts to seconds.
3. Every number carries its evidence kind, and every bound-like number its role ([Evidence kinds and roles](#evidence-kinds-and-roles)).
4. A metric with a missing input is `unavailable` and names the missing symbol. A run with a non-zero status, or a log with PMU lines that stops before `COMPLETE` (any source), gives no measured metric.
5. Inputs that cannot describe the same run make the affected metrics `inconsistent` and `utilization` exit with status 1 ([Consistency](#consistency)).

## Symbols

A name says what it counts and where it comes from.

| Symbol | Meaning |
| --- | --- |
| `C_run` | Cycles of the window: the host `rdcycle` span around `merlin_deployment_run()` (run log) |
| `C_atlas` | Atlas-active cycles, `pmu.core.run_cycles`: the cycles Atlas execution is enabled (`execRun`) |
| `C_kernel` | One kernel's window: `C_atlas` when the deployment makes exactly one device call, or region markers around the call |
| `f` | Core clock in Hz (platform) |
| `W_model` | Model MACs of matmul-class ops, unpadded, wherever they run (graph) |
| `W_model_atlas`, `W_model_host` | The part of `W_model` Atlas runs and the part the host CPU runs (census) |
| `W_padded`, `W_padded_atlas` | `W_model` (and `W_model_atlas`) with each GEMM's M, K and N rounded up to the 32x32x32 MXU tile |
| `W_executed`, `W_executed.mxuN` | MACs the MXUs execute, padding included, in total and on MXU N (compiled program) |
| `W_model.mxuN` | Model MACs executed on MXU N (census) |
| `V_model_1`, `V_model_2`, `V_model_r` | Element ops of the graph wherever they run: one-slot (unary and transcendental), binary, reductions |
| `V_model_atlas.{1,2,r}`, `V_model_host` | The element ops Atlas runs (0 when the PMU counts no VPU command or the program executes none), and the rest |
| `V_executed.{1,2,r}` | Element ops the VPU executes, 1,024 per instruction (compiled program) |
| `P_mxu2`, `P_mxu1` | Dense FP8 peak of both MXUs (2,048 MAC/cycle) and of one MXU (1,024) |
| `P_vpu`, `P_vpu2`, `P_vpu_red` | VPU peaks for one-slot, binary and reduction ops, in element ops per cycle |
| `Q_<model>`, `Q_<model>_read`, `Q_<model>_write` | DRAM bytes under a traffic model, and its two directions ([traffic models](#bytes-and-traffic-models)) |
| `Q_pmu` | PMU `dma.read.bytes_completed + dma.write.bytes_completed` |
| `B_link_raw`, `B_link_framed_read`, `B_link_framed_write` | Serial-TL raw rate per direction and its rate after framing for a pure read or write stream, in bytes per core cycle |
| `link.ratio`, `link.msg`, `link.hdr` | Core cycles per link cycle (5); link cycles of a 32 B data message (30) and of a header-only request or acknowledgement (6) |
| `B_sustained`, `B_sustained_read`, `B_sustained_write` | Measured sustained DMA bandwidth (a probe run with its receipt) |
| `B_vmem` | The on-chip VMEM roof through the LSU (not a DRAM roof) |
| `T_lsu`, `T_xlu` | LSU issue interval per 1 KiB command (35; busy 34, `T_lsu_busy`); XLU interval per transpose (66; busy 65, `T_xlu_busy`) |
| `T_sol_overlap`, `T_sol_per_dispatch`, `T_sol_no_overlap` | Speed-of-light cycles of a window: every resource overlapped; launches one after another; no overlap ([Speed of light](#speed-of-light)) |

Counts from a graph or compiled program are `counted`, RTL quantities `derived`, `C_run`, `C_atlas` and PMU counters `measured`.

## From an FX graph to operational intensity

`atlascc perf intensity` works in five steps (`workload.analyze`, then `traffic.traffic`). A `.mlir` program goes through `mlir.analyze_mlir` and yields the same record.

1. Get a graph with shapes. The input is a `torch.export` program: a saved `.pt2`, or one exported from a module, a `pkg.mod:factory` or an `hf:` model. Every node carries its output shape and dtype, and `nn_module_stack` names the layer it belongs to. Deployed Atlas graphs keep their custom ops (`atlas::qlinear`, `qk_matmul`, `pv_matmul`, `quantize_act`).
2. Classify each node. Matmul-class nodes give MACs and padded MACs (see Work below). Element-wise ops and reductions give VPU ops. Views give nothing. Copies and gathers move bytes only. Create ops write their output and read nothing.
3. Size every tensor. The dtype policy (see Bytes) gives each tensor its bytes. Each node records how many bytes it reads from each source tensor, with views resolved back to that source. A gather, slice or other view reads only its part; distinct parts of one tensor add up to at most its size.
4. Turn reads into traffic. The same per-node reads give `Q_compulsory` (each stored tensor once, intermediates free), `Q_unfused` (every op reads and writes DRAM) and `Q_vmem_estimate` (layer-fused within the VMEM budget).
5. Divide. `OI_x = 2 W_model / Q_x`, with FLOP and bytes summed over the whole graph before dividing.

One token of decode touches every weight byte once, so a decode linear sits near 2 FLOP/B; 32 tokens share the same weights and the layer reaches about 32 times that. That is why TinyLlama decode sits at 1.89 FLOP/B and prefill at 56.7 (`OI_compulsory`, [summary.md](results/summary.md)). `intensity --level layer` prints the per-layer table, and `intensity --op REGEX` treats one op as a standalone kernel.

## Work

`W_model` counts the matmul-class nodes of the FX graph that defines the workload (`workload.analyze`). Each adds `batch x M x K x N` from its logical, unpadded shapes. The classes are `mm`, `addmm`, `bmm`, `baddbmm`, `matmul`, `linear`, convolution, both products of `scaled_dot_product_attention` (QK^T and PV), the Atlas ops `qlinear`, `qconv2d`, `qk_matmul` and `pv_matmul`, and the rest of `workload.MATMUL`. One MAC is two FLOP.

- Attention counts dense, as the graph states it, with no credit for causal masking. A static KV cache counts at its declared length (64 slots in the TL100 TinyLlama deployment). Capture the graph at the context you report.
- Host matmuls count in `W_model`. They are model work and take time. The census reports them as `W_model_host`; the TinyLlama TL100 deployment runs the LM head on the host. `W_model = W_model_atlas + W_model_host` is checked.
- `W_model` excludes tile padding, recomputation, and quantize, dequantize and scale arithmetic.
- `W_padded` rounds each GEMM up to the tile (`mxu.accum_rows x mxu.rows x mxu.cols`). `W_model / W_padded` is the graph's padding efficiency; it counts host matmuls too, which are never padded on an MXU. `padding_efficiency_atlas = W_model_atlas / W_padded_atlas` counts the Atlas calls only (TinyLlama prefill: 0.939 graph, 1.000 Atlas).
- `W_executed` is read from the compiled program: each tile program's MXU and matmuls per launch, times launches. The launches the graph predicts must equal the launches the deployment records, call by call (`compiled.from_deployment`, `compiled.calls`); on TinyLlama all 35,904 launches match, all on MXU1. Without a compiled program the census takes `W_executed` as the Atlas nodes' padded MACs, labelled `estimated`, and every matmul is assumed to run on the MXUs unless the graph has Atlas ops. A phase without matmul nodes does not change the placement of the others. The census records the evidence of each symbol (`evidence_of`): a mismatch between program and graph makes the graph's values estimated and leaves the program's counted.

VPU work is one op per output element of an element-wise op and one per input element of a reduction. Conversions, copies, views, transposes and gathers count no ops; they only move bytes. Composite ops:

| Op | Reductions | Binary | Transcendental |
| --- | --- | --- | --- |
| softmax | 2 per element | 2 per element | 1 per element |
| layer norm, group norm | 2 per element | 3 per element, plus 1 per affine tensor | 1 per row (per sample and group) |
| attention (SDPA), per score | 2 | 3 (scale, softmax), plus 1 with a mask tensor; `is_causal` adds none | 1 |

The counts are checked against `torch.utils.flop_counter.FlopCounterMode` and closed forms (`tests/test_perf_workload.py`). An op-by-op count differs in two places: `is_causal` masks every score (one binary op per score that the table does not count), and RMSNorm's `+ eps` (one op per row) is not counted, as in the layer-norm rule.

## Bytes and traffic models

The dtype policy sets tensor sizes. `captured` keeps the graph's dtypes; it is the default for deployed Atlas graphs, whose codes are already uint8 or float8. `atlas`, the default for float graphs, stores matmul weights as E4M3 (1 B) and every other floating tensor as BF16 (2 B), the formats Atlas executes.

| Traffic (key, symbol) | Definition | Kind |
| --- | --- | --- |
| `compulsory`, `Q_compulsory` | Every weight, buffer and graph input read once (a gather, slice or view reads only its part); every output and state mutation written once. The minimum any schedule reaches with unbounded VMEM. | counted |
| `compulsory_per_phase`, `Q_compulsory_per_phase` | A multi-phase window: each phase's `Q_compulsory`, summed over phases x count. Every phase and repeat reads its stored tensors again: a bound only while phases share nothing on chip (no phase's weights fit in VMEM). | counted |
| `unfused`, `Q_unfused` | Every compute or copy node reads its inputs from DRAM and writes its output to DRAM; views are free. Op by op, ignoring capacity. | estimated |
| `vmem_estimate`, `Q_vmem_estimate` | A layer-fused schedule within a VMEM budget (default the 768 KiB compiler window, `--budget`). Intermediates stay on chip while they fit; otherwise the one needed furthest in the future spills (Belady). Layer inputs and outputs cross DRAM once, created graph outputs included. A GEMM whose operands do not fit re-reads the cheaper one. Batch-scaled work is capped at B times the batch-1 estimate (running the samples one after another is a schedule too). | estimated |
| `program`, `Q_program` | Every DMA transfer of every launch of the compiled program, sized from its own registers (`compiled.py`). `Q_partial_sums` is its K-split partial sums: each seed a launch reads and the extra write that stored it. | counted |
| `program_pattern` | A kernel without its own program: a program's DMA bytes per executed matmul and per output tile applied to the kernel. | estimated |
| `per_dispatch`, `Q_per_dispatch` | Each Atlas dispatch reads its inputs and writes its output once (census), with its read/write split. `Q_per_dispatch_padded` pads A, B and the output to the tile; a quantized operand read as one (codes, scale exponents) tuple pads its codes only. | counted |
| `Q_pmu` | PMU read plus write bytes over the window. | measured |

`Q_unfused` ignores capacity, so `Q_vmem_estimate` can exceed it when a GEMM's operands do not fit. Per layer, the models attribute bytes differently: `Q_compulsory` charges a stored tensor to the layer that reads it first, once for the graph; `Q_vmem_estimate` charges every layer the stored tensors it reads; `Q_unfused` charges each node to its layer. The `hf:` reference graphs return logits only, so their `Q_compulsory` leaves out the KV-cache writes.

`traffic.amplification = Q_pmu / Q_per_dispatch` is the product of four factors, reported separately:

| Factor | Formula | TinyLlama TL100 | Says |
| --- | --- | ---: | --- |
| `traffic.prediction` | `Q_pmu / Q_program` | 1.000 | the run executed the compiled program and nothing else |
| `traffic.partial_sums` | `Q_program / (Q_program - Q_partial_sums)` | 1.006 | K-split partial sums: TinyLlama's down projection runs K = 5,632 as chunks of 64, 63 and 49 tiles |
| `traffic.rereads` | `(Q_program - Q_partial_sums) / Q_per_dispatch_padded` | 1.928 | operands re-read: each 32-row A tile is reloaded for every output tile |
| `traffic.dma_padding` | `Q_per_dispatch_padded / Q_per_dispatch` | 1.025 | operands padded to the tile: an M = 1 decode row is moved as 32 rows |

On TinyLlama the 1.99 amplification is re-reads, partial sums and padding, not cross-call reloads.

## Operational intensity

Operational intensity is FLOP per DRAM byte (read plus write) under a named traffic model, written `OI_x`. MAC per byte is half of it. Always name `x`.

| Metric | Formula | Describes |
| --- | --- | --- |
| `OI_compulsory` (`OI_compulsory_per_phase` for a window) | `2 W_model / Q_compulsory` | the workload |
| `OI_vmem_estimate`, `OI_unfused` | `2 W_model / Q_vmem_estimate`, `2 W_model / Q_unfused` | the workload on this VMEM, or op by op |
| `OI_per_dispatch` | `2 W_model_atlas / Q_per_dispatch` | the placement |
| `OI_program` | `2 W_model_atlas / Q_program` (`compiled --dispatches`) | the compiled program, model FLOP |
| `OI_program_executed` | `2 W_executed / Q_program` | the compiled program before any run, executed FLOP |
| `OI_pmu` | `2 W_model_atlas / Q_pmu` | the implementation, from a run |
| `OI_pmu_executed` | `2 W_executed / Q_pmu` | operand reuse of the compiled schedule, padding included |

The last five cover Atlas work only. Atlas DMA moves only the operands of Atlas dispatches, so host work and host memory traffic stay out of both terms. A 32x32x32 FP8 tile matmul that loads both 1 KiB operands and stores its 2 KiB BF16 result moves 4 KiB: `2 x 32,768 / 4,096 = 16` FLOP/B, as K32 measures.

### Intensity of a whole program

`atlascc perf compiled --dispatches` gives FLOP and bytes per dispatch and the program totals (`compiled.py`). A dispatch is one device call or one host node. These rules hold.

1. Aggregate FLOP and bytes separately, then divide: `OI = sum(count x FLOP) / sum(count x bytes)`. Never average intensities. On TinyLlama, `OI_per_dispatch` is 60.74 FLOP/B in prefill and 2.00 in decode. Their mean is 31.37, but the program's `OI_per_dispatch` is `(62.38 + 1.95) GFLOP / (1.027 + 0.976) GB = 32.11` FLOP/B.
2. Data not yet seen counts toward the bytes, and what is "seen" depends on the memory model. With unbounded on-chip memory only the first touch counts (`compulsory`). When nothing persists between dispatches, every dispatch loads its own operands (`per_dispatch`, `program`), as on Atlas today. With the VMEM capacity it is `vmem_estimate`. Always name the model.
3. Per-dispatch totals are multiplied by the dispatch count, and per-phase totals by the phase count. This assumes each repetition reloads its data. That holds for weights on Atlas, where nothing persists between dispatches and no phase's weights fit in VMEM. It does not hold automatically for small tensors shared between dispatches.
4. Only the final result is stored. Partial sums are free while they stay in the MXU accumulators within one dispatch. When K is split across launches, partial sums go through DRAM and count (`Q_partial_sums`, `traffic.partial_sums`).
5. Expected loads come from the tiling formula. For `C[M,N] = A[M,K] B[K,N]` with `m x n` output tiles and K streamed, `Q.expected = |A| ceil(N/n) + |B| ceil(M/m) + |C| + 2 (c - 1) |C|` for K in `c` chunks. A is loaded `ceil(N/n)` times and B `ceil(M/m)` times. The reload factor `Q_program / Q.expected` shows where a schedule loses intensity. Keep the algorithmic minimum (`OI_compulsory`) and the implementation's intensity as separate numbers.
6. Keep numerator and denominator consistent. Model FLOP over actual bytes measures the implementation's efficiency. Executed FLOP over executed bytes is the hardware view. Never put executed-FLOP and model-FLOP points on one axis without saying which is which.

On TinyLlama the weights load once (`ceil(M/32) = 1`) in both phases. Prefill's reload factor is 1.000 for every matmul. Decode's is 1.97 for the projections, all of it DMA padding: an M = 1 row is moved as 32 rows, so A is loaded 2,048 times where the formula expects 64. The decoded bytes of all 396 dispatches add up to the run's PMU read and write bytes exactly.

## The measurement window

For a Merlin deployment, `C_run` is the host `rdcycle` delta around `merlin_deployment_run()`, printed by the harness as `ATLAS STATUS <rc> CYCLES <C_run>` (atlas-mlir `deployment_link.py`; every line is in [MEASURING.md](MEASURING.md)).

- It includes every host region, Atlas dispatch, DMA and phase, the IMEM program writes of every launch and the trace markers printed inside the run. The harness caches programs and writes only the IMEM words that differ from the loaded image (`imem.words_per_launch` averages 267 on TinyLlama, each a fenced MMIO write). It excludes the one-time load and bind (weights placed in DRAM, window cleared).
- The harness disables, clears and enables the PMU, reads `rdcycle`, runs `merlin_deployment_run()`, reads `rdcycle`, disables the PMU and takes one snapshot of all 228 counters. Each MMIO write is fenced. `0 <= imem.observation_cycles - C_run < 1024` is checked on every run (32 cycles on K32 and TinyLlama, 516 on K64).
- The host (Shuttle) and the Atlas tile share the 500 MHz system-bus clock, so `C_run` is in Atlas cycles.
- PMU `event` counters (`core.run_cycles`, MXU, VPU, XLU, LSU, MREG, VMEM banks) advance only while Atlas execution is enabled (`execRun`) and stop when the core halts at ECALL, even while a unit is still busy. `alwaysEvent` counters (all DMA and IMEM events, and `core.instructions_retired`) advance whenever the PMU is enabled.
- `--window-cycles` replaces `C_run` with a given window. The PMU counters still cover the whole run, so every PMU-based metric is then unavailable.

Three windows are used, and every metric names the one it divides by (the window column of [METRICS.md](METRICS.md)).

| Window | Cycles | Used by |
| --- | --- | --- |
| `C_run` | the host `rdcycle` span | `mfu`, `hfu`, busy fractions, bandwidths over the window, workload-scope bounds |
| `C_atlas` | `pmu.core.run_cycles` | `mfu_atlas`, `hfu_atlas`, `core.dma_fence_stall`, Atlas-scope bounds; npu_model cycles (npu_model simulates the device program alone) |
| `C_kernel` | `C_atlas` of a deployment with one device call, or the span between region markers around the call | `kernel_utilization_resident`, `kernel_utilization_streamed`, `roofline_efficiency` in kernel scope |

`C_atlas` holds every Atlas launch and no host time; on TinyLlama it is 11.52 % of `C_run`, and 99.31 % of it is DMA fence stall. Kernel scope is refused when the compiled program shows more than one device call or is not given, since `C_run` then holds host work.

Region markers give the cycles of every 32 deployment calls, and `atlascc perf utilization --trace` maps each window to its calls, their model MACs (graph) and their executed MACs (compiled program). The `PROGRAM_RETURNED` marker closes the last window; in a run cut off, that window stays open and is not reported. A window holding calls of two phases is reported on its own (`prefill+decode`). `all windows` sums the closed windows and equals `C_run` up to the marker printing (`BOUND` to `PROGRAM_RETURNED` is within 1,000 cycles of `C_run` on TinyLlama). The trace rates are `window_utilization_model_atlas = W_model_atlas / (P_mxu2 x window cycles)` and `window_utilization_executed = W_executed / (P_mxu2 x window cycles)`: a window's cycles include its host calls and its MACs do not, so neither is an mfu or an hfu. A window's time cannot be split between its host and device calls. To estimate one window's host time, subtract the typical cost of its other calls and label the result estimated.

## Utilization definitions

All are against `P_mxu2` = 2,048 MAC/cycle (both MXUs, dense FP8) unless the name says otherwise.

| # | Metric | Formula | Answers |
| --- | --- | --- | --- |
| 1 | `mfu` | `W_model / (P_mxu2 * C_run)` | How much of the peak the workload's own math used, every overhead included. The headline. |
| 1a | `mfu_atlas` | `W_model_atlas / (P_mxu2 * C_atlas)` | What the MXUs reached while Atlas ran, host time excluded. |
| 2 | `hfu` | `(W_executed + W_model_host) / (P_mxu2 * C_run)` | The MACs the machine executed, padding included, the host's too. `hfu - mfu = padding_loss = (W_executed + W_model_host - W_model) / (P_mxu2 * C_run)` exactly. |
| 2a | `hfu_atlas` | `W_executed / (P_mxu2 * C_atlas)` | Executed MACs while Atlas ran. |
| 3 | `kernel_utilization_resident` | `W_model_atlas / (P_mxu2 * C_kernel)`, resident, `W_model_host = 0` | The compute engine's efficiency with operands preloaded in VMEM. |
| 4 | `attainable_utilization` | `W_model / (P_mxu2 * T_sol_overlap)` at compulsory traffic and `B_sustained` | The best any schedule can do given padding, VPU work, the LSU and the sustained bandwidth: an upper bound. |
| 4a | `utilization_vmem_estimate` | the same with `Q_vmem_estimate` | What the modelled VMEM schedule would reach. An estimate: a tiled schedule can beat `Q_vmem_estimate`. |
| 5 | `roofline_efficiency` | `T_sol_overlap / C_run` (`T_sol_overlap / C_kernel` in kernel scope) | How close the implementation is to what the platform allows: `mfu / attainable_utilization`. |
| 6 | MXU cycle accounting | model `W_model.mxuN / P_mxu1`, padding `(W_executed.mxuN - W_model.mxuN) / P_mxu1`, overhead `compute_cycles - W_executed.mxuN / P_mxu1`, not computing `C_run - compute_cycles` | Where one MXU's window went. The parts sum to `C_run`. |
| 7 | `kernel_utilization_streamed` | `W_model_atlas / (P_mxu2 * C_kernel)`, not resident, `W_model_host = 0` | What a kernel reaches with its real memory traffic. |

A window is resident when it has no DMA command, no DMA beat and no IMEM load (`dma.commands = dma.beats_issued = imem.host_write_words = 0`). Inputs resident (no DMA read, writes allowed) is reported beside it. The kernel metrics use `W_model_atlas` and are refused when the window holds host MACs, so their `.one_mxu` variants (`W_model.mxuN / (P_mxu1 * C_kernel)`, exactly one MXU used) and the kernel ladder share one basis.

### Speed of light

`T_sol_overlap` is the time of the slowest resource, every resource overlapped: the bound. `T_sol_no_overlap` is the sum of the same terms, as today's fenced programs run them (`dma.fence_wait_cycles = dma.active_cycles` on every recorded run): the ECM no-overlap limit, an estimate and never a bound, since some overlap remains. With the compiled program's launches, `T_sol_per_dispatch` sums each launch's slowest term: launches run one after another (the harness waits for each) and resources overlap inside one (Gables, serialized IPs). It is a bound for that execution order and sits between the other two.

| Term | Workload scope | Atlas scope, `Q_per_dispatch` | Atlas scope, `Q_program` (compiled program) |
| --- | --- | --- | --- |
| MXU | `W_padded / P_mxu2` | `W_padded_atlas / P_mxu2` | the busier MXU's own commands: compute, weight push and pop at `mxu.tile_cycles` each, with the sequencer port and push-path rules (`compiled.mxu_port_cycles`) |
| VPU | `T_vpu` of the graph | `T_vpu` of `V_model_atlas` | the executed ops per opcode at their RTL cycles, one-slot ops paired across the two slots unless they share lane logic (`compiled.VPU_OPS`) |
| LSU | DRAM reads by VLOAD and writes by VSTORE, 1 KiB per `T_lsu` | the same with `Q_per_dispatch` | the program's VLOADs and VSTOREs at `T_lsu` each |
| XLU | not modelled | not modelled | the program's transposes at `T_xlu` |
| Scalar issue | not modelled | not modelled | one cycle per retired instruction; in `T_sol_no_overlap` without the instructions that issue a unit command, already in that unit's term |
| DRAM | `T_dram(Q_x)` | `T_dram(Q_per_dispatch)` | `T_dram(Q_program)` |
| Utilization | `W_model / (P_mxu2 * T_sol)` | `W_model_atlas / (P_mxu2 * T_sol)` | `W_model_atlas / (P_mxu2 * T_sol)` |
| Roofline efficiency | `T_sol / C_run` | `T_sol / C_atlas` | `T_sol / C_atlas` |

`T_vpu = V_model_1 / P_vpu + V_model_2 / P_vpu2 + V_model_r / P_vpu_red`, the time the graph's element ops take at VPU peak (`vpu.model_ops_at_peak` is `T_vpu / C_run`). The `attainable` block gives every bound per DRAM roof, keyed `traffic@roof` (for example `compulsory@sustained`, `program@link_framed`). Each entry records its scope, window, basis, the condition under which it holds, its role, the measured metric it caps, the bounding resource, the three `T_sol` values, a one-MXU value with `P_mxu1` and the roofline efficiency over its window. Rows on estimated traffic (`vmem_estimate`, `unfused`, `program_pattern`) have role `estimate`. A window with no work, or one whose terms are all zero, gives no bound (`attainable_unavailable` says why). In kernel scope every row divides by `C_kernel`, and `resident` bounds a kernel whose operands are in VMEM: no DRAM term, the LSU loading each operand once. A measured resident window is capped by `resident` only; a streamed one by the DRAM bounds only. `compute_only` drops the DRAM and LSU terms; its `padding_bound` is the padding efficiency. It carries the MXU0 caveat: a same-accumulator matmul on MXU0 waits for the registered row-0 writeback (64 cycles), so one accumulator chain reaches 50 % of the MXU0 peak; MXU1 sustains its peak on one accumulator.

Each bound also reports its MXU term two ways (`mxu_terms`): `any_placement`, the work over both MXUs' peak, valid for any placement of the work; and, for the compiled program, `this_program`, the busier MXU's own commands. The MXU and VPU rules are those of npu_model's `speed_of_light` (`mxu_cycles`, `vpu_cycles`), which follow the RTL. Given npu_model stats for the same compiled program, the consistency checks compare the counted MXU terms with npu_model's `speed_of_light` resources: they must be equal (a mismatch is a counting bug and makes the run inconsistent); the VPU, XLU, LSU and scalar terms are compared as notes. npu_model's timeline also gives the share of Atlas-active cycles with at least two and three units busy at once (`units.overlap_2plus`, `units.overlap_3plus`, simulated), which the PMU cannot see.

When a program waits for every DMA command before issuing the next (TinyLlama: one `DMA_WAIT_ANY` per command), each command costs at least the unloaded round trip, which delivers its first beat, plus its other bytes at the measured stream rate of its direction. `program@fenced_dma` sums that per launch with the launch's other terms, launches one after another: a bound under that condition. The round trip is measured (DMA probe case D1, `dma_round_trip` in `platforms/tl100.json`): 420.4 cycles read, 343.7 write.

`T_dram` follows the roof:

- On the serial link (`link_framed`), each 32 B DMA transaction is a data message one way and a header-only request or acknowledgement the other: `T_in = link.ratio * (link.msg * n_r + link.hdr * n_w)` and `T_out = link.ratio * (link.msg * n_w + link.hdr * n_r)` core cycles, `n = bytes / 32`, and `T_dram = max(T_in, T_out)`. At TL100 clocks that is `5 * (30 n_r + 6 n_w)` and `5 * (30 n_w + 6 n_r)`. The DMA issues commands in order through one TileLink A port, so reads and writes overlap only at command tails: the two-direction model is optimistic for a mix.
- The raw link (`link_raw`) charges payload only, `max(Q_read, Q_write) / B_link_raw`.
- A shared channel (`dram_model` on npu_model, and `sustained` with measured read and write streams) charges `Q_read / B_read + Q_write / B_write`: reads and writes take turns. A single sustained rate divides the total bytes.
- Every direction-aware roof needs the traffic's read/write split; without one the bound is unavailable, never charged as all reads. The LSU term needs the split too.

On TL100, `B_sustained` is measured by the DMA probe ([examples/perf/dma-probe](../../examples/perf/dma-probe/README.md); `platforms/tl100.json` measurement `dma_probe`, artifact `tl100-dma-probe`): 16 MiB streams of 4 KiB commands with 8 outstanding moved 0.1132 B/cycle read, 0.1306 B/cycle write and 0.1210 B/cycle total mixed. The mixed stream ran within 0.3 % of the turn-taking model, so `sustained` is a shared roof. It is the headline attainable roof and the primary roofline roof. On `npu-model`, `B_sustained` is the larger of the read and write curve peaks: an upper bound from model parameters (`simulated`).

Observed rates are reference rates, not roofs. K64's DMA rate (0.0867 B/cycle) is a lower bound on the sustained bandwidth. The `reference_rates` block shows each, with the utilization the traffic would reach at that rate, role `reference`. It is in no bound, no ladder and no ridge.

Rules that follow:

- Never divide two MXUs' work by one MXU's peak. Divide one MXU's work by `P_mxu1` and the pair's by `P_mxu2`. Code that uses one MXU is capped at 50 % of `P_mxu2`; the TL100 TinyLlama tiles are all `VMATMUL*_MXU1`.
- `compute_cycles` is longer than MAC time. The RTL's `computeBusy` covers issue, fill and drain. An isolated matmul keeps MXU0 busy 94 cycles (32 + the 62-cycle systolic pipeline) and MXU1 34 (32 + 2), hence the `overhead` part of definition 6. `data_cycles` (push or pop) overlaps compute and is reported, never subtracted.
- A phase or kernel uses its own window and work. Never pair one window's work with another's cycles; the consistency checks refuse it.
- Name the scope with `utilization --scope application|phase|kernel`. The JSON records `scope` as `application`, `phase`, `kernel resident` or `kernel streamed`, and an `intensity --op|--layer -o` work file selects `kernel` by default. The kernel metrics exist only in kernel scope.

## Consistency

`evaluate` checks that the work, the census, the compiled program and the run belong together. A failing check lists the run in `problems`, marks every metric it touches `inconsistent` (the value is kept for diagnosis), and makes `utilization` exit with status 1.

| Check | Holds when | Touches |
| --- | --- | --- |
| PMU identities (`pmu.identities`, 29 on TL100) | bytes = 32 x transactions; histogram sums; issued = completed (window edge); response-wait beat cycles = summed latencies (Little's law as an identity); fence wait <= DMA active; event counters <= `core.run_cycles`; VLOAD and VSTORE lines = 32 x commands, rows = lines, active = 34 x commands; VMEM writes = DMA reads + VSTORE lines + scalar stores; VMEM reads = DMA writes + VLOAD lines + scalar loads (a host TileLink access has no counter and breaks them); MREG contention = 0; `imem.load_overlap_cycles` = its duplicate; `data_cycles <= 32 x commands`; `compute_cycles <= L x commands`; XLU active = 65 x commands | the unit's PMU metrics |
| PMU span | `0 <= imem.observation_cycles - C_run < 1024` | metrics that combine PMU counters with `C_run` |
| Census against the PMU, per MXU | with `n = W_executed.mxuN / 32,768`: `n <= mxuN.commands` and `32 n <= mxuN.compute_cycles <= L n` (L = 94 on MXU0, 34 on MXU1); equality with `L n` holds for isolated matmuls and is reported | metrics that combine work-side inputs (W, V, Q, census) with run-side ones (`C_run`, `C_atlas`, `C_kernel`, PMU) |
| Compiled program against the run (`--binary`) | the 28 predicted counts exact; `compute_cycles` and `data_cycles` exact for commands that do not overlap, and inside the range overlap allows otherwise (a note) | as above |
| Work | `W_model = W_model_atlas + W_model_host`; model <= executed (`W_model_atlas`, `W_model.mxuN`, `V_model_atlas`); `hfu - mfu = padding_loss` | as above |
| Traffic | read + write = total for every traffic model a direction-aware roof uses | `roofline_efficiency` |
| Units | utilization <= busy x issue interval / busy duration: 1 for the MXUs and the VPU, 35/34 for the LSU paths, 66/65 for the XLU | that utilization |
| Ratios | every bounded ratio (a utilization, busy or share) at most 1 | that metric |
| Bounds | each measured utilization at most every bound of its scope and window that applies (`mfu` against workload rows, `mfu_atlas` against Atlas rows, the kernel metrics in kernel scope) | `roofline_efficiency` |

VMEM contention the DMA stalls do not explain (`vmem.unexplained_contention`: an LSU-LSU conflict, a scalar or host access) is a note, not an identity. TinyLlama's work with K32's receipt fails the census check (1,903,616 matmuls cannot run in 34 compute cycles) and the ratio check (`mfu` 5,012 %). The TinyLlama run with its own work and program passes all 87 checks.

## Busy against utilization

Busy is the fraction of the window a unit's busy signal is high, from the PMU (`<unit>.busy`). Utilization is the unit's work over what it could do at peak in the same window: `utilization_executed` counts what the unit executed (padding included), `utilization_model` only model work. `model_per_busy` and `executed_per_busy` are those utilizations over busy.

| Unit | Busy | Executed utilization | Model utilization |
| --- | --- | --- | --- |
| `mxu0`, `mxu1` | `pmu.mxuN.compute_cycles / C_run` (`data_busy`, `push_pop_pressure` beside it) | `W_executed.mxuN / (P_mxu1 * C_run)` | `W_model.mxuN / (P_mxu1 * C_run)` |
| both MXUs (`mxu`) | mean of the two | `W_executed / (P_mxu2 * C_run)` | `W_model_atlas / (P_mxu2 * C_run)` |
| `vpu` | `pmu.vpu.active_cycles / C_run`, the OR of the two slots | `(V_executed.1 / P_vpu + V_executed.2 / P_vpu2 + V_executed.r / P_vpu_red) / C_run` | the same with `V_model_atlas` |
| `xlu` | `pmu.xlu.active_cycles / C_run` (65 per transpose) | `xlu.commands * T_xlu / C_run` (66 per transpose: the issue interval) | none |
| `lsu.vload`, `lsu.vstore` | active cycles over `C_run` (34 per command) | commands x `T_lsu` / `C_run` (35 per command: the issue contract; the hardware accepts at 34) | none |
| `vmem ports` | none | `sum (read + write) / (N_banks.vmem * C_run)` | none |
| `dma (any channel)` | `pmu.dma.active_cycles / C_run` | `max(T_in, T_out) / C_run` of the measured transactions (`dma.link_occupancy`) | none |
| `core` | `atlas_enabled = C_atlas / C_run` | `pmu.core.instructions_retired / C_run` | none |

The LSU and XLU utilizations keep the issue interval that `T_sol` uses, so they can exceed busy by 35/34 and 66/65; the consistency check allows exactly that factor. The DMA engine has one busy counter for all channels and directions, so it is one row; per-direction bytes, `dma.write.inflight_share` (writes' share of the summed latencies) and `dma.request_backpressure_share` stand beside it. The core row replaces IPC with stall attribution: `core.dma_fence_stall = fence_wait / C_atlas`, `core.executing = (C_atlas - fence_wait) / C_run` and `core.other_stall = (C_atlas - fence_wait - retired) / C_atlas`. A one-slot VPU stream that never pairs reads at most 50 % model per busy, because busy is the OR of the slots. MREG contention is an error flag (`mreg.conflict_cycles`), and `max_bank_share` is shown only when banks contend. `imem.not_halted_fraction` is the share of the PMU span the core is not halted, not fetch demand.

On the TL100 TinyLlama run `mxu1.busy` is 0.0201 %, `mxu1.utilization_executed` 0.0190 % and `mxu1.utilization_model` 0.0098 %: 48.5 % model per busy and 94.1 % executed per busy [measured]. Atlas is enabled for 11.52 % of `C_run` and waits on a DMA fence for 99.31 % of that, so it executes for 0.0791 % of `C_run`. DMA occupies 5.72 % of the inbound link direction and 50.0 % per DMA-active cycle; the memory path refuses a ready request in 83.2 % of DMA-active cycles. VPU utilization counts Atlas work only. `vpu.model_ops_at_peak` says nothing about Atlas, and `vpu.host_op_share` is the part of the graph's element ops the host ran. The TinyLlama tiles execute no VPU instruction and the PMU agrees (`vpu.commands` = 0), so its VPU utilization is 0 and its host share 100 %.

## The ladder of levels

Levels 1, 2, 4 and 6 are bounds and need no run. Levels 3, 5 and 7 are measured. Each bound caps the measured level after it in the same scope. Rows on estimated traffic are listed without a level (`est.`, role `estimate`): they are not bounds.

| Level | Name | Computed as | Window |
| --- | --- | --- | --- |
| 1 | peak | 100 % | none |
| 2 | compute-only attainable | `compute_only` | none |
| 3 | kernel utilization, resident | definition 3 | `C_kernel`, operands preloaded in VMEM |
| 4 | kernel attainable | `resident`, and the bounds at each DRAM roof with the kernel's work and traffic | none |
| 5 | kernel utilization, streamed | definition 7 | `C_kernel`, operands streamed from DRAM |
| 6 | application attainable | workload-scope bounds; Atlas-scope bounds | none |
| 7 | `mfu`; `mfu_atlas` | definitions 1 and 1a | `C_run`; `C_atlas` |

Every level is given against both MXUs and against one, because a kernel on one MXU cannot pass 50 % of `P_mxu2`, and every bound with `T_sol_no_overlap` beside it. `atlascc perf intensity` with `--op` or `--layer` extracts one op or layer and prints levels 1 to 5. The kernel's compulsory traffic is what it reads and writes once each. With `--deployment` it adds the compiled traffic: `program` when the program executes exactly this kernel's padded MACs, otherwise `program_pattern`, the program's bytes per executed 32x32x32 matmul and per output tile applied to this kernel (estimated). For SigLIP layer 0 q_proj in the SmolVLA prefix (node `qlinear_1`, 1024 x 768 x 768), level 4 is:

| Level 4 at | One MXU | Both MXUs | Kind, role |
| --- | ---: | ---: | --- |
| resident in VMEM, the LSU loading each operand once | 100.00 % | 100.00 % | derived, bound |
| compulsory traffic, measured DMA roof (`sustained`) | 2.44 % | 1.22 % | measured, bound |
| compulsory traffic, serial-TL framed (not reachable by the DMA) | 6.81 % | 3.40 % | derived, bound |
| compulsory traffic, serial-TL raw (not reachable by the DMA) | 30.00 % | 15.00 % | derived, bound |
| K32's compiled traffic, 2 KiB per matmul and per output tile, measured DMA roof | 0.17 % | 0.09 % | estimated, estimate |
| at the K64 reference rate, 0.0867 B/cycle | 1.73 % | 0.87 % | reference |

## Peaks and roofs

```
P_mxu2    = mxu.count x accum_rows x rows x cols / tile_cycles = 2 x 32 x 32 x 32 / 32 = 2,048 MAC/cycle
          = 4,096 FLOP/cycle = 2.048 TFLOP/s at 500 MHz (FP8; Atlas has no BF16 matmul mode)
P_vpu     = 2 slots x 1,024 elements / 65 cycles = 31.5 op/cycle   (single ops paired across unit groups)
P_vpu2    = 1,024 / 65 = 15.75 op/cycle                           (a double op holds both slots)
P_vpu_red = 1,024 / 33 = 31.0 op/cycle                            (the fastest reduction: a row max or min)
B_vmem    = 2 x 1,024 B / 35 cycles = 58.5 B/cycle                (VLOAD 29.3 per direction, concurrent with VSTORE)
```

An MXU issues one 32x32x32 matmul every 32 cycles: the minimum stride. 1,024 MAC/cycle per MXU holds only under the RTL's conditions (`mxu.tile_cycles` in [PLATFORMS.md](PLATFORMS.md)): MXU0 needs alternating accumulators (one accumulator gives 512), new weights every tile give 993 on MXU1, and each burst pays the drain (62 cycles on MXU0, 2 on MXU1). 2,048 for both needs operands resident or reused in MREG; a kernel fed through the LSU is capped at 91 % of one MXU and 46 % of both. A VPU slot is held 64 cycles for the operand rows (1,024 BF16 elements over 16 lanes) plus the lane-box latency. Every arithmetic lane box has one stage (`vpu.unit_latency`, `vpu.exp_latency`, `vpu.sincos_latency`), so mul, exp and sin/cos take 65 cycles like add. Per opcode (`compiled.VPU_OPS`):

| Ops | Slots | Cycles | MREG rows read / written |
| --- | --- | ---: | --- |
| add, sub, mul, pairwise max and min | both | 65 | 128 / 64 |
| row sum | both | 38 | 64 / 64 |
| row max and min | both | 33 | 64 / 64 |
| reciprocal, sqrt, log2, tanh, relu, move, exp, sin, cos, square, cube, FP8 pack | one | 65 | 64 / 64 (pack 64 / 32) |
| FP8 unpack (two beats per row) | one | 66 | 32 / 64 |
| column sum, max and min (the pair read twice) | one | 129 | 128 / 64 |
| immediates (all, row; column, one) | one | 64; 32 | 0 / 64; 0 / 32 |

Two single ops share the two slots unless they are the same op or both use one of the seven shared-logic groups (`vpu.shared_unit_groups`: exp, sin/cos, square/cube, column max with pairwise max, column min with pairwise min, immediates, add/sub/sum). A stream of one op runs at 15.75 op/cycle, half of `P_vpu`. `P_vpu_red` uses the fastest reduction so that `T_vpu` stays a lower bound and per-busy ratios stay at most 1; the compiled program's VPU term uses the per-opcode cycles instead. The other RTL facts (VMEM 1.5 MiB in 6 contiguous 256 KiB banks, DMA 32 B beats, 8 command slots behind one in-order issue pointer, the XLU's 66-cycle issue interval and 65 busy cycles, LSU busy 34 of every 35 cycles, MXU pipelines of 62 and 2 cycles) are in [PLATFORMS.md](PLATFORMS.md). TL100 has no memory port on the chip. Every DMA beat crosses the 32-bit serial TileLink.

```
B_link_raw            = 4 B per link cycle x 100 MHz / 500 MHz                 = 0.8 B/cycle per direction, 1.6 both ways
header                = 3 flits per beat x (1 id + 1 data phit)                = 6 link cycles
32 B message          = (1 header + 4 data beats of 8 B) x 6                   = 30 link cycles
B_link_framed_read    = B_link_framed_write = 32 B / (5 x 30)                  = 0.213 B/cycle
balanced mix          = 64 B / (5 x (30 + 6)) per direction pair               = 0.356 B/cycle in total
```

The flits per beat (3) come from the A-channel header width in `TLSerdes.scala` (64-bit address, 8-bit size and source: 88 bits), the phits per flit (2) from the channel id `Serdes.scala` puts before every flit; `platforms --verify` checks both. Host (Shuttle, Saturn) traffic crosses the same link and no counter sees it, so the per-direction link metrics are Atlas DMA's share only (`dma.link_in.atlas_occupancy`, `dma.link_out.atlas_occupancy`, `dma.{read,write}.atlas_link_share`, `dma.{read,write}.payload_vs_stream_ceiling`).

The link rates are derived upper bounds that Atlas's sequential DMA does not reach. The DMA probe measured why (case D3, `hub_line_serialization`): the rocket-chip broadcast coherence hub takes one operation per 64 B line and a busy line blocks its single input, so the two 32 B beats of a line serialize. At a 32 B stride one-beat commands run at 0.113 B/cycle read and 0.130 write, the rates of the sequential streams; with one beat per line (64 B or 4 KiB stride) the hub never refuses and the framed link limits, at 0.207 B/cycle, 97 % of `B_link_framed_read`. Case D1 measured the unloaded round trip at the DMA port: 420.4 cycles read, 343.7 write (`dma_round_trip`). The PMU's mean read latency (about 1,550 cycles on TinyLlama, 2,132 on K64) is the loaded latency, mostly queueing in front of the hub. Little's law gives K64's 0.087 B/cycle from the PMU's in-flight integral and latencies because `dma.response_wait_beat_cycles` equals the summed latencies exactly; that equality is a window-edge check, not a metric. `dma.concurrency_ceiling = N_hub x 32 B / L_unloaded_read`, with the hub's 4 trackers (RTL), is 0.30 B/cycle, above the framed link: the trackers do not limit. Dividing by the loaded latency would be circular.

A roofline's x axis counts read plus write bytes, so every drawn DRAM roof is the largest total rate of the metrics roof it stands for: the measured DMA roof at the faster stream (0.131 B/cycle), the link protocol at a balanced mix (0.356) and the raw link both ways (1.6). Each hollow (bound) point sits at its own bound from `metrics.attainable` for that traffic under the primary roof, so padding, VPU, LSU and the read/write mix are in its y, and it lies on or under every roof drawn. A roof's ridge point is `4,096 FLOP/cycle / B`: 31,372 FLOP/B at the measured roof, 11,520 at the link protocol and 2,560 at the raw link. Every TinyLlama and SmolVLA phase sits left of every DRAM ridge (the densest, SmolVLA's prefix, at 993 FLOP/B). No on-chip roof is drawn on a DRAM roofline: its intensity counts other bytes (LSU bytes; the VLOAD ridge is 140 FLOP per LSU byte). `roofline.ceilings(platform, runs)` returns every compute ceiling, DRAM roof and reference rate as data.

| Platform | What it is | Clocks | DRAM roofs | Gives |
| --- | --- | --- | --- | --- |
| `tl100` | FireSim F2 image `agfi-01801609946571cda` (`FireSimTetheredPenguin26TL100Config`): Penguin26 as taped out, tethered to an emulated bring-up FPGA, 228-counter tile PMU | chip 500 MHz, serial-TL and bring-up side 100 MHz | measured DMA streams 0.113 read, 0.131 write, 0.121 mixed B/cycle (the roof); link raw 0.8 and framed 0.213 B/cycle per direction (upper bounds, not reachable); K64's 0.087 is a reference rate | every metric |
| `npu-model` | npu_model `b97b2f5` cycle model, `DefaultHardwareConfig`, DRAM curve backend, per-unit busy cycles (npu_model labels them utilization; they are busy, and its compute rates are executed-MAC rates) | 500 MHz implied by the curve | 1.363 read, 1.477 write B/cycle, shared (untethered VCS EE290SimConfig, no serial link) | simulated metrics over `C_atlas` |
| `board` | the silicon on its bring-up board; 32-bit Atlas `cycle` and `instret` CSRs, no PMU | unconfirmed (500 MHz design or 100 MHz bench default; link 200 MHz per a design comment) | none until the clocks are confirmed | mfu and hfu only |

The FireSim image's RTL differs from the taped-out RTL only in instrumentation, so compute timing measured on `tl100` carries over to the silicon. The DRAM path does not, because its clock differs. On the board the 32-bit cycle CSR wraps every 8.6 s at 500 MHz, and the kernel metrics are unavailable because no PMU can show the window was DMA-free.

## Batch

A batch is B independent samples that share weights. Work, activations, inputs and outputs scale with B, and weights do not. Report the batch with every number and use the window of the whole batch (per-sample `C_run / B`).

- Export at batch B when you can (`hf:` targets, or a factory with a `batch` argument, take `--batch B`). Otherwise `--scale-batch B` derives it from the batch-1 graph (`models.scale_batch`). GEMMs with a weight grow in M, the others in their batch dimension, and padding, traffic, intensity and census are recomputed. Tensors built without a graph input stay at batch 1 (position ids, causal masks, rotary tables, work inside higher-order ops). The result carries `batch_scaled: true`, and every number built on it is estimated.
- Against real batch-B TinyLlama exports, derived prefill MACs, padded MACs and `Q_compulsory` are exact. VPU ops, `Q_unfused` and `Q_vmem_estimate` are slightly low, because transformers builds the causal mask (prefill) and the rotary angles (decode) per sample. Use `--batch` when VPU or byte counts must be exact.
- Batch moves points right on the roofline, but the KV cache grows with B. TinyLlama decode `OI_compulsory` at B = 1, 4, 16 and 64 is 2.0, 8.0, 31.7 and 122 FLOP/B at context 32, and 2.1, 8.0, 28.3 and 77.8 at context 512. Batch also fills the 32-row MXU tile. Padding efficiency is 3.1 % at B = 1 and, at B = 64, 85 % at context 32 and 41.5 % at context 512, because attention against the cache stays a one-row GEMM per sample.

## Evidence kinds and roles

Every value carries one evidence kind from a closed set; any other label raises.

| Kind | Comes from |
| --- | --- |
| measured | FPGA cycles and PMU counters (FireSim, or the board's cycle counter); a bandwidth with its probe's receipt |
| simulated | npu_model cycles and parameters (its DRAM curve), RTL simulation |
| counted | exact counts of a graph or compiled program: MACs, element ops, bytes, launches, `Q_compulsory`, `Q_per_dispatch`, `Q_program` |
| derived | computed from RTL sources and counts only: peaks, link roofs |
| estimated | a model with assumptions: `Q_unfused`, `Q_vmem_estimate`, `program_pattern` traffic, an assumed placement, batch-scaled work, a bandwidth given without a receipt |
| recorded | a value copied from a record, its source not read (`--use-recorded`) |

A number's kind is the weakest among the inputs it reads, ranked estimated < recorded < simulated < measured < derived < counted. Every symbol a value reads counts, the VPU peaks and counts, the LSU and XLU intervals, the program counts and both directions of a roof included. A measured `C_run` over a counted `W_model` is measured, a simulated census over a FireSim `C_run` is simulated, and anything built on `Q_vmem_estimate` is estimated. A bound carries its roof's evidence: on npu_model's DRAM curve it is simulated, and with the probed `B_sustained` it is measured. `--sustained` without `--sustained-receipt` is estimated. A roofline point takes the weaker kind of its two coordinates: a measured point's y is `2 W_model_atlas / C_atlas`, so its kind comes from `OI_pmu` and `mfu_atlas`.

Every bound-like value also carries a role: `bound` (no schedule exceeds it), `estimate` (a model of one schedule, never a bound: rows on estimated traffic, `T_sol_no_overlap`) or `reference` (an observed rate, a lower bound on the sustained bandwidth). Results write the kind and role beside every number: `summary.json` rows, receipts' metrics, trace phases and every roofline efficiency.

## Reporting a number

A number that leaves your terminal states every field below. `atlascc perf utilization --markdown` prints most of them, also from a saved metrics file, and the `-o` JSON is the receipt (input hashes, platform-file hashes, tool commit).

| State | Example |
| --- | --- |
| The metric's catalog name, never "utilization" alone | `window_utilization_model_atlas` of a trace window; `mxu1.utilization_model` |
| Value, kind and window | 0.0159 %, measured, over trace windows |
| Platform (`tl100` implies its AGFI) | `tl100` (`agfi-01801609946571cda`, chip 500 MHz, serial-TL 100 MHz) |
| Workload: model, phase, batch, length, graph, steps | TinyLlama-1.1B-Chat, deployed FP8 graph, prefill 32 tokens, batch 1 |
| Window and scope | trace windows of calls 0-639 (92,159,362,569 cycles); phase (prefill) |
| Busy and utilization, separately | `mxu1.busy` and `mxu1.utilization_model`; for DMA, name the roof |
| Peak, and for attainable the traffic, roof, scope and role | `P_mxu2` = 2,048 MAC/cycle (both MXUs); `compulsory_per_phase@sustained`, workload scope, bound |
| For intensity, the traffic | `OI_compulsory`, `OI_vmem_estimate`, `OI_unfused`, `OI_per_dispatch`, `OI_pmu`, `OI_program_executed` |
| Receipt | the `-o` JSON of the command, for example `tinyllama-trace.json` of `examples/perf/reproduce_results.sh` |

Avoid "utilization" for a busy fraction (`mxu1.busy`, `vpu.busy` and `atlas_enabled` are busy or enabled, not utilization) and "VPU utilization" for the graph's element ops (that is `vpu.model_ops_at_peak`). Never call an observed rate such as K64's a roof or a bound, never call an estimate a bound, and never call a link roof attainable: Atlas's DMA does not reach it. Give a DRAM bound with its roof (`sustained`, `link_framed`, `link_raw` or a platform); a bandwidth measured on another image does not apply to `tl100`. Never call a number built on `Q_vmem_estimate`, `Q_unfused`, attainable or a `batch_scaled` work file measured.

## Open items

- The on-chip roofline (VMEM bytes moved by the LSU against the LSU roof, as npu_model's `roofline.py` pairs them) is not drawn yet.
- What the PMU cannot measure (overlaps, per-region unit metrics, host link traffic, latencies above 1024 cycles, executed commands, host CPU counters) is listed in [MEASURING.md](MEASURING.md#what-the-pmu-cannot-measure) with the source that can.
- The MXU0 single-accumulator rate (50 %), the XLU's 65 busy cycles and the VPU per-opcode cycles other than VFP8UNPACK are read from the RTL and not yet seen on a TinyLlama or kernel run.
- Board clocks: record the measured core and serial-TL clocks. Seconds and the DRAM roof wait for them.
- Per-region PMU snapshots: the harness snapshots once per run, so per-layer unit metrics need a snapshot option in atlas-mlir's harness. Per-window cycles already come from region markers.
- Markers on every call would measure each host op directly. The TinyLlama host epilogues (`lm_head`) are estimated from 32-call windows.
- `Q_vmem_estimate` works at whole-tensor granularity and does not model row-tiled producer-consumer fusion or flash-style attention, so it is pessimistic for long sequences. `Q_compulsory` is the bound fusion approaches.

## Changes

The fix pass of December 2026 changed these definitions:

- `hfu` counts the host's MACs too, so `hfu - mfu = padding_loss` exactly; the device-only rate is `mxu.utilization_executed` (over `C_run`) and `hfu_atlas` (over `C_atlas`). The kernel metrics use `W_model_atlas` and refuse host MACs. npu_model cycles are `C_atlas`, never `C_run`.
- Bounds record scope, window, basis, condition and role; rows on estimated traffic are estimates, not ladder levels; `T_sol_no_overlap` is an estimate; `T_sol_per_dispatch` is new; a resident kernel keeps the LSU term; a window without work gives no bound; the consistency checks compare each measured utilization with its bounds.
- `Q_per_dispatch` carries its read/write split, direction-aware roofs refuse traffic without one, and the padded variant pads codes only. `traffic.partial_sums` is split out of `traffic.rereads`. `Q_vmem_estimate` writes created outputs and is capped at B times batch 1. A multi-phase window's compulsory traffic is `Q_compulsory_per_phase`.
- Evidence kinds are a closed set with roles beside them. Rooflines draw no on-chip roof, draw DRAM roofs as total-byte upper bounds, and place hollow points at their own bounds. The TL100 DRAM roof is the DMA probe's measured streams; the link roofs are upper bounds. `dma.latency_bound_ceiling` is replaced by `dma.concurrency_ceiling`. The DMA probe's cases D1 and D3 measured the unloaded round trip and the hub's per-line serialization; `program@fenced_dma` and `dma.concurrency_ceiling` use the round trip. The LSU and XLU utilizations are checked against busy times their interval over their busy time. The PMU's XLU identity uses 65 busy cycles and the VMEM identities count scalar loads and stores.

Every name now says what it counts and where it comes from (commit `7108d13` lists the old names); there are no aliases, PMU counters keep the RTL's names, and `mfu`, `hfu`, `attainable_utilization` and `roofline_efficiency` keep theirs. [Symbols](#symbols) and [METRICS.md](METRICS.md) list them all.
