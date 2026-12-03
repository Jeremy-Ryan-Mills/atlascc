# Atlas performance methodology

This page defines how `atlascc perf` counts work, bytes and cycles and turns them into utilization. Each formula is implemented once, in `src/atlascc/perf/metrics.py` and `catalog.py`. [METRICS.md](METRICS.md) lists every metric, [PLATFORMS.md](PLATFORMS.md) every platform fact with its RTL source, and [MEASURING.md](MEASURING.md#sources) which source can supply which input and metric. Five rules hold everywhere.

1. Platform numbers come from the RTL and configuration the bitstream was built from ([RTL.md](RTL.md)). Each `rtl` fact is parsed from its source file when a platform is loaded, and `derived` facts with a check are computed from those values. The values written in `platforms/*.json` are cross-checks: a difference is an error.
2. Utilization is a ratio of cycles and does not depend on the clock. The clock only converts to seconds.
3. Every number carries its evidence kind ([Evidence kinds](#evidence-kinds)).
4. A metric with a missing input is `unavailable` and names the missing symbol. A run with a non-zero status, or a log with PMU lines that stops before `COMPLETE` (any source), gives no measured metric.
5. Inputs that cannot describe the same run make the affected metrics `inconsistent` and `utilization` exit with status 1 ([Consistency](#consistency)).

## Symbols

| Symbol | Meaning |
| --- | --- |
| `C` | Cycles of the window: the host `rdcycle` span around `merlin_deployment_run()` (run log) |
| `C_a` | Atlas-active cycles, `pmu.core.run_cycles`: the cycles Atlas execution is enabled (`execRun`) |
| `C_k` | One kernel's window: `C_a` when the deployment makes exactly one device call, or region markers around the call |
| `f` | Core clock in Hz (platform) |
| `W`, `W_k` | Model MACs of the window's workload, and of one kernel (FX graph count) |
| `W_pad` | `W` with each GEMM's M, K and N rounded up to the 32x32x32 MXU tile |
| `W_issued`, `W_issued.mxuN` | MACs the MXUs issued, in total and on MXU N (census of the compiled program) |
| `W.mxuN` | Model MACs executed on MXU N (census) |
| `W_host`, `W_device` | Model MACs of matmuls the host CPU runs, and the rest, `W - W_host` (census) |
| `W_pad_device` | `W_device` padded to the tile (census) |
| `V_1`, `V_2`, `V_r` | Element ops of the graph wherever they run: one-slot (unary and transcendental), binary, reductions |
| `V_device.{1,2,r}` | Element ops the device executed; 0 when the PMU counts no VPU command or the program issues none |
| `V_host` | Element ops the host ran, `V_1 + V_2 + V_r - V_device` |
| `V_issued.{1,2,r}` | Element ops issued to the VPU, 1,024 per instruction (compiled program) |
| `P`, `P_each` | Dense FP8 peak of both MXUs (2,048 MAC/cycle) and of one MXU (1,024) |
| `P_vpu`, `P_vpu2`, `P_vpu_red` | VPU peaks for one-slot, binary and reduction ops, in element ops per cycle |
| `Q.x`, `Q_k` | DRAM bytes under traffic model `x`; one kernel's traffic |
| `Q.device_padded` | `Q.device` with every operand and output padded to the 32x32 tile (census) |
| `Q_measured` | PMU `dma.read.bytes_completed + dma.write.bytes_completed` |
| `B_raw`, `B_read`, `B_write` | Serial-TL raw rate and protocol ceilings for a pure read or write stream, in bytes per core cycle |
| `link.ratio`, `link.msg`, `link.hdr` | Core cycles per link cycle (5); link cycles of a 32 B data message (30) and of a header-only request or acknowledgement (6) |
| `B_sus`, `B_vmem` | Sustained DMA bandwidth (a streaming probe with its receipt); the on-chip VMEM roof through the LSU |
| `T_lsu`, `T_xlu` | LSU issue-to-issue cycles per 1 KiB command (35; busy 34); cycles per transpose (66; busy 65) |
| `T_sol`, `T_vpu`, `T_dram`, `T_lsu` | Speed-of-light cycles of a window, and its VPU, DRAM and LSU terms |

Counts from a graph or compiled program are analytical. `C`, `C_a` and PMU counters are measured. RTL quantities are derived.

## From an FX graph to operational intensity

`atlascc perf intensity` works in five steps (`workload.analyze`, then `traffic.traffic`). A `.mlir` program goes through `mlir.analyze_mlir` and yields the same record.

1. Get a graph with shapes. The input is a `torch.export` program: a saved `.pt2`, or one exported from a module, a `pkg.mod:factory` or an `hf:` model. Every node carries its output shape and dtype, and `nn_module_stack` names the layer it belongs to. Deployed Atlas graphs keep their custom ops (`atlas::qlinear`, `qk_matmul`, `pv_matmul`, `quantize_act`).
2. Classify each node. Matmul-class nodes give MACs and padded MACs (see Work below). Element-wise ops and reductions give VPU ops. Views give nothing. Copies and gathers move bytes only. Create ops write their output and read nothing.
3. Size every tensor. The dtype policy (see Bytes) gives each tensor its bytes. Each node records how many bytes it reads from each source tensor, with views resolved back to that source, and a gather counted for the rows it returns.
4. Turn reads into traffic. The same per-node reads give `Q.ideal` (each stored tensor once, intermediates free), `Q.unfused` (every op reads and writes DRAM) and `Q.vmem` (layer-fused within the VMEM budget).
5. Divide. `OI_x = 2 W / Q_x`, with FLOP and bytes summed over the whole graph before dividing.

A worked case: one TinyLlama decode linear, 1 x 2048 x 2048 with FP8 weights. `W` is 4.19 M MACs, or 8.39 M FLOP. `Q.ideal` is 4.19 MB of weights plus 4 KB each of input and output. So `OI_ideal` is about 2 FLOP/B: one token touches every weight byte once. With 32 tokens the same weights serve 32 rows and the layer reaches about 60 FLOP/B, which is why TinyLlama decode sits at 1.89 FLOP/B and prefill at 56.7. `intensity --level layer` prints the per-layer table, and `intensity --op REGEX` treats one op as a standalone kernel.

## Work

`W` counts the matmul-class nodes of the FX graph that defines the workload (`workload.analyze`). Each adds `batch x M x K x N` from its logical, unpadded shapes. The classes are `mm`, `addmm`, `bmm`, `baddbmm`, `matmul`, `linear`, convolution, both products of `scaled_dot_product_attention` (QK^T and PV), the Atlas ops `qlinear`, `qconv2d`, `qk_matmul` and `pv_matmul`, and the rest of `workload.MATMUL`. One MAC is two FLOP.

- Attention counts dense, as the graph states it, with no credit for causal masking. A static KV cache counts at its declared length (64 slots in the TL100 TinyLlama deployment). Capture the graph at the context you report.
- Host matmuls count in `W`. They are model work and take time. The census reports them as `W_host`; the TinyLlama TL100 deployment runs the LM head on the host.
- `W` excludes tile padding, recomputation, and quantize, dequantize and scale arithmetic.
- `W_pad` rounds each GEMM up to the tile (`mxu.accum_rows x mxu.rows x mxu.cols`). `W / W_pad` is the padding efficiency.
- `W_issued` is the tile-padded MACs of the device nodes. The census checks it against the compiled program. Each tile program gives its MXU and matmuls per launch, and the launches the graph predicts must equal the launches the deployment records, call by call (`census.from_deployment`, `census.calls`). On TinyLlama all 35,904 launches match, all on MXU1. Without a compiled program every matmul is assumed to run on the MXUs. That census is `estimated`, and so is every metric built on it.

VPU work is one op per output element of an element-wise op and one per input element of a reduction. Conversions, copies, views, transposes and gathers count no ops; they only move bytes. Composite ops:

| Op | Reductions | Binary | Transcendental |
| --- | --- | --- | --- |
| softmax | 2 per element | 2 per element | 1 per element |
| layer norm, group norm | 2 per element | 3 per element, plus 1 per affine tensor | 1 per row (per sample and group) |
| attention (SDPA), per score | 2 | 3 (scale, softmax), plus 1 with a mask tensor; `is_causal` adds none | 1 |

The counts are checked against `torch.utils.flop_counter.FlopCounterMode` and closed forms (`tests/test_perf_workload.py`). An op-by-op count differs in two places: `is_causal` masks every score (one binary op per score that the table does not count), and RMSNorm's `+ eps` (one op per row) is not counted, as in the layer-norm rule.

## Bytes and traffic models

The dtype policy sets tensor sizes. `captured` keeps the graph's dtypes; it is the default for deployed Atlas graphs, whose codes are already uint8 or float8. `atlas`, the default for float graphs, stores matmul weights as E4M3 (1 B) and every other floating tensor as BF16 (2 B), the formats Atlas executes.

| Traffic | Definition | Kind |
| --- | --- | --- |
| `Q.ideal` | Every weight, buffer and graph input read once (a gather reads only the rows it returns); every output and state mutation written once. The minimum any schedule reaches with unbounded VMEM. | analytical |
| `Q.unfused` | Every compute or copy node reads its inputs from DRAM and writes its output to DRAM; views are free. Op by op, ignoring capacity. | estimated |
| `Q.vmem` | A layer-fused schedule within a VMEM budget (default the 768 KiB compiler window, `--budget`). Intermediates stay on chip while they fit; otherwise the one needed furthest in the future spills (Belady). Layer inputs and outputs cross DRAM once. A GEMM whose operands do not fit re-reads the cheaper one: B per resident block of A rows, or A per resident block of B columns. | estimated |
| `Q.issued` | Every DMA transfer of every launch of the compiled program, sized from its own registers (`compiled.py`). | analytical |
| `Q.device` | Each device call reads its inputs and writes its output once (census). | analytical |
| `Q_measured` | PMU read plus write bytes over the window. | measured |

The tool prints `theoretical` for `Q.ideal` and `Q.device`; both are analytical. `Q.unfused` ignores capacity, so `Q.vmem` can exceed it when a GEMM's operands do not fit. A multi-phase workload (SmolVLA's prefix, 10 denoise steps and action decode) adds traffic phase by phase and re-reads weights in every phase and step, which holds on Atlas because no phase's weights fit in VMEM.

`traffic.amplification = Q_measured / Q.device` is the product of three factors, reported separately:

| Factor | Formula | TinyLlama TL100 | Says |
| --- | --- | ---: | --- |
| `traffic.prediction` | `Q_measured / Q.issued` | 1.000 | the run executed the compiled program and nothing else |
| `traffic.rereads` | `Q.issued / Q.device_padded` | 1.939 | operands re-read: each 32-row A tile is reloaded for every output tile |
| `traffic.dma_padding` | `Q.device_padded / Q.device` | 1.025 | operands padded to the tile: an M = 1 decode row is moved as 32 rows |

On TinyLlama the 1.99 amplification is re-reads and padding, not cross-call reloads.

## Operational intensity

Operational intensity is model FLOP per DRAM byte under a named traffic model `x`, written `OI_x` or `intensity.x`. MAC per byte is half of it. Always name `x`.

| Metric | Formula | Describes |
| --- | --- | --- |
| `intensity.ideal` (`OI_ideal`) | `2 W / Q.ideal` | the workload |
| `intensity.vmem`, `intensity.unfused` | `2 W / Q.vmem`, `2 W / Q.unfused` | the workload on this VMEM, or op by op |
| `intensity.device` (`OI_device`) | `2 W_device / Q.device` | the placement |
| `intensity.measured` (`OI_measured`) | `2 W_device / Q_measured` | the implementation, from a run |
| `intensity.issued` | `2 W_issued / Q_measured` | operand reuse of the compiled schedule, padding included |
| `intensity.compiled` | `2 W_issued / Q.issued` | the compiled program, before any run |

The last four cover device work only. Atlas DMA moves only the operands of device calls, so host work and host memory traffic stay out of both terms. A 32x32x32 FP8 tile matmul that loads both 1 KiB operands from DRAM has `2 x 32,768 / 2,048 = 32` FLOP/B.

### Intensity of a whole program

`atlascc perf compiled --dispatches` gives FLOP and bytes per dispatch and the program totals (`compiled.py`). A dispatch is one device call or one host node. These rules hold.

1. Aggregate FLOP and bytes separately, then divide: `OI = sum(count x FLOP) / sum(count x bytes)`. Never average intensities. On TinyLlama, `OI_device` is 60.74 FLOP/B in prefill and 2.00 in decode. Their mean is 31.37, but the program's `OI_device` is `(62.38 + 1.95) GFLOP / (1.027 + 0.976) GB = 32.11` FLOP/B.
2. Data not yet seen counts toward the bytes, and what is "seen" depends on the memory model. With unbounded on-chip memory only the first touch counts (`Q.ideal`). When nothing persists between dispatches, every dispatch loads its own operands (`Q.device`, `Q.issued`), as on Atlas today. With the VMEM capacity it is `Q.vmem`. Always name the model.
3. Per-dispatch totals are multiplied by the dispatch count, and per-phase totals by the phase count. This assumes each repetition reloads its data. That holds for weights on Atlas, where nothing persists between dispatches and no phase's weights fit in VMEM. It does not hold automatically for small tensors shared between dispatches.
4. Only the final result is stored. Partial sums are free while they stay in the MXU accumulators within one dispatch. When K is split across launches, partial sums go through DRAM and count: TinyLlama's down projection runs K = 5,632 as chunks of 64, 63 and 49 tiles, which reads 11.5 MB of BF16 seeds and writes as much again.
5. Expected loads come from the tiling formula. For `C[M,N] = A[M,K] B[K,N]` with `m x n` output tiles and K streamed, `Q.expected = |A| ceil(N/n) + |B| ceil(M/m) + |C| + 2 (c - 1) |C|` for K in `c` chunks. A is loaded `ceil(N/n)` times and B `ceil(M/m)` times. The reload factor `Q.issued / Q.expected` shows where a schedule loses intensity. Keep the algorithmic minimum (`OI_ideal`) and the implementation's intensity as separate numbers.
6. Keep numerator and denominator consistent. Useful FLOP over actual bytes measures the implementation's efficiency. Issued FLOP over issued bytes is the hardware view.

On TinyLlama the weights load once (`ceil(M/32) = 1`) in both phases. Prefill's reload factor is 1.000 for every matmul. Decode's is 1.97 for the projections, all of it DMA padding: an M = 1 row is moved as 32 rows, so A is loaded 2,048 times where the formula expects 64. The decoded bytes of all 396 dispatches add up to the run's PMU read and write bytes exactly.

## The measurement window

For a Merlin deployment, `C` is the host `rdcycle` delta around `merlin_deployment_run()`, printed by the harness as `ATLAS STATUS <rc> CYCLES <C>` (atlas-mlir `deployment_link.py`; every line is in [MEASURING.md](MEASURING.md)).

- It includes every host region, Atlas dispatch, DMA and phase, the IMEM program load of every launch (267 words per launch on TinyLlama, each a fenced MMIO write) and the trace markers printed inside the run. It excludes the one-time load and bind (weights placed in DRAM, window cleared).
- The harness disables, clears and enables the PMU, reads `rdcycle`, runs `merlin_deployment_run()`, reads `rdcycle`, disables the PMU and takes one snapshot of all 228 counters. Each MMIO write is fenced. `0 <= imem.observation_cycles - C < 1024` is checked on every run (32 cycles on K32 and TinyLlama, 516 on K64).
- The host (Shuttle) and the Atlas tile share the 500 MHz system-bus clock, so `C` is in Atlas cycles.
- PMU `event` counters (`core.run_cycles`, MXU, VPU, XLU, LSU, MREG, VMEM banks) advance only while Atlas execution is enabled (`execRun`). `alwaysEvent` counters (all DMA and IMEM events, and `core.instructions_retired`) advance whenever the PMU is enabled.
- `--window-cycles` replaces `C` with a given window. The PMU counters still cover the whole run, so every PMU-based metric is then unavailable.

Three windows are used, and every metric names the one it divides by (the window column of [METRICS.md](METRICS.md)).

| Window | Cycles | Used by |
| --- | --- | --- |
| `C` | the host `rdcycle` span | `mfu`, `hfu`, busy fractions, bandwidths over the window |
| `C_a` | `pmu.core.run_cycles` | `atlas_active_mfu`, `core.dma_fence_stall`, device-scope bounds |
| `C_k` | `C_a` of a deployment with one device call, or the span between region markers around the call | `compute_utilization`, `streamed_kernel_utilization` |

`C_a` holds every Atlas launch and no host time; on TinyLlama it is 11.52 % of `C`, and 99.31 % of it is DMA fence stall. Kernel scope is refused when the compiled program shows more than one device call or is not given, since `C` then holds host work.

Region markers give the cycles of every 32 deployment calls, and `atlascc perf utilization --trace` maps each window to its calls and their exact MACs. The `PROGRAM_RETURNED` marker closes the last window; in a run cut off, that window stays open and is not reported. A window holding calls of two phases is reported on its own (`prefill+decode`). `all windows` sums the closed windows and equals `C` up to the marker printing (`BOUND` to `PROGRAM_RETURNED` is within 1,000 cycles of `C` on TinyLlama). The trace rate is `window_mfu_device_macs`, device MACs over `P` and the window: a window's cycles include its host calls and its MACs do not, so it is not an MFU of the device. A window's time cannot be split between its host and device calls. To estimate one window's host time, subtract the typical cost of its other calls and label the result estimated.

## Utilization definitions

All are against `P` = 2,048 MAC/cycle (both MXUs, dense FP8) unless the name says otherwise.

| # | Metric | Formula | Answers |
| --- | --- | --- | --- |
| 1 | `mfu` | `W / (P * C)` | How much of the peak the workload's own math used, every overhead included. The headline. |
| 1a | `atlas_active_mfu` | `W_device / (P * C_a)` | What the MXUs reached while Atlas ran, host time excluded. |
| 2 | `hfu` | `W_issued / (P * C)` | How busy the MXUs were with what they issued. `padding_waste = (W_issued - W + W_host) / (P * C)`. |
| 3 | `compute_utilization` | `W_k / (P * C_k)`, only when resident | The compute engine's efficiency with operands preloaded in VMEM. |
| 4 | `attainable_utilization` | `W / (P * T_sol)`, `T_sol = max(W_pad / P, T_vpu, T_lsu, T_dram(Q.ideal, B_sus))` | The best any schedule can do given padding, VPU work, the LSU and the sustained bandwidth: an upper bound. |
| 4a | `estimated_schedule_utilization` | the same with `Q.vmem` | What the modelled VMEM schedule would reach. Not a bound: a tiled schedule can beat `Q.vmem`. |
| 5 | `roofline_efficiency` | `mfu / attainable = T_sol / C` | How close the implementation is to what the platform allows. |
| 6 | MXU cycle accounting | useful `W.mxuN / P_each`, padding `(W_issued.mxuN - W.mxuN) / P_each`, overhead `compute_cycles - W_issued.mxuN / P_each`, not computing `C - compute_cycles` | Where one MXU's window went. The parts sum to `C`. |
| 7 | `streamed_kernel_utilization` | `W_k / (P * C_k)`, only when not resident | What a kernel reaches with its real memory traffic. |

A window is resident when it has no DMA command, no DMA beat and no IMEM load (`dma.commands = dma.beats_issued = imem.host_write_words = 0`). Inputs resident (no DMA read, writes allowed) is reported beside it. The `.one_mxu` variants divide `W.mxuN` by `P_each` and exist only when exactly one MXU is used.

### Speed of light

`T_sol` is the time of the slowest resource, every resource overlapped (`T_sol.max`, hardware overlap). `T_sol.serial` is the sum of the same terms, as today's fenced programs run them: `dma.fence_wait_cycles = dma.active_cycles` on every recorded run, so DMA and compute never overlap. Both are reported for every bound.

| Term | Workload scope | Device scope, `Q.device` | Device scope, `Q.issued` (compiled program) |
| --- | --- | --- | --- |
| MXU | `W_pad / P` | `W_pad_device / P` | the busier MXU's `W_issued.mxuN / P_each` |
| VPU | `T_vpu` of the graph | `T_vpu` of `V_device` | the issued ops, paired across unit groups (`compiled.VPU_OPS`) |
| LSU | DRAM reads by VLOAD and writes by VSTORE, 1 KiB per `T_lsu` | the same with `Q.device` | the program's VLOADs and VSTOREs at `T_lsu` each |
| XLU | not modelled | not modelled | the program's transposes at `T_xlu` |
| Scalar issue | not modelled | not modelled | one cycle per retired instruction |
| DRAM | `T_dram(Q.x)` | `T_dram(Q.device)` | `T_dram(Q.issued)` |
| Utilization | `W / (P * T_sol)` | `W_device / (P * T_sol)` | `W_device / (P * T_sol)` |
| Roofline efficiency | `T_sol / C` | `T_sol / C_a` | `T_sol / C_a` |

`T_vpu = V_1 / P_vpu + V_2 / P_vpu2 + V_r / P_vpu_red`, the time the graph's element ops take at VPU peak (`vpu.model_ops_at_peak` is `T_vpu / C`). The `attainable` block gives every bound per DRAM roof, keyed `traffic@roof` (for example `ideal@dram.link_protocol`, `issued@dram.link_protocol`), with its scope, the bounding resource, both `T_sol` values, a one-MXU value with `P_each` and the roofline efficiency over its window. In kernel scope both scopes divide by `C_k`. `compute_only` drops the DRAM and LSU terms; its `padding_bound` is the padding efficiency. It carries the MXU0 caveat: a same-accumulator matmul on MXU0 waits for the registered row-0 writeback (64 cycles), so one accumulator chain reaches 50 % of the MXU0 peak; MXU1 sustains its peak on one accumulator (read from the RTL, not yet measured).

`B_sus` is not measured on TL100, so there the headline attainable and roofline efficiency are unavailable. On `npu-model`, `B_sus` is the smaller of the read and write curve peaks.

`T_dram` follows the roof:

- On the serial link (`link` mode), each 32 B DMA transaction is a data message one way and a header-only request or acknowledgement the other: `T_in = link.ratio * (link.msg * n_r + link.hdr * n_w)` and `T_out = link.ratio * (link.msg * n_w + link.hdr * n_r)` core cycles, `n = bytes / 32`, and `T_dram = max(T_in, T_out)`. At TL100 clocks that is `5 * (30 n_r + 6 n_w)` and `5 * (30 n_w + 6 n_r)`. The DMA issues commands in order through one TileLink A port, so reads and writes overlap only at command tails: the two-direction model is optimistic for a mix.
- The raw link (`duplex`) charges payload only, `max(Q_read, Q_write) / B_raw`.
- On npu_model's shared DRAM `T_dram = Q_read / B_read + Q_write / B_write`. A combined rate divides the total bytes.

Observed rates are reference rates, not roofs. K64's DMA rate (0.0867 B/cycle) is a lower bound on the sustained bandwidth: TinyLlama moved 0.1084 B/cycle while DMA was outstanding, 25 % faster. The `reference_rates` block shows each, with the utilization the traffic would reach at that rate, labelled `not a bound`. It is in no bound, no ladder and no ridge.

Rules that follow:

- Never divide two MXUs' work by one MXU's peak. Divide one MXU's work by `P_each` and the pair's by `P`. Code that uses one MXU is capped at 50 % MFU; the TL100 TinyLlama tiles are all `VMATMUL*_MXU1`.
- `compute_cycles` is longer than MAC time. The RTL's `computeBusy` covers issue, fill and drain. An isolated matmul keeps MXU0 busy 94 cycles (32 + the 62-cycle systolic pipeline) and MXU1 34 (32 + 2), hence the `overhead` part of definition 6. `data_cycles` (push or pop) overlaps compute and is reported, never subtracted.
- A phase or kernel uses its own window's `C` and `W`. Never pair one window's work with another's cycles; the consistency checks refuse it.
- Name the scope with `utilization --scope application|phase|kernel`. The JSON records `scope` as `application`, `phase`, `kernel resident` or `kernel streamed`, and an `intensity --op|--layer -o` work file selects `kernel` by default. `compute_utilization` and `streamed_kernel_utilization` exist only in kernel scope.

## Consistency

`evaluate` checks that the work, the census, the compiled program and the run belong together. A failing check lists the run in `problems`, marks every metric it touches `inconsistent` (the value is kept for diagnosis), and makes `utilization` exit with status 1.

| Check | Holds when | Touches |
| --- | --- | --- |
| PMU identities (`pmu.identities`, 27 on TL100) | bytes = 32 x transactions; histogram sums; issued = completed (window edge); response-wait beat cycles = summed latencies (Little's law as an identity); fence wait <= DMA active; event counters <= `core.run_cycles`; VLOAD and VSTORE lines = 32 x commands, rows = lines, active = 34 x commands; VMEM writes = DMA reads + VSTORE lines; VMEM reads = DMA writes + VLOAD lines; VMEM contention = DMA VMEM stalls; MREG contention = 0; `imem.load_overlap_cycles` = its duplicate; `data_cycles <= 32 x commands`; `compute_cycles <= L x commands` | the unit's PMU metrics |
| PMU span | `0 <= imem.observation_cycles - C < 1024` | metrics that combine PMU counters with `C` |
| Census against the PMU, per MXU | with `n = W_issued.mxuN / 32,768`: `n <= mxuN.commands` and `32 n <= mxuN.compute_cycles <= L n` (L = 94 on MXU0, 34 on MXU1); equality with `L n` holds for isolated matmuls and is reported | metrics that combine work-side inputs (W, V, Q, census) with run-side ones (C, C_a, C_k, PMU) |
| Compiled program against the run (`--binary`) | the 28 predicted counts exact; `compute_cycles` and `data_cycles` exact for commands that do not overlap, and inside the range overlap allows otherwise (a note) | as above |
| Ratios | every bounded ratio (a utilization, busy or share) at most 1 | that metric |
| Bounds | no bound slower than the window it caps, except a DRAM bound on a resident window | `roofline_efficiency` |

TinyLlama's work with K32's receipt fails the census check (1,903,616 matmuls cannot run in 34 compute cycles) and the ratio check (MFU 5,012 %). The TinyLlama run with its own work and program passes all 67 checks.

## Busy against utilization

Busy is the fraction of the window a unit's busy signal is high, from the PMU. Utilization is the unit's work over what it could do at peak in the same window. A unit can be busy without doing useful work: an MXU during fill, drain and padded tiles, the DMA engine while it waits for responses. `useful_per_busy` is useful utilization over busy and `issued_per_busy` issued utilization over busy (formerly one "efficiency while busy" column).

| Unit | Busy | Issued utilization | Useful utilization |
| --- | --- | --- | --- |
| `mxu0`, `mxu1` | `pmu.mxuN.compute_cycles / C` (`data_busy`, `push_pop_pressure` beside it) | `W_issued.mxuN / (P_each * C)` | `W.mxuN / (P_each * C)` |
| both MXUs | mean of the two | HFU (definition 2) | `(W - W_host) / (P * C)` |
| `vpu` | `pmu.vpu.active_cycles / C`, the OR of the two slots | `(V_issued.1 / P_vpu + V_issued.2 / P_vpu2 + V_issued.r / P_vpu_red) / C` | the same with `V_device` |
| `xlu` | `pmu.xlu.active_cycles / C` | `xlu.commands * T_xlu / C` | none |
| `lsu.vload`, `lsu.vstore` | active cycles over `C` (34 per command: occupancy) | commands x `T_lsu` / `C` (35 per command: throughput) | none |
| `vmem ports` | none | `sum (read + write) / (6 * C)` | none |
| `dma (any channel)` | `pmu.dma.active_cycles / C` | `max(T_in, T_out) / C` of the measured transactions (`dma.link_occupancy`) | none |
| `core` | `atlas_enabled = C_a / C` | `pmu.core.instructions_retired / C` | none |

The DMA engine has one busy counter for all channels and directions, so it is one row; per-direction bytes, `dma.write.inflight_share` (writes' share of the summed latencies) and `dma.request_backpressure_share` stand beside it. The core row replaces IPC with stall attribution: `core.dma_fence_stall = fence_wait / C_a`, `core.executing = (C_a - fence_wait) / C` and `core.other_stall = (C_a - fence_wait - retired) / C_a`. A one-slot VPU stream that never pairs reads at most 50 % useful per busy, because busy is the OR of the slots. VMEM and MREG contention are error flags (`vmem.unexplained_contention`, `mreg.conflict_cycles`), and `max_bank_share` is shown only when banks contend. `imem.not_halted_fraction` is the share of the PMU span the core is not halted, not fetch demand.

On the TL100 TinyLlama run MXU1 is 0.0201 % busy, 0.0190 % issued and 0.0098 % useful: 48.5 % useful per busy and 94.1 % issued per busy [measured]. Atlas is enabled for 11.52 % of `C` and waits on a DMA fence for 99.31 % of that, so it executes for 0.0791 % of `C`. DMA occupies 5.72 % of the inbound link direction and 50.0 % per DMA-active cycle; the memory path refuses a ready request in 83.2 % of DMA-active cycles. The deck's MLP tile was 79.2 % busy and 45.6 % useful on MXU0, so 57.6 % useful per busy [measured on the U250 image, [LEGACY.md](LEGACY.md)]. VPU utilization counts device work only. `vpu.model_ops_at_peak` says nothing about the device, and `vpu.host_op_share` is the part of the graph's element ops the host ran. The TinyLlama tiles issue no VPU instruction and the PMU agrees (`vpu.commands` = 0), so its VPU utilization is 0 and its host share 100 %.

## The ladder of levels

Levels 1, 2, 4 and 6 are bounds and need no run. Levels 3, 5 and 7 are measured. Each bound caps the measured level after it in the same scope.

| Level | Name | Computed as | Window |
| --- | --- | --- | --- |
| 1 | peak | 100 % | none |
| 2 | compute-only attainable | `compute_only` | none |
| 3 | compute utilization | definition 3 | `C_k`, operands preloaded in VMEM |
| 4 | kernel attainable at a DRAM roof | the bounds with the kernel's `W_k` and `Q_k` | none |
| 5 | streamed kernel utilization | definition 7 | `C_k`, operands streamed from DRAM |
| 6 | application attainable | workload-scope bounds; device-scope bounds | none |
| 7 | application MFU; Atlas-active MFU | definitions 1 and 1a | `C`; `C_a` |

Every level is given against both MXUs and against one, because a kernel on one MXU cannot pass 50 % of `P`, and every bound with `T_sol.serial` beside `T_sol.max`. `atlascc perf intensity` with `--op` or `--layer` extracts one op or layer and prints levels 1 to 5. `Q_k` is the kernel's ideal traffic, what it reads and writes once each. With `--deployment` it adds the compiled traffic. That is `Q.issued` when the program issues exactly this kernel's padded MACs, and otherwise the program's bytes per issued 32x32x32 matmul and per output tile applied to this kernel's tiles (traffic `pattern`, estimated). For SigLIP layer 0 q_proj in the SmolVLA prefix (node `qlinear_1`, 1024 x 768 x 768, 1,376,264 B read, 1,572,864 B written), level 4 is:

| Level 4 at | One MXU | Both MXUs |
| --- | ---: | ---: |
| serial-TL raw link, 0.8 B/cycle (analytical) | 30.00 % | 15.00 % |
| serial-TL protocol, link model (analytical) | 6.81 % | 3.40 % |
| protocol, today's compiled traffic of 2 KiB per matmul and per output tile (estimated) | 0.33 % | 0.17 % |
| at the K64 reference rate, 0.0867 B/cycle (not a bound) | 1.73 % | 0.87 % |

In the deck's numbers for the same projection, 38.6 % resident is level 3, 22.6 % (npu_model) and 8.5 % (FireSim) streamed are level 5, and the 8.8 % DRAM bound is level 4.

## Peaks and roofs

```
P         = mxu.count x accum_rows x rows x cols / tile_cycles = 2 x 32 x 32 x 32 / 32 = 2,048 MAC/cycle
          = 4,096 FLOP/cycle = 2.048 TFLOP/s at 500 MHz (FP8; Atlas has no BF16 matmul mode)
P_vpu     = 2 slots x 1,024 elements / 65 cycles = 31.5 op/cycle   (single ops paired across unit groups)
P_vpu2    = 1,024 / 65 = 15.75 op/cycle                           (a double op holds both slots)
P_vpu_red = 1,024 / 33 = 31.0 op/cycle                            (the fastest reduction: a row max or min)
B_vmem    = 2 x 1,024 B / 35 cycles = 58.5 B/cycle                (VLOAD and VSTORE run concurrently)
```

An MXU issues one 32x32x32 matmul every 32 cycles, back to back. A VPU slot is held 64 cycles for the operand rows (1,024 BF16 elements over 16 lanes) plus the lane-box latency. Every arithmetic lane box has one stage (`vpu.unit_latency`, `vpu.exp_latency`, `vpu.sincos_latency`), so mul, exp and sin/cos take 65 cycles like add. Per opcode (`compiled.VPU_OPS`):

| Ops | Slots | Cycles | MREG rows read / written |
| --- | --- | ---: | --- |
| add, sub, mul, pairwise max and min | both | 65 | 128 / 64 |
| row sum | both | 38 | 64 / 64 |
| row max and min | both | 33 | 64 / 64 |
| reciprocal, sqrt, log2, tanh, relu, move, exp, sin, cos, square, cube, FP8 pack | one | 65 | 64 / 64 (pack 64 / 32) |
| FP8 unpack (two beats per row) | one | 66 | 32 / 64 |
| column sum, max and min (the pair read twice) | one | 129 | 128 / 64 |
| immediates (all, row; column, one) | one | 64; 32 | 0 / 64; 0 / 32 |

Two single ops share the two slots unless they are the same op or both use one of the seven shared-logic groups (`vpu.shared_unit_groups`: exp, sin/cos, square/cube, column max with pairwise max, column min with pairwise min, immediates, add/sub/sum). A stream of one op runs at 15.75 op/cycle, half of `P_vpu`. `P_vpu_red` uses the fastest reduction so that `T_vpu` stays a lower bound and per-busy ratios stay at most 1; the compiled program's VPU term uses the per-opcode cycles instead. The other RTL facts (VMEM 1.5 MiB in 6 banks, DMA 32 B beats and 64 in flight, the XLU's 66 cycles per transpose, LSU busy 34 of every 35 cycles, MXU pipelines of 62 and 2 cycles) are in [PLATFORMS.md](PLATFORMS.md). TL100 has no memory port on the chip. Every DMA beat crosses the 32-bit serial TileLink, which sets the DRAM roofs.

```
B_raw            = 4 B per link cycle x 100 MHz / 500 MHz                       = 0.8 B/cycle per direction
header           = 3 flits per beat x (1 id + 1 data phit)                      = 6 link cycles
32 B message     = (1 header + 4 data beats of 8 B) x 6                         = 30 link cycles
B_read = B_write = 32 B / (5 core cycles per link cycle x 30)                   = 0.213 B/cycle
balanced mix     = 64 B / (5 x (30 + 6)) per direction pair                     = 0.356 B/cycle in total
```

The flits per beat (3) come from the A-channel header width in `TLSerdes.scala` (64-bit address, 8-bit size and source: 88 bits), the phits per flit (2) from the channel id `Serdes.scala` puts before every flit; `platforms --verify` checks both. Host (Shuttle, Saturn) traffic crosses the same link and no counter sees it, so the per-direction link metrics are Atlas DMA's share only (`dma.link_in.atlas_occupancy`, `dma.link_out.atlas_occupancy`, `dma.{read,write}.atlas_link_share`, `dma.{read,write}.payload_vs_stream_ceiling`).

DMA streams sit lower, because outstanding requests pass the broadcast hub (4 trackers) and the round trip is about 2,100 cycles. K64 observed 0.087 B/cycle (`dma.bytes / dma.outstanding_cycles` = 6,144 / 70,845) with 5.1 beats in flight: a reference rate. Little's law gives the same number from the PMU's in-flight integral and latencies because `dma.response_wait_beat_cycles` equals the summed latencies exactly; that equality is a window-edge check, not a metric. `dma.latency_bound_ceiling = N_inflight x 32 B / mean latency` is the rate the RTL in-flight limit allows (1.33 B/cycle on TinyLlama). `B_sus` needs a streaming probe ([examples/perf/dma-probe](../../examples/perf/dma-probe/README.md)). A roof's ridge point is `4,096 FLOP/cycle / B`. On TL100 it is 5,120 FLOP/B at the raw link, 19,200 at the protocol ceiling and 70 for the VMEM roof, which matters for resident kernels. Every TinyLlama and SmolVLA phase sits left of both DRAM ridges (the densest, SmolVLA's prefix, at 993 FLOP/B), so on TL100 they are DRAM-bound whatever the compute schedule. `roofline.ceilings(platform, work, runs)` returns every compute ceiling, memory roof, reference rate and ridge as data.

| Platform | What it is | Clocks | DRAM roofs | Gives |
| --- | --- | --- | --- | --- |
| `tl100` | FireSim F2 image `agfi-01801609946571cda` (`FireSimTetheredPenguin26TL100Config`): Penguin26 as taped out, tethered to an emulated bring-up FPGA, 228-counter tile PMU | chip 500 MHz, serial-TL and bring-up side 100 MHz | raw 0.8, protocol 0.213 B/cycle (derived); K64's 0.087 is a reference rate | every metric |
| `npu-model` | npu_model `b97b2f5` cycle model, `DefaultHardwareConfig`, DRAM curve backend, per-unit busy cycles | 500 MHz implied by the curve | 1.363 read, 1.477 write B/cycle, shared (untethered VCS EE290SimConfig, no serial link) | simulated metrics |
| `board` | the silicon on its bring-up board; 32-bit Atlas `cycle` and `instret` CSRs, no PMU | unconfirmed (500 MHz design or 100 MHz bench default; link 200 MHz per a design comment) | none until the clocks are confirmed | MFU and HFU only |

The FireSim image's RTL differs from the taped-out RTL only in instrumentation, so compute timing measured on `tl100` carries over to the silicon. The DRAM path does not, because its clock differs. On the board the 32-bit cycle CSR wraps every 8.6 s at 500 MHz, and compute utilization is unavailable because no PMU can show the window was DMA-free.

## Batch

A batch is B independent samples that share weights. Work, activations, inputs and outputs scale with B, and weights do not. Report the batch with every number and use the window of the whole batch (per-sample `C / B`).

- Export at batch B when you can (`hf:` targets, or a factory with a `batch` argument, take `--batch B`). Otherwise `--scale-batch B` derives it from the batch-1 graph (`models.scale_batch`). GEMMs with a weight grow in M, the others in their batch dimension, and padding, traffic, intensity and census are recomputed. Tensors built without a graph input stay at batch 1 (position ids, causal masks, rotary tables, work inside higher-order ops). The result carries `batch_scaled: true`.
- Against real batch-B TinyLlama exports, derived prefill MACs, padded MACs and `Q.ideal` are exact. transformers builds the causal mask per sample, so each extra sample is low by (2S² + 2S + 1) binary and S reduction ops and by under 0.02 % in `Q.unfused` and `Q.vmem`. In decode the rotary angles are per sample, so each extra sample is low by 32 MACs (one padded tile), 128 transcendental and 128 binary ops, 11,528 B of `Q.unfused` and 5,888 B of `Q.vmem`. Use `--batch` when VPU or byte counts must be exact.
- Batch moves points right on the roofline, but the KV cache grows with B. TinyLlama decode `OI_ideal` at B = 1, 4, 16 and 64 is 2.0, 8.0, 31.7 and 122 FLOP/B at context 32, and 2.07, 8.0, 28.3 and 77.8 at context 512. Batch also fills the 32-row MXU tile. Padding efficiency is 3.1 % at B = 1 and, at B = 64, 85 % at context 32 and 41.5 % at context 512, because attention against the cache stays a one-row GEMM per sample.

## Evidence kinds

| Kind | Comes from |
| --- | --- |
| measured | a run's `C` and PMU counters (FireSim, or the board's cycle counter); a bandwidth with its probe's receipt |
| simulated | cycles from an npu_model run |
| model-param | an npu_model parameter (its DRAM curve) |
| analytical | exact counts of a graph or compiled program, `Q.ideal`, `Q.device`, RTL-derived peaks and roofs |
| estimated | a schedule model (`Q.unfused`, `Q.vmem`, kernel `pattern` traffic), an assumed placement, a census the compiled program contradicts, a bandwidth given without a receipt |

Each input carries an evidence label (`measured`, `simulated`, `counted`, `theoretical`, `derived`, `model-param` or `estimated`). A number's kind is the weakest among its inputs, ranked estimated < model-param < simulated < measured; exact inputs (counted, theoretical, derived) do not weaken it, and a number with only exact inputs is analytical. A measured `C` over an analytical `W` is measured, a simulated census over a FireSim `C` is simulated, and anything built on `Q.vmem` is estimated. A bound carries its roof's evidence: on npu_model's DRAM curve it is `model-param`, and with a probed `B_sus` it is `measured`. `--sustained` without `--sustained-receipt` is estimated. A roofline point takes the weaker kind of its two coordinates, a trace point included. Numbers from a `batch_scaled` work file are derived from batch 1 and are never measurements.

## Reporting a number

A number that leaves your terminal states every field below. `atlascc perf utilization --markdown` prints most of them, also from a saved metrics file, and the `-o` JSON is the receipt (input hashes, platform-file hashes, tool commit).

| State | Example |
| --- | --- |
| The metric's catalog name, never "utilization" alone | `window_mfu_device_macs` of a trace window; `mxu1.useful_utilization` |
| Value, kind and window | 0.0159 %, measured cycles x analytical MACs, over trace windows |
| Platform (`tl100` implies its AGFI) | `tl100` (`agfi-01801609946571cda`, chip 500 MHz, serial-TL 100 MHz) |
| Workload: model, phase, batch, length, graph, steps | TinyLlama-1.1B-Chat, deployed FP8 graph, prefill 32 tokens, batch 1 |
| Window and scope | trace windows of calls 0-639 (92,159,362,569 cycles); phase (prefill) |
| Busy and utilization, separately | MXU0 79.2 % busy, 45.6 % useful; for DMA, name the roof |
| Peak, and for attainable the traffic, roof and scope | `P` = 2,048 MAC/cycle (both MXUs); `ideal@dram.link_protocol`, workload scope |
| For intensity, the traffic | `OI_ideal`, `OI_vmem`, `OI_unfused`, `OI_device`, `OI_measured`, `intensity.compiled` |
| Receipt | `docs/perf/results/tinyllama-trace.json` |

Avoid "utilization" for a busy fraction (`mxu1.compute_busy`, `vpu.active` and `atlas_enabled` are busy or enabled, not utilization) and "VPU utilization" for the graph's element ops (that is `vpu.model_ops_at_peak`). Never call an observed rate such as K64's a roof or a bound. "Useful MXU" for both MXUs' work over 1,024 MAC/cycle has no meaning here ([LEGACY.md](LEGACY.md)). Give a DRAM bound with its roof's source (`dram.link_read_bytes_per_cycle`, a probe or a platform); a bandwidth measured on another image does not apply to `tl100`. Never call a number built on `Q.vmem`, `Q.unfused`, attainable or a `batch_scaled` work file measured.

## Open items

- `B_sus` on TL100: run the DMA probe and record it in `platforms/tl100.json` as a measurement with quantity `dram.sustained_bytes_per_cycle` and its receipt. It then becomes the headline attainable roof.
- What the PMU cannot measure (overlaps, per-region unit metrics, host link traffic, latencies above 1024 cycles, executed commands, host CPU counters) is listed in [MEASURING.md](MEASURING.md#what-the-pmu-cannot-measure) with the source that can.
- The MXU0 single-accumulator rate (50 %), the XLU's 65 busy cycles and the VPU per-opcode cycles other than VFP8UNPACK are read from the RTL and not yet seen on a run.
- Board clocks: record the measured core and serial-TL clocks. Seconds and the DRAM roof wait for them.
- Per-region PMU snapshots: the harness snapshots once per run, so per-layer unit metrics need a snapshot option in atlas-mlir's harness. Per-window cycles already come from region markers.
- Markers on every call would measure each host op directly. The TinyLlama host epilogue (`lm_head`) is estimated at 52 % of `C` from 32-call windows.
- `Q.vmem` works at whole-tensor granularity and does not model row-tiled producer-consumer fusion or flash-style attention, so it is pessimistic for long sequences. `Q.ideal` is the bound fusion approaches.

## Changes

The metric reviews of 2 December 2026 changed these names and definitions. METRICS.md lists every old name with its replacement.

- `atlas_active_fraction` is `atlas_enabled` (the fraction Atlas is enabled, not busy). New: `atlas_active_mfu`, `atlas_active_hfu`, `core.dma_fence_stall`, `core.executing`, `core.other_stall`, `mxuN.compute_busy_active`.
- `mxuN.efficiency_while_busy`, `mxu.efficiency_while_busy` and `vpu.efficiency_while_active` are `*.useful_per_busy`; `mxuN.busy_efficiency` is `mxuN.issued_per_busy`. New: `mxu.issued_per_busy`, `vpu.issued_per_busy`, `mxuN.push_pop_pressure`.
- `dma.{read,write}.link_utilization_raw` is `dma.{read,write}.atlas_link_share`; `dma.{read,write}.link_utilization` is `dma.{read,write}.payload_vs_stream_ceiling`; `dma.{read,write}.efficiency_while_active` is replaced by `dma.link_occupancy_per_busy` (one DMA row) and `dma.write.inflight_share`. New: `dma.link_occupancy`, `dma.link_in.atlas_occupancy`, `dma.link_out.atlas_occupancy`, `dma.request_backpressure_share`, `dma.latency_bound_ceiling`, `dma.{read,write}.latency_share_1024_plus`. `dma.{read,write}.latency_p50` and `p99` are unavailable when saturated.
- `dma.littles_law_bandwidth` is removed: it equals `dma.bandwidth_outstanding` by an identity, now a readout check.
- `vmem.bank_imbalance` and `mreg.bank_imbalance` are `vmem.max_bank_share` and `mreg.max_bank_share`, shown only with contention; `mreg.conflict_rate` is the error flag `mreg.conflict_cycles`. New: `vmem.banks_used`, `mreg.banks_used`, `vmem.port_utilization`, `vmem.unexplained_contention`, `lsu.vload_utilization`, `lsu.vstore_utilization`, `xlu.utilization`, `imem.host_busy`, `imem.words_per_launch`.
- `mxu.compute_balance` is removed in favour of `mxu.issued_balance`. `imem.fetch_fraction` is `imem.not_halted_fraction`.
- `attainable_utilization` uses `Q.ideal`; the `Q.vmem` variant is `estimated_schedule_utilization`. `T_sol` adds LSU, XLU and scalar-issue terms and is given as `T_sol.max` and `T_sol.serial`. Bounds have a workload or device scope. The serial-link roof charges requests and acknowledgements. The K64 rate is a reference rate. `P_vpu_red` is the row max/min rate (33 cycles), not the row sum (38).
- `compute_utilization` and `streamed_kernel_utilization` divide by `C_k` and exist only in kernel scope; resident needs no DMA command, beat or IMEM load. Their `.one_mxu` variants divide `W.mxuN` and need exactly one MXU.
- `traffic.amplification` is split into `traffic.prediction`, `traffic.rereads` and `traffic.dma_padding`.
- The trace rate `mfu_device` is `window_mfu_device_macs`. The measured roofline point divides device FLOP by `C_a`.
- Kinds rank estimated < model-param < simulated < measured. Inconsistent inputs are refused.
