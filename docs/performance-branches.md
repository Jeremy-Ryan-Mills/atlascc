# Using the TL100 performance integration

This atlascc checkout builds the compiler through the usual entry point. It starts at main commit `ac46752`, which includes atlascc PR #4. It pins matching Atlas and Merlin compiler revisions. The other submodule pins and the default deployment policy come from that baseline.

```sh
git clone --branch perf/tl100-aws-handoff https://github.com/Jeremy-Ryan-Mills/atlascc.git
cd atlascc
./setup.sh
source ./activate
scripts/tl100-optimized atlascc deploy /absolute/path/to/export -o /absolute/path/to/fresh-kit
```

Full TinyLlama needs its authenticated prefill, decode, checkpoint reference and staged platform input. For a precompiled FireSim payload with guest cycle timing, add `--cycles-only` to that command. It uses the staged TL100 memory map, clock and the standard exactness gate. Per-unit PMU collection requires the hardware image's three generated headers. The opt-in wrapper enables eight-output grouping, compact instruction residency, shared-KV attention, packed live rows, banked staging and forwarding of eligible full-row BF16 partial sums through a reduction chain. It sets the qualified CPU profile (`ATEN_CPU_CAPABILITY=default`, one OpenMP thread and one MKL thread) for its child process.

## Measured deployment preset

Across 22-layer TinyLlama prefill and one decode, the preset used 11,176 launches, 1,655,929,396 modeled device cycles, 2,257,666,048 device DMA bytes and 88,468 instruction-upload bytes. Relative to the qualified singleton baseline, launches fell 68.9%, device cycles fell 49.3% and device DMA fell 43.3%. Relative to the previous forwarded-reset preset, host reads fell 52.02% to 33,904,640 bytes and host writes fell 1.72% to 2,099,767,296 bytes. The ninth image costs an additional 18,268 IMEM upload bytes. All 90 original outputs matched the checkpoint and the one-byte mutation produced the same 90 hashes as the control. [Full-session receipt](https://github.com/ucb-bar/atlas-mlir/blob/deb32d4a80f1f65566c2972f35ef935fecbd1b23/docs/measurements/tl100-efficiency-forward-chain.json)

Use the preset for full TinyLlama measurements. The historical counted-region runtime, token-quantizer batching, displaced VMEM pointers and prototype output slicing have no demonstrated incremental full-session benefit on this deployment. They are outside the preset.

## Which code runs

* **Atlas TL100 efficiency** supplies the 66 commits rebased onto the compiler revision in PR #4. The deployment path retains the boolean tensor, host FMA and attention exponent fixes from main.
* **Atlas attention/MLP bottlenecks** is an ancestor of the Atlas base. Its stream scheduling and PACK work is already integrated.
* **Atlas quantized efficiency** supplies scheduling and transport mechanisms in the rebased backend. Previous single-image comparisons and individual migration decisions are recorded in `sources/atlas-mlir/docs/tl100-efficiency-design.md`. Its experimental quantizer routes have a separate capture stack.
* **Atlas TinyLlama-next, model-dispatch and model-traffic** form a single historical line. The active deployment uses grouped outputs, launch-local reuse and explicit intermediate forwarding. The older counted-loop and private producer/consumer ABI remains available in the pinned source worktrees.
* **Atlas and Merlin compilation followups** contributed invariant operand reuse planning. Compiled shared-weight attention images use Merlin's retained-byte accounting after Atlas checks the actual image's loads. Source normalization already eliminates common pure operations and identity reshape chains.
* **Merlin dispatch and traffic** form a single historical line. The aligned slice planner can be selected in the Atlas grouped K scheduler with `ATLAS_NATIVE_K_SEGMENTS=balanced`. It only selects equal-width slices if every continuation fits and the launch count is preserved. The measured wrapper selects `uniform-26`.
* **Merlin quantized efficiency** contributed a dense-order proof. Normalization now removes a same-typed transpose that only moves singleton axes. A real permutation of non-singleton coordinates stays in the IR.
* **Merlin MLSys full-model optimization** supplied the shared-RHS row-stacking method and its per-head coordinate check. Atlas proves a repeated quantized RHS before combining heads. Its source study, ELF runtime and published measurements target Gemmini.

## Additional ports from the traffic branches

* **Private BF16 intermediates.** Atlas traffic commit `27e4ad6` kept private intermediate values on the device. The deployment port carries the BF16 accumulator across consecutive synchronous K segments in two bounded DRAM frames. Packed decode outputs use the existing host conversion. Merlin checks the physical spans and intervening writes. On a chain with two equal-length programs, compact IMEM can reserve a distinct slot for each when the complete set fits and the actual launch order needs fewer uploads.
* **Repeated dense reads.** Merlin traffic commit `719dbbd04` proved when an affine read repeats an entire dense physical sequence. The post-refactor implementation accepts bounded xDSL affine maps per outer group. Atlas uses the proof for grouped-query attention when the exporter omits the unit repeat axis on the input. On a rank-four 16-head decode-shaped fixture, launches fell from four to two and device reads from 99,840 to 13,824 bytes. On an eight-head full-row fixture both policies used two launches and reads fell from 73,728 to 36,864 bytes. The fixtures passed paired original and mutation checks on Penguin. [Fixture evidence](https://github.com/ucb-bar/atlas-mlir/blob/deb32d4a80f1f65566c2972f35ef935fecbd1b23/docs/measurements/tl100-efficiency-repeated-dense-kv.json)

The traffic branches also contain work already in the atlascc compiler. The Atlas allocator incrementally adds interference edges (`dd65469`), and its mandatory scheduled pipeline reuses final stream verification (`d90fb0c`). Merlin normalization eliminates common values (`177c520dc`), collapses identity reshape pairs (`17b6f7c38`), and moves supported stored-weight transposes to parameter binding (`f9429636c`). These are existing implementations of those mechanisms. The compiler pipeline and normalization tests cover them independently of TinyLlama device timing.

## Additional host and workspace ports

Three donor mechanisms also apply to the code emitted by the authored deployment.

- **Quantization reuse.** Merlin common-subexpression detection (`177c520dc`) shares 132 host calls across projections. The private input-layout fold from Atlas `19467b7` now uses Merlin's affine read proof for repeated heads. The historical permutation rule only accepted one-to-one reads. The new check proves all eight copies are identical before sharing results. The private attention consumer reads four distinct KV matrices instead of a dense 32-head expansion. Full-session scalar encodings fall from 27,517,952 to 12,964,864.
- **Vocabulary projection.** Merlin donor `f9429636c` moved permutations into host contraction reads. The generated prefill and decode loops now index the original BF16 weight directly. This removes two 131,072,000-byte temporaries per session and preserves the reduction order.
- **Workspace placement.** The checked first-fit proposal from Merlin `4a77fcdb3` now uses the synchronous driver's call and release order. The 1,850 nonempty slots fit in 3,042,304 bytes, exactly the live-data lower bound. With host-phase scratch included, the final workspace is 5,204,992 bytes versus 150,557,504 before these ports.

The two full Penguin traces match the prior preset byte for byte, including all 11,176 launches in each case. The host-only Spike measurement covers a single KV pack. [Full-session and microbenchmark receipt](https://github.com/ucb-bar/atlas-mlir/blob/b1b51ee0f69828db98cdbbdbc2bcf7e88dd5c2b8/docs/measurements/tl100-efficiency-host-layout-reuse.json)

## Remaining donor candidates

- Across 396 TinyLlama accelerator regions, 198 have one M row and 198 have 32. A full M tile is 32 rows. The historical multi-M weight cache has no second row tile to reuse on this workload. All 308 single-matrix regions span multiple K segments, so keeping one immutable panel across adjacent output groups would require a new partial-accumulator schedule.
- The graph has 308 tensor-wise and 176 head-wise reference quantizers. The donor token-batching and exponent-page programs require a device quantizer ABI absent from this graph. The device SiLU, softmax and exact-float programs likewise require replacing qualified host regions and qualifying new numerical implementations.
- The remaining first-fit workspace slack for graph slots is zero at the existing call order. Reducing the 2,162,688-byte outlined-phase scratch would require a separate analysis inside host functions. The alternate target scheduler and displaced VMEM addressing already have image-level measurements in the Atlas design notes. Neither has an established incremental session cycle gain.

## Reproduce an older experiment

`scripts/perf-sources` lists all twelve repository, branch and commit triples. To get the full historical code and its tests for a named experiment, create a fresh directory. The command checks out both repositories when both supplied branches have that name.

```sh
scripts/perf-sources perf/model-traffic-reduction --checkout /tmp/atlas-traffic-study
scripts/perf-sources perf/quantized-model-efficiency --checkout /tmp/atlas-quantized-study
scripts/perf-sources mlsys27/full-model-optimization --checkout /tmp/merlin-model-study
```

Use the historical checkout's own dependency revisions and environment. The paired directory records the two requested tips. For example, the quantized Atlas donor's pyproject itself selects a November Merlin snapshot, so reproducing its original measurement requires that pinned dependency. The traffic and dispatch branches use their native-compile application drivers. The MLSys branch has its own Gemmini model-study instructions. None of these commands switch the submodules used by atlascc.

## Evidence

The pinned Penguin Rust model reports device cycles and DMA during Atlas launches. Host C runs on the local CPU in this development replay. Guest wall time, CPU cycles and hardware functional-unit counters require a separate measurement on the selected target. See `sources/atlas-mlir/docs/tl100-efficiency-handoff-nicolas.md` for the measured policies and scope.
