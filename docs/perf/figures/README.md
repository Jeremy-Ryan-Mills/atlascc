# Atlas performance figures

Seven figures for slides and papers. They are committed; the result files they are drawn from are not:
`examples/perf/reproduce_results.sh` writes those into [../results/](../results/README.md), then
`python examples/perf/make_figures.py docs/perf/figures` redraws this folder, the same on every run. Each figure comes
as a slide PNG (10 x 5.6 in) and a paper PNG (3.5 in wide). [figures.json](figures.json) holds every plotted number
with its kind and role, and a receipt with the sha256 of every file read; the numbers are there, not here. The
definitions are in [METHODOLOGY.md](../METHODOLOGY.md).

Marks: hollow is a bound, filled is a measurement, hatched is an estimate, dashed grey is at a reference rate (not a
bound). On the rooflines, x is FLOP per DRAM byte (read plus write), each DRAM roof is an upper bound on that basis,
and a hollow point sits at its own bound from `metrics.attainable` (padding, VPU, LSU and the read/write mix
included). No on-chip roof is drawn on a DRAM axis.

## 1. Every model phase sits left of the DRAM ridge

![roofline](01-roofline-slide.png)

The five workloads at compulsory traffic under the TL100 roof, the DMA probe's measured streams, and the measured
TinyLlama run: its Atlas FLOP per Atlas-active cycle at its measured DMA intensity.

## 2. From peak to achieved: TinyLlama on TL100

![ladder](02-ladder-slide.png)

Peak, the compute-only bound (tile padding), the DRAM bound at compulsory traffic under the measured roof, then the
measured `hfu` and `mfu` over the whole window `C_run`. Each step names what it loses, from the run's own metrics.

## 3. Batching raises intensity, but not past the ridge

![batch](03-batch-slide.png)

TinyLlama decode at 512 context and SmolVLA inference at batch 1, 4, 16 and 64, at compulsory traffic under the
measured roof. Batches above 1 are derived from the batch-1 graphs, so those points are estimates.

## 4. Same models, different memory systems

![memory](04-memory-slide.png)

The same graphs' bounds at compulsory traffic on TL100 (the measured DMA roof) and on npu_model's DRAM curve, a model
parameter of an untethered chip (simulated).

## 5. Where TinyLlama's time goes on TL100

![time](05-time-slide.png)

The window split into Atlas enabled and host time (measured), and the host time into the two LM-head epilogues and
other host work (estimated from the 32-call trace windows).

## 6. One layer: resident against streamed

![layer](06-layer-slide.png)

The first SigLIP vision q_proj as a standalone kernel on one MXU: resident in VMEM (the LSU loading each operand
once), streamed at compulsory traffic under the measured roof, streamed with the compiler's traffic (an estimate from
the TinyLlama run's DMA per tile), and at the K64 reference rate (not a bound).

## 7. Every roof and traffic model on one roofline

![roofline-full](07-roofline-full-slide.png)

Both MXUs and one MXU; the measured DMA roof; the serial-link roofs (raw, and framed at a balanced mix), drawn as upper
bounds Atlas's in-order DMA cannot reach; npu_model's DRAM roof as another platform; each with its ridge. Each workload
appears at every traffic model it has: compulsory (circle), VMEM estimate (square), the compiled program (diamond) and
the measured run (filled). Dotted lines are observed rates (K64, the TinyLlama run), not bounds. The paper size leaves
out the npu_model roof and the reference rates.
