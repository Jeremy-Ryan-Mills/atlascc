# Atlas performance figures

Seven figures for slides and papers, drawn from the committed results in [../results/](../results/).
`python examples/perf/make_figures.py docs/perf/figures` regenerates this folder; the output is the same on every
run. Each figure comes as a slide PNG (10 x 5.6 in) and a paper PNG (3.5 in wide). Hollow marks are analytical
bounds, filled marks are measured, hatched marks are estimated and dashed grey marks are at a reference rate, which
is not a bound. Every plotted number, its kind and the files it was read from are in [figures.json](figures.json);
the definitions are in [METHODOLOGY.md](../METHODOLOGY.md).

## 1. Every model phase is bound by the serial link

![roofline](01-roofline-slide.png)

At ideal DRAM traffic the five workloads sit between 1.89 FLOP/B (TinyLlama decode) and 993 FLOP/B (SmolVLA prefix),
far left of the 19,200 FLOP/B ridge, so the serial link bounds all of them. The filled point is the measured
TinyLlama run: its device FLOP per Atlas-active cycle, 0.869 GFLOP/s at its measured DMA intensity of 16.1 FLOP/B,
2 times below the roof.

## 2. From peak to achieved: TinyLlama on TL100

![ladder](02-ladder-slide.png)

Tile padding caps TinyLlama at 48.5 % of the peak and the serial link at 0.153 % for the whole workload at ideal
traffic (analytical bounds). The deployment reaches an HFU of 0.00948 % and an MFU of 0.00491 %, measured over the
whole window C.

## 3. Batching raises intensity, but not past the ridge

![batch](03-batch-slide.png)

From B = 1 to 64, TinyLlama decode at 512 context moves from 2.07 to 77.8 FLOP/B and SmolVLA inference from 279 to
7,580 FLOP/B, still left of the ridge. All points are analytical at ideal traffic; batches above 1 are derived from
the batch-1 graphs.

## 4. Same models, different memory systems

![memory](04-memory-slide.png)

The same graphs reach about 6.4 times more of the peak on npu_model's DRAM curve than behind the TL100 serial link.
Both are bounds at ideal traffic; npu_model's DRAM curve is a model parameter of an untethered chip.

## 5. Where TinyLlama's time goes on TL100

![time](05-time-slide.png)

Atlas is enabled for 11.5 % of the 321.4 G-cycle window and the host CPU runs the rest; both are measured. Atlas
waits on a DMA fence for 99 % of its enabled cycles. Within the host's time the two LM-head epilogues take about
52.4 % of the window and other host work about 36.1 %, estimated from the 32-call trace windows.

## 6. One layer: resident against streamed

![layer](06-layer-slide.png)

With its operands in VMEM, the first SigLIP vision q_proj (1024 x 768 x 768) can keep one MXU at 100 %. Streamed over
the serial link it is bound at 6.81 % with ideal traffic and 0.33 % with the compiler's traffic, estimated from the
DMA bytes per matmul and per output tile of the TinyLlama run. At the K64 reference rate it would reach 1.73 %, which
is not a bound.

## 7. Under every roof and traffic model, the link binds

![roofline-full](07-roofline-full-slide.png)

Every ceiling and roof on one TL100 roofline: both MXUs and one MXU, the serial-TL raw link and its protocol for
one-way and balanced traffic, VMEM through the LSU and npu_model's DRAM as another platform, with each ridge in
FLOP/B. Each workload appears at every traffic model it has: ideal (circle), VMEM estimate (square), compiled program
(diamond) and the measured run (filled). The measured TinyLlama run is 2 times below the read-only protocol roof at
its intensity. The K64 and TinyLlama DMA rates are dotted reference rates, not bounds. The paper size leaves out the
npu_model roof and the reference rates.
