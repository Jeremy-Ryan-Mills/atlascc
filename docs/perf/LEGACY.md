# Earlier Atlas numbers under this methodology

The SmolVLA/Atlas deck (November 2026, Merlin `feat/smolvla-atlas` @ `3706904e4`, `docs/smolvla-atlas/`) reported
utilization and memory numbers before [METHODOLOGY.md](METHODOLOGY.md) existed. This page says, claim by claim, which
definition each one breaks or keeps and which `atlascc perf` command re-derives it. The deck's values are quoted from
the deck; this page computes nothing by hand, so it gives no re-derived values: run the command to get them, with
their kind.

| Status | Meaning |
| --- | --- |
| consistent | same quantity under both methods |
| corrected | the deck's formula breaks a definition |
| platform | right arithmetic, but a bandwidth from another FireSim image |
| basis | a different, stated basis |
| not re-derivable | the inputs were not recorded |

## Why numbers moved

1. The silicon "useful MXU" bars divide the work of both MXUs by one MXU's peak, which double-counts the peak. Per MXU
   the value is half, and against both MXUs it is half as well (`mxuN.utilization_model`, `mfu`).
2. The deck's 0.53 B/cycle came from the U250 tethered DMA25 image (`FireSimEE290TetheredConfig`, ledger DMA probe jobs
   4101-4106), whose serial link was simulated at 500 MHz. Its logs are not recorded here, so it cannot be verified.
   It does not apply to `tl100`, whose link runs at 100 MHz; the TL100 roof is the DMA probe's measured streams
   ([PLATFORMS.md](PLATFORMS.md), measurement `dma_probe`).
3. The deck's "max useful MXU" uses one MXU's peak; the headline here (`mfu`, `attainable_utilization`) uses both.
   Per-MXU values are the `mxu{0,1}.*` metrics.
4. The RTL has 1.5 MiB of VMEM in 6 contiguous banks of 256 KiB, and the compiler uses 768 KiB of it
   (`vmem.bytes`, `vmem.compiler_window_bytes`). The deck used 1 MiB.

## Slide "What the taped-out memory system allows"

Counts come from `atlascc perf intensity <graph> --level layer` on the SmolVLA graphs Merlin deploys (atlas-mlir
`out/merlin-full-model/smolvla/graphs/{prefix,denoise}`); bounds from `--op`/`--layer` kernels or the workload's
`attainable` block on `tl100`.

| Deck claim | Deck value | Re-derived by | Status |
| --- | --- | --- | --- |
| VMEM per layer | 1 MiB | platform facts `vmem.bytes`, `vmem.compiler_window_bytes` | corrected |
| FP8 weights, vision / language / action-expert layer | 7.1 / 9.8 / 6.1 MB | `intensity --level layer`: `Q_compulsory` read bytes of each layer's weights | consistent |
| Peak activations, language / action-expert layer | 1.6 / 0.65 MB | `Q_vmem_estimate` per-layer `peak_intermediate_bytes` | consistent |
| Peak activations, vision layer | 9 MB | the same; the deployed graph materializes FP32 attention scores and softmax, so it is far larger | basis |
| FP8 weights streamed per pass | 353 MB | `Q_compulsory` of the prefix plus one denoise step | consistent |
| Intensity, action flow step / language prefix / vision encoder | 50 / 115 / 1,250 MAC/B | `OI_compulsory` (FLOP/B, so halve it for MAC/B) of the phase or layers | consistent (no receipt for 115 and 1,250) |
| MACs per byte one MXU needs | 1,932 at 0.53 B/cycle | `P_mxu1` over the TL100 measured roof | platform |
| Max useful MXU, flow / language / vision | 2.7 / 6 / 65 % (one MXU, 0.53 B/cycle) | `attainable` at `compulsory@sustained`, `one_mxu` | platform |
| Floor per flow step, per full inference | 185 M, 2.3 G cycles | `T_sol_overlap` of `compulsory@sustained` | platform |
| A step's DMA falls from 493 MB to about 100 MB with activations in VMEM | npu_model | `Q_unfused`, `Q_vmem_estimate` and `Q_compulsory` of the denoise step | consistent |

## Slide "Highest utilization reached (compute only): 45.6 % MXU"

| Deck claim | Deck value | Re-derived by | Status |
| --- | --- | --- | --- |
| Connected MLP tile, useful MXU | 45.6 % | `mxu0.utilization_model` of the U250 run (job 4059); the window had no DRAM traffic, so it qualifies as `kernel_utilization_resident`. Reproduced on `tl100` on 2026-12-04: the same 66 programs ran in 206,572 cycles with the same output hash as RTL simulation (artifact `tl100-resident-kernels`, line R1) | basis, reproduced |
| Breakdown useful / padding / fill+drain+weight push / idle | 45.6 / 17.3 / 16.3 / 20.8 % | MXU cycle accounting (METHODOLOGY definition 6): padding is K 720 -> 736 only, the rest is fill and drain | corrected |
| "Max for this tile: 78 %" (50 of 64 rows) | 78 % | the tile's padding bound (`compute_only.padding_bound`); 78 % belongs to a 50-token layer padded to 64 rows, a different shape | corrected |
| Useful VPU, SiLU x up | 68.2 % (16 elem/cycle peak) | `vpu.utilization_model` needs the op mix, which was not recorded | not re-derivable |
| SigLIP q projection, VMEM / DRAM (npu_model) / DRAM (FireSim) / DRAM bound | 38.6 / 22.6 / 8.5 / 8.8 % | one-MXU numbers; `intensity <prefix graph> --op qlinear_1` gives the TL100 ladder (levels 2-5) | basis, platform |
| 4.5 MB at 0.53 B/cycle takes about 8.5 M cycles | 8.5 M | the same kernel's DRAM term at the TL100 measured roof | platform |

## Slide "Board: cycle-exact with npu_model"

The cycle counts are silicon measurements and stand as reported; they are cycle-based, so they hold although the board
clocks are unconfirmed. Only the utilization arithmetic changes: divide one MXU's work by `P_mxu1` and both MXUs' by
`P_mxu2`.

| Run | Cycles | Deck "useful MXU" | Under this methodology | Status |
| --- | ---: | ---: | --- | --- |
| K720 tile (one MXU) | 3,575 | 20.1 % | the MXU's `utilization_model` equals the deck's; `mfu` is half | basis |
| Gate tile (the same MACs on each MXU) | 20,116 | 22.4 % | each MXU's `utilization_model` and `mfu` are half the deck's: it divided both MXUs' work by one MXU's peak | corrected |
| Gate + PACK lookahead | 18,948 | 23.7 % | as above | corrected |

## Sources

- Deck builder: `docs/smolvla-atlas/slides/build4.py`, values hard-coded at the lines cited in `PROVENANCE.md`.
- Bandwidth origin: `notes/tasks/atlas-firesim-u250.md:302-303` and `notes/optimization-ledger.md:60-62,158-160`.
- MLP tile: `examples/atlas/whole-model/CONNECTED_MLP_ROOFLINE.md:18-46,111-120`. The deck's own definitions:
  `examples/atlas/whole-model/UTILIZATION_METHOD.md:51-76,157-201`.
- TL100 roofs and the DMA probe's receipt: [PLATFORMS.md](PLATFORMS.md), `artifacts/tl100-dma-probe`.
