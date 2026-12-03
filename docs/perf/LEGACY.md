# Earlier Atlas numbers under this methodology

The SmolVLA/Atlas deck (November 2026, Merlin `feat/smolvla-atlas` @ `3706904e4`, `docs/smolvla-atlas/`) reported utilization and memory numbers before [METHODOLOGY.md](METHODOLOGY.md) existed. This page re-derives each one. Work and traffic come from `atlascc perf` on the SmolVLA graphs Merlin deploys (atlas-mlir `out/merlin-full-model/smolvla/graphs/{prefix,denoise}`), bandwidths from the `tl100` platform, and measured cycles from the deck's own FireSim U250 jobs and silicon runs (`REPRODUCE.md`, `CONNECTED_MLP_ROOFLINE.md` on that branch).

| Status | Meaning |
| --- | --- |
| consistent | same value under both methods |
| corrected | the deck's formula breaks a definition |
| platform | right arithmetic, but a bandwidth from another FireSim image |
| basis | a different, stated basis; both values are given |
| not re-derivable | the inputs were not recorded |

## Why numbers moved

1. The silicon "useful MXU" bars divide the work of both MXUs by one MXU's peak (1,024 MAC/cycle), which double-counts the peak. Per MXU the value is half, and against both MXUs it is half as well.
2. 0.53 B/cycle was measured on the U250 tethered DMA25 image (`FireSimEE290TetheredConfig`, ledger DMA probe jobs 4101-4106), whose serial link was simulated at 500 MHz. On `tl100` the link runs at 100 MHz, so the protocol ceiling is 0.213 B/cycle per direction, and K64 observed 0.087 B/cycle.
3. The deck's "max useful MXU" uses one MXU (1,024 MAC/cycle). The headline here (MFU, attainable) uses both (2,048). Per-MXU values remain available as `mxu{0,1}.*` metrics and are given below where the deck used them.
4. The RTL has 1.5 MiB of VMEM (6 x 256 KiB), and the compiler uses 768 KiB of it. The deck used 1 MiB.

## Slide "What the taped-out memory system allows"

| Deck claim | Deck value | Under this methodology | Status |
| --- | --- | --- | --- |
| VMEM per layer | 1.05 MB (1 MiB) | 1.57 MB (1.5 MiB RTL); 0.79 MB compiler window | corrected |
| FP8 weights, vision / language / action-expert layer | 7.1 / 9.8 / 6.1 MB | 7.10 / 9.83 / 6.27 MB | consistent |
| Peak activations, language / action-expert layer | 1.6 / 0.65 MB | 1.74 / 0.61 MB (`Q.vmem` peak live intermediates) | consistent |
| Peak activations, vision layer | 9 MB | 102 MB, because the deployed graph materializes FP32 attention scores (12 x 1024 x 1024 x 4 B = 50 MB) and softmax | basis |
| "353 MB of FP8 weights stream from DRAM every pass" | 353 MB | 247.4 MB (prefix) + 99.9 MB (one denoise step) = 347.3 MB of weights; 353.5 MB with inputs and outputs (`Q.ideal`) | consistent |
| Intensity, action flow step | 50 MAC/B | 51.9 MAC/B (`OI_ideal`) | consistent |
| Intensity, language prefix | 115 MAC/B | 103.5 MAC/B (weights and inputs of the text layers) | consistent (no receipt for 115) |
| Intensity, vision encoder | 1,250 MAC/B | 1,202 MAC/B | consistent (no receipt for 1,250) |
| "One MXU needs 1,932 MACs per byte" | at 0.53 B/cycle | TL100: 4,800 MAC/B for one MXU and 9,600 for both (protocol ceiling); 11,808 and 23,616 at the K64 observation | platform |
| Max useful MXU, flow / language / vision | 2.7 / 6 / 65 % (one MXU, 0.53 B/cycle) | Same basis: 2.69 / 5.36 / 62.2 %. TL100 protocol ceiling: 1.08 / 2.16 / 25.1 % for one MXU, 0.54 / 1.08 / 12.5 % for both. K64 observation: 0.22 / 0.44 / 5.1 % for both | platform |
| Floor per flow step | 185 M cycles | 192.9 M at 0.53; TL100: 479 M (protocol), 1,179 M (K64 observation) | platform |
| Floor per full inference | 2.3 G cycles | 2.40 G at 0.53; TL100: 5.97 G (protocol, 11.9 s), 14.7 G (observation) | platform |
| Keeping activations in VMEM cuts a step's DMA from 493 MB to ~100 MB | npu_model | denoise: `Q.unfused` 384 MB, `Q.vmem` 135 MB (768 KiB) or 130 MB (1.5 MiB), `Q.ideal` 102 MB | consistent |

In these rows the intensity a peak needs is `peak / B`, a utilization bound is `OI (MAC/B) x B / peak`, and a floor is `Q.ideal / B`.

## Slide "Highest utilization reached (compute only): 45.6 % MXU"

| Deck claim | Deck value | Under this methodology | Status |
| --- | --- | --- | --- |
| Connected MLP tile, useful MXU | 45.6 % | `mxu0.useful_utilization` = 96,468,992 / (1,024 x 206,572) = 45.61 %; 22.80 % against both MXUs. Measured on the U250 image (job 4059), not `tl100`. The window had no DRAM traffic, so it qualifies as `compute_utilization` | basis |
| Breakdown useful / padding / fill+drain+weight push / idle | 45.6 / 17.3 / 16.3 / 20.8 % | Definition 6 with the run's MXU0 busy of 79.19 %: useful 45.61, padding 1.01, compute overhead 32.57 (fill and drain), not computing 20.81 %. Padding is K 720 -> 736 only; the tile has M = 32, so "50 of 64 rows" does not apply | corrected |
| "Max for this tile: 78 %" (50 of 64 rows) | 78 % | The tile's padding bound is 720/736 = 97.8 %. 78.1 % belongs to a 50-token layer padded to 64 rows, a different shape | corrected |
| Useful VPU, SiLU x up | 68.2 % (16 elem/cycle peak) | The deck used one slot at 16 lanes. The RTL peak is 31.5 elem/cycle for paired one-slot ops and 15.75 for binary ops. `vpu.useful_utilization` needs the op mix, which was not recorded | not re-derivable |
| SigLIP q projection, VMEM / DRAM (npu_model) / DRAM (FireSim) / DRAM bound | 38.6 / 22.6 / 8.5 / 8.8 % | All four are one-MXU numbers; against both MXUs they halve, to 19.3 / 11.3 / 4.25 / 4.4 %. TL100 bound with the same 3.55 MB: 3.54 % for one MXU, 1.77 % for both (protocol ceiling) | basis, platform |
| "With DRAM ... 4.5 MB at 0.53 B/cycle takes ~8.5 M cycles" | 8.5 M | TL100: 21.1 M cycles (protocol), 51.9 M (observation) | platform |

## Slide "Board: cycle-exact with npu_model"

The cycle counts are silicon measurements and stand as reported. They are cycle-based, so they hold although the board clocks are unconfirmed. Only the utilization arithmetic changes.

| Run | Cycles | Deck "useful MXU" | Under this methodology | Status |
| --- | ---: | ---: | --- | --- |
| K720 tile (737,280 MACs, one MXU) | 3,575 | 20.1 % | per-MXU 20.14 %; MFU (both MXUs) 10.07 % | basis |
| Gate tile (2.304 M MACs on each MXU) | 20,116 | 22.4 % | per-MXU 11.19 % each; MFU 11.19 %. The deck divided both MXUs' work by one MXU's peak | corrected |
| Gate + PACK lookahead | 18,948 | 23.7 % | per-MXU 11.87 % each; MFU 11.87 % | corrected |

## Sources

- Deck builder: `docs/smolvla-atlas/slides/build4.py`, values hard-coded at the lines cited in `PROVENANCE.md`.
- Bandwidth origin: `notes/tasks/atlas-firesim-u250.md:302-303` and `notes/optimization-ledger.md:60-62,158-160`.
- MLP tile: `examples/atlas/whole-model/CONNECTED_MLP_ROOFLINE.md:18-46,111-120`. The deck's own definitions: `examples/atlas/whole-model/UTILIZATION_METHOD.md:51-76,157-201`.
- The K64 receipt behind the `measured.k64_dma` reference rate (a lower bound on the sustained bandwidth, not a roof) (merlin `out/experiments/atlas/tl100/f2-ddr-k64/merlin-k64.receipt.json`) has sha256 `5ef46f02fc58f9da5de0b4072d5ca8f2a9eecda00ed450e006c42a8c0783a710`.
- TL100 roofs: [PLATFORMS.md](PLATFORMS.md). Re-derivation inputs: [results/](results/README.md).
