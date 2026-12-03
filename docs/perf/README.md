# atlascc perf

`atlascc perf` counts the work and DRAM traffic of a kernel, a layer or a whole model, and gives its operational intensity. From a run log it computes every utilization metric, from MFU down to the memory banks, each with one formula and an evidence kind. Its platform numbers are re-derived from the RTL the bitstream was built from, and its rooflines are drawn from the same data.

atlascc only reads run logs. It never launches a simulator or an FPGA; [MEASURING.md](MEASURING.md) explains how to produce a log it can read, what each source (FireSim, metasimulation, RTL simulation, the board, npu_model, the compiled program, the graph) can capture and which metrics follow.

## Install

`atlascc perf` ships with atlascc, and `pip install 'atlascc[perf]'` adds matplotlib for plots. Counting graphs needs `torch`, and `hf:` targets also need `transformers`.
From a checkout, `PYTHONPATH=src python -m atlascc.perf` runs the same commands without importing the deploy toolchain.

## Quick start

Run from the atlascc checkout.

```bash
export PYTHONPATH=src:examples/perf/tour     # atlascc.perf and the tour_kernels factories
O=$(mktemp -d)                               # scratch folder for outputs

python -m atlascc.perf platforms                         # peaks and DRAM roofs of tl100, npu-model, board
python -m atlascc.perf intensity tour_kernels:decoder_layer --traffic ideal,unfused,vmem -o $O/layer.json
python -m atlascc.perf intensity tour_kernels:decoder_layer --op q_proj -o $O/q_proj.json
# the next three read docs/perf/results, which examples/perf/reproduce_results.sh writes (not committed)
python -m atlascc.perf utilization --platform npu-model docs/perf/results/npu-model/SmolVLAMatmulProgram.stats.json
python -m atlascc.perf utilization docs/perf/results/metrics/tinyllama-tl100-window@tl100.json --markdown
python -m atlascc.perf roofline docs/perf/results/work/tinyllama-tl100-window.json \
    docs/perf/results/metrics/tinyllama-tl100-window@tl100.json $O/q_proj.json -o $O/roofline.png
```

In order, they show the platforms, one Llama decoder layer under three traffic models, the bounds of its q_proj as a standalone kernel, a simulated npu_model run, the measured TL100 TinyLlama run as Markdown tables, and a roofline with all of them. `examples/perf/tour/tour.sh OUT_DIR` walks through every command in about three minutes. [CLI.md](CLI.md) shows each command with real output.

## Commands

| Command | What it does |
| --- | --- |
| `platforms` | Lists the platforms, or shows one with every fact and derived quantity (`--show tl100`); `--verify` reads every fact from its RTL source and says where it was read, `--fetch` fills the RTL source cache ([RTL.md](RTL.md)), `--metrics` prints the metric catalog (`--markdown` writes [PLATFORMS.md](PLATFORMS.md) or [METRICS.md](METRICS.md)) |
| `intensity` | Work, traffic and operational intensity of a graph, a factory, an `hf:` model or a multi-phase spec; with `--op` or `--layer`, one op or layer as a standalone kernel with its bounds on every roof and no run needed |
| `compiled` | Issued work, DMA bytes and launches of a compiled program, checked against a run's PMU counters (`--measure`), its graphs (`--graphs`: the census, launches checked) and `program.json`; `--dispatches` gives FLOP and bytes per dispatch under each memory model, expected against actual operand loads |
| `utilization` | Every metric for one window: units busy and utilized, the headline, attainable per roof; `--markdown` as Markdown tables, also of a saved metrics file; `--trace` the per-window rates of a run with region markers |
| `log` | Checks a run log against the log contract and says which metrics it supports |
| `roofline` | Plots work, kernel, metrics and compiled-program files on a platform's roofline |
| `artifacts` | Lists, checks, fetches and adds the artifacts of `artifacts/` (manifests; files by sha256 in the artifact store) |

Old command names (`verify-platforms`, `fetch-sources`, `metrics`, `kernel`, `binary`, `census`, `dispatches`, `report`, `trace`) print the command that replaces them.

## Inputs

Commands recognize an input by its path, and `utilization` takes at most one input of each kind.

| Path | Read as |
| --- | --- |
| `*.pt2` or `*.mlir` | an FX graph or MLIR program, counted on the fly |
| a directory with `application/deployment.json` | a compiled Merlin deployment |
| a directory with `program.bin`, or `program.bin`, or `compile.json` | one compiled tile program |
| `*.json` | by its `schema`: work (`intensity -o`), census, compiled program (`compiled -o`), metrics (`utilization -o`), or npu_model stats; a JSON with `guest_cycles` and `pmu` is a run receipt |
| a FireSim results directory (`uartlog`, `HW_CFG_SUMMARY`) or an artifact run directory | a run |
| `@NAME`, `@NAME/runs/<id>` | an artifact in `artifacts/`: its compiled program or latest run, whichever the command wants; or one run |
| any other file | a UART log ([MEASURING.md](MEASURING.md)) |

A `TARGET` for `intensity` can also be a Python factory `pkg.mod:factory` that returns `(module, args)`, a Hugging Face causal LM `hf:<config dir or hub id>`, or a workload spec such as `examples/perf/workloads/smolvla-inference.json`. Every JSON written carries a receipt with input hashes, platform-file hashes and the tool commit.

## Where things are

- [METHODOLOGY.md](METHODOLOGY.md): every formula, the evidence kinds and how to report a number.
- [CLI.md](CLI.md): each command with an example and its output. [MEASURING.md](MEASURING.md): what a run must print.
- [METRICS.md](METRICS.md), [PLATFORMS.md](PLATFORMS.md): generated from the code; do not edit.
- [results/](results/README.md): TinyLlama and SmolVLA on Atlas. [figures/](figures/README.md): the showcase figures, drawn by `examples/perf/make_figures.py`. [gallery/](gallery/README.md): roofline commands, drawn by `examples/perf/gallery/make_gallery.sh`.
- [LEGACY.md](LEGACY.md): the November 2026 SmolVLA/Atlas deck numbers, re-derived.
- `src/atlascc/perf/`: `platforms/*.json` (platform facts) and `platforms/rtl-sources.json` (the RTL files they are read from), `models.py`, `workload.py` and `mlir.py` (counting FX graphs and MLIR programs), `traffic.py` (traffic models), `compiled.py` (the compiled program: decoded work and DMA, launches, the census, per-dispatch intensity), `pmu.py` and `runlog.py` (run logs and their sources), `artifacts.py` (manifests and the `@NAME` store), `catalog.py` and `metrics.py` (every metric), `roofline.py`, `cli.py`.
- `examples/perf/`: `tour/` (every command, and the `tour_kernels` factories), `workloads/` (multi-phase specs), `characterize.py` and `reproduce_results.sh` (the results from the graphs), `make_figures.py` (the showcase figures), `gallery/` (the gallery rooflines), `dma-probe/` (the `B_sus` probe).

To add a platform, copy `platforms/tl100.json` or inherit from it (`"inherits": "tl100"`) and override facts. Give each fact a source and a status. A fact with status `rtl` needs an extraction rule over a file listed in `platforms/rtl-sources.json`, with its repository, commit, path and sha256 (or its build-archive member when it is at no public commit), and the fact named in its `facts`. Values come from the sources at load time; the values in the platform file are cross-checks, and a difference is an error. Then run `platforms --verify`, regenerate PLATFORMS.md (`platforms --markdown > docs/perf/PLATFORMS.md`) and run `pytest tests/test_perf_*.py`. A measurement with quantity `dram.sustained_bytes_per_cycle` and a receipt in the platform's `measurements` becomes `B_sus`; one with quantity `dram.observed_bytes_per_cycle` is a reference rate, never a roof.
