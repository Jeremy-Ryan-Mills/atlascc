# atlascc perf

`atlascc perf` counts the work and DRAM traffic of a kernel, a layer or a whole model, and gives its operational intensity. From a run log it computes every utilization metric, from `mfu` down to the memory banks, each with one formula, an evidence kind (`measured`, `simulated`, `counted`, `derived`, `estimated` or `recorded`) and, for bounds, a role (`bound`, `estimate` or `reference`). Its platform numbers are re-derived from the RTL the bitstream was built from, its TL100 DRAM roof is the sustained DMA bandwidth the DMA probe measured on the FPGA, and its rooflines are drawn from the same data.

atlascc only reads run logs. It never launches a simulator or an FPGA; [MEASURING.md](MEASURING.md) explains how to produce a log it can read, what each source (FireSim, metasimulation, RTL simulation, the board, npu_model, the compiled program, the graph) can capture and which metrics follow.

## Install

`./setup.sh` (the [atlascc README](../../README.md#setup)) installs `atlascc perf` with everything it uses. For the perf commands alone, from a checkout:

```bash
python3 -m venv .venv && . .venv/bin/activate      # Python 3.12 or later
pip install --no-deps -e .                         # atlascc; perf does not need its compiler dependency, atlas-mlir
pip install 'matplotlib>=3.8' torch transformers   # plots; counting graphs; hf: targets (xdsl for .mlir input)
```

Where atlas-mlir is already installed, `pip install -e '.[perf]'` installs atlascc with matplotlib. Counting a deployed Atlas graph (`.pt2` with `atlas::` ops) also needs atlas-torchao: `git submodule update --init sources/atlas-torchao`, or `ATLAS_TORCHAO_SRC`.

## Quick start

Run from the atlascc checkout.

```bash
atlascc perf platforms --fetch     # the files the platform facts are read from, at their public commits
export ATLASCC_RTL_ARCHIVE=share-rpmu-tl100.tar   # two are only in the image owner's build archive; without it,
                                                  # ATLASCC_USE_RECORDED=1 uses their recorded values instead
atlascc perf platforms             # peaks and DRAM roofs of tl100, tl100-rtl, npu-model, board

export PYTHONPATH=examples/perf    # the perf_kernels factories
O=$(mktemp -d)
atlascc perf intensity perf_kernels:decoder_layer --traffic compulsory,unfused,vmem_estimate -o $O/layer.json
atlascc perf intensity perf_kernels:decoder_layer --op q_proj -o $O/q_proj.json
atlascc perf utilization tests/fixtures/perf/tinyllama-tl100-window.work.json
atlascc perf roofline $O/layer.json $O/q_proj.json tests/fixtures/perf/tinyllama-tl100-window.work.json -o $O/roofline.png
```

In order, they fill the source cache (`~/.cache/atlascc/rtl`, or `$ATLASCC_CACHE`), show the platforms, count one Llama decoder layer under three traffic models, give the bounds of its q_proj as a standalone kernel, give every bound of the TinyLlama window deployed on TL100 (its work file, counted from the deployed graphs), and draw a roofline of all three. A command that loads a platform with recorded values warns which facts use them.

The measured numbers need the recorded runs in [artifacts/](../../artifacts/README.md). The repository holds their manifests; the files are in the Merlin output tree they were recorded from (`$MERLIN_ROOT`), checked by sha256, and `atlascc perf artifacts fetch NAME --from DIR` copies them into the store from anywhere else. With them:

```bash
atlascc perf intensity perf_kernels:k32 --mxu mxu1 -o $O/k32.json && atlascc perf utilization $O/k32.json @k32-matmul
atlascc perf utilization tests/fixtures/perf/tinyllama-tl100-window.work.json @tinyllama-tl100-tiles --markdown
```

[CLI.md](CLI.md) shows each command with real output.

## Commands

| Command | What it does |
| --- | --- |
| `platforms` | Lists the platforms, or shows one with every fact and derived quantity (`--show tl100`); `--verify` reads every fact from its source and says where it was read, `--fetch` fills the source cache ([RTL.md](RTL.md)), `--metrics` prints the metric catalog (`--markdown` writes [PLATFORMS.md](PLATFORMS.md) or [METRICS.md](METRICS.md)) |
| `intensity` | Work, traffic (`compulsory`, `unfused`, `vmem_estimate`) and operational intensity of a graph, a factory, an `hf:` model or a multi-phase spec; with `--op` or `--layer`, one op or layer as a standalone kernel with its bounds on every roof and no run needed |
| `compiled` | Executed work, DMA bytes and launches of a compiled program, checked against a run's PMU counters (`--measure`), its graphs (`--graphs`: the census, launches checked) and `program.json`; `--dispatches` gives FLOP and bytes per dispatch under each memory model, expected against actual operand loads |
| `utilization` | Every metric for one window: units busy and utilized, the headline, bounds and estimates per traffic model and roof; `--markdown` as Markdown tables, also of a saved metrics file; `--trace` the per-window rates of a run with region markers |
| `log` | Checks a run log against the log contract and says which metrics it supports |
| `roofline` | Plots work, kernel, metrics and compiled-program files on a platform's roofline |
| `artifacts` | Lists, checks, fetches and adds the artifacts of `artifacts/` (manifests; files by sha256 in the artifact store) |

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
- [results/](results/README.md): TinyLlama and SmolVLA on Atlas. [figures/](figures/README.md): the showcase figures, drawn by `examples/perf/make_figures.py`.
- [LEGACY.md](LEGACY.md): the November 2026 SmolVLA/Atlas deck numbers, re-derived.
- `src/atlascc/perf/`: `platforms/*.json` (platform facts) and `platforms/rtl-sources.json` (the files they are read from), `models.py`, `workload.py` and `mlir.py` (counting FX graphs and MLIR programs), `traffic.py` (traffic models), `compiled.py` (the compiled program: decoded work and DMA, launches, the census, per-dispatch intensity), `pmu.py` and `runlog.py` (run logs and their sources), `artifacts.py` (manifests and the `@NAME` store), `catalog.py` and `metrics.py` (every metric), `roofline.py`, `cli.py`.
- `examples/perf/`: `perf_kernels.py` (small factories), `workloads/` (multi-phase specs), `characterize.py` and `reproduce_results.sh` (the results from the graphs), `npu_model_stats.py` (npu_model runs for `--platform npu-model`), `make_figures.py` (the showcase figures), `dma-probe/` (the probe that measured `B_sustained`).

To add a platform, copy `platforms/tl100.json` or inherit from it (`"inherits": "tl100"`) and override facts. Give each fact a source and a status. A fact read from a file needs an extraction rule over a file listed in `platforms/rtl-sources.json`, with its repository, commit, path and sha256 (or its build-archive member when it is at no public commit), and the fact named in its `facts`. Values come from the sources at load time; the values in the platform file are cross-checks, and a difference is an error. Then run `platforms --verify`, regenerate PLATFORMS.md (`platforms --markdown > docs/perf/PLATFORMS.md`) and run `pytest tests/test_perf_*.py`. A measurement with quantity `dram.sustained_bytes_per_cycle` and a receipt in the platform's `measurements` becomes `B_sustained` (with `read` and `write` rates, reads and writes are charged in turn); one with quantity `dram.observed_bytes_per_cycle` is a reference rate, never a roof. `tl100` records the DMA probe's run this way ([MEASURING.md](MEASURING.md#sustained-dram-bandwidth)).
