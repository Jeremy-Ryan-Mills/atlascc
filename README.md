# atlascc

atlascc compiles an [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao) FP8 export into an ELF for [Atlas](https://github.com/ucb-bar/atlas-npu). It runs [model2MLIR](https://github.com/ucb-bar/model2MLIR) (turns the FX graph into MLIR) → [Merlin](https://github.com/ucb-bar/merlin) (splits the model into regions and owns the runtime) → [atlas-mlir](https://github.com/ucb-bar/atlas-mlir) (lowers each region to Atlas instructions and C host code) → [Baremetal-IDE](https://github.com/ucb-bar/Baremetal-IDE) (builds the generated C into the ELF), and keeps the exported FP8 codes and scales exactly, repacking them for Atlas without requantizing.

Before it writes the ELF, `atlascc deploy` checks the whole compiled program. The generated host C runs natively on the build machine, and each Atlas launch it makes runs in [npu_model](https://github.com/ucb-ee194-tapeout/npu_model) (to eventually be replaced by [penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel)). Every output byte must match an independent reference, and changing one input byte must change the output.

The ELF runs on the chip's [Shuttle](https://github.com/ucb-bar/shuttle) core, which drives Atlas. Atlas does the FP8 and BF16 model math, and the little work left on the host is scalar `rv64gc` C. That deploy check covers the Atlas math in npu_model and the host work as compiled C. To test the RISC-V ELF itself, `atlascc run --simulate` runs it in [Spike](https://github.com/riscv-software-src/riscv-isa-sim) with simulated Atlas.
Vector code for the chip's [Saturn](https://github.com/ucb-bar/saturn-vectors) unit comes from [rvv-mlir](https://github.com/ucb-bar/rvv-mlir); [penguin-spike](https://github.com/pandabon/penguin-spike) shows how to check it on Spike.

## Setup

### On [BWRC machines](https://github.com/ucb-ee194-tapeout/chipyard-lab/blob/main/lab1/chipyardlab.md#tour-of-bwrc-compute)

A shared install is ready, so nothing needs to be set up.

```bash
source /bwrcq/scratch/reednicolas/atlascc-20261128/activate
```

### Elsewhere

You need Linux x86-64 with bash, git, and conda, mamba, or micromamba (for example from [Miniforge](https://github.com/conda-forge/miniforge)), about 15 GB of disk, and network access.

```bash
git clone https://github.com/ucb-bar/atlascc.git
cd atlascc
./setup.sh
source ./activate
```

Run `source ./activate` in each new shell. Rerunning `./setup.sh` resumes where it stopped.

## Example

```bash
python examples/export_k32.py out/k32-export   # export a small FP8 layer with atlas-torchao
atlascc deploy out/k32-export -o out/k32       # compile, check, and package it for the board
atlascc run out/k32                            # runs on silicon (use --simulate for the simulated board; use --dry-run to only recheck the deployment)
```

`out/k32/deploy-status.json` reads `PACKAGED` when every check passed.

To compile your own PyTorch model, copy `examples/export_k32.py`, replace its `LinearRelu` module and `build32` function with your module and a function that builds it in BF16, set its example inputs (at least two distinct cases of a fixed shape), and run the same commands with new output folders.
A bundle atlas-torchao already wrote, with `export/`, `fx/`, and a passing `verify_bundle.json`, can go straight to `atlascc deploy`.

## Commands

`atlascc deploy EXPORT -o OUT` compiles an export into a fresh folder `OUT`. By default, the program goes into DDR as one ELF, which larger models need; the board will load it over SPI once the board team brings up its DDR. **With `--jtag`, the whole program sits in on-chip memory and loads over JTAG (the only current path on the board).** Results come back over UART.

`atlascc run OUT` runs a packaged deployment on the chip over the bench connection. `--dry-run` validates the packaged deployment without executing it, `--simulate` runs a DDR deployment on the simulated board instead, `--negative` runs the expected-fail input, and `--serial PATH` names the board's UART device. For now, live runs, UART selection, and custom inputs need a JTAG deployment, and DDR deployments support the dry run and simulation with their packaged inputs. To try new inputs on a JTAG deployment, `atlascc reference OUT --inputs FILE.npz -o DIR` computes their expected outputs, and `atlascc run OUT --inputs FILE.npz --reference DIR` runs them and checks the results.

## Project structure

```
atlascc/
├── setup.sh              # installs everything into .atlascc/
├── activate              # puts atlascc on PATH in this shell
├── examples/
│   ├── export_k32.py     # exports the K32 example bundle
│   └── export_module.py  # module-factory export helper; goes away once https://github.com/ucb-ee290c/atlas-torchao/pull/23 is merged
├── pins/                 # pinned source commits and files, exact packages, and the memory qualification
└── tools/
    ├── atlascc_front.py  # the atlascc command setup installs
    └── intake.py         # checks on fetched sources
```
