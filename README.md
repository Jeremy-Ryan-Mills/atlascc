# atlascc

The atlascc flow goes from [atlas-torchao](https://github.com/ucb-ee290c/atlas-torchao) (exports the FP8 model) → [model2MLIR](https://github.com/ucb-bar/model2MLIR) (turns the FX graph into MLIR) → [Merlin](https://github.com/ucb-bar/merlin) (splits the model into regions and manages the runtime) → [atlas-mlir](https://github.com/ucb-bar/atlas-mlir) (lowers the regions to Atlas instructions and host C) → [Baremetal-IDE](https://github.com/ucb-bar/Baremetal-IDE) (builds the RISC-V ELF) → a PCB, or simulation ([Spike](https://github.com/riscv-software-src/riscv-isa-sim) for the host, [npu_model](https://github.com/ucb-ee194-tapeout/npu_model) for Atlas).

## Setup

You need Linux x86-64 with Bash, Git, a package manager (conda, mamba, or micromamba), about 15 GB of disk space, and network access.

This branch pins compiler and Merlin revisions that need to be published before setup can fetch them from the configured URLs.

```bash
git clone https://github.com/ucb-bar/atlascc.git
cd atlascc
./setup.sh          # build the compiler, its dependencies, and Spike
source ./activate   # put atlascc on your PATH
```

### On [BWRC machines](https://github.com/ucb-ee194-tapeout/chipyard-lab/blob/main/lab1/chipyardlab.md#tour-of-bwrc-compute)

The shared launcher below still uses the compiler entry point. Use the checkout setup for the moved atlascc CLI until the shared install is updated and verified.

```bash
source /bwrcq/scratch/reednicolas/atlascc/activate
```

## Commands

`atlascc deploy EXPORT -o OUT` compiles an export into a fresh directory. By default it places the program in DDR. Use `--jtag` to place it in on-chip scratchpad and load it over JTAG.

Before linking the ELF, `deploy` checks the whole compiled program. The generated host C runs natively on the build machine, each Atlas launch runs in npu_model, and the outputs must match, byte for byte, the exported FP8 model evaluated independently from its atlas-torchao archive.

`atlascc run OUT --simulate` runs a deployment in simulation (Spike for the host, npu_model for Atlas). Live PCB runs require a JTAG deployment, a declared OpenOCD build, and an accessible UART device. Set `NOV_OPENOCD` to the executable path. The runner expects the board UART at `/dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0`.

```bash
python examples/export_k32.py out/k32-export   # quantize the K32 PyTorch module to FP8 and export it
atlascc deploy out/k32-export -o out/k32       # compile, check the host C on the build machine and Atlas code in npu_model, build the ELF
atlascc run out/k32 --simulate
```

For a live PCB run with OpenOCD and the board UART available:

```bash
atlascc deploy out/k32-export -o out/k32-jtag --jtag
atlascc run out/k32-jtag
```

## Your own kernel

For models already supported by atlas-torchao, use the [`atq` CLI](https://github.com/ucb-ee290c/atlas-torchao/pull/22).

For your own PyTorch module, use `examples/export_k32.py` as a template for `examples/export_my_kernel.py`. Pass a factory function that returns your module and at least two distinct fixed-shape input cases to atlas-torchao's [`export_module`](https://github.com/ucb-ee290c/atlas-torchao/blob/main/src/scripts/tile_flow/export_module.py). Then deploy and run the export.

```bash
python examples/export_my_kernel.py out/kernel-export
atlascc deploy out/kernel-export -o out/kernel
atlascc run out/kernel --simulate
```

## Performance: utilization, intensity, rooflines

`atlascc perf` is the shared definition of Atlas performance numbers. Its platform data is verified against the RTL and configuration of the TL100 FireSim bitstream. It covers:

- operational intensity of any FX graph (a kernel, a layer or a whole model);
- every utilization metric, from MFU down to the memory banks, with one formula each;
- roofline plots.

Read [docs/perf/METHODOLOGY.md](docs/perf/METHODOLOGY.md) before reporting a number, and its [checklist](docs/perf/METHODOLOGY.md#reporting-a-number) when you do. [docs/perf/README.md](docs/perf/README.md) has the install and a quick start.

```bash
atlascc perf platforms                                     # peaks and DRAM roofs: tl100, npu-model, board
atlascc perf intensity path/to/model.pt2 -o work.json      # MACs, traffic, operational intensity per layer
atlascc perf utilization --platform tl100 --work work.json --measure run.uartlog -o metrics.json
atlascc perf roofline --platform tl100 work.json metrics.json -o roofline.png
```

`python -m atlascc.perf` runs the same commands without the deploy toolchain. The TinyLlama and SmolVLA characterization is in [docs/perf/results](docs/perf/results/).

## Manual CI

From a checkout on any BWRC machine, this check builds a fresh install, deploys K32 and K64 for DDR and K32 for JTAG through the npu_model check, and runs their ELFs in simulation (Spike and npu_model).

```bash
scripts/ci.sh /absolute/new/folder
```
