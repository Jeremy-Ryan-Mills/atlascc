#!/usr/bin/env bash
# Build the TL100 DMA bandwidth probe ELF.
#
#   build.sh [OUT]          TL100 CHIP route (default): built the way atlas-mlir builds a deployment chip.elf
#                           (chip_platform.py), qualified, and staged as OUT/workloads/p26-chip-dma-probe{.json,/}
#   PLATFORM=SIMS PMU=0 BYTES=262144 build.sh OUT
#                           EE290SimConfig Verilator guest (glossy defaults, HTIF, no PMU), for RTL validation
#
# Environment (defaults resolve inside the task folder that holds atlascc, atlas-mlir and merlin):
#   BAREMETAL_IDE           Baremetal-IDE at atlascc's pin (sources/Baremetal-IDE, 076e2db)
#   ATLAS_MLIR              atlas-mlir checkout (python/, runtime/); ATLAS_OOT_BIN_DIR its build/bin
#   ATLAS_F2_PMU_PLATFORM   TL100 platform.json (merlin out/experiments/atlas/tl100/platform-ddr/platform.json)
#   RISCV_BIN               riscv64-unknown-elf toolchain bin directory (chipyard 1.14.0)
#   PLATFORM                CHIP (default) or SIMS;  PMU  1 (default) or 0;  PMU_ALL  0 (default) or 1
#   BYTES                   bytes moved per case (default 16777216);  DEFINES  extra -D flags, ;-separated
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
task=$(cd "$here/../../../.." && pwd)
out=$(mkdir -p "${1:-$task/.tmp/dma-probe/tl100}" && cd "${1:-$task/.tmp/dma-probe/tl100}" && pwd)
ide=${BAREMETAL_IDE:-$task/atlascc/sources/Baremetal-IDE}
[ -f "$ide/CMakeLists.txt" ] || ide=$task/.tmp/atlas-pr61-integration/atlascc/sources/Baremetal-IDE
atlas=${ATLAS_MLIR:-$task/atlas-mlir}
export ATLAS_OOT_BIN_DIR=${ATLAS_OOT_BIN_DIR:-$atlas/build/bin}
export ATLAS_F2_PMU_PLATFORM=${ATLAS_F2_PMU_PLATFORM:-$task/merlin/out/experiments/atlas/tl100/platform-ddr/platform.json}
riscv=${RISCV_BIN:-${RISCV:?set RISCV to the riscv-tools prefix (the chipyard convention) or RISCV_BIN}/bin}
platform=${PLATFORM:-CHIP}
pmu=${PMU:-1}
bytes=${BYTES:-16777216}
export PATH=$riscv:$PATH PYTHONDONTWRITEBYTECODE=1
export TMPDIR=${TMPDIR:-$task/.tmp/dma-probe/tmp}
mkdir -p "$TMPDIR"

python3 "$here/gen_program.py" --out "$out/gen" --bytes-per-case "$bytes" | tee "$out/gen.log"
defines="DMA_PROBE_PMU=$pmu;DMA_PROBE_PMU_ALL=${PMU_ALL:-0}${DEFINES:+;$DEFINES}"
rm -rf "$out/build"
common=(-S "$ide" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$ide/riscv-gcc.cmake"
        -DCHIP=penguin26 -DCMAKE_PROJECT_INCLUDE="$here/dma_probe.cmake" -DDMA_PROBE_GEN="$out/gen"
        -DATLAS_MLIR_RUNTIME="$atlas/runtime" -DDMA_PROBE_DEFINES="$defines" -DDMA_PROBE_MAP="$out/dma_probe.map")
if [ "$platform" = CHIP ]; then
  [ "$pmu" = 1 ] || { echo "the TL100 CHIP route reads the tile PMU (PMU=1)"; exit 1; }
  PYTHONPATH="$atlas/python" BAREMETAL_IDE="$ide" python3 "$here/chip_platform.py" prepare "$out" | tee "$out/platform.log"
  flags=$(cat "$out/platform/flags")
  baud=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["receiver_baud"])' "$out/platform/settings.json")
  # deployment_link.objects configure flags
  cmake "${common[@]}" -G "Unix Makefiles" -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPLATFORM=CHIP -DRVV_TYPE=0 -DCMAKE_C_FLAGS="$flags" \
    -DCMAKE_ASM_FLAGS="$flags" -DPENGUIN26_EXIT_TOHOST=ON -DPENGUIN26_UART_BAUDRATE="$baud" \
    -DDMA_PROBE_PLATFORM_DIR="$out/platform" -DDMA_PROBE_IDE="$ide" -DDMA_PROBE_PMU_INCLUDE="$out/platform" \
    > "$out/configure.log" 2>&1 || { tail -30 "$out/configure.log"; exit 1; }
  if grep -q 'Manually-specified variables were not used' "$out/configure.log"; then
    echo "CMake reports unused variables; see $out/configure.log"; exit 1
  fi
else
  pmu_include=""
  if [ "$pmu" = 1 ]; then
    # The PMU headers are RTL sources (atlascc platforms/rtl-sources.json): read from the cache or the build archive.
    pmu_include=$out/pmu
    mkdir -p "$pmu_include"
    PYTHONPATH="$task/atlascc/src" python3 -c 'import sys; from atlascc.perf import platform as p
for n in ("tile_pmu.h", "pmu_mmio.h", "tile_pmu_platform.h"): open(f"{sys.argv[1]}/{n}", "w").write(p.source_text("pmu/" + n))' \
      "$pmu_include" || { echo "PMU headers not available: run atlascc perf platforms --fetch --rtl-archive TAR"; exit 1; }
  fi
  cmake "${common[@]}" -DPLATFORM="$platform" -DPENGUIN26_EXIT_TOHOST=OFF -DDMA_PROBE_PMU_INCLUDE="$pmu_include" \
    > "$out/configure.log" 2>&1 || { tail -30 "$out/configure.log"; exit 1; }
fi
cmake --build "$out/build" --target dma_probe -j 8 > "$out/build.log" 2>&1 || { tail -40 "$out/build.log"; exit 1; }
elf=$(find "$out/build" -maxdepth 1 -type f \( -name 'dma_probe.elf' -o -name 'dma_probe' \) | head -1)
cp "$elf" "$out/dma_probe.elf"
riscv64-unknown-elf-readelf -lS "$out/dma_probe.elf" > "$out/elf-layout.txt"
riscv64-unknown-elf-objdump -d "$out/dma_probe.elf" > "$out/dma_probe.dump"
(cd "$out" && sha256sum dma_probe.elf > dma_probe.elf.sha256)
if [ "$platform" = CHIP ]; then
  objs=$(find "$out/build/CMakeFiles/dma_probe.dir" -name '*.c.obj' | sort)
  PYTHONPATH="$atlas/python" python3 "$here/chip_platform.py" qualify "$out" "$out/dma_probe.elf" $objs \
    | tee "$out/qualify.log"
  # The workload in the shape the TL100 launcher stages (run.sh: workloads/p26-chip-<test>.json and
  # workloads/p26-chip-<test>/*.elf), copied from the image bundle's own p26-chip-pmu-check.json.
  template=$(dirname "$ATLAS_F2_PMU_PLATFORM")/sw/workloads/p26-chip-pmu-check.json
  rm -rf "$out/workloads" && mkdir -p "$out/workloads/p26-chip-dma-probe"
  cp "$out/dma_probe.elf" "$out/workloads/p26-chip-dma-probe/dma_probe.elf"
  python3 - "$template" "$out/workloads/p26-chip-dma-probe.json" <<'PY'
import json, sys
workload = json.load(open(sys.argv[1]))
workload.update(benchmark_name='p26-chip-dma-probe', common_bootbinary='dma_probe.elf')
json.dump(workload, open(sys.argv[2], 'x'), indent=2)
open(sys.argv[2], 'a').write('\n')
PY
fi
cat > "$out/build.json" <<EOF
{"platform": "$platform", "pmu": $pmu, "pmu_all": ${PMU_ALL:-0}, "bytes_per_case": $bytes,
 "defines": "$defines", "baremetal_ide": "$ide", "baremetal_ide_commit": "$(git -C "$ide" rev-parse HEAD 2>/dev/null || echo unknown)",
 "atlas_mlir": "$atlas", "atlas_mlir_commit": "$(git -C "$atlas" rev-parse HEAD 2>/dev/null || echo unknown)",
 "atlascc_commit": "$(git -C "$task/atlascc" rev-parse HEAD 2>/dev/null || echo unknown)",
 "pmu_platform": "$( [ "$platform" = CHIP ] && echo "$ATLAS_F2_PMU_PLATFORM" )",
 "gcc": "$(riscv64-unknown-elf-gcc --version | head -1)", "elf_sha256": "$(cut -d' ' -f1 "$out/dma_probe.elf.sha256")"}
EOF
ls -l "$out/dma_probe.elf"; cat "$out/dma_probe.elf.sha256"
