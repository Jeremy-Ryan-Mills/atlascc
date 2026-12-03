#!/usr/bin/env bash
# Regenerate docs/perf/results from the model graphs and the recorded runs.
#
# Inputs (environment). The values used for the committed results are noted after each:
#   TINYLLAMA_CONFIG   HF config dir of TinyLlama-1.1B-Chat (rev fe8a4ea1)
#   TINYLLAMA_DEPLOY   Merlin TL100 TinyLlama deployment: out/experiments/atlas/tl100/tinyllama-cpu-order
#                      (needs deploy-source/{prefill,decode}/model.pt2, f2-deployment/program.json)
#   TINYLLAMA_COMPILED its compiled/ directory (default: the tinyllama-tl100-tiles artifact's, from the artifact store)
#   TINYLLAMA_UART     UART log of the TL100 run of that deployment (default: the artifact run's uart.log; region-traced)
#   SMOLVLA_GRAPHS     atlas-mlir out/merlin-full-model/smolvla/graphs ({prefix,denoise,action_decode}/model.pt2)
#   TL100_RECEIPTS     space-separated TL100 kernel receipts, each RECEIPT=COMPILED (default: the K32 and K64 artifact
#                      runs with their compiled programs)
#   NPU_MODEL_STATS    directory of atlas.perf.npu_model JSON written by examples/perf/npu_model_stats.py
#   ATLAS_TORCHAO_SRC  atlas-torchao src/ (optional: registers the atlas:: ops; a fake-op fallback exists)
#   PYTHON             interpreter with torch, transformers and matplotlib
set -euo pipefail
OUT=${1:-docs/perf/results}
PYTHON=${PYTHON:-python}
: "${TINYLLAMA_CONFIG:?}" "${TINYLLAMA_DEPLOY:?}" "${SMOLVLA_GRAPHS:?}"
art() { "$PYTHON" -m atlascc.perf artifacts path "$@"; }   # an artifact file in the store (artifacts/README.md)
TINYLLAMA_COMPILED=${TINYLLAMA_COMPILED:-$(art tinyllama-tl100-tiles compiled)}
TINYLLAMA_UART=${TINYLLAMA_UART:-$(art tinyllama-tl100-tiles runs/tl100-20261202/uart.log)}
TL100_RECEIPTS=${TL100_RECEIPTS:-"$(art k32-matmul runs/tl100-20261201/receipt.json)=$(art k32-matmul compiled) $(art k64-matmul runs/tl100-20261201/receipt.json)=$(art k64-matmul compiled)"}
mkdir -p "$OUT"

"$PYTHON" examples/perf/characterize.py \
    --tinyllama-config "$TINYLLAMA_CONFIG" \
    --tinyllama-graphs "$TINYLLAMA_DEPLOY/deploy-source" \
    --tinyllama-compiled "$TINYLLAMA_COMPILED" \
    --tinyllama-program "$TINYLLAMA_DEPLOY/f2-deployment/program.json" \
    --tinyllama-run "$TINYLLAMA_UART" \
    --smolvla-graphs "$SMOLVLA_GRAPHS" \
    --receipt $TL100_RECEIPTS \
    -o "$OUT"

if [ -n "${TINYLLAMA_UART:-}" ]; then
    "$PYTHON" -m atlascc.perf utilization "$TINYLLAMA_COMPILED" "$TINYLLAMA_UART" --trace \
        --program "$TINYLLAMA_DEPLOY/f2-deployment/program.json" \
        --graphs "$TINYLLAMA_DEPLOY/deploy-source/prefill/model.pt2" "$TINYLLAMA_DEPLOY/deploy-source/decode/model.pt2" \
        -o "$OUT/tinyllama-trace.json" > "$OUT/tinyllama-trace.txt"
fi

if [ -n "${NPU_MODEL_STATS:-}" ]; then
    mkdir -p "$OUT/npu-model"
    for stats in "$NPU_MODEL_STATS"/*.json; do
        name=$(basename "$stats" .json)
        cp "$stats" "$OUT/npu-model/$name.stats.json"
        "$PYTHON" -m atlascc.perf utilization --platform npu-model --measure "$stats" \
            -o "$OUT/npu-model/$name.metrics.json" > /dev/null
    done
fi
echo "$OUT"
