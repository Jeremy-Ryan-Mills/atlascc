#!/usr/bin/env bash
# A tour of atlascc perf, end to end: kernel, layer and model intensity, a batch sweep, utilization from recorded
# TL100 runs (MFU, HFU, compute utilization, attainable, roofline efficiency), the compiled program and the trace of
# the TinyLlama run, a Markdown report, and rooflines.
#
#   examples/perf/tour/tour.sh OUT_DIR
#
# Needs torch, transformers and matplotlib in PYTHON (default: python) and nothing downloaded: the model steps build
# TinyLlama-1.1B from its public config, written to OUT_DIR. Optional inputs add the deployed Atlas graphs:
#   TINYLLAMA_DEPLOY  Merlin TL100 TinyLlama deployment (deploy-source/{prefill,decode}/model.pt2, f2-deployment/)
#   SMOLVLA_GRAPHS    atlas-mlir SmolVLA graphs ({prefix,denoise,action_decode}/model.pt2)
# Every JSON written carries a receipt; every number printed carries its kind (analytical, estimated, measured).
set -euo pipefail
OUT=${1:?usage: tour.sh OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PYTHON=${PYTHON:-python}
art() { "$PYTHON" -m atlascc.perf artifacts path "$@"; }   # an artifact file in the store (artifacts/README.md)
WORK=$ROOT/docs/perf/results/work     # written by examples/perf/reproduce_results.sh (not committed)
export PYTHONPATH="$HERE:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"     # tour_kernels and atlascc.perf
export MPLBACKEND=Agg
export PYTHONWARNINGS=${PYTHONWARNINGS:-ignore}    # torch's load-time warnings
mkdir -p "$OUT"

perf() { echo; echo "+ atlascc perf $*"; "$PYTHON" -m atlascc.perf "$@"; }
headline() { sed -n '1,/^all available/p' "$1"; }       # the headline and attainable blocks of a utilization run

echo '== platforms: peaks and roofs, verified against the RTL'
perf platforms

echo; echo '== 1. kernel: one GEMM and one attention, as pkg.mod:factory targets (examples/perf/tour/tour_kernels.py)'
perf intensity tour_kernels:matmul --level op -o "$OUT/kernel-matmul.json"
perf intensity tour_kernels:sdpa --level op -o "$OUT/kernel-sdpa.json"

echo; echo '== 2. layer: one Llama decoder layer, bytes per layer under every traffic model'
perf intensity tour_kernels:decoder_layer --level layer --traffic ideal,unfused,vmem -o "$OUT/layer-decoder.json"

echo; echo '== 3. model: TinyLlama-1.1B prefill and decode (hf: target from a config, random weights)'
CONFIG=$OUT/TinyLlama-1.1B-Chat-v1.0
mkdir -p "$CONFIG"
cat > "$CONFIG/config.json" <<'EOF'
{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 2048, "intermediate_size": 5632,
 "num_hidden_layers": 22, "num_attention_heads": 32, "num_key_value_heads": 4, "vocab_size": 32000,
 "max_position_embeddings": 2048, "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "hidden_act": "silu",
 "tie_word_embeddings": false, "torch_dtype": "bfloat16"}
EOF
perf intensity "hf:$CONFIG" --phase prefill --seq 128 --level model -o "$OUT/model-tinyllama-prefill.json"
perf intensity "hf:$CONFIG" --phase decode --context 512 --level layer -o "$OUT/model-tinyllama-decode.json"
if [ -n "${TINYLLAMA_DEPLOY:-}" ]; then
    for phase in prefill decode; do
        perf intensity "$TINYLLAMA_DEPLOY/deploy-source/$phase/model.pt2" --name tinyllama --phase-label "$phase" \
            --level op -o "$OUT/deployed-tinyllama-$phase.json"
    done
fi
if [ -n "${SMOLVLA_GRAPHS:-}" ]; then
    perf intensity "$ROOT/examples/perf/workloads/smolvla-inference.json" --traffic ideal,unfused,vmem \
        -o "$OUT/deployed-smolvla-inference.json"
fi

echo; echo '== 4. batch: TinyLlama decode exported at B = 1, 4, 16, 64 (weights amortize, KV cache and activations scale)'
cp "$OUT/model-tinyllama-decode.json" "$OUT/batch-tinyllama-decode-b1.json"
for b in 4 16 64; do
    perf intensity "hf:$CONFIG" --phase decode --context 512 --batch "$b" --level model \
        -o "$OUT/batch-tinyllama-decode-b$b.json"
done
echo; echo '# the same batch derived from the batch-1 graph (batch_scaled): it matches the B = 4 export'
perf intensity "hf:$CONFIG" --phase decode --context 512 --scale-batch 4 --level model \
    -o "$OUT/batch-tinyllama-decode-b4-scaled.json"

echo; echo '== 5. utilization of recorded TL100 runs'
echo '# K32 kernel receipt with the work of its GEMM: MFU measured, HFU estimated (assumed placement)'
perf intensity tour_kernels:k32 --level model --mxu mxu1 -o "$OUT/k32-work.json"
perf utilization --platform tl100 --work "$OUT/k32-work.json" --measure "$(art k32-matmul runs/tl100-20261201/receipt.json)" \
    -o "$OUT/k32-metrics.json" > "$OUT/k32-utilization.txt"
headline "$OUT/k32-utilization.txt"
TL_WORK=$WORK/tinyllama-tl100-window.json
[ -f "$TL_WORK" ] || TL_WORK=$ROOT/tests/fixtures/perf/tinyllama-tl100-window.work.json   # the same counts, kept for the tests
if [ -n "${TINYLLAMA_DEPLOY:-}" ]; then
    TL_WORK=$OUT/tinyllama-tl100-window.json
    TINYLLAMA_GRAPHS=$TINYLLAMA_DEPLOY/deploy-source perf intensity "$ROOT/examples/perf/workloads/tinyllama-tl100.json" -o "$TL_WORK" > /dev/null
fi
if [ -f "$TL_WORK" ]; then
    echo '# the whole TinyLlama run (UART log) with its work file'
    perf utilization --platform tl100 --work "$TL_WORK" --measure "$(art tinyllama-tl100-tiles runs/tl100-20261202/uart.log)" \
        -o "$OUT/tinyllama-run-metrics.json" > "$OUT/tinyllama-run-utilization.txt"
    headline "$OUT/tinyllama-run-utilization.txt"
else
    echo '# skipping the TinyLlama run: set TINYLLAMA_DEPLOY or run examples/perf/reproduce_results.sh first'
fi
if [ -n "${TINYLLAMA_DEPLOY:-}" ]; then
    echo '# the compiled deployment: issued work, launches checked against the graphs and each call against program.json'
    perf compiled "$TINYLLAMA_DEPLOY/f2-deployment/compiled" --graphs "$OUT/deployed-tinyllama-prefill.json" \
        "$OUT/deployed-tinyllama-decode.json" --program "$TINYLLAMA_DEPLOY/f2-deployment/program.json" \
        -o "$OUT/tinyllama-compiled.json" | tail -2
    echo '# per-window rates of the region-traced run'
    perf utilization "$TINYLLAMA_DEPLOY/f2-deployment/compiled" "$(art tinyllama-tl100-tiles runs/tl100-20261202/uart.log)" \
        --trace --program "$TINYLLAMA_DEPLOY/f2-deployment/program.json" \
        --graphs "$TINYLLAMA_DEPLOY/deploy-source/prefill/model.pt2" "$TINYLLAMA_DEPLOY/deploy-source/decode/model.pt2" \
        -o "$OUT/tinyllama-trace.json" > "$OUT/tinyllama-trace.txt"
    tail -5 "$OUT/tinyllama-trace.txt"
fi
perf utilization "$OUT/k32-metrics.json" $( [ -f "$OUT/tinyllama-run-metrics.json" ] && echo "$OUT/tinyllama-run-metrics.json" ) --markdown > "$OUT/report.md"
echo "report: $OUT/report.md"

echo; echo '== 6. rooflines: analytical points (hollow), measured points (filled), batch sweep'
perf roofline --platform tl100 "$OUT/kernel-matmul.json" "$OUT/kernel-sdpa.json" "$OUT/layer-decoder.json" \
    "$OUT/model-tinyllama-prefill.json" "$OUT/model-tinyllama-decode.json" \
    --data "$OUT/roofline-analytical-tl100.json" -o "$OUT/roofline-analytical-tl100.png"
for platform in tl100 npu-model; do
    perf roofline --platform "$platform" --traffic ideal,vmem "$OUT"/batch-tinyllama-decode-b{1,4,16,64}.json \
        --title "TinyLlama decode, context 512, batch 1-64: $platform" \
        --data "$OUT/roofline-batch-$platform.json" -o "$OUT/roofline-batch-$platform.png"
done
perf roofline --platform tl100 "$OUT/k32-work.json" "$OUT/k32-metrics.json" \
    $( [ -f "$OUT/tinyllama-run-metrics.json" ] && echo "$TL_WORK $OUT/tinyllama-run-metrics.json" ) --data "$OUT/roofline-measured-tl100.json" -o "$OUT/roofline-measured-tl100.png"

echo; echo "done: $OUT"
