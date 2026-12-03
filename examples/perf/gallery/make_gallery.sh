#!/usr/bin/env bash
# A gallery of roofline plots, each made with the public atlascc perf CLI or Python API. docs/perf/gallery/README.md
# lists every command; the images are not kept in the repository.
#
#   examples/perf/gallery/make_gallery.sh OUT_DIR
#
# Writes OUT_DIR/NN-name.png and, for each plot, its roofline numbers OUT_DIR/NN-name.json (points, roofs, ridges;
# with a receipt). The work and metrics files the plots read go to OUT_DIR/inputs/, each with the table the
# command printed (.txt). Takes about 75 s on a 32-core host; nothing is downloaded.
#
# Environment:
#   PYTHON            interpreter with torch, transformers and matplotlib (default: python)
#   TINYLLAMA_DEPLOY  Merlin TL100 TinyLlama deployment (deploy-source/{prefill,decode}/model.pt2, f2-deployment/compiled)
#   SMOLVLA_GRAPHS    atlas-mlir SmolVLA graphs ({prefix,denoise,action_decode}/model.pt2)
#   JOBS              Hugging Face exports run in parallel (default 4; each takes about 25 s and 3 GB of memory)
# Without TINYLLAMA_DEPLOY or SMOLVLA_GRAPHS the work files in docs/perf/results/work (written by reproduce_results.sh from the same graphs,
# counted by examples/perf/reproduce_results.sh) are copied in instead, and plot 09 (op level) is skipped.
set -euo pipefail
OUT=${1:?usage: make_gallery.sh OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-4}
art() { "$PYTHON" -m atlascc.perf artifacts path "$@"; }   # an artifact file in the store (artifacts/README.md)
RESULTS=$ROOT/docs/perf/results
IN=$OUT/inputs
export PYTHONPATH="$HERE:$ROOT/examples/perf/tour:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"   # factories, atlascc.perf
export MPLBACKEND=Agg
export PYTHONWARNINGS=${PYTHONWARNINGS:-ignore}    # torch's load-time warnings
mkdir -p "$IN"
start=$SECONDS

perf() { echo "+ atlascc perf $*" >&2; "$PYTHON" -m atlascc.perf "$@"; }
count() { local name=$1; shift; perf intensity "$@" -o "$IN/$name.json" > "$IN/$name.txt"; }   # work file + table

echo '== inputs: TinyLlama-1.1B from its public config (random weights; counts do not depend on them)'
CONFIG=$IN/TinyLlama-1.1B
mkdir -p "$CONFIG"
cat > "$CONFIG/config.json" <<'EOF'
{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 2048, "intermediate_size": 5632,
 "num_hidden_layers": 22, "num_attention_heads": 32, "num_key_value_heads": 4, "vocab_size": 32000,
 "max_position_embeddings": 2048, "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "hidden_act": "silu",
 "tie_word_embeddings": false, "torch_dtype": "bfloat16"}
EOF

# The Hugging Face exports (plots 04 and 05) are the slow part: run them in JOBS background lanes while the rest
# is counted. Each line is one `atlascc perf intensity hf:$CONFIG ... --level model` command.
HF=(
    "tinyllama-decode-c32-b1 --phase decode --context 32 --batch 1"
    "tinyllama-decode-c32-b4 --phase decode --context 32 --batch 4"
    "tinyllama-decode-c32-b16 --phase decode --context 32 --batch 16"
    "tinyllama-decode-c32-b64 --phase decode --context 32 --batch 64"
    "tinyllama-decode-c512-b1 --phase decode --context 512 --batch 1"
    "tinyllama-decode-c512-b4 --phase decode --context 512 --batch 4"
    "tinyllama-decode-c512-b16 --phase decode --context 512 --batch 16"
    "tinyllama-decode-c512-b64 --phase decode --context 512 --batch 64"
    "tinyllama-prefill-s32 --phase prefill --seq 32"
    "tinyllama-prefill-s128 --phase prefill --seq 128"
    "tinyllama-prefill-s512 --phase prefill --seq 512"
)
lanes=()
for lane in $(seq 0 $((JOBS - 1))); do
    (
        for i in "${!HF[@]}"; do
            [ $((i % JOBS)) -eq "$lane" ] || continue
            read -r -a job <<< "${HF[$i]}"
            count "${job[0]}" "hf:$CONFIG" "${job[@]:1}" --level model 2> "$IN/${job[0]}.log" \
                || { cat "$IN/${job[0]}.log" >&2; exit 1; }
            rm "$IN/${job[0]}.log"
        done
    ) &
    lanes+=($!)
done

echo '== inputs: kernels and layers (examples/perf/gallery/gallery_kernels.py, examples/perf/tour/tour_kernels.py)'
GEMMS=(32x32x32 33x100x77 1x2048x2048 8x2048x2048 32x2048x2048 100x2048x2048 512x2048x5632 2048x2048x2048)
gemm_files=()
for g in "${GEMMS[@]}"; do
    count "gemm_$g" "gallery_kernels:gemm_$g" --level model
    gemm_files+=("$IN/gemm_$g.json")
done
count tinyllama-layer tour_kernels:decoder_layer --name 'TinyLlama decoder layer, 32 tokens' --traffic ideal,unfused,vmem
count siglip-block gallery_kernels:siglip_block --name 'SigLIP encoder block, 1024 tokens' --traffic ideal,unfused,vmem
for k in 32 64; do
    count "k$k-work" "tour_kernels:k$k" --level model --mxu mxu1 --name "K$k kernel"
done

echo '== inputs: deployed TinyLlama and SmolVLA graphs'
if [ -n "${TINYLLAMA_DEPLOY:-}" ]; then
    for phase in prefill decode; do
        count "tinyllama-$phase" "$TINYLLAMA_DEPLOY/deploy-source/$phase/model.pt2" --name tinyllama \
            --phase-label "$phase" --level op
    done
    perf compiled "$TINYLLAMA_DEPLOY/f2-deployment/compiled" --graphs "$IN/tinyllama-prefill.json" \
        "$IN/tinyllama-decode.json" -o "$IN/tinyllama-compiled.json" > /dev/null
    TINYLLAMA_GRAPHS=$TINYLLAMA_DEPLOY/deploy-source count tinyllama-window "$ROOT/examples/perf/workloads/tinyllama-tl100.json"
else
    echo '# TINYLLAMA_DEPLOY unset: work files from reproduce_results.sh (docs/perf/results/work); plot 09 needs the graphs'
    [ -d "$RESULTS/work" ] || { echo 'docs/perf/results/work is missing: run examples/perf/reproduce_results.sh or set TINYLLAMA_DEPLOY and SMOLVLA_GRAPHS' >&2; exit 1; }
    cp "$RESULTS/work/tinyllama-tl100-prefill.json" "$IN/tinyllama-prefill.json"
    cp "$RESULTS/work/tinyllama-tl100-decode.json" "$IN/tinyllama-decode.json"
    cp "$RESULTS/work/tinyllama-tl100-window.json" "$IN/tinyllama-window.json"
fi
if [ -n "${SMOLVLA_GRAPHS:-}" ]; then
    for phase in prefix denoise; do
        count "smolvla-$phase" "$SMOLVLA_GRAPHS/$phase/model.pt2" --name smolvla --phase-label "$phase" --level model
    done
    count smolvla-inference "$ROOT/examples/perf/workloads/smolvla-inference.json"
    count smolvla-inference-b64 "$ROOT/examples/perf/workloads/smolvla-inference.json" --scale-batch 64
else
    echo '# SMOLVLA_GRAPHS unset: work files from reproduce_results.sh (docs/perf/results/work)'
    for name in prefix denoise; do cp "$RESULTS/work/smolvla-$name.json" "$IN/smolvla-$name.json"; done
    cp "$RESULTS/work/smolvla-inference-b1.json" "$IN/smolvla-inference.json"
    cp "$RESULTS/work/smolvla-inference-b64.json" "$IN/smolvla-inference-b64.json"
fi

echo '== inputs: measured TL100 windows (the recorded runs of artifacts/)'
for k in 32 64; do
    perf utilization --platform tl100 --work "$IN/k$k-work.json" --measure "$(art k$k-matmul runs/tl100-20261201/receipt.json)" \
        -o "$IN/k$k-metrics.json" > "$IN/k$k-metrics.txt"
done
compiled=()
[ -f "$IN/tinyllama-compiled.json" ] && compiled=(--binary "$IN/tinyllama-compiled.json")
perf utilization --platform tl100 --work "$IN/tinyllama-window.json" ${compiled[@]+"${compiled[@]}"} \
    --measure "$(art tinyllama-tl100-tiles runs/tl100-20261202/uart.log)" -o "$IN/tinyllama-run-metrics.json" > "$IN/tinyllama-run-metrics.txt"

echo '== 01 kernel sweep: GEMM shape moves intensity'
perf roofline --platform tl100 --traffic ideal "${gemm_files[@]}" \
    --title 'GEMM sweep on TL100: M x K x N from one 32x32x32 tile to 2048^3 (attainable at ideal traffic)' \
    --data "$OUT/01-kernel-gemm-sweep.json" -o "$OUT/01-kernel-gemm-sweep.png"

echo '== 02 layer view: fusion and VMEM capacity'
perf roofline --platform tl100 --traffic ideal,unfused,vmem "$IN/tinyllama-layer.json" "$IN/siglip-block.json" \
    --title 'One layer on TL100: ideal (fused, unbounded VMEM), unfused (op by op) and 768 KiB VMEM-estimate traffic' \
    --data "$OUT/02-layer-fusion-vmem.json" -o "$OUT/02-layer-fusion-vmem.png"

echo '== 03 model phases'
perf roofline --platform tl100 "$IN/tinyllama-prefill.json" "$IN/tinyllama-decode.json" "$IN/smolvla-prefix.json" \
    "$IN/smolvla-denoise.json" "$IN/smolvla-inference.json" \
    --title 'Deployed model phases on TL100: TinyLlama prefill and decode; SmolVLA prefix, one denoise step, inference' \
    --data "$OUT/03-model-phases.json" -o "$OUT/03-model-phases.png"

echo '== 06 platform comparison: the same workloads on tl100, npu-model and board'
for platform in tl100 npu-model board; do
    unit='FLOP/s'
    [ "$platform" = board ] && unit='FLOP/cycle: board clock unconfirmed, no DRAM roof'
    perf roofline --platform "$platform" --traffic ideal "$IN/tinyllama-decode.json" "$IN/tinyllama-prefill.json" \
        "$IN/smolvla-inference.json" "$IN/smolvla-inference-b64.json" \
        --title "The same workloads on $platform (ideal traffic; $unit)" \
        --data "$OUT/06-platform-$platform.json" -o "$OUT/06-platform-$platform.png"
done

echo '== 08 simulated: npu_model kernel runs (issued MACs; no work file)'
perf roofline --platform npu-model "$RESULTS"/npu-model/*.metrics.json \
    --title 'npu_model kernel programs: simulated cycles and DMA bytes, issued MACs (filled = simulated)' \
    --data "$OUT/08-npu-model-simulated.json" -o "$OUT/08-npu-model-simulated.png"

echo '== 07 analytical against measured: TinyLlama TL100 run, K32 and K64 kernels (Python API: device-traffic point)'
"$PYTHON" - "$IN" "$OUT/07-analytical-vs-measured" <<'EOF'
import json, sys
from atlascc.perf import platform, receipt, roofline
inputs, out = sys.argv[1], sys.argv[2]
load = lambda name: json.load(open(f'{inputs}/{name}.json'))
window, run = load('tinyllama-window'), load('tinyllama-run-metrics')
label = 'TinyLlama TL100 run'
points = roofline.points_from_work(window, window['traffic'], label, models=('ideal',))
census = run['census']                                                       # placement of the compiled deployment
points.append({'label': label, 'traffic': 'device', 'kind': 'theoretical',  # DMA traffic the placement implies
               'intensity': 2 * census['W_device'] / census['Q_device'], 'batch': window['workload'].get('batch')})
points += roofline.points_from_metrics(run, label)                           # measured: UART log cycles, PMU bytes
for k in ('k32', 'k64'):
    work, metrics = load(f'{k}-work'), load(f'{k}-metrics')
    points += roofline.points_from_work(work, work['traffic'], f'{k.upper()} kernel', models=('ideal',))
    for p in roofline.points_from_metrics(metrics, f'{k.upper()} kernel'):    # measured cycles and DMA bytes (receipt)
        p['kind'] = metrics['metrics']['intensity.measured']['kind']         # 'estimated': no compiled program, placement assumed
        points.append(p)
data = roofline.plot(platform.load('tl100'), points, out + '.png',
                     title='Analytical against measured on TL100: hollow = attainable bound, star = measured rate')
receipt.write(out + '.json', receipt.stamp(data, [f'{inputs}/{n}.json' for n in (
    'tinyllama-window', 'tinyllama-run-metrics', 'k32-work', 'k32-metrics', 'k64-work', 'k64-metrics')], 'make_gallery.sh 07'))
EOF

if [ -n "${TINYLLAMA_DEPLOY:-}" ]; then
echo '== 09 op-level hot spots: the largest matmul ops of TinyLlama decode and prefill (Python API: node records)'
"$PYTHON" - "$IN" "$OUT/09-op-hot-spots" <<'EOF'
import json, sys
from atlascc.perf import platform, receipt, roofline
inputs, out = sys.argv[1], sys.argv[2]
points, files = [], []
for phase in ('decode', 'prefill'):
    files.append(f'{inputs}/tinyllama-{phase}.json')
    work = json.load(open(files[-1]))                # intensity ... --level op keeps every node record
    groups = {}
    for n in work['nodes']:
        if n['macs']:                                # matmul-class ops, grouped by op and M x K x N
            key = (n['op'], 'x'.join(str(n['gemms'][0][d]) for d in 'mkn'))
            g = groups.setdefault(key, {'macs': 0, 'bytes': 0, 'ops': 0, 'roles': set()})
            g['macs'] += n['macs']
            g['bytes'] += n['in_bytes'] + n['out_bytes']    # each op as a standalone kernel (the unfused definition)
            g['ops'] += 1
            g['roles'].add(n['scope'].rsplit('.', 1)[-1])   # q_proj, mlp.down_proj -> down_proj, ...
    for (op, shape), g in sorted(groups.items(), key=lambda kv: -kv[1]['macs'])[:4]:
        share = g['macs'] / work['totals']['macs']
        points.append({'label': f'{phase} {"/".join(sorted(g["roles"]))} {shape} x{g["ops"]}: {share:.0%} of MACs',
                       'traffic': 'unfused', 'kind': 'estimated', 'intensity': 2 * g['macs'] / g['bytes'],
                       'flops': 2 * g['macs'], 'bytes': g['bytes']})
data = roofline.plot(platform.load('tl100'), points, out + '.png',
                     title='TinyLlama (deployed graphs) on TL100: the four largest matmul shapes per phase, each a standalone kernel')
receipt.write(out + '.json', receipt.stamp(data, files, 'make_gallery.sh 09'))
EOF
else
    echo '== 09 skipped: op-level points need node records (set TINYLLAMA_DEPLOY)'
fi

echo '== waiting for the Hugging Face exports'
for pid in "${lanes[@]}"; do wait "$pid"; done

echo '== 04 batch sweep: TinyLlama decode at context 32 and 512, B = 1 to 64 (Python API: one label per context)'
"$PYTHON" - "$IN" "$OUT/04-batch-sweep-decode" <<'EOF'
import json, sys
from atlascc.perf import platform, receipt, roofline
inputs, out = sys.argv[1], sys.argv[2]
points, files = [], []
for context in (32, 512):
    for batch in (1, 4, 16, 64):
        files.append(f'{inputs}/tinyllama-decode-c{context}-b{batch}.json')
        work = json.load(open(files[-1]))
        points += roofline.points_from_work(work, work['traffic'], f'TinyLlama decode, context {context}', models=('ideal',))
data = roofline.plot(platform.load('tl100'), points, out + '.png',
                     title='TinyLlama decode on TL100: batch 1 to 64 at context 32 and 512 (ideal traffic)')
receipt.write(out + '.json', receipt.stamp(data, files, 'make_gallery.sh 04'))
EOF

echo '== 05 sequence sweep: TinyLlama prefill at 32, 128 and 512 tokens (Python API: one label per length)'
"$PYTHON" - "$IN" "$OUT/05-sequence-sweep-prefill" <<'EOF'
import json, sys
from atlascc.perf import platform, receipt, roofline
inputs, out = sys.argv[1], sys.argv[2]
points, files = [], []
for seq in (32, 128, 512):
    files.append(f'{inputs}/tinyllama-prefill-s{seq}.json')
    work = json.load(open(files[-1]))
    points += roofline.points_from_work(work, work['traffic'], f'TinyLlama prefill, {seq} tokens')
data = roofline.plot(platform.load('tl100'), points, out + '.png',
                     title='TinyLlama prefill on TL100: 32, 128 and 512 tokens (ideal and VMEM-estimate traffic)')
receipt.write(out + '.json', receipt.stamp(data, files, 'make_gallery.sh 05'))
EOF

echo; echo "done in $((SECONDS - start)) s: $OUT"
