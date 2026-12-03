# Roofline gallery

Files under `docs/perf/results/` are written by `examples/perf/reproduce_results.sh`; they are not committed.
Eleven roofline plots, each made with the `atlascc perf` CLI or its Python API. The images are not kept in the
repository: `examples/perf/gallery/make_gallery.sh docs/perf/gallery` draws them (about 75 s), with each plot's
numbers as JSON beside it and the work and metrics files it read in `inputs/`. Set `TINYLLAMA_DEPLOY` (the Merlin
TL100 TinyLlama deployment) and `SMOLVLA_GRAPHS` (the atlas-mlir SmolVLA graphs) to count the deployed graphs; without
them the script uses the work files in [../results/work/](../results/work/) and skips plot 9. Hollow markers are
attainable bounds on the platform's primary DRAM roof, filled markers achieved rates; the kinds are defined in
[METHODOLOGY.md](../METHODOLOGY.md).

These are the commands the script runs, from the atlascc checkout. The `hf:` exports read
`$IN/TinyLlama-1.1B/config.json`, TinyLlama-1.1B's public config, which the script writes first.

```bash
export PYTHONPATH=examples/perf/gallery:examples/perf/tour:src MPLBACKEND=Agg
G=docs/perf/gallery IN=docs/perf/gallery/inputs
art() { python -m atlascc.perf artifacts path "$@"; }     # an artifact file in the store (artifacts/README.md)
```

## 1. Kernel sweep

How does the shape of a GEMM move its intensity, including M = 1 and sizes that are not multiples of 32?
`gallery_kernels:gemm_MxKxN` builds a GEMM of any shape.

```bash
for g in 32x32x32 33x100x77 1x2048x2048 8x2048x2048 32x2048x2048 100x2048x2048 512x2048x5632 2048x2048x2048; do
    python -m atlascc.perf intensity gallery_kernels:gemm_$g --level model -o $IN/gemm_$g.json
done
python -m atlascc.perf roofline --platform tl100 --traffic ideal \
    $IN/gemm_{32x32x32,33x100x77,1x2048x2048,8x2048x2048,32x2048x2048,100x2048x2048,512x2048x5632,2048x2048x2048}.json \
    --title 'GEMM sweep on TL100: M x K x N from one 32x32x32 tile to 2048^3 (attainable at ideal traffic)' \
    --data $G/01-kernel-gemm-sweep.json -o $G/01-kernel-gemm-sweep.png
```

## 2. Layer view

How far do fusion and VMEM capacity move one layer? The layers are a TinyLlama decoder layer and the SigLIP encoder
block that SmolVLA's vision tower runs.

```bash
python -m atlascc.perf intensity tour_kernels:decoder_layer --name 'TinyLlama decoder layer, 32 tokens' \
    --traffic ideal,unfused,vmem -o $IN/tinyllama-layer.json
python -m atlascc.perf intensity gallery_kernels:siglip_block --name 'SigLIP encoder block, 1024 tokens' \
    --traffic ideal,unfused,vmem -o $IN/siglip-block.json
python -m atlascc.perf roofline --platform tl100 --traffic ideal,unfused,vmem $IN/tinyllama-layer.json $IN/siglip-block.json \
    --title 'One layer on TL100: ideal (fused, unbounded VMEM), unfused (op by op) and 768 KiB VMEM-estimate traffic' \
    --data $G/02-layer-fusion-vmem.json -o $G/02-layer-fusion-vmem.png
```

## 3. Model phases

Where do the deployed TinyLlama and SmolVLA phases sit?

```bash
for phase in prefill decode; do
    python -m atlascc.perf intensity $TINYLLAMA_DEPLOY/deploy-source/$phase/model.pt2 --name tinyllama \
        --phase-label $phase --level op -o $IN/tinyllama-$phase.json
done
for phase in prefix denoise; do
    python -m atlascc.perf intensity $SMOLVLA_GRAPHS/$phase/model.pt2 --name smolvla --phase-label $phase \
        --level model -o $IN/smolvla-$phase.json
done
python -m atlascc.perf intensity examples/perf/workloads/smolvla-inference.json -o $IN/smolvla-inference.json
python -m atlascc.perf roofline --platform tl100 $IN/tinyllama-prefill.json $IN/tinyllama-decode.json \
    $IN/smolvla-prefix.json $IN/smolvla-denoise.json $IN/smolvla-inference.json \
    --title 'Deployed model phases on TL100: TinyLlama prefill and decode; SmolVLA prefix, one denoise step, inference' \
    --data $G/03-model-phases.json -o $G/03-model-phases.png
```

## 4. Batch sweep

How far does batch move TinyLlama decode at contexts 32 and 512?

```bash
for context in 32 512; do
    for b in 1 4 16 64; do
        python -m atlascc.perf intensity hf:$IN/TinyLlama-1.1B --phase decode --context $context --batch $b \
            --level model -o $IN/tinyllama-decode-c$context-b$b.json
    done
done
python - $IN $G/04-batch-sweep-decode <<'EOF'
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
```

## 5. Sequence sweep

How does prompt length move TinyLlama prefill?

```bash
for seq in 32 128 512; do
    python -m atlascc.perf intensity hf:$IN/TinyLlama-1.1B --phase prefill --seq $seq --level model \
        -o $IN/tinyllama-prefill-s$seq.json
done
python - $IN $G/05-sequence-sweep-prefill <<'EOF'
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
```

## 6. Platform comparison

What changes when the same workloads run on `tl100`, `npu-model` and `board`?

```bash
python -m atlascc.perf intensity examples/perf/workloads/smolvla-inference.json --scale-batch 64 \
    -o $IN/smolvla-inference-b64.json
for platform in tl100 npu-model board; do
    unit='FLOP/s'
    [ "$platform" = board ] && unit='FLOP/cycle: board clock unconfirmed, no DRAM roof'
    python -m atlascc.perf roofline --platform $platform --traffic ideal $IN/tinyllama-decode.json \
        $IN/tinyllama-prefill.json $IN/smolvla-inference.json $IN/smolvla-inference-b64.json \
        --title "The same workloads on $platform (ideal traffic; $unit)" \
        --data $G/06-platform-$platform.json -o $G/06-platform-$platform.png
done
```

## 7. Analytical against measured

How far are the measured TinyLlama TL100 run and the K32 and K64 kernels from their bounds? The device-traffic
point needs the Python API.

```bash
for k in 32 64; do
    python -m atlascc.perf intensity tour_kernels:k$k --level model --mxu mxu1 --name "K$k kernel" -o $IN/k$k-work.json
    python -m atlascc.perf utilization --platform tl100 --work $IN/k$k-work.json --measure "$(art k$k-matmul runs/tl100-20261201/receipt.json)" \
        -o $IN/k$k-metrics.json
done
python -m atlascc.perf compiled $TINYLLAMA_DEPLOY/f2-deployment/compiled --graphs $IN/tinyllama-prefill.json \
    $IN/tinyllama-decode.json -o $IN/tinyllama-compiled.json
TINYLLAMA_GRAPHS=$TINYLLAMA_DEPLOY/deploy-source python -m atlascc.perf intensity \
    examples/perf/workloads/tinyllama-tl100.json -o $IN/tinyllama-window.json
python -m atlascc.perf utilization --platform tl100 --work $IN/tinyllama-window.json --binary $IN/tinyllama-compiled.json \
    --measure "$(art tinyllama-tl100-tiles runs/tl100-20261202/uart.log)" -o $IN/tinyllama-run-metrics.json
python - $IN $G/07-analytical-vs-measured <<'EOF'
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
```

## 8. Simulated npu_model kernels

Where do the npu_model kernel programs run? Their metrics come from
`utilization --platform npu-model --measure X.stats.json`.

```bash
python -m atlascc.perf roofline --platform npu-model docs/perf/results/npu-model/*.metrics.json \
    --title 'npu_model kernel programs: simulated cycles and DMA bytes, issued MACs (filled = simulated)' \
    --data $G/08-npu-model-simulated.json -o $G/08-npu-model-simulated.png
```

## 9. Op-level hot spots

Which ops of TinyLlama decode hold the MACs, and where do they sit? Prefill is shown for contrast. The CLI has no
op-level roofline, so the snippet groups the node records that `intensity --level op` keeps (plot 3) and passes
them to `roofline.plot`.

```bash
python - $IN $G/09-op-hot-spots <<'EOF'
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
```
