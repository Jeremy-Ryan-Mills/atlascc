"""DRAM traffic of a counted FX graph under three models, from counted to estimated.

All three use the bytes `workload.analyze()` assigned to each tensor (dtype policy included):

- `compulsory` (counted, Q_compulsory): every weight, buffer and graph input is read once (a gather, slice or other
  view reads only its part; distinct parts add up to at most the whole tensor) and every graph output and state
  mutation computed by the graph is written once (an input returned as is costs nothing). This is the minimum any
  schedule can achieve with an unbounded VMEM. A multi-phase window sums its phases (`compulsory_per_phase`,
  `models.combine`): each phase reads its stored tensors again.
- `unfused` (estimated, Q_unfused): every compute or copy node reads all of its inputs from DRAM and
  writes its output to DRAM. Views are free. This is the traffic of an op-by-op execution.
- `vmem_estimate` (estimated, Q_vmem_estimate): a capacity-aware layer schedule against a VMEM budget (default: the
  compiler's data window, `default_budget()`). Within a layer (`workload.layer_of`), intermediates stay on chip while
  they fit; when they do not, the live intermediate needed furthest in the future spills (Belady: written
  once, read again at each later use), see `_spill`. Layer inputs and outputs cross DRAM once. A GEMM whose
  operands do not fit re-reads one of them: the better of keeping A row blocks resident (B re-read per block) and keeping B
  column blocks resident (A re-read per block), see `_gemm_restream`. For work derived from batch 1
  (`models.scale_batch`) it is at most B times the batch-1 estimate: running the samples one after another is a
  schedule too.

Each model also reports `layers`: its bytes per layer (`workload.layer_of`), which add up to the whole-graph
total. The models attribute bytes differently: `compulsory` charges a stored tensor to the layer that reads it first
(once for the graph) and an output to the layer that writes it; `vmem_estimate` charges every layer the stored
tensors it reads (a weight shared by two layers is charged to both); `unfused` charges each node's reads and writes to its layer.

Measured traffic (Q_pmu) is not computed here: it is the PMU's `dma.read.bytes_completed` plus
`dma.write.bytes_completed` (see `metrics.py`).
"""

import functools
from collections import OrderedDict, defaultdict

KINDS = {'compulsory': 'counted', 'unfused': 'estimated', 'vmem_estimate': 'estimated'}
DEFINITIONS = {
    'compulsory': 'compulsory: weights, buffers and graph inputs read once (gathers read the rows they return); '
             'outputs and state mutations written once',
    'unfused': 'every compute or copy node reads its inputs from DRAM and writes its output to DRAM; views free',
    'vmem_estimate': 'layer-fused schedule within a VMEM budget: intermediates on chip, Belady spill when they do not '
            'fit, layer inputs/outputs once, and each GEMM re-reads the cheaper operand once per resident block of the other',
}
STORAGE = ('parameter', 'buffer', 'constant', 'input')


def _compute_nodes(work):
    return [n for n in work['nodes'] if n['class'] not in ('view', 'create')]


def compulsory(work):
    tensors = work['tensors']
    parts = defaultdict(list)
    for node in _compute_nodes(work):
        for name, size in node.get('reads', {}).items():
            if tensors.get(name, {}).get('kind') in STORAGE:
                parts[name].append(size)
    # A tensor read whole by any node costs its size once. Partial reads (slices, gathered rows) are taken to be
    # disjoint parts, capped at the tensor's size.
    read = {name: tensors[name]['bytes'] if max(sizes) >= tensors[name]['bytes'] else min(tensors[name]['bytes'],
                                                                                          sum(sizes))
            for name, sizes in parts.items()}
    # An output that is a stored tensor (a graph input or weight returned as is, or a view of one) is already in
    # DRAM: nothing writes it.
    written = {o['name']: o['bytes'] for o in work['outputs'] if tensors.get(o['name'], {}).get('kind') not in STORAGE}
    weights = sum(v for k, v in read.items() if tensors[k]['kind'] != 'input')
    inputs = sum(v for k, v in read.items() if tensors[k]['kind'] == 'input')
    # Per layer: a stored tensor's bytes go to the layer of its first reader, an output's to the layer that produced
    # it, so the layers add up to the whole-graph Q_compulsory.
    first_reader, producer = {}, {n['name']: n['layer'] for n in work['nodes']}
    for node in _compute_nodes(work):
        for name in node.get('reads', {}):
            first_reader.setdefault(name, node['layer'])
    layers = _layer_table(work)
    for name, size in read.items():
        layers[first_reader[name]]['read_bytes'] += size
    for name, size in written.items():
        layers.setdefault(producer.get(name, '(graph)'), {'read_bytes': 0, 'write_bytes': 0})['write_bytes'] += size
    return {'bytes': sum(read.values()) + sum(written.values()), 'read_bytes': sum(read.values()),
            'write_bytes': sum(written.values()), 'weight_bytes': weights, 'input_bytes': inputs,
            'kind': KINDS['compulsory'], 'definition': DEFINITIONS['compulsory'], 'layers': _close(layers)}


def _layer_table(work):
    return OrderedDict((n['layer'], {'read_bytes': 0, 'write_bytes': 0}) for n in _compute_nodes(work))


def _close(layers):
    for entry in layers.values():
        entry['bytes'] = entry['read_bytes'] + entry['write_bytes']
    return layers


def unfused(work):
    read = write = 0
    layers = _layer_table(work)
    for node in _compute_nodes(work):
        node_read = sum(node.get('reads', {}).values())
        read += node_read
        write += node['out_bytes']
        layers[node['layer']]['read_bytes'] += node_read
        layers[node['layer']]['write_bytes'] += node['out_bytes']
    # A created tensor (zeros, arange, *_like) is written once, op by op, before its readers load it.
    for node in work['nodes']:
        if node['class'] == 'create' and node.get('out_bytes'):
            write += node['out_bytes']
            layers.setdefault(node['layer'], {'read_bytes': 0, 'write_bytes': 0})['write_bytes'] += node['out_bytes']
    return {'bytes': read + write, 'read_bytes': read, 'write_bytes': write, 'kind': KINDS['unfused'],
            'definition': DEFINITIONS['unfused'], 'layers': _close(layers)}


def _gemm_restream(work, node, budget):
    """Extra DRAM bytes a GEMM needs beyond reading A, B and writing C once, for the better of two schedules.

    Atlas accumulates over K inside the MXU accumulators, so VMEM only has to hold one operand block:
    (a) A-resident: m_b rows of A stay in VMEM while all of B streams past, so B is read ceil(M / m_b) times;
    (b) B-resident: n_b columns of B stay while all of A streams past, so A is read ceil(N / n_b) times.
    Blocks are multiples of the MXU tile and are sized in the MXU operand format (E4M3, 1 B per element,
    `MxuParams.inputFmt`); re-reads are charged at the operands' stored DRAM size. Batched GEMMs (attention,
    grouped convolution) are treated per batch item."""
    tensors = work['tensors']
    tile_m, _, tile_n = work['tile']
    reads = node.get('reads', {})
    extra = 0
    for gemm in node.get('gemms', []):
        if gemm.get('opaque') or not gemm['m'] or not gemm['batch'] or not gemm['k']:
            continue
        batch = gemm['batch']

        def stored(name, elements):
            return reads.get(name, tensors[name]['bytes']) / batch if name in tensors else elements

        a_item = stored(gemm.get('a'), gemm['m'] * gemm['k'])
        b_item = stored(gemm.get('b'), gemm['k'] * gemm['n'])
        m_b = max(tile_m, (budget // gemm['k']) // tile_m * tile_m)
        n_b = max(tile_n, (budget // gemm['k']) // tile_n * tile_n)
        a_resident = (-(-gemm['m'] // m_b) - 1) * b_item
        b_resident = (-(-gemm['n'] // n_b) - 1) * a_item
        extra += batch * min(a_resident, b_resident)
    return int(extra)


def _spill(items, internal, tensors, budget):
    """Belady spill model for one layer's internal intermediates.

    Walk the layer in program order. A new intermediate is placed in VMEM if it fits beside the live set;
    otherwise the live intermediates whose next use is furthest away are evicted until it fits (an evicted
    tensor is written once and re-read at each later use). A tensor larger than the budget always lives in
    DRAM. Returns (peak live bytes ignoring the budget, spill read bytes, spill write bytes)."""
    uses = defaultdict(list)
    for i, n in enumerate(items):
        for name in n.get('reads', {}):
            if name in internal:
                uses[name].append(i)
    size = {name: tensors.get(name, {}).get('bytes', 0) for name in internal}
    live, in_dram, written = {}, set(), set()
    unbounded = peak = spill_read = spill_write = 0
    for i, n in enumerate(items):
        for name, nbytes in n.get('reads', {}).items():
            if name in internal and name in in_dram:
                spill_read += nbytes
        for name in [k for k in live if not any(u > i for u in uses[k])]:
            del live[name]
        name = n['name']
        if name in internal and uses[name]:
            unbounded += size[name]
            peak = max(peak, unbounded)
            if size[name] > budget:
                in_dram.add(name)
                written.add(name)
                spill_write += size[name]
            else:
                while sum(live.values()) + size[name] > budget:
                    victim = max(live, key=lambda k: next((u for u in uses[k] if u > i), 1 << 60))
                    if victim not in written:
                        spill_write += size[victim]
                        written.add(victim)
                    in_dram.add(victim)
                    del live[victim]
                live[name] = size[name]
        for done in [k for k, u in uses.items() if u and u[-1] == i]:
            unbounded -= size.get(done, 0)
    return peak, spill_read, spill_write


def vmem_estimate(work, budget_bytes):
    tensors = work['tensors']
    nodes = _compute_nodes(work)
    layer_of_node = {n['name']: n['layer'] for n in nodes}
    outputs = {o['name'] for o in work['outputs']}
    readers = defaultdict(set)   # tensor -> compute nodes reading it (views already resolved to their source)
    for n in nodes:
        for name in n.get('reads', {}):
            readers[name].add(n['name'])
    created = {n['name'] for n in work['nodes'] if n['class'] == 'create'}   # filled on chip, never read from DRAM
    created_outputs = defaultdict(int)       # but a created graph output is still written once
    for n in work['nodes']:
        if n['class'] == 'create' and n['name'] in outputs and tensors.get(n['name'], {}).get('kind') not in STORAGE:
            created_outputs[n['layer']] += n['out_bytes']
    groups = OrderedDict()
    for n in nodes:
        groups.setdefault(n['layer'], []).append(n)
    layers = OrderedDict()
    total_read = total_write = 0
    for layer, items in groups.items():
        names = {n['name'] for n in items}
        parts = defaultdict(list)
        for n in items:
            for name, size in n.get('reads', {}).items():
                if name not in names and name not in created:
                    parts[name].append(size)
        # As in Q_compulsory: a whole read costs the tensor once; partial reads (views) add up, capped at its size.
        external = {}
        for name, sizes in parts.items():
            whole = tensors.get(name, {}).get('bytes', max(sizes))
            external[name] = whole if max(sizes) >= whole else min(whole, sum(sizes))
        internal, exported = [], created_outputs.pop(layer, 0)
        for n in items:
            outside = n['name'] in outputs or any(layer_of_node[c] != layer for c in readers[n['name']])
            if outside:
                exported += n['out_bytes']
            else:
                internal.append(n)
        peak, spill_read, spill_write = _spill(items, {n['name'] for n in internal}, tensors, budget_bytes)
        fits = spill_read == 0 and spill_write == 0
        restream = sum(_gemm_restream(work, n, budget_bytes) for n in items if n['unit'] == 'mxu')
        read = sum(external.values()) + spill_read + restream
        write = exported + spill_write
        layers[layer] = {'fits': fits, 'peak_intermediate_bytes': peak, 'read_bytes': read, 'write_bytes': write,
                         'bytes': read + write, 'restream_bytes': restream, 'spill_bytes': spill_read + spill_write}
        total_read += read
        total_write += write
    for layer, size in created_outputs.items():         # created outputs of layers without compute nodes
        layers[layer] = {'fits': True, 'peak_intermediate_bytes': 0, 'read_bytes': 0, 'write_bytes': size,
                         'bytes': size, 'restream_bytes': 0, 'spill_bytes': 0}
        total_write += size
    out = {'bytes': total_read + total_write, 'read_bytes': total_read, 'write_bytes': total_write,
           'budget_bytes': budget_bytes, 'kind': KINDS['vmem_estimate'], 'definition': DEFINITIONS['vmem_estimate'],
           'layers': layers}
    one = work.get('batch_one_vmem')
    if one and one['budget_bytes'] == budget_bytes and one['samples'] * one['bytes'] < out['bytes']:
        b = one['samples']
        out.update(bytes=b * one['bytes'], read_bytes=b * one['read_bytes'], write_bytes=b * one['write_bytes'],
                   definition=DEFINITIONS['vmem_estimate'] + f'; capped at {b} x the batch-1 estimate (samples one '
                                                             f'after another)',
                   layers={k: {f: b * x if f.endswith('bytes') and f != 'peak_intermediate_bytes' else x
                               for f, x in v.items()} for k, v in one['layers'].items()})
    return out


@functools.lru_cache(maxsize=1)
def default_budget():
    """The default VMEM budget of Q_vmem_estimate: fact `vmem.compiler_window_bytes` of tl100, the compiler's data window,
    read from atlas-mlir when that source is available and otherwise its recorded value."""
    from . import platform as plat
    return plat.value(plat.read('tl100')[0], 'vmem.compiler_window_bytes')


def traffic(work, budget_bytes=None):
    """All three traffic models for a work dict: {compulsory, unfused, vmem_estimate}, `vmem_estimate` within BUDGET_BYTES (default
    `default_budget()`)."""
    budget = default_budget() if budget_bytes is None else budget_bytes
    return {'compulsory': compulsory(work), 'unfused': unfused(work), 'vmem_estimate': vmem_estimate(work, budget)}


def intensity(work, models):
    """Operational intensity per traffic model: FLOP_model / Q_x, in FLOP/B and MAC/B."""
    flops = 2 * work['totals']['macs']
    out = {}
    for name, model in models.items():
        q = model['bytes']
        out[name] = {'flop_per_byte': flops / q if q else None, 'mac_per_byte': flops / 2 / q if q else None,
                     'bytes': q, 'kind': model['kind']}
    return out
