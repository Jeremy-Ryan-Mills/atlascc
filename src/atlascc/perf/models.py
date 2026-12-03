"""Workloads to analyze: saved FX graphs, Python modules, Hugging Face reference models, and multi-phase specs.

Four ways to name a workload:

- a saved `torch.export` archive (`model.pt2`), including deployed Atlas graphs whose nodes are the
  `atlas::qlinear`, `qk_matmul`, `pv_matmul`, `qconv2d` and `quantize_act` custom ops;
- a Python factory (`pkg.mod:factory`) that returns `(module, args)`, `(module, args, kwargs)` or an
  `ExportedProgram`; a kernel or a layer as a small `nn.Module`. A factory with a `batch` parameter is called
  with the batch to export (see `from_factory`);
- a Hugging Face causal LM (`hf:<config dir or hub id>`), built on CPU from its config and exported at a
  stated batch, sequence length and phase (`prefill` or `decode` with a KV cache of `context` tokens);
- a workload spec (JSON, schema `atlas.perf.workload`) that lists phases and how often each runs, for
  example SmolVLA = prefix once + denoise ten times:

      {"schema": "atlas.perf.workload", "name": "smolvla inference", "batch": 1,
       "phases": [{"name": "prefix", "graph": "prefix/model.pt2", "count": 1},
                  {"name": "denoise", "graph": "denoise/model.pt2", "count": 10}]}

  Paths are relative to the spec file and may use environment variables (`${SMOLVLA_GRAPHS}/prefix/model.pt2`).
  Phase traffic adds up: weights are re-read in every phase and
  step, which holds on Atlas because no phase's weights fit in VMEM.

`scale_batch()` derives the work of batch B from a batch-1 count when re-exporting at batch B is not
possible (only values that depend on the graph inputs scale); results carry `batch_scaled: true`.
"""

import json
import os
from copy import deepcopy
from pathlib import Path

from . import workload as wl

SPEC_SCHEMA = 'atlas.perf.workload'


def _register_atlas_ops():
    """Make `torch.export.load` understand Atlas custom ops.

    Uses atlas-torchao's own definitions when importable (`ATLAS_TORCHAO_SRC`, or the atlascc submodule);
    otherwise registers schema-identical fake-only operators, which is all that loading and counting need."""
    import torch
    if hasattr(torch.ops, 'atlas') and hasattr(torch.ops.atlas, 'qlinear'):
        try:
            torch.ops.atlas.qlinear.default
            return 'existing'
        except (AttributeError, RuntimeError):
            pass
    import sys
    candidates = [os.environ.get('ATLAS_TORCHAO_SRC'), str(Path(__file__).resolve().parents[3] / 'sources' / 'atlas-torchao' / 'src')]
    for path in filter(None, candidates):
        if Path(path, 'exporter', 'atlas_fx_ops.py').is_file():
            if path not in sys.path:
                sys.path.insert(0, path)
            try:
                import exporter.atlas_fx_ops  # noqa: F401
                return 'atlas-torchao'
            except Exception:
                sys.path.remove(path)
    lib = torch.library.Library('atlas', 'DEF')
    lib.define('quantize_act(Tensor x, str mode, str reduce, str rule, int? static_exp, str code_dtype, str tag="", int rows=32) -> (Tensor, Tensor)')
    lib.define('qlinear(Tensor x_codes, Tensor x_exp, Tensor w_codes, Tensor w_exp, Tensor? bias, str out_dtype, str weight_format) -> Tensor')
    lib.define('qconv2d(Tensor x_codes, Tensor x_exp, Tensor w_codes, Tensor w_exp, Tensor? bias, str out_dtype, str weight_format, int batch, int out_h, int out_w) -> Tensor')
    lib.define('qk_matmul(Tensor q_codes, Tensor q_exp, Tensor k_codes, Tensor k_exp) -> Tensor')
    lib.define('pv_matmul(Tensor p_codes, Tensor p_exp, Tensor vt_codes, Tensor v_exp, int pop_shift=0) -> Tensor')

    def nt(a, b):
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        return a.new_empty(list(batch) + [a.shape[-2], b.shape[-2]], dtype=torch.float32)

    def quantize_act(x, mode, reduce, rule, static_exp, code_dtype, tag='', rows=32):
        exp_shape = [] if mode == 'static' or reduce == 'tensor' else (
            list(x.shape[:-1]) + [1] if reduce in ('token', 'block', 'head_block') else list(x.shape[:-2]) + [1, 1])
        dtype = torch.uint8 if code_dtype == 'uint8' else torch.float8_e4m3fn
        return x.new_empty(x.shape, dtype=dtype), x.new_empty(exp_shape, dtype=torch.int32)

    impls = {
        'quantize_act': quantize_act,
        'qlinear': lambda x, xe, w, we, b, od, wf: x.new_empty(list(x.shape[:-1]) + [w.shape[0]], dtype=getattr(torch, od)),
        'qconv2d': lambda x, xe, w, we, b, od, wf, n, h, ww: x.new_empty([n, w.shape[0], h, ww], dtype=getattr(torch, od)),
        'qk_matmul': lambda q, qe, k, ke: nt(q, k),
        'pv_matmul': lambda p, pe, vt, ve, pop_shift=0: nt(p, vt),
    }
    for name, fn in impls.items():
        torch.library.register_fake(f'atlas::{name}', fn, lib=lib)
    _register_atlas_ops.library = lib
    return 'fake'


def load_graph(path):
    """Load a saved ExportedProgram (`.pt2`)."""
    import torch
    _register_atlas_ops()
    return torch.export.load(str(path))


def analyze_graph(path, workload=None, **kwargs):
    info = {'graph': str(path)}
    info.update(workload or {})
    return wl.analyze(load_graph(path), workload=info, **kwargs)


GRAPH_SUFFIXES = ('.pt2', '.mlir')


def is_graph_file(path):
    """True for a counted-graph file: a saved FX graph (`.pt2`) or an MLIR program (`.mlir`)."""
    return str(path).endswith(GRAPH_SUFFIXES)


def analyze_file(path, workload=None, **kwargs):
    """Count a graph file: `.mlir` with `mlir.analyze_mlir`, anything else as a saved FX graph (`analyze_graph`)."""
    if str(path).endswith('.mlir'):
        from . import mlir
        return mlir.analyze_mlir(str(path), workload, **kwargs)
    return analyze_graph(path, workload, **kwargs)


def is_factory(target):
    """True for a `pkg.mod:factory` target (not `hf:`, not a file path)."""
    module, sep, attr = str(target).partition(':')
    return bool(sep and module and attr and not target.startswith('hf:') and '/' not in module
                and all(part.isidentifier() for part in module.split('.') + attr.split('.')))


def from_factory(target, workload=None, batch=None, **kwargs):
    """Count the module a Python factory builds: `pkg.mod:factory` (the module must be importable).

    The factory returns `(module, args)` or `(module, args, kwargs)` with example inputs, exported here
    without decomposition like `hf:` targets, or an `ExportedProgram`. When `batch` is given the factory must
    take a `batch` parameter and build its inputs at that batch (a real batch-B export); a factory without
    one is refused rather than silently counted at its own batch (use `scale_batch` instead)."""
    import importlib
    import inspect
    module_name, _, attr = target.partition(':')
    try:
        fn = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(f'{target}: cannot import {module_name!r} ({error}); put its directory on PYTHONPATH') from error
    for part in attr.split('.'):
        if not hasattr(fn, part):
            raise ValueError(f'{target}: {module_name} has no attribute {attr!r}')
        fn = getattr(fn, part)
    call = {}
    if batch is not None:
        try:
            takes_batch = 'batch' in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            takes_batch = False
        if not takes_batch:
            raise ValueError(f'{target} takes no batch parameter; build the batch in the factory, or derive it '
                             'with --scale-batch')
        call['batch'] = batch
    built = fn(**call)
    info = {'target': target, 'source': 'python factory'}
    if batch is not None:
        info['batch'] = batch
    info.update(workload or {})
    if hasattr(built, 'graph_module'):
        program = built
    elif isinstance(built, (tuple, list)) and len(built) in (2, 3):
        module, args, kw = (tuple(built) + ({},))[:3]
        if hasattr(module, 'eval'):
            module = module.eval()
        program = wl.export(module, tuple(args), kw, decompose=False)
    else:
        raise ValueError(f'{target} must return (module, args), (module, args, kwargs) or an ExportedProgram, '
                         f'not {type(built).__name__}')
    return wl.analyze(program, workload=info, **kwargs)


def count(target, workload=None, batch=None, phase='prefill', seq=None, context=0, **kwargs):
    """Count TARGET, a graph file, a factory (`pkg.mod:factory`) or a Hugging Face causal LM (`hf:<model>`, at `phase`,
    `seq` new tokens, default 32 for prefill and 1 for decode, and a KV cache of `context` tokens). Returns (work, the
    files its receipt hashes)."""
    if target.startswith('hf:'):
        seq = seq if seq is not None else (1 if phase == 'decode' else 32)
        return huggingface_causal_lm(target[3:], phase=phase, batch=batch or 1, seq=seq, context=context, **kwargs), []
    if is_factory(target):
        import importlib
        work = from_factory(target, {k: v for k, v in (workload or {}).items() if k != 'batch'}, batch=batch, **kwargs)
        return work, [getattr(importlib.import_module(target.partition(':')[0]), '__file__', None)]
    if is_graph_file(target):
        return analyze_file(target, workload, **kwargs), [target]
    raise ValueError(f'TARGET must be a .pt2 or .mlir graph, pkg.mod:factory, hf:<model> or a workload spec .json, not '
                     f'{target!r}')


def huggingface_causal_lm(model, phase='prefill', batch=1, seq=32, context=0, dtype='bfloat16', **kwargs):
    """Export a Hugging Face causal LM built from its config (random weights; counts do not depend on them).

    prefill: input of `seq` tokens, logits for every position (the reference graph).
    decode: `seq` new tokens (normally 1) attending to a KV cache of `context` tokens."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(model)
    torch.manual_seed(0)
    module = AutoModelForCausalLM.from_config(config, attn_implementation='sdpa', dtype=getattr(torch, dtype)).eval()
    ids = torch.zeros(batch, seq, dtype=torch.long)
    name = getattr(config, 'name_or_path', None) or str(model)
    info = {'model': Path(name).name if Path(name).is_dir() else name, 'phase': phase, 'batch': batch, 'seq': seq,
            'source': f'huggingface config {model}, random weights',
            'architecture': config.architectures[0] if config.architectures else None}
    if phase == 'prefill':
        program = wl.export(module, (ids,), {'use_cache': False}, decompose=False)
    elif phase == 'decode':
        heads = getattr(config, 'num_key_value_heads', config.num_attention_heads)
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        layers = config.num_hidden_layers
        kv = [torch.zeros(batch, heads, context, head_dim, dtype=getattr(torch, dtype)) for _ in range(2 * layers)]
        program = wl.export(_DecodeStep(module, config, layers), (ids, *kv), decompose=False)
        info['context'] = context
    else:
        raise ValueError(f'phase must be prefill or decode, not {phase!r}')
    return wl.analyze(program, workload=info, **kwargs)


def _DecodeStep(model, config, layers):
    import torch

    class DecodeStep(torch.nn.Module):
        """Decode with the KV cache as plain tensor inputs (export cannot take a DynamicCache)."""

        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, ids, *kv):
            from transformers import DynamicCache
            cache = DynamicCache(config=config)
            for layer in range(layers):
                cache.update(kv[2 * layer], kv[2 * layer + 1], layer)
            context = kv[0].shape[2]
            position = torch.arange(context, context + ids.shape[1]).unsqueeze(0).expand(ids.shape[0], -1)
            return self.model(input_ids=ids, past_key_values=cache, position_ids=position, use_cache=True).logits

    return DecodeStep()


def load_spec(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec.get('schema') != SPEC_SCHEMA:
        raise ValueError(f'{path}: schema is {spec.get("schema")!r}, expected {SPEC_SCHEMA!r}')
    for phase in spec['phases']:
        if 'graph' in phase:
            graph = os.path.expandvars(phase['graph'])
            if '$' in graph:
                raise ValueError(f'{path}: unset variable in graph path {phase["graph"]!r}')
            phase['graph'] = str((path.parent / graph).resolve()) if not Path(graph).is_absolute() else graph
    return spec


def scale_batch(work, batch):
    """Work of `batch` independent samples from a batch-1 count.

    A tensor is per-sample when it is a graph input or computed from one; weights, buffers, constants and
    values computed only from them (position tables, masks built from `arange`) are shared. Per-sample nodes
    scale their element ops, outputs and per-sample reads by `batch`; shared nodes do not change. A GEMM grows
    in M when its B operand is shared (a weight) and in its batch dimension when both operands are per-sample.
    Padded MACs are recomputed with the tile. Work inside higher-order ops is left unscaled. Results derived from
    the batch-1 count (`traffic`, `intensity`, `census`) are dropped, not copied: recompute them on the result."""
    if batch == 1:
        return deepcopy(work)
    if not work.get('nodes') and work.get('totals', {}).get('nodes'):
        raise ValueError('scale_batch needs node records (analyze with keep_nodes, or intensity --level op)')
    out = deepcopy({k: v for k, v in work.items() if k not in ('traffic', 'intensity', 'census')})
    tensors = out['tensors']
    tm, tk, tn = out['tile']
    per_sample = {name for name, t in tensors.items() if t['kind'] == 'input'}
    for n in out['nodes']:
        if any(name in per_sample for name in n.get('reads', {})):
            per_sample.add(n['name'])
    for name, t in tensors.items():
        if name in per_sample:
            t['bytes'] *= batch
    for o in out['outputs']:
        if o['name'] in per_sample:
            o['bytes'] *= batch
    for n in out['nodes']:
        if n['name'] not in per_sample:
            continue
        n['out_bytes'] *= batch
        for name in list(n.get('reads', {})):
            if name in per_sample:
                n['reads'][name] *= batch
            elif n['class'] == 'copy' and tensors.get(name, {}).get('kind') in ('parameter', 'buffer', 'constant'):
                n['reads'][name] = min(tensors[name]['bytes'], n['reads'][name] * batch)   # gathered rows
        n['in_bytes'] = sum(n.get('reads', {}).values())
        n['weight_bytes'] = sum(v for k, v in n.get('reads', {}).items() if k not in per_sample)
        n['vpu_ops'] = {k: v * batch for k, v in n['vpu_ops'].items()}
        for g in n['gemms']:
            if g.get('opaque'):
                continue
            a, b = g.get('a'), g.get('b')
            if b in per_sample and (a in per_sample or a is None):
                g['batch'] *= batch
            elif b in per_sample:
                g['n'] *= batch
            else:
                g['m'] *= batch
            g['macs'] = g['batch'] * g['m'] * g['k'] * g['n']
            g['padded_macs'] = g['batch'] * -(-g['m'] // tm) * tm * -(-g['k'] // tk) * tk * -(-g['n'] // tn) * tn
        if n['gemms']:
            n['macs'] = sum(g['macs'] for g in n['gemms'])
            n['padded_macs'] = sum(g['padded_macs'] for g in n['gemms'])
    out['workload'] = dict(out['workload'], batch=batch * out['workload'].get('batch', 1), batch_scaled=True)
    out['totals'] = wl.totals(out['nodes'])
    out['layers'] = wl.by_layer(out['nodes'])
    return out


def combine(parts, name):
    """Totals of a multi-phase workload: [(phase name, work, traffic, count)] -> combined summary.

    The combined record has no node list; it carries per-phase totals and summed traffic."""
    from . import traffic as traf
    totals = {'macs': 0, 'padded_macs': 0, 'vpu_ops': {}, 'flops': 0}
    traffic = {}
    phases = []
    for phase, work, tr, count in parts:
        t = work['totals']
        totals['macs'] += count * t['macs']
        totals['padded_macs'] += count * t['padded_macs']
        for k, v in t['vpu_ops'].items():
            totals['vpu_ops'][k] = totals['vpu_ops'].get(k, 0) + count * v
        for model, q in tr.items():
            entry = traffic.setdefault(model, {'bytes': 0, 'read_bytes': 0, 'write_bytes': 0, 'kind': q['kind'],
                                               'definition': q['definition'] + ' (summed over phases x count)'})
            for key in ('bytes', 'read_bytes', 'write_bytes'):
                entry[key] += count * q[key]
        phases.append({'name': phase, 'count': count, 'workload': work['workload'], 'macs': t['macs'],
                       'padded_macs': t['padded_macs'], 'traffic': {m: q['bytes'] for m, q in tr.items()},
                       'intensity': traf.intensity(work, tr)})
    totals['flops'] = 2 * totals['macs']
    totals['vpu_ops_total'] = sum(totals['vpu_ops'].values())
    totals['padding_efficiency'] = totals['macs'] / totals['padded_macs'] if totals['padded_macs'] else None
    work = {'schema': wl.SCHEMA, 'workload': {'name': name, 'phases': [p['name'] for p in phases]}, 'policy': None,
            'tile': parts[0][1]['tile'] if parts else [32, 32, 32], 'tensors': {}, 'outputs': [], 'nodes': [],
            'unclassified': {}, 'totals': totals, 'layers': {}, 'phases': phases}
    return work, traffic
