"""Work and bytes of a PyTorch FX graph: per node, per layer and for the whole graph.

Input is a `torch.export.ExportedProgram`, an `fx.GraphModule` with shape metadata, or a module plus
example inputs (exported here with `torch.export`, optionally decomposed to core ATen). Every
`call_function` node becomes one record (schema `atlas.perf.work`, see `analyze()`):

- `macs`: logical MACs of matmul-class nodes (mm, addmm, bmm, baddbmm, matmul, linear, convolution, the
  two products of scaled-dot-product attention, and the Atlas `qlinear`, `qconv2d`, `qk_matmul`,
  `pv_matmul` custom ops), from the unpadded shapes. This is the MXU work W_model.
- `padded_macs`: the same products with M, K and N rounded up to the MXU tile (32 x 32 x 32 on Atlas).
- `vpu_ops`: element operations by class (`binary`, `unary`, `transcendental`, `reduction`), one op per
  output element for element-wise ops and one per input element for reductions. Format conversions,
  copies, views, transposes and gathers count 0 operations (they still move bytes).
- `in_bytes`, `out_bytes`: bytes of the node's tensor inputs and output under the dtype policy.

Dtype policies: `atlas` (default for float graphs) stores matmul weights as E4M3 (1 B) and every other
floating tensor as BF16 (2 B), the formats Atlas executes; `captured` uses the graph's own dtypes (right
for deployed Atlas graphs, whose codes are already uint8/float8 tensors).
"""

import math
import re
from collections import OrderedDict, defaultdict

SCHEMA = 'atlas.perf.work'

VIEW = {
    'view', '_unsafe_view', 'reshape', 'permute', 'transpose', 't', 'expand', 'slice', 'select', 'squeeze',
    'unsqueeze', 'alias', 'detach', 'as_strided', 'unflatten', 'flatten', 'split', 'split_with_sizes', 'chunk',
    'unbind', 'narrow', 'view_as_real', 'view_as_complex', 'movedim', 'lift_fresh_copy', 'unsafe_split',
    'expand_as', 'view_as', 'diagonal', 'sym_size', 'sym_stride', 'sym_numel', 'sym_storage_offset', 'dim',
    '_assert_tensor_metadata', '_assert_scalar', 'sym_constrain_range_for_size', 'getitem',
}
COPY = {
    'clone', 'contiguous', '_to_copy', 'to', 'copy', 'copy_', 'cat', 'concat', 'stack', 'index', 'index_select',
    'gather', 'embedding', 'index_put', 'index_put_', 'scatter', 'scatter_add', 'slice_scatter', 'select_scatter',
    'repeat', 'repeat_interleave', 'flip', 'roll', 'constant_pad_nd', 'pad', 'im2col', 'unfold', 'tril', 'triu',
    'type_as', 'masked_scatter', 'take', 'col2im', '_unsafe_index', 'fill', 'fill_', 'zero_',
}
# *_like and new_* take only a shape and dtype from their input: they create a tensor without reading one.
CREATE = {'zeros', 'ones', 'full', 'empty', 'arange', 'scalar_tensor', 'empty_strided', 'linspace', 'rand', 'randn',
          'tensor', 'eye', 'empty_permuted', 'zeros_like', 'ones_like', 'full_like', 'empty_like', 'new_zeros',
          'new_ones', 'new_full', 'new_empty'}
BINARY = {
    'add', 'sub', 'rsub', 'mul', 'div', 'true_divide', 'floor_divide', 'maximum', 'minimum', 'where', 'eq', 'ne',
    'lt', 'le', 'gt', 'ge', 'fmod', 'remainder', 'masked_fill', 'bitwise_and', 'bitwise_or', 'bitwise_xor',
    'logical_and', 'logical_or', 'logical_xor', 'pow', 'atan2', 'hypot', 'copysign', 'lerp', 'xlogy',
    'sigmoid_backward', 'threshold', 'heaviside', 'fmax', 'fmin', 'and', '__and__', 'or', '__or__', 'xor',
    '__xor__', 'diff',
}
UNARY = {
    'neg', 'abs', 'relu', 'relu6', 'clamp', 'clamp_min', 'clamp_max', 'hardtanh', 'sign', 'sgn', 'floor', 'ceil',
    'round', 'trunc', 'frac', 'leaky_relu', 'square', 'hardswish', 'hardsigmoid', 'logical_not', 'bitwise_not',
    'isnan', 'isinf', 'positive', 'nan_to_num', 'signbit',
}
TRANSCENDENTAL = {
    'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p', 'sigmoid', 'tanh', 'rsqrt', 'sqrt', 'reciprocal',
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'asinh', 'acosh', 'atanh', 'silu', 'gelu', 'erf',
    'erfc', 'erfinv', 'softplus', 'elu', 'selu', 'celu', 'mish', 'logit', 'glu',
}
REDUCTION = {'sum', 'mean', 'amax', 'amin', 'max', 'min', 'prod', 'var', 'var_mean', 'std', 'std_mean', 'argmax',
             'argmin', 'logsumexp', 'norm', 'linalg_vector_norm', 'cumsum', 'cumprod', 'any', 'all', 'aminmax'}
SOFTMAX = {'_softmax', 'softmax', '_log_softmax', 'log_softmax', '_safe_softmax'}
LAYER_NORM = {'native_layer_norm', 'layer_norm'}
RMS_NORM = {'rms_norm', '_fused_rms_norm'}
BATCH_NORM = {'native_batch_norm', '_native_batch_norm_legit_no_training', '_native_batch_norm_legit',
              'batch_norm', '_native_batch_norm_legit_functional'}
ATTENTION = {'scaled_dot_product_attention', '_scaled_dot_product_flash_attention',
             '_scaled_dot_product_efficient_attention', '_scaled_dot_product_flash_attention_for_cpu',
             '_scaled_dot_product_attention_math', '_scaled_dot_product_cudnn_attention'}
MATMUL = {'mm', 'addmm', 'bmm', 'baddbmm', 'matmul', 'linear', 'convolution', '_convolution', 'conv1d', 'conv2d',
          'conv3d', 'qlinear', 'qconv2d', 'qk_matmul', 'pv_matmul', 'addmv', 'mv', 'dot', 'vdot', 'outer', 'einsum'}
QUANTIZE = {'quantize_act'}
GATHER = {'embedding', 'index', 'index_select', 'gather', '_unsafe_index', 'take', 'select_scatter', 'slice_scatter'}
HOP_PREFIXES = ('wrap_with_', 'autocast', 'set_grad_enabled')
SKIP_TARGETS = {'getattr'}

DTYPE_BYTES = {
    'float64': 8, 'float32': 4, 'float16': 2, 'bfloat16': 2, 'float8_e4m3fn': 1, 'float8_e5m2': 1,
    'float8_e4m3fnuz': 1, 'float8_e5m2fnuz': 1, 'float8_e8m0fnu': 1, 'int64': 8, 'int32': 4, 'int16': 2,
    'int8': 1, 'uint8': 1, 'bool': 1, 'uint16': 2, 'uint32': 4, 'uint64': 8, 'complex64': 8,
}


def _prod(values):
    return math.prod(int(v) for v in values)


def _ceil(n, tile):
    return -(-int(n) // tile) * tile


def op_name(target):
    """`aten.mm.default` -> `mm`; `atlas.qlinear.default` -> `qlinear`; `operator.getitem` -> `getitem`.

    A trailing underscore (in-place spelling) is dropped: `copy_` -> `copy`."""
    text = str(target)
    if '.' in text and not text.startswith('<'):
        name = text.split('.')[1]
    else:
        name = getattr(target, '__name__', text)
    return name.rstrip('_') if not name.startswith('__') else name


def namespace(target):
    text = str(target)
    return text.split('.', 1)[0] if '.' in text else ''


def _tensor_meta(node):
    """(shape, dtype name) of a node's value, or None when it is not a single tensor."""
    val = node.meta.get('val') if hasattr(node, 'meta') else None
    if val is None:
        tm = node.meta.get('tensor_meta') if hasattr(node, 'meta') else None
        if tm is None or not hasattr(tm, 'shape'):
            return None
        return tuple(int(s) for s in tm.shape), str(tm.dtype).removeprefix('torch.')
    if hasattr(val, 'shape') and hasattr(val, 'dtype'):
        try:
            shape = tuple(int(s) for s in val.shape)
        except TypeError:
            shape = tuple(int(getattr(s, 'node', s).hint) if hasattr(s, 'node') else 1 for s in val.shape)
        return shape, str(val.dtype).removeprefix('torch.')
    return None


def _tensor_metas(node):
    """All tensor values of a node (tuple outputs give several)."""
    val = node.meta.get('val') if hasattr(node, 'meta') else None
    if isinstance(val, (tuple, list)):
        out = []
        for item in val:
            if hasattr(item, 'shape') and hasattr(item, 'dtype'):
                out.append((tuple(int(s) for s in item.shape), str(item.dtype).removeprefix('torch.')))
        return out
    meta = _tensor_meta(node)
    return [meta] if meta else []


def _is_float(dtype):
    return dtype.startswith(('float', 'bfloat', 'complex'))


class _Policy:
    def __init__(self, name):
        if name not in ('atlas', 'captured'):
            raise ValueError(f'unknown dtype policy {name!r}; use atlas or captured')
        self.name = name

    def element_bytes(self, dtype, role):
        if self.name == 'captured' or not _is_float(dtype):
            return DTYPE_BYTES.get(dtype, 4)
        return 1 if role == 'mxu_weight' else 2


def _scope(node):
    stack = node.meta.get('nn_module_stack') if hasattr(node, 'meta') else None
    if not stack:
        return ''
    path = list(stack.values())[-1]
    path = path[0] if isinstance(path, (tuple, list)) else str(path)
    if path.startswith('L__self__'):
        path = path.removeprefix('L__self__').strip('_').replace('___', '.').replace('_', '.')
    return path


_LAYER = re.compile(r'^(.*?\.\d+)(?:\.|$)')


def layer_of(scope, pattern=None):
    """The layer a scope belongs to: the first prefix ending in a ModuleList index (`model.layers.3`),
    or the first path component, or `(graph)` for nodes outside any module."""
    if not scope:
        return '(graph)'
    if pattern:
        m = re.search(pattern, scope)
        return m.group(0) if m else scope.split('.')[0]
    m = _LAYER.match(scope)
    return m.group(1) if m else scope.split('.')[0]


def _gemm(b, m, k, n, tile):
    tm, tk, tn = tile
    return {'batch': int(b), 'm': int(m), 'k': int(k), 'n': int(n), 'macs': int(b) * int(m) * int(k) * int(n),
            'padded_macs': int(b) * _ceil(m, tm) * _ceil(k, tk) * _ceil(n, tn)}


def _arg_meta(arg):
    return _tensor_meta(arg) if hasattr(arg, 'meta') else None


def _matmul_gemms(name, node, tile):
    """GEMM decompositions [{batch, m, k, n, macs, padded_macs}] and the index of the weight operand."""
    args = node.args
    out = _tensor_meta(node)
    shape = lambda i: _arg_meta(args[i])[0] if i < len(args) and _arg_meta(args[i]) else None
    if name == 'mm':
        (m, k), (_, n) = shape(0), shape(1)
        return [_gemm(1, m, k, n, tile)], [1]
    if name == 'addmm':
        (m, k), (_, n) = shape(1), shape(2)
        return [_gemm(1, m, k, n, tile)], [2]
    if name == 'bmm':
        (b, m, k), (_, _, n) = shape(0), shape(1)
        return [_gemm(b, m, k, n, tile)], [1]
    if name == 'baddbmm':
        (b, m, k), (_, _, n) = shape(1), shape(2)
        return [_gemm(b, m, k, n, tile)], [2]
    if name in ('matmul', 'dot', 'vdot', 'mv', 'addmv', 'outer'):
        a = shape(0 if name not in ('addmv',) else 1)
        w = shape(1 if name not in ('addmv',) else 2)
        if name == 'outer':
            return [_gemm(1, a[0], 1, w[0], tile)], [1]
        if len(w) == 1:          # [..., M, K] @ [K]: every leading row of a is an M row; N = 1
            return [_gemm(1, _prod(a[:-1]), a[-1], 1, tile)], [1]
        if len(a) == 1:          # [K] @ [..., K, N]: one row per batch matrix of w
            return [_gemm(_prod(w[:-2]), 1, a[0], w[-1], tile)], [1]
        batch = _prod(torch_broadcast(a[:-2], w[:-2]))
        return [_gemm(batch, a[-2], a[-1], w[-1], tile)], [1]
    if name == 'linear':
        x, w = shape(0), shape(1)
        return [_gemm(1, _prod(x[:-1]), x[-1], w[0], tile)], [1]
    if name in ('qlinear', 'qconv2d'):
        x, w = shape(0), shape(2)
        return [_gemm(1, _prod(x[:-1]), x[-1], w[0], tile)], [2]
    if name == 'qk_matmul':
        q, k = shape(0), shape(2)
        batch = _prod(out[0][:-2]) if out else 1
        return [_gemm(batch, q[-2], q[-1], k[-2], tile)], [2]
    if name == 'pv_matmul':
        p, vt = shape(0), shape(2)
        batch = _prod(out[0][:-2]) if out else 1
        return [_gemm(batch, p[-2], p[-1], vt[-2], tile)], [2]
    if name in ('convolution', '_convolution', 'conv1d', 'conv2d', 'conv3d'):
        x, w = shape(0), shape(1)
        transposed = bool(args[6]) if name in ('convolution', '_convolution') and len(args) > 6 else False
        groups = int(args[8]) if name in ('convolution', '_convolution') and len(args) > 8 else (
            int(args[6]) if name.startswith('conv') and len(args) > 6 else 1)
        kernel = _prod(w[2:])
        if transposed:
            # w: [C_in, C_out/g, k...]; each input pixel scatters into C_out/g x k outputs per group
            per_group_m = x[0] * _prod(x[2:])
            k_dim, n_dim = x[1] // groups, w[1] * kernel
        else:
            per_group_m = out[0][0] * _prod(out[0][2:])
            k_dim, n_dim = (x[1] // groups) * kernel, w[0] // groups
        gemm = _gemm(groups, per_group_m, k_dim, n_dim, tile)
        return [gemm], [1]
    if name == 'einsum':
        return _einsum(node, tile)
    raise NotImplementedError(name)


def _einsum(node, tile):
    """Two-operand einsum as a batched GEMM: batch = indices in both inputs and the output, K = indices
    summed away, M = indices of the first operand only, N = indices of the second only."""
    equation = node.args[0].replace(' ', '')
    operands = node.args[1] if isinstance(node.args[1], (list, tuple)) else node.args[1:]
    inputs, output = equation.split('->') if '->' in equation else (equation, None)
    specs = inputs.split(',')
    if len(specs) != 2 or '...' in equation:
        raise NotImplementedError(f'einsum {equation!r}: only explicit two-operand equations are counted')
    shapes = [_arg_meta(op)[0] for op in operands]
    size = {}
    for spec, shape in zip(specs, shapes):
        size.update(zip(spec, shape))
    if output is None:
        output = ''.join(sorted(c for c in set(specs[0] + specs[1]) if (specs[0] + specs[1]).count(c) == 1))
    a, b = set(specs[0]), set(specs[1])
    batch = _prod(size[c] for c in a & b if c in output)
    k = _prod(size[c] for c in (a | b) - set(output))
    m = _prod(size[c] for c in a - b if c in output)
    n = _prod(size[c] for c in b - a if c in output)
    return [_gemm(batch, m, k, n, tile)], [2]


def _attention(node, tile):
    """SDPA: [QK^T, PV] GEMMs and the VPU work of scale, mask and softmax."""
    q, k, v = (_arg_meta(node.args[i])[0] for i in range(3))
    batch = _prod(torch_broadcast(q[:-2], k[:-2]))
    sq, d, skv, dv = q[-2], q[-1], k[-2], v[-1]
    scores = batch * sq * skv
    gemms = [_gemm(batch, sq, d, skv, tile), _gemm(batch, sq, skv, dv, tile)]
    # only scaled_dot_product_attention and the math variant take attn_mask as argument 3; the flash variants
    # take dropout_p there
    mask = node.args[3] if len(node.args) > 3 else node.kwargs.get('attn_mask')
    has_mask = hasattr(mask, 'meta')
    vpu = {'binary': scores * (3 + (1 if has_mask else 0)), 'transcendental': scores, 'reduction': 2 * scores}
    return gemms, vpu


def torch_broadcast(a, b):
    a, b = list(a), list(b)
    n = max(len(a), len(b))
    a, b = [1] * (n - len(a)) + a, [1] * (n - len(b)) + b
    return [max(x, y) for x, y in zip(a, b)]


def _numel(meta):
    return _prod(meta[0]) if meta else 0


def _input_numel(node, index=0):
    return _numel(_arg_meta(node.args[index])) if len(node.args) > index else 0


def classify(node, tile=(32, 32, 32)):
    """(class, unit, gemms, weight operand indices, vpu ops) for one call_function node."""
    name = op_name(node.target)
    out = _tensor_meta(node)
    n_out = _numel(out)
    if name in VIEW or node.target in SKIP_TARGETS:
        return 'view', 'none', [], [], {}
    if name == 'to' and node.args and out is not None and _arg_meta(node.args[0]) == out:
        return 'view', 'none', [], [], {}      # .to() to the same shape and dtype returns its input
    if name in ATTENTION:
        gemms, vpu = _attention(node, tile)
        return 'attention', 'mxu', gemms, [], vpu
    if name in MATMUL:
        gemms, weights = _matmul_gemms(name, node, tile)
        vpu = {}
        if name in ('addmm', 'baddbmm', 'addmv') or (name in ('linear', 'qlinear', 'qconv2d') and _has_bias(node, name)):
            vpu['binary'] = n_out
        if name in ('convolution', '_convolution', 'conv1d', 'conv2d', 'conv3d') and len(node.args) > 2 \
                and hasattr(node.args[2], 'meta'):
            vpu['binary'] = n_out
        if name == 'pv_matmul' and len(node.args) > 4 and node.args[4]:
            vpu['binary'] = n_out
        return 'matmul', 'mxu', gemms, weights, vpu
    if name in QUANTIZE:
        # dynamic: an abs-max reduction for the exponent, then a scale per element; static: the scale only
        static = len(node.args) > 1 and node.args[1] == 'static'
        ops = {'unary': _input_numel(node)}
        if not static:
            ops['reduction'] = _input_numel(node)
        return 'quantize', 'vpu', [], [], ops
    if name in SOFTMAX:
        n = _input_numel(node)
        return 'softmax', 'vpu', [], [], {'reduction': 2 * n, 'binary': 2 * n, 'transcendental': n}
    if name in ('native_group_norm', 'group_norm'):
        # native_group_norm(input, weight, bias, N, C, HxW, group, eps); group_norm(input, num_groups, weight, bias)
        n = _input_numel(node)
        x = _arg_meta(node.args[0])[0]
        if name == 'native_group_norm':
            groups, params = int(node.args[6]), node.args[1:3]
        else:
            groups, params = int(node.args[1]), node.args[2:4]
        affine = sum(1 for a in params if hasattr(a, 'meta'))
        return 'norm', 'vpu', [], [], {'reduction': 2 * n, 'binary': (3 + affine) * n, 'transcendental': x[0] * groups}
    if name in LAYER_NORM:
        # mean and variance (2 reductions), subtract, square and scale (3 binary), one rsqrt per normalized row,
        # plus one binary op per element for each of the weight and bias that is present.
        n = _input_numel(node)
        affine = sum(1 for a in node.args[2:4] if hasattr(a, 'meta'))
        normalized = node.args[1] if len(node.args) > 1 and isinstance(node.args[1], (list, tuple)) else None
        rows = n // _prod(normalized) if normalized else (out[0][0] if out else 0)
        return 'norm', 'vpu', [], [], {'reduction': 2 * n, 'binary': (3 + affine) * n, 'transcendental': rows}
    if name in RMS_NORM:
        # square (binary), mean (reduction), scale by rstd (binary), one rsqrt per row, weight (binary) if present
        n = _input_numel(node)
        normalized = node.args[1] if len(node.args) > 1 and isinstance(node.args[1], (list, tuple)) else None
        rows = n // _prod(normalized) if normalized else (out[0][0] if out else 0)
        affine = 1 if len(node.args) > 2 and hasattr(node.args[2], 'meta') else 0
        return 'norm', 'vpu', [], [], {'reduction': n, 'binary': (2 + affine) * n, 'transcendental': rows}
    if name in BATCH_NORM:
        return 'norm', 'vpu', [], [], {'binary': 2 * _input_numel(node)}
    if name in TRANSCENDENTAL:
        return 'transcendental', 'vpu', [], [], {'transcendental': n_out}
    if name in BINARY:
        return 'binary', 'vpu', [], [], {'binary': n_out}
    if name in UNARY:
        return 'unary', 'vpu', [], [], {'unary': n_out}
    if name in REDUCTION:
        return 'reduction', 'vpu', [], [], {'reduction': _input_numel(node)}
    if name in COPY:
        return 'copy', 'data', [], [], {}
    if name in CREATE:
        return 'create', 'none', [], [], {}
    return 'unclassified', 'none', [], [], {}


def _has_bias(node, name):
    index = {'linear': 2, 'qlinear': 4, 'qconv2d': 4}[name]
    return len(node.args) > index and node.args[index] is not None


def _placeholder_kinds(program):
    """placeholder name -> parameter | buffer | constant | input, for an ExportedProgram."""
    kinds = {}
    signature = getattr(program, 'graph_signature', None)
    if signature is None:
        return kinds
    for spec in signature.input_specs:
        kind = str(spec.kind).split('.')[-1].lower()
        name = spec.arg.name if hasattr(spec.arg, 'name') else str(spec.arg)
        kinds[name] = {'parameter': 'parameter', 'buffer': 'buffer', 'constant_tensor': 'constant',
                       'custom_obj': 'constant', 'token': 'constant'}.get(kind, 'input')
    return kinds


def _output_names(program, graph):
    signature = getattr(program, 'graph_signature', None)
    names = []
    if signature is not None:
        for spec in signature.output_specs:
            kind = str(spec.kind).split('.')[-1].lower()
            arg = getattr(spec.arg, 'name', None)
            if arg:
                names.append((arg, 'mutation' if 'mutation' in kind else 'output'))
        return names
    for node in graph.nodes:
        if node.op == 'output':
            for arg in _flatten(node.args):
                if hasattr(arg, 'name'):
                    names.append((arg.name, 'output'))
    return names


def _flatten(items):
    for item in items:
        if isinstance(item, (tuple, list)):
            yield from _flatten(item)
        elif isinstance(item, dict):
            yield from _flatten(item.values())
        else:
            yield item


def export(module, args=(), kwargs=None, decompose=True, strict=False):
    """`torch.export` a module (optionally decomposed to core ATen) for `analyze()`."""
    import torch
    program = torch.export.export(module, tuple(args), kwargs or {}, strict=strict)
    return program.run_decompositions() if decompose else program


def analyze(target, *, workload=None, policy=None, tile=(32, 32, 32), layer_pattern=None, keep_nodes=True):
    """Count work and bytes of an FX graph. Returns a work dict (schema `atlas.perf.work`).

    `target` is an ExportedProgram or an fx.GraphModule whose nodes carry `meta['val']` (or
    `tensor_meta`). `workload` describes what the graph is (model, phase, batch, sequence ...); it is
    copied into the result and must be stated for every reported number. `tile` is the MXU tile
    (M, K, N) used for padded MACs."""
    graph = target.graph_module.graph if hasattr(target, 'graph_module') else target.graph
    kinds = _placeholder_kinds(target) if hasattr(target, 'graph_signature') else {}
    if policy is None:
        policy = 'captured' if any(namespace(n.target) == 'atlas' for n in graph.nodes if n.op == 'call_function') \
            else 'atlas'
    pol = _Policy(policy)
    tensors = OrderedDict()
    nodes = []
    unclassified = defaultdict(int)
    consumers = defaultdict(list)
    for node in graph.nodes:
        for arg in _flatten(list(node.args) + list(node.kwargs.values())):
            if hasattr(arg, 'name') and hasattr(arg, 'op'):
                consumers[arg.name].append(node.name)

    # First pass: classify, so that tensors feeding an MXU weight operand get the weight dtype.
    classified = {}
    weight_tensors = set()
    for node in graph.nodes:
        if node.op != 'call_function':
            continue
        result = classify(node, tile)
        classified[node.name] = result
        for index in result[3]:
            if index < len(node.args) and hasattr(node.args[index], 'name'):
                weight_tensors.add(_root(node.args[index]))

    alias = {}
    scopes = {}
    for node in graph.nodes:
        metas = _tensor_metas(node)
        if node.op == 'placeholder':
            # ExportedProgram: the graph signature says what each input is. A plain GraphModule has no signature;
            # torch.export's lifted names (p_ parameter, b_ buffer, c_ constant) are then the only evidence.
            kind = kinds.get(node.name) if kinds else (
                'parameter' if node.name.startswith(('p_', 'b_', 'c_', '_param_constant', '_tensor_constant')) else 'input')
            kind = kind or 'input'
            meta = metas[0] if metas else None
            # A graph input keeps its own format even when it is a matmul's B operand; only stored weights are FP8.
            role = 'mxu_weight' if node.name in weight_tensors and kind != 'input' else 'tensor'
            tensors[node.name] = _tensor_record(node.name, kind, meta, pol, role, None, consumers[node.name])
        elif node.op == 'get_attr':
            if not metas:
                continue      # a higher-order op's submodule: code, not data
            meta = metas[0]
            role = 'mxu_weight' if node.name in weight_tensors else 'tensor'
            tensors[node.name] = _tensor_record(node.name, 'parameter', meta, pol, role, None, consumers[node.name])
        elif node.op == 'call_function':
            cls, unit, gemms, weights, vpu = classified[node.name]
            if cls == 'unclassified':
                unclassified[op_name(node.target)] += 1
            if cls == 'view':
                src = next((a for a in node.args if hasattr(a, 'name') and a.name in tensors), None)
                alias[node.name] = alias.get(src.name, src.name) if src is not None else None
                if src is not None and metas:
                    root = tensors[alias[node.name]]
                    # A view has its own size: a slice, select, split or tuple element reads less than its source.
                    own = sum(_prod(sh) * pol.element_bytes(dt, root['role']) for sh, dt in metas)
                    tensors[node.name] = dict(root, name=node.name, view_of=alias[node.name], bytes=min(own, root['bytes']))
                continue
            meta_bytes = sum(_prod(s) * pol.element_bytes(d, 'tensor') for s, d in metas)
            meta = metas[0] if metas else None
            tensors[node.name] = _tensor_record(node.name, 'activation', meta, pol, 'tensor', node.name,
                                                consumers[node.name], total_bytes=meta_bytes)
            reads = {}
            first = True
            for arg in _flatten(list(node.args) + list(node.kwargs.values())):
                if not (hasattr(arg, 'name') and arg.name in tensors):
                    continue
                root = alias.get(arg.name) or arg.name
                full = tensors[root]['bytes']
                size = tensors[arg.name]['bytes']
                if first and op_name(node.target) in GATHER and tensors[root]['kind'] != 'activation':
                    size = min(size, meta_bytes)   # a gather reads the rows it returns, not the whole table
                first = False
                # several views of one source read their parts (capped at the source); a direct read reads it all
                reads[root] = min(full, reads.get(root, 0) + size) if size < full else full
            in_bytes = sum(reads.values())
            weight_bytes = sum(size for name, size in reads.items()
                               if tensors[name]['kind'] in ('parameter', 'buffer', 'constant'))
            if op_name(node.target).startswith(HOP_PREFIXES):
                sub_macs, sub_padded, sub_vpu = _subgraph_work(node, target, tile)
                gemms = [{'batch': 1, 'm': 0, 'k': 0, 'n': 0, 'macs': sub_macs, 'padded_macs': sub_padded,
                          'opaque': True}] if sub_macs else []
                vpu = sub_vpu
                cls, unit = 'subgraph', ('mxu' if sub_macs else 'vpu')
                unclassified.pop(op_name(node.target), None)
            for gemm, operands in zip(gemms, _gemm_operands(node, op_name(node.target))):
                gemm['a'], gemm['b'] = (alias.get(x) or x if x else None for x in operands)
            scope = _scope(node)
            if not scope:
                # Custom ops and some decompositions carry no module stack; give them the scope of their first scoped
                # input so they stay in their layer.
                scope = next((scopes[a] for a in reads if scopes.get(a)), '')
            scopes[node.name] = scope
            record = {
                'name': node.name, 'op': str(node.target), 'class': cls, 'unit': unit, 'scope': scope,
                'layer': layer_of(scope, layer_pattern), 'shape': list(meta[0]) if meta else None,
                'dtype': meta[1] if meta else None,
                'macs': sum(g['macs'] for g in gemms), 'padded_macs': sum(g['padded_macs'] for g in gemms),
                'gemms': gemms, 'vpu_ops': {k: int(v) for k, v in vpu.items() if v},
                'inputs': list(reads), 'reads': reads, 'in_bytes': in_bytes, 'out_bytes': meta_bytes, 'weight_bytes': weight_bytes,
            }
            nodes.append(record)
    outputs = []
    for name, kind in _output_names(target, graph):
        real = alias.get(name) or name
        if real in tensors:
            outputs.append({'name': real, 'kind': kind, 'bytes': tensors[real]['bytes']})
    work = {
        'schema': SCHEMA, 'workload': dict(workload or {}), 'policy': policy, 'tile': list(tile),
        'tensors': {k: v for k, v in tensors.items() if 'view_of' not in v},
        'outputs': outputs, 'unclassified': dict(unclassified), 'nodes': nodes,
    }
    work['totals'] = totals(nodes)
    work['layers'] = by_layer(nodes)
    if not keep_nodes:
        work['nodes'] = []
    return work


def _gemm_operands(node, name):
    """(A, B) operand tensor names for each GEMM of a node: A supplies the M rows, B is the K x N operand
    (the weight of a linear). Used for the capacity-aware traffic estimate."""
    def arg(i):
        return node.args[i].name if i < len(node.args) and hasattr(node.args[i], 'name') else None
    if name in ATTENTION:
        return [(arg(0), arg(1)), (None, arg(2))]
    index = {'mm': (0, 1), 'addmm': (1, 2), 'bmm': (0, 1), 'baddbmm': (1, 2), 'matmul': (0, 1), 'linear': (0, 1),
             'qlinear': (0, 2), 'qconv2d': (0, 2), 'qk_matmul': (0, 2), 'pv_matmul': (0, 2), 'convolution': (0, 1),
             '_convolution': (0, 1), 'conv1d': (0, 1), 'conv2d': (0, 1), 'conv3d': (0, 1)}.get(name)
    return [(arg(index[0]), arg(index[1]))] if index else [(None, None)]


def _subgraph_work(node, program, tile):
    """MACs, padded MACs and VPU ops inside a higher-order op's submodule (for example the rotary embedding
    that transformers wraps in `wrap_with_set_grad_enabled`). Bytes stay with the wrapper node."""
    root = program.graph_module if hasattr(program, 'graph_module') else program
    macs = padded = 0
    vpu = defaultdict(int)
    for arg in node.args:
        if hasattr(arg, 'op') and arg.op == 'get_attr':
            sub = getattr(root, arg.target, None)
            if sub is None or not hasattr(sub, 'graph'):
                continue
            for inner in sub.graph.nodes:
                if inner.op != 'call_function':
                    continue
                if op_name(inner.target).startswith(HOP_PREFIXES):
                    m, p, v = _subgraph_work(inner, sub, tile)
                else:
                    _, _, gemms, _, v = classify(inner, tile)
                    m, p = sum(g['macs'] for g in gemms), sum(g['padded_macs'] for g in gemms)
                macs, padded = macs + m, padded + p
                for k, n in v.items():
                    vpu[k] += n
    return macs, padded, dict(vpu)


def _root(arg):
    """Follow view chains back to the tensor that owns the storage."""
    seen = 0
    while hasattr(arg, 'op') and arg.op == 'call_function' and op_name(arg.target) in VIEW and arg.args and seen < 64:
        arg = arg.args[0]
        seen += 1
    return arg.name


def _tensor_record(name, kind, meta, policy, role, producer, consumers, total_bytes=None):
    shape, dtype = meta if meta else ((), 'float32')
    nbytes = total_bytes if total_bytes is not None else _prod(shape) * policy.element_bytes(dtype, role)
    return {'name': name, 'kind': kind, 'shape': list(shape), 'dtype': dtype, 'bytes': int(nbytes), 'role': role,
            'producer': producer, 'consumers': list(consumers)}


def _sum_nodes(nodes):
    t = {'nodes': len(nodes), 'macs': 0, 'padded_macs': 0, 'vpu_ops': defaultdict(int), 'in_bytes': 0,
         'out_bytes': 0, 'weight_bytes': 0, 'mxu_nodes': 0}
    for n in nodes:
        t['macs'] += n['macs']
        t['padded_macs'] += n['padded_macs']
        t['in_bytes'] += n['in_bytes']
        t['out_bytes'] += n['out_bytes']
        t['weight_bytes'] += n['weight_bytes']
        t['mxu_nodes'] += n['unit'] == 'mxu'
        for k, v in n['vpu_ops'].items():
            t['vpu_ops'][k] += v
    t['vpu_ops'] = dict(t['vpu_ops'])
    t['flops'] = 2 * t['macs']
    t['vpu_ops_total'] = sum(t['vpu_ops'].values())
    t['padding_efficiency'] = t['macs'] / t['padded_macs'] if t['padded_macs'] else None
    return t


def totals(nodes):
    return _sum_nodes(nodes)


def by_layer(nodes):
    groups = OrderedDict()
    for n in nodes:
        groups.setdefault(n['layer'], []).append(n)
    return OrderedDict((layer, _sum_nodes(items)) for layer, items in groups.items())


def extract_kernel(work, op=None, layer=None):
    """The matching nodes of a counted graph (work with node records) as a standalone kernel work dict.

    `op` matches a node whose whole name matches it (`qlinear_1`) or whose module path ends with it
    (`layers.0.self_attn.q_proj`); `layer` matches the end of a node's layer name. The kernel reads every tensor
    its nodes read that it does not produce (activations from outside become kernel inputs) and writes every output
    that leaves it (read outside, a graph output, or read by no node of the kernel), each once: that is its Q.ideal."""
    if bool(op) == bool(layer):
        raise ValueError('pass one of --op REGEX (a node name or the end of its module path) or --layer REGEX')
    if not work.get('nodes'):
        raise ValueError('the work has no node records (pass a .pt2 graph, a factory, or a work file written with '
                         'intensity --level op)')
    nodes = [n for n in work['nodes'] if n['class'] not in ('view', 'create')]
    try:
        tail = re.compile(f'(?:{op or layer})$')
        chosen = [n for n in nodes if (re.fullmatch(op, n['name']) or tail.search(n.get('scope') or ''))] if op else \
            [n for n in nodes if tail.search(n.get('layer') or '')]
    except re.error as error:
        raise ValueError(f'bad regular expression: {error}') from None
    if not chosen:
        what, key = (op, 'name') if op else (layer, 'layer')
        near = list(dict.fromkeys(n[key] for n in nodes if what.split('.')[-1] in n[key]))
        raise ValueError(f'no node matches {what!r}' + (f'; close: {", ".join(near[:6])}' if near else
                                                         '; list node names with intensity TARGET --level op'))
    inside = {n['name'] for n in chosen}
    tensors = work['tensors']
    read_inside, read_outside = set(), set()
    for n in work['nodes']:
        (read_inside if n['name'] in inside else read_outside).update(n.get('reads', {}))
    graph_outputs = {o['name'] for o in work.get('outputs', ())}
    sub_tensors, outputs = {}, []
    for n in chosen:
        for name in n.get('reads', {}):
            if name in tensors:
                t = dict(tensors[name])
                if name not in inside and t['kind'] not in ('parameter', 'buffer', 'constant', 'input'):
                    t['kind'] = 'input'        # produced outside the kernel: it arrives from DRAM
                sub_tensors[name] = t
        if n['name'] in tensors:
            sub_tensors[n['name']] = dict(tensors[n['name']])
            if n['name'] in read_outside or n['name'] in graph_outputs or n['name'] not in read_inside:
                outputs.append({'name': n['name'], 'kind': 'output', 'bytes': tensors[n['name']]['bytes']})
    selector = f'--op {op}' if op else f'--layer {layer}'
    label = chosen[0]['name'] if len(chosen) == 1 else f'{len(chosen)} nodes ({selector})'
    return {'schema': SCHEMA, 'workload': dict(work.get('workload') or {}, kernel=selector, label=label),
            'policy': work.get('policy'), 'tile': work['tile'], 'tensors': sub_tensors, 'outputs': outputs,
            'unclassified': {}, 'nodes': chosen, 'totals': totals(chosen), 'layers': by_layer(chosen)}
