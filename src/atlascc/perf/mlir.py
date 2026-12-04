"""Work and bytes of an MLIR program, in the same work dict as `workload.analyze()`.

Input is a linalg-on-tensors program such as model2MLIR's `model.mlir`, in generic form. `analyze_mlir(path)` returns
the `atlas.perf.work` dict, so traffic, metrics, roofline, scale_batch and the census use it unchanged. Each top-level
op of the entry function is one node.

Parsing uses Merlin's reader (`merlin.compiler.frontend.ir`) if it is importable, else xDSL with the same dialects.
Ops of other dialects, such as `atlas.*`, parse as unregistered ops.

Counting rules:

- A structured op's body runs once per point of its iteration domain. An `scf.for` multiplies its body by its trip
  count. The trip count must be constant; bounds such as `(iv, iv + 16)` are fine. Other bounds are refused, as are
  dynamic shapes and other control flow.
- A MAC is a `math.fma`, or an add of a product of two different operands, that accumulates into a reduction
  output or an `scf.for` iter_arg. GEMM sizes come from the indexing maps (or from the `tensor.extract` indices for
  loops in a body). `W_padded` rounds M, K and N up to the tile.
- Named matmuls, convolutions and the Atlas ops use the same shapes as `workload.py`.
- Each other body op counts once per execution as `binary`, `unary` or `transcendental`. A combiner that folds one
  element into an accumulator counts as `reduction`. So does a `select` between an element and an accumulator;
  selects that share a condition count once.
- These count 0: constants, index arithmetic, `tensor.extract`, casts, and integer ops on a float's bits (model2MLIR's
  flush-to-zero code).
- Combiners that only merge partial results (reduction trees, adding zero) are `order_ops`. They are reported on
  the node and in `work['mlir']`, not in `vpu_ops`.
- Reshapes, slices, `linalg.transpose`, `linalg.broadcast` and a generic that only yields its input are views.
  As in `workload.py`, a view has no node and reads its own size, capped at its source.
- A node reads the tensor operands its body uses and the tensors it reads with `tensor.extract` (at most one element
  per extract, so a gather reads only its rows). `tensor.empty`, `tensor.splat` and `linalg.fill` cost 0 bytes.
- Dtypes come from the tensor types. The default policy is `captured` when the program has Atlas ops, else `atlas`.
- Argument kinds come from `prov.arg_kind`. Without it, arguments feeding an MXU weight are parameters and the rest
  are inputs. Dense constants are constants. Function results are outputs.
- Layers come from `prov.fqn`, else from a `loc("module.path")` name. Without either, the program is one layer.

FX and MLIR counts of the same program (TinyLlama decode and prefill, SmolVLA prefix, denoise and action decode):
W and W_padded are equal. The other differences come from what model2MLIR decomposes or drops, op by op:

- `silu` becomes sigmoid (neg, exp, add, div) and a mul: 1 unary and 3 binary more per element. `gelu` becomes 8
  binary ops and a tanh: 8 binary more.
- `mean` divides by N: 1 binary more per row. `layer_norm` also squares and divides: 1 binary more per element and
  3 per row. `reciprocal` becomes a divide: binary, not transcendental. A cast to bool becomes `cmpf`: 1 binary.
- Decomposed ops write their intermediates. Q_unfused grows, and so does Q_vmem_estimate where they do not fit in VMEM
  (silu in TinyLlama prefill, softmax and layer_norm in SmolVLA). GEMM re-read bytes are the same.
- FX counts a `to` to the same dtype, `empty_like` and `new_ones` as copies; MLIR has no such ops. FX counts
  `contiguous` and `clone` after a permute; MLIR has none and its transpose is a view.
- In-place `copy_` into a slice becomes an `insert_slice` that reads and writes the whole tensor.
- model2MLIR folds `arange` into constants, which Q_compulsory reads once.

`compare(fx, mlir)` gives the table and `explain(fx, mlir)` the per-op differences.
"""

import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

from . import workload as wl

SCHEMA = wl.SCHEMA

# Value flags inside a structured op's body.
IDX, CONST, ELEM, PARTIAL, CHAIN, BITS = 1, 2, 4, 8, 16, 32

BINARY = {
    'arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf', 'arith.remf', 'arith.maximumf', 'arith.minimumf',
    'arith.maxnumf', 'arith.minnumf', 'arith.cmpf', 'arith.cmpi', 'arith.select', 'arith.addi', 'arith.subi',
    'arith.muli', 'arith.divsi', 'arith.divui', 'arith.remsi', 'arith.remui', 'arith.ceildivsi', 'arith.ceildivui',
    'arith.floordivsi', 'arith.andi', 'arith.ori', 'arith.xori', 'arith.shli', 'arith.shrsi', 'arith.shrui',
    'arith.maxsi', 'arith.maxui', 'arith.minsi', 'arith.minui', 'arith.mulsi_extended', 'arith.mului_extended',
    'arith.addui_extended', 'math.powf', 'math.fpowi', 'math.ipowi', 'math.atan2', 'math.copysign',
}
UNARY = {'arith.negf', 'math.absf', 'math.absi', 'math.floor', 'math.ceil', 'math.round', 'math.roundeven',
         'math.trunc', 'math.isnan', 'math.isinf', 'math.isfinite', 'math.isnormal', 'math.ctlz', 'math.cttz',
         'math.ctpop'}
TRANSCENDENTAL = {'math.exp', 'math.exp2', 'math.expm1', 'math.log', 'math.log2', 'math.log10', 'math.log1p',
                  'math.tanh', 'math.rsqrt', 'math.sqrt', 'math.cbrt', 'math.sin', 'math.cos', 'math.tan',
                  'math.asin', 'math.acos', 'math.atan', 'math.sinh', 'math.cosh', 'math.asinh', 'math.acosh',
                  'math.atanh', 'math.erf', 'math.erfc'}
CONVERSION = {'arith.extf', 'arith.truncf', 'arith.sitofp', 'arith.uitofp', 'arith.fptosi', 'arith.fptoui',
              'arith.extsi', 'arith.extui', 'arith.trunci', 'arith.index_cast', 'arith.index_castui', 'arith.bitcast',
              'arith.scaling_extf', 'arith.scaling_truncf'}
COMBINER = {'arith.addf', 'arith.addi', 'arith.mulf', 'arith.muli', 'arith.maximumf', 'arith.minimumf',
            'arith.maxnumf', 'arith.minnumf', 'arith.maxsi', 'arith.minsi', 'arith.maxui', 'arith.minui',
            'arith.andi', 'arith.ori', 'arith.xori'}
CLASS = {**{n: 'binary' for n in BINARY}, **{n: 'unary' for n in UNARY},
         **{n: 'transcendental' for n in TRANSCENDENTAL}}

VIEW = {'tensor.expand_shape', 'tensor.collapse_shape', 'tensor.reshape', 'tensor.cast', 'tensor.extract_slice',
        'linalg.transpose', 'linalg.broadcast'}
COPY = {'tensor.concat', 'tensor.insert_slice', 'tensor.pad', 'linalg.copy', 'tensor.insert', 'tensor.gather',
        'tensor.scatter'}
SCALAR_BROADCAST = {'tensor.splat', 'linalg.fill'}
CONTROL = {'scf.if', 'scf.while', 'scf.parallel', 'scf.forall', 'scf.execute_region', 'scf.index_switch', 'cf.br',
           'cf.cond_br', 'cf.switch'}
NAMED_ELEMENTWISE = {
    'add': 'binary', 'sub': 'binary', 'mul': 'binary', 'div': 'binary', 'div_unsigned': 'binary', 'max': 'binary',
    'min': 'binary', 'powf': 'binary', 'select': 'binary', 'square': 'binary', 'reciprocal': 'binary',
    'exp': 'transcendental', 'log': 'transcendental', 'sqrt': 'transcendental', 'rsqrt': 'transcendental',
    'tanh': 'transcendental', 'erf': 'transcendental', 'abs': 'unary', 'ceil': 'unary', 'floor': 'unary',
    'negf': 'unary', 'round': 'unary',
}
# Named contractions: the dims of A and B. b batch, m rows, n columns, k reduced; upper case is a second factor
# of the same dim (mmt4d tiles; the reduced batch of batch_reduce_matmul).
NAMED_MATMUL = {
    'matmul': ('mk', 'kn'), 'matmul_transpose_a': ('km', 'kn'), 'matmul_transpose_b': ('mk', 'nk'),
    'batch_matmul': ('bmk', 'bkn'), 'batch_matmul_transpose_a': ('bkm', 'bkn'),
    'batch_matmul_transpose_b': ('bmk', 'bnk'), 'batch_reduce_matmul': ('Kmk', 'Kkn'), 'matvec': ('mk', 'k'),
    'vecmat': ('k', 'kn'), 'batch_matvec': ('bmk', 'bk'), 'batch_vecmat': ('bk', 'bkn'), 'dot': ('k', 'k'),
    'quantized_matmul': ('mk', 'kn'), 'quantized_batch_matmul': ('bmk', 'bkn'),
    'mmt4d': ('MKmk', 'NKnk'), 'batch_mmt4d': ('bMKmk', 'bNKnk'),
}
ATLAS_WEIGHTS = {'qlinear': [2], 'qconv2d': [2], 'qk_matmul': [2], 'pv_matmul': [2]}   # as workload.py
ATLAS_PARAMETERS = {'qlinear': [2, 3], 'qconv2d': [2, 3]}     # codes and exponents of a quantized weight
ARG_KINDS = {'parameter': 'parameter', 'buffer': 'buffer', 'constant': 'constant', 'constant_tensor': 'constant',
             'custom_obj': 'constant', 'token': 'constant', 'input': 'input', 'user_input': 'input'}
DTYPES = {'bf16': 'bfloat16', 'f16': 'float16', 'f32': 'float32', 'f64': 'float64', 'i1': 'bool', 'i8': 'int8',
          'si8': 'int8', 'ui8': 'uint8', 'i16': 'int16', 'si16': 'int16', 'ui16': 'uint16', 'i32': 'int32',
          'si32': 'int32', 'ui32': 'uint32', 'i64': 'int64', 'si64': 'int64', 'ui64': 'uint64', 'index': 'int64',
          'f8E4M3FN': 'float8_e4m3fn', 'f8E5M2': 'float8_e5m2', 'f8E4M3FNUZ': 'float8_e4m3fnuz',
          'f8E5M2FNUZ': 'float8_e5m2fnuz', 'f8E8M0FNU': 'float8_e8m0fnu', 'complex<f32>': 'complex64',
          'complex<f64>': 'complex128'}
BYTES = dict(wl.DTYPE_BYTES, complex128=16)


class MlirError(ValueError):
    """A program this counter refuses (dynamic shapes or bounds, control flow) or cannot parse."""


# ---------------------------------------------------------------- parsing

def _parser():
    """(name, parse(text) -> module): Merlin's reader when importable, else xDSL with the same dialects."""
    try:
        from merlin.compiler.frontend import ir
        return 'merlin.compiler.frontend.ir', ir.parse
    except ImportError:
        pass
    try:
        import xdsl
        from xdsl.context import Context
        from xdsl.dialects.arith import Arith
        from xdsl.dialects.builtin import Builtin
        from xdsl.dialects.cf import Cf
        from xdsl.dialects.func import Func
        from xdsl.dialects.linalg import Linalg
        from xdsl.dialects.math import Math
        from xdsl.dialects.scf import Scf
        from xdsl.dialects.tensor import Tensor
        from xdsl.parser import Parser
    except ImportError as error:
        raise MlirError('MLIR input needs xdsl (pinned in locks/pip-compiler.txt: pip install xdsl==0.72.0), or '
                        'Merlin on PYTHONPATH (merlin/src)') from error

    def parse(text):
        ctx = Context(allow_unregistered=True)
        for dialect in (Builtin, Func, Arith, Math, Linalg, Tensor, Scf, Cf):
            ctx.load_dialect(dialect)
        return Parser(ctx, text).parse_module()
    return f'xdsl {getattr(xdsl, "__version__", "")}'.strip(), parse


_LOC_DEF = re.compile(r'^(#loc\d*)\s*=\s*loc\((.*)\)\s*$', re.M)


def inline_locations(text):
    """Replace each `#locN` reference by its definition (`#locN = loc(...)`) and drop the definitions. xDSL does not
    resolve these aliases when they are defined after use, as MLIR prints them."""
    defs = dict(_LOC_DEF.findall(text))
    if not defs:
        return text
    text = _LOC_DEF.sub('', text)
    for _ in range(8):      # aliases may refer to aliases
        new = re.sub(r'#loc\d*\b', lambda m: defs.get(m.group(0), m.group(0)), text)
        if new == text:
            break
        text = new
    return text


def parse(source):
    """Parse MLIR text or a file path. Returns (module, parser name)."""
    path = None
    looks_like_path = isinstance(source, str) and '\n' not in source and len(source) < 4096 and '"' not in source
    if isinstance(source, Path) or (looks_like_path and (Path(source).is_file() or source.endswith('.mlir'))):
        path = Path(source)
        text = path.read_text()     # FileNotFoundError (an OSError) for a missing file
    else:
        text = source
    name, fn = _parser()
    try:
        return fn(inline_locations(text)), name
    except Exception as error:     # xDSL raises its own ParseError and VerifyException
        raise MlirError(f'{path or "MLIR text"}: cannot parse with {name}: {str(error).strip()[:600]}') from error


# ---------------------------------------------------------------- IR helpers

def _op_name(op):
    return op.op_name.data if op.name == 'builtin.unregistered' else op.name


def _attr(op, key):
    value = op.attributes.get(key)
    return value if value is not None else op.properties.get(key)


def _text(value):
    if value is None:
        return None
    data = getattr(value, 'data', value)
    return data if isinstance(data, str) else str(value)


def _texts(value):
    if value is None:
        return []
    return [_text(v) for v in getattr(value, 'data', ())]


def _literal(op, key):
    """A model2MLIR `m2m.literal.<key>` attribute (JSON text) as a Python value, or None."""
    text = _text(_attr(op, f'm2m.literal.{key}'))
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _ints(value):
    if value is None:
        return None
    if hasattr(value, 'get_values'):
        return [int(v) for v in value.get_values()]
    return [int(getattr(v, 'data', v)) for v in getattr(value, 'data', value)]


def _is_tensor(t):
    return hasattr(t, 'get_shape') and hasattr(t, 'element_type') and 'Tensor' in type(t).__name__


def _shape(t, where=''):
    if not _is_tensor(t):
        return None
    shape = tuple(int(s) for s in t.get_shape())
    if any(s < 0 for s in shape):
        raise MlirError(f'{where}: dynamic shape {t} is not counted; export with static shapes')
    return shape


def _dtype(t):
    text = str(getattr(t, 'element_type', t))
    if text in DTYPES:
        return DTYPES[text]
    m = re.fullmatch(r'[su]?i(\d+)', text)
    if m:
        return f'int{m.group(1)}'
    return text


def _element_bits_bytes(dtype):
    m = re.fullmatch(r'u?int(\d+)', dtype)
    if dtype not in BYTES and m:
        return max(1, -(-int(m.group(1)) // 8))
    return BYTES.get(dtype, 4)


def _is_index(t):
    return str(t) == 'index'


def _is_float(t):
    return str(t).startswith(('f', 'bf'))


def _int_attr(attr):
    data = getattr(getattr(attr, 'value', None), 'data', None)
    return int(data) if isinstance(data, int) else 0


def _defining_op(value):
    """The op that defines an SSA value, or None for a block argument."""
    owner = getattr(value, 'op', None)
    return owner if owner is not None and hasattr(owner, 'operands') else None


def _uses(value):
    return sum(1 for _ in value.uses)


def _int_constant(op):
    value = _attr(op, 'value')
    inner = getattr(value, 'value', None)
    data = getattr(inner, 'data', None)
    return int(data) if isinstance(data, int) and not isinstance(data, bool) else None


def _numel(shape):
    return math.prod(shape) if shape is not None else 0


def _segments(op):
    """(inputs, outputs) operands of a destination-style op."""
    sizes = _ints(op.properties.get('operandSegmentSizes'))
    operands = list(op.operands)
    if sizes and len(sizes) >= 2:
        return operands[:sizes[0]], operands[sizes[0]:sizes[0] + sizes[1]]
    return operands[:-1], operands[-1:]


def _maps(op):
    maps = op.properties.get('indexing_maps')
    return [m.data for m in maps.data] if maps is not None else None


def _dim_positions(amap):
    """Positions of the dims each result of an affine map uses (None for a result that is not a single dim)."""
    out = []
    for expr in amap.results:
        out.append(expr.position if type(expr).__name__ == 'AffineDimExpr' else None)
    return out


def _used_dims(amap):
    dims = set()
    for expr in amap.results:
        dims |= set(expr.used_dims()) if hasattr(expr, 'used_dims') else set()
    return dims


# ---------------------------------------------------------------- index arithmetic (trip counts)

class _Linear:
    """Index values as linear forms {symbol: coefficient} + constant, enough to prove `ub - lb` constant."""

    def __init__(self):
        self.memo = {}

    def __call__(self, value):
        if value in self.memo:
            return self.memo[value]
        result = ({value: 1}, 0)
        owner = _defining_op(value)
        if owner is not None:
            name = _op_name(owner)
            if name == 'arith.constant' and _int_constant(owner) is not None:
                result = ({}, _int_constant(owner))
            elif name in ('arith.addi', 'arith.subi'):
                (ca, ka), (cb, kb) = self(owner.operands[0]), self(owner.operands[1])
                sign = 1 if name == 'arith.addi' else -1
                coeffs = dict(ca)
                for k, v in cb.items():
                    coeffs[k] = coeffs.get(k, 0) + sign * v
                result = ({k: v for k, v in coeffs.items() if v}, ka + sign * kb)
            elif name == 'arith.muli':
                (ca, ka), (cb, kb) = self(owner.operands[0]), self(owner.operands[1])
                if not ca:
                    result = ({k: v * ka for k, v in cb.items()}, ka * kb)
                elif not cb:
                    result = ({k: v * kb for k, v in ca.items()}, ka * kb)
            elif name in ('arith.index_cast', 'arith.index_castui'):
                result = self(owner.operands[0])
        self.memo[value] = result
        return result

    def trip(self, op, where='scf.for'):
        lb, ub, step = (self(v) for v in op.operands[:3])
        diff = dict(ub[0])
        for k, v in lb[0].items():
            diff[k] = diff.get(k, 0) - v
        if any(diff.values()) or step[0] or step[1] <= 0:
            raise MlirError(f'{where}: scf.for with dynamic bounds is not counted; ub - lb and step must be constant')
        return max(0, -(-(ub[1] - lb[1]) // step[1]))


# ---------------------------------------------------------------- structured op bodies

class _Body:
    """Dynamic op counts of one structured op's region: every op once per iteration point, times the trip count of
    each enclosing scf.for. Classifies MACs, VPU ops by class, reduction-order ops and captured-tensor reads."""

    def __init__(self, op, linear, input_args, output_args, accumulate):
        self.op, self.linear = op, linear
        self.flags, self.dims, self.src, self.conv = {}, {}, {}, {}
        self.local = set()
        self.entries, self.entry_of = [], {}
        self.macs = 0
        self.mac_sources = []
        self.extracts = defaultdict(int)
        self.unclassified = Counter()
        self.fold_conditions = set()
        self.local_ops = set()
        for i, arg in enumerate(input_args):
            self.local.add(arg)
            self.flags[arg] = ELEM
            self.src[arg] = ('arg', i)
        for arg in output_args:
            self.local.add(arg)
            self.flags[arg] = (PARTIAL | CHAIN) if accumulate else ELEM
            self.src[arg] = ('out', arg.index)

    def flag(self, value):
        if value in self.flags:
            return self.flags[value]
        owner = _defining_op(value)
        if owner is not None and _op_name(owner) == 'arith.constant':
            return IDX if _is_index(value.type) else CONST
        return IDX if _is_index(value.type) else ELEM

    def vpu(self):
        out = defaultdict(int)
        for cls, n in self.entries:
            if cls and n and cls != 'order':
                out[cls] += n
        return dict(out)

    @property
    def order(self):
        return sum(n for cls, n in self.entries if cls == 'order')

    def _count(self, op, cls, n):
        self.entry_of[op] = len(self.entries)
        self.entries.append([cls, n])

    def _source(self, value):
        seen = 0
        while value in self.conv and seen < 16:
            value = self.conv[value]
            seen += 1
        return self.src.get(value, ('value', value))

    def _product(self, value):
        """The mulf/muli producing `value` (through conversions) when it multiplies two distinct elements and feeds
        only this accumulation: then the pair is one MAC."""
        seen = 0
        while value in self.conv and seen < 16:
            if _uses(value) != 1:
                return None
            value = self.conv[value]
            seen += 1
        owner = _defining_op(value)
        if owner is None or _op_name(owner) not in ('arith.mulf', 'arith.muli'):
            return None
        if _uses(value) != 1 or owner not in self.entry_of:
            return None
        a, b = owner.operands
        fa, fb = self.flag(a), self.flag(b)
        if not (fa & ELEM and fb & ELEM) or (fa | fb) & PARTIAL:
            return None
        sa, sb = self._source(a), self._source(b)
        return (owner, sa, sb) if sa != sb else None

    def _conditional_fold(self, op, flags, mult):
        """`select(c, x, acc)`: a min/max/argmin combiner written as compare + select. One reduction per element,
        counted once for all selects sharing the predicate (value and index of an argmin); the ops that only compute
        the predicate belong to the combiner."""
        _, fa, fb = flags
        chain = [i for i, f in ((1, fa), (2, fb)) if f & CHAIN]
        if len(chain) != 1:
            return False
        other = flags[3 - chain[0]]
        if other & PARTIAL or not other & (ELEM | IDX):
            return False
        condition = op.operands[0]
        if condition not in self.fold_conditions:
            self.fold_conditions.add(condition)
            self._count(op, 'reduction', mult)
            self._absorb(condition, set())
        return True

    def _absorb(self, value, absorbed):
        """Zero the counted ops that only compute a fold predicate (used by selects as condition or by such ops)."""
        owner = _defining_op(value)
        if owner is None or owner not in self.local_ops or owner in absorbed:
            return
        for use in value.uses:
            user = use.operation
            if user not in absorbed and not (_op_name(user) == 'arith.select' and use.index == 0):
                return
        absorbed.add(owner)
        if owner in self.entry_of:
            self.entries[self.entry_of[owner]][1] = 0
        for operand in owner.operands:
            self._absorb(operand, absorbed)

    def walk(self, block, mult):
        for o in block.ops:
            name = _op_name(o)
            if name in ('linalg.yield', 'scf.yield'):
                continue
            results = list(o.results)
            self.local.update(results)
            self.local_ops.add(o)
            if name == 'arith.constant':
                for r in results:
                    self.flags[r] = IDX if _is_index(r.type) else CONST
                continue
            if name == 'linalg.index':
                self.flags[results[0]] = IDX
                self.dims[results[0]] = frozenset([_int_attr(_attr(o, 'dim'))])
                continue
            if name == 'tensor.extract':
                tensor, indices = o.operands[0], o.operands[1:]
                if tensor not in self.local:
                    self.extracts[tensor] += mult
                used = set()
                data = False
                for i in indices:
                    used |= self.dims.get(i, frozenset())
                    data |= bool(self.flag(i) & (ELEM | PARTIAL))
                self.flags[results[0]] = ELEM
                self.src[results[0]] = ('tensor', tensor, frozenset(used | ({'data'} if data else set())))
                continue
            if name == 'scf.for':
                trip = self.linear.trip(o, f'scf.for in the body of {_op_name(self.op)}')
                body = o.regions[0].blocks[0]
                self.local.update(body.args)
                self.flags[body.args[0]] = IDX
                self.dims[body.args[0]] = frozenset()
                for arg in body.args[1:]:
                    self.flags[arg] = PARTIAL | CHAIN
                self.walk(body, mult * trip)
                for r in results:
                    self.flags[r] = PARTIAL
                continue
            if o.regions:
                raise MlirError(f'{name} inside the body of {_op_name(self.op)} is not counted (data-dependent '
                                'control flow)')
            if not results:
                continue
            flags = [self.flag(v) for v in o.operands]
            union = 0
            for f in flags:
                union |= f
            r = results[0]
            dims = frozenset().union(*(self.dims.get(v,
                                                     frozenset()) for v in o.operands)) if o.operands else frozenset()
            if _is_index(r.type) or not union & (ELEM | PARTIAL):
                # addressing, or arithmetic on constants and indices only (iota): no element work
                self.flags[r] = (IDX if (_is_index(r.type) or union & IDX) else CONST) | (union & ELEM)
                self.dims[r] = dims
                if name in CONVERSION:
                    self.conv[r] = o.operands[0]
                continue
            if name in CONVERSION:
                src = o.operands[0]
                f = flags[0]
                if name == 'arith.bitcast' and _is_float(src.type) and not _is_float(r.type):
                    f |= BITS
                elif name == 'arith.bitcast' and _is_float(r.type):
                    f &= ~BITS
                self.flags[r] = f
                self.conv[r] = src
                if src in self.src:
                    self.src[r] = self.src[src]
                continue
            if union & BITS:
                # integer manipulation of a float's bits (flush-to-zero, rounding emulation): a format detail
                self.flags[r] = union | BITS
                src = next((v for v in o.operands if v in self.src), None)
                if src is not None:
                    self.src[r] = self.src[src]
                continue
            if name == 'math.fma' and len(flags) == 3:
                fa, fb, fc = flags
                if fc & CHAIN and fa & ELEM and fb & ELEM and not (fa | fb) & PARTIAL:
                    self.macs += mult
                    self.mac_sources.append((self._source(o.operands[0]), self._source(o.operands[1])))
                    self.flags[r] = PARTIAL | CHAIN
                    continue
                self._count(o, 'binary', 2 * mult)
                self.flags[r] = union & ~CHAIN
                continue
            if name == 'arith.select' and len(flags) == 3 and self._conditional_fold(o, flags, mult):
                self.flags[r] = PARTIAL | CHAIN
                continue
            if name in COMBINER and len(flags) == 2:
                chain = [i for i, f in enumerate(flags) if f & CHAIN]
                if len(chain) == 1:
                    other = 1 - chain[0]
                    fo = flags[other]
                    if fo & ELEM and not fo & PARTIAL:
                        product = self._product(o.operands[other]) if name in ('arith.addf', 'arith.addi') else None
                        if product is not None:
                            mul, sa, sb = product
                            self.entries[self.entry_of[mul]][1] = 0
                            self.macs += mult
                            self.mac_sources.append((sa, sb))
                        else:
                            self._count(o, 'reduction', mult)
                        self.flags[r] = PARTIAL | CHAIN
                        continue
                if union & PARTIAL and all(f & (PARTIAL | CONST) for f in flags) and str(r.type) != 'i1':
                    self._count(o, 'order', mult)
                    self.flags[r] = PARTIAL | (CHAIN if chain else 0)
                    continue
            cls = CLASS.get(name)
            if cls is None:
                self.unclassified[name] += 1
            else:
                self._count(o, cls, mult)
            for res in results:
                self.flags[res] = union & ~CHAIN


def _domain(maps, shapes, where):
    nloops = maps[0].num_dims if maps else 0
    size = [None] * nloops
    for amap, shape in zip(maps, shapes):
        if shape is None:
            continue
        for pos, extent in zip(_dim_positions(amap), shape):
            if pos is not None:
                size[pos] = extent
    if any(s is None for s in size):
        raise MlirError(f'{where}: cannot infer the iteration domain from the indexing maps')
    return size


def _contraction_dims(body, domain, iterators, maps, inputs):
    """(batch, m, k, n, A value, B value) of the MACs in a body, or None when the operands cannot be traced."""
    if not body.mac_sources:
        return None
    sa, sb = body.mac_sources[0]
    parallel = [d for d, t in enumerate(iterators) if t == 'parallel']

    def dims_and_value(src):
        if src[0] == 'arg' and maps is not None:
            return _used_dims(maps[src[1]]), inputs[src[1]]
        if src[0] == 'tensor':
            return set(src[2]) - {'data'}, src[1]
        return None, None
    da, a = dims_and_value(sa)
    db, b = dims_and_value(sb)
    if da is None or db is None:
        return None
    batch = math.prod(domain[d] for d in parallel if (d in da) == (d in db))
    m = math.prod(domain[d] for d in parallel if d in da and d not in db)
    n = math.prod(domain[d] for d in parallel if d in db and d not in da)
    if not batch * m * n or body.macs % (batch * m * n):
        return None
    return batch, m, body.macs // (batch * m * n), n, a, b


def _conv_gemm(short, x, w, out):
    """(groups, M, K, N) of a named convolution from its layout letters (`conv_2d_nhwc_hwcf`, `depthwise_conv_2d_nchw_chw`
    ...), following the FX rule: M = batch x output pixels, K = input channels per group x kernel, N = outputs per group."""
    m = re.fullmatch(r'(depthwise_)?conv_(\d)d(?:_([a-z]+)_([a-z]+))?(?:_q)?', short)
    if not m:
        return None
    depthwise, rank, in_layout, f_layout = bool(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    spatial = {1: 'w', 2: 'hw', 3: 'dhw'}[rank]
    if in_layout is None:
        in_layout, f_layout = spatial, spatial
    if depthwise:
        out_layout = in_layout + ('m' if 'm' in f_layout else '')
    else:
        out_layout = in_layout.replace('c', 'f') if 'c' in in_layout else in_layout
    if len(in_layout) != len(x) or len(f_layout) != len(w) or len(out_layout) != len(out):
        return None
    xs, fs, os_ = dict(zip(in_layout, x)), dict(zip(f_layout, w)), dict(zip(out_layout, out))
    pixels = os_.get('n', 1) * math.prod(os_[s] for s in spatial)
    kernel = math.prod(fs[s] for s in spatial)
    if depthwise:
        return xs.get('c', 1), pixels, kernel, fs.get('m', 1)
    return fs.get('g', 1), pixels, fs.get('c', 1) * kernel, fs.get('f', 1)


# ---------------------------------------------------------------- the program walk

class _Policy:
    def __init__(self, name):
        if name not in ('atlas', 'captured'):
            raise ValueError(f'unknown dtype policy {name!r}; use atlas or captured')
        self.name = name

    def element_bytes(self, dtype, role):
        if self.name == 'captured' or not wl._is_float(dtype):
            return _element_bits_bytes(dtype)
        return 1 if role == 'mxu_weight' else 2


class _Program:
    def __init__(self, function, policy, tile, layer_pattern, weights):
        self.function, self.pol, self.tile, self.layer_pattern = function, policy, tuple(tile), layer_pattern
        self.weights, self.parameters = weights   # MXU weight operand roots, parameter roots (from a first pass)
        self.found_weights, self.found_parameters = set(), set()
        self.names, self.alias, self.scopes = {}, {}, {}
        self.tensors = OrderedDict()
        self.nodes, self.outputs = [], []
        self.unclassified = Counter()
        self.consumers = defaultdict(list)
        self.counters = Counter()
        self.linear = _Linear()
        self.order_ops = 0
        self.arg_kinds = 'none'
        self.scoped = False
        self.empties = set()

    # ---- naming and tensors

    def _fresh(self, base):
        base = re.sub(r'\W', '_', base) or 'v'
        while True:
            name = f'{base}_{self.counters[base]}' if self.counters[base] else base
            self.counters[base] += 1
            if name not in self.tensors and name not in self.alias:
                return name

    def _record(self, name, kind, value_type, role, producer, total_bytes=None):
        shape = _shape(value_type, name) or ()
        dtype = _dtype(value_type)
        nbytes = total_bytes if total_bytes is not None else _numel(shape) * self.pol.element_bytes(dtype, role)
        rec = {'name': name, 'kind': kind, 'shape': list(shape), 'dtype': dtype, 'bytes': int(nbytes), 'role': role,
               'producer': producer, 'consumers': []}
        self.tensors[name] = rec
        return rec

    def _root(self, name):
        return self.alias.get(name, name)

    def _view(self, value, source):
        """`value` is a view of `source`: own size, capped at the source's."""
        if source not in self.names:
            self.empties.add(value)
            return
        src = self.names[source]
        root = self._root(src)
        if root not in self.tensors:
            self.empties.add(value)
            return
        name = self._fresh('view')
        self.names[value] = name
        self.alias[name] = root
        rec = self.tensors[root]
        own = _numel(_shape(value.type, name)) * self.pol.element_bytes(_dtype(value.type), rec['role'])
        self.tensors[name] = dict(rec, name=name, view_of=root, bytes=min(int(own), rec['bytes']),
                                  shape=list(_shape(value.type, name)), consumers=[])

    # ---- arguments, constants, outputs

    def arguments(self):
        block = self.function.body.blocks[0]
        attrs = self.function.properties.get('arg_attrs') or self.function.attributes.get('arg_attrs')
        attrs = list(attrs.data) if attrs is not None else []
        if attrs and any('prov.arg_kind' in a.data for a in attrs):
            self.arg_kinds = 'prov.arg_kind'
        else:
            self.arg_kinds = 'heuristic: arguments feeding an MXU weight operand are parameters, the rest inputs'
        for i, arg in enumerate(block.args):
            if not _is_tensor(arg.type):
                continue
            entry = attrs[i].data if i < len(attrs) else {}
            name = _text(entry.get('prov.arg_name')) or arg.name_hint or f'arg{i}'
            name = self._fresh(name)
            kind = ARG_KINDS.get(_text(entry.get('prov.arg_kind')) or '', None)
            if kind is None:
                kind = 'parameter' if name in self.parameters else 'input'
            role = 'mxu_weight' if name in self.weights else 'tensor'
            self.names[arg] = name
            self._record(name, kind, arg.type, role, None)

    def returns(self, op):
        attrs = self.function.properties.get('res_attrs') or self.function.attributes.get('res_attrs')
        attrs = list(attrs.data) if attrs is not None else []
        for i, value in enumerate(op.operands):
            if value not in self.names:
                continue
            real = self._root(self.names[value])
            if real not in self.tensors:
                continue
            text = str(attrs[i]) if i < len(attrs) else ''
            kind = 'mutation' if 'mutation' in text else 'output'
            self.outputs.append({'name': real, 'kind': kind, 'bytes': self.tensors[real]['bytes']})

    # ---- nodes

    def _scope(self, op, reads):
        fqn = _text(_attr(op, 'prov.fqn'))
        if not fqn:
            loc = str(getattr(op, 'location', '') or '')
            m = re.search(r'loc\((?:fused(?:<[^>]*>)?\[)?"([^"]+)"\s*(?=[()\],])', loc)
            fqn = m.group(1) if m else ''
        if fqn:
            self.scoped = True
            return fqn
        return next((self.scopes[a] for a in reads if self.scopes.get(a)), '')

    def _source(self, op):
        src = {}
        for key, attr in (('aten', 'prov.aten'), ('region', 'prov.region_id'), ('fx_node', 'm2m.source_fx_node')):
            text = _text(_attr(op, attr))
            if text:
                src[key] = text
        sites = _texts(_attr(op, 'prov.original_sites'))
        if sites:
            src['sites'] = sites
        return src

    def node(self, op, cls, unit, operands, mult, gemms=(), vpu=None, weights=(), order=0, create_bytes=None):
        """One node record. `operands`: [(value, read size cap or None)]."""
        name_ = _op_name(op)
        results = [r for r in op.results if _is_tensor(r.type)]
        hint = results[0].name_hint if results and results[0].name_hint else name_.split('.')[-1]
        name = self._fresh(hint)
        reads = {}
        for value, cap in operands:
            if value not in self.names:
                continue
            vname = self.names[value]
            root = self._root(vname)
            if root not in self.tensors:
                continue
            self.consumers[vname].append(name)
            full = self.tensors[root]['bytes']
            size = self.tensors[vname]['bytes'] if vname in self.tensors else full
            if cap is not None:
                size = min(size, int(cap))
            reads[root] = min(full, reads.get(root, 0) + size) if size < full else full
        for index in weights:
            if index < len(op.operands) and op.operands[index] in self.names:
                self.found_weights.add(self._root(self.names[op.operands[index]]))
                self.found_parameters.add(self._root(self.names[op.operands[index]]))
        for index in ATLAS_PARAMETERS.get(name_.split('.', 1)[-1], []) if name_.startswith('atlas.') else []:
            if index < len(op.operands) and op.operands[index] in self.names:
                self.found_parameters.add(self._root(self.names[op.operands[index]]))
        out_bytes = 0
        sizes = []
        for r in results:
            nbytes = _numel(_shape(r.type, name)) * self.pol.element_bytes(_dtype(r.type), 'tensor')
            if create_bytes is not None:
                nbytes = create_bytes
            sizes.append(int(nbytes))
            out_bytes += int(nbytes)
        if results:
            self._record(name, 'activation', results[0].type, 'tensor', name, total_bytes=out_bytes)
            if len(results) == 1:
                self.names[results[0]] = name
            else:
                for k, (r, nbytes) in enumerate(zip(results, sizes)):
                    rname = f'{name}#{k}'
                    self.names[r] = rname
                    self.alias[rname] = name
                    self.tensors[rname] = dict(self.tensors[name], name=rname, view_of=name, bytes=nbytes,
                                               shape=list(_shape(r.type, name)), dtype=_dtype(r.type), consumers=[])
        scope = self._scope(op, reads)
        self.scopes[name] = scope
        gemms = [dict(g) for g in gemms]
        for g in gemms:
            g['batch'] *= mult
            g['macs'] *= mult
            g['padded_macs'] *= mult
        reads = {k: v * mult for k, v in reads.items()}
        weight_bytes = sum(v for k, v in reads.items() if self.tensors[k]['kind'] in ('parameter', 'buffer',
                                                                                      'constant'))
        shape = _shape(results[0].type, name) if results else None
        record = {
            'name': name, 'op': name_, 'class': cls, 'unit': unit, 'scope': scope,
            'layer': wl.layer_of(scope, self.layer_pattern), 'shape': list(shape) if shape is not None else None,
            'dtype': _dtype(results[0].type) if results else None,
            'macs': sum(g['macs'] for g in gemms), 'padded_macs': sum(g['padded_macs'] for g in gemms),
            'gemms': gemms, 'vpu_ops': {k: int(v) * mult for k, v in (vpu or {}).items() if v},
            'inputs': list(reads), 'reads': reads, 'in_bytes': sum(reads.values()), 'out_bytes': out_bytes * mult,
            'weight_bytes': weight_bytes,
        }
        source = self._source(op)
        if source:
            record['source'] = source
        if order:
            record['order_ops'] = int(order) * mult
            self.order_ops += int(order) * mult
        if mult > 1:
            record['trips'] = mult
        self.nodes.append(record)
        return record

    def _gemm(self, b, m, k, n, a=None, bval=None):
        g = wl._gemm(b, m, k, n, self.tile)
        g['a'] = self._root(self.names[a]) if a in self.names else None
        g['b'] = self._root(self.names[bval]) if bval in self.names else None
        return g

    # ---- op handlers

    def block(self, block, mult):
        for op in block.ops:
            name = _op_name(op)
            where = f'{name} ({_text(_attr(op, "prov.region_id")) or "no region id"})'
            if name == 'func.return':
                self.returns(op)
            elif name == 'scf.yield':
                continue
            elif name == 'scf.for':
                self.loop(op, mult)
            elif name in CONTROL:
                raise MlirError(f'{where}: control flow is not counted; only scf.for with static trip counts is')
            elif name == 'func.call':
                raise MlirError(f'{where}: calls are not counted; inline the callee (one function per program)')
            elif name == 'tensor.empty':
                self.empties.update(op.results)
            elif name in ('tensor.extract', 'tensor.dim'):
                continue        # scalar reads at top level carry no tensor work
            elif name == 'arith.constant':
                r = op.results[0]
                if _is_tensor(r.type):
                    cname = self._fresh('constant')
                    self.names[r] = cname
                    self._record(cname, 'constant', r.type, 'mxu_weight' if cname in self.weights else 'tensor', None)
            elif name in VIEW:
                self._view(op.results[0], op.operands[0])
            elif name in SCALAR_BROADCAST:
                self.node(op, 'create', 'none', [], mult, create_bytes=0)
            elif name == 'tensor.from_elements':
                self.node(op, 'create', 'none', [], mult)
            elif name in COPY:
                self.node(op, 'copy', 'data', [(v, None) for v in op.operands if _is_tensor(v.type)], mult)
            elif name.startswith('atlas.'):
                self.atlas(op, mult, where)
            elif name in ('linalg.generic', 'linalg.map', 'linalg.reduce', 'tensor.generate'):
                self.structured(op, mult, where)
            elif name.startswith('linalg.'):
                self.named(op, mult, where)
            elif name in CLASS and op.results and _is_tensor(op.results[0].type):
                cls = CLASS[name]       # arith/math on whole tensors: one op per element
                self.node(op, cls, 'vpu', [(v, None) for v in op.operands if _is_tensor(v.type)], mult,
                          vpu={cls: _numel(_shape(op.results[0].type, where))})
            elif name in CONVERSION and op.results and _is_tensor(op.results[0].type):
                self.node(op, 'copy', 'data', [(v, None) for v in op.operands if _is_tensor(v.type)], mult)
            elif any(_is_tensor(v.type) for v in list(op.operands) + list(op.results)):
                self.unclassified[name] += 1
                self.node(op, 'unclassified', 'none', [(v, None) for v in op.operands if _is_tensor(v.type)], mult)
            # scalar glue (index arithmetic, scalar constants and extracts) carries no tensor work

    def loop(self, op, mult):
        trip = self.linear.trip(op, f'scf.for ({_text(_attr(op, "prov.region_id")) or "top level"})')
        body = op.regions[0].blocks[0]
        for arg, init in zip(body.args[1:], op.operands[3:]):
            if init in self.names:
                self.names[arg] = self.names[init]
        self.block(body, mult * trip)
        terminator = list(body.ops)[-1]
        for res, value in zip(op.results, terminator.operands):
            if value in self.names:
                self.names[res] = self.names[value]

    def atlas(self, op, mult, where):
        short = _op_name(op).split('.', 1)[1]
        tensors = [(v, None) for v in op.operands if _is_tensor(v.type)]
        shapes = [_shape(v.type, where) for v in op.operands]
        out = _shape(op.results[0].type, where) if op.results else None
        n_out = _numel(out)
        if short in ('qlinear', 'qconv2d'):
            x, w = shapes[0], shapes[2]
            gemm = self._gemm(1, _numel(x[:-1]), x[-1], w[0], op.operands[0], op.operands[2])
            vpu = {'binary': n_out} if len(tensors) > 4 else {}
            self.node(op, 'matmul', 'mxu', tensors, mult, [gemm], vpu, ATLAS_WEIGHTS[short])
        elif short in ('qk_matmul', 'pv_matmul'):
            a, b = shapes[0], shapes[2]
            gemm = self._gemm(_numel(out[:-2]), a[-2], a[-1], b[-2], op.operands[0], op.operands[2])
            shift = _literal(op, 'pop_shift')
            vpu = {'binary': n_out} if short == 'pv_matmul' and shift not in (None, 0, '0') else {}
            self.node(op, 'matmul', 'mxu', tensors, mult, [gemm], vpu, ATLAS_WEIGHTS[short])
        elif short == 'quantize_act':
            n = _numel(shapes[0])
            vpu = {'unary': n} if _literal(op, 'mode') == 'static' else {'unary': n, 'reduction': n}
            self.node(op, 'quantize', 'vpu', tensors, mult, vpu=vpu)
        else:
            self.unclassified[_op_name(op)] += 1
            self.node(op, 'unclassified', 'none', tensors, mult)

    def structured(self, op, mult, where):
        name = _op_name(op)
        block = op.regions[0].blocks[0] if op.regions and op.regions[0].blocks else None
        if name == 'tensor.generate':
            inputs, outputs = [], []
            out_shape = _shape(op.results[0].type, where)
            domain, iterators, maps = list(out_shape), ['parallel'] * len(out_shape), None
        else:
            inputs, outputs = _segments(op)
            if name == 'linalg.reduce':
                domain = list(_shape(inputs[0].type, where))
                reduced = set(_ints(_attr(op, 'dimensions')) or [])
                iterators = ['reduction' if d in reduced else 'parallel' for d in range(len(domain))]
                maps = None
            elif name == 'linalg.map':
                domain = list(_shape(outputs[0].type, where))
                iterators, maps = ['parallel'] * len(domain), None
            else:
                maps = _maps(op)
                iterators = [str(i.data) for i in op.properties['iterator_types'].data]
                domain = _domain(maps, [_shape(v.type, where) for v in inputs + outputs], where)
        nin = len(inputs)
        args = list(block.args) if block is not None else []
        if name == 'linalg.generic' and self._passthrough(op, block, inputs, outputs, maps, iterators):
            return
        accumulate = 'reduction' in iterators
        body = _Body(op, self.linear, args[:nin], args[nin:], accumulate)
        points = math.prod(domain)
        if block is not None:
            body.walk(block, points)
        for k, v in body.unclassified.items():
            self.unclassified[k] += v
        operands = [(v, None) for v, a in zip(inputs, args) if _is_tensor(v.type) and a.uses]
        operands += [(v, None) for v, a in zip(outputs, args[nin:]) if _is_tensor(v.type) and a.uses]
        for tensor, count in body.extracts.items():
            if tensor in self.names and self.names[tensor] in self.tensors:
                rec = self.tensors[self.names[tensor]]
                numel = max(1, _numel(tuple(rec['shape'])))
                operands.append((tensor, count * rec['bytes'] / numel))
        vpu = body.vpu()
        gemms = []
        if body.macs:
            dims = _contraction_dims(body, domain, iterators, maps, inputs)
            if dims is None:
                # operands not traceable: rows are the leading parallel dims, columns the last one
                par = [domain[d] for d, t in enumerate(iterators) if t == 'parallel']
                m, n = (math.prod(par[:-1]), par[-1]) if par else (1, 1)
                if body.macs % (m * n):
                    m, n = 1, 1
                gemms = [self._gemm(1, m, body.macs // (m * n), n)]
            else:
                b, m, k, n, a, bval = dims
                gemms = [self._gemm(b, m, k, n, a, bval)]
                if bval in self.names:
                    self.found_weights.add(self._root(self.names[bval]))
                    self.found_parameters.add(self._root(self.names[bval]))
            cls, unit = 'matmul', 'mxu'
        elif vpu.get('reduction'):
            cls, unit = 'reduction', 'vpu'
        elif vpu:
            cls = next(c for c in ('transcendental', 'binary', 'unary') if vpu.get(c))
            unit = 'vpu'
        elif operands:
            cls, unit = 'copy', 'data'
        else:
            cls, unit = 'create', 'none'
        self.node(op, cls, unit, operands, mult, gemms, vpu, order=body.order)

    def _passthrough(self, op, block, inputs, outputs, maps, iterators):
        """A generic that only yields its input (identity, permuted or broadcast map) is a view. Returns True when
        handled as one."""
        if block is None or len(inputs) != 1 or len(outputs) != 1 or any(t != 'parallel' for t in iterators):
            return False
        ops = list(block.ops)
        if len(ops) != 1 or not _is_tensor(inputs[0].type) or ops[0].operands[0] is not block.args[0]:
            return False
        in_dims, out_dims = _dim_positions(maps[0]), _dim_positions(maps[1])
        in_shape = _shape(inputs[0].type)
        for pos, expr, extent in zip(in_dims, maps[0].results, in_shape):
            # a unit input dim read at constant 0 is a broadcast of that dim
            if pos is None and not (type(expr).__name__ == 'AffineConstantExpr' and expr.value == 0 and extent == 1):
                return False
        dims = [d for d in in_dims if d is not None]
        if None in out_dims or len(set(dims)) != len(dims):
            return False
        self._view(op.results[0], inputs[0])
        return True

    def named(self, op, mult, where):
        name = _op_name(op)
        short = name.split('.', 1)[1]
        inputs, outputs = _segments(op)
        tensors = [(v, None) for v in inputs if _is_tensor(v.type)]
        out = _shape(op.results[0].type, where) if op.results else None
        if short in NAMED_MATMUL:
            maps = _maps(op)
            a_letters, b_letters = NAMED_MATMUL[short]
            a, b = _shape(inputs[0].type, where), _shape(inputs[1].type, where)
            if maps is not None and len(maps) == 3 and short in ('matmul', 'batch_matmul'):
                dims = self._mapped_contraction(maps, inputs, outputs, where)
            else:
                size = dict(zip(a_letters, a))
                size.update(zip(b_letters, b))
                batch = size.get('b', 1)
                m = size.get('M', 1) * size.get('m', 1)
                n = size.get('N', 1) * size.get('n', 1)
                k = size.get('K', 1) * size.get('k', 1)
                dims = (batch, m, k, n)
            gemm = self._gemm(*dims, inputs[0], inputs[1])
            self.node(op, 'matmul', 'mxu', tensors + self._read_inits(op, outputs), mult, [gemm], {}, [1])
        elif short == 'contract':
            dims = self._mapped_contraction(_maps(op), inputs, outputs, where)
            gemm = self._gemm(*dims, inputs[0], inputs[1])
            self.node(op, 'matmul', 'mxu', tensors + self._read_inits(op, outputs), mult, [gemm], {}, [1])
        elif 'conv_' in short:
            conv = _conv_gemm(short, _shape(inputs[0].type, where), _shape(inputs[1].type, where), out)
            if conv is None:
                raise MlirError(f'{where}: convolution layout of {name} is not understood')
            gemm = self._gemm(*conv, inputs[0], inputs[1])
            self.node(op, 'matmul', 'mxu', tensors, mult, [gemm], {}, [1])
        elif short.startswith('pooling_'):
            window = _numel(_shape(inputs[1].type, where))
            self.node(op, 'reduction', 'vpu', tensors[:1], mult, vpu={'reduction': _numel(out) * window})
        elif short == 'softmax':
            n = _numel(_shape(inputs[0].type, where))
            self.node(op, 'softmax', 'vpu', tensors, mult, vpu={'reduction': 2 * n, 'binary': 2 * n,
                                                                'transcendental': n})
        elif short in NAMED_ELEMENTWISE:
            cls = NAMED_ELEMENTWISE[short]
            self.node(op, cls, 'vpu', tensors, mult, vpu={cls: _numel(out)})
        elif short in ('elementwise',) and op.regions:
            self.structured(op, mult, where)
        else:
            self.unclassified[name] += 1
            self.node(op, 'unclassified', 'none', tensors, mult)

    def _read_inits(self, op, outputs):
        """A named contraction accumulates into its init: read it unless it is a broadcast scalar or empty."""
        return [(v, None) for v in outputs if _is_tensor(v.type) and v not in self.empties]

    def _mapped_contraction(self, maps, inputs, outputs, where):
        shapes = [_shape(v.type, where) for v in inputs + outputs]
        domain = _domain(maps, shapes, where)
        out_dims = _used_dims(maps[-1])
        da, db = _used_dims(maps[0]), _used_dims(maps[1])
        par = [d for d in range(len(domain)) if d in out_dims]
        red = [d for d in range(len(domain)) if d not in out_dims]
        batch = math.prod(domain[d] for d in par if (d in da) == (d in db))
        m = math.prod(domain[d] for d in par if d in da and d not in db)
        n = math.prod(domain[d] for d in par if d in db and d not in da)
        return batch, m, math.prod(domain[d] for d in red), n


def _entry(module, function=None):
    functions = [op for op in module.walk() if op.name == 'func.func' and op.body.blocks]
    if function is not None:
        chosen = [f for f in functions if _text(f.properties.get('sym_name')) == function]
        if not chosen:
            raise MlirError(f'no function named {function!r}; have '
                            f'{[_text(f.properties.get("sym_name")) for f in functions]}')
        return chosen[0]
    if len(functions) == 1:
        return functions[0]
    for preferred in ('forward', 'main'):
        chosen = [f for f in functions if _text(f.properties.get('sym_name')) == preferred]
        if chosen:
            return chosen[0]
    raise MlirError(f'{len(functions)} functions with bodies; name one with function=')


def _run(module, function, policy, tile, layer_pattern, weights):
    program = _Program(function, _Policy(policy), tile, layer_pattern, weights)
    program.arguments()
    program.block(function.body.blocks[0], 1)
    return program


def analyze_module(module, workload=None, *, policy=None, tile=(32, 32, 32), layer_pattern=None, keep_nodes=True,
                   function=None, parser=None):
    """Count work and bytes of a parsed module (see `analyze_mlir`)."""
    fn = _entry(module, function)
    if policy is None:
        policy = 'captured' if any(_op_name(op).startswith('atlas.') for op in fn.walk()) else 'atlas'
    first = _run(module, fn, policy, tile, layer_pattern, (set(), set()))
    # Second pass: tensors that feed an MXU weight operand get the weight role (and, without prov.arg_kind, kind).
    found = (first.found_weights, first.found_parameters)
    program = _run(module, fn, policy, tile, layer_pattern, found) if any(found) else first
    for name, users in program.consumers.items():
        if name in program.tensors:
            program.tensors[name]['consumers'] = users
    work = {
        'schema': SCHEMA, 'workload': dict(workload or {}), 'policy': policy, 'tile': list(tile),
        'tensors': {k: v for k, v in program.tensors.items() if 'view_of' not in v},
        'outputs': program.outputs, 'unclassified': dict(program.unclassified), 'nodes': program.nodes,
    }
    work['totals'] = wl.totals(program.nodes)
    work['layers'] = wl.by_layer(program.nodes)
    work['mlir'] = {
        'parser': parser, 'function': _text(fn.properties.get('sym_name')), 'arg_kinds': program.arg_kinds,
        'layers': 'prov.fqn or NameLoc module paths' if program.scoped else
                  'none: the program carries no module paths (prov.fqn or loc names); one layer (graph)',
        'order_ops': program.order_ops,
        'order_ops_definition': 'combiners that merge partial results of a reduction (tree partial sums, identity '
                                'adds); reduction-order overhead, not counted in vpu_ops',
    }
    if not keep_nodes:
        work['nodes'] = []
    return work


def analyze_mlir(path, workload=None, *, policy=None, tile=(32, 32, 32), layer_pattern=None, keep_nodes=True,
                 function=None):
    """Count work and bytes of an MLIR program. Returns a work dict (schema `atlas.perf.work`, as `workload.analyze`).

    `path` is a `.mlir` file (or MLIR text). `workload` describes what the program is (model, phase, batch ...).
    `policy` is the dtype policy (`captured` by default when the program has Atlas ops, else `atlas`), `tile` the
    MXU tile (M, K, N) for padded MACs. `keep_nodes=False` drops the node records after counting (traffic needs
    them, so compute it first). `function` names the entry function when the module has several."""
    module, parser = parse(path)
    info = {'graph': str(path)} if not (isinstance(path, str) and '\n' in path) else {}
    info.update(workload or {})
    return analyze_module(module, info, policy=policy, tile=tile, layer_pattern=layer_pattern, keep_nodes=keep_nodes,
                          function=function, parser=parser)


# ---------------------------------------------------------------- FX vs MLIR

QUANTITIES = ('W_model', 'W_padded', 'V_model.binary', 'V_model.unary', 'V_model.transcendental', 'V_model.reduction',
              'Q_compulsory', 'Q_unfused', 'Q_vmem_estimate')


def _quantities(work, traffic):
    t = work['totals']
    out = {'W_model': t['macs'], 'W_padded': t['padded_macs']}
    for cls in ('binary', 'unary', 'transcendental', 'reduction'):
        out[f'V_model.{cls}'] = t['vpu_ops'].get(cls, 0)
    for model in ('compulsory', 'unfused', 'vmem_estimate'):
        out[f'Q_{model}'] = traffic[model]['bytes']
    return out


def compare(fx, mlir, budget_bytes=None):
    """Rows {quantity, fx, mlir, rel_diff} for the FX and MLIR work dicts of one program (rel_diff = mlir / fx - 1)."""
    from . import traffic as traf
    qf = _quantities(fx, fx.get('traffic') or traf.traffic(fx, budget_bytes))
    qm = _quantities(mlir, mlir.get('traffic') or traf.traffic(mlir, budget_bytes))
    rows = []
    for key in QUANTITIES:
        a, b = qf[key], qm[key]
        rows.append({'quantity': key, 'fx': a, 'mlir': b, 'rel_diff': (b / a - 1) if a else (0.0 if not b else None)})
    return rows


def _unfused(node):
    return 0 if node['class'] in ('view', 'create') else sum(node.get('reads', {}).values()) + node['out_bytes']


def explain(fx, mlir):
    """Op-by-op differences between the FX and MLIR counts of one program.

    Each MLIR node is joined to the FX node it came from (model2MLIR's `m2m.source_fx_node` or `prov.original_sites`);
    nodes are then grouped by FX op (`aten.silu.default` ...). Returns one row per FX op whose MACs, padded MACs, VPU
    ops by class or unfused bytes differ: {fx_op, fx_nodes, mlir_ops, fx, mlir}, each side a dict of those sums."""
    fx_nodes = {n['name']: n for n in fx['nodes']}
    joined = defaultdict(list)
    for n in mlir['nodes']:
        src = n.get('source', {})
        sites = ([src['fx_node']] if src.get('fx_node') else []) + list(src.get('sites', []))
        joined[next((s for s in sites if s in fx_nodes), None)].append(n)
    groups = OrderedDict()

    def add(side, key, node):
        g = groups.setdefault(key, {'fx_nodes': 0, 'mlir_ops': Counter(), 'fx': Counter(), 'mlir': Counter()})
        acc = g[side]
        acc['macs'] += node['macs']
        acc['padded_macs'] += node['padded_macs']
        for cls, v in node['vpu_ops'].items():
            acc[cls] += v
        acc['unfused_bytes'] += _unfused(node)
    for name, node in fx_nodes.items():
        key = node['op']
        groups.setdefault(key, {'fx_nodes': 0, 'mlir_ops': Counter(), 'fx': Counter(), 'mlir': Counter()})
        groups[key]['fx_nodes'] += 1
        add('fx', key, node)
        for m in joined.get(name, []):
            groups[key]['mlir_ops'][m.get('source', {}).get('aten') or m['op']] += 1
            add('mlir', key, m)
    for m in joined.get(None, []):
        key = '(no FX node)'
        groups.setdefault(key, {'fx_nodes': 0, 'mlir_ops': Counter(), 'fx': Counter(), 'mlir': Counter()})
        groups[key]['mlir_ops'][m.get('source', {}).get('aten') or m['op']] += 1
        add('mlir', key, m)
    rows = []
    for key, g in groups.items():
        fx_side, mlir_side = dict(g['fx']), dict(g['mlir'])
        if {k: v for k, v in fx_side.items() if v} != {k: v for k, v in mlir_side.items() if v}:
            rows.append({'fx_op': key, 'fx_nodes': g['fx_nodes'], 'mlir_ops': dict(g['mlir_ops']), 'fx': fx_side,
                         'mlir': mlir_side})
    return rows
