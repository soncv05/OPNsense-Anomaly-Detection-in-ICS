"""
NumPy kernels with ONNX semantics. Every operator is a factory `make(attrs, opset) -> fn(*inputs) -> outputs`
so attributes are validated and pre-processed once, when the model is loaded.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .proto import DTYPES

OPS = {}


class UnsupportedModel(ValueError):
    pass


def op(name, domain=''):
    def register(factory):
        OPS[(domain, name)] = factory
        return factory
    return register


def simple(name, fn, domain=''):
    OPS[(domain, name)] = lambda attrs, opset: (lambda *x: (fn(*x),))


def _s(v):
    return v.decode() if isinstance(v, bytes) else v


def _axes(attrs, inputs, index):
    """Axes from the attribute (old opsets) or from an optional input (newer opsets)."""
    if len(inputs) > index and inputs[index] is not None:
        return tuple(int(a) for a in np.asarray(inputs[index]).ravel())
    if 'axes' in attrs:
        return tuple(int(a) for a in attrs['axes'])
    return None


# ---------------------------------------------------------------- element-wise

def _div(a, b):
    if np.issubdtype(np.result_type(a, b), np.integer):
        return np.trunc(np.true_divide(a, b)).astype(np.result_type(a, b))
    return np.true_divide(a, b)


def _sigmoid(x):
    return (1 / (1 + np.exp(-x))).astype(x.dtype)


for _name, _fn in {
    'Add': np.add, 'Sub': np.subtract, 'Mul': np.multiply, 'Div': _div,
    'Pow': lambda a, b: np.power(a, b).astype(a.dtype),
    'Equal': np.equal, 'Greater': np.greater, 'GreaterOrEqual': np.greater_equal, 'Less': np.less,
    'LessOrEqual': np.less_equal, 'And': np.logical_and, 'Or': np.logical_or, 'Xor': np.logical_xor,
    'Not': np.logical_not, 'Neg': np.negative, 'Abs': np.abs, 'Exp': np.exp, 'Log': np.log, 'Sqrt': np.sqrt,
    'Tanh': np.tanh, 'Floor': np.floor, 'Ceil': np.ceil, 'Reciprocal': lambda x: (1 / x).astype(x.dtype),
    'Relu': lambda x: np.maximum(x, 0).astype(x.dtype), 'Sigmoid': _sigmoid, 'Identity': lambda x: x,
    'Where': np.where, 'Shape': lambda x: np.array(x.shape, dtype=np.int64),
    'IsNaN': np.isnan, 'Sign': np.sign,
}.items():
    simple(_name, _fn)


def _variadic(fn):
    return lambda attrs, opset: (lambda *x: (fn(x),))


OPS[('', 'Max')] = _variadic(lambda xs: np.maximum.reduce(np.broadcast_arrays(*xs)))
OPS[('', 'Min')] = _variadic(lambda xs: np.minimum.reduce(np.broadcast_arrays(*xs)))
OPS[('', 'Sum')] = _variadic(lambda xs: np.add.reduce(np.broadcast_arrays(*xs)))
OPS[('', 'Mean')] = _variadic(lambda xs: (np.add.reduce(np.broadcast_arrays(*xs)) / len(xs)).astype(xs[0].dtype))


@op('Cast')
def _cast(attrs, opset):
    to = attrs['to']
    if to not in DTYPES or to == 8:
        raise UnsupportedModel('Cast to data type %d is not supported' % to)
    dtype = DTYPES[to]
    return lambda x: (x.astype(dtype),)


@op('Clip')
def _clip(attrs, opset):
    def fn(x, lo=None, hi=None):
        lo = attrs.get('min') if lo is None else lo
        hi = attrs.get('max') if hi is None else hi
        out = x
        if lo is not None:
            out = np.maximum(out, lo)
        if hi is not None:
            out = np.minimum(out, hi)
        return (out.astype(x.dtype),)
    return fn


@op('LeakyRelu')
def _leaky(attrs, opset):
    alpha = attrs.get('alpha', 0.01)
    return lambda x: (np.where(x >= 0, x, x * alpha).astype(x.dtype),)


@op('Softmax')
def _softmax(attrs, opset):
    axis = attrs.get('axis', -1 if opset >= 13 else 1)
    if opset < 13 and axis != -1:
        raise UnsupportedModel('Softmax before opset 13 (coerced 2-D) is not supported')

    def fn(x):
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        return ((e / e.sum(axis=axis, keepdims=True)).astype(x.dtype),)
    return fn


@op('LogSoftmax')
def _log_softmax(attrs, opset):
    softmax = _softmax(attrs, opset)
    return lambda x: (np.log(softmax(x)[0]),)


@op('Constant')
def _constant(attrs, opset):
    for key, conv in (('value', lambda v: v), ('value_float', lambda v: np.array(v, np.float32)),
                      ('value_floats', lambda v: np.array(v, np.float32)), ('value_int', lambda v: np.array(v, np.int64)),
                      ('value_ints', lambda v: np.array(v, np.int64))):
        if key in attrs:
            value = conv(attrs[key])
            return lambda: (value,)
    raise UnsupportedModel('Constant without a supported value attribute')


@op('ConstantOfShape')
def _const_of_shape(attrs, opset):
    value = attrs.get('value', np.zeros(1, np.float32))
    return lambda shape: (np.full(tuple(int(s) for s in shape), value.ravel()[0], dtype=value.dtype),)


# ---------------------------------------------------------------- linear algebra

@op('MatMul')
def _matmul(attrs, opset):
    return lambda a, b: (np.matmul(a, b),)


@op('Gemm')
def _gemm(attrs, opset):
    alpha, beta = attrs.get('alpha', 1.0), attrs.get('beta', 1.0)
    ta, tb = attrs.get('transA', 0), attrs.get('transB', 0)

    def fn(a, b, c=None):
        y = (a.T if ta else a) @ (b.T if tb else b)
        if alpha != 1.0:
            y = y * np.asarray(alpha, y.dtype)
        if c is not None:
            y = y + (c if beta == 1.0 else c * np.asarray(beta, c.dtype))
        return (y.astype(a.dtype, copy=False),)
    return fn


# ---------------------------------------------------------------- reductions and indexing

def _reduce(fn):
    def factory(attrs, opset):
        keep = attrs.get('keepdims', 1)
        noop = attrs.get('noop_with_empty_axes', 0)

        def run(x, *rest):
            axes = _axes(attrs, (x,) + rest, 1)
            if axes is None or len(axes) == 0:
                if noop:
                    return (x,)
                axes = None
            return (np.asarray(fn(x, axis=axes, keepdims=bool(keep))).astype(x.dtype, copy=False),)
        return run
    return factory


OPS[('', 'ReduceSum')] = _reduce(np.sum)
OPS[('', 'ReduceMean')] = _reduce(np.mean)
OPS[('', 'ReduceMax')] = _reduce(np.max)
OPS[('', 'ReduceMin')] = _reduce(np.min)
OPS[('', 'ReduceProd')] = _reduce(np.prod)


def _arg(fn):
    def factory(attrs, opset):
        axis, keep, last = attrs.get('axis', 0), attrs.get('keepdims', 1), attrs.get('select_last_index', 0)

        def run(x):
            if last:
                idx = x.shape[axis] - 1 - fn(np.flip(x, axis=axis), axis=axis)
            else:
                idx = fn(x, axis=axis)
            if keep:
                idx = np.expand_dims(idx, axis)
            return (idx.astype(np.int64),)
        return run
    return factory


OPS[('', 'ArgMax')] = _arg(np.argmax)
OPS[('', 'ArgMin')] = _arg(np.argmin)


@op('Gather')
def _gather(attrs, opset):
    axis = attrs.get('axis', 0)

    def fn(x, idx):
        idx = np.asarray(idx, dtype=np.int64)
        idx = np.where(idx < 0, idx + x.shape[axis], idx)
        return (np.take(x, idx, axis=axis),)
    return fn


@op('Squeeze')
def _squeeze(attrs, opset):
    def fn(x, axes=None):
        ax = _axes(attrs, (x, axes), 1)
        return (np.squeeze(x, axis=ax) if ax is not None else np.squeeze(x),)
    return fn


@op('Unsqueeze')
def _unsqueeze(attrs, opset):
    def fn(x, axes=None):
        ax = _axes(attrs, (x, axes), 1)
        rank = x.ndim + len(ax)
        for a in sorted(a % rank for a in ax):
            x = np.expand_dims(x, a)
        return (x,)
    return fn


@op('Reshape')
def _reshape(attrs, opset):
    allowzero = attrs.get('allowzero', 0)

    def fn(x, shape):
        shape = [int(s) for s in shape]
        if not allowzero:
            shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
        return (x.reshape(shape),)
    return fn


@op('Flatten')
def _flatten(attrs, opset):
    axis = attrs.get('axis', 1)

    def fn(x):
        a = axis % (x.ndim + 1) if axis < 0 else axis
        return (x.reshape(int(np.prod(x.shape[:a])), -1),)
    return fn


@op('Concat')
def _concat(attrs, opset):
    axis = attrs['axis']
    return lambda *xs: (np.concatenate(xs, axis=axis),)


@op('Transpose')
def _transpose(attrs, opset):
    perm = attrs.get('perm')
    return lambda x: (np.transpose(x, perm),)


@op('Slice')
def _slice(attrs, opset):
    def fn(x, starts=None, ends=None, axes=None, steps=None):
        if opset < 10:
            starts, ends, axes = attrs['starts'], attrs['ends'], attrs.get('axes')
        axes = list(range(len(starts))) if axes is None else [int(a) % x.ndim for a in axes]
        steps = [1] * len(starts) if steps is None else steps
        sl = [slice(None)] * x.ndim
        for s, e, a, st in zip(starts, ends, axes, steps):
            n = x.shape[a]
            s, e, st = int(s), int(e), int(st)
            s = max(min(s + n if s < 0 else s, n if st > 0 else n - 1), 0 if st > 0 else -1)
            e = max(min(e + n if e < 0 else e, n if st > 0 else n - 1), 0 if st > 0 else -1)
            sl[a] = slice(s, None if (st < 0 and e < 0) else e, st)
        return (x[tuple(sl)],)
    return fn


# ---------------------------------------------------------------- convolution (NCHW, 2-D)

def _pads(attrs, kernel):
    if _s(attrs.get('auto_pad', b'NOTSET')) not in ('NOTSET', 'VALID'):
        raise UnsupportedModel('auto_pad SAME_* is not supported')
    pads = attrs.get('pads', [0] * 2 * len(kernel))
    return pads[:len(kernel)], pads[len(kernel):]


@op('Conv')
def _conv(attrs, opset):
    if attrs.get('group', 1) != 1 or any(d != 1 for d in attrs.get('dilations', [1, 1])):
        raise UnsupportedModel('Conv with groups or dilations is not supported')

    def fn(x, w, b=None):
        if x.ndim != 4:
            raise ValueError('Conv supports 2-D (NCHW) inputs only')
        o, c, kh, kw = w.shape
        (pt, pl), (pb, pr) = _pads(attrs, (kh, kw))
        sh, sw = attrs.get('strides', [1, 1])
        if pt or pl or pb or pr:
            x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
        win = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
        n, _, ho, wo = win.shape[:4]
        cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * kh * kw)
        y = cols @ w.reshape(o, -1).T
        if b is not None:
            y = y + b
        return (y.reshape(n, ho, wo, o).transpose(0, 3, 1, 2).astype(x.dtype, copy=False),)
    return fn


@op('MaxPool')
def _maxpool(attrs, opset):
    if attrs.get('ceil_mode', 0) or any(d != 1 for d in attrs.get('dilations', [1, 1])) or attrs.get('storage_order', 0):
        raise UnsupportedModel('MaxPool with ceil_mode, dilations or storage_order is not supported')
    kernel = attrs['kernel_shape']

    def fn(x):
        (pt, pl), (pb, pr) = _pads(attrs, kernel)
        sh, sw = attrs.get('strides', [1, 1])
        if pt or pl or pb or pr:
            x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=-np.inf)
        win = sliding_window_view(x, tuple(kernel), axis=(2, 3))[:, :, ::sh, ::sw]
        return (win.max(axis=(-2, -1)),)
    return fn


# ---------------------------------------------------------------- ai.onnx.ml tree ensembles

MODES = {'BRANCH_LEQ': 0, 'BRANCH_LT': 1, 'BRANCH_GTE': 2, 'BRANCH_GT': 3, 'BRANCH_EQ': 4, 'BRANCH_NEQ': 5, 'LEAF': 6}


def _attr(attrs, name, required=True):
    if name + '_as_tensor' in attrs:
        return np.asarray(attrs[name + '_as_tensor'], dtype=np.float64).ravel()
    if name in attrs:
        return np.asarray(attrs[name], dtype=np.float64)
    if required:
        raise UnsupportedModel('tree ensemble attribute %r is missing' % name)
    return None


class TreeEnsemble:
    """Vectorised evaluation of all trees for a batch: one gather per depth level."""

    MAX_CELLS = 1 << 22    # samples x trees x targets evaluated at once

    def __init__(self, attrs, prefix, n_targets):
        tid = np.asarray(attrs['nodes_treeids'], np.int64)
        nid = np.asarray(attrs['nodes_nodeids'], np.int64)
        n = len(tid)
        index = {(int(t), int(i)): g for g, (t, i) in enumerate(zip(tid, nid))}
        if len(index) != n:
            raise UnsupportedModel('duplicate (tree, node) ids')
        modes = [MODES.get(_s(m)) for m in attrs['nodes_modes']]
        if None in modes:
            raise UnsupportedModel('unsupported node mode in %s' % sorted({_s(m) for m in attrs['nodes_modes']}))
        self.mode = np.array(modes, np.int8)
        self.leaf = self.mode == MODES['LEAF']
        self.feature = np.asarray(attrs['nodes_featureids'], np.int64)
        self.value = _attr(attrs, 'nodes_values')
        miss = attrs.get('nodes_missing_value_tracks_true') or [0] * n
        self.miss_true = np.asarray(miss, bool)

        def child(ids):
            out = np.zeros(n, np.int64)
            for g, (t, c) in enumerate(zip(tid, ids)):
                if not self.leaf[g]:
                    if (int(t), int(c)) not in index:
                        raise UnsupportedModel('tree %d: child node %d does not exist' % (t, c))
                    out[g] = index[(int(t), int(c))]
                else:
                    out[g] = g
            return out

        self.true_child = child(attrs['nodes_truenodeids'])
        self.false_child = child(attrs['nodes_falsenodeids'])
        referenced = np.zeros(n, bool)
        referenced[self.true_child[~self.leaf]] = True
        referenced[self.false_child[~self.leaf]] = True
        trees = list(dict.fromkeys(tid.tolist()))
        roots = []
        for t in trees:
            r = np.flatnonzero((tid == t) & ~referenced)
            if len(r) != 1:
                raise UnsupportedModel('tree %d has %d roots' % (t, len(r)))
            roots.append(r[0])
        self.roots = np.array(roots, np.int64)
        self.depth = self._max_depth()
        self.single_mode = None if len(set(self.mode[~self.leaf].tolist())) > 1 else (
            int(self.mode[~self.leaf][0]) if (~self.leaf).any() else 0)

        # leaf weights as a dense (n_leaves, n_targets) matrix
        self.n_targets = int(n_targets)
        leaf_row = np.full(n, -1, np.int64)
        leaf_row[self.leaf] = np.arange(int(self.leaf.sum()))
        weights = np.zeros((int(self.leaf.sum()) + 1, self.n_targets))
        self.has_weight = np.zeros_like(weights, dtype=bool)
        w = _attr(attrs, prefix + '_weights')
        for t, i, k, v in zip(attrs[prefix + '_treeids'], attrs[prefix + '_nodeids'], attrs[prefix + '_ids'], w):
            g = index.get((int(t), int(i)))
            if g is None or not self.leaf[g] or not 0 <= int(k) < self.n_targets:
                raise UnsupportedModel('weight for node (%d, %d) target %d is invalid' % (t, i, k))
            weights[leaf_row[g], int(k)] += v
            self.has_weight[leaf_row[g], int(k)] = True
        self.leaf_row, self.weights = leaf_row, weights
        # boosted trees and isolation forests: every leaf feeds one target -> sparse accumulation
        per_leaf = self.has_weight.sum(axis=1)
        self.single_target = bool((per_leaf <= 1).all())
        if self.single_target:
            self.leaf_target = np.where(per_leaf == 1, self.has_weight.argmax(axis=1), 0)
            self.leaf_value = weights[np.arange(len(weights)), self.leaf_target]
        self.used_features = int(self.feature[~self.leaf].max()) + 1 if (~self.leaf).any() else 0

    def _max_depth(self):
        depth, frontier = 0, self.roots
        while True:
            frontier = frontier[~self.leaf[frontier]]
            if len(frontier) == 0:
                return depth
            frontier = np.unique(np.concatenate([self.true_child[frontier], self.false_child[frontier]]))
            depth += 1
            if depth > 10000:
                raise UnsupportedModel('tree depth exceeds 10000 (cycle?)')

    def leaves(self, x):
        """(N, F) -> (N, T) global index of the leaf reached in every tree."""
        if x.ndim != 2 or x.shape[1] < self.used_features:
            raise ValueError('tree ensemble expects (N, >=%d) input, got %s' % (self.used_features, x.shape))
        x = x.astype(np.float64, copy=False)
        pos = np.broadcast_to(self.roots, (len(x), len(self.roots))).copy()
        rows = np.arange(len(x))[:, None]
        for _ in range(self.depth):
            inner = ~self.leaf[pos]
            if not inner.any():
                break
            xv = x[rows, self.feature[pos]]
            thr = self.value[pos]
            mode = self.single_mode
            if mode == 0:
                cond = xv <= thr
            else:
                m = self.mode[pos]
                cond = np.select([m == 0, m == 1, m == 2, m == 3, m == 4, m == 5],
                                 [xv <= thr, xv < thr, xv >= thr, xv > thr, xv == thr, xv != thr], False)
            nan = np.isnan(xv)
            if nan.any():
                cond = np.where(nan, self.miss_true[pos], cond)
            nxt = np.where(cond, self.true_child[pos], self.false_child[pos])
            pos = np.where(inner, nxt, pos)
        return pos

    def aggregate(self, x, how):
        n, t, k = len(x), len(self.roots), self.n_targets
        if self.single_target and how in ('SUM', 'AVERAGE'):
            return self._aggregate_sparse(x, how)
        step = max(1, self.MAX_CELLS // max(t * k, 1))
        out = np.empty((n, k))
        for s in range(0, n, step):
            rows = self.leaf_row[self.leaves(x[s:s + step])]
            w = self.weights[rows]                       # (n, T, K)
            if how == 'SUM':
                out[s:s + step] = w.sum(axis=1)
            elif how == 'AVERAGE':
                out[s:s + step] = w.sum(axis=1) / t
            else:
                has = self.has_weight[rows]
                fill = np.inf if how == 'MIN' else -np.inf
                red = np.where(has, w, fill)
                r = red.min(axis=1) if how == 'MIN' else red.max(axis=1)
                out[s:s + step] = np.where(np.isfinite(r), r, 0.0)
        return out

    def _aggregate_sparse(self, x, how):
        n, t, k = len(x), len(self.roots), self.n_targets
        step = max(1, self.MAX_CELLS // max(t, 1))
        out = np.empty((n, k))
        for s in range(0, n, step):
            rows = self.leaf_row[self.leaves(x[s:s + step])]       # (n, T)
            m = len(rows)
            cell = np.arange(m)[:, None] * k + self.leaf_target[rows]
            out[s:s + m] = np.bincount(cell.ravel(), weights=self.leaf_value[rows].ravel(), minlength=m * k).reshape(m, k)
        return out / t if how == 'AVERAGE' else out


def _post_transform(scores, name):
    name = _s(name or 'NONE')
    if name == 'NONE':
        return scores
    if name == 'LOGISTIC':
        return 1 / (1 + np.exp(-scores))
    if name in ('SOFTMAX', 'SOFTMAX_ZERO'):
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        if name == 'SOFTMAX_ZERO':
            e = np.where(scores == 0, 0, e)
        return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)
    raise UnsupportedModel('post_transform %s is not supported' % name)


@op('TreeEnsembleRegressor', 'ai.onnx.ml')
def _tree_regressor(attrs, opset):
    ens = TreeEnsemble(attrs, 'target', attrs.get('n_targets', 1))
    how = _s(attrs.get('aggregate_function', b'SUM'))
    if how not in ('SUM', 'AVERAGE', 'MIN', 'MAX'):
        raise UnsupportedModel('aggregate_function %s is not supported' % how)
    base = _attr(attrs, 'base_values', required=False)

    def fn(x):
        y = ens.aggregate(x, how)
        if base is not None and len(base):
            y = y + base
        return (_post_transform(y, attrs.get('post_transform')).astype(np.float32),)
    fn.ensemble = ens
    return fn


@op('TreeEnsembleClassifier', 'ai.onnx.ml')
def _tree_classifier(attrs, opset):
    if 'classlabels_int64s' in attrs:
        labels = np.asarray(attrs['classlabels_int64s'], np.int64)
    elif 'classlabels_strings' in attrs:
        labels = np.array([_s(v) for v in attrs['classlabels_strings']], dtype=object)
    else:
        raise UnsupportedModel('TreeEnsembleClassifier without class labels')
    ens = TreeEnsemble(attrs, 'class', len(labels))
    if len(labels) == 2 and len(set(int(c) for c in attrs['class_ids'])) == 1:
        raise UnsupportedModel('binary TreeEnsembleClassifier with weights for a single class is not supported; '
                               'export the positive class probability with TreeEnsembleRegressor')
    base = _attr(attrs, 'base_values', required=False)

    def fn(x):
        y = ens.aggregate(x, 'SUM')
        if base is not None and len(base):
            y = y + base
        return labels[y.argmax(axis=1)], _post_transform(y, attrs.get('post_transform')).astype(np.float32)
    return fn
