import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class InferenceRuntime:
    """Turns (N, 30) uint8 packet bytes into (N, K) class probabilities."""

    def load(self, info):
        raise NotImplementedError

    def predict(self, x):
        raise NotImplementedError


class RuntimeFactory:
    _runtimes = {}

    @classmethod
    def register(cls, fmt, runtime_cls):
        cls._runtimes[fmt] = runtime_cls

    @classmethod
    def formats(cls):
        return sorted(cls._runtimes)

    @classmethod
    def supports(cls, fmt):
        return fmt in cls._runtimes

    @classmethod
    def create(cls, info):
        fmt = info.manifest.format
        if fmt not in cls._runtimes:
            raise ValueError('unsupported model format %r' % fmt)
        runtime = cls._runtimes[fmt]()
        runtime.load(info)
        return runtime


def _pair(v):
    if isinstance(v, (list, tuple)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class NumpyCnnRuntime(InferenceRuntime):
    """Runs the sequential layer list declared in the manifest; no architecture is hard coded."""

    CHUNK = 4096
    REQUIRED = {'conv2d': ('weight',), 'linear': ('weight',)}

    def __init__(self):
        self.weights = {}
        self.layers = []
        self.byte_range = (0, 30)
        self.shape = (16, 15)
        self._ops = {
            'conv2d': self._conv2d,
            'maxpool2d': self._maxpool2d,
            'linear': self._linear,
            'flatten': lambda x, layer: x.reshape(len(x), int(np.prod(x.shape[1:]))),
            'tanh': lambda x, layer: np.tanh(x),
            'sigmoid': lambda x, layer: 0.5 * (1.0 + np.tanh(0.5 * x)),
            'relu': lambda x, layer: np.maximum(x, 0),
        }

    def load(self, info):
        manifest = info.manifest
        with np.load(info.weights_path, allow_pickle=False) as npz:
            self.weights = {k: np.asarray(npz[k], dtype=np.float32) for k in npz.files}
        self.layers = list(manifest.layers)
        self.byte_range = tuple(int(v) for v in manifest.byte_range)
        self.shape = tuple(int(v) for v in manifest.shape)
        for i, layer in enumerate(self.layers):
            op = layer.get('op')
            if op not in self._ops:
                raise ValueError('layer %d: unsupported op %r' % (i, op))
            for key in self.REQUIRED.get(op, ()):
                if not layer.get(key):
                    raise ValueError('layer %d (%s): missing %r' % (i, op, key))
            for key in ('weight', 'bias'):
                name = layer.get(key)
                if name and name not in self.weights:
                    raise ValueError('layer %d (%s): tensor %r not found in weights' % (i, op, name))

    def to_images(self, x):
        s, e = self.byte_range
        bits = np.unpackbits(np.ascontiguousarray(x[:, s:e], dtype=np.uint8), axis=1)
        return bits.reshape(-1, 1, *self.shape).astype(np.float32)

    def logits(self, x):
        x = np.asarray(x, dtype=np.uint8)
        if x.ndim != 2 or x.shape[1] < self.byte_range[1]:
            raise ValueError('expected (N, >=%d) uint8 input, got %s' % (self.byte_range[1], x.shape))
        parts = [self._forward(self.to_images(x[i:i + self.CHUNK])) for i in range(0, max(len(x), 1), self.CHUNK)]
        return np.concatenate(parts)[:len(x)]

    def predict(self, x):
        return softmax(self.logits(x))

    def _forward(self, x):
        for layer in self.layers:
            x = self._ops[layer['op']](x, layer)
        if x.ndim != 2:
            raise ValueError('network output must be 2-D (N, K), got %s' % (x.shape,))
        return x

    def _tensor(self, layer, key):
        name = layer.get(key)
        return self.weights[name] if name else None

    def _conv2d(self, x, layer):
        w, b = self._tensor(layer, 'weight'), self._tensor(layer, 'bias')
        sh, sw = _pair(layer.get('stride', 1))
        ph, pw = _pair(layer.get('padding', 0))
        o, c, kh, kw = w.shape
        if x.shape[1] != c:
            raise ValueError('conv2d expects %d input channels, got %d' % (c, x.shape[1]))
        if ph or pw:
            x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        win = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
        n, _, ho, wo = win.shape[:4]
        cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * kh * kw)
        y = cols @ w.reshape(o, -1).T
        if b is not None:
            y += b
        return y.reshape(n, ho, wo, o).transpose(0, 3, 1, 2)

    def _maxpool2d(self, x, layer):
        kh, kw = _pair(layer['kernel'])
        sh, sw = _pair(layer.get('stride') or layer['kernel'])
        ph, pw = _pair(layer.get('padding', 0))
        if ph or pw:
            x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf)
        win = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
        return win.max(axis=(-2, -1))

    def _linear(self, x, layer):
        w, b = self._tensor(layer, 'weight'), self._tensor(layer, 'bias')
        if x.ndim != 2 or x.shape[1] != w.shape[1]:
            raise ValueError('linear expects %d inputs, got %s' % (w.shape[1], x.shape))
        y = x @ w.T
        return y + b if b is not None else y


RuntimeFactory.register('sphbi-cnn-npz/1', NumpyCnnRuntime)
