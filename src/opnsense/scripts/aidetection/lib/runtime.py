import numpy as np

from .onnxlite import Model as OnnxLiteModel


class InferenceRuntime:
    """Turns an (N, F) float64 feature matrix into (labels int64 (N,), scores float64 (N,))."""

    name = ''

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


class OnnxRuntime(InferenceRuntime):
    """
    Standard ONNX graph with input `features` (double, N x F) and outputs `label` (int64) and `score`.
    Executed by the bundled NumPy interpreter (lib/onnxlite); onnxruntime is used instead when it is
    installed and AIDETECTION_ONNXRUNTIME=1, both give the same labels (ics-ai/src/verify_onnx.py).
    """

    INPUT, OUTPUTS = 'features', ('label', 'score')
    CHUNK = 1024

    def __init__(self):
        self.session = None
        self.n_features = 0

    def load(self, info):
        import os
        path = info.model_path
        self.n_features = len(info.manifest.feature_names)
        if os.environ.get('AIDETECTION_ONNXRUNTIME') == '1':
            try:
                import onnxruntime
                sess = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
                self.name = 'onnxruntime %s' % onnxruntime.__version__
                self.session = lambda x: sess.run(list(self.OUTPUTS), {self.INPUT: x})
                return
            except ImportError:
                pass
        model = OnnxLiteModel.load(path)
        names = [n for n, _, _ in model.inputs]
        if names != [self.INPUT]:
            raise ValueError('model inputs are %s, expected [%r]' % (names, self.INPUT))
        missing = [o for o in self.OUTPUTS if o not in model.outputs]
        if missing:
            raise ValueError('model has no output %s' % ', '.join(missing))
        self.name = 'onnxlite'
        self.session = lambda x: [model.run({self.INPUT: x}, self.OUTPUTS)[k] for k in self.OUTPUTS]

    def predict(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError('expected (N, %d) features, got %s' % (self.n_features, x.shape))
        labels, scores = [], []
        for i in range(0, len(x), self.CHUNK):
            lab, sc = self.session(x[i:i + self.CHUNK])
            labels.append(np.asarray(lab, np.int64).reshape(-1))
            scores.append(np.asarray(sc, np.float64).reshape(-1))
        if not labels:
            return np.zeros(0, np.int64), np.zeros(0, np.float64)
        return np.concatenate(labels), np.concatenate(scores)


RuntimeFactory.register('onnx', OnnxRuntime)
