"""
onnxlite: a dependency free (NumPy only) executor for ONNX inference graphs.

OPNsense ships neither onnxruntime nor scikit-learn, so the plugin runs the standard ONNX files
exported in ics-ai with this interpreter. It implements the operators listed by supported_ops();
loading a model that uses anything else fails with UnsupportedModel. Parity with onnxruntime is
checked by ics-ai/src/verify_onnx.py and by the plugin unit tests.
"""

from pathlib import Path

import numpy as np

from .ops import OPS, UnsupportedModel
from .proto import DTYPE_NAMES, DTYPES, DecodeError, ModelProto

__all__ = ['Model', 'UnsupportedModel', 'DecodeError', 'supported_ops']

# opset versions whose semantics the kernels implement
OPSET_RANGE = {'': (7, 21), 'ai.onnx.ml': (1, 3)}


def supported_ops():
    return sorted(('%s.%s' % (d, o)) if d else o for d, o in OPS)


class Model:
    def __init__(self, proto):
        self.proto = proto
        self.metadata = dict(proto.metadata)
        self.opsets = dict(proto.opsets)
        for domain, version in self.opsets.items():
            lo, hi = OPSET_RANGE.get(domain, (None, None))
            if lo is None:
                raise UnsupportedModel('operator domain %r is not supported' % domain)
            if not lo <= version <= hi:
                raise UnsupportedModel('%s opset %d is not supported (%d-%d)' % (domain or 'ai.onnx', version, lo, hi))
        g = proto.graph
        self.initializers = g.initializers
        self.inputs = [(n, DTYPES.get(t), s) for n, t, s in g.inputs]
        self.outputs = [n for n, _, _ in g.outputs]
        self.steps = []
        known = set(self.initializers) | {n for n, _, _ in self.inputs} | {''}
        last_use = {}
        for i, node in enumerate(g.nodes):
            key = (node.domain, node.op_type)
            if key not in OPS:
                raise UnsupportedModel('operator %s%s is not supported' % (node.domain + '.' if node.domain else '', node.op_type))
            missing = [x for x in node.inputs if x not in known]
            if missing:
                raise UnsupportedModel('node %s (%s): inputs %s are not produced before use' % (node.name, node.op_type, missing))
            try:
                fn = OPS[key](node.attrs, self.opsets.get(node.domain, 1))
            except UnsupportedModel:
                raise
            except (KeyError, TypeError, ValueError) as e:
                raise UnsupportedModel('node %s (%s): %s' % (node.name or i, node.op_type, e))
            self.steps.append((node, fn))
            known.update(node.outputs)
            for x in node.inputs:
                last_use[x] = i
        absent = [o for o in self.outputs if o not in known]
        if absent:
            raise UnsupportedModel('graph outputs %s are never produced' % absent)
        # intermediate values that can be dropped after each step (keeps peak memory low)
        keep = set(self.outputs) | set(self.initializers)
        self.release = [[x for x, j in last_use.items() if j == i and x not in keep] for i in range(len(self.steps))]

    @classmethod
    def load(cls, path_or_bytes):
        data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
        return cls(ModelProto(data))

    def input_spec(self):
        return [{'name': n, 'type': DTYPE_NAMES.get(next((t for m, t, _ in self.proto.graph.inputs if m == n), 0)),
                 'shape': s} for n, _, s in self.inputs]

    def run(self, feeds, outputs=None):
        values = dict(self.initializers)
        for name, dtype, shape in self.inputs:
            if name not in feeds:
                raise ValueError('missing input %r' % name)
            x = np.asarray(feeds[name])
            if dtype is not None and x.dtype != dtype:
                if not np.can_cast(x.dtype, dtype, casting='same_kind'):
                    raise ValueError('input %r must be %s, got %s' % (name, np.dtype(dtype).name, x.dtype))
                x = x.astype(dtype)
            if shape is not None:
                if x.ndim != len(shape) or any(isinstance(d, int) and d != s for d, s in zip(shape, x.shape)):
                    raise ValueError('input %r has shape %s, expected %s' % (name, x.shape, shape))
            values[name] = x
        values[''] = None
        for (node, fn), release in zip(self.steps, self.release):
            args = [values[x] for x in node.inputs]
            while args and args[-1] is None:     # trailing optional inputs
                args.pop()
            out = fn(*args)
            for name, val in zip(node.outputs, out):
                if name:
                    values[name] = val if isinstance(val, np.ndarray) else np.asarray(val)
            for name in release:
                values.pop(name, None)
        wanted = outputs or self.outputs
        return {k: values[k] for k in wanted}
