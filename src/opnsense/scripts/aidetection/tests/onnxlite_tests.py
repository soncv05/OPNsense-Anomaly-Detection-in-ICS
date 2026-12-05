import os
import struct
import unittest

import numpy as np

from tests.helpers import FIXTURES
from lib.onnxlite import Model, UnsupportedModel, supported_ops
from lib.onnxlite import proto

TINY = ('tiny_rf', 'tiny_iforest', 'tiny_svm', 'tiny_mlp', 'tiny_autoencoder')


class TestGolden(unittest.TestCase):
    """onnxlite vs onnxruntime outputs recorded by ics-ai/src/make_test_fixtures.py."""

    @classmethod
    def setUpClass(cls):
        cls.golden = np.load(os.path.join(FIXTURES, 'golden.npz'), allow_pickle=False)

    def test_every_family(self):
        x = self.golden['x']
        for name in TINY:
            with self.subTest(name):
                out = Model.load(os.path.join(FIXTURES, name + '.onnx')).run({'features': x})
                np.testing.assert_array_equal(out['label'], self.golden[name + '_label'])
                np.testing.assert_allclose(out['score'], self.golden[name + '_score'], rtol=1e-6, atol=1e-7)
                self.assertEqual(out['label'].dtype, np.int64)

    def test_batch_independence(self):
        m = Model.load(os.path.join(FIXTURES, 'tiny_rf.onnx'))
        x = self.golden['x']
        whole = m.run({'features': x})['label']
        parts = np.concatenate([m.run({'features': x[i:i + 5]})['label'] for i in range(0, len(x), 5)])
        np.testing.assert_array_equal(whole, parts)
        self.assertEqual(m.run({'features': x[:0]})['label'].shape, (0,))

    def test_metadata_and_inputs(self):
        m = Model.load(os.path.join(FIXTURES, 'tiny_svm.onnx'))
        self.assertIn('aidetection.manifest', m.metadata)
        self.assertEqual(m.input_spec(), [{'name': 'features', 'type': 'double', 'shape': ['N', 54]}])
        self.assertEqual(m.outputs, ['label', 'score'])
        with self.assertRaises(ValueError):
            m.run({'features': np.zeros((2, 53))})
        with self.assertRaises(ValueError):
            m.run({})
        with self.assertRaises(ValueError):
            m.run({'features': np.zeros((2, 54), dtype=np.complex128)})


def _raw_varint(v):
    v &= (1 << 64) - 1
    out = b''
    while True:
        b = v & 0x7F
        v >>= 7
        out += bytes([b | (0x80 if v else 0)])
        if not v:
            return out


def _key(num, wt):
    return _raw_varint(num << 3 | wt)


def _ld(num, payload):
    return _key(num, 2) + _raw_varint(len(payload)) + payload


def _varint(num, v):
    return _key(num, 0) + _raw_varint(v)


def _str(num, s):
    return _ld(num, s.encode())


def tensor_proto(name, arr):
    dtype = {np.dtype(np.float32): 1, np.dtype(np.int64): 7, np.dtype(np.float64): 11}[arr.dtype]
    body = b''.join(_varint(1, d) for d in arr.shape) + _varint(2, dtype) + _str(8, name)
    return body + _ld(9, arr.astype(arr.dtype.newbyteorder('<')).tobytes())


def value_info(name, elem, dims):
    shape = b''.join(_ld(1, _varint(1, d) if isinstance(d, int) else _str(2, d)) for d in dims)
    return _str(1, name) + _ld(2, _ld(1, _varint(1, elem) + _ld(2, shape)))


def node(op, inputs, outputs, attrs=b'', domain=''):
    return (b''.join(_str(1, i) for i in inputs) + b''.join(_str(2, o) for o in outputs) + _str(4, op)
            + attrs + (_str(7, domain) if domain else b''))


def attr_int(name, v):
    return _ld(5, _str(1, name) + _varint(3, v) + _varint(20, 2))


def attr_ints(name, vs):
    return _ld(5, _str(1, name) + b''.join(_varint(8, v) for v in vs) + _varint(20, 7))


def attr_float(name, v):
    return _ld(5, _str(1, name) + _key(2, 5) + struct.pack('<f', v) + _varint(20, 1))


def model_proto(nodes, inits, inputs, outputs, opset=17, ml=None):
    graph = b''.join(_ld(1, n) for n in nodes) + _str(2, 'g') + b''.join(_ld(5, t) for t in inits) \
        + b''.join(_ld(11, i) for i in inputs) + b''.join(_ld(12, o) for o in outputs)
    ops = _ld(8, _varint(2, opset)) + (_ld(8, _str(1, 'ai.onnx.ml') + _varint(2, ml)) if ml else b'')
    return _varint(1, 8) + _ld(7, graph) + ops


class TestHandBuiltGraphs(unittest.TestCase):
    """Small graphs encoded here, so the decoder is checked independently of the exporter."""

    def run_graph(self, nodes, inits, x, out='y', opset=17, ml=None, elem=1):
        data = model_proto(nodes, inits, [value_info('x', elem, ['N', x.shape[1]])], [value_info(out, elem, ['N'])],
                           opset, ml)
        return Model.load(data).run({'x': x})[out]

    def test_gemm_relu_softmax_argmax(self):
        w = np.array([[1, -1], [2, 0.5], [0, 1]], np.float32)
        b = np.array([0.1, -0.2], np.float32)
        x = np.array([[1, 2, 3], [-1, 0, 4]], np.float32)
        nodes = [node('Gemm', ['x', 'w', 'b'], ['h'], attr_float('alpha', 2.0)), node('Relu', ['h'], ['r']),
                 node('Softmax', ['r'], ['p'], attr_int('axis', 1)),
                 node('ArgMax', ['p'], ['y'], attr_int('axis', 1) + attr_int('keepdims', 0))]
        y = self.run_graph(nodes, [tensor_proto('w', w), tensor_proto('b', b)], x)
        np.testing.assert_array_equal(y, (np.maximum(2 * x @ w + b, 0)).argmax(1))

    def test_reduce_with_axes_input_and_negative_ints(self):
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        nodes = [node('ReduceSum', ['x', 'axes'], ['y'], attr_int('keepdims', 0))]
        y = self.run_graph(nodes, [tensor_proto('axes', np.array([-1], np.int64))], x)
        np.testing.assert_array_equal(y, x.sum(1))

    def test_tree_ensemble_regressor_modes_and_missing(self):
        # tree 0: x0 <= 0.5 ? 1.0 : 2.0 ; tree 1: x1 < 3 ? 10 : 20 (NaN goes true)
        attrs = (attr_ints('nodes_treeids', [0, 0, 0, 1, 1, 1]) + attr_ints('nodes_nodeids', [0, 1, 2, 0, 1, 2])
                 + attr_ints('nodes_featureids', [0, 0, 0, 1, 0, 0])
                 + _ld(5, _str(1, 'nodes_modes') + b''.join(_ld(9, m.encode()) for m in
                       ['BRANCH_LEQ', 'LEAF', 'LEAF', 'BRANCH_LT', 'LEAF', 'LEAF']) + _varint(20, 8))
                 + _ld(5, _str(1, 'nodes_values') + b''.join(_key(7, 5) + struct.pack('<f', v) for v in [0.5, 0, 0, 3, 0, 0])
                       + _varint(20, 6))
                 + attr_ints('nodes_truenodeids', [1, 0, 0, 1, 0, 0]) + attr_ints('nodes_falsenodeids', [2, 0, 0, 2, 0, 0])
                 + attr_ints('nodes_missing_value_tracks_true', [0, 0, 0, 1, 0, 0])
                 + attr_ints('target_treeids', [0, 0, 1, 1]) + attr_ints('target_nodeids', [1, 2, 1, 2])
                 + attr_ints('target_ids', [0, 0, 0, 0])
                 + _ld(5, _str(1, 'target_weights') + b''.join(_key(7, 5) + struct.pack('<f', v) for v in [1, 2, 10, 20])
                       + _varint(20, 6))
                 + attr_int('n_targets', 1))
        x = np.array([[0.5, 2.9], [0.6, 3.0], [0.0, np.nan], [np.nan, 5]], np.float32)
        y = self.run_graph([node('TreeEnsembleRegressor', ['x'], ['y'], attrs, 'ai.onnx.ml')], [], x, ml=3)
        np.testing.assert_array_equal(y.ravel(), [11, 22, 11, 22])

    def test_unsupported(self):
        x = value_info('x', 1, ['N', 2])
        with self.assertRaisesRegex(UnsupportedModel, 'operator Foo'):
            Model.load(model_proto([node('Foo', ['x'], ['y'])], [], [x], [value_info('y', 1, ['N'])]))
        with self.assertRaisesRegex(UnsupportedModel, 'opset'):
            Model.load(model_proto([node('Relu', ['x'], ['y'])], [], [x], [value_info('y', 1, ['N'])], opset=99))
        with self.assertRaisesRegex(UnsupportedModel, 'not produced'):
            Model.load(model_proto([node('Relu', ['z'], ['y'])], [], [x], [value_info('y', 1, ['N'])]))
        with self.assertRaises(proto.DecodeError):
            Model.load(b'\x0a\xff\xff')

    def test_supported_ops_listing(self):
        ops = supported_ops()
        for name in ('Gemm', 'MatMul', 'Conv', 'ai.onnx.ml.TreeEnsembleRegressor', 'ai.onnx.ml.TreeEnsembleClassifier'):
            self.assertIn(name, ops)


if __name__ == '__main__':
    unittest.main()
