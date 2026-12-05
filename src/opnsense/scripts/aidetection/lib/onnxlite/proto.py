"""
Minimal protobuf wire-format reader for the subset of onnx.proto used by inference
(ModelProto, GraphProto, NodeProto, AttributeProto, TensorProto, ValueInfoProto).
"""

import struct

import numpy as np

# TensorProto.DataType -> numpy dtype
DTYPES = {
    1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64,
    8: object, 9: np.bool_, 10: np.float16, 11: np.float64, 12: np.uint32, 13: np.uint64,
}
DTYPE_NAMES = {1: 'float', 2: 'uint8', 3: 'int8', 4: 'uint16', 5: 'int16', 6: 'int32', 7: 'int64', 8: 'string',
               9: 'bool', 10: 'float16', 11: 'double', 12: 'uint32', 13: 'uint64'}
# AttributeProto.AttributeType
A_FLOAT, A_INT, A_STRING, A_TENSOR, A_GRAPH, A_FLOATS, A_INTS, A_STRINGS, A_TENSORS = 1, 2, 3, 4, 5, 6, 7, 8, 9


class DecodeError(ValueError):
    pass


def _varint(buf, pos):
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise DecodeError('truncated varint')
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise DecodeError('varint too long')


def _signed(v):
    return v - (1 << 64) if v >= 1 << 63 else v


def fields(buf):
    """Yield (field number, wire type, value) of a serialized message."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        num, wt = key >> 3, key & 7
        if wt == 0:
            val, pos = _varint(buf, pos)
        elif wt == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wt == 2:
            ln, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + ln], pos + ln
        elif wt == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:
            raise DecodeError('unsupported wire type %d' % wt)
        if pos > end:
            raise DecodeError('truncated field %d' % num)
        yield num, wt, val


def _ints(wt, val, out):
    if wt == 0:
        out.append(_signed(val))
    else:
        pos = 0
        while pos < len(val):
            v, pos = _varint(val, pos)
            out.append(_signed(v))


def _floats(wt, val, out, fmt='<f', size=4):
    if wt == 2:
        out.extend(struct.unpack('<%d%s' % (len(val) // size, fmt[1]), bytes(val)))
    else:
        out.append(struct.unpack(fmt, bytes(val))[0])


def _str(val):
    return bytes(val).decode('utf-8')


def tensor(buf):
    """TensorProto -> (name, numpy array)."""
    dims, dtype, name, raw = [], 1, '', None
    f32, i32, i64, f64, u64, strs = [], [], [], [], [], []
    for num, wt, val in fields(buf):
        if num == 1:
            _ints(wt, val, dims)
        elif num == 2:
            dtype = val
        elif num == 4:
            _floats(wt, val, f32)
        elif num == 5:
            _ints(wt, val, i32)
        elif num == 6:
            strs.append(bytes(val))
        elif num == 7:
            _ints(wt, val, i64)
        elif num == 8:
            name = _str(val)
        elif num == 9:
            raw = bytes(val)
        elif num == 10:
            _floats(wt, val, f64, '<d', 8)
        elif num == 11:
            _ints(wt, val, u64)
        elif num in (13, 14) and (num == 13 or val == 1):
            raise DecodeError('tensor %r uses external data, which is not supported' % name)
    if dtype not in DTYPES:
        raise DecodeError('tensor %r: unsupported data type %d' % (name, dtype))
    np_type = DTYPES[dtype]
    shape = tuple(dims)
    if dtype == 8:
        arr = np.array(strs, dtype=object)
    elif raw is not None:
        arr = np.frombuffer(raw, dtype=np.dtype(np_type).newbyteorder('<')).astype(np_type)
    elif dtype == 1:
        arr = np.array(f32, dtype=np.float32)
    elif dtype == 11:
        arr = np.array(f64, dtype=np.float64)
    elif dtype == 7:
        arr = np.array(i64, dtype=np.int64)
    elif dtype in (12, 13):
        arr = np.array(u64, dtype=np_type)
    elif dtype == 10:
        arr = np.array(i32, dtype=np.uint16).view(np.float16)
    else:
        arr = np.array(i32, dtype=np.int64).astype(np_type)
    count = int(np.prod(shape)) if shape else 1
    if arr.size != count:
        raise DecodeError('tensor %r: %d values for shape %s' % (name, arr.size, shape))
    return name, arr.reshape(shape)


def attribute(buf):
    """AttributeProto -> (name, python value)."""
    name, atype = '', None
    f = i = s = t = None
    floats, ints, strings, tensors = [], [], [], []
    has_graph = False
    for num, wt, val in fields(buf):
        if num == 1:
            name = _str(val)
        elif num == 2:
            f = struct.unpack('<f', bytes(val))[0]
        elif num == 3:
            i = _signed(val)
        elif num == 4:
            s = bytes(val)
        elif num == 5:
            t = tensor(val)[1]
        elif num == 6:
            has_graph = True
        elif num == 7:
            _floats(wt, val, floats)
        elif num == 8:
            _ints(wt, val, ints)
        elif num == 9:
            strings.append(bytes(val))
        elif num == 10:
            tensors.append(tensor(val)[1])
        elif num == 20:
            atype = val
    if has_graph or atype in (A_GRAPH, 10):
        raise DecodeError('attribute %r: sub-graphs are not supported' % name)
    if atype is None:   # IR < 3 files have no type field
        atype = (A_FLOAT if f is not None else A_INT if i is not None else A_STRING if s is not None
                 else A_TENSOR if t is not None else A_FLOATS if floats else A_INTS if ints
                 else A_STRINGS if strings else A_TENSORS if tensors else A_INTS)
    value = {A_FLOAT: f, A_INT: i, A_STRING: s, A_TENSOR: t, A_FLOATS: floats, A_INTS: ints,
             A_STRINGS: strings, A_TENSORS: tensors}.get(atype)
    if value is None and atype in (A_FLOAT, A_INT):
        value = 0.0 if atype == A_FLOAT else 0
    if atype == A_STRING and value is None:
        value = b''
    return name, value


class Node:
    __slots__ = ('name', 'op_type', 'domain', 'inputs', 'outputs', 'attrs')

    def __init__(self, buf):
        self.name, self.op_type, self.domain = '', '', ''
        self.inputs, self.outputs, self.attrs = [], [], {}
        for num, wt, val in fields(buf):
            if num == 1:
                self.inputs.append(_str(val))
            elif num == 2:
                self.outputs.append(_str(val))
            elif num == 3:
                self.name = _str(val)
            elif num == 4:
                self.op_type = _str(val)
            elif num == 5:
                k, v = attribute(val)
                self.attrs[k] = v
            elif num == 7:
                self.domain = _str(val)
        if self.domain == 'ai.onnx':
            self.domain = ''


def value_info(buf):
    """ValueInfoProto -> (name, elem type, shape list of int / str / None)."""
    name, elem, shape = '', 0, None
    for num, wt, val in fields(buf):
        if num == 1:
            name = _str(val)
        elif num == 2:
            for n2, _, v2 in fields(val):
                if n2 != 1:
                    continue
                for n3, _, v3 in fields(v2):
                    if n3 == 1:
                        elem = v3
                    elif n3 == 2:
                        shape = []
                        for n4, _, v4 in fields(v3):
                            if n4 != 1:
                                continue
                            dim = None
                            for n5, _, v5 in fields(v4):
                                dim = v5 if n5 == 1 else _str(v5) if n5 == 2 else dim
                            shape.append(dim)
    return name, elem, shape


class Graph:
    def __init__(self, buf):
        self.name, self.nodes, self.initializers = '', [], {}
        self.inputs, self.outputs = [], []
        for num, wt, val in fields(buf):
            if num == 1:
                self.nodes.append(Node(val))
            elif num == 2:
                self.name = _str(val)
            elif num == 5:
                k, v = tensor(val)
                self.initializers[k] = v
            elif num == 11:
                self.inputs.append(value_info(val))
            elif num == 12:
                self.outputs.append(value_info(val))
            elif num == 15:
                raise DecodeError('sparse initializers are not supported')
        # inputs that are also initializers are optional overrides (IR < 4)
        self.inputs = [i for i in self.inputs if i[0] not in self.initializers]


class ModelProto:
    def __init__(self, buf):
        buf = memoryview(buf)
        self.ir_version, self.producer, self.doc, self.graph = 0, '', '', None
        self.opsets, self.metadata = {}, {}
        for num, wt, val in fields(buf):
            if num == 1:
                self.ir_version = val
            elif num == 2:
                self.producer = _str(val)
            elif num == 6:
                self.doc = _str(val)
            elif num == 7:
                self.graph = Graph(val)
            elif num == 8:
                domain, version = '', 0
                for n2, _, v2 in fields(val):
                    if n2 == 1:
                        domain = _str(v2)
                    elif n2 == 2:
                        version = v2
                self.opsets['' if domain == 'ai.onnx' else domain] = version
            elif num == 14:
                kv = {n2: _str(v2) for n2, _, v2 in fields(val)}
                self.metadata[kv.get(1, '')] = kv.get(2, '')
            elif num == 25:
                raise DecodeError('model local functions are not supported')
        if self.graph is None:
            raise DecodeError('model has no graph')
