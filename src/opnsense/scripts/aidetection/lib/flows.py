"""
Streaming ICS flow meter, feature spec "icsflow/1".

Re-implements ICSFlowGenerator exactly as the training data was produced (extract_flows() in
data_processing_abb.ipynb, verified cell by cell against the ICS-NAD CSV files), then applies the
same corrections as fix_features() in data_processing_3datasets.ipynb. Pure standard library so
the very same code runs on the firewall and in the training / verification tools.

A flow is keyed by (min(addr), max(addr), protocol) where addr is the IPv4 address, or the MAC
address for non IPv4 frames. It is closed once a packet (or the clock) is more than `interval`
seconds past the first packet of the flow.
"""

import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field

FEATURE_SPEC = 'icsflow/1'
DEFAULT_INTERVAL = 0.05
LINKTYPE_ETHERNET = 1
NAN = math.nan

_SIDE = ['Packets', 'BytesSum', 'BytesMax', 'BytesMin', 'BytesAvg', 'Load', 'PayloadSum', 'PayloadMax',
         'PayloadMin', 'PayloadAvg', 'InterPacketAvg', 'ttl', 'AckRate', 'UrgRate', 'FinRate', 'PshRate',
         'SynRate', 'RstRate', 'WinTCP', 'FragmentRate']
# numeric columns in ICS-NAD CSV order (duration, 20 sender/receiver pairs, 6 ACK delay columns)
NUMERIC_FEATURES = ['duration'] + [s + stat for stat in _SIDE for s in 'sr'] + [
    'sAckDelayMax', 'rAckDelayMax', 'sAckDelayMin', 'rAckDelayMin', 'sAckDelayAvg', 'rAckDelayAvg']
PROTOCOL_PREFIX = 'proto_'
PROTOCOL_NAMES = {'35020': 'LLDP', '35067': 'PRP'}
IPPROTO = {1: 'ICMP', 2: 'IGMP', 6: 'TCP', 17: 'UDP'}
ETHERTYPES = {0x0806: 'ARP', 0x86dd: 'IPV6'}
NON_TCP_PAYLOAD_FIX = ('IPV4-UDP', 'IPV4-ICMP')
_IDX = {name: i for i, name in enumerate(NUMERIC_FEATURES)}
_PAYLOAD_IDX = [i for i, name in enumerate(NUMERIC_FEATURES) if 'Payload' in name]


def _mac(b):
    return '%02x:%02x:%02x:%02x:%02x:%02x' % tuple(b)


class Packet:
    __slots__ = ('t', 'smac', 'dmac', 'ip', 'src', 'dst', 'proto', 'length', 'ttl', 'frag', 'tcp',
                 'seq', 'ack', 'flags', 'win', 'payload')

    @classmethod
    def parse(cls, ts, b):
        """Ethernet frame -> Packet (same field rules as ICSFlowGenerator)."""
        p = cls()
        p.t = ts
        p.smac, p.dmac = _mac(b[6:12]), _mac(b[0:6])
        p.tcp = p.ip = False
        # a TCP flow may contain packets whose TCP header cannot be read (later fragments, truncated
        # frames); they count as no flags / zero window instead of aborting the whole capture
        p.flags = p.win = 0
        et = (b[12] << 8) | b[13]
        if et == 0x0800 and len(b) >= 34:
            ihl = (b[14] & 15) * 4
            iplen = (b[16] << 8) | b[17]
            fl = (b[20] << 8) | b[21]
            pr = b[23]
            p.ip = True
            p.src = '%d.%d.%d.%d' % tuple(b[26:30])
            p.dst = '%d.%d.%d.%d' % tuple(b[30:34])
            p.proto = 'IPV4-' + IPPROTO.get(pr, str(pr))
            p.length, p.ttl = iplen, b[22]
            p.frag = bool(fl & 0x2000) or (fl & 0x1fff) != 0
            if pr == 6 and (fl & 0x1fff) == 0 and len(b) >= 14 + ihl + 20:
                o = 14 + ihl
                p.seq, p.ack = struct.unpack_from('>II', b, o + 4)
                p.tcp, p.flags = True, b[o + 13]
                p.win = (b[o + 14] << 8) | b[o + 15]
                p.payload = iplen - ihl - (b[o + 12] >> 4) * 4
            else:
                p.payload = iplen - 52
        else:
            p.src, p.dst = p.smac, p.dmac
            p.length, p.payload = len(b), len(b) - 4
            p.proto = ETHERTYPES.get(et, str(et))
        return p


def _side_stats(pk, win):
    n = len(pk)
    if n == 0:
        return [0, 0, NAN, NAN, NAN, 0.0, 0, NAN, NAN, NAN, NAN] + [NAN] * 9
    L = [x.length for x in pk]
    P = [x.payload for x in pk]
    out = [n, sum(L), max(L), min(L), round(sum(L) / n, 3), round(sum(L) * 8 / win, 3),
           sum(P), max(P), min(P), round(sum(P) / n, 3), (pk[-1].t - pk[0].t) / (n - 1) if n > 1 else NAN]
    if pk[0].tcp:
        fl = [x.flags for x in pk]

        def rate(m):
            return round(sum(1 for f in fl if f & m) / n, 3)

        out += [round(sum(x.ttl for x in pk) / n, 3), rate(0x10), rate(0x20), rate(0x01), rate(0x08),
                rate(0x02), rate(0x04), round(sum(x.win for x in pk) / n, 3)]
    else:
        out += [NAN] * 8
    return out + [sum(1 for x in pk if x.frag) / n if pk[0].ip else NAN]


def _agg(d, fn, k):
    return round(fn(d), k) if d else NAN


@dataclass
class FlowRecord:
    """One closed flow: identification columns and the 47 raw numeric columns of the ICS-NAD CSV."""
    src: str
    dst: str
    protocol: str
    start: float
    end: float
    src_macs: str
    dst_macs: str
    src_ips: str
    dst_ips: str
    values: list = field(repr=False)

    @property
    def packets(self):
        return int(self.values[_IDX['sPackets']] + self.values[_IDX['rPackets']])

    @property
    def bytes(self):
        return int(self.values[_IDX['sBytesSum']] + self.values[_IDX['rBytesSum']])

    @property
    def model_protocol(self):
        return PROTOCOL_NAMES.get(self.protocol, self.protocol)

    def raw(self):
        """CSV-equivalent numeric columns (NaN where ICSFlowGenerator writes an empty cell)."""
        return dict(zip(NUMERIC_FEATURES, self.values))

    def model_values(self):
        """fix_features(): the corrections applied to every CSV row before training."""
        v = list(self.values)
        if self.model_protocol in NON_TCP_PAYLOAD_FIX:
            for side in 'sr':
                v[_IDX[side + 'PayloadSum']] += 24 * v[_IDX[side + 'Packets']]
                for stat in ('Max', 'Min', 'Avg'):
                    v[_IDX[side + 'Payload' + stat]] += 24
        for i in _PAYLOAD_IDX:
            if v[i] < 0:
                v[i] = 0.0
        if v[0] <= 1e-6:
            v[0] = v[_IDX['sLoad']] = v[_IDX['rLoad']] = 0.0
        return [float(x) if math.isfinite(x) else 0.0 for x in v]


class _Flow:
    __slots__ = ('src', 'des', 'proto', 'sen', 'rec', 'acc_s', 'acc_r', 'dly_s', 'dly_r', 'smac', 'dmac', 'sip', 'dip')

    def __init__(self, key):
        self.src, self.des, self.proto = key
        self.sen, self.rec = [], []
        self.acc_s, self.acc_r, self.dly_s, self.dly_r = {}, {}, [], []
        self.smac, self.dmac, self.sip, self.dip = set(), set(), set(), set()

    def add(self, p):
        fwd = p.src == self.src
        (self.sen if fwd else self.rec).append(p)
        if p.tcp:
            if fwd:
                self.acc_s[p.ack] = p.t
                if p.seq in self.acc_r:
                    self.dly_s.append(p.t - self.acc_r[p.seq])
            else:
                self.acc_r[p.ack] = p.t
                if p.seq in self.acc_s:
                    self.dly_r.append(p.t - self.acc_s[p.seq])
        if fwd:
            self.smac.add(p.smac)
            self.dmac.add(p.dmac)
        else:
            self.smac.add(p.dmac)
            self.dmac.add(p.smac)
        if p.ip:
            if fwd:
                self.sip.add(p.src)
                self.dip.add(p.dst)
            else:
                self.sip.add(p.dst)
                self.dip.add(p.src)

    def finish(self):
        st = min(x[0].t for x in (self.sen, self.rec) if x)
        en = max(x[-1].t for x in (self.sen, self.rec) if x)
        win = en - st + 1e-6
        s, r = _side_stats(self.sen, win), _side_stats(self.rec, win)
        values = [round(win, 6)]
        for a, b in zip(s, r):
            values += [a, b]
        values += [_agg(self.dly_s, max, 3), _agg(self.dly_r, max, 3), _agg(self.dly_s, min, 3),
                   _agg(self.dly_r, min, 3), _agg(self.dly_s, lambda d: sum(d) / len(d), 6),
                   _agg(self.dly_r, lambda d: sum(d) / len(d), 6)]
        return FlowRecord(self.src, self.des, self.proto, st, en, '/'.join(sorted(self.smac)),
                          '/'.join(sorted(self.dmac)), '/'.join(sorted(self.sip)), '/'.join(sorted(self.dip)), values)


class FlowMeter:
    """Feed Ethernet frames in capture order; closed flows are returned as they expire."""

    def __init__(self, interval=DEFAULT_INTERVAL):
        self.interval = float(interval)
        self.active = OrderedDict()
        self.packets = 0

    def expire(self, now):
        """Close every flow whose first packet is more than `interval` before `now`."""
        done, active, interval = [], self.active, self.interval
        while active:
            k = next(iter(active))
            t0, f = active[k]
            if t0 + interval >= now:
                break
            del active[k]
            done.append(f.finish())
        return done

    def add(self, ts, frame):
        done = self.expire(ts) if self.active else []
        if len(frame) < 14:
            return done
        p = Packet.parse(ts, frame)
        a, b = (p.src, p.dst) if p.src <= p.dst else (p.dst, p.src)
        key = (a, b, p.proto)
        entry = self.active.get(key)
        if entry is None:
            entry = self.active[key] = (ts, _Flow(key))
        entry[1].add(p)
        self.packets += 1
        return done

    def flush(self):
        done = [f.finish() for _, f in self.active.values()]
        self.active.clear()
        return done

    def __len__(self):
        return len(self.active)


class FeatureVectorizer:
    """Maps FlowRecords onto the ordered feature list of a model manifest."""

    def __init__(self, feature_names):
        self.names = list(feature_names)
        self.numeric = []      # (column in the model input, index in FlowRecord.values)
        self.protocols = {}    # protocol name -> column
        unknown = []
        for col, name in enumerate(self.names):
            if name in _IDX:
                self.numeric.append((col, _IDX[name]))
            elif name.startswith(PROTOCOL_PREFIX) and len(name) > len(PROTOCOL_PREFIX):
                self.protocols[name[len(PROTOCOL_PREFIX):]] = col
            else:
                unknown.append(name)
        if unknown:
            raise ValueError('unknown %s features: %s' % (FEATURE_SPEC, ', '.join(unknown)))
        if len(set(self.names)) != len(self.names):
            raise ValueError('duplicate feature names')

    def row(self, flow):
        out = [0.0] * len(self.names)
        v = flow.model_values()
        for col, i in self.numeric:
            out[col] = v[i]
        col = self.protocols.get(flow.model_protocol)
        if col is not None:
            out[col] = 1.0
        return out

    def matrix(self, flows):
        """(N, F) float64 matrix, the dtype of the ONNX input (features are built in double at training)."""
        import numpy as np
        return np.array([self.row(f) for f in flows], dtype=np.float64).reshape(len(flows), len(self.names))
