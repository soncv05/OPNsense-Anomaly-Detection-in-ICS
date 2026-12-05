import json
import math
import os
import unittest

from tests.helpers import FIXTURES, MAC_A, MAC_B, arp, ethernet, ipv4_icmp, ipv4_tcp, ipv4_udp
from lib.flows import NUMERIC_FEATURES, FeatureVectorizer, FlowMeter
from lib.pcap import PcapStreamReader

IDX = {n: i for i, n in enumerate(NUMERIC_FEATURES)}


def run(frames, interval=0.05):
    meter, out = FlowMeter(interval), []
    for ts, frame in frames:
        out += meter.add(ts, frame)
    return out + meter.flush()


class TestAgainstIcsNad(unittest.TestCase):
    """The first packets of ABB_nmap_0715.pcap give exactly the first rows of ABB_nmap_0715_.csv."""

    def test_capture_excerpt(self):
        with open(os.path.join(FIXTURES, 'abb_nmap_head.json'), encoding='utf-8') as fh:
            expected = json.load(fh)
        meter, closed = FlowMeter(), []
        with open(os.path.join(FIXTURES, 'abb_nmap_head.pcap'), 'rb') as fh:
            for ts, frame in PcapStreamReader(fh).records():
                closed += meter.add(ts, frame)
        self.assertEqual(meter.packets, expected['packets'])
        self.assertEqual(len(closed), len(expected['closed_flows']))
        for f, row in zip(closed, expected['closed_flows']):
            self.assertEqual((f.src, f.dst, f.src_macs, f.dst_macs, f.src_ips, f.dst_ips, f.protocol),
                             (row['sAddress'], row['rAddress'], row['sMACs'], row['rMACs'], row['sIPs'], row['rIPs'],
                              row['protocol']))
            self.assertAlmostEqual(f.start, row['start'], places=6)
            self.assertAlmostEqual(f.end, row['end'], places=6)
            for name, mine, ref in zip(NUMERIC_FEATURES, f.values, row['values']):
                if ref is None:
                    self.assertTrue(math.isnan(mine), name)
                else:
                    self.assertTrue(math.isclose(mine, ref, rel_tol=1e-9, abs_tol=1e-12), '%s %r != %r' % (name, mine, ref))


class TestFlowMeter(unittest.TestCase):
    def test_tcp_exchange(self):
        req = ethernet(ipv4_tcp(b'\x00' * 12, src='10.0.0.9', dst='10.0.0.2', ttl=64, flags=0x18, window=1000,
                                seq=1, ack=100))
        rsp = ethernet(ipv4_tcp(b'', src='10.0.0.2', dst='10.0.0.9', sport=502, dport=40000, ttl=128, flags=0x10,
                                window=2000, seq=100, ack=13), src=MAC_B, dst=MAC_A)
        (f,) = run([(10.0, req), (10.02, rsp)])
        # sAddress is the lexically smaller address, not the first sender
        self.assertEqual((f.src, f.dst, f.protocol), ('10.0.0.2', '10.0.0.9', 'IPV4-TCP'))
        self.assertEqual((f.src_macs, f.dst_macs, f.src_ips, f.dst_ips),
                         ('02:00:00:00:00:0b', '02:00:00:00:00:0a', '10.0.0.2', '10.0.0.9'))
        v = f.raw()
        self.assertEqual((v['sPackets'], v['rPackets'], v['sBytesSum'], v['rBytesSum']), (1, 1, 40, 52))
        self.assertEqual((v['sPayloadSum'], v['rPayloadSum']), (0, 12))
        self.assertEqual((v['sttl'], v['rttl'], v['sWinTCP'], v['rWinTCP']), (128, 64, 2000, 1000))
        self.assertEqual((v['sAckRate'], v['rAckRate'], v['sPshRate'], v['rPshRate']), (1.0, 1.0, 0.0, 1.0))
        self.assertAlmostEqual(v['duration'], 0.020001, places=6)
        self.assertEqual(v['sLoad'], round(40 * 8 / (0.02 + 1e-6), 3))
        self.assertAlmostEqual(v['sAckDelayMax'], 0.02, places=3)   # response seq matches the request ack
        self.assertTrue(math.isnan(v['rAckDelayMax']))
        self.assertTrue(math.isnan(v['sInterPacketAvg']))
        self.assertEqual(f.packets, 2)
        self.assertEqual(f.bytes, 92)

    def test_window_expiry(self):
        frame = ethernet(ipv4_tcp(b'x'))
        meter = FlowMeter(0.05)
        self.assertEqual(meter.add(1.00, frame), [])
        self.assertEqual(meter.add(1.05, frame), [], 'first packet + interval >= ts keeps the flow open')
        closed = meter.add(1.0501, frame)
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0].packets, 2)
        self.assertEqual(len(meter), 1)
        self.assertEqual(meter.expire(1.10), [])
        self.assertEqual(len(meter.expire(1.1002)), 1, 'idle clock closes flows too')
        self.assertEqual(len(meter), 0)

    def test_flows_close_in_start_order(self):
        a, b = ethernet(ipv4_tcp(b'x', src='10.0.0.5')), ethernet(ipv4_tcp(b'x', src='10.0.0.6'))
        flows = run([(0.0, a), (0.01, b), (0.02, a), (0.2, b)])
        self.assertEqual([f.dst for f in flows], ['10.0.0.5', '10.0.0.6', '10.0.0.6'])

    def test_arp_is_keyed_by_mac(self):
        # the broadcast request and the unicast reply are two flows (MAC pairs differ)
        req, rsp = run([(0.0, arp(op=1)), (0.001, arp(op=2, src=MAC_B, dst=MAC_A))])
        self.assertEqual((req.src, req.dst, req.protocol), ('02:00:00:00:00:0a', 'ff:ff:ff:ff:ff:ff', 'ARP'))
        self.assertEqual((rsp.src, rsp.dst, rsp.protocol), ('02:00:00:00:00:0a', '02:00:00:00:00:0b', 'ARP'))
        self.assertEqual((rsp.raw()['sPackets'], rsp.raw()['rPackets']), (0, 1))
        v = req.raw()
        self.assertEqual((v['sBytesSum'], v['sPayloadSum']), (60, 56))
        self.assertEqual(req.src_ips, '')
        self.assertTrue(math.isnan(v['sFragmentRate']))

    def test_icmp_udp_payload_fix_and_single_packet(self):
        (f,) = run([(5.0, ethernet(ipv4_icmp(b'\x00' * 32)))])
        v = f.raw()
        self.assertEqual(v['sBytesSum'], 60)
        self.assertEqual(v['sPayloadSum'], 8, 'ICSFlowGenerator subtracts 52 bytes of headers')
        self.assertEqual(v['duration'], 1e-6)
        m = dict(zip(NUMERIC_FEATURES, f.model_values()))
        self.assertEqual((m['sPayloadSum'], m['sPayloadMax'], m['sPayloadMin'], m['sPayloadAvg']), (32, 32, 32, 32))
        self.assertEqual((m['duration'], m['sLoad'], m['rLoad']), (0.0, 0.0, 0.0))
        self.assertEqual(m['sttl'], 0.0, 'NaN (non TCP) becomes 0')
        (u,) = run([(0.0, ethernet(ipv4_udp(b'\x00' * 2)))])
        mu = dict(zip(NUMERIC_FEATURES, u.model_values()))
        self.assertEqual((u.raw()['sPayloadSum'], mu['sPayloadSum']), (-22, 2))
        self.assertEqual(mu['rPayloadSum'], 0.0)

    def test_negative_payload_clipped(self):
        (f,) = run([(0.0, ethernet(ipv4_tcp(b'', frag=0x0010)))])   # later fragment: no TCP header parsed
        self.assertEqual(f.protocol, 'IPV4-TCP')
        self.assertEqual(f.raw()['sPayloadSum'], -12)
        m = dict(zip(NUMERIC_FEATURES, f.model_values()))
        self.assertEqual(m['sPayloadSum'], 0.0)
        self.assertEqual(m['sFragmentRate'], 1.0)
        self.assertEqual(m['sSynRate'], 0.0)

    def test_tcp_flow_with_unparsable_later_packet(self):
        first = ethernet(ipv4_tcp(b'x', flags=0x02, window=500))
        fragment = ethernet(ipv4_tcp(b'', frag=0x0010))           # same addresses, no readable TCP header
        truncated = ethernet(ipv4_tcp(b'x', flags=0x02))[:14 + 20 + 10]
        (f,) = run([(0.0, first), (0.001, fragment), (0.002, truncated)])
        v = f.raw()
        self.assertEqual(v['sPackets'] + v['rPackets'], 3)
        self.assertEqual(max(v['sSynRate'], v['rSynRate']), round(1 / 3, 3))

    def test_fragments_and_other_ethertypes(self):
        (f,) = run([(0.0, ethernet(ipv4_icmp(frag=0x2000))), (0.001, ethernet(ipv4_icmp(frag=0)))])
        self.assertEqual(f.raw()['sFragmentRate'], 0.5)
        lldp = ethernet(b'\x02\x07' + b'\x00' * 40, ethertype=0x88cc, dst=b'\x01\x80\xc2\x00\x00\x0e')
        (g,) = run([(0.0, lldp)])
        self.assertEqual((g.protocol, g.model_protocol), ('35020', 'LLDP'))
        (h,) = run([(0.0, ethernet(ipv4_tcp(b'x'), vlans=(10,)))])
        self.assertEqual(h.protocol, '33024', 'tagged frames are not decapsulated, as in ICSFlowGenerator')

    def test_short_frames_are_skipped_but_advance_time(self):
        meter = FlowMeter()
        meter.add(0.0, ethernet(ipv4_tcp(b'x')))
        closed = meter.add(1.0, b'\x00' * 10)
        self.assertEqual(len(closed), 1)
        self.assertEqual(meter.packets, 1)
        self.assertEqual(len(meter), 0)


class TestFeatureVectorizer(unittest.TestCase):
    def test_order_and_protocol_one_hot(self):
        names = ['proto_IPV4-ICMP', 'sPackets', 'proto_ARP', 'duration', 'sPayloadSum']
        vec = FeatureVectorizer(names)
        (icmp,) = run([(0.0, ethernet(ipv4_icmp(b'\x00' * 32)))])
        self.assertEqual(vec.row(icmp), [1.0, 1.0, 0.0, 0.0, 32.0])
        (lldp,) = run([(0.0, ethernet(b'\x00' * 46, ethertype=0x88cc))])
        self.assertEqual(vec.row(lldp)[0] + vec.row(lldp)[2], 0.0, 'protocol unknown to the model: all zero')
        m = vec.matrix([icmp, lldp])
        self.assertEqual(m.shape, (2, 5))
        self.assertEqual(str(m.dtype), 'float64')
        self.assertEqual(vec.matrix([]).shape, (0, 5))

    def test_unknown_or_duplicate_features(self):
        with self.assertRaises(ValueError):
            FeatureVectorizer(['sPackets', 'sFoo'])
        with self.assertRaises(ValueError):
            FeatureVectorizer(['sPackets', 'sPackets'])
        with self.assertRaises(ValueError):
            FeatureVectorizer(['proto_'])


if __name__ == '__main__':
    unittest.main()
