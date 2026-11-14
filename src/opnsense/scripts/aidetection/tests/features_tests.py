import unittest

from tests.helpers import ethernet, ipv4_tcp, modbus, null_frame
from lib.features import ModbusFeatureExtractor


def reference_bytes(ip_packet):
    """Same slicing as raw_bytes_from_pcap() in build_binary_images.ipynb."""
    ihl = (ip_packet[0] & 0x0F) * 4
    total = int.from_bytes(ip_packet[2:4], 'big')
    tcp = ip_packet[ihl:total]
    doff = (tcp[12] >> 4) * 4
    data = tcp[doff:]
    return ip_packet[0:10] + tcp[0:4] + tcp[12:16] + (data[:12] + b'\x00' * 12)[:12]


class TestModbusFeatureExtractor(unittest.TestCase):
    def setUp(self):
        self.ex = ModbusFeatureExtractor(502)
        self.ip = ipv4_tcp(modbus(trans_id=0x1234, unit_id=7, func_code=16, data=b'\x00\x01\x00\x02\x04\xaa\xbb\xcc\xdd'))

    def test_ethernet(self):
        rec = self.ex.extract(1.5, 1, ethernet(self.ip))
        self.assertEqual(rec.bytes30, reference_bytes(self.ip))
        self.assertEqual(len(rec.bytes30), 30)
        self.assertEqual((rec.src_ip, rec.src_port, rec.dst_ip, rec.dst_port), ('10.0.0.1', 40000, '10.0.0.2', 502))
        self.assertEqual((rec.trans_id, rec.unit_id, rec.func_code), (0x1234, 7, 16))
        self.assertEqual(rec.ts, 1.5)

    def test_vlan_and_qinq(self):
        for vlans in ((10,), (10, 20)):
            self.assertEqual(self.ex.extract(0, 1, ethernet(self.ip, vlans)).bytes30, reference_bytes(self.ip))

    def test_null_raw_loop(self):
        self.assertEqual(self.ex.extract(0, 0, null_frame(self.ip, '<')).bytes30, reference_bytes(self.ip))
        self.assertEqual(self.ex.extract(0, 0, null_frame(self.ip, '>')).bytes30, reference_bytes(self.ip))
        self.assertEqual(self.ex.extract(0, 108, null_frame(self.ip, '>')).bytes30, reference_bytes(self.ip))
        self.assertEqual(self.ex.extract(0, 101, self.ip).bytes30, reference_bytes(self.ip))
        self.assertEqual(self.ex.extract(0, 12, self.ip).bytes30, reference_bytes(self.ip))

    def test_response_direction(self):
        ip = ipv4_tcp(modbus(), src='10.0.0.2', dst='10.0.0.1', sport=502, dport=40000)
        self.assertIsNotNone(self.ex.extract(0, 1, ethernet(ip)))

    def test_short_payload_is_zero_padded_and_ethernet_padding_ignored(self):
        ip = ipv4_tcp(b'\x00\x05\x00')
        rec = self.ex.extract(0, 1, ethernet(ip))
        self.assertEqual(rec.bytes30[18:], b'\x00\x05\x00' + b'\x00' * 9)
        self.assertEqual(rec.bytes30, reference_bytes(ip))
        self.assertIsNone(rec.func_code)

    def test_tcp_options(self):
        ip = ipv4_tcp(modbus(), tcp_options=b'\x01\x01\x08\x0a' + b'\x00' * 8)
        self.assertEqual(self.ex.extract(0, 1, ethernet(ip)).bytes30, reference_bytes(ip))

    def test_rejected(self):
        self.assertIsNone(self.ex.extract(0, 1, ethernet(ipv4_tcp(b''))), 'pure ACK')
        self.assertIsNone(self.ex.extract(0, 1, ethernet(ipv4_tcp(modbus(), sport=1, dport=2))), 'wrong port')
        self.assertIsNone(self.ex.extract(0, 1, ethernet(ipv4_tcp(modbus(), frag=0x2000))), 'MF fragment')
        self.assertIsNone(self.ex.extract(0, 1, ethernet(ipv4_tcp(modbus(), frag=0x0010))), 'later fragment')
        udp = bytearray(self.ip)
        udp[9] = 17
        self.assertIsNone(self.ex.extract(0, 1, ethernet(bytes(udp))), 'not TCP')
        arp = b'\x02' * 12 + b'\x08\x06' + b'\x00' * 46
        self.assertIsNone(self.ex.extract(0, 1, arp), 'not IPv4')
        ipv6 = b'\x02' * 12 + b'\x86\xdd' + b'\x60' + b'\x00' * 60
        self.assertIsNone(self.ex.extract(0, 1, ipv6), 'IPv6')
        self.assertIsNone(self.ex.extract(0, 1, ethernet(self.ip)[:30]), 'truncated')
        self.assertIsNone(self.ex.extract(0, 147, self.ip), 'unknown linktype')

    def test_other_port(self):
        ex = ModbusFeatureExtractor(5020)
        self.assertIsNotNone(ex.extract(0, 1, ethernet(ipv4_tcp(modbus(), dport=5020))))
        self.assertIsNone(ex.extract(0, 1, ethernet(self.ip)))


if __name__ == '__main__':
    unittest.main()
