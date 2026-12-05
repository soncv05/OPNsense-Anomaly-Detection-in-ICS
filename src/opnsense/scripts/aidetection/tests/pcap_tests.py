import os
import tempfile
import threading
import time
import unittest

from tests.helpers import ethernet, ipv4_tcp, modbus, pcap_bytes, pcap_header, pcap_record
from lib.pcap import PcapError, PcapFileSource, PcapStreamReader, SourceError, TcpdumpSource


def reader_for(data, timeout=None):
    fh = tempfile.TemporaryFile()
    fh.write(data)
    fh.seek(0)
    return fh, PcapStreamReader(fh, timeout)


class TestPcapStreamReader(unittest.TestCase):
    def setUp(self):
        self.frames = [ethernet(ipv4_tcp(modbus(trans_id=i))) for i in range(3)]

    def _read_all(self, data):
        fh, rd = reader_for(data)
        with fh:
            return rd, list(rd.records())

    def test_little_endian(self):
        rd, recs = self._read_all(pcap_bytes(self.frames, endian='<'))
        self.assertEqual(rd.linktype, 1)
        self.assertEqual([f for _, f in recs], self.frames)
        self.assertAlmostEqual(recs[0][0], 1700000000.25)
        self.assertFalse(rd.truncated)

    def test_big_endian(self):
        rd, recs = self._read_all(pcap_bytes(self.frames, endian='>'))
        self.assertEqual([f for _, f in recs], self.frames)
        self.assertAlmostEqual(recs[2][0], 1700000002.25)

    def test_nanosecond_magic(self):
        rd, recs = self._read_all(pcap_bytes(self.frames, nano=True))
        self.assertEqual(rd.ts_scale, 1e-9)
        self.assertAlmostEqual(recs[1][0], 1700000001.25)

    def test_truncated_record(self):
        data = pcap_bytes(self.frames)
        rd, recs = self._read_all(data[:-10])
        self.assertEqual(len(recs), 2)
        self.assertTrue(rd.truncated)

    def test_truncated_header(self):
        rd, recs = self._read_all(pcap_header()[:10])
        self.assertEqual(recs, [])
        self.assertTrue(rd.truncated)

    def test_linktypes(self):
        for linktype in (0, 1, 101, 12):
            rd, _ = self._read_all(pcap_bytes(self.frames, linktype=linktype))
            self.assertEqual(rd.linktype, linktype)

    def test_not_pcap(self):
        fh, rd = reader_for(b'\x0a\x0d\x0d\x0a' + b'\x00' * 40)
        with fh, self.assertRaises(PcapError):
            list(rd.records())

    def test_read_header_eof(self):
        fh, rd = reader_for(b'')
        with fh, self.assertRaises(PcapError):
            rd.read_header()

    @unittest.skipIf(os.name == 'nt', 'select() on pipes needs a POSIX system')
    def test_timeout_and_chunked_stream(self):
        r, w = os.pipe()
        rd = PcapStreamReader(r, timeout=0.1)
        os.write(w, pcap_header())
        it = rd.records()
        self.assertIsNone(next(it))
        record = pcap_record(1, 0, self.frames[0])

        def writer():
            for i in range(0, len(record), 7):
                os.write(w, record[i:i + 7])
                time.sleep(0.01)
            os.close(w)

        t = threading.Thread(target=writer)
        t.start()
        items = [x for x in it]
        t.join()
        os.close(r)
        self.assertEqual([x[1] for x in items if x is not None], [self.frames[0]])

    @unittest.skipIf(os.name == 'nt', 'select() on pipes needs a POSIX system')
    def test_read_header_timeout(self):
        r, w = os.pipe()
        try:
            with self.assertRaises(TimeoutError):
                PcapStreamReader(r).read_header(timeout=0.1)
        finally:
            os.close(r)
            os.close(w)


class TestSources(unittest.TestCase):
    def test_file_source(self):
        frames = [ethernet(ipv4_tcp(modbus(trans_id=i))) for i in range(3)]
        with tempfile.NamedTemporaryFile(suffix='.pcap', delete=False) as fh:
            fh.write(pcap_bytes(frames))
        try:
            src = PcapFileSource(fh.name)
            self.assertTrue(src.finite)
            src.open()
            items = list(src.frames())
            src.close()
            self.assertEqual([(lt, f) for _, lt, f in items], [(1, f) for f in frames])
            self.assertIn('end of', src.describe_exit())
        finally:
            os.unlink(fh.name)
        with self.assertRaises(SourceError):
            PcapFileSource(os.path.join(tempfile.gettempdir(), 'missing-aidetection.pcap')).open()

    def test_tcpdump_filter_argument(self):
        self.assertEqual(TcpdumpSource('em0').bpf, '')
        self.assertEqual(TcpdumpSource('em0', ' not arp ').bpf, 'not arp')
        self.assertFalse(TcpdumpSource('em0').finite)


if __name__ == '__main__':
    unittest.main()
