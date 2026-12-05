import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import ethernet, ipv4_icmp, ipv4_tcp
from lib.models import ModelInfo, ModelManifest, ModelStatus
from lib.pcap import PacketSource, SourceError
from lib.session import TRANSITIONS, DetectionSession, InvalidTransition, SessionState
from lib.settings import Settings
from lib.status import StatusReporter
from lib.store import ResultStore

FEATURES = {'spec': 'icsflow/1', 'interval': 0.05, 'names': ['sPackets', 'proto_IPV4-ICMP']}


class FakeRuntime:
    """Class 1 (attack) for ICMP flows."""

    def predict(self, x):
        return x[:, 1].astype(np.int64), np.full(len(x), 0.9)


class FakeFactory:
    @staticmethod
    def create(info):
        return FakeRuntime()


class FakeRegistry:
    def __init__(self, info=None):
        self.info = info

    def get(self, model_id):
        return self.info


class FakeSource(PacketSource):
    """Items: frame tuples, None (idle tick) or callables run in-line (actions/assertions)."""

    def __init__(self, items, open_error=None):
        self.items = items
        self.open_error = open_error
        self.closed = False

    def open(self):
        if self.open_error:
            raise SourceError(self.open_error)

    def frames(self):
        for item in self.items:
            if callable(item):
                item()
                continue
            if self.closed:
                return
            yield item

    def close(self):
        self.closed = True

    def describe_exit(self):
        return 'tcpdump exited with code 1: killed'


class Clock:
    """Wall clock in the same domain as the capture timestamps of frame()."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def frame(kind='tcp', i=0, linktype=1):
    """One flow per call: distinct source address, 100 ms apart (more than the 50 ms flow window)."""
    src = '10.0.1.%d' % i
    ip = ipv4_icmp(src=src) if kind == 'icmp' else ipv4_tcp(b'x', src=src)
    return 1000.0 + 0.1 * i, linktype, ethernet(ip)


class TestTransitions(unittest.TestCase):
    def test_valid_and_forbidden_edges(self):
        self.assertEqual(len(TRANSITIONS), 8)
        for a, b in itertools.product(SessionState, SessionState):
            s = DetectionSession.__new__(DetectionSession)
            s.state = a
            s._report = lambda: None
            if (a, b) in TRANSITIONS:
                s.transition(b)
                self.assertEqual(s.state, b)
            else:
                with self.assertRaises(InvalidTransition, msg='%s -> %s' % (a, b)):
                    s.transition(b)


class TestDetectionSession(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.settings = Settings(model_id='m', interface='em1', log_normal=False, retention=1000,
                                 model_dir=self.dir, db_path=self.dir / 'r.db', status_path=self.dir / 'status.json')
        manifest = ModelManifest(id='m', version='1', format='onnx', classes=['BENIGN', 'ICMP_FLOOD'], normal_class=0,
                                 features=FEATURES, sha256='x')
        self.info = ModelInfo(manifest, self.dir / 'm.onnx', ModelStatus.VALID, [])
        self.store = ResultStore(self.settings.db_path)
        self.clock = Clock()

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.dir)

    def session(self, items, info='default', open_error=None, batch_size=256):
        return DetectionSession(
            self.settings, FakeRegistry(self.info if info == 'default' else info), FakeSource(items, open_error),
            self.store, StatusReporter(self.settings.status_path), batch_size=batch_size, batch_timeout=1.0,
            runtime_factory=FakeFactory, clock=self.clock)

    def status(self):
        return json.loads(self.settings.status_path.read_text())

    def last_session(self):
        return self.store.sessions()[0]

    def test_missing_model(self):
        s = self.session([], info=None)
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertEqual(self.status()['state'], 'ERROR')
        self.assertIn('not found', self.status()['error'])
        self.assertEqual(self.last_session()['state'], 'ERROR')

    def test_invalid_model(self):
        bad = ModelInfo(self.info.manifest, self.info.model_path, ModelStatus.INVALID, ['sha256 mismatch'])
        s = self.session([], info=bad)
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('sha256 mismatch', self.status()['error'])

    def test_interface_missing(self):
        s = self.session([], open_error="interface 'em9' does not exist")
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('em9', self.status()['error'])

    def test_source_closes_unexpectedly(self):
        s = self.session([frame('tcp', 0), frame('icmp', 1)])
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('tcpdump exited', self.status()['error'])
        stats = self.store.stats()
        self.assertEqual((stats['packets'], stats['flows'], stats['anomalies']), (2, 2, 1),
                         'open flows are classified before ERROR')
        self.assertEqual(self.last_session()['state'], 'ERROR')

    def test_stop_classifies_open_flows(self):
        holder = {}
        items = [frame('tcp', 0), frame('icmp', 1), frame('tcp', 2), lambda: holder['s'].stop(), frame('tcp', 3)]
        s = holder['s'] = self.session(items)
        self.assertEqual(s.run(), SessionState.STOPPED)
        self.assertEqual(self.status()['state'], 'STOPPED')
        self.assertIsNone(self.status()['error'])
        stats = self.store.stats()
        self.assertEqual((stats['packets'], stats['flows'], stats['anomalies']), (3, 3, 1))
        rows = self.store.search({})['rows']
        self.assertEqual([(r['src'], r['protocol'], r['label']) for r in rows], [('10.0.0.2', 'IPV4-ICMP', 'ICMP_FLOOD')])
        self.assertEqual(rows[0]['dst_ips'], '10.0.1.1')
        self.assertEqual(self.last_session()['state'], 'STOPPED')
        self.assertIsNotNone(self.last_session()['ended_at'])

    def test_idle_ticks_expire_flows_and_flush(self):
        holder, seen = {}, {}

        def tick():
            self.clock.t += 0.6

        def check():
            seen.update(flows=holder['s'].flows, db=self.store.stats()['flows'], state=self.status()['state'],
                        packets=self.status()['packets'])

        items = [frame('icmp', 0), tick, None, tick, None, tick, None, check, lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items)
        self.assertEqual(s.run(), SessionState.STOPPED)
        self.assertEqual(seen, {'flows': 1, 'db': 1, 'state': 'RUNNING', 'packets': 1})

    def test_full_batch_flush(self):
        holder, seen = {}, {}
        items = [frame('tcp', i) for i in range(5)] + [lambda: seen.update(n=holder['s'].flows), lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items, batch_size=2)
        s.run()
        self.assertEqual(seen['n'], 4, 'each frame closes the previous flow, batches of 2')
        self.assertEqual(s.flows, 5)

    def test_frames_of_one_flow(self):
        holder = {}
        t, _, f = frame('icmp', 0)
        items = [(t, 1, f), (t + 0.01, 1, f), (t + 0.02, 1, f), lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items)
        s.run()
        self.assertEqual((s.packets, s.flows), (3, 1))
        self.assertEqual(self.store.search({})['rows'][0]['packets'], 3)

    def test_flow_window_of_model_or_settings(self):
        t, _, f = frame('icmp', 0)
        items = lambda: [(t, 1, f), (t + 0.08, 1, f), (t + 0.16, 1, f), lambda: holder['s'].stop()]
        holder = {}
        s = holder['s'] = self.session(items())
        s.run()
        self.assertEqual((s.flows, self.status()['flow_interval']), (3, 0.05), '50 ms window of the model')
        self.settings.flow_interval = 0.2
        s = holder['s'] = self.session(items())
        s.run()
        self.assertEqual((s.flows, self.status()['flow_interval']), (1, 0.2), 'configured 200 ms window')

    def test_non_ethernet_capture_is_an_error(self):
        s = self.session([frame('tcp', 0, linktype=0)])
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('link type 0', self.status()['error'])

    def test_stop_during_start(self):
        holder = {}
        s = holder['s'] = self.session([frame('tcp', 0)])
        orig_open = s.source.open
        s.source.open = lambda: (orig_open(), holder['s'].stop())
        self.assertEqual(s.run(), SessionState.STOPPED)

    def test_restart_after_error(self):
        s = self.session([], info=None)
        s.run()
        self.assertEqual(s.state, SessionState.ERROR)
        s.registry = FakeRegistry(self.info)
        s.source = FakeSource([lambda: s.stop()])
        self.assertEqual(s.run(), SessionState.STOPPED)


if __name__ == '__main__':
    unittest.main()
