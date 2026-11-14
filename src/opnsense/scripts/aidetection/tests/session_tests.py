import itertools
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import ethernet, ipv4_tcp, modbus
from lib.models import ModelInfo, ModelManifest, ModelStatus
from lib.pcap import PacketSource, SourceError
from lib.session import TRANSITIONS, DetectionSession, InvalidTransition, SessionState
from lib.settings import Settings
from lib.status import StatusReporter
from lib.store import ResultStore

ATTACK_FC = 0x2b


class FakeRuntime:
    """Class 1 (attack) when the function code byte equals ATTACK_FC."""

    def predict(self, x):
        attack = (x[:, 25] == ATTACK_FC).astype(np.float32)
        return np.stack([1 - attack * 0.9 - 0.05, attack * 0.9 + 0.05], axis=1)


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


def frame(fc=3, i=0):
    return 1000.0 + i, 1, ethernet(ipv4_tcp(modbus(trans_id=i, func_code=fc)))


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
        self.settings = Settings(model_id='m', interface='em1', port=502, log_normal=False, retention=1000,
                                 model_dir=self.dir, db_path=self.dir / 'r.db', status_path=self.dir / 'status.json')
        manifest = ModelManifest(id='m', version='1', classes=['Normal', 'Attack'], normal_class=0, sha256='x')
        self.info = ModelInfo(manifest, self.dir / 'm.npz', ModelStatus.VALID, [])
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
        bad = ModelInfo(self.info.manifest, self.info.weights_path, ModelStatus.INVALID, ['sha256 mismatch'])
        s = self.session([], info=bad)
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('sha256 mismatch', self.status()['error'])

    def test_interface_missing(self):
        s = self.session([], open_error="interface 'em9' does not exist")
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('em9', self.status()['error'])

    def test_source_closes_unexpectedly(self):
        s = self.session([frame(3, 0), frame(ATTACK_FC, 1)])
        self.assertEqual(s.run(), SessionState.ERROR)
        self.assertIn('tcpdump exited', self.status()['error'])
        self.assertEqual(self.store.stats()['packets'], 2, 'partial batch written before ERROR')
        self.assertEqual(self.last_session()['state'], 'ERROR')

    def test_stop_writes_partial_batch(self):
        holder = {}
        items = [frame(3, 0), frame(ATTACK_FC, 1), frame(3, 2),
                 lambda: holder['s'].stop(), frame(3, 3)]
        s = holder['s'] = self.session(items)
        self.assertEqual(s.run(), SessionState.STOPPED)
        self.assertEqual(self.status()['state'], 'STOPPED')
        self.assertIsNone(self.status()['error'])
        stats = self.store.stats()
        self.assertEqual((stats['packets'], stats['anomalies']), (3, 1))
        self.assertEqual(self.store.search({})['total'], 1, 'only anomalies stored when log_normal is off')
        self.assertEqual(self.last_session()['state'], 'STOPPED')
        self.assertIsNotNone(self.last_session()['ended_at'])

    def test_idle_timeout_flushes_partial_batch(self):
        holder, seen = {}, {}

        def tick():
            self.clock.t += 0.6

        def check():
            seen['packets'] = holder['s'].packets
            seen['db'] = self.store.stats()['packets']
            seen['state'] = self.status()['state']

        items = [frame(ATTACK_FC, 0), tick, None, tick, None, check, lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items)
        self.assertEqual(s.run(), SessionState.STOPPED)
        self.assertEqual(seen, {'packets': 1, 'db': 1, 'state': 'RUNNING'})

    def test_full_batch_flush(self):
        holder, seen = {}, {}
        items = [frame(3, i) for i in range(5)] + [lambda: seen.update(n=holder['s'].packets), lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items, batch_size=2)
        s.run()
        self.assertEqual(seen['n'], 4)
        self.assertEqual(s.packets, 5)

    def test_non_modbus_frames_ignored(self):
        holder = {}
        items = [(0.0, 1, ethernet(ipv4_tcp(b''))), (0.0, 1, ethernet(ipv4_tcp(modbus(), dport=80))),
                 frame(3, 0), lambda: holder['s'].stop()]
        s = holder['s'] = self.session(items)
        s.run()
        self.assertEqual(s.packets, 1)

    def test_stop_during_start(self):
        holder = {}
        s = holder['s'] = self.session([frame(3, 0)])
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
