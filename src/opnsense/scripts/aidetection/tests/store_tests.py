import os
import shutil
import tempfile
import unittest

from lib.detector import Detection
from lib.features import PacketRecord
from lib.store import ResultStore

CLASSES = ['Normal', 'Brute force', 'Recon']


def detection(i, label_id, src='10.0.0.1', score=0.9):
    rec = PacketRecord(ts=1000.0 + i, src_ip=src, src_port=40000 + i, dst_ip='10.0.0.2', dst_port=502,
                       trans_id=i, unit_id=1, func_code=3, bytes30=bytes([i % 256]) * 30)
    return Detection(rec, label_id, CLASSES[label_id], score, label_id != 0)


class TestResultStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'results.db')
        self.store = ResultStore(self.path)
        self.sid = self.store.begin_session({'model_id': 'm1', 'model_version': '1.0', 'interface': 'em1'})

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.dir)

    def test_schema(self):
        conn = self.store.connect()
        self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 1)
        self.assertEqual(conn.execute('PRAGMA journal_mode').fetchone()[0], 'wal')
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertTrue({'sessions', 'class_counts', 'detections'} <= tables)

    def test_add_counts_every_packet_but_stores_anomalies_only(self):
        dets = [detection(i, [0, 0, 1, 2, 0][i]) for i in range(5)]
        self.assertEqual(self.store.add(self.sid, dets, log_normal=False), 2)
        self.store.add(self.sid, [detection(5, 1)], log_normal=False)
        st = self.store.stats(self.sid)
        self.assertEqual((st['packets'], st['anomalies']), (6, 3))
        self.assertEqual({c['label']: c['count'] for c in st['per_class']}, {'Normal': 3, 'Brute force': 2, 'Recon': 1})
        self.assertEqual(self.store.search({'session_id': self.sid})['total'], 3)
        self.assertEqual(st['anomaly_classes'], [{'label_id': 1, 'label': 'Brute force'}, {'label_id': 2, 'label': 'Recon'}])
        self.assertEqual(len(st['recent']), 3)
        self.assertEqual(st['recent'][0]['trans_id'], 5)

    def test_log_normal(self):
        self.store.add(self.sid, [detection(i, 0) for i in range(4)], log_normal=True)
        rows = self.store.search({'session_id': self.sid})['rows']
        self.assertEqual(len(rows), 4)
        self.assertFalse(rows[0]['is_anomaly'])
        self.assertEqual(rows[0]['raw_hex'], '03' * 30)

    def test_prune(self):
        self.store.add(self.sid, [detection(i, 1) for i in range(10)])
        self.assertEqual(self.store.prune(4), 6)
        rows = self.store.search({}, limit=None)['rows']
        self.assertEqual([r['trans_id'] for r in rows], [9, 8, 7, 6])
        self.assertEqual(self.store.prune(100), 0)
        self.assertEqual(self.store.stats(self.sid)['packets'], 10)

    def test_search_paging_filter_sort(self):
        dets = [detection(i, 1 + i % 2, src='192.168.1.%d' % (i % 3), score=i / 20) for i in range(12)]
        self.store.add(self.sid, dets)
        page = self.store.search({'session_id': self.sid}, offset=5, limit=5)
        self.assertEqual(page['total'], 12)
        self.assertEqual([r['trans_id'] for r in page['rows']], [6, 5, 4, 3, 2])
        self.assertEqual(self.store.search({'label_id': 2})['total'], 6)
        self.assertEqual(self.store.search({'phrase': '192.168.1.2'})['total'], 4)
        self.assertEqual(self.store.search({'phrase': 'recon 192.168.1.1'})['total'], 2)
        asc = self.store.search({}, sort='score', order='asc', limit=3)['rows']
        self.assertEqual([r['trans_id'] for r in asc], [0, 1, 2])
        bad_sort = self.store.search({}, sort='score; DROP TABLE detections', limit=1)
        self.assertEqual(bad_sort['rows'][0]['trans_id'], 11)
        self.assertEqual(self.store.search({'session_id': self.sid + 1})['total'], 0)

    def test_since_and_max_id(self):
        self.store.add(self.sid, [detection(i, 1) for i in range(5)])
        last = self.store.max_id()
        self.assertEqual(self.store.since(last), [])
        self.store.add(self.sid, [detection(i, 2) for i in range(5, 8)])
        rows = self.store.since(last, limit=2)
        self.assertEqual([r['trans_id'] for r in rows], [5, 6])

    def test_sessions_lifecycle(self):
        self.store.end_session(self.sid, 'STOPPED')
        sid2 = self.store.begin_session({'model_id': 'm2', 'interface': 'em1'})
        sid3 = self.store.begin_session({'model_id': 'm2', 'interface': 'em1'})
        sessions = {s['id']: s for s in self.store.sessions()}
        self.assertEqual(sessions[self.sid]['state'], 'STOPPED')
        self.assertEqual(sessions[sid2]['state'], 'ERROR')
        self.assertIn('unexpectedly', sessions[sid2]['error'])
        self.assertEqual(sessions[sid3]['state'], 'STARTING')
        self.assertEqual(self.store.latest_session_id(), sid3)
        self.assertEqual(self.store.stats()['session']['id'], sid3)

    def test_readonly_missing_db(self):
        ro = ResultStore(os.path.join(self.dir, 'missing.db'), readonly=True)
        self.assertEqual(ro.search({}), {'rows': [], 'total': 0})
        self.assertEqual(ro.stats()['packets'], 0)
        self.assertEqual(ro.since(0), [])
        self.assertEqual(ro.sessions(), [])
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'missing.db')))

    def test_readonly_sees_writer(self):
        ro = ResultStore(self.path, readonly=True)
        self.store.add(self.sid, [detection(1, 1)])
        self.assertEqual(ro.search({})['total'], 1)
        self.store.add(self.sid, [detection(2, 1)])
        self.assertEqual(ro.search({})['total'], 2)
        ro.close()


if __name__ == '__main__':
    unittest.main()
