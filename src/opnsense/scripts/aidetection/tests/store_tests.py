import os
import shutil
import sqlite3
import tempfile
import unittest

from lib.detector import Detection
from lib.flows import NUMERIC_FEATURES, FlowRecord
from lib.store import ResultStore

CLASSES = ['BENIGN', 'SYN_FLOOD', 'PORT_SCAN']


def flow(i, src='10.0.0.1', protocol='IPV4-TCP', packets=3):
    values = [0.0] * len(NUMERIC_FEATURES)
    values[NUMERIC_FEATURES.index('sPackets')] = packets
    values[NUMERIC_FEATURES.index('sBytesSum')] = 60 * packets
    return FlowRecord(src=src, dst='10.0.0.%d' % (100 + i), protocol=protocol, start=1000.0 + i, end=1000.01 + i,
                      src_macs='02:00:00:00:00:0a', dst_macs='02:00:00:00:00:0b', src_ips=src,
                      dst_ips='10.0.0.%d' % (100 + i), values=values)


def detection(i, label_id, src='10.0.0.1', score=0.9):
    return Detection(flow(i, src), label_id, CLASSES[label_id], score, label_id != 0)


def dst_index(rows):
    return [int(r['dst'].rsplit('.', 1)[1]) - 100 for r in rows]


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
        self.assertEqual(conn.execute('PRAGMA user_version').fetchone()[0], 2)
        self.assertEqual(conn.execute('PRAGMA journal_mode').fetchone()[0], 'wal')
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        self.assertTrue({'sessions', 'class_counts', 'detections'} <= tables)

    def test_v1_database_is_replaced(self):
        path = os.path.join(self.dir, 'old.db')
        conn = sqlite3.connect(path)
        conn.executescript('CREATE TABLE detections (id INTEGER PRIMARY KEY, raw_hex TEXT); PRAGMA user_version = 1;')
        conn.close()
        self.assertIsNone(ResultStore(path, readonly=True).connect(), 'readers ignore an old schema')
        writer = ResultStore(path)
        sid = writer.begin_session({'model_id': 'm', 'interface': 'em0'})
        writer.add(sid, [detection(0, 1)])
        self.assertEqual(writer.search({})['rows'][0]['label'], 'SYN_FLOOD')
        writer.close()
        backup = sqlite3.connect(str(writer.backup_path))
        self.assertEqual(backup.execute('PRAGMA user_version').fetchone()[0], 1, 'old results are kept aside')
        self.assertTrue(writer.backup_path.name.startswith('old.db.v1-'))
        backup.close()

    def test_add_counts_every_flow_but_stores_anomalies_only(self):
        dets = [detection(i, [0, 0, 1, 2, 0][i]) for i in range(5)]
        self.assertEqual(self.store.add(self.sid, dets, log_normal=False, packets=40), 2)
        self.store.add(self.sid, [detection(5, 1)], log_normal=False, packets=2)
        st = self.store.stats(self.sid)
        self.assertEqual((st['packets'], st['flows'], st['anomalies']), (42, 6, 3))
        self.assertEqual({c['label']: c['count'] for c in st['per_class']}, {'BENIGN': 3, 'SYN_FLOOD': 2, 'PORT_SCAN': 1})
        self.assertEqual(self.store.search({'session_id': self.sid})['total'], 3)
        self.assertEqual(st['anomaly_classes'], [{'label_id': 1, 'label': 'SYN_FLOOD'}, {'label_id': 2, 'label': 'PORT_SCAN'}])
        self.assertEqual(dst_index(st['recent']), [5, 3, 2])
        row = st['recent'][0]
        self.assertEqual((row['protocol'], row['packets'], row['bytes'], row['src_ips']), ('IPV4-TCP', 3, 180, '10.0.0.1'))
        self.assertAlmostEqual(row['ts_end'] - row['ts'], 0.01)

    def test_log_normal(self):
        self.store.add(self.sid, [detection(i, 0) for i in range(4)], log_normal=True)
        rows = self.store.search({'session_id': self.sid})['rows']
        self.assertEqual(len(rows), 4)
        self.assertFalse(rows[0]['is_anomaly'])

    def test_prune(self):
        self.store.add(self.sid, [detection(i, 1) for i in range(10)])
        self.assertEqual(self.store.prune(4), 6)
        self.assertEqual(dst_index(self.store.search({}, limit=None)['rows']), [9, 8, 7, 6])
        self.assertEqual(self.store.prune(100), 0)
        self.assertEqual(self.store.stats(self.sid)['flows'], 10)

    def test_search_paging_filter_sort(self):
        dets = [detection(i, 1 + i % 2, src='192.168.1.%d' % (i % 3), score=i / 20) for i in range(12)]
        self.store.add(self.sid, dets)
        page = self.store.search({'session_id': self.sid}, offset=5, limit=5)
        self.assertEqual(page['total'], 12)
        self.assertEqual(dst_index(page['rows']), [6, 5, 4, 3, 2])
        self.assertEqual(self.store.search({'label_id': 2})['total'], 6)
        self.assertEqual(self.store.search({'phrase': '192.168.1.2'})['total'], 4)
        self.assertEqual(self.store.search({'phrase': 'port_scan 192.168.1.1'})['total'], 2)
        self.assertEqual(self.store.search({'phrase': 'IPV4-TCP'})['total'], 12)
        asc = self.store.search({}, sort='score', order='asc', limit=3)['rows']
        self.assertEqual(dst_index(asc), [0, 1, 2])
        bad_sort = self.store.search({}, sort='score; DROP TABLE detections', limit=1)
        self.assertEqual(dst_index(bad_sort['rows']), [11])
        self.assertEqual(self.store.search({'session_id': self.sid + 1})['total'], 0)

    def test_since_and_max_id(self):
        self.store.add(self.sid, [detection(i, 1) for i in range(5)])
        last = self.store.max_id()
        self.assertEqual(self.store.since(last), [])
        self.store.add(self.sid, [detection(i, 2) for i in range(5, 8)])
        self.assertEqual(dst_index(self.store.since(last, limit=2)), [5, 6])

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
        self.assertEqual(ro.stats()['flows'], 0)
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
