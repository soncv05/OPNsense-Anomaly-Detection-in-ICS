import collections
import os
import sqlite3
import time
from pathlib import Path

# version 2: one row per classified flow (icsflow/1); a version 1 database (Modbus packets) is kept aside
SCHEMA_VERSION = 2
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY,
  started_at REAL NOT NULL, ended_at REAL,
  model_id TEXT NOT NULL, model_version TEXT, model_sha256 TEXT,
  interface TEXT NOT NULL,
  state TEXT NOT NULL, error TEXT,
  packets INTEGER NOT NULL DEFAULT 0, flows INTEGER NOT NULL DEFAULT 0, anomalies INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS class_counts (
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  label_id INTEGER NOT NULL, label TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_id, label_id)
);
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY,
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  ts REAL NOT NULL, ts_end REAL NOT NULL,
  src TEXT NOT NULL, dst TEXT NOT NULL, protocol TEXT NOT NULL,
  src_ips TEXT, dst_ips TEXT, src_macs TEXT, dst_macs TEXT,
  packets INTEGER NOT NULL, bytes INTEGER NOT NULL,
  label_id INTEGER NOT NULL, label TEXT NOT NULL, score REAL NOT NULL,
  is_anomaly INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_session_ts ON detections(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_det_anomaly ON detections(session_id, is_anomaly, label_id);
"""
DETECTION_COLUMNS = ('id', 'session_id', 'ts', 'ts_end', 'src', 'dst', 'protocol', 'src_ips', 'dst_ips', 'src_macs',
                     'dst_macs', 'packets', 'bytes', 'label_id', 'label', 'score', 'is_anomaly')
SEARCH_COLUMNS = ('src', 'dst', 'src_ips', 'dst_ips', 'src_macs', 'dst_macs', 'protocol', 'label')


class ResultStore:
    def __init__(self, db_path, readonly=False):
        self.db_path = Path(db_path)
        self.readonly = readonly
        self.backup_path = None
        self._conn = None

    def connect(self):
        if self._conn is not None:
            return self._conn
        if self.readonly:
            if not self.db_path.is_file():
                return None
            conn = sqlite3.connect(str(self.db_path), timeout=10)
            if conn.execute('PRAGMA user_version').fetchone()[0] != SCHEMA_VERSION:
                conn.close()
                return None
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=10)
            version = conn.execute('PRAGMA user_version').fetchone()[0]
            if 0 < version < SCHEMA_VERSION:
                conn.close()
                self.backup_path = self._set_aside(version)
                conn = sqlite3.connect(str(self.db_path), timeout=10)
                version = 0
            conn.execute('PRAGMA journal_mode = WAL')
            conn.execute('PRAGMA synchronous = NORMAL')
            if version < SCHEMA_VERSION:
                conn.executescript(SCHEMA)
                conn.execute('PRAGMA user_version = %d' % SCHEMA_VERSION)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        self._conn = conn
        return conn

    def _set_aside(self, version):
        """Results of an older schema cannot be migrated (packets vs flows): rename the file, never drop it."""
        backup = self.db_path.with_name('%s.v%d-%d' % (self.db_path.name, version, int(time.time())))
        os.replace(self.db_path, backup)
        for suffix in ('-wal', '-shm'):
            side = self.db_path.with_name(self.db_path.name + suffix)
            if side.exists():
                os.replace(side, backup.with_name(backup.name + suffix))
        return backup

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # writer side (daemon)

    def begin_session(self, meta):
        conn = self.connect()
        now = time.time()
        with conn:
            conn.execute("UPDATE sessions SET state = 'ERROR', ended_at = ?, "
                         "error = COALESCE(error, 'daemon terminated unexpectedly') WHERE ended_at IS NULL", (now,))
            cur = conn.execute(
                'INSERT INTO sessions (started_at, model_id, model_version, model_sha256, interface, state) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (now, meta.get('model_id') or '', meta.get('model_version'), meta.get('model_sha256'),
                 meta.get('interface') or '', meta.get('state', 'STARTING'))
            )
        return cur.lastrowid

    def set_state(self, session_id, state):
        conn = self.connect()
        with conn:
            conn.execute('UPDATE sessions SET state = ? WHERE id = ?', (state, session_id))

    def add(self, session_id, detections, log_normal=False, packets=0):
        """Count every classified flow; store the anomalous ones (and normal ones with log_normal)."""
        conn = self.connect()
        rows, counts, anomalies = [], collections.Counter(), 0
        for d in detections:
            counts[(d.label_id, d.label)] += 1
            anomalies += int(d.is_anomaly)
            if d.is_anomaly or log_normal:
                f = d.record
                rows.append((session_id, f.start, f.end, f.src, f.dst, f.protocol, f.src_ips, f.dst_ips,
                             f.src_macs, f.dst_macs, f.packets, f.bytes, d.label_id, d.label, d.score,
                             int(d.is_anomaly)))
        with conn:
            conn.executemany(
                'INSERT INTO detections (session_id, ts, ts_end, src, dst, protocol, src_ips, dst_ips, src_macs, '
                'dst_macs, packets, bytes, label_id, label, score, is_anomaly) '
                'VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', rows
            )
            conn.executemany(
                'INSERT INTO class_counts (session_id, label_id, label, count) VALUES (?, ?, ?, ?) '
                'ON CONFLICT (session_id, label_id) DO UPDATE SET count = count + excluded.count',
                [(session_id, lid, label, n) for (lid, label), n in counts.items()]
            )
            conn.execute('UPDATE sessions SET packets = packets + ?, flows = flows + ?, anomalies = anomalies + ? '
                         'WHERE id = ?', (int(packets), len(detections), anomalies, session_id))
        return len(rows)

    def end_session(self, session_id, state, error=None):
        conn = self.connect()
        with conn:
            conn.execute('UPDATE sessions SET ended_at = ?, state = ?, error = ? WHERE id = ?',
                         (time.time(), state, error, session_id))

    def prune(self, retention):
        conn = self.connect()
        with conn:
            cur = conn.execute('DELETE FROM detections WHERE id <= '
                               '(SELECT id FROM detections ORDER BY id DESC LIMIT 1 OFFSET ?)', (int(retention),))
        return cur.rowcount

    # reader side (scripts)

    @staticmethod
    def _row(row):
        d = dict(row)
        if 'is_anomaly' in d:
            d['is_anomaly'] = bool(d['is_anomaly'])
        return d

    def search(self, filters=None, offset=0, limit=50, sort='id', order='desc'):
        conn = self.connect()
        if conn is None:
            return {'rows': [], 'total': 0}
        filters = filters or {}
        where, params = [], []
        if filters.get('session_id') is not None:
            where.append('session_id = ?')
            params.append(int(filters['session_id']))
        if filters.get('label_id') is not None:
            where.append('label_id = ?')
            params.append(int(filters['label_id']))
        if filters.get('anomaly') is not None:
            where.append('is_anomaly = ?')
            params.append(1 if filters['anomaly'] else 0)
        for word in str(filters.get('phrase') or '').split():
            # literal match: labels such as PORT_SCAN contain the LIKE wildcard "_"
            where.append('(' + ' OR '.join("%s LIKE ? ESCAPE '\\'" % c for c in SEARCH_COLUMNS) + ')')
            literal = word.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')
            params.extend(['%' + literal + '%'] * len(SEARCH_COLUMNS))
        clause = (' WHERE ' + ' AND '.join(where)) if where else ''
        sort = sort if sort in DETECTION_COLUMNS else 'id'
        order = 'ASC' if str(order).lower() == 'asc' else 'DESC'
        total = conn.execute('SELECT COUNT(*) FROM detections' + clause, params).fetchone()[0]
        sql = 'SELECT %s FROM detections%s ORDER BY %s %s, id %s' % (', '.join(DETECTION_COLUMNS), clause, sort, order, order)
        if limit is not None and int(limit) >= 0:
            sql += ' LIMIT %d OFFSET %d' % (int(limit), max(int(offset), 0))
        return {'rows': [self._row(r) for r in conn.execute(sql, params)], 'total': total}

    def latest_session_id(self):
        conn = self.connect()
        if conn is None:
            return None
        row = conn.execute('SELECT MAX(id) FROM sessions').fetchone()
        return row[0]

    def sessions(self, limit=200):
        conn = self.connect()
        if conn is None:
            return []
        return [dict(r) for r in conn.execute('SELECT * FROM sessions ORDER BY id DESC LIMIT ?', (int(limit),))]

    def stats(self, session_id=None, recent=5):
        conn = self.connect()
        empty = {'session': None, 'packets': 0, 'flows': 0, 'anomalies': 0, 'per_class': [], 'anomaly_classes': [],
                 'recent': []}
        if conn is None:
            return empty
        if session_id is None:
            session_id = self.latest_session_id()
        row = conn.execute('SELECT * FROM sessions WHERE id = ?', (session_id,)).fetchone() if session_id else None
        if row is None:
            return empty
        per_class = [dict(r) for r in conn.execute(
            'SELECT label_id, label, count FROM class_counts WHERE session_id = ? ORDER BY label_id', (session_id,))]
        anomaly_classes = [dict(r) for r in conn.execute(
            'SELECT DISTINCT label_id, label FROM detections WHERE session_id = ? AND is_anomaly = 1 ORDER BY label_id',
            (session_id,))]
        recent_rows = [self._row(r) for r in conn.execute(
            'SELECT %s FROM detections WHERE session_id = ? AND is_anomaly = 1 ORDER BY id DESC LIMIT ?'
            % ', '.join(DETECTION_COLUMNS), (session_id, int(recent)))]
        return {'session': dict(row), 'packets': row['packets'], 'flows': row['flows'], 'anomalies': row['anomalies'],
                'per_class': per_class, 'anomaly_classes': anomaly_classes, 'recent': recent_rows}

    def max_id(self):
        conn = self.connect()
        if conn is None:
            return 0
        return conn.execute('SELECT COALESCE(MAX(id), 0) FROM detections').fetchone()[0]

    def since(self, last_id, limit=500):
        conn = self.connect()
        if conn is None:
            return []
        return [self._row(r) for r in conn.execute(
            'SELECT %s FROM detections WHERE id > ? ORDER BY id ASC LIMIT ?' % ', '.join(DETECTION_COLUMNS),
            (int(last_id), int(limit)))]
