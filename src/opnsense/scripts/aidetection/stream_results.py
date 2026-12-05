#!/usr/local/bin/python3

"""
    server-sent events: every interval emit the daemon status, per class counters
    and the detections written since the previous event
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.settings import Settings
from lib.status import read_status
from lib.store import ResultStore

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', default='2')
    args = parser.parse_args()
    try:
        interval = min(max(float(args.interval), 0.5), 60)
    except ValueError:
        interval = 2.0

    settings = Settings.load()
    store = ResultStore(settings.db_path, readonly=True)
    last_id = store.max_id()
    try:
        while True:
            status = read_status(settings.status_path)
            rows = store.since(last_id, 500)
            if rows:
                last_id = rows[-1]['id']
            stats = store.stats(status['session_id']) if status['session_id'] else store.stats()
            event = {'status': status, 'packets': stats['packets'], 'flows': stats['flows'], 'anomalies': stats['anomalies'],
                     'per_class': stats['per_class'], 'session_id': (stats['session'] or {}).get('id'), 'rows': rows}
            sys.stdout.write('event: message\ndata: %s\n\n' % json.dumps(event))
            sys.stdout.flush()
            time.sleep(interval)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
