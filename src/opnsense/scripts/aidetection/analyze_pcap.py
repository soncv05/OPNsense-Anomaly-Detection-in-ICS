#!/usr/local/bin/python3

"""
    offline analysis of a capture file with the same pipeline as the daemon
    (flow meter -> model -> result store), e.g. for forensics or to check a model before enabling it

    analyze_pcap.py --model icsnad_rf_multiclass capture.pcap [--flow-window MS] [--db results.db] [--all] [--rows N]
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.models import ModelRegistry
from lib.pcap import PcapFileSource
from lib.session import DetectionSession, SessionState
from lib.settings import Settings
from lib.status import StatusReporter
from lib.store import ResultStore


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument('pcap')
    parser.add_argument('--model', default=None, help='model id (default: the configured model)')
    parser.add_argument('--model-dir', default=None)
    parser.add_argument('--flow-window', type=float, default=None,
                        help='flow window in ms (default: the configured one, else the window of the model)')
    parser.add_argument('--db', default=None, help='keep the results in this SQLite file')
    parser.add_argument('--all', action='store_true', help='store normal flows too')
    parser.add_argument('--rows', type=int, default=20, help='anomalous flows to print (-1: all)')
    args = parser.parse_args()

    base = Settings.load()
    if args.flow_window is not None and not 0 < args.flow_window <= 60000:
        parser.error('--flow-window must be in (0, 60000] ms')
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            model_id=args.model or base.model_id, interface=os.path.basename(args.pcap), log_normal=args.all,
            flow_interval=args.flow_window / 1000 if args.flow_window is not None else base.flow_interval,
            retention=10 ** 9, model_dir=Path(args.model_dir) if args.model_dir else base.model_dir,
            db_path=Path(args.db) if args.db else Path(tmp) / 'results.db', status_path=Path(tmp) / 'status.json')
        store = ResultStore(settings.db_path)
        session = DetectionSession(settings, ModelRegistry(settings.model_dir), PcapFileSource(args.pcap), store,
                                   StatusReporter(settings.status_path), batch_size=1024)
        t0 = time.perf_counter()
        session.run()
        elapsed = time.perf_counter() - t0
        stats = store.stats(session.session_id)
        rows = store.search({'session_id': session.session_id, 'anomaly': True}, limit=None if args.rows < 0 else args.rows,
                            sort='id', order='asc')['rows'] if stats['session'] else []
        store.close()
    print(json.dumps({
        'pcap': args.pcap, 'model': settings.model_id, 'state': session.state.value, 'error': session.error,
        'flow_window_ms': round(session.meter.interval * 1000, 3) if session.meter is not None else None,
        'packets': stats['packets'], 'flows': stats['flows'], 'anomalies': stats['anomalies'],
        'seconds': round(elapsed, 3), 'packets_per_second': round(stats['packets'] / elapsed) if elapsed else None,
        'per_class': {c['label']: c['count'] for c in stats['per_class']},
        'anomalous_flows': rows,
    }, indent=1))
    return 0 if session.state == SessionState.STOPPED else 1


if __name__ == '__main__':
    sys.exit(main())
