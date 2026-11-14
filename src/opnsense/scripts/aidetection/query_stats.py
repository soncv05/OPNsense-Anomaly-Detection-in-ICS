#!/usr/local/bin/python3

"""
    aggregated counters for one session (default: latest) merged with the live daemon status,
    or the list of sessions with --sessions
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.settings import Settings
from lib.status import read_status
from lib.store import ResultStore

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='')
    parser.add_argument('--sessions', action='store_true')
    args = parser.parse_args()

    settings = Settings.load()
    store = ResultStore(settings.db_path, readonly=True)
    if args.sessions:
        print(json.dumps({'rows': store.sessions()}))
    else:
        session = int(args.session) if args.session.isdigit() else None
        result = store.stats(session)
        result['status'] = read_status(settings.status_path)
        print(json.dumps(result))
