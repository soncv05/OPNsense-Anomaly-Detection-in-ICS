#!/usr/local/bin/python3

"""
    paged search over classified packets
    --session: session id, "all" for every session, empty for the latest session
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.settings import Settings
from lib.store import ResultStore


def to_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', default='')
    parser.add_argument('--label', default='')
    parser.add_argument('--anomaly', default='')
    parser.add_argument('--search', default='')
    parser.add_argument('--current', default='1')
    parser.add_argument('--rowcount', default='50')
    parser.add_argument('--sort', default='id')
    parser.add_argument('--order', default='desc')
    args = parser.parse_args()

    store = ResultStore(Settings.load().db_path, readonly=True)
    session = None if args.session == 'all' else to_int(args.session, store.latest_session_id())
    current = max(to_int(args.current, 1), 1)
    rowcount = to_int(args.rowcount, 50)
    limit = 5000 if rowcount < 0 else min(rowcount, 5000)
    result = store.search(
        {
            'session_id': session,
            'label_id': to_int(args.label),
            'anomaly': {'1': True, '0': False}.get(args.anomaly),
            'phrase': args.search,
        },
        offset=(current - 1) * limit,
        limit=limit,
        sort=args.sort,
        order=args.order,
    )
    result.update({'current': current, 'rowCount': len(result['rows']), 'session_id': session})
    print(json.dumps(result))
