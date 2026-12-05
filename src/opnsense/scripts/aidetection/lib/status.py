import json
import os
import time
from pathlib import Path

ACTIVE_STATES = ('STARTING', 'RUNNING', 'STOPPING')


class StatusReporter:
    def __init__(self, path):
        self.path = Path(path)

    def write(self, state, session=None, counters=None, error=None):
        session, counters = session or {}, counters or {}
        data = {
            'state': state,
            'pid': os.getpid(),
            'session_id': session.get('session_id'),
            'model_id': session.get('model_id'),
            'interface': session.get('interface'),
            'started_at': session.get('started_at'),
            'flow_interval': session.get('flow_interval'),
            'updated_at': time.time(),
            'packets': counters.get('packets', 0),
            'flows': counters.get('flows', 0),
            'anomalies': counters.get('anomalies', 0),
            'error': error,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + '.tmp')
        with open(tmp, 'w') as fh:
            json.dump(data, fh)
        os.replace(tmp, self.path)


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_status(path):
    """Status as written by the daemon; an active state whose process is gone is reported as ERROR."""
    default = {'state': 'STOPPED', 'pid': None, 'session_id': None, 'model_id': None, 'interface': None,
               'started_at': None, 'flow_interval': None, 'updated_at': None, 'packets': 0, 'flows': 0, 'anomalies': 0, 'error': None}
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return default
    if not isinstance(data, dict):
        return default
    data = {**default, **data}
    if data['state'] in ACTIVE_STATES and not pid_alive(data['pid']):
        data['state'] = 'ERROR'
        data['error'] = data['error'] or 'daemon terminated unexpectedly'
    return data
