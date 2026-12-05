#!/usr/local/bin/python3

import argparse
import logging
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import DEFAULT_CONFIG, DEFAULT_STATUS_PATH
from lib.models import ModelRegistry
from lib.pcap import TcpdumpSource
from lib.session import DetectionSession, SessionState
from lib.settings import Settings
from lib.status import StatusReporter
from lib.store import ResultStore


def main():
    parser = argparse.ArgumentParser(description='ICS network flow anomaly detection daemon')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    args = parser.parse_args()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format='%(levelname)s: %(message)s')

    try:
        settings = Settings.from_ini(args.config)
    except Exception as e:
        logging.error('cannot read %s: %s', args.config, e)
        StatusReporter(DEFAULT_STATUS_PATH).write(SessionState.ERROR.value, error='cannot read configuration: %s' % e)
        return 1

    session = DetectionSession(
        settings,
        ModelRegistry(settings.model_dir),
        TcpdumpSource(settings.interface, settings.capture_filter),
        ResultStore(settings.db_path),
        StatusReporter(settings.status_path),
    )
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: session.stop())
    state = session.run()
    return 0 if state == SessionState.STOPPED else 1


if __name__ == '__main__':
    sys.exit(main())
