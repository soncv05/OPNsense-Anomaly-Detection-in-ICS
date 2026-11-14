#!/usr/local/bin/python3

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.settings import Settings
from lib.status import read_status

if __name__ == '__main__':
    print(json.dumps(read_status(Settings.load().status_path)))
