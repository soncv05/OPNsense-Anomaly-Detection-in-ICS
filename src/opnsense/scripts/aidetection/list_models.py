#!/usr/local/bin/python3

"""
    list models in the model directory
    no argument: {id: label} of VALID models (option list for general.model)
    "details":   every model including INVALID ones, with manifest details and errors
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.models import ModelRegistry, ModelStatus
from lib.settings import Settings

if __name__ == '__main__':
    details = len(sys.argv) > 1 and sys.argv[1] == 'details'
    models = ModelRegistry(Settings.load().model_dir).scan()
    if details:
        print(json.dumps([m.to_dict(details=True) for m in models]))
    else:
        result = {}
        for m in models:
            if m.status == ModelStatus.VALID:
                d = m.to_dict()
                result[d['id']] = '%s (%s)' % (d['name'], d['version']) if d['version'] else d['name']
        print(json.dumps(result))
