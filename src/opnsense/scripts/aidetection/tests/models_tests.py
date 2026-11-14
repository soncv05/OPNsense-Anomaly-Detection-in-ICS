import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import FIXTURES
from lib.models import ModelManifest, ModelRegistry, ModelStatus

MODEL = 'binary_2b_s9'


class TestModelManifest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for ext in ('.json', '.npz'):
            shutil.copy(os.path.join(FIXTURES, MODEL + ext), self.dir / (MODEL + ext))
        self.json = self.dir / (MODEL + '.json')
        self.npz = self.dir / (MODEL + '.npz')
        self.data = json.loads(self.json.read_text())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def errors(self, **changes):
        self.json.write_text(json.dumps({**self.data, **changes}))
        return ModelManifest.from_json(self.json).validate(self.npz)

    def assertRejected(self, needle, **changes):
        errors = self.errors(**changes)
        self.assertTrue(any(needle in e for e in errors), '%r not in %r' % (needle, errors))

    def test_valid(self):
        self.assertEqual(self.errors(), [])

    def test_format_unsupported(self):
        self.assertRejected('unsupported format', format='onnx/1')

    def test_bits_vs_shape(self):
        self.assertRejected('needs', shape=[16, 16])
        self.assertRejected('byte_range must be', byte_range=[0, 31])
        self.assertRejected('shape must be', shape=[16])

    def test_normal_class(self):
        self.assertRejected('normal_class', normal_class=5)
        self.assertRejected('classes must be', classes=['Normal'])

    def test_weight_key_missing(self):
        layers = [dict(l) for l in self.data['layers']]
        layers[0]['weight'] = 'features.9.weight'
        self.assertRejected("tensor 'features.9.weight' not found", layers=layers)

    def test_sha256_mismatch(self):
        self.assertRejected('sha256 mismatch', sha256='0' * 64)

    def test_output_count(self):
        self.assertRejected('outputs for 3 classes', classes=['Normal', 'Attack', 'Other'])

    def test_unsupported_op(self):
        layers = self.data['layers'] + [{'op': 'dropout'}]
        self.assertRejected('unsupported op', layers=layers)

    def test_id_must_match_file(self):
        self.assertRejected('does not match file name', id='other')

    def test_missing_weights(self):
        self.npz.unlink()
        self.assertTrue(any('not found' in e for e in self.errors()))


class TestModelRegistry(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name in ('binary_2b_s9', 'multiclass_2b_s3'):
            for ext in ('.json', '.npz'):
                shutil.copy(os.path.join(FIXTURES, name + ext), self.dir / (name + ext))
        (self.dir / 'broken.json').write_text('{not json')
        (self.dir / 'orphan.json').write_text(json.dumps({'format': 'sphbi-cnn-npz/1'}))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_scan(self):
        models = {m.manifest.id: m for m in ModelRegistry(self.dir).scan()}
        self.assertEqual(sorted(models), ['binary_2b_s9', 'broken', 'multiclass_2b_s3', 'orphan'])
        self.assertEqual(models['binary_2b_s9'].status, ModelStatus.VALID)
        self.assertEqual(models['multiclass_2b_s3'].status, ModelStatus.VALID)
        self.assertEqual(models['broken'].status, ModelStatus.INVALID)
        self.assertTrue(models['broken'].errors[0].startswith('invalid manifest'))
        self.assertEqual(models['orphan'].status, ModelStatus.INVALID)
        details = models['multiclass_2b_s3'].to_dict(details=True)
        self.assertEqual(len(details['classes']), 9)
        self.assertEqual(details['status'], 'VALID')

    def test_get(self):
        reg = ModelRegistry(self.dir)
        self.assertEqual(reg.get('binary_2b_s9').status, ModelStatus.VALID)
        self.assertIsNone(reg.get('missing'))
        self.assertIsNone(reg.get('../etc/passwd'))
        self.assertIsNone(reg.get(''))

    def test_modified_weights_become_invalid(self):
        npz = self.dir / 'binary_2b_s9.npz'
        with np.load(npz) as z:
            arrays = {k: z[k] * 2 for k in z.files}
        np.savez(npz, **arrays)
        info = ModelRegistry(self.dir).get('binary_2b_s9')
        self.assertEqual(info.status, ModelStatus.INVALID)
        self.assertNotEqual(hashlib.sha256(npz.read_bytes()).hexdigest(), info.manifest.sha256)


if __name__ == '__main__':
    unittest.main()
