import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import FIXTURES
from lib.models import CACHE_NAME, ModelManifest, ModelRegistry, ModelStatus
from lib.runtime import OnnxRuntime, RuntimeFactory

MODEL = 'tiny_rf'


def copy_model(dst, name):
    for ext in ('.json', '.onnx'):
        shutil.copy(os.path.join(FIXTURES, name + ext), dst / (name + ext))


class TestModelManifest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        copy_model(self.dir, MODEL)
        self.json = self.dir / (MODEL + '.json')
        self.data = json.loads(self.json.read_text())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def errors(self, **changes):
        self.json.write_text(json.dumps({**self.data, **changes}))
        return ModelRegistry(self.dir, cache=False).get(MODEL).errors

    def assertRejected(self, needle, **changes):
        errors = self.errors(**changes)
        self.assertTrue(any(needle in e for e in errors), '%r not in %r' % (needle, errors))

    def test_valid(self):
        self.assertEqual(self.errors(), [])

    def test_old_packet_models_are_rejected(self):
        self.assertRejected('unsupported format', format='sphbi-cnn-npz/1')

    def test_schema_task_approach(self):
        self.assertRejected('manifest schema', schema='aidetection-model/1')
        self.assertRejected('task must be', task='regression')
        self.assertRejected('approach must be', approach='magic')
        self.assertRejected('score.kind', score={'kind': 'vibes'})

    def test_features(self):
        self.assertRejected('features.spec', features={**self.data['features'], 'spec': 'cicflowmeter/1'})
        self.assertRejected('unknown icsflow/1 features', features={**self.data['features'],
                                                                    'names': self.data['features']['names'] + ['bogus']})
        self.assertRejected('features.interval', features={**self.data['features'], 'interval': 0})

    def test_feature_count_must_match_the_graph(self):
        names = self.data['features']['names']
        self.assertRejected('cannot run model', features={**self.data['features'], 'names': names[:-1]})

    def test_classes(self):
        self.assertRejected('normal_class', normal_class=99)
        self.assertRejected('classes must be', classes=['BENIGN'])
        self.assertRejected('outside the 2 classes', classes=['BENIGN', 'ATTACK'])

    def test_file_name(self):
        self.assertRejected('plain *.onnx', file='../etc/passwd.onnx')
        self.assertRejected('plain *.onnx', file='model.bin')

    def test_sha256(self):
        self.assertRejected('sha256 mismatch', sha256='0' * 64)
        self.assertRejected('sha256 must be', sha256='abc')

    def test_id_must_match_file(self):
        self.assertRejected('does not match file name', id='other')

    def test_missing_model_file(self):
        (self.dir / (MODEL + '.onnx')).unlink()
        self.assertRejected('not found')

    def test_corrupt_model_file(self):
        onnx = self.dir / (MODEL + '.onnx')
        onnx.write_bytes(b'\x0a\xff' + onnx.read_bytes()[2:])
        import hashlib
        self.assertRejected('cannot run model', sha256=hashlib.sha256(onnx.read_bytes()).hexdigest())

    def test_properties(self):
        m = ModelManifest.from_json(self.json)
        self.assertEqual(m.model_file, 'tiny_rf.onnx')
        self.assertEqual(m.feature_spec, 'icsflow/1')
        self.assertEqual(len(m.feature_names), 54)
        self.assertEqual(m.flow_interval, 0.05)
        self.assertEqual(m.score_kind, 'probability')


class TestModelRegistry(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name in ('tiny_rf', 'tiny_svm', 'tiny_autoencoder'):
            copy_model(self.dir, name)
        (self.dir / 'broken.json').write_text('{not json')
        (self.dir / 'old_cnn.json').write_text(json.dumps({'format': 'sphbi-cnn-npz/1'}))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_scan(self):
        models = {m.manifest.id: m for m in ModelRegistry(self.dir).scan()}
        self.assertEqual(sorted(models), ['broken', 'old_cnn', 'tiny_autoencoder', 'tiny_rf', 'tiny_svm'])
        for name in ('tiny_rf', 'tiny_svm', 'tiny_autoencoder'):
            self.assertEqual(models[name].status, ModelStatus.VALID, models[name].errors)
        self.assertTrue(models['broken'].errors[0].startswith('invalid manifest'))
        self.assertIn('unsupported format', models['old_cnn'].errors[0])
        details = models['tiny_rf'].to_dict(details=True)
        self.assertEqual(len(details['classes']), 21)
        self.assertEqual((details['features'], details['feature_spec'], details['status']), (54, 'icsflow/1', 'VALID'))
        self.assertGreater(details['size'], 0)

    def test_get(self):
        reg = ModelRegistry(self.dir)
        self.assertEqual(reg.get('tiny_svm').status, ModelStatus.VALID)
        self.assertIsNone(reg.get('missing'))
        self.assertIsNone(reg.get('../etc/passwd'))
        self.assertIsNone(reg.get(''))

    def test_validation_cache(self):
        ModelRegistry(self.dir).scan()
        cache = json.loads((self.dir / CACHE_NAME).read_text())
        self.assertEqual(len(cache['models']), 3)
        self.assertTrue(all(v == [] for v in cache['models'].values()))
        # a cached verdict is reused, keyed by the model and manifest digests
        key = next(k for k in cache['models'] if k.startswith('tiny_rf:'))
        cache['models'][key] = ['cached verdict']
        (self.dir / CACHE_NAME).write_text(json.dumps(cache))
        self.assertEqual(ModelRegistry(self.dir).get('tiny_rf').errors, ['cached verdict'])
        manifest = self.dir / 'tiny_rf.json'
        manifest.write_text(manifest.read_text().replace('"version": "test"', '"version": "test2"'))
        self.assertEqual(ModelRegistry(self.dir).get('tiny_rf').errors, [], 'manifest change invalidates the cache')

    def test_modified_model_becomes_invalid(self):
        onnx = self.dir / 'tiny_svm.onnx'
        onnx.write_bytes(onnx.read_bytes() + b'\x00')
        info = ModelRegistry(self.dir).get('tiny_svm')
        self.assertEqual(info.status, ModelStatus.INVALID)
        self.assertIn('sha256 mismatch', info.errors[0])

    def test_runtime(self):
        info = ModelRegistry(self.dir).get('tiny_rf')
        rt = RuntimeFactory.create(info)
        self.assertIsInstance(rt, OnnxRuntime)
        golden = np.load(os.path.join(FIXTURES, 'golden.npz'))
        rt.CHUNK = 7
        labels, scores = rt.predict(golden['x'])
        np.testing.assert_array_equal(labels, golden['tiny_rf_label'])
        self.assertEqual(rt.predict(np.zeros((0, 54)))[0].shape, (0,))
        with self.assertRaises(ValueError):
            rt.predict(np.zeros((2, 10)))


if __name__ == '__main__':
    unittest.main()
