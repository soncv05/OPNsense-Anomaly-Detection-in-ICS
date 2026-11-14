import os
import unittest

import numpy as np

from tests.helpers import FIXTURES
from lib.models import ModelRegistry, ModelStatus
from lib.runtime import NumpyCnnRuntime, RuntimeFactory


class TestNumpyCnnRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = np.load(os.path.join(FIXTURES, 'golden.npz'))
        cls.registry = ModelRegistry(FIXTURES)

    def check_model(self, model_id):
        info = self.registry.get(model_id)
        self.assertEqual(info.status, ModelStatus.VALID, info.errors)
        runtime = RuntimeFactory.create(info)
        self.assertIsInstance(runtime, NumpyCnnRuntime)
        expected = self.golden[model_id]
        got = runtime.logits(self.golden['x'])
        self.assertEqual(got.shape, expected.shape)
        np.testing.assert_allclose(got, expected, atol=1e-4)
        self.assertTrue((got.argmax(1) == expected.argmax(1)).all())
        probs = runtime.predict(self.golden['x'])
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_binary_golden(self):
        self.check_model('binary_2b_s9')

    def test_multiclass_golden(self):
        self.check_model('multiclass_2b_s3')

    def test_chunking_and_empty_batch(self):
        runtime = RuntimeFactory.create(self.registry.get('multiclass_2b_s3'))
        runtime.CHUNK = 7
        np.testing.assert_allclose(runtime.logits(self.golden['x'][:20]), self.golden['multiclass_2b_s3'][:20], atol=1e-4)
        self.assertEqual(runtime.logits(np.zeros((0, 30), np.uint8)).shape, (0, 9))

    def test_images_match_unpackbits(self):
        runtime = RuntimeFactory.create(self.registry.get('multiclass_2b_s3'))
        x = self.golden['x'][:5]
        img = runtime.to_images(x)
        self.assertEqual(img.shape, (5, 1, 16, 15))
        self.assertTrue((img.reshape(5, -1) == np.unpackbits(x, axis=1)).all())

    def test_rejects_bad_input(self):
        runtime = RuntimeFactory.create(self.registry.get('binary_2b_s9'))
        with self.assertRaises(ValueError):
            runtime.predict(np.zeros((2, 10), np.uint8))


if __name__ == '__main__':
    unittest.main()
