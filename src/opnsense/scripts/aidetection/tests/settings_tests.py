import shutil
import tempfile
import unittest
from pathlib import Path

from lib.settings import Settings


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def load(self, flow_interval_ms):
        path = self.dir / 'aidetection.conf'
        path.write_text('[general]\nmodel_id = m\nflow_interval_ms = %s\nretention = 5000\n' % flow_interval_ms)
        return Settings.from_ini(path)

    def test_flow_interval_in_ms(self):
        self.assertEqual(self.load('50').flow_interval, 0.05)
        self.assertEqual(self.load('500').flow_interval, 0.5)
        self.assertEqual(self.load('60000').flow_interval, 60.0)

    def test_empty_or_invalid_flow_interval_uses_the_model(self):
        for value in ('', '0', '-5', '60001', 'abc', 'nan'):
            s = self.load(value)
            self.assertIsNone(s.flow_interval, value)
            self.assertEqual((s.model_id, s.retention), ('m', 5000), 'other settings are kept')

    def test_missing_key(self):
        path = self.dir / 'aidetection.conf'
        path.write_text('[general]\nmodel_id = m\n')
        self.assertIsNone(Settings.from_ini(path).flow_interval)


if __name__ == '__main__':
    unittest.main()
