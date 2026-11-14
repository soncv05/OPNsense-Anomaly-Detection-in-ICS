import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from .runtime import RuntimeFactory

MODEL_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


class ModelStatus(str, Enum):
    VALID = 'VALID'
    INVALID = 'INVALID'


@dataclass
class ModelManifest:
    id: str
    name: str = ''
    version: str = ''
    format: str = ''
    task: str = ''
    approach: str = ''
    byte_range: list = field(default_factory=lambda: [0, 30])
    shape: list = field(default_factory=lambda: [16, 15])
    classes: list = field(default_factory=list)
    normal_class: int = 0
    layers: list = field(default_factory=list)
    sha256: str = ''
    metrics: dict = field(default_factory=dict)
    created: str = ''
    declared_id: str = None

    @staticmethod
    def from_json(path):
        path = Path(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('manifest is not a JSON object')
        m = ModelManifest(id=path.stem, declared_id=data.get('id'))
        for key in ('name', 'version', 'format', 'task', 'approach', 'byte_range', 'shape', 'classes',
                    'normal_class', 'layers', 'sha256', 'metrics', 'created'):
            if key in data:
                setattr(m, key, data[key])
        return m

    def validate(self, weights_path=None):
        """Return a list of human readable problems, empty when the model is usable."""
        errors = []
        if self.declared_id is not None and self.declared_id != self.id:
            errors.append('manifest id %r does not match file name %r' % (self.declared_id, self.id))
        if not RuntimeFactory.supports(self.format):
            errors.append('unsupported format %r (supported: %s)' % (self.format, ', '.join(RuntimeFactory.formats())))

        br, shape = self.byte_range, self.shape
        br_ok = isinstance(br, list) and len(br) == 2 and all(_is_int(v) for v in br) and 0 <= br[0] < br[1] <= 30
        shape_ok = isinstance(shape, list) and len(shape) == 2 and all(_is_int(v) and v > 0 for v in shape)
        if not br_ok:
            errors.append('byte_range must be [start, end] with 0 <= start < end <= 30')
        if not shape_ok:
            errors.append('shape must be [height, width] with positive integers')
        if br_ok and shape_ok and (br[1] - br[0]) * 8 != shape[0] * shape[1]:
            errors.append('byte_range covers %d bits but shape %dx%d needs %d'
                          % ((br[1] - br[0]) * 8, shape[0], shape[1], shape[0] * shape[1]))

        classes_ok = isinstance(self.classes, list) and len(self.classes) >= 2 \
            and all(isinstance(c, str) and c for c in self.classes)
        if not classes_ok:
            errors.append('classes must be a list of at least 2 names')
        elif not (_is_int(self.normal_class) and 0 <= self.normal_class < len(self.classes)):
            errors.append('normal_class %r is not an index into classes' % (self.normal_class,))

        layers_ok = isinstance(self.layers, list) and len(self.layers) > 0 and all(isinstance(l, dict) for l in self.layers)
        if not layers_ok:
            errors.append('layers must be a non-empty list of objects')

        if weights_path is None:
            return errors
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            errors.append('weights file %s not found' % weights_path.name)
            return errors
        digest = sha256_file(weights_path)
        if not isinstance(self.sha256, str) or digest != self.sha256.lower():
            errors.append('sha256 mismatch: manifest %s, file %s' % (self.sha256, digest))
            return errors
        try:
            with np.load(weights_path, allow_pickle=False) as npz:
                keys = set(npz.files)
        except Exception as e:
            errors.append('cannot read weights: %s' % e)
            return errors
        if layers_ok:
            for i, layer in enumerate(self.layers):
                for k in ('weight', 'bias'):
                    if layer.get(k) and layer[k] not in keys:
                        errors.append('layer %d: tensor %r not found in weights' % (i, layer[k]))

        if not errors:
            try:
                runtime = RuntimeFactory.create(ModelInfo(self, weights_path))
                out = runtime.predict(np.zeros((1, 30), dtype=np.uint8))
                if out.shape != (1, len(self.classes)):
                    errors.append('network produces %d outputs for %d classes' % (out.shape[1], len(self.classes)))
            except Exception as e:
                errors.append('dry run failed: %s' % e)
        return errors


@dataclass
class ModelInfo:
    manifest: ModelManifest
    weights_path: Path
    status: ModelStatus = ModelStatus.INVALID
    errors: list = field(default_factory=list)

    def to_dict(self, details=False):
        m = self.manifest
        record = {
            'id': m.id,
            'name': m.name if isinstance(m.name, str) and m.name else m.id,
            'version': m.version,
            'task': m.task,
            'approach': m.approach,
            'format': m.format,
            'classes': m.classes if isinstance(m.classes, list) else [],
            'status': self.status.value,
            'errors': self.errors,
        }
        if details:
            record.update({
                'byte_range': m.byte_range,
                'shape': m.shape,
                'normal_class': m.normal_class,
                'layers': m.layers,
                'sha256': m.sha256,
                'metrics': m.metrics,
                'created': m.created,
                'size': self.weights_path.stat().st_size if self.weights_path.is_file() else None,
            })
        return record


class ModelRegistry:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)

    def _load(self, manifest_path):
        weights_path = manifest_path.with_suffix('.npz')
        try:
            manifest = ModelManifest.from_json(manifest_path)
        except (ValueError, OSError) as e:
            return ModelInfo(ModelManifest(id=manifest_path.stem), weights_path, errors=['invalid manifest: %s' % e])
        errors = manifest.validate(weights_path)
        status = ModelStatus.INVALID if errors else ModelStatus.VALID
        return ModelInfo(manifest, weights_path, status, errors)

    def scan(self):
        if not self.model_dir.is_dir():
            return []
        return [self._load(p) for p in sorted(self.model_dir.glob('*.json')) if MODEL_ID_RE.match(p.stem)]

    def get(self, model_id):
        if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id):
            return None
        path = self.model_dir / ('%s.json' % model_id)
        return self._load(path) if path.is_file() else None
