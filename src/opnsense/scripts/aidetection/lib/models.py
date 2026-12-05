import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from .flows import FEATURE_SPEC, FeatureVectorizer
from .runtime import RuntimeFactory

MODEL_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
SCHEMA = 'aidetection-model/2'
TASKS = ('binary', 'multiclass')
APPROACHES = ('supervised', 'anomaly')
SCORE_KINDS = ('probability', 'decision', 'anomaly')
# bump when the deep checks change, so cached verdicts are recomputed
VALIDATOR_VERSION = 1
CACHE_NAME = '.validation-cache.json'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class ModelStatus(str, Enum):
    VALID = 'VALID'
    INVALID = 'INVALID'


@dataclass
class ModelManifest:
    id: str
    schema: str = ''
    name: str = ''
    version: str = ''
    format: str = ''
    file: str = ''
    task: str = ''
    approach: str = ''
    algorithm: str = ''
    features: dict = field(default_factory=dict)
    classes: list = field(default_factory=list)
    normal_class: int = 0
    score: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    sha256: str = ''
    metrics: dict = field(default_factory=dict)
    created: str = ''
    declared_id: str = None

    KEYS = ('schema', 'name', 'version', 'format', 'file', 'task', 'approach', 'algorithm', 'features', 'classes',
            'normal_class', 'score', 'training', 'sha256', 'metrics', 'created')

    @staticmethod
    def from_json(path):
        path = Path(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('manifest is not a JSON object')
        m = ModelManifest(id=path.stem, declared_id=data.get('id'))
        for key in ModelManifest.KEYS:
            if key in data:
                setattr(m, key, data[key])
        return m

    @property
    def model_file(self):
        return self.file if isinstance(self.file, str) and self.file else self.id + '.onnx'

    @property
    def feature_spec(self):
        return self.features.get('spec') if isinstance(self.features, dict) else None

    @property
    def feature_names(self):
        names = self.features.get('names') if isinstance(self.features, dict) else None
        return names if isinstance(names, list) else []

    @property
    def flow_interval(self):
        return self.features.get('interval') if isinstance(self.features, dict) else None

    @property
    def threshold(self):
        return self.score.get('threshold') if isinstance(self.score, dict) else None

    @property
    def score_kind(self):
        return self.score.get('kind') if isinstance(self.score, dict) else None

    def validate(self):
        """Static checks of the manifest; a list of human readable problems, empty when usable."""
        errors = []
        if self.declared_id is not None and self.declared_id != self.id:
            errors.append('manifest id %r does not match file name %r' % (self.declared_id, self.id))
        if not RuntimeFactory.supports(self.format):
            errors.append('unsupported format %r (supported: %s; re-export the model with ics-ai/src/export_onnx.py)'
                          % (self.format, ', '.join(RuntimeFactory.formats())))
            return errors
        if self.schema != SCHEMA:
            errors.append('unsupported manifest schema %r (expected %s)' % (self.schema, SCHEMA))
        f = self.model_file
        if os.path.basename(f) != f or not f.endswith('.onnx') or not MODEL_ID_RE.match(f):
            errors.append('file must be a plain *.onnx file name in the model directory')
        if self.task not in TASKS:
            errors.append('task must be one of %s' % ', '.join(TASKS))
        if self.approach not in APPROACHES:
            errors.append('approach must be one of %s' % ', '.join(APPROACHES))
        if self.feature_spec != FEATURE_SPEC:
            errors.append('features.spec %r is not supported (supported: %s)' % (self.feature_spec, FEATURE_SPEC))
        names = self.feature_names
        if not names or not all(isinstance(n, str) for n in names):
            errors.append('features.names must be a non-empty list of feature names')
        else:
            try:
                FeatureVectorizer(names)
            except ValueError as e:
                errors.append('features.names: %s' % e)
        iv = self.flow_interval
        if not (_is_num(iv) and 0 < iv <= 60):
            errors.append('features.interval must be a number of seconds in (0, 60]')
        classes_ok = isinstance(self.classes, list) and len(self.classes) >= 2 \
            and all(isinstance(c, str) and c for c in self.classes)
        if not classes_ok:
            errors.append('classes must be a list of at least 2 names')
        elif not (_is_int(self.normal_class) and 0 <= self.normal_class < len(self.classes)):
            errors.append('normal_class %r is not an index into classes' % (self.normal_class,))
        if self.score_kind not in SCORE_KINDS:
            errors.append('score.kind must be one of %s' % ', '.join(SCORE_KINDS))
        if not (isinstance(self.sha256, str) and re.fullmatch(r'[0-9a-fA-F]{64}', self.sha256)):
            errors.append('sha256 must be the hex SHA-256 of the model file')
        if not isinstance(self.metrics, dict):
            errors.append('metrics must be an object')
        return errors

    def validate_model(self, model_path):
        """Integrity and dry run of the ONNX file (expensive part, cached by ModelRegistry)."""
        try:
            runtime = RuntimeFactory.create(ModelInfo(self, Path(model_path)))
            x = np.zeros((2, len(self.feature_names)))
            labels, scores = runtime.predict(x)
        except Exception as e:
            return ['cannot run model: %s' % e]
        errors = []
        if labels.shape != (2,) or scores.shape != (2,):
            errors.append('model returns %s labels and %s scores for 2 flows' % (labels.shape, scores.shape))
        elif not ((labels >= 0) & (labels < len(self.classes))).all():
            errors.append('model returns label %d outside the %d classes' % (int(labels.max()), len(self.classes)))
        elif not np.isfinite(scores).all():
            errors.append('model returns non finite scores')
        return errors


@dataclass
class ModelInfo:
    manifest: ModelManifest
    model_path: Path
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
            'algorithm': m.algorithm,
            'format': m.format,
            'classes': m.classes if isinstance(m.classes, list) else [],
            'metrics': m.metrics if isinstance(m.metrics, dict) else {},
            'status': self.status.value,
            'errors': self.errors,
        }
        if details:
            record.update({
                'file': m.model_file,
                'feature_spec': m.feature_spec,
                'features': len(m.feature_names),
                'feature_names': m.feature_names,
                'flow_interval': m.flow_interval,
                'normal_class': m.normal_class,
                'score': m.score,
                'training': m.training,
                'sha256': m.sha256,
                'created': m.created,
                'size': self.model_path.stat().st_size if self.model_path.is_file() else None,
            })
        return record


class ModelRegistry:
    """Model directory: one <id>.json manifest per model next to the ONNX file it names."""

    def __init__(self, model_dir, cache=True):
        self.model_dir = Path(model_dir)
        self.cache_path = self.model_dir / CACHE_NAME if cache else None
        self._cache = None

    def _read_cache(self):
        if self._cache is None:
            self._cache = {}
            if self.cache_path is not None:
                try:
                    data = json.loads(self.cache_path.read_text())
                    if isinstance(data, dict) and data.get('version') == VALIDATOR_VERSION:
                        self._cache = data.get('models', {})
                except (OSError, ValueError):
                    pass
        return self._cache

    def _write_cache(self):
        if self.cache_path is None:
            return
        try:
            tmp = self.cache_path.with_name(self.cache_path.name + '.tmp')
            tmp.write_text(json.dumps({'version': VALIDATOR_VERSION, 'models': self._cache}))
            os.replace(tmp, self.cache_path)
        except OSError:
            pass    # read-only model directory: validate again next time

    def _load(self, manifest_path, deep=True):
        try:
            manifest = ModelManifest.from_json(manifest_path)
        except (ValueError, OSError) as e:
            return ModelInfo(ModelManifest(id=manifest_path.stem), manifest_path.with_suffix('.onnx'),
                             errors=['invalid manifest: %s' % e])
        model_path = self.model_dir / manifest.model_file
        errors = manifest.validate()
        if not errors:
            if not model_path.is_file():
                errors.append('model file %s not found' % manifest.model_file)
            else:
                digest = sha256_file(model_path)
                if digest != manifest.sha256.lower():
                    errors.append('sha256 mismatch: manifest %s, file %s' % (manifest.sha256, digest))
                elif deep:
                    cache = self._read_cache()
                    # the dry run depends on the manifest too (feature count, classes)
                    key = '%s:%s:%s' % (manifest.id, digest, hashlib.sha256(manifest_path.read_bytes()).hexdigest())
                    if key not in cache:
                        for stale in [k for k in cache if k.split(':', 1)[0] == manifest.id]:
                            del cache[stale]
                        cache[key] = manifest.validate_model(model_path)
                        self._write_cache()
                    errors += cache[key]
        status = ModelStatus.INVALID if errors else ModelStatus.VALID
        return ModelInfo(manifest, model_path, status, errors)

    def scan(self):
        if not self.model_dir.is_dir():
            return []
        return [self._load(p) for p in sorted(self.model_dir.glob('*.json')) if MODEL_ID_RE.match(p.stem)]

    def get(self, model_id):
        if not isinstance(model_id, str) or not MODEL_ID_RE.match(model_id):
            return None
        path = self.model_dir / ('%s.json' % model_id)
        return self._load(path) if path.is_file() else None
