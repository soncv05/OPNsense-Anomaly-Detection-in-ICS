from dataclasses import dataclass

import numpy as np

from .features import PacketRecord


@dataclass
class Detection:
    record: PacketRecord
    label_id: int
    label: str
    score: float
    is_anomaly: bool


class Detector:
    def __init__(self, runtime, manifest):
        self.runtime = runtime
        self.manifest = manifest

    def classify(self, records):
        if not records:
            return []
        x = np.frombuffer(b''.join(r.bytes30 for r in records), dtype=np.uint8).reshape(-1, 30)
        probs = self.runtime.predict(x)
        ids = probs.argmax(axis=1)
        scores = probs[np.arange(len(ids)), ids]
        classes, normal = self.manifest.classes, self.manifest.normal_class
        return [
            Detection(rec, int(i), classes[i], float(s), int(i) != normal)
            for rec, i, s in zip(records, ids, scores)
        ]
