from dataclasses import dataclass

from .flows import FeatureVectorizer, FlowRecord


@dataclass
class Detection:
    record: FlowRecord
    label_id: int
    label: str
    score: float
    is_anomaly: bool


class Detector:
    def __init__(self, runtime, manifest):
        self.runtime = runtime
        self.manifest = manifest
        self.vectorizer = FeatureVectorizer(manifest.feature_names)

    def classify(self, flows):
        if not flows:
            return []
        labels, scores = self.runtime.predict(self.vectorizer.matrix(flows))
        classes, normal = self.manifest.classes, self.manifest.normal_class
        return [
            Detection(flow, int(i), classes[i], float(s), int(i) != normal)
            for flow, i, s in zip(flows, labels, scores)
        ]
