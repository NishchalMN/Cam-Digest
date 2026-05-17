"""Tests for inference postprocessing behavior."""

import numpy as np

from ni.inference.engine import InferenceEngine


def _make_engine(conf_threshold=0.25, allowed_classes=None):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.conf_threshold = conf_threshold
    engine.iou_threshold = 0.45
    engine.allowed_classes = allowed_classes
    return engine


def test_postprocess_filters_allowed_classes():
    engine = _make_engine(allowed_classes={"person"})
    raw = np.zeros((84, 2), dtype=np.float32)

    # anchor 0: person
    raw[:4, 0] = [50, 50, 20, 20]
    raw[4 + 0, 0] = 0.9

    # anchor 1: tv
    raw[:4, 1] = [100, 100, 20, 20]
    raw[4 + 62, 1] = 0.95

    detections = engine._postprocess(raw, ratio=1.0, pad=(0, 0))

    assert len(detections) == 1
    assert detections[0].class_name == "person"


def test_postprocess_allows_all_classes_when_filter_is_none():
    engine = _make_engine(allowed_classes=None)
    raw = np.zeros((84, 1), dtype=np.float32)
    raw[:4, 0] = [100, 100, 20, 20]
    raw[4 + 62, 0] = 0.95

    detections = engine._postprocess(raw, ratio=1.0, pad=(0, 0))

    assert len(detections) == 1
    assert detections[0].class_name == "tv"
