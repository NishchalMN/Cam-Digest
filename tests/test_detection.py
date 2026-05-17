"""Tests for detection data models and inference engine postprocessing."""

import pytest

from ni.inference.detection import COCO_CLASSES, Detection, DetectionResult

# ── Detection dataclass ────────────────────────────────────────────────


class TestDetection:
    def test_basic_properties(self):
        det = Detection(
            bbox=(10.0, 20.0, 110.0, 120.0),
            confidence=0.9,
            class_id=0,
            class_name="person",
        )
        assert det.width == 100.0
        assert det.height == 100.0
        assert det.area == 10000.0
        assert det.center == (60.0, 70.0)

    def test_frozen(self):
        det = Detection(bbox=(0, 0, 10, 10), confidence=0.5, class_id=0, class_name="person")
        with pytest.raises(AttributeError):
            det.confidence = 0.9  # frozen dataclass

    def test_zero_area(self):
        det = Detection(bbox=(5.0, 5.0, 5.0, 5.0), confidence=0.3, class_id=2, class_name="car")
        assert det.width == 0.0
        assert det.height == 0.0
        assert det.area == 0.0


# ── DetectionResult ────────────────────────────────────────────────────


class TestDetectionResult:
    def _make_result(self):
        dets = [
            Detection(bbox=(0, 0, 50, 50), confidence=0.9, class_id=0, class_name="person"),
            Detection(bbox=(100, 100, 200, 200), confidence=0.7, class_id=2, class_name="car"),
            Detection(bbox=(50, 50, 80, 80), confidence=0.4, class_id=0, class_name="person"),
        ]
        return DetectionResult(
            camera_id="cam1",
            frame_number=42,
            timestamp=1.0,
            detections=dets,
        )

    def test_count(self):
        result = self._make_result()
        assert result.count == 3

    def test_filter_by_class(self):
        result = self._make_result()
        persons = result.filter_by_class("person")
        assert len(persons) == 2
        assert all(d.class_name == "person" for d in persons)

        cars = result.filter_by_class("car")
        assert len(cars) == 1

        dogs = result.filter_by_class("dog")
        assert len(dogs) == 0

    def test_filter_by_confidence(self):
        result = self._make_result()
        high = result.filter_by_confidence(0.8)
        assert len(high) == 1
        assert high[0].confidence == 0.9

    def test_empty_result(self):
        result = DetectionResult(camera_id="cam1", frame_number=0, timestamp=0.0)
        assert result.count == 0
        assert result.filter_by_class("person") == []


# ── COCO classes ───────────────────────────────────────────────────────


def test_coco_classes_length():
    assert len(COCO_CLASSES) == 80


def test_coco_classes_person_is_zero():
    assert COCO_CLASSES[0] == "person"


def test_coco_classes_car_is_two():
    assert COCO_CLASSES[2] == "car"
