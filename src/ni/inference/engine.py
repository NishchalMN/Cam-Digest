"""
ONNX Runtime inference engine with automatic hardware backend detection.

At startup, probes available Execution Providers and selects the best one:
  TensorRT EP  → NVIDIA GPU (best perf, needs pre-built engine)
  CUDA EP      → NVIDIA GPU (good perf, JIT compiled)
  OpenVINO EP  → Intel CPU/iGPU
  CoreML EP    → Apple Silicon
  CPU EP       → Universal fallback

The consumer just calls engine.detect(frames) — backend selection is transparent.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort

from ni.inference.detection import COCO_CLASSES, Detection, DetectionResult

logger = logging.getLogger(__name__)

ProviderSpec = str | tuple[str, dict[str, str]]

# Provider priority: try these in order, use the first one available.
# CoreML uses MLProgram because modern Apple Silicon support is better than
# the older NeuralNetwork format, especially for models with dynamic shapes.
_PROVIDER_PRIORITY = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "OpenVINOExecutionProvider",
    (
        "CoreMLExecutionProvider",
        {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "ALL",
            "RequireStaticInputShapes": "0",
        },
    ),
    "CPUExecutionProvider",
]


class InferenceEngine:
    """
    Runs YOLOv8 detection on frames using ONNX Runtime.

    Handles all preprocessing (resize, normalize, NCHW layout) and
    postprocessing (transpose, NMS, coordinate scaling) internally.
    Consumers receive clean Detection objects.
    """

    def __init__(
        self,
        model_path: str = "models/export/yolov8n.onnx",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        providers: list[ProviderSpec] | None = None,
        allowed_classes: set[str] | list[str] | tuple[str, ...] | None = None,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.allowed_classes = set(allowed_classes) if allowed_classes is not None else None

        selected = providers or self._select_providers()
        logger.info(f"Loading ONNX model: {model_path}")
        logger.info(f"Requested providers: {selected}")
        if self.allowed_classes:
            logger.info(f"Allowed classes: {sorted(self.allowed_classes)}")

        self.session = self._create_session(model_path, selected)

        active = self.session.get_providers()
        logger.info(f"Active providers: {active}")
        self._provider = active[0] if active else "unknown"

        self.input_name = self.session.get_inputs()[0].name
        self._warmup()

    def _select_providers(self) -> list[ProviderSpec]:
        """Select the best available execution provider."""
        available = set(ort.get_available_providers())
        selected = []
        for provider in _PROVIDER_PRIORITY:
            provider_name = provider[0] if isinstance(provider, tuple) else provider
            if provider_name in available:
                selected.append(provider)

        if not selected:
            selected = ["CPUExecutionProvider"]

        return selected

    def _create_session(
        self, model_path: str, providers: list[ProviderSpec]
    ) -> ort.InferenceSession:
        """
        Create an ONNX Runtime session with provider fallback.

        Provider availability only means the runtime knows about a backend. A
        specific model can still fail to compile on that backend, so startup
        must try the next provider instead of crashing.
        """
        errors: list[str] = []
        for start_idx in range(len(providers)):
            candidate = providers[start_idx:]
            try:
                return ort.InferenceSession(model_path, providers=candidate)
            except Exception as exc:
                errors.append(f"{candidate}: {exc}")
                logger.warning(
                    "Failed to initialize ONNX Runtime providers %s; trying fallback",
                    candidate,
                )

        raise RuntimeError(
            "Could not initialize ONNX Runtime session with any provider:\n" + "\n".join(errors)
        )

    def _warmup(self) -> None:
        """Run one dummy inference to trigger JIT compilation / graph optimization."""
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        logger.info(f"Engine warmed up on {self._provider}")

    @property
    def provider(self) -> str:
        return self._provider

    def detect(
        self,
        frames: list[np.ndarray],
        camera_ids: list[str] | None = None,
        frame_numbers: list[int] | None = None,
        timestamps: list[float] | None = None,
        captured_ats: list[datetime] | None = None,
    ) -> list[DetectionResult]:
        """
        Run detection on a batch of frames.

        Args:
            frames: list of BGR uint8 images (any size — resized internally)
            camera_ids: optional camera ID per frame
            frame_numbers: optional frame numbers
            timestamps: optional timestamps

        Returns:
            list of DetectionResult, one per input frame
        """
        if not frames:
            return []

        n = len(frames)
        camera_ids = camera_ids or ["unknown"] * n
        frame_numbers = frame_numbers or list(range(n))
        timestamps = timestamps or [time.monotonic()] * n
        captured_ats = captured_ats or [datetime.utcnow()] * n

        # Preprocess: resize + normalize + NCHW + batch
        batch, ratios, pads = self._preprocess(frames)

        # Run inference
        outputs = self.session.run(None, {self.input_name: batch})
        raw = outputs[0]  # shape: [batch, 84, 8400]

        # Postprocess: NMS + coordinate scaling
        results = []
        for i in range(n):
            detections = self._postprocess(raw[i], ratios[i], pads[i])
            results.append(
                DetectionResult(
                    camera_id=camera_ids[i],
                    frame_number=frame_numbers[i],
                    timestamp=timestamps[i],
                    captured_at=captured_ats[i],
                    detections=detections,
                    frame_data=frames[i],
                )
            )

        return results

    def detect_single(
        self,
        frame: np.ndarray,
        camera_id: str = "unknown",
        frame_number: int = 0,
        timestamp: float = 0.0,
        captured_at: datetime | None = None,
    ) -> DetectionResult:
        """Convenience: detect on a single frame."""
        results = self.detect(
            [frame],
            [camera_id],
            [frame_number],
            [timestamp],
            [captured_at or datetime.utcnow()],
        )
        return results[0]

    def _preprocess(
        self, frames: list[np.ndarray]
    ) -> tuple[np.ndarray, list[float], list[tuple[int, int]]]:
        """
        Preprocess frames for YOLOv8:
          1. Letterbox resize to (input_size × input_size) preserving aspect ratio
          2. BGR → RGB
          3. Normalize to [0, 1]
          4. HWC → CHW → NCHW batch

        Returns (batch_tensor, ratios, pads) — ratios and pads are needed to
        map detections back to original image coordinates.
        """
        batch = []
        ratios = []
        pads = []

        for frame in frames:
            img, ratio, pad = self._letterbox(frame)
            # BGR → RGB, normalize, HWC → CHW
            img = img[:, :, ::-1].astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC → CHW
            batch.append(img)
            ratios.append(ratio)
            pads.append(pad)

        return np.stack(batch), ratios, pads

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """
        Resize image with padding to maintain aspect ratio.

        Why letterbox instead of simple resize:
        - Simple resize distorts objects (tall person becomes short and wide)
        - Letterbox adds gray bars, objects keep their real proportions
        - YOLOv8 was trained with letterbox preprocessing
        """
        h, w = img.shape[:2]
        target = self.input_size

        ratio = min(target / h, target / w)
        new_w, new_h = int(w * ratio), int(h * ratio)

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to make it exactly target × target
        pad_w = target - new_w
        pad_h = target - new_h
        top = pad_h // 2
        left = pad_w // 2

        padded = np.full((target, target, 3), 114, dtype=np.uint8)  # gray padding
        padded[top : top + new_h, left : left + new_w] = resized

        return padded, ratio, (left, top)

    def _postprocess(self, raw: np.ndarray, ratio: float, pad: tuple[int, int]) -> list[Detection]:
        """
        Postprocess raw YOLOv8 output for one image:
          1. Transpose [84, 8400] → [8400, 84]
          2. Extract boxes (cx,cy,w,h) and class scores
          3. Filter by confidence threshold
          4. Convert cx,cy,w,h → x1,y1,x2,y2
          5. Apply NMS (IoU-based suppression)
          6. Scale coordinates back to original image size
        """
        # raw shape: [84, 8400] → [8400, 84]
        preds = raw.T

        # Split: first 4 cols are bbox (cx, cy, w, h), rest are class scores
        boxes_cxcywh = preds[:, :4]
        scores = preds[:, 4:]

        # Best class per box
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(class_ids)), class_ids]

        # Filter by confidence
        mask = confidences > self.conf_threshold
        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_cxcywh) == 0:
            return []

        if self.allowed_classes is not None:
            class_names = np.array(
                [
                    COCO_CLASSES[int(cid)] if int(cid) < len(COCO_CLASSES) else f"class_{int(cid)}"
                    for cid in class_ids
                ]
            )
            class_mask = np.isin(class_names, list(self.allowed_classes))
            boxes_cxcywh = boxes_cxcywh[class_mask]
            confidences = confidences[class_mask]
            class_ids = class_ids[class_mask]

        if len(boxes_cxcywh) == 0:
            return []

        # Convert cx,cy,w,h → x1,y1,x2,y2
        boxes_xyxy = np.zeros_like(boxes_cxcywh)
        boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2  # y2

        # NMS — per-class to avoid suppressing different object types
        keep = self._nms(boxes_xyxy, confidences, class_ids)
        boxes_xyxy = boxes_xyxy[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]

        # Scale coordinates back to original image size
        # Undo padding, then undo resize ratio
        pad_x, pad_y = pad
        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_x) / ratio
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_y) / ratio

        # Build Detection objects
        detections = []
        for i in range(len(boxes_xyxy)):
            cid = int(class_ids[i])
            detections.append(
                Detection(
                    bbox=tuple(boxes_xyxy[i].tolist()),
                    confidence=float(confidences[i]),
                    class_id=cid,
                    class_name=COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}",
                )
            )

        return detections

    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
    ) -> list[int]:
        """
        Non-Maximum Suppression — per class.

        For each class, sort by confidence descending, greedily keep the highest
        scoring box and remove all boxes that overlap with it above iou_threshold.
        """
        keep = []
        unique_classes = np.unique(class_ids)

        for cls in unique_classes:
            cls_mask = class_ids == cls
            cls_boxes = boxes[cls_mask]
            cls_scores = scores[cls_mask]
            cls_indices = np.where(cls_mask)[0]

            order = cls_scores.argsort()[::-1]
            cls_boxes = cls_boxes[order]
            cls_indices = cls_indices[order]

            while len(cls_boxes) > 0:
                keep.append(cls_indices[0])

                if len(cls_boxes) == 1:
                    break

                ious = self._compute_iou(cls_boxes[0], cls_boxes[1:])
                remaining = ious < self.iou_threshold
                cls_boxes = cls_boxes[1:][remaining]
                cls_indices = cls_indices[1:][remaining]

        return keep

    @staticmethod
    def _compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Compute IoU between one box and an array of boxes."""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_box = (box[2] - box[0]) * (box[3] - box[1])
        area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area_box + area_boxes - intersection

        return intersection / np.maximum(union, 1e-6)
