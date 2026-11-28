"""YOLO detection pipeline for Milestone 2."""

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from config import (
    CONFIDENCE_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    MODEL_NAME,
)


@dataclass(frozen=True)
class Detection:
    """One detection returned by YOLO."""

    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectionOutput:
    """Structured output for one YOLO inference."""

    annotated_image_bgr: np.ndarray
    detections: list[Detection]
    count: int
    inference_ms: float


def load_model(model_name: str = MODEL_NAME) -> Any:
    """Load a pretrained Ultralytics nano model for CPU inference."""
    from ultralytics import YOLO

    return YOLO(model_name)


def predict_image(
    model: Any,
    image: Any,
    confidence: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    max_det: int = MAX_DETECTIONS,
    imgsz: int = IMAGE_SIZE,
) -> list[Any]:
    """Run one CPU prediction and return Ultralytics result objects."""
    return model.predict(
        source=image,
        imgsz=imgsz,
        conf=confidence,
        iou=iou,
        max_det=max_det,
        device=DEVICE,
        verbose=False,
    )


def load_model_timed(model_name: str = MODEL_NAME) -> tuple[Any, float]:
    """Load the model and return it with the separate loading time."""
    start = time.perf_counter()
    model = load_model(model_name)
    return model, (time.perf_counter() - start) * 1000


def detect_image(
    model: Any,
    image_bgr: np.ndarray,
    confidence: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    max_det: int = MAX_DETECTIONS,
    imgsz: int = IMAGE_SIZE,
) -> DetectionOutput:
    """Run CPU YOLO inference and return actual detections and visualization."""
    start = time.perf_counter()
    results = predict_image(
        model, image_bgr, confidence=confidence, iou=iou, max_det=max_det, imgsz=imgsz
    )
    inference_ms = (time.perf_counter() - start) * 1000
    result = results[0]

    detections: list[Detection] = []
    boxes = result.boxes
    if boxes is not None:
        names = result.names
        for box, score, class_id in zip(
            boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
        ):
            index = int(class_id)
            detections.append(
                Detection(
                    label=str(names[index]),
                    confidence=float(score),
                    box_xyxy=tuple(float(value) for value in box),
                )
            )

    annotated = result.plot()
    if annotated is None:
        annotated = image_bgr.copy()
    return DetectionOutput(
        annotated_image_bgr=annotated,
        detections=detections,
        count=len(detections),
        inference_ms=inference_ms,
    )


def detect_pair(
    model: Any,
    original_image_bgr: np.ndarray,
    enhanced_image_bgr: np.ndarray,
    confidence: float = CONFIDENCE_THRESHOLD,
    iou: float = IOU_THRESHOLD,
    max_det: int = MAX_DETECTIONS,
    imgsz: int = IMAGE_SIZE,
) -> tuple[DetectionOutput, DetectionOutput]:
    """Detect Original and Enhanced images with identical inference settings."""
    original_output = detect_image(
        model, original_image_bgr, confidence, iou, max_det, imgsz
    )
    enhanced_output = detect_image(
        model, enhanced_image_bgr, confidence, iou, max_det, imgsz
    )
    return original_output, enhanced_output

