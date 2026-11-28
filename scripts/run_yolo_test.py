"""Run the Milestone 1 YOLO smoke test on one real animal image."""

import json
import argparse
import sys
import time
from pathlib import Path

import cv2
from PIL import Image

# Allow direct execution from the project root: `python scripts/run_yolo_test.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIDENCE_THRESHOLD, DEVICE, IMAGE_SIZE, MODEL_PATH
from src.detection import load_model, predict_image


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "detection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input_path.resolve()
    output_stem = input_path.stem + "_yolo11n_cpu"
    output_image = OUTPUT_DIR / f"{output_stem}.jpg"
    output_json = OUTPUT_DIR / f"{output_stem}.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.imread(str(input_path))
    if image_bgr is None:
        raise RuntimeError(f"OpenCV tidak dapat membaca gambar: {input_path}")

    with Image.open(input_path) as image_pil:
        image_pil.verify()

    load_start = time.perf_counter()
    model = load_model(str(MODEL_PATH))
    model_load_ms = (time.perf_counter() - load_start) * 1000
    start = time.perf_counter()
    results = predict_image(model, image_bgr, confidence=CONFIDENCE_THRESHOLD)
    inference_ms = (time.perf_counter() - start) * 1000

    result = results[0]
    plotted_bgr = result.plot()
    if not cv2.imwrite(str(output_image), plotted_bgr):
        raise RuntimeError(f"Visualisasi tidak dapat disimpan: {output_image}")

    detections = []
    names = result.names
    if result.boxes is not None:
        for box, confidence, class_id in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
        ):
            class_index = int(class_id)
            detections.append(
                {
                    "label": names[class_index],
                    "confidence": round(float(confidence), 6),
                    "box_xyxy": [round(float(value), 2) for value in box],
                }
            )

    metadata = {
        "input": str(input_path.relative_to(PROJECT_ROOT)),
        "output_image": str(output_image.relative_to(PROJECT_ROOT)),
        "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "device": DEVICE,
        "imgsz": IMAGE_SIZE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "image_shape_bgr": list(image_bgr.shape),
        "model_load_ms": round(model_load_ms, 3),
        "inference_ms": round(inference_ms, 3),
        "detections": detections,
    }
    output_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

