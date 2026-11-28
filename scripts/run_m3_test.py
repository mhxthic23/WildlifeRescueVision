"""Run and save one real M3 Original-versus-Enhanced comparison."""

import json
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIDENCE_THRESHOLD, MODEL_PATH
from src.detection import detect_image, load_model_timed
from src.enhancement import EnhancementConfig, enhance_image
from src.preprocessing import prepare_image


INPUT_PATH = PROJECT_ROOT / "datasets" / "images" / "rusa.jpg"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "detection"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prepared = prepare_image(INPUT_PATH)
    original_bgr = prepared.image_bgr.copy()
    enhancement_start = time.perf_counter()
    enhanced = enhance_image(original_bgr, EnhancementConfig())
    enhancement_ms = (time.perf_counter() - enhancement_start) * 1000

    model, model_load_ms = load_model_timed(str(MODEL_PATH))
    original_output = detect_image(model, original_bgr, CONFIDENCE_THRESHOLD)
    enhanced_output = detect_image(model, enhanced.image_bgr, CONFIDENCE_THRESHOLD)

    original_path = OUTPUT_DIR / "rusa_m3_original.jpg"
    enhanced_path = OUTPUT_DIR / "rusa_m3_enhanced.jpg"
    metadata_path = OUTPUT_DIR / "rusa_m3_comparison.json"
    cv2.imwrite(str(original_path), original_output.annotated_image_bgr)
    cv2.imwrite(str(enhanced_path), enhanced_output.annotated_image_bgr)

    def serialize(output):
        return {
            "count": output.count,
            "inference_ms": round(output.inference_ms, 3),
            "detections": [
                {
                    "label": item.label,
                    "confidence": round(item.confidence, 6),
                    "box_xyxy": [round(value, 2) for value in item.box_xyxy],
                }
                for item in output.detections
            ],
        }

    metadata = {
        "input": str(INPUT_PATH.relative_to(PROJECT_ROOT)),
        "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "device": "cpu",
        "imgsz": 640,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_load_ms": round(model_load_ms, 3),
        "enhancement_ms": round(enhancement_ms, 3),
        "enhancement": {
            "noise_estimate": round(enhanced.noise_estimate, 6),
            "bilateral_applied": enhanced.bilateral_applied,
            "clahe_applied": enhanced.clahe_applied,
            "gamma_applied": enhanced.gamma_applied,
        },
        "original": serialize(original_output),
        "enhanced": serialize(enhanced_output),
        "original_visualization": str(original_path.relative_to(PROJECT_ROOT)),
        "enhanced_visualization": str(enhanced_path.relative_to(PROJECT_ROOT)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

