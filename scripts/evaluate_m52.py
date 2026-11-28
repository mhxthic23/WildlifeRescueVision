"""M5.2 Comparative Evaluation: Original vs Enhanced on YOLO11n wildlife model.

Membandingkan performa deteksi `models/best.pt` pada gambar test Original vs
Enhanced (pipeline M3 default) menggunakan konfigurasi `model.val()` identik.

Contoh penggunaan:
  # Smoke test lokal (maksimal 3 gambar, CPU):
  python scripts/evaluate_m52.py --smoke-test

  # Full evaluation di Google Colab GPU (1.142 gambar):
  python scripts/evaluate_m52.py --device 0 --batch 16
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    WILDLIFE_MODEL_PATH,
)
from src.enhancement import EnhancementConfig, enhance_image  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
SOURCE_DATA_YAML = PROCESSED_DIR / "data.yaml"
SOURCE_TEST_IMAGES = PROCESSED_DIR / "test" / "images"
SOURCE_TEST_LABELS = PROCESSED_DIR / "test" / "labels"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M5.2 Comparative Evaluation: Original vs Enhanced (YOLO11n)."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Jalankan pengujian cepat maksimal 3 gambar di direktori outputs/m52/smoke_test.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=3,
        help="Jumlah maksimal gambar pada mode --smoke-test (maksimal 3, default: 3).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=WILDLIFE_MODEL_PATH,
        help="Path ke checkpoint model YOLO (default: models/best.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEVICE,
        help="Device inference, mis. 'cpu' atau '0' untuk GPU Colab (default: cpu).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size untuk model.val() (default: 16).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold (default: {CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMAGE_SIZE,
        help=f"Ukuran gambar evaluasi (default: {IMAGE_SIZE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Direktori output evaluasi (default: outputs/m52/full atau outputs/m52/smoke_test).",
    )
    return parser.parse_args()


def load_class_names(yaml_path: Path) -> list[str]:
    """Baca daftar nama kelas dari data.yaml tanpa bergantung pada PyYAML."""
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            raw_names = stripped.split("names:", 1)[1].strip()
            names = json.loads(raw_names)
            if not isinstance(names, list) or not names:
                raise ValueError(f"Format names tidak valid di {yaml_path}")
            return [str(name) for name in names]
    raise ValueError(f"Field 'names:' tidak ditemukan di {yaml_path}")


def collect_and_validate_test_pairs(
    images_dir: Path,
    labels_dir: Path,
    num_classes: int,
) -> list[tuple[Path, Path]]:
    """Validasi pasangan gambar-label test dan rentang class ID."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Direktori gambar test tidak ditemukan: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Direktori label test tidak ditemukan: {labels_dir}")

    images = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = sorted(p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")

    image_map = {p.stem: p for p in images}
    label_map = {p.stem: p for p in labels}

    missing_labels = sorted(set(image_map) - set(label_map))
    orphan_labels = sorted(set(label_map) - set(image_map))
    if missing_labels:
        raise ValueError(f"Ditemukan {len(missing_labels)} gambar tanpa label: {missing_labels[:3]}")
    if orphan_labels:
        raise ValueError(f"Ditemukan {len(orphan_labels)} label tanpa gambar: {orphan_labels[:3]}")

    pairs: list[tuple[Path, Path]] = []
    for stem in sorted(image_map):
        img_path = image_map[stem]
        lbl_path = label_map[stem]
        for line_no, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Format label invalid di {lbl_path}:{line_no}")
            cid = int(parts[0])
            if not (0 <= cid < num_classes):
                raise ValueError(
                    f"Class ID {cid} di luar rentang [0, {num_classes - 1}] pada {lbl_path}:{line_no}"
                )
        pairs.append((img_path, lbl_path))

    if not pairs:
        raise ValueError("Tidak ada pasangan gambar-label valid pada test dataset.")
    return pairs


def select_smoke_pairs(
    pairs: list[tuple[Path, Path]],
    max_images: int,
) -> list[tuple[Path, Path]]:
    """Pilih hingga `max_images` (maks 3) pasangan beranotasi untuk smoke test."""
    limit = max(1, min(max_images, 3))
    annotated = [pair for pair in pairs if pair[1].read_text(encoding="utf-8").strip()]
    selected = annotated[:limit] if len(annotated) >= limit else pairs[:limit]
    return selected


def write_eval_yaml(
    yaml_path: Path,
    dataset_root: Path,
    class_names: list[str],
    test_rel: str = "test/images",
) -> None:
    """Tulis file YAML sementara agar model.val(split='test') berjalan terisolasi."""
    content = (
        f"path: {dataset_root.resolve().as_posix()}\n"
        f"train: {test_rel}\n"
        f"val: {test_rel}\n"
        f"test: {test_rel}\n\n"
        f"nc: {len(class_names)}\n"
        f"names: {json.dumps(class_names, ensure_ascii=False)}\n"
    )
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(content, encoding="utf-8")


def prepare_datasets(
    pairs: list[tuple[Path, Path]],
    work_dir: Path,
    class_names: list[str],
    copy_original: bool,
) -> tuple[Path, Path, dict[str, Any]]:
    """Siapkan dataset Enhanced (dan Original bila smoke test) beserta YAML-nya."""
    enh_root = work_dir / "enhanced_dataset"
    enh_images_dir = enh_root / "test" / "images"
    enh_labels_dir = enh_root / "test" / "labels"
    enh_images_dir.mkdir(parents=True, exist_ok=True)
    enh_labels_dir.mkdir(parents=True, exist_ok=True)

    orig_root = work_dir / "original_dataset"
    if copy_original:
        (orig_root / "test" / "images").mkdir(parents=True, exist_ok=True)
        (orig_root / "test" / "labels").mkdir(parents=True, exist_ok=True)

    enh_config = EnhancementConfig()
    bilateral_count = 0
    clahe_count = 0
    gamma_count = 0
    noise_sum = 0.0
    total = len(pairs)

    start_time = time.perf_counter()
    for idx, (img_path, lbl_path) in enumerate(pairs, 1):
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            raise RuntimeError(f"OpenCV gagal membaca gambar: {img_path}")

        enhanced_res = enhance_image(image_bgr, enh_config)
        out_img = enh_images_dir / img_path.name
        if not cv2.imwrite(str(out_img), enhanced_res.image_bgr):
            raise RuntimeError(f"Gagal menyimpan gambar enhanced: {out_img}")
        shutil.copy2(lbl_path, enh_labels_dir / lbl_path.name)

        if copy_original:
            shutil.copy2(img_path, orig_root / "test" / "images" / img_path.name)
            shutil.copy2(lbl_path, orig_root / "test" / "labels" / lbl_path.name)

        noise_sum += enhanced_res.noise_estimate
        bilateral_count += int(enhanced_res.bilateral_applied)
        clahe_count += int(enhanced_res.clahe_applied)
        gamma_count += int(enhanced_res.gamma_applied)

        if idx % 200 == 0 or idx == total:
            print(f"[Enhancement] {idx}/{total} gambar selesai...", flush=True)

    enhancement_total_s = time.perf_counter() - start_time

    # Validasi ulang dataset Enhanced hasil batch generation
    enhanced_pairs = collect_and_validate_test_pairs(
        enh_images_dir, enh_labels_dir, len(class_names)
    )
    if len(enhanced_pairs) != total:
        raise RuntimeError(
            f"Jumlah pasangan Enhanced ({len(enhanced_pairs)}) != target ({total})"
        )

    enh_yaml = work_dir / "data_enhanced.yaml"
    write_eval_yaml(enh_yaml, enh_root, class_names)

    orig_yaml = work_dir / "data_original.yaml"
    if copy_original:
        orig_pairs = collect_and_validate_test_pairs(
            orig_root / "test" / "images",
            orig_root / "test" / "labels",
            len(class_names),
        )
        if len(orig_pairs) != total:
            raise RuntimeError(f"Jumlah pasangan Original ({len(orig_pairs)}) != target ({total})")
        write_eval_yaml(orig_yaml, orig_root, class_names)
    else:
        write_eval_yaml(orig_yaml, PROCESSED_DIR, class_names)

    enh_stats = {
        "total_images": total,
        "enhancement_total_s": round(enhancement_total_s, 3),
        "avg_enhancement_ms_per_image": round((enhancement_total_s * 1000) / total, 3),
        "avg_noise_estimate": round(noise_sum / total, 4),
        "bilateral_applied_count": bilateral_count,
        "clahe_applied_count": clahe_count,
        "gamma_applied_count": gamma_count,
    }
    return orig_yaml, enh_yaml, enh_stats


def extract_metrics(val_result: Any) -> dict[str, float]:
    """Ekstrak metrik utama dan kecepatan dari hasil model.val()."""
    speed = getattr(val_result, "speed", {}) or {}
    return {
        "precision": round(float(val_result.box.mp), 6),
        "recall": round(float(val_result.box.mr), 6),
        "map50": round(float(val_result.box.map50), 6),
        "map50_95": round(float(val_result.box.map), 6),
        "speed_preprocess_ms": round(float(speed.get("preprocess", 0.0)), 4),
        "speed_inference_ms": round(float(speed.get("inference", 0.0)), 4),
        "speed_postprocess_ms": round(float(speed.get("postprocess", 0.0)), 4),
    }


def compute_deltas(
    original: dict[str, float],
    enhanced: dict[str, float],
) -> dict[str, float]:
    """Hitung selisih (Enhanced - Original) untuk seluruh metrik."""
    return {key: round(enhanced[key] - original[key], 6) for key in original}


def save_outputs(
    output_dir: Path,
    summary: dict[str, Any],
    orig_metrics: dict[str, float],
    enh_metrics: dict[str, float],
    deltas: dict[str, float],
    is_smoke: bool,
) -> tuple[Path, Path, Path]:
    """Simpan hasil evaluasi dalam format JSON, CSV, dan Markdown."""
    json_path = output_dir / "comparison_summary.json"
    csv_path = output_dir / "comparison_metrics.csv"
    md_path = output_dir / "evaluation_report.md"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    metric_rows = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("map50", "mAP@50"),
        ("map50_95", "mAP@50-95"),
        ("speed_preprocess_ms", "Preprocess Speed (ms/img)"),
        ("speed_inference_ms", "Inference Speed (ms/img)"),
        ("speed_postprocess_ms", "Postprocess Speed (ms/img)"),
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["metric", "label", "original", "enhanced", "delta_enhanced_minus_original"],
        )
        writer.writeheader()
        for key, label in metric_rows:
            writer.writerow(
                {
                    "metric": key,
                    "label": label,
                    "original": orig_metrics[key],
                    "enhanced": enh_metrics[key],
                    "delta_enhanced_minus_original": deltas[key],
                }
            )

    mode_label = "Smoke Test (Sample Terbatas)" if is_smoke else "Full Evaluation (Test Split)"
    lines = [
        f"# M5.2 — Comparative Evaluation Report ({mode_label})",
        "",
        "## Ringkasan Konfigurasi",
        f"- **Model**: `{summary['config']['model']}` ({summary['config']['num_classes']} kelas)",
        f"- **Device**: `{summary['config']['device']}`",
        f"- **Image Size**: `{summary['config']['imgsz']}`",
        f"- **Confidence Threshold**: `{summary['config']['conf']}`",
        f"- **Batch Size**: `{summary['config']['batch']}`",
        f"- **Jumlah Gambar Dievaluasi**: `{summary['enhancement_stats']['total_images']}`",
        "",
        "## Perbandingan Metrik (Original vs Enhanced)",
        "",
        "| Metrik | Original | Enhanced | Delta (Enhanced - Original) |",
        "|---|---:|---:|---:|",
    ]
    for key, label in metric_rows:
        sign = "+" if deltas[key] > 0 else ""
        lines.append(
            f"| {label} | {orig_metrics[key]:.4f} | {enh_metrics[key]:.4f} | {sign}{deltas[key]:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Statistik Batch Enhancement (M3 Default)",
            f"- **Rata-rata Estimasi Noise**: `{summary['enhancement_stats']['avg_noise_estimate']}`",
            f"- **Bilateral Filter Aktif**: `{summary['enhancement_stats']['bilateral_applied_count']}/{summary['enhancement_stats']['total_images']}` gambar",
            f"- **CLAHE Aktif**: `{summary['enhancement_stats']['clahe_applied_count']}/{summary['enhancement_stats']['total_images']}` gambar",
            f"- **Gamma Correction Aktif**: `{summary['enhancement_stats']['gamma_applied_count']}/{summary['enhancement_stats']['total_images']}` gambar",
            f"- **Waktu Enhancement**: `{summary['enhancement_stats']['enhancement_total_s']} s` (`{summary['enhancement_stats']['avg_enhancement_ms_per_image']} ms/gambar`)",
        ]
    )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def main() -> None:
    args = parse_args()

    model_path = args.model if args.model.is_absolute() else (PROJECT_ROOT / args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint tidak ditemukan: {model_path}")
    if not SOURCE_DATA_YAML.is_file():
        raise FileNotFoundError(f"Konfigurasi dataset tidak ditemukan: {SOURCE_DATA_YAML}")

    class_names = load_class_names(SOURCE_DATA_YAML)
    all_pairs = collect_and_validate_test_pairs(
        SOURCE_TEST_IMAGES, SOURCE_TEST_LABELS, len(class_names)
    )

    if args.smoke_test:
        target_pairs = select_smoke_pairs(all_pairs, args.max_images)
        default_out = PROJECT_ROOT / "outputs" / "m52" / "smoke_test"
    else:
        target_pairs = all_pairs
        default_out = PROJECT_ROOT / "outputs" / "m52" / "full"

    output_dir = args.output_dir or default_out
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "work"

    print("=" * 64, flush=True)
    print(
        f"M5.2 Comparative Evaluation | Mode: {'SMOKE TEST' if args.smoke_test else 'FULL'} "
        f"| Gambar: {len(target_pairs)} | Device: {args.device}",
        flush=True,
    )
    print("=" * 64, flush=True)

    orig_yaml, enh_yaml, enh_stats = prepare_datasets(
        pairs=target_pairs,
        work_dir=work_dir,
        class_names=class_names,
        copy_original=args.smoke_test,
    )

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    val_runs_dir = output_dir / "val_runs"
    batch_size = min(args.batch, len(target_pairs))

    print("[Eval 1/2] Menjalankan model.val() pada gambar Original...", flush=True)
    orig_val = model.val(
        data=str(orig_yaml),
        split="test",
        imgsz=args.imgsz,
        conf=args.conf,
        batch=batch_size,
        device=args.device,
        project=str(val_runs_dir),
        name="original",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    orig_metrics = extract_metrics(orig_val)

    print("[Eval 2/2] Menjalankan model.val() pada gambar Enhanced...", flush=True)
    enh_val = model.val(
        data=str(enh_yaml),
        split="test",
        imgsz=args.imgsz,
        conf=args.conf,
        batch=batch_size,
        device=args.device,
        project=str(val_runs_dir),
        name="enhanced",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    enh_metrics = extract_metrics(enh_val)

    deltas = compute_deltas(orig_metrics, enh_metrics)
    summary = {
        "mode": "smoke_test" if args.smoke_test else "full",
        "config": {
            "model": str(model_path.relative_to(PROJECT_ROOT))
            if model_path.is_relative_to(PROJECT_ROOT)
            else str(model_path),
            "num_classes": len(class_names),
            "device": args.device,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "batch": batch_size,
        },
        "enhancement_stats": enh_stats,
        "original": orig_metrics,
        "enhanced": enh_metrics,
        "delta": deltas,
    }

    json_path, csv_path, md_path = save_outputs(
        output_dir=output_dir,
        summary=summary,
        orig_metrics=orig_metrics,
        enh_metrics=enh_metrics,
        deltas=deltas,
        is_smoke=args.smoke_test,
    )

    print("\n=== HASIL EVALUASI KOMPARATIF ===")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"\nArtefak tersimpan:\n- {json_path}\n- {csv_path}\n- {md_path}", flush=True)


if __name__ == "__main__":
    main()
