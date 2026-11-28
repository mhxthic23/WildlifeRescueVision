"""Read-only audit of Roboflow YOLO datasets under datasets/raw/."""

import csv
import ast
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "datasets" / "raw"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dataset_audit"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = ("train", "valid", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> str | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)[:8, :8]
    threshold = np.median(dct[1:, 1:])
    bits = (dct > threshold).flatten()
    return "".join("1" if bit else "0" for bit in bits)


def relative(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.rglob("*.txt") if path.is_file())


def parse_data_yaml(path: Path) -> dict:
    """Parse the small Roboflow data.yaml shape without adding a dependency."""
    result: dict = {}
    roboflow: dict = {}
    in_roboflow = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "roboflow:":
            in_roboflow = True
            continue
        if not raw_line.startswith(" ") and ":" in raw_line:
            in_roboflow = False
        if ":" not in stripped:
            continue
        key, raw_value = stripped.split(":", 1)
        value = raw_value.strip()
        if in_roboflow and raw_line.startswith(" "):
            roboflow[key] = value.strip("'\"")
        elif key == "names":
            result[key] = ast.literal_eval(value)
        elif key == "nc":
            result[key] = int(value)
        else:
            result[key] = value.strip("'\"")
    if roboflow:
        result["roboflow"] = roboflow
    return result


def audit_labels(label_paths: list[Path], image_stems: set[str], class_names: list[str]) -> dict:
    counts = Counter()
    issues = Counter()
    empty_files = []
    invalid_samples = []
    for label_path in label_paths:
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            issues["unreadable_file"] += 1
            continue
        nonempty = [line.strip() for line in lines if line.strip()]
        if not nonempty:
            empty_files.append(relative(label_path))
            continue
        for line_number, line in enumerate(nonempty, 1):
            fields = line.split()
            if len(fields) != 5:
                issues["wrong_column_count"] += 1
                invalid_samples.append({"file": relative(label_path), "line": line_number, "reason": "columns"})
                continue
            try:
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
            except ValueError:
                issues["non_numeric"] += 1
                invalid_samples.append({"file": relative(label_path), "line": line_number, "reason": "numeric"})
                continue
            if class_id < 0 or class_id >= len(class_names):
                issues["class_id_out_of_range"] += 1
                invalid_samples.append({"file": relative(label_path), "line": line_number, "reason": "class_id"})
                continue
            if any(value < 0 or value > 1 for value in coords):
                issues["coordinate_out_of_range"] += 1
                invalid_samples.append({"file": relative(label_path), "line": line_number, "reason": "coordinate"})
                continue
            if coords[2] <= 0 or coords[3] <= 0:
                issues["non_positive_box_size"] += 1
                invalid_samples.append({"file": relative(label_path), "line": line_number, "reason": "box_size"})
                continue
            counts[class_id] += 1

    orphan_labels = [relative(path) for path in label_paths if path.stem not in image_stems]
    return {
        "annotation_counts": {str(index): counts[index] for index in range(len(class_names))},
        "empty_label_files": empty_files,
        "orphan_label_files": orphan_labels,
        "issues": dict(issues),
        "invalid_samples": invalid_samples[:100],
    }


def audit_dataset(dataset_root: Path) -> dict:
    yaml_path = dataset_root / "data.yaml"
    metadata = parse_data_yaml(yaml_path) if yaml_path.exists() else {}
    names = metadata.get("names", [])
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names, key=lambda key: int(key))]
    names = [str(name) for name in names]
    splits = {}
    all_images = []
    all_labels = []
    for split in SPLITS:
        split_root = dataset_root / split
        images_dir = split_root / "images"
        labels_dir = split_root / "labels"
        images = image_files(images_dir)
        labels = label_files(labels_dir)
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        label_audit = audit_labels(labels, image_stems, names)
        split_counts = {
            "exists": split_root.exists(),
            "images_dir_exists": images_dir.exists(),
            "labels_dir_exists": labels_dir.exists(),
            "image_count": len(images),
            "label_file_count": len(labels),
            "images_with_label": len(image_stems & label_stems),
            "images_without_label": len(image_stems - label_stems),
            "label_without_image": len(label_stems - image_stems),
            "image_extensions": dict(sorted(Counter(path.suffix.lower() for path in images).items())),
            "images": [relative(path) for path in images],
            **label_audit,
        }
        splits[split] = split_counts
        all_images.extend(images)
        all_labels.extend(labels)

    readmes = sorted(path for path in dataset_root.iterdir() if path.is_file() and path.name.lower().startswith("readme"))
    readme_text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in readmes)
    return {
        "name": dataset_root.name,
        "root": relative(dataset_root),
        "yaml": relative(yaml_path) if yaml_path.exists() else None,
        "yaml_metadata": metadata,
        "class_names": {str(index): name for index, name in enumerate(names)},
        "class_count": len(names),
        "splits": splits,
        "total_images": len(all_images),
        "total_labels": len(all_labels),
        "readme_files": [relative(path) for path in readmes],
        "license_text_mentions": [line.strip() for line in readme_text.splitlines() if "license" in line.lower()],
        "all_image_paths": [relative(path) for path in all_images],
    }


def main() -> None:
    dataset_roots = sorted(
        path for path in RAW_ROOT.iterdir() if path.is_dir() and (path / "data.yaml").exists()
    )
    audits = []
    for path in dataset_roots:
        audit = audit_dataset(path)
        audits.append(audit)
        print(f"Audited {audit['name']}: {audit['total_images']} images", flush=True)

    image_records = []
    for audit in audits:
        for image_path_text in audit["all_image_paths"]:
            image_path = PROJECT_ROOT / image_path_text
            image_records.append(
                {
                    "path": image_path_text,
                    "dataset": audit["name"],
                    "sha256": sha256(image_path),
                }
            )
    print(f"Computed SHA-256 for {len(image_records)} images", flush=True)

    exact_groups = defaultdict(list)
    for record in image_records:
        exact_groups[record["sha256"]].append(record["path"])

    # pHash is intentionally sampled to keep the audit practical on thousands
    # of images. It is a candidate finder, not proof of visual identity.
    phash_groups = defaultdict(list)
    sampled_per_dataset = Counter()
    for record in image_records:
        if sampled_per_dataset[record["dataset"]] >= 200:
            continue
        sampled_per_dataset[record["dataset"]] += 1
        phash = perceptual_hash(PROJECT_ROOT / record["path"])
        if phash:
            phash_groups[phash].append(record["path"])
    print(f"Computed perceptual hashes for {sum(sampled_per_dataset.values())} sampled images", flush=True)

    duplicate_summary = {
        "exact_sha256_groups": [paths for paths in exact_groups.values() if len(paths) > 1],
        "perceptual_hash_exact_groups": [paths for paths in phash_groups.values() if len(paths) > 1],
        "image_record_count": len(image_records),
        "perceptual_hash_sample_size_per_dataset": 200,
        "method_note": "SHA-256 groups cover all images and prove exact duplicates. pHash groups cover a deterministic sample of up to 200 images per dataset; they are candidate visual similarities requiring manual review, not proof of identity.",
    }

    class_rows = []
    split_rows = []
    for audit in audits:
        for class_id, class_name in audit["class_names"].items():
            row = {"dataset": audit["name"], "class_id": int(class_id), "class_name": class_name}
            total = 0
            for split_name, split in audit["splits"].items():
                value = split["annotation_counts"].get(class_id, 0)
                row[f"{split_name}_annotations"] = value
                total += value
            row["total_annotations"] = total
            class_rows.append(row)
        for split_name, split in audit["splits"].items():
            split_rows.append({"dataset": audit["name"], "split": split_name, **{key: value for key, value in split.items() if key not in {"images", "annotation_counts", "invalid_samples"}}})

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    result = {"datasets": audits, "image_records": image_records, "duplicates": duplicate_summary}
    (OUTPUT_ROOT / "dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (OUTPUT_ROOT / "class_statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(class_rows[0]) if class_rows else ["dataset"])
        writer.writeheader()
        writer.writerows(class_rows)
    with (OUTPUT_ROOT / "split_statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = sorted({key for row in split_rows for key in row}) if split_rows else ["dataset"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(split_rows)
    (OUTPUT_ROOT / "duplicate_groups.json").write_text(json.dumps(duplicate_summary, indent=2), encoding="utf-8")
    print(json.dumps({"datasets": [audit["name"] for audit in audits], "image_records": len(image_records), "duplicates": duplicate_summary}, indent=2))


if __name__ == "__main__":
    main()

