# M8.2 Project Cleanup Audit

Audit scope: inspect repository contents and source/document references only. No
files were deleted or moved. Sizes are approximate, from the current Windows
working tree; generated caches and virtual-environment files may change.

## Inventory and recommendations

| File/folder | Approximate size / count | Function and usage evidence | Status | Reason |
|---|---:|---|---|---|
| `app.py`, `config.py`, `src/` | `src/`: 8 files, 27 KB | Active Streamlit UI, configuration, preprocessing, enhancement, and YOLO inference. `app.py` imports `config` and `src` modules. | KEEP | Runtime source. |
| `tests/` | 10 files, 41 KB | Unit tests for app state, detection, enhancement, and preprocessing. | KEEP | Regression coverage. |
| `scripts/` | 10 files, 85 KB | Dataset audit/preparation/validation and M3/M5 evaluation utilities. Scripts refer to the dataset and output folders. | KEEP | Reproducibility and research operations. |
| `models/best.pt` | 5.27 MiB | Active fine-tuned 44-class wildlife checkpoint; configured by `WILDLIFE_MODEL_PATH` and selected by the UI. | KEEP | Required wildlife model. |
| `models/yolo11n.pt` | 5.35 MiB | COCO baseline; configured by `MODEL_PATH` and offered by the UI. | KEEP | Required comparison model. |
| `datasets/raw/` | 17,531 files, 2,461.56 MiB | Original datasets; referenced by preparation/audit scripts and M4 documentation. | KEEP | Research source data; treat as read-only. |
| `datasets/processed/` | 15,235 files, 2,753.37 MiB | Prepared train/valid/test data and manifests. Referenced by M4/M5 scripts and research docs. | KEEP | Research dataset and reproducibility artifacts. |
| `datasets/images/`, `datasets/labels/` | Included in dataset inventory | Project sample images/labels; `scripts/run_m3_test.py` references `datasets/images/rusa.jpg`. | KEEP | Smoke-test and project data. |
| `outputs/colab_dataset_m43.zip` | 2,357.42 MiB | M4.3 Colab dataset archive; `scripts/prepare_colab_archive.py` creates this output. | KEEP | Large research-transfer artifact; do not infer it is disposable from size alone. |
| `outputs/evaluation/` | 2,329 files, 774.42 MiB | M5.2–M5.4 evaluation outputs referenced by README and M5 reports. | KEEP | Canonical research results. |
| `outputs/dataset_audit/` | 4 files, 5.21 MiB | Dataset audit JSON used by M4 preparation tooling. | KEEP | Traceability input. |
| `outputs/detection/`, `outputs/enhanced/`, `outputs/m52/` | Included in `outputs/` total | Detection/export and evaluation destinations declared in project scripts. | KEEP | Generated experiments/results; retain unless reviewed by the project owner. |
| `M5_Project_Sync/` | 2,329 files, 774.42 MiB | Synced M5.2–M5.4 artifacts, arranged in full evaluation, per-class, and visual-analysis folders. The README identifies `outputs/evaluation/M5/` as the local canonical copy. | POSSIBLE CLEANUP | Count and total size match `outputs/evaluation/`, suggesting a mirror. File-by-file equivalence has **not** been verified; compare manifests/hashes and confirm provenance before considering removal. |
| `.venv/` | 34,164 files, 1,382.37 MB | Local Python environment used to run Streamlit and the unit tests; `requirements.txt` documents dependencies. | POSSIBLE CLEANUP | Re-creatable in principle, but the environment is large and may contain unrecorded local state. Keep until recreation is verified. |
| `assets/reference/` | 6 mockup images | User-provided design source of truth for Upload, Enhancement, and Results, each with sidebar open/closed states. | KEEP | Required visual references; not runtime clutter. |
| `assets/forest_background.jpg` | 0.13 MiB | Background crop derived from the forest area in the provided mockup and loaded by `app.py`. | KEEP | Active UI asset. |
| `docs/` | 26 files, about 157 KB (including this audit) | Milestone reports, M1–M6 research records, M7 audits, and M8.1 report. Many are explicitly cited by README/scripts or preserve research outcomes. | KEEP | Project documentation and research evidence. |
| `notebooks/` | 2 files, about 13 KB | Research/training notebooks referenced by project milestone documentation. | KEEP | Research/reproducibility artifacts. |
| `__pycache__/`, `.pytest_cache/`, other `*.pyc` caches | Variable | Interpreter/test-generated caches; not source inputs. | SAFE TO REMOVE | Regenerable cache only. None were removed in this audit. |
| `README.md`, `requirements.txt`, `.vscode/`, `.gitignore` | Small/configuration files | Project instructions, dependency declaration, editor settings, and ignore rules. | KEEP | Useful project setup/configuration. |
| `.kilo/` | Not sized in this audit | Local tooling/configuration directory; no basis to establish it is unused. | KEEP | Preserve unknown local project configuration pending owner review. |

## Summary

- Measured top-level data totals: `datasets/` 5,468,482,444 bytes;
  `outputs/` 3,293,807,537 bytes; `M5_Project_Sync/` 812,041,627 bytes;
  `.venv/` 1,382,372,149 bytes.
- The apparent `M5_Project_Sync/` and `outputs/evaluation/` duplication is
  unresolved. Their matching file counts and total sizes are not proof that
  contents are interchangeable. Keep both until an owner-approved comparison
  establishes which copy, if any, can be retired.
- No model, dataset, output, research artifact, or other project file was
  deleted, moved, or rewritten as part of this audit.
