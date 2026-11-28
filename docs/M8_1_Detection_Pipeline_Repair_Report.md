# M8.1 — Detection Pipeline Repair Report

Status: implementation and scoped verification complete. No dataset, model weights, training settings, M1–M6 research results, or M5 evaluation artifacts were changed. No dependencies were installed.

## 1. Root cause

`app.py` imported the detection code but the analysis-screen action only changed `screen` to `hasil`. Neither `detect_image()` nor any paired inference function was called from the UI. Since `original_output` and `enhanced_output` started as `None`, the results-screen guard always reported that results were unavailable.

The upload path also treated a file name as the image identity. A different image uploaded under the same name could therefore reuse stale prepared pixels and outputs. Detection results had no signature tying them to the selected model, inference settings, or enhancement configuration.

## 2. Pipeline repair

The analysis-screen **Jalankan Deteksi** action now:

1. Uses the currently selected model path through cached `get_model(model_path)`.
2. Calls `detect_pair()` on the prepared Original image and final Enhanced image.
3. Passes identical confidence, IoU, max detections, image size, and CPU settings to both calls.
4. Stores both `DetectionOutput` values only after the pair succeeds, records the configuration signature/model path/timing, then navigates to results.
5. Shows inference errors and stays on the analysis screen if model loading or inference fails.

The paired outputs remain in session state while navigating between analysis and results. Returning to analysis and proceeding again reuses outputs when the signature still matches; changed inputs or settings invalidate them first. Upload identity and enhancement cache keys now use a SHA-256 digest of file content, so different content with the same filename is prepared again.

## 3. Detection controls and result diagnostics

Existing sidebar controls remain available: confidence (0.05–0.95), IoU/NMS (0.1–0.9), max detections (100/300/500/1000), image size (640/960/1280), and model selection (wildlife `best.pt` or COCO `yolo11n.pt`). Defaults remain confidence `0.25`, IoU `0.45`, max detections `300`, image size `640`, and CPU. The defaults for IoU and max detections are now centralized in `config.py`.

The results page shows the active model path and inference settings, Original/Enhanced counts, each detection's class/confidence/box, and per-image inference time. If either count reaches `max_det`, it warns that the cap may be relevant; reaching the cap is not presented as proof of missed detections. Existing visualization draws only coordinates and labels from the corresponding `DetectionOutput.detections`; Original and Enhanced are rendered separately with the same color/style.

Reset now resets both backing settings and Streamlit widget keys before rendering, clears file and detection state, and returns to Upload. Changing source content, model, inference parameters, or enhancement settings invalidates existing results.

## 4. Files changed

- `app.py` — paired inference action, content/config signatures, invalidation, reset, navigation reuse, result diagnostics.
- `config.py` — centralized `IOU_THRESHOLD` and `MAX_DETECTIONS` defaults.
- `src/detection.py` — reusable `detect_pair()`; existing `Detection` and `DetectionOutput` structures retained.
- `tests/test_detection.py` — parameter forwarding/defaults and paired inference tests.
- `tests/test_app_detection_state.py` — selected model/parameter forwarding, state invalidation, reset, and actual box-coordinate drawing tests.
- `docs/M8_1_Detection_Pipeline_Repair_Report.md` — this report.

The implementation adds small helpers for clearing state, deriving/invalidation of result signatures, applying widget reset before rendering, and invoking the selected model on the pair. It does not add another enhancement/detection pipeline or state-management framework.

## 5. Verification

- `py_compile` for `app.py`, `config.py`, detection source, and changed tests: **PASS**.
- Full existing and added unit tests: **19/19 PASS**.
- Tests cover default and custom parameter passthrough (including CPU), two-image inference with the same settings, parsed detection output, selected model path use by the app helper, content/config invalidation, reset values, and rendering a box from actual detection coordinates.
- Single-image smoke test used `datasets/images/orangutan.jpg` (1200×800), `models/best.pt`, CPU, confidence `0.25`, IoU `0.45`, max detections `300`, image size `640`, Bilateral ON, CLAHE/Gamma OFF. Both Original and Enhanced inference calls completed and returned valid `DetectionOutput` images with expected dimensions. This sample produced **0 detections in both images**. No improvement in detection quality is claimed.

The observed one-image run was exceptionally slow in this environment (model load ~168 s; first Original inference ~320 s; Enhanced inference ~11 s). These timings are a smoke-test observation, not a benchmark. No full dataset evaluation or additional parameter sweep was run.

## 6. Known limitations

- The selected real smoke-test image did not yield a positive box, so a real positive-result visual check was not established by that sample. Detection parsing, coordinates, and rendered box placement are covered with controlled unit tests.
- The unusually long first CPU inference suggests local CPU latency may remain a practical constraint. Higher `imgsz` and lower confidence are exposed for controlled research use, but were not evaluated here.
- `max_det` warning is an indicator only when returned count equals the configured cap; it cannot identify candidates suppressed before that point or prove recall loss.
- No browser-driven Streamlit session or physical webcam interaction was performed. Both input sources still use the shared preprocessing path.
- One smoke image is not evidence of scientific detection improvement or representative wildlife recall.

## 7. Scope confirmation

M1–M6 reports/results, M5 experiments, datasets, model weights, training configuration, and enhancement algorithms remain unchanged. M8.2 UI redesign was not started.

## 8. Final verification

The earlier combined verification invocation was interrupted by the tool before it returned process output; it did not provide evidence of a test assertion or `git status` failure. The verification was rerun with each exit code reported:

- `py_compile`: exit 0.
- `python -m unittest discover tests -v`: 19 passed, 0 failed; exit 0.
- Scoped `git status --short`: exit 0; the six M8.1 source/test/report files are untracked in this repository worktree.

No additional source changes were required during this final verification.
