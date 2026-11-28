# M8.1 — Webcam Integration Report

Status: Complete

---

## 1. Webcam Implementation Status

Webcam/camera capture has been added as a second input method on Screen 1, alongside the existing file upload. Both methods share the same downstream pipeline (`prepare_image` → enhancement → YOLO detection). No third-party webcam dependencies were introduced — Streamlit's native `st.camera_input()` is used.

## 2. How Camera Capture Works

On Screen 1, the user selects an input method via a horizontal radio:

- **📁 Unggah Gambar** — existing `st.file_uploader` (unchanged behavior)
- **📷 Kamera / Webcam** — `st.camera_input()` widget

### Camera mode flow

1. `st.camera_input()` displays the browser camera widget.
2. User captures a photo via the shutter button.
3. Captured photo preview is shown with `st.image()`.
4. Two action buttons appear:
   - **"Gunakan foto ini"** (primary) — confirms the capture and proceeds.
   - **"Ulangi pengambilan"** — clears the captured file and allows retaking.
5. After confirmation, the captured file flows through `prepare_image()` (same as upload).
6. Preview + "Proses gambar" button appears, advancing to the Enhancement screen.

The captured file object returned by `st.camera_input()` is an `UploadedFile`-like object (`.name`, `.getvalue()`, `.read()`, `.seek()`), which is directly compatible with `prepare_image()`'s `_read_bytes()` and `_source_name()` helpers.

## 3. Input Mode Selection

Implemented as a horizontal `st.radio` with two options, placed above the input widget on Screen 1. The active mode is persisted in `st.session_state.input_mode`. Switching modes clears the inactive mode's state (e.g., switching to upload clears `camera_file`, switching to camera clears `uploader`).

## 4. Image Normalization / Shared Pipeline

Both input methods produce a file-like object consumed by the **same** `prepare_image()` call. No pipeline duplication:

| Stage | Upload path | Camera path |
|-------|-------------|-------------|
| Input widget | `st.file_uploader` | `st.camera_input` |
| Validation | `prepare_image()` | `prepare_image()` |
| Enhancement | `enhance_image()` | `enhance_image()` |
| Detection | `detect_image()` | `detect_image()` |

Verified: a `st.camera_input`-like object (BytesIO with `.name`/`.getvalue()`/`.read()`/`.seek()`) passes through `prepare_image()` correctly for both `.jpg` and `.png` extensions.

## 5. Session State

New state keys (added to `_init_state` defaults and `_reset_analysis`):

| Key | Purpose |
|-----|---------|
| `input_mode` | `"upload"` or `"camera"` |
| `camera_file` | captured file object from `st.camera_input` |
| `camera_error` | camera error message (Indonesian) |
| `camera_confirmed` | whether user confirmed the captured photo |

Behavior:
- Captured image persists across reruns via `st.session_state.camera_file`.
- Switching input methods does not unexpectedly lose the active source's state.
- Retaking replaces `camera_file` and resets `camera_confirmed`.
- Confirmed capture proceeds to Enhancement via "Proses gambar".
- Reset clears upload + camera + all analysis state.

Invalid navigation is prevented: the "Proses gambar" button only appears when `st.session_state.prepared` is populated.

## 6. Error Handling

Camera errors are caught with a `try/except` around `st.camera_input()`. On failure:

- `st.session_state.camera_error` is set with an Indonesian message.
- `st.error()` displays the message.
- `st.info()` tells the user they can still use upload mode.
- The app does not crash; upload remains fully usable.

Error message (Indonesian): *"Kamera tidak dapat diakses. Pastikan izin kamera diberikan dan perangkat kamera tersedia."*

Invalid captured images (e.g., corrupt bytes) are handled by `prepare_image()`'s existing `ImageValidationError`, which displays a standard Indonesian error.

## 7. Tests

| Check | Result |
|-------|--------|
| Python syntax (`py_compile app.py`) | PASS |
| Existing unit tests (`unittest discover tests`) | 14/14 PASS |
| Streamlit app startup | PASS (served on port 8503, no crash) |
| Camera input normalization through `prepare_image()` | PASS (simulated `st.camera_input`-like object, `.jpg` and `.png`) |

No new unit tests were added for webcam-specific code paths because `st.camera_input()` requires browser hardware and cannot be meaningfully unit-tested in a headless environment. The normalization path (file-like object → `prepare_image()`) was verified with a simulated camera file object.

## 8. Actual Hardware Webcam Test Status

**Not tested on physical webcam hardware.** `st.camera_input()` depends on browser camera APIs and a connected camera device, which is not available in this headless environment. The code path was verified syntactically and through simulated file-object normalization, but end-to-end camera capture on real hardware was not performed.

## 9. Known Limitations

1. **No physical webcam testing** — see section 8.
2. **Camera requires HTTPS/localhost** — browsers restrict camera access to secure contexts; local `streamlit run` typically qualifies via localhost.
3. **`st.camera_input()` returns PNG** — the file name is normalized to `.jpg`/`.png` if needed, but the actual format depends on the browser.
4. **No camera device selection** — `st.camera_input()` uses the browser's default camera; no frontend for choosing between multiple cameras.
5. **Camera state resets on mode switch** — switching from camera to upload clears the captured file (intentional, to avoid stale state).

## 10. Files Changed

| File | Change |
|------|--------|
| `app.py` | Added input mode radio, camera mode with `st.camera_input`, confirmation/retake buttons, unified processing path, new session state keys, camera error handling |
| `docs/M8_1_Webcam_Integration_Report.md` | New (this document) |

No backend modules (`src/preprocessing.py`, `src/enhancement.py`, `src/detection.py`, `config.py`) were modified.

## 11. README Update

The README `Cara Menjalankan Aplikasi` section remains valid (`streamlit run app.py`). No structural change required — the camera option appears on Screen 1 alongside upload.
