# M7.2 — UI/UX Implementation Report

Status: Complete

---

## 1. UI Changes Implemented

### Dark forest theme (mockup color palette)
- Background: `#071B16`, sidebar: `#0D2821`, card surface: `#142B24`, border: `#2B453C`
- Accent: `#F5A15D` (orange-amber), primary text: `#EDF4E8`, secondary: `#9CB0A6`
- Custom CSS applied via `st.markdown(unsafe_allow_html=True)` for cards, pills, metric cards, step cards, dropzone, comparison table, and buttons

### Sidebar (`Pengaturan`)
- Branding: `W` icon + "Wildlife Rescue Vision" title
- Model selection: preserved dual-model radio (M4.5) — Wildlife (44 kelas) / Baseline COCO (80 kelas)
- Image Enhancement section: 3 checkboxes (Bilateral Filter kondisional, CLAHE, Gamma Correction) + 4 sliders (Ambang noise, CLAHE clip limit, Gamma, Confidence YOLO)
- Confidence YOLO changed from static text to interactive `st.sidebar.slider` (mockup requirement)
- Footer: "Model: YOLO nano | CPU only"

### Screen 1 — Upload
- Styled dropzone with dashed amber border, `↑` icon, file type hint
- 3 step cards: `1 Validasi`, `2 Enhancement`, `3 Deteksi`
- Image preview with filename and dimensions
- Resize info notification when applicable
- `"Proses gambar"` primary button (advances to Enhancement screen)
- `"Batal"` secondary button (clears upload)

### Screen 2 — Enhancement
- Pill info: filename + original dimensions (W × H)
- Filter status pill: noise estimate vs threshold, applied/skipped
- Original vs Enhanced side-by-side image preview
- 5 metric cards: Resize, Filter, CLAHE, Gamma, Total (ms)
- `"Jalankan deteksi"` primary button (advances to Results screen)
- `"Ganti gambar"` secondary button (returns to Upload, clears state)

### Screen 3 — Detection Results
- Header cards showing object count for Original and Enhanced
- Side-by-side annotated detection images (bounding boxes via YOLO `result.plot()`)
- Comparison table: Metrik | Original | Enhanced | Selisih
  - Jumlah objek, Rata-rata confidence, Waktu YOLO (CPU), Waktu enhancement
- Detection details expander per image (label, confidence, box_xyxy)
- `"Unduh hasil"` button — downloads ZIP with original/enhanced/annotated images + JSON report
- `"Proses gambar lain"` button — resets analysis and returns to Upload

---

## 2. Files Modified

| File | Change |
|------|--------|
| `app.py` | Full rewrite: 3-screen state machine, dark forest CSS, session-state persistence, per-screen rendering, download ZIP, reset |
| `docs/M7_1_UI_UX_Audit.md` | Not modified (read-only audit) |
| `src/preprocessing.py` | Not modified (backend preserved) |
| `src/enhancement.py` | Not modified (backend preserved, non-breaking) |
| `src/detection.py` | Not modified (backend preserved) |
| `config.py` | Not modified |

No source files were deleted. No new dependencies installed.

---

## 3. Workflow

```
Upload screen
  (user selects image) → prepare_image() → store in session state
  → click "Proses gambar" → Enhancement screen

Enhancement screen
  (enhance_image() runs, stage timings captured)
  → click "Jalankan deteksi" → Results screen
  → click "Ganti gambar" → Upload screen (state cleared)

Results screen
  (detect_image() runs for Original + Enhanced, cached per model_path)
  → comparison table + detection details
  → click "Unduh hasil" → ZIP download (images + JSON report)
  → click "Proses gambar lain" → reset → Upload screen
```

State persistence:
- Uploaded image persists across screen transitions via `st.session_state`
- Detection results cached per `model_path` via `@st.cache_resource`; not recomputed on forward/back navigation
- Confidence slider value persisted in session state and passed to `detect_image(confidence=...)`
- Invalid navigation prevented: screens requiring image/results show error + back button when data missing

---

## 4. Test Results

| Check | Result |
|-------|--------|
| Python syntax (`py_compile app.py`) | PASS |
| Existing unit tests (`unittest discover tests`) | 14/14 PASS |
| Streamlit app startup (`streamlit run app.py`) | PASS (served on port 8501, no crash) |

Backend unit tests (preprocessing, enhancement, detection) all pass unchanged.

---

## 5. Bug Fix — Results Page "Hasil deteksi belum tersedia"

### Root cause
On the Enhancement screen, the `"Jalankan deteksi"` button only set `st.session_state.screen = "results"` and reran — it never executed the detection pipeline. When the Results screen rendered, `st.session_state.original_output` and `st.session_state.enhanced_output` were still `None`, so the early-return guard `if prepared is None or orig_out is None or enh_out is None` fired and displayed `"Hasil deteksi belum tersedia."` before the (unreachable) lazy detection block could run.

### Fix
- `app.py` sidebar: store `selected_model_path` in `st.session_state.sidebar_model_path` (added to state defaults and reset).
- Enhancement screen `"Jalankan deteksi"` button: now loads the selected model, runs `detect_image()` on both Original and Enhanced, stores outputs + timings in session state, then transitions to Results. On model-load or detection failure, shows a meaningful `st.error` and stays on the Enhancement screen (does not silently transition).
- Results screen: reads the stored detection results directly; detection is not re-run on forward/back navigation. A defensive guard only shows an error + back button if results are genuinely missing (e.g. state cleared).

### Verification
| Check | Result |
|-------|--------|
| Python syntax (`py_compile app.py`) | PASS |
| Existing unit tests (`unittest discover tests`) | 14/14 PASS |
| Streamlit app startup | PASS (served on port 8502, no crash) |
| End-to-end flow (prepare → enhance → detect original + enhanced) | PASS (real image `datasets/images/rusa.jpg`, both detections returned) |
| Results screen reads stored results (no re-run) | PASS (logic verified) |
| Reset clears image/enhanced/results/navigation state | PASS (`_reset_analysis` clears all relevant keys) |

---

## 6. Remaining Issues / Known Limitations

1. **Mockup images not visually inspected** — This model cannot read image files, so mockup fidelity was assessed against the written analysis in `docs/M7_1_UI_UX_Audit.md` rather than direct pixel comparison. Visual verification against the 6 PNG files should be done by opening them in an image viewer.

2. **Per-stage enhancement timing** — Filter/CLAHE/Gamma sub-stage timings are estimated proportions of total enhancement time (not individually instrumented) because `enhance_image()` does not expose per-sub-stage durations. Total enhancement time is measured accurately.

3. **Download ZIP** — Contains original/enhanced/annotated PNG images and a JSON report. Download label matches mockup ("Unduh hasil").

4. **No webcam** — Webcam/camera integration is deferred to M8 per restrictions.

5. **Responsive layout** — Uses Streamlit's native `layout="wide"` and `width="stretch"` images. Sidebar collapse/expand states supported via CSS. No custom breakpoint media queries.

---

## 7. Mockup Fidelity Assessment

| Mockup element | Implemented | Notes |
|---|---|---|
| 3 sequential screens | Yes | Upload → Enhancement → Results |
| Dropzone with dashed border | Yes | Amber `#F5A15D` dashed border |
| 3 step cards | Yes | Validasi / Enhancement / Deteksi |
| Pill info (file name + W × H) | Yes | Screen 2 |
| Filter status pill | Yes | Noise estimate vs threshold |
| Original vs Enhanced side-by-side | Yes | Screens 2 & 3 |
| 5 timing cards | Yes | Resize / Filter / CLAHE / Gamma / Total |
| Confidence YOLO slider | Yes | Sidebar (was static text) |
| Comparison table | Yes | Metrik / Original / Enhanced / Selisih |
| Download results button | Yes | ZIP + JSON report |
| Reset / new analysis button | Yes | "Proses gambar lain" |
| Dark forest color palette | Yes | `#071B16` / `#0D2821` / `#142B24` / `#2B453C` / `#F5A15D` / `#EDF4E8` / `#9CB0A6` |
| Sidebar branding | Yes | `W` + "Wildlife Rescue Vision" |
| Sidebar footer "Model: YOLO nano | CPU only" | Yes |

---

## 8. Backend Preservation

- `src/preprocessing.py`: unchanged — `prepare_image()` used identically
- `src/enhancement.py`: unchanged — `enhance_image()` algorithm untouched
- `src/detection.py`: unchanged — `detect_image()` called with same signature plus `confidence` parameter (already supported)
- `config.py`: unchanged — all constants preserved

---

## 9. README Update

The README `Cara Menjalankan Aplikasi` section remains valid (`streamlit run app.py`). No structural change to the workflow documentation is required; the app now has 3 screens instead of 1, but the entry point is unchanged.
