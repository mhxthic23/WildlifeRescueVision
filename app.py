"""Streamlit M7.4 application: mockup-faithful UI + sequential enhancement + research features.

Screens:
  1. Upload   - Image upload (file or camera), preview, "Proses gambar" action
  2. Analisis - Original vs Enhanced comparison (current sidebar config),
                optional filter-experiment A/B/C/D, detection summary
  3. Hasil    - Detection results (original vs enhanced), details, export,
                human verification

All enhancement and detection controls live in the SIDEBAR.
Backend pipeline (unchanged algorithms):
  src/preprocessing.py  - validate & resize
  src/enhancement.py    - LAB luminance enhancement (enhance_image reused per stage)
  src/detection.py      - YOLO inference (conf/iou/max_det/imgsz passthrough)
"""

import base64
import csv
import hashlib
import io
import json
import time
import zipfile
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEVICE,
    GAMMA_VALUE,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
    MODEL_PATH,
    NOISE_THRESHOLD,
    SUPPORTED_IMAGE_TYPES,
    WILDLIFE_MODEL_PATH,
    BILATERAL_DIAMETER,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
)
from src.detection import DetectionOutput, detect_pair, load_model_timed
from src.enhancement import (
    EnhancementConfig,
    EnhancementResult,
    enhance_image,
    estimate_noise_from_l,
)
from src.preprocessing import ImageValidationError, PreparedImage, prepare_image


# ---------------------------------------------------------------------------
# Page config & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Wildlife Rescue Vision",
    page_icon="🦌",
    layout="wide",
    initial_sidebar_state="expanded",
)

_BACKGROUND_DATA = base64.b64encode(
    (Path(__file__).parent / "assets" / "forest_background.jpg").read_bytes()
).decode("ascii")
_CSS = f"""
<style>
:root {{
    --forest: #071B16;
    --sidebar: #0D2821;
    --surface: #142B24;
    --surface-raised: #1B342B;
    --border: #2B453C;
    --accent: #F5A15D;
    --text: #EDF4E8;
    --muted: #B5C4BB;
    --radius: 10px;
}}

.stApp {{
    color: var(--text);
    background:
        linear-gradient(rgba(7, 27, 22, .64), rgba(7, 27, 22, .70)),
        url("data:image/jpeg;base64,{_BACKGROUND_DATA}") center / cover fixed;
}}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: transparent; }}
[data-testid="stHeader"] {{ background: rgba(7, 27, 22, .24); }}
[data-testid="stSidebar"] {{
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}}
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button {{
    visibility: visible !important;
    opacity: 1 !important;
}}
[data-testid="stSidebarCollapseButton"] button {{
    color: var(--text) !important;
}}
[data-testid="stSidebar"] :is(.stMarkdown, label, .stCaption, h1, h2, h3, p) {{
    color: var(--text);
}}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; }}

.app-header {{
    display: flex; align-items: center; gap: 18px; margin: 2px 0 22px;
}}
.brand-mark {{
    display: grid; place-items: center; flex: 0 0 48px; height: 48px;
    border-radius: 9px; background: var(--accent); color: var(--forest);
    font-weight: 800; font-size: 1.35rem;
}}
.app-title {{ margin: 0; color: var(--text); font-size: 2rem; line-height: 1.12; font-weight: 750; }}
.app-subtitle {{ margin: 4px 0 0; color: var(--muted); font-size: .96rem; }}
.section-title {{ margin: 1rem 0 .45rem; color: var(--text); font-size: 1.05rem; font-weight: 700; }}

.stButton > button, .stDownloadButton > button {{
    border: 1px solid var(--border); border-radius: 7px; font-weight: 650;
    transition: border-color .15s ease, filter .15s ease;
}}
.stButton > button[kind="primary"], .stDownloadButton > button {{
    background: var(--accent); color: var(--forest); border: 0;
}}
.stButton > button[kind="secondary"] {{ background: var(--surface); color: var(--text); }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--accent); filter: brightness(1.05); }}
.stButton > button:disabled {{ background: var(--border); color: var(--muted); }}

.card, .metric-card, .config-indicator {{
    background: rgba(20, 43, 36, .94); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px; margin: 6px 0;
}}
.card-title {{ color: var(--text); font-weight: 700; margin-bottom: 6px; }}
.metric-card {{ min-height: 74px; }}
.metric-value {{ color: var(--text); font-size: 1.28rem; font-weight: 750; }}
.metric-label {{ color: var(--muted); font-size: .8rem; margin-top: 2px; }}
.step-card {{ min-height: 78px; }}
.step-number {{
    display: inline-grid; place-items: center; width: 27px; height: 27px;
    margin-right: 8px; border-radius: 50%; background: var(--accent);
    color: var(--forest); font-weight: 800;
}}

.dropzone {{
    padding: 34px 20px 20px; margin: 14px 0 8px; border: 2px dashed var(--accent);
    border-radius: 12px; background: rgba(20, 43, 36, .90); text-align: center;
}}
.drop-icon {{ color: var(--accent); font-size: 2.2rem; line-height: 1; }}
.drop-title {{ margin-top: 7px; font-size: 1.28rem; font-weight: 750; }}
.drop-hint {{ margin-top: 6px; color: var(--muted); font-size: .88rem; }}
[data-testid="stFileUploaderDropzone"] {{
    border: 1px dashed var(--accent); border-radius: 9px;
    background: rgba(7, 27, 22, .34); padding: 12px;
}}
[data-testid="stFileUploaderDropzone"] button {{
    background: var(--accent); color: var(--forest); border: 0;
}}

.pill {{
    display: inline-flex; gap: 8px; align-items: center; margin: 3px 6px 10px 0;
    padding: 5px 12px; background: rgba(20, 43, 36, .94);
    border: 1px solid var(--border); border-radius: 20px; color: var(--muted); font-size: .85rem;
}}
.pill-value {{ color: var(--text); font-weight: 650; }}
.image-label {{ margin: 5px 0 8px; color: var(--text); font-weight: 700; }}
[data-testid="stImage"] img {{ border-radius: var(--radius); }}
.dataframe {{ background: var(--surface) !important; color: var(--text) !important; }}
.dataframe th {{ background: var(--surface-raised) !important; color: var(--text) !important; }}
.dataframe td {{ color: var(--text) !important; }}
[data-testid="stExpander"] {{ background: rgba(20, 43, 36, .82); border-color: var(--border); }}
.caption {{ color: var(--muted); font-size: .82rem; }}
#MainMenu, footer {{ visibility: hidden; }}

@media (max-width: 720px) {{
    .block-container {{ padding: 1rem .8rem 1.5rem; }}
    .app-title {{ font-size: 1.55rem; }}
    .app-header {{ gap: 12px; margin-bottom: 16px; }}
    .brand-mark {{ flex-basis: 40px; height: 40px; }}
    .dropzone {{ padding: 25px 12px 12px; }}
}}
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model options (M4.5 preserved)
# ---------------------------------------------------------------------------
_MODEL_OPTIONS: dict[str, tuple[str, str]] = {
    "🦎 Wildlife Detection (44 kelas)": (
        str(WILDLIFE_MODEL_PATH),
        "YOLO11n fine-tuned · satwa liar Indonesia · 44 kelas",
    ),
    "🔬 Baseline YOLO11n (COCO 80 kelas)": (
        str(MODEL_PATH),
        "YOLO11n pretrained COCO · 80 kelas umum",
    ),
}

_IMAGE_SIZE_OPTIONS = [640, 960, 1280]


@st.cache_resource
def get_model(model_path: str):
    return load_model_timed(model_path)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        # Navigation
        "screen": "upload",
        # Image data
        "prepared": None,
        "enhanced": None,
        "original_output": None,
        "enhanced_output": None,
        "model_path": None,
        "file_name": None,
        "file_size": None,
        "preprocessing_ms": 0.0,
        "source_digest": None,
        "detection_signature": None,
        # Enhancement (sidebar-controlled)
        "clahe_enabled": False,
        "gamma_enabled": False,
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "clahe_tile_grid": CLAHE_TILE_GRID_SIZE,
        "gamma_value": GAMMA_VALUE,
        "bilateral_enabled": True,
        "bilateral_diameter": BILATERAL_DIAMETER,
        "bilateral_sigma_color": BILATERAL_SIGMA_COLOR,
        "bilateral_sigma_space": BILATERAL_SIGMA_SPACE,
        "noise_threshold": NOISE_THRESHOLD,
        # Staged enhancement cache
        "bilateral_result": None,
        "clahe_result": None,
        "gamma_result": None,
        "stage_timings": {},
        "enhancement_cache_key": None,
        # Detection (sidebar-controlled)
        "confidence": CONFIDENCE_THRESHOLD,
        "iou": IOU_THRESHOLD,
        "max_det": MAX_DETECTIONS,
        "imgsz": IMAGE_SIZE,
        # Visualization (sidebar-controlled)
        "show_boxes": True,
        "show_labels": True,
        "show_confidence": True,
        # Filter experiment snapshots (A/B/C/D)
        "experiment_snapshots": {},
        # Detection history
        "detection_history": [],
        # Human verification
        "reviewed": False,
        "review_notes": "",
        "review_notes_input": "",
        # UI state
        "sidebar_model_path": str(DEFAULT_MODEL_PATH),
        "input_mode": "upload",
        "uploader_generation": 0,
        "camera_file": None,
        "camera_error": None,
        "camera_confirmed": False,
        "sidebar_reset_pending": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clear_detection_results() -> None:
    st.session_state.original_output = None
    st.session_state.enhanced_output = None
    st.session_state.detection_signature = None
    st.session_state.model_path = None
    st.session_state.timings = {}


def _clear_image_state() -> None:
    st.session_state.prepared = None
    st.session_state.enhanced = None
    st.session_state.file_name = None
    st.session_state.file_size = None
    st.session_state.preprocessing_ms = 0.0
    st.session_state.source_digest = None
    st.session_state.bilateral_result = None
    st.session_state.clahe_result = None
    st.session_state.gamma_result = None
    st.session_state.stage_timings = {}
    st.session_state.enhancement_cache_key = None
    _clear_detection_results()


def _reset_uploader() -> None:
    st.session_state.uploader_generation += 1


def _uploader_widget_key() -> str:
    return f"uploader_{st.session_state.uploader_generation}"


def _cancel_upload() -> None:
    st.session_state.screen = "upload"
    _reset_uploader()
    _clear_image_state()
    st.session_state.camera_file = None
    st.session_state.camera_confirmed = False
    st.session_state.camera_error = None
    st.session_state.reviewed = False
    st.session_state.review_notes = ""
    st.session_state.review_notes_input = ""
    st.session_state.review_cb = False


def _on_input_mode_change() -> None:
    if st.session_state.input_mode_radio == "camera":
        _reset_uploader()


def _current_detection_signature() -> tuple | None:
    if st.session_state.prepared is None or st.session_state.source_digest is None:
        return None
    return (
        st.session_state.source_digest,
        st.session_state.sidebar_model_path,
        st.session_state.confidence,
        st.session_state.iou,
        st.session_state.max_det,
        st.session_state.imgsz,
        st.session_state.bilateral_enabled,
        st.session_state.bilateral_diameter,
        st.session_state.bilateral_sigma_color,
        st.session_state.bilateral_sigma_space,
        st.session_state.noise_threshold,
        st.session_state.clahe_enabled,
        st.session_state.clahe_clip_limit,
        st.session_state.clahe_tile_grid,
        st.session_state.gamma_enabled,
        st.session_state.gamma_value,
    )


def _run_detection_pair(
    prepared: PreparedImage, enhanced_image_bgr: np.ndarray
) -> tuple[DetectionOutput, DetectionOutput, str, float]:
    model_path = st.session_state.sidebar_model_path
    model, model_load_ms = get_model(model_path)
    original_output, enhanced_output = detect_pair(
        model,
        prepared.image_bgr,
        enhanced_image_bgr,
        confidence=st.session_state.confidence,
        iou=st.session_state.iou,
        max_det=st.session_state.max_det,
        imgsz=st.session_state.imgsz,
    )
    return original_output, enhanced_output, model_path, model_load_ms


def _invalidate_stale_detection() -> bool:
    signature = _current_detection_signature()
    has_results = (
        st.session_state.original_output is not None
        or st.session_state.enhanced_output is not None
    )
    if has_results and st.session_state.detection_signature != signature:
        _clear_detection_results()
        return True
    return False


def _apply_pending_sidebar_reset() -> None:
    if not st.session_state.sidebar_reset_pending:
        return

    _reset_uploader()
    if "camera_input" in st.session_state:
        del st.session_state["camera_input"]

    widget_defaults = {
        "sidebar_model_radio": next(iter(_MODEL_OPTIONS)),
        "sb_bilateral": True,
        "sb_clahe": False,
        "sb_gamma": False,
        "sb_bil_d": BILATERAL_DIAMETER,
        "sb_bil_sc": float(BILATERAL_SIGMA_COLOR),
        "sb_bil_ss": float(BILATERAL_SIGMA_SPACE),
        "sb_noise": float(NOISE_THRESHOLD),
        "sb_clahe_cl": float(CLAHE_CLIP_LIMIT),
        "sb_clahe_tg": CLAHE_TILE_GRID_SIZE,
        "sb_gamma_v": float(GAMMA_VALUE),
        "sb_conf": float(CONFIDENCE_THRESHOLD),
        "sb_iou": float(IOU_THRESHOLD),
        "sb_maxdet": MAX_DETECTIONS,
        "sb_imgsz": IMAGE_SIZE,
        "sb_boxes": True,
        "sb_labels": True,
        "sb_conf_viz": True,
        "review_cb": False,
        "review_notes_input": "",
    }
    for key, value in widget_defaults.items():
        st.session_state[key] = value

    st.session_state.sidebar_model_path = str(DEFAULT_MODEL_PATH)
    st.session_state.bilateral_enabled = True
    st.session_state.clahe_enabled = False
    st.session_state.gamma_enabled = False
    st.session_state.bilateral_diameter = BILATERAL_DIAMETER
    st.session_state.bilateral_sigma_color = BILATERAL_SIGMA_COLOR
    st.session_state.bilateral_sigma_space = BILATERAL_SIGMA_SPACE
    st.session_state.noise_threshold = NOISE_THRESHOLD
    st.session_state.clahe_clip_limit = CLAHE_CLIP_LIMIT
    st.session_state.clahe_tile_grid = CLAHE_TILE_GRID_SIZE
    st.session_state.gamma_value = GAMMA_VALUE
    st.session_state.confidence = CONFIDENCE_THRESHOLD
    st.session_state.iou = IOU_THRESHOLD
    st.session_state.max_det = MAX_DETECTIONS
    st.session_state.imgsz = IMAGE_SIZE
    st.session_state.show_boxes = True
    st.session_state.show_labels = True
    st.session_state.show_confidence = True
    st.session_state.reviewed = False
    st.session_state.review_notes = ""
    st.session_state.enhancement_cache_key = None
    st.session_state.bilateral_result = None
    st.session_state.clahe_result = None
    st.session_state.gamma_result = None
    st.session_state.stage_timings = {}
    _clear_detection_results()
    st.session_state.sidebar_reset_pending = False


def _annotate_custom(image_bgr, detections, show_boxes, show_labels, show_confidence):
    """Draw detection boxes manually to respect visualization toggles."""
    img = image_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d.box_xyxy]
        if show_boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_parts = []
        if show_labels:
            label_parts.append(d.label)
        if show_confidence:
            label_parts.append(f"{d.confidence:.2f}")
        if label_parts and (show_boxes or show_labels or show_confidence):
            label = " ".join(label_parts)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), (0, 255, 0), -1)
            cv2.putText(img, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def _render_page_header(subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <div class="brand-mark">W</div>
            <div>
                <h1 class="app-title">Wildlife Rescue Vision</h1>
                <p class="app-subtitle">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_workflow_steps() -> None:
    steps = (
        ("1", "Validasi", "Format, ukuran, dan keterbacaan file"),
        ("2", "Enhancement", "Bilateral, CLAHE, Gamma"),
        ("3", "Deteksi", "YOLO pada Original dan Enhanced"),
    )
    columns = st.columns(3)
    for column, (number, title, detail) in zip(columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="card step-card">
                    <span class="step-number">{number}</span><strong>{title}</strong>
                    <div class="caption" style="margin-top:8px">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _download_zip() -> bytes:
    """Build a ZIP archive with images + JSON + CSV reports."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        if st.session_state.prepared is not None:
            z.writestr("original.png", cv2.imencode(".png", st.session_state.prepared.image_bgr)[1].tobytes())
        if st.session_state.enhanced is not None:
            z.writestr("enhanced.png", cv2.imencode(".png", st.session_state.enhanced.image_bgr)[1].tobytes())
        if st.session_state.original_output is not None:
            z.writestr("detection_original.png", cv2.imencode(".png", st.session_state.original_output.annotated_image_bgr)[1].tobytes())
        if st.session_state.enhanced_output is not None:
            z.writestr("detection_enhanced.png", cv2.imencode(".png", st.session_state.enhanced_output.annotated_image_bgr)[1].tobytes())

        # JSON report
        report = {
            "file_name": st.session_state.file_name,
            "file_size": st.session_state.file_size,
            "analysis_date": datetime.now().isoformat(),
            "model_path": st.session_state.model_path,
            "detection": {
                "confidence": st.session_state.confidence,
                "iou": st.session_state.iou,
                "max_det": st.session_state.max_det,
                "imgsz": st.session_state.imgsz,
            },
            "enhancement": {
                "bilateral_enabled": st.session_state.bilateral_enabled,
                "clahe_enabled": st.session_state.clahe_enabled,
                "gamma_enabled": st.session_state.gamma_enabled,
                "clahe_clip_limit": st.session_state.clahe_clip_limit,
                "gamma_value": st.session_state.gamma_value,
                "stage_timings": st.session_state.stage_timings,
            },
            "visualization": {
                "show_boxes": st.session_state.show_boxes,
                "show_labels": st.session_state.show_labels,
                "show_confidence": st.session_state.show_confidence,
            },
            "human_verification": {
                "reviewed": st.session_state.reviewed,
                "notes": st.session_state.review_notes,
            },
            "detections": {
                "original": [
                    {"label": d.label, "confidence": d.confidence, "box_xyxy": d.box_xyxy}
                    for d in (st.session_state.original_output.detections if st.session_state.original_output else [])
                ],
                "enhanced": [
                    {"label": d.label, "confidence": d.confidence, "box_xyxy": d.box_xyxy}
                    for d in (st.session_state.enhanced_output.detections if st.session_state.enhanced_output else [])
                ],
            },
        }
        z.writestr("report.json", json.dumps(report, indent=2, ensure_ascii=False))

        # CSV report
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["image", "detection_set", "label", "confidence", "x1", "y1", "x2", "y2"])
        for det_set, output in (("original", st.session_state.original_output), ("enhanced", st.session_state.enhanced_output)):
            if output:
                for d in output.detections:
                    writer.writerow([st.session_state.file_name, det_set, d.label, f"{d.confidence:.4f}", *[f"{v:.2f}" for v in d.box_xyxy]])
        z.writestr("detections.csv", csv_buf.getvalue())

    return buf.getvalue()


def _reset_analysis() -> None:
    """Clear current analysis and return to upload screen."""
    st.session_state.screen = "upload"
    _reset_uploader()
    _clear_image_state()
    st.session_state.confidence = CONFIDENCE_THRESHOLD
    st.session_state.iou = IOU_THRESHOLD
    st.session_state.max_det = MAX_DETECTIONS
    st.session_state.imgsz = IMAGE_SIZE
    st.session_state.show_boxes = True
    st.session_state.show_labels = True
    st.session_state.show_confidence = True
    st.session_state.reviewed = False
    st.session_state.review_notes = ""
    st.session_state.review_notes_input = ""
    st.session_state.review_cb = False
    st.session_state.timings = {}
    st.session_state.sidebar_model_path = str(DEFAULT_MODEL_PATH)
    st.session_state.input_mode = "upload"
    st.session_state.camera_file = None
    st.session_state.camera_error = None
    st.session_state.camera_confirmed = False
    st.session_state.clahe_enabled = False
    st.session_state.gamma_enabled = False
    st.session_state.bilateral_enabled = True
    st.session_state.clahe_clip_limit = CLAHE_CLIP_LIMIT
    st.session_state.clahe_tile_grid = CLAHE_TILE_GRID_SIZE
    st.session_state.gamma_value = GAMMA_VALUE
    st.session_state.bilateral_diameter = BILATERAL_DIAMETER
    st.session_state.bilateral_sigma_color = BILATERAL_SIGMA_COLOR
    st.session_state.bilateral_sigma_space = BILATERAL_SIGMA_SPACE
    st.session_state.noise_threshold = NOISE_THRESHOLD
    st.session_state.sidebar_reset_pending = True


# ---------------------------------------------------------------------------
# Sequential enhancement stage helpers (reuse enhance_image without modifying it)
# ---------------------------------------------------------------------------
def _apply_bilateral_stage(
    image_bgr,
    noise_threshold,
    diameter,
    sigma_color,
    sigma_space,
    enabled,
):
    """Stage 1: Bilateral filter (always applied by default)."""
    started = time.perf_counter()
    if not enabled:
        l_channel = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        result = EnhancementResult(
            image_bgr=image_bgr.copy(),
            noise_estimate=estimate_noise_from_l(l_channel),
            bilateral_applied=False,
            clahe_applied=False,
            gamma_applied=False,
        )
        return result, (time.perf_counter() - started) * 1000

    cfg = EnhancementConfig(
        enable_bilateral=enabled,
        noise_threshold=noise_threshold,
        bilateral_diameter=diameter,
        bilateral_sigma_color=sigma_color,
        bilateral_sigma_space=sigma_space,
        enable_clahe=False,
        enable_gamma=False,
    )
    result = enhance_image(image_bgr, cfg)
    elapsed = (time.perf_counter() - started) * 1000
    return result, elapsed


def _apply_clahe_stage(image_bgr, clip_limit, tile_grid, enabled):
    """Stage 2: CLAHE only (optional)."""
    import time as _t
    t0 = _t.perf_counter()
    cfg = EnhancementConfig(
        enable_bilateral=False,
        enable_clahe=enabled,
        clahe_clip_limit=clip_limit,
        clahe_tile_grid_size=tile_grid,
        enable_gamma=False,
    )
    result = enhance_image(image_bgr, cfg)
    elapsed = (_t.perf_counter() - t0) * 1000
    return result, elapsed


def _apply_gamma_stage(image_bgr, gamma_value, enabled):
    """Stage 3: Gamma correction only (optional)."""
    import time as _t
    t0 = _t.perf_counter()
    cfg = EnhancementConfig(
        enable_bilateral=False,
        enable_clahe=False,
        enable_gamma=enabled,
        gamma=gamma_value,
    )
    result = enhance_image(image_bgr, cfg)
    elapsed = (_t.perf_counter() - t0) * 1000
    return result, elapsed


def _compute_staged_enhancement(prepared):
    """Run sequential enhancement stages and cache results.

    Order: Original → Bilateral → CLAHE (if ON) → Gamma (if ON).
    Returns (bilateral_result, clahe_result, gamma_result, stage_timings).
    """
    cache_key = (
        st.session_state.source_digest,
        st.session_state.bilateral_enabled,
        st.session_state.bilateral_diameter,
        st.session_state.bilateral_sigma_color,
        st.session_state.bilateral_sigma_space,
        st.session_state.noise_threshold,
        st.session_state.clahe_enabled,
        st.session_state.clahe_clip_limit,
        st.session_state.clahe_tile_grid,
        st.session_state.gamma_enabled,
        st.session_state.gamma_value,
    )
    if (
        st.session_state.enhancement_cache_key == cache_key
        and st.session_state.bilateral_result is not None
    ):
        return (
            st.session_state.bilateral_result,
            st.session_state.clahe_result,
            st.session_state.gamma_result,
            st.session_state.stage_timings,
        )

    # Stage 1: Bilateral
    bilateral_result, t_bilateral = _apply_bilateral_stage(
        prepared.image_bgr,
        st.session_state.noise_threshold,
        st.session_state.bilateral_diameter,
        st.session_state.bilateral_sigma_color,
        st.session_state.bilateral_sigma_space,
        st.session_state.bilateral_enabled,
    )

    # Stage 2: CLAHE (optional) on bilateral output
    if st.session_state.clahe_enabled:
        clahe_result, t_clahe = _apply_clahe_stage(
            bilateral_result.image_bgr,
            st.session_state.clahe_clip_limit,
            st.session_state.clahe_tile_grid,
            True,
        )
    else:
        clahe_result = bilateral_result
        t_clahe = 0.0

    # Stage 3: Gamma (optional) on CLAHE output (or bilateral if CLAHE off)
    if st.session_state.gamma_enabled:
        gamma_result, t_gamma = _apply_gamma_stage(
            clahe_result.image_bgr,
            st.session_state.gamma_value,
            True,
        )
    else:
        gamma_result = clahe_result
        t_gamma = 0.0

    stage_timings = {
        "bilateral_ms": t_bilateral,
        "clahe_ms": t_clahe,
        "gamma_ms": t_gamma,
        "total_ms": t_bilateral + t_clahe + t_gamma,
    }

    st.session_state.enhancement_cache_key = cache_key
    st.session_state.bilateral_result = bilateral_result
    st.session_state.clahe_result = clahe_result
    st.session_state.gamma_result = gamma_result
    st.session_state.stage_timings = stage_timings

    return bilateral_result, clahe_result, gamma_result, stage_timings


# ---------------------------------------------------------------------------
# Sidebar — ALL controls live here
# ---------------------------------------------------------------------------
def _render_sidebar():
    with st.sidebar:
        # Branding
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:10px; padding:12px 0;">
                <span style="font-size:1.8rem;">W</span>
                <span style="font-weight:700; font-size:1.1rem; color:#EDF4E8;">Wildlife Rescue Vision</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        # Model selection
        st.subheader("Model Deteksi")
        selected_label = st.radio(
            "Pilih model",
            options=list(_MODEL_OPTIONS.keys()),
            index=0,
            key="sidebar_model_radio",
        )
        selected_model_path, selected_model_desc = _MODEL_OPTIONS[selected_label]
        st.caption(selected_model_desc)
        st.session_state.sidebar_model_path = selected_model_path

        st.divider()

        # --- Tahap Pengolahan ---
        st.subheader("Tahap Pengolahan")
        st.caption("Filter citra — diatur dari sidebar")

        st.session_state.bilateral_enabled = st.checkbox(
            "Bilateral Filter",
            value=st.session_state.bilateral_enabled,
            key="sb_bilateral",
        )
        st.session_state.clahe_enabled = st.checkbox(
            "CLAHE",
            value=st.session_state.clahe_enabled,
            key="sb_clahe",
        )
        st.session_state.gamma_enabled = st.checkbox(
            "Gamma Correction",
            value=st.session_state.gamma_enabled,
            key="sb_gamma",
        )

        if any((
            st.session_state.bilateral_enabled,
            st.session_state.clahe_enabled,
            st.session_state.gamma_enabled,
        )):
            with st.expander("Parameter enhancement", expanded=False):
                if st.session_state.bilateral_enabled:
                    st.caption("Bilateral Filter")
                    st.session_state.noise_threshold = st.slider(
                        "Ambang noise", 0.0, 20.0,
                        float(st.session_state.noise_threshold), 0.1,
                        key="sb_noise",
                    )
                    st.session_state.bilateral_diameter = st.slider(
                        "Diameter", 1, 15,
                        st.session_state.bilateral_diameter, key="sb_bil_d",
                    )
                    st.session_state.bilateral_sigma_color = st.slider(
                        "Sigma color", 1.0, 200.0,
                        float(st.session_state.bilateral_sigma_color), 1.0,
                        key="sb_bil_sc",
                    )
                    st.session_state.bilateral_sigma_space = st.slider(
                        "Sigma space", 1.0, 200.0,
                        float(st.session_state.bilateral_sigma_space), 1.0,
                        key="sb_bil_ss",
                    )
                if st.session_state.clahe_enabled:
                    st.caption("CLAHE")
                    st.session_state.clahe_clip_limit = st.slider(
                        "Clip limit", 0.1, 10.0,
                        float(st.session_state.clahe_clip_limit), 0.1,
                        key="sb_clahe_cl",
                    )
                    st.session_state.clahe_tile_grid = st.selectbox(
                        "Tile grid",
                        options=[(4, 4), (8, 8), (16, 16)],
                        index=[(4, 4), (8, 8), (16, 16)].index(
                            st.session_state.clahe_tile_grid
                        ),
                        key="sb_clahe_tg",
                    )
                if st.session_state.gamma_enabled:
                    st.caption("Gamma Correction")
                    st.session_state.gamma_value = st.slider(
                        "Gamma", 0.1, 3.0,
                        float(st.session_state.gamma_value), 0.1,
                        key="sb_gamma_v",
                    )

        st.divider()

        # --- Deteksi YOLO ---
        st.subheader("Deteksi YOLO")
        st.session_state.confidence = st.slider(
            "Confidence YOLO", 0.05, 0.95,
            float(st.session_state.confidence), 0.05,
            key="sb_conf",
        )
        st.session_state.iou = st.slider(
            "IoU threshold (NMS)", 0.1, 0.9,
            st.session_state.iou, 0.05,
            key="sb_iou",
        )
        st.session_state.max_det = st.selectbox(
            "Maksimum deteksi", [100, 300, 500, 1000],
            index=1,
            key="sb_maxdet",
        )
        st.session_state.imgsz = st.selectbox(
            "Ukuran inferensi", _IMAGE_SIZE_OPTIONS,
            index=_IMAGE_SIZE_OPTIONS.index(st.session_state.imgsz)
            if st.session_state.imgsz in _IMAGE_SIZE_OPTIONS
            else 0,
            key="sb_imgsz",
        )

        st.divider()

        # --- Visualisasi ---
        st.subheader("Visualisasi")
        st.session_state.show_boxes = st.checkbox(
            "Tampilkan bounding box",
            value=st.session_state.show_boxes,
            key="sb_boxes",
        )
        st.session_state.show_labels = st.checkbox(
            "Tampilkan label kelas",
            value=st.session_state.show_labels,
            key="sb_labels",
        )
        st.session_state.show_confidence = st.checkbox(
            "Tampilkan confidence",
            value=st.session_state.show_confidence,
            key="sb_conf_viz",
        )

        st.divider()

        # Reset defaults
        if st.button("Reset ke default", key="sb_reset_defaults"):
            st.session_state.sidebar_reset_pending = True
            st.rerun()

        st.divider()
        st.markdown(
            f'<div class="caption" style="margin-top:8px;">'
            f'Model aktif: {Path(selected_model_path).name}<br>'
            f'{selected_model_desc}<br>Device: {DEVICE.upper()}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Screen 1 — Upload / Camera
# ---------------------------------------------------------------------------
def _render_upload_screen():
    st.markdown(
        """
        <div class="dropzone">
            <div class="drop-icon">⇧</div>
            <div class="drop-title">Selamat datang di Wildlife Rescue Vision</div>
            <div class="drop-hint">Unggah satu gambar satwa untuk memulai analisis deteksi.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Metode masukan",
        options=["upload", "camera"],
        format_func=lambda x: "📁 Unggah Gambar" if x == "upload" else "📷 Kamera / Webcam",
        index=0 if st.session_state.input_mode == "upload" else 1,
        key="input_mode_radio",
        on_change=_on_input_mode_change,
        horizontal=True,
    )
    st.session_state.input_mode = input_mode

    st.divider()

    source_file = None
    source_name = None
    source_size = None

    if input_mode == "upload":
        st.markdown('<div class="section-title">Unggah gambar</div>', unsafe_allow_html=True)
        st.caption(
            "Format yang didukung: "
            + ", ".join(f".{extension}" for extension in SUPPORTED_IMAGE_TYPES)
        )
        uploaded_file = st.file_uploader(
            "Pilih file gambar",
            type=SUPPORTED_IMAGE_TYPES,
            accept_multiple_files=False,
            label_visibility="collapsed",
            key=_uploader_widget_key(),
        )
        if uploaded_file is not None:
            source_file = uploaded_file
            source_name = uploaded_file.name
            source_size = len(uploaded_file.getvalue())
            st.session_state.camera_file = None
            st.session_state.camera_error = None

    else:
        try:
            camera_file = st.camera_input(
                "Ambil foto dengan kamera",
                label_visibility="collapsed",
                key="camera_input",
            )
        except Exception:
            camera_file = None
            st.session_state.camera_error = (
                "Kamera tidak dapat diakses. Pastikan izin kamera diberikan dan perangkat kamera tersedia."
            )

        if st.session_state.camera_error:
            st.error(st.session_state.camera_error)
            st.info("Anda masih dapat menggunakan mode Unggah Gambar sebagai alternatif.")

        if camera_file is not None:
            source_file = camera_file
            source_name = getattr(camera_file, "name", "capture.jpg")
            if not source_name.lower().endswith((".jpg", ".jpeg", ".png")):
                source_name = "capture.jpg"
            try:
                source_size = len(camera_file.getvalue())
            except Exception:
                source_size = None

            st.session_state.camera_file = camera_file
            st.session_state.camera_error = None

            try:
                camera_file.seek(0)
                captured_bytes = camera_file.read()
            except Exception:
                captured_bytes = camera_file.getvalue() if hasattr(camera_file, "getvalue") else b""

            st.image(captured_bytes, caption="Pratinjau foto tangkapan", width="stretch")

            col_confirm, col_retake = st.columns([1, 1])
            with col_confirm:
                if st.button("Gunakan foto ini", type="primary", key="btn_confirm_camera"):
                    st.session_state.prepared = None
                    st.session_state.camera_confirmed = True
                    st.rerun()
            with col_retake:
                if st.button("Ulangi pengambilan", key="btn_retake_camera"):
                    st.session_state.camera_file = None
                    st.session_state.camera_confirmed = False
                    st.rerun()

    process_file = None
    process_name = None
    process_size = None

    if input_mode == "upload" and source_file is not None:
        process_file = source_file
        process_name = source_name
        process_size = source_size
    elif input_mode == "camera" and st.session_state.get("camera_confirmed", False) and st.session_state.camera_file is not None:
        process_file = st.session_state.camera_file
        process_name = source_name or "capture.jpg"
        process_size = source_size

    if process_file is not None:
        process_bytes = process_file.getvalue()
        source_digest = hashlib.sha256(process_bytes).hexdigest()
        if (
            st.session_state.prepared is None
            or st.session_state.source_digest != source_digest
        ):
            try:
                preprocessing_started = time.perf_counter()
                prepared: PreparedImage = prepare_image(process_file)
                preprocessing_ms = (
                    time.perf_counter() - preprocessing_started
                ) * 1000
            except ImageValidationError as error:
                st.error(str(error))
                return

            _clear_image_state()
            st.session_state.prepared = prepared
            st.session_state.preprocessing_ms = preprocessing_ms
            st.session_state.file_name = process_name
            st.session_state.file_size = process_size if process_size is not None else 0
            st.session_state.source_digest = source_digest
            st.session_state.reviewed = False
            st.session_state.review_notes = ""

        original_rgb = cv2.cvtColor(st.session_state.prepared.image_bgr, cv2.COLOR_BGR2RGB)
        st.image(
            original_rgb,
            caption=f"Preview · {st.session_state.file_name} · "
            f"{st.session_state.prepared.processed_size[0]} × {st.session_state.prepared.processed_size[1]}",
            width="stretch",
        )
        st.caption(
            f"File: {st.session_state.file_name} · "
            f"{st.session_state.file_size / 1024:.1f} KB · "
            f"Asli {st.session_state.prepared.original_size[0]} × "
            f"{st.session_state.prepared.original_size[1]} px"
        )

        if st.session_state.prepared.was_resized:
            st.info(
                f"Gambar diperkecil dari {st.session_state.prepared.original_size[0]} × "
                f"{st.session_state.prepared.original_size[1]} menjadi "
                f"{st.session_state.prepared.processed_size[0]} × {st.session_state.prepared.processed_size[1]}."
            )

        st.markdown('<div class="section-title">Alur pemrosesan</div>', unsafe_allow_html=True)
        _render_workflow_steps()

        col_proc, col_back = st.columns([1, 1])
        with col_proc:
            if st.button("Proses gambar", type="primary", key="btn_process"):
                st.session_state.screen = "analisis"
                st.rerun()
        with col_back:
            st.button("Batal", key="btn_cancel_upload", on_click=_cancel_upload)
    else:
        st.markdown('<div class="section-title">Alur pemrosesan</div>', unsafe_allow_html=True)
        _render_workflow_steps()


# ---------------------------------------------------------------------------
# Screen 2 — Analisis (Original vs Enhanced + filter experiment)
# ---------------------------------------------------------------------------
def _render_analysis_screen():
    prepared = st.session_state.prepared
    if prepared is None:
        st.error("Tidak ada gambar yang dimuat.")
        if st.button("Kembali ke upload", key="btn_back_no_image"):
            st.session_state.screen = "upload"
            st.rerun()
        return

    st.markdown('<div class="section-title">Enhancement gambar</div>', unsafe_allow_html=True)
    st.caption(
        f"{st.session_state.file_name} · "
        f"{prepared.original_size[0]} × {prepared.original_size[1]} px"
    )

    # Compute staged enhancement (uses sidebar config)
    bilateral_result, clahe_result, gamma_result, stage_timings = _compute_staged_enhancement(prepared)
    st.session_state.enhanced = gamma_result
    st.session_state.stage_timings = stage_timings

    # Configuration indicator
    bilateral_status = (
        "diterapkan"
        if bilateral_result.bilateral_applied
        else "tidak diterapkan (tahap OFF atau noise di bawah ambang)"
        if st.session_state.bilateral_enabled
        else "OFF"
    )
    st.markdown(
        f"Bilateral: **{bilateral_status}** · "
        f"noise estimate: **{bilateral_result.noise_estimate:.2f}** "
        f"(ambang {st.session_state.noise_threshold:.2f}) · "
        f"CLAHE: **{'ON' if st.session_state.clahe_enabled else 'OFF'}** · "
        f"Gamma: **{'ON' if st.session_state.gamma_enabled else 'OFF'}**"
    )

    # Original vs Enhanced current config
    st.markdown('<div class="section-title">Original vs Enhanced</div>', unsafe_allow_html=True)
    col_orig, col_enh = st.columns(2)
    with col_orig:
        st.markdown('<div class="image-label">Original</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(prepared.image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
    with col_enh:
        st.markdown('<div class="image-label">Enhanced (konfigurasi saat ini)</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(gamma_result.image_bgr, cv2.COLOR_BGR2RGB), width="stretch")

    # Timing cards
    tc1, tc2, tc3, tc4, tc5 = st.columns(5)
    timing_data = [
        ("Preprocess / resize", f"{st.session_state.preprocessing_ms:.1f} ms"),
        ("Bilateral", f"{stage_timings['bilateral_ms']:.1f} ms"),
        ("CLAHE", f"{stage_timings['clahe_ms']:.1f} ms"),
        ("Gamma", f"{stage_timings['gamma_ms']:.1f} ms"),
        ("Total enhancement", f"{stage_timings['total_ms']:.1f} ms"),
    ]
    for col, (label, value) in zip([tc1, tc2, tc3, tc4, tc5], timing_data):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Eksperimen Filter A/B/C/D", expanded=False):
        st.caption("Simpan konfigurasi enhancement untuk dibandingkan atau diterapkan.")
        snapshot_columns = st.columns(4)
        for index, column in enumerate(snapshot_columns):
            label = chr(65 + index)
            with column:
                if st.button(f"Simpan {label}", key=f"snap_{label}"):
                    st.session_state.experiment_snapshots[label] = {
                        "bilateral_enabled": st.session_state.bilateral_enabled,
                        "clahe_enabled": st.session_state.clahe_enabled,
                        "gamma_enabled": st.session_state.gamma_enabled,
                        "clahe_clip_limit": st.session_state.clahe_clip_limit,
                        "gamma_value": st.session_state.gamma_value,
                        "noise_threshold": st.session_state.noise_threshold,
                    }
                    st.success(f"Snapshot {label} disimpan.")

        if st.session_state.experiment_snapshots:
            snapshot_rows = [
                {
                    "Konfigurasi": label,
                    "Bilateral": "ON" if snapshot["bilateral_enabled"] else "OFF",
                    "CLAHE": "ON" if snapshot["clahe_enabled"] else "OFF",
                    "Gamma": "ON" if snapshot["gamma_enabled"] else "OFF",
                }
                for label, snapshot in sorted(st.session_state.experiment_snapshots.items())
            ]
            import pandas as pd
            st.dataframe(pd.DataFrame(snapshot_rows), width="stretch", hide_index=True)
            apply_label = st.selectbox(
                "Terapkan snapshot",
                options=list(st.session_state.experiment_snapshots),
                key="apply_snapshot",
            )
            if st.button("Terapkan konfigurasi", key="btn_apply_snapshot"):
                snapshot = st.session_state.experiment_snapshots[apply_label]
                st.session_state.bilateral_enabled = snapshot["bilateral_enabled"]
                st.session_state.clahe_enabled = snapshot["clahe_enabled"]
                st.session_state.gamma_enabled = snapshot["gamma_enabled"]
                st.session_state.clahe_clip_limit = snapshot["clahe_clip_limit"]
                st.session_state.gamma_value = snapshot["gamma_value"]
                st.session_state.noise_threshold = snapshot["noise_threshold"]
                st.session_state.enhancement_cache_key = None
                _clear_detection_results()
                st.rerun()

    # Run inference only on explicit user action; retain valid output on navigation.
    col_run, col_back = st.columns([1, 1])
    with col_run:
        if st.button("Jalankan Deteksi", type="primary", key="btn_to_results"):
            signature = _current_detection_signature()
            if (
                signature is not None
                and signature == st.session_state.detection_signature
                and st.session_state.original_output is not None
                and st.session_state.enhanced_output is not None
            ):
                st.session_state.screen = "hasil"
                st.rerun()
            else:
                try:
                    with st.spinner("Menjalankan deteksi pada Original dan Enhanced..."):
                        (
                            original_output,
                            enhanced_output,
                            model_path,
                            model_load_ms,
                        ) = _run_detection_pair(prepared, gamma_result.image_bgr)
                except (
                    ImportError,
                    IndexError,
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as error:
                    st.error(f"Deteksi gagal dijalankan: {error}")
                else:
                    st.session_state.original_output = original_output
                    st.session_state.enhanced_output = enhanced_output
                    st.session_state.detection_signature = signature
                    st.session_state.model_path = model_path
                    st.session_state.timings = {
                        "model_load_ms": model_load_ms,
                        "total_ms": stage_timings["total_ms"],
                        "total_inference_ms": original_output.inference_ms
                        + enhanced_output.inference_ms,
                    }
                    st.session_state.screen = "hasil"
                    st.rerun()
    with col_back:
        st.button("Ganti gambar", key="btn_back_upload", on_click=_cancel_upload)


# ---------------------------------------------------------------------------
# Screen 3 — Hasil Deteksi
# ---------------------------------------------------------------------------
def _render_results_screen():
    prepared = st.session_state.prepared
    enhanced = st.session_state.enhanced
    orig_out = st.session_state.original_output
    enh_out = st.session_state.enhanced_output

    if prepared is None or enhanced is None or orig_out is None or enh_out is None:
        st.error("Hasil deteksi belum tersedia. Silakan lanjutkan dari layar Analisis.")
        if st.button("Kembali ke Analisis", key="btn_back_no_results"):
            st.session_state.screen = "analisis"
            st.rerun()
        return

    if st.button("Kembali ke Analisis", key="btn_back_to_analysis"):
        st.session_state.screen = "analisis"
        st.rerun()

    # Detection count cards
    h1, h2 = st.columns(2)
    with h1:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Original · hasil YOLO</div>
                <div style="font-size:1.5rem; font-weight:700; color:#F5A15D;">
                    {orig_out.count} objek
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Enhanced · hasil YOLO</div>
                <div style="font-size:1.5rem; font-weight:700; color:#F5A15D;">
                    {enh_out.count} objek
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Annotated images with visualization toggles
    col_orig, col_enh = st.columns(2)
    with col_orig:
        st.markdown('<div class="image-label">Original · Deteksi</div>', unsafe_allow_html=True)
        ann_orig = _annotate_custom(
            prepared.image_bgr, orig_out.detections,
            st.session_state.show_boxes,
            st.session_state.show_labels,
            st.session_state.show_confidence,
        )
        st.image(cv2.cvtColor(ann_orig, cv2.COLOR_BGR2RGB), width="stretch")
    with col_enh:
        st.markdown('<div class="image-label">Enhanced · Deteksi</div>', unsafe_allow_html=True)
        ann_enh = _annotate_custom(
            enhanced.image_bgr, enh_out.detections,
            st.session_state.show_boxes,
            st.session_state.show_labels,
            st.session_state.show_confidence,
        )
        st.image(cv2.cvtColor(ann_enh, cv2.COLOR_BGR2RGB), width="stretch")

    st.divider()

    # Comparison table
    st.markdown('<div class="section-title">Ringkasan dan perbandingan hasil</div>', unsafe_allow_html=True)
    st.caption(
        f"Model: {st.session_state.model_path} · Device: {DEVICE.upper()} · "
        f"conf={st.session_state.confidence:.2f} · "
        f"IoU={st.session_state.iou:.2f} · "
        f"imgsz={st.session_state.imgsz} · "
        f"max_det={st.session_state.max_det}"
    )

    if orig_out.count >= st.session_state.max_det or enh_out.count >= st.session_state.max_det:
        st.warning(
            "Jumlah deteksi pada salah satu citra mencapai max_det; "
            "batas ini mungkin memengaruhi objek yang ditampilkan."
        )

    def _avg_conf(dets):
        if not dets:
            return 0.0
        return sum(d.confidence for d in dets) / len(dets)

    total_ms = st.session_state.timings.get(
        "total_ms",
        st.session_state.stage_timings.get("total_ms", 0),
    )
    rows = [
        ("Jumlah objek", str(orig_out.count), str(enh_out.count),
         f"{enh_out.count - orig_out.count:+d}"),
        ("Rata-rata confidence", f"{_avg_conf(orig_out.detections):.3f}",
         f"{_avg_conf(enh_out.detections):.3f}",
         f"{_avg_conf(enh_out.detections) - _avg_conf(orig_out.detections):+.3f}"),
        ("Waktu YOLO", f"{orig_out.inference_ms:.1f} ms",
         f"{enh_out.inference_ms:.1f} ms",
         f"{enh_out.inference_ms - orig_out.inference_ms:+.1f} ms"),
        ("Waktu enhancement", "-", f"{total_ms:.1f} ms", "-"),
    ]

    import pandas as pd
    df = pd.DataFrame(rows, columns=["Metrik", "Original", "Enhanced", "Selisih"])
    st.dataframe(df, width="stretch", hide_index=True)

    st.divider()

    with st.expander("Detail deteksi, verifikasi, dan riwayat", expanded=False):
        st.markdown("**Deteksi per gambar**")
        for title, output in (("Original", orig_out), ("Enhanced", enh_out)):
            st.markdown(f"_{title} · {output.count} objek_")
            if output.detections:
                for index, item in enumerate(output.detections, 1):
                    box = [round(value, 2) for value in item.box_xyxy]
                    st.write(
                        f"{index}. {item.label} · confidence {item.confidence:.3f} "
                        f"· box {box}"
                    )
            else:
                st.info(f"Tidak ada objek terdeteksi pada citra {title}.")

        st.markdown("**Verifikasi manusia**")
        st.caption("Catatan manual; tidak mengubah prediksi atau menjadi ground truth.")
        st.session_state.reviewed = st.checkbox(
            "Tandai sebagai sudah ditinjau",
            value=st.session_state.reviewed,
            key="review_cb",
        )
        st.session_state.review_notes = st.text_area(
            "Catatan (opsional)",
            value=st.session_state.review_notes,
            key="review_notes_input",
            placeholder="Tambahkan catatan peninjauan.",
        )

        st.markdown("**Riwayat deteksi sesi ini**")
        if st.button("Simpan ke riwayat", key="btn_save_history"):
            record = {
                "timestamp": datetime.now().isoformat(),
                "file_name": st.session_state.file_name,
                "model_path": st.session_state.model_path,
                "enhancement": {
                    "bilateral": st.session_state.bilateral_enabled,
                    "clahe": st.session_state.clahe_enabled,
                    "gamma": st.session_state.gamma_enabled,
                },
                "detection": {
                    "confidence": st.session_state.confidence,
                    "iou": st.session_state.iou,
                    "max_det": st.session_state.max_det,
                    "imgsz": st.session_state.imgsz,
                },
                "original_count": orig_out.count,
                "enhanced_count": enh_out.count,
                "total_ms": total_ms,
                "reviewed": st.session_state.reviewed,
                "notes": st.session_state.review_notes,
            }
            st.session_state.detection_history.append(record)
            st.success("Disimpan ke riwayat sesi.")

        if st.session_state.detection_history:
            history_rows = [
                {
                    "Waktu": record["timestamp"][:19],
                    "File": record["file_name"],
                    "Original": record["original_count"],
                    "Enhanced": record["enhanced_count"],
                    "Waktu (ms)": round(record["total_ms"], 1),
                    "Ditinjau": "Ya" if record["reviewed"] else "Tidak",
                }
                for record in st.session_state.detection_history
            ]
            st.dataframe(pd.DataFrame(history_rows), width="stretch", hide_index=True)

    # Export
    col_dl, col_reset = st.columns([1, 1])
    with col_dl:
        zip_bytes = _download_zip()
        st.download_button(
            "Unduh hasil (ZIP + JSON + CSV)",
            data=zip_bytes,
            file_name="wildlife_rescue_result.zip",
            mime="application/zip",
            key="btn_download",
        )
    with col_reset:
        st.button(
            "Proses gambar lain",
            key="btn_reset",
            on_click=_reset_analysis,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _apply_pending_sidebar_reset()
    _render_sidebar()
    stale_results = _invalidate_stale_detection()
    if stale_results:
        if st.session_state.screen == "hasil":
            st.session_state.screen = "analisis"
        st.info("Pengaturan berubah. Jalankan deteksi kembali untuk memperbarui hasil.")

    subtitles = {
        "upload": "Pemeriksaan dan deteksi satwa liar berbasis visi komputer",
        "analisis": "Terapkan tahapan enhancement dan bandingkan citra",
        "hasil": "Hasil deteksi Original dan Enhanced",
    }
    _render_page_header(subtitles.get(st.session_state.screen, subtitles["upload"]))

    if st.session_state.screen == "upload":
        _render_upload_screen()
    elif st.session_state.screen == "analisis":
        _render_analysis_screen()
    elif st.session_state.screen == "hasil":
        _render_results_screen()
    else:
        st.session_state.screen = "upload"
        st.rerun()


if __name__ == "__main__":
    main()
