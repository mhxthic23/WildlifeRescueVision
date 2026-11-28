"""Central configuration for the Milestone 1 prototype."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# Milestone 1/2/3 baseline model (pretrained COCO — 80 kelas).
MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"
MODEL_NAME = str(MODEL_PATH)

# Milestone 4.5 — model fine-tuned wildlife Indonesia (44 kelas).
WILDLIFE_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

# Model default yang digunakan aplikasi; dapat diubah melalui sidebar Streamlit.
DEFAULT_MODEL_PATH = WILDLIFE_MODEL_PATH

DEVICE = "cpu"
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 300
SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png"]
MAX_IMAGE_SIDE = 1280

# Milestone 3 enhancement defaults.
NOISE_THRESHOLD = 2.0
BILATERAL_DIAMETER = 5
BILATERAL_SIGMA_COLOR = 50.0
BILATERAL_SIGMA_SPACE = 50.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
GAMMA_VALUE = 1.0

