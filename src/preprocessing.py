"""Input validation and lightweight resizing for Milestone 2."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import MAX_IMAGE_SIDE, SUPPORTED_IMAGE_TYPES


class ImageValidationError(ValueError):
    """Raised when an uploaded image is unsupported, empty, or unreadable."""


@dataclass(frozen=True)
class PreparedImage:
    """Validated BGR image ready for YOLO."""

    image_bgr: np.ndarray
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    was_resized: bool


def _source_name(source: object) -> str:
    if isinstance(source, (str, Path)):
        return Path(source).name
    return str(getattr(source, "name", ""))


def _read_bytes(source: str | Path | bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ImageValidationError("File gambar tidak ditemukan.")
        return path.read_bytes()
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "getvalue"):
        return bytes(source.getvalue())
    if hasattr(source, "read"):
        return bytes(source.read())
    raise ImageValidationError("Sumber gambar tidak dapat dibaca.")


def prepare_image(
    source: str | Path | bytes | bytearray | BinaryIO,
    max_side: int = MAX_IMAGE_SIDE,
) -> PreparedImage:
    """Validate, decode, and downsize one JPG/JPEG/PNG image.

    Images smaller than ``max_side`` are not enlarged. Aspect ratio is kept.
    """
    extension = Path(_source_name(source)).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_IMAGE_TYPES:
        allowed = ", ".join(SUPPORTED_IMAGE_TYPES).upper()
        raise ImageValidationError(f"Format tidak didukung. Gunakan: {allowed}.")

    data = _read_bytes(source)
    if not data:
        raise ImageValidationError("File gambar kosong.")

    try:
        with Image.open(BytesIO(data)) as pil_image:
            pil_image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("File gambar rusak atau tidak dapat dibaca.") from exc

    encoded = np.frombuffer(data, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ImageValidationError("OpenCV tidak dapat membaca isi gambar.")

    height, width = image_bgr.shape[:2]
    original_size = (width, height)
    longest_side = max(width, height)
    if longest_side > max_side:
        scale = max_side / longest_side
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image_bgr = cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)

    processed_height, processed_width = image_bgr.shape[:2]
    return PreparedImage(
        image_bgr=image_bgr,
        original_size=original_size,
        processed_size=(processed_width, processed_height),
        was_resized=(original_size != (processed_width, processed_height)),
    )

