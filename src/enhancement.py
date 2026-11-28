"""Noise-aware LAB enhancement for Milestone 3.

Only the luminance channel (L) is modified. The a/b channels are retained so
enhancement changes brightness and local contrast without intentionally
changing the image chroma.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from config import (
    BILATERAL_DIAMETER,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    GAMMA_VALUE,
    NOISE_THRESHOLD,
)


@dataclass(frozen=True)
class EnhancementConfig:
    """Configurable M3 enhancement parameters."""

    enable_bilateral: bool = True
    noise_threshold: float = NOISE_THRESHOLD
    bilateral_diameter: int = BILATERAL_DIAMETER
    bilateral_sigma_color: float = BILATERAL_SIGMA_COLOR
    bilateral_sigma_space: float = BILATERAL_SIGMA_SPACE
    enable_clahe: bool = True
    clahe_clip_limit: float = CLAHE_CLIP_LIMIT
    clahe_tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID_SIZE
    enable_gamma: bool = False
    gamma: float = GAMMA_VALUE


@dataclass(frozen=True)
class EnhancementResult:
    """Enhanced image and transparent metadata for the UI/report."""

    image_bgr: np.ndarray
    noise_estimate: float
    bilateral_applied: bool
    clahe_applied: bool
    gamma_applied: bool


def estimate_noise_from_l(l_channel: np.ndarray) -> float:
    """Estimate noise as std. dev. of L minus a Gaussian 3x3 blur.

    This is a reproducible residual indicator, not an absolute noise
    measurement. The input array is not modified.
    """
    if l_channel.ndim != 2 or l_channel.dtype != np.uint8:
        raise ValueError("Kanal L harus berupa array grayscale uint8.")
    blurred = cv2.GaussianBlur(l_channel, (3, 3), 0)
    residual = l_channel.astype(np.float32) - blurred.astype(np.float32)
    return float(np.std(residual))


def apply_gamma_correction(l_channel: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction to one uint8 channel using a 256-value LUT."""
    if gamma <= 0:
        raise ValueError("Gamma harus lebih besar dari 0.")
    inverse_gamma = 1.0 / gamma
    lut = np.array(
        [((value / 255.0) ** inverse_gamma) * 255 for value in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(l_channel, lut)


def enhance_image(
    image_bgr: np.ndarray,
    config: EnhancementConfig | None = None,
) -> EnhancementResult:
    """Enhance a BGR image using the configured LAB luminance pipeline."""
    settings = config or EnhancementConfig()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("Citra harus berupa array BGR uint8 dengan tiga kanal.")

    # Work on a copy so the Original image owned by the caller is unchanged.
    original_copy = image_bgr.copy()
    lab = cv2.cvtColor(original_copy, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    noise_estimate = estimate_noise_from_l(l_channel)

    bilateral_applied = False
    if settings.enable_bilateral and noise_estimate > settings.noise_threshold:
        l_channel = cv2.bilateralFilter(
            l_channel,
            settings.bilateral_diameter,
            settings.bilateral_sigma_color,
            settings.bilateral_sigma_space,
        )
        bilateral_applied = True

    clahe_applied = False
    if settings.enable_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=settings.clahe_clip_limit,
            tileGridSize=settings.clahe_tile_grid_size,
        )
        l_channel = clahe.apply(l_channel)
        clahe_applied = True

    gamma_applied = False
    if settings.enable_gamma:
        l_channel = apply_gamma_correction(l_channel, settings.gamma)
        gamma_applied = True

    enhanced_lab = cv2.merge((l_channel, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    return EnhancementResult(
        image_bgr=enhanced_bgr,
        noise_estimate=noise_estimate,
        bilateral_applied=bilateral_applied,
        clahe_applied=clahe_applied,
        gamma_applied=gamma_applied,
    )

