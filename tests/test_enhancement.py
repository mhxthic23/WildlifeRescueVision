import unittest

import cv2
import numpy as np

from src.enhancement import (
    EnhancementConfig,
    apply_gamma_correction,
    enhance_image,
    estimate_noise_from_l,
)


class EnhancementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clean_image = np.full((80, 100, 3), 120, dtype=np.uint8)
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 25, self.clean_image.shape[:2]).astype(np.int16)
        noisy_l = np.clip(120 + noise, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(self.clean_image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = noisy_l
        self.noisy_image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def test_noise_estimate_is_numeric_and_reproducible(self) -> None:
        l_channel = cv2.cvtColor(self.noisy_image, cv2.COLOR_BGR2LAB)[:, :, 0]
        first = estimate_noise_from_l(l_channel)
        second = estimate_noise_from_l(l_channel)
        self.assertIsInstance(first, float)
        self.assertGreater(first, 0)
        self.assertEqual(first, second)

    def test_bilateral_filter_applies_above_threshold(self) -> None:
        result = enhance_image(
            self.noisy_image,
            EnhancementConfig(
                noise_threshold=0.1,
                enable_clahe=False,
            ),
        )
        self.assertTrue(result.bilateral_applied)

    def test_bilateral_filter_is_skipped_below_threshold(self) -> None:
        result = enhance_image(
            self.clean_image,
            EnhancementConfig(
                noise_threshold=0.1,
                enable_clahe=False,
            ),
        )
        self.assertFalse(result.bilateral_applied)

    def test_clahe_produces_valid_same_size_image(self) -> None:
        result = enhance_image(
            self.clean_image,
            EnhancementConfig(enable_bilateral=False, enable_clahe=True),
        )
        self.assertEqual(result.image_bgr.shape, self.clean_image.shape)
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertTrue(result.clahe_applied)

    def test_gamma_can_be_enabled_or_disabled(self) -> None:
        enabled = apply_gamma_correction(np.array([[64]], dtype=np.uint8), 2.0)
        self.assertGreater(int(enabled[0, 0]), 64)
        disabled = enhance_image(
            self.clean_image,
            EnhancementConfig(enable_bilateral=False, enable_clahe=False, enable_gamma=False),
        )
        self.assertFalse(disabled.gamma_applied)

    def test_original_is_not_modified(self) -> None:
        original = self.noisy_image.copy()
        enhance_image(self.noisy_image, EnhancementConfig())
        np.testing.assert_array_equal(self.noisy_image, original)


if __name__ == "__main__":
    unittest.main()

