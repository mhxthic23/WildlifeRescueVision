import unittest
from unittest.mock import patch

import app
import numpy as np
from config import (
    BILATERAL_DIAMETER,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    GAMMA_VALUE,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    MAX_DETECTIONS,
)
from src.detection import Detection
from src.preprocessing import PreparedImage


class SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


class AppDetectionStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState(
            prepared=object(),
            source_digest="image-digest-a",
            sidebar_model_path=str(DEFAULT_MODEL_PATH),
            confidence=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            max_det=MAX_DETECTIONS,
            imgsz=IMAGE_SIZE,
            bilateral_enabled=True,
            bilateral_diameter=BILATERAL_DIAMETER,
            bilateral_sigma_color=50.0,
            bilateral_sigma_space=50.0,
            noise_threshold=2.0,
            clahe_enabled=False,
            clahe_clip_limit=2.0,
            clahe_tile_grid=(8, 8),
            gamma_enabled=False,
            gamma_value=GAMMA_VALUE,
            original_output=object(),
            enhanced_output=object(),
            detection_signature=None,
            model_path=str(DEFAULT_MODEL_PATH),
            timings={"total_ms": 12.0},
            sidebar_reset_pending=False,
            uploader_generation=0,
        )

    def test_invalidation_uses_content_and_inference_configuration(self) -> None:
        with patch.object(app.st, "session_state", self.state):
            signature = app._current_detection_signature()
            self.state.detection_signature = signature
            self.assertFalse(app._invalidate_stale_detection())

            self.state.source_digest = "image-digest-b"
            self.assertTrue(app._invalidate_stale_detection())

            self.assertIsNone(self.state.original_output)
            self.assertIsNone(self.state.enhanced_output)
            self.assertIsNone(self.state.detection_signature)
            self.assertEqual(self.state.timings, {})

            self.state.original_output = object()
            self.state.enhanced_output = object()
            self.state.detection_signature = app._current_detection_signature()
            self.state.confidence = 0.1
            self.assertTrue(app._invalidate_stale_detection())

    def test_pending_reset_restores_widget_and_detection_defaults(self) -> None:
        self.state.update(
            sb_conf=0.1,
            sb_iou=0.8,
            sb_maxdet=1000,
            sb_imgsz=1280,
            sb_bilateral=False,
            reviewed=True,
            review_notes="previous note",
            review_notes_input="previous note",
            review_cb=True,
        )
        with patch.object(app.st, "session_state", self.state):
            app._reset_analysis()
            self.assertTrue(self.state.sidebar_reset_pending)
            app._apply_pending_sidebar_reset()

        self.assertEqual(self.state.screen, "upload")
        self.assertIsNone(self.state.prepared)
        self.assertIsNone(self.state.source_digest)
        self.assertEqual(self.state.sb_conf, CONFIDENCE_THRESHOLD)
        self.assertEqual(self.state.sb_iou, IOU_THRESHOLD)
        self.assertEqual(self.state.sb_maxdet, MAX_DETECTIONS)
        self.assertEqual(self.state.sb_imgsz, IMAGE_SIZE)
        self.assertTrue(self.state.sb_bilateral)
        self.assertEqual(self.state.sidebar_model_path, str(DEFAULT_MODEL_PATH))
        self.assertFalse(self.state.reviewed)
        self.assertEqual(self.state.review_notes, "")
        self.assertEqual(self.state.review_notes_input, "")
        self.assertFalse(self.state.review_cb)
        self.assertFalse(self.state.sidebar_reset_pending)
        self.assertIsNone(self.state.original_output)
        self.assertIsNone(self.state.enhanced_output)

    def test_visualization_draws_box_from_detection_coordinates(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        detection = Detection("orangutan", 0.8, (2.0, 2.0, 10.0, 10.0))

        annotated = app._annotate_custom(image, [detection], True, True, True)

        self.assertEqual(tuple(annotated[2, 2]), (0, 255, 0))
        self.assertEqual(int(image[2, 2].sum()), 0)

    def test_disabled_bilateral_stage_returns_unchanged_image(self) -> None:
        image = np.full((20, 20, 3), 127, dtype=np.uint8)

        with patch.object(app, "enhance_image") as enhance_image:
            result, _ = app._apply_bilateral_stage(
                image, 2.0, 5, 50.0, 50.0, False
            )

        np.testing.assert_array_equal(result.image_bgr, image)
        self.assertFalse(result.bilateral_applied)
        enhance_image.assert_not_called()

    def test_app_detection_uses_selected_model_and_current_parameters(self) -> None:
        original_image = np.zeros((20, 30, 3), dtype=np.uint8)
        enhanced_image = np.full((20, 30, 3), 255, dtype=np.uint8)
        prepared = PreparedImage(
            image_bgr=original_image,
            original_size=(30, 20),
            processed_size=(30, 20),
            was_resized=False,
        )
        self.state.sidebar_model_path = "selected-wildlife.pt"
        self.state.confidence = 0.15
        self.state.iou = 0.55
        self.state.max_det = 500
        self.state.imgsz = 960

        with (
            patch.object(app.st, "session_state", self.state),
            patch.object(app, "get_model", return_value=("model", 12.0)) as get_model,
            patch.object(
                app, "detect_pair", return_value=("original", "enhanced")
            ) as detect_pair,
        ):
            outputs = app._run_detection_pair(prepared, enhanced_image)

        self.assertEqual(outputs, ("original", "enhanced", "selected-wildlife.pt", 12.0))
        get_model.assert_called_once_with("selected-wildlife.pt")
        detect_pair.assert_called_once_with(
            "model",
            original_image,
            enhanced_image,
            confidence=0.15,
            iou=0.55,
            max_det=500,
            imgsz=960,
        )


if __name__ == "__main__":
    unittest.main()
