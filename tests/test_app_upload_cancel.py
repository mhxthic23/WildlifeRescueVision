import io
import unittest
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def _jpeg_bytes() -> bytes:
    image = Image.new("RGB", (160, 120), color="forestgreen")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class UploadCancelTests(unittest.TestCase):
    def test_cancel_clears_upload_and_allows_a_new_image(self) -> None:
        app_test = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        app_test.session_state["detection_history"] = [{"file_name": "previous.jpg"}]
        app_test.run()
        self.assertFalse(app_test.exception)

        app_test.file_uploader(key="uploader_0").upload(
            "first.jpg", _jpeg_bytes()
        ).run()
        self.assertFalse(app_test.exception)
        self.assertIsNotNone(app_test.session_state["prepared"])
        app_test.session_state["original_output"] = "stale output"
        app_test.session_state["enhanced_output"] = "stale output"
        app_test.session_state["reviewed"] = True
        app_test.session_state["review_notes"] = "cancelled image"

        app_test.button(key="btn_cancel_upload").click().run()
        self.assertFalse(app_test.exception)
        self.assertEqual(app_test.session_state["screen"], "upload")
        self.assertIsNone(app_test.session_state["prepared"])
        self.assertIsNone(app_test.session_state["enhanced"])
        self.assertIsNone(app_test.session_state["source_digest"])
        self.assertIsNone(app_test.session_state["original_output"])
        self.assertIsNone(app_test.session_state["enhanced_output"])
        self.assertFalse(app_test.session_state["reviewed"])
        self.assertEqual(app_test.session_state["review_notes"], "")
        self.assertEqual(app_test.session_state["uploader_generation"], 1)
        self.assertIsNone(app_test.file_uploader(key="uploader_1").value)
        self.assertEqual(
            app_test.session_state["detection_history"],
            [{"file_name": "previous.jpg"}],
        )

        app_test.file_uploader(key="uploader_1").upload(
            "second.jpg", _jpeg_bytes()
        ).run()
        self.assertFalse(app_test.exception)
        self.assertEqual(app_test.session_state["file_name"], "second.jpg")


if __name__ == "__main__":
    unittest.main()
