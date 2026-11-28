import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.preprocessing import ImageValidationError, prepare_image


class PreprocessingTests(unittest.TestCase):
    def create_test_image(self) -> Path:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        image_path = Path(temp_dir.name) / "sample.jpg"
        Image.new("RGB", (1200, 800), color="red").save(image_path, format="JPEG")
        return image_path

    def test_valid_local_jpeg_is_read(self) -> None:
        prepared = prepare_image(self.create_test_image())
        self.assertEqual(prepared.image_bgr.shape[2], 3)
        self.assertEqual(prepared.original_size, (1200, 800))

    def test_resize_preserves_aspect_ratio_and_max_side(self) -> None:
        prepared = prepare_image(self.create_test_image(), max_side=640)
        self.assertEqual(prepared.processed_size, (640, 427))
        self.assertLessEqual(max(prepared.processed_size), 640)
        self.assertTrue(prepared.was_resized)

    def test_small_image_is_not_enlarged(self) -> None:
        image = Image.new("RGB", (100, 50), color="red")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.name = "small.png"
        prepared = prepare_image(buffer)
        self.assertEqual(prepared.original_size, (100, 50))
        self.assertEqual(prepared.processed_size, (100, 50))
        self.assertFalse(prepared.was_resized)

    def test_corrupt_file_is_rejected(self) -> None:
        corrupt = io.BytesIO(b"not an image")
        corrupt.name = "broken.jpg"
        with self.assertRaises(ImageValidationError):
            prepare_image(corrupt)

    def test_unsupported_format_is_rejected(self) -> None:
        unsupported = io.BytesIO(b"data")
        unsupported.name = "image.webp"
        with self.assertRaises(ImageValidationError):
            prepare_image(unsupported)

    def test_empty_file_is_rejected(self) -> None:
        empty = io.BytesIO()
        empty.name = "empty.png"
        with self.assertRaises(ImageValidationError):
            prepare_image(empty)


if __name__ == "__main__":
    unittest.main()

