import unittest

import numpy as np

from src.detection import detect_image, detect_pair


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, boxes, scores, classes):
        self.xyxy = FakeTensor(boxes)
        self.conf = FakeTensor(scores)
        self.cls = FakeTensor(classes)


class FakeResult:
    names = {0: "animal"}

    def __init__(self, boxes):
        self.boxes = boxes

    def plot(self):
        return np.zeros((20, 30, 3), dtype=np.uint8)


class FakeModel:
    def __init__(self, result):
        self.result = result
        self.arguments = None

    def predict(self, **kwargs):
        self.arguments = kwargs
        return [self.result]


class RecordingModel:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


class DetectionTests(unittest.TestCase):
    def test_detection_output_contains_result_fields(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([[1, 2, 10, 12]], [0.8], [0])))
        output = detect_image(model, np.zeros((20, 30, 3), dtype=np.uint8))
        self.assertEqual(output.count, 1)
        self.assertEqual(output.detections[0].label, "animal")
        self.assertAlmostEqual(output.detections[0].confidence, 0.8)
        self.assertEqual(output.detections[0].box_xyxy, (1.0, 2.0, 10.0, 12.0))
        self.assertEqual(model.arguments["device"], "cpu")
        self.assertEqual(model.arguments["imgsz"], 640)
        self.assertEqual(model.arguments["conf"], 0.25)
        self.assertEqual(model.arguments["iou"], 0.45)
        self.assertEqual(model.arguments["max_det"], 300)
        self.assertGreaterEqual(output.inference_ms, 0)

    def test_no_detection_is_valid_output(self) -> None:
        model = FakeModel(FakeResult(FakeBoxes([], [], [])))
        output = detect_image(model, np.zeros((20, 30, 3), dtype=np.uint8))
        self.assertEqual(output.count, 0)
        self.assertEqual(output.detections, [])

    def test_detection_pair_uses_same_parameters_and_returns_both_outputs(self) -> None:
        model = RecordingModel(FakeResult(FakeBoxes([[1, 2, 10, 12]], [0.8], [0])))
        original = np.zeros((20, 30, 3), dtype=np.uint8)
        enhanced = np.full((20, 30, 3), 255, dtype=np.uint8)

        original_output, enhanced_output = detect_pair(
            model,
            original,
            enhanced,
            confidence=0.15,
            iou=0.55,
            max_det=500,
            imgsz=960,
        )

        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0]["source"] is original, True)
        self.assertEqual(model.calls[1]["source"] is enhanced, True)
        for call in model.calls:
            self.assertEqual(call["conf"], 0.15)
            self.assertEqual(call["iou"], 0.55)
            self.assertEqual(call["max_det"], 500)
            self.assertEqual(call["imgsz"], 960)
            self.assertEqual(call["device"], "cpu")
        self.assertEqual(original_output.count, 1)
        self.assertEqual(enhanced_output.count, 1)
        self.assertTrue(np.array_equal(original_output.annotated_image_bgr, model.result.plot()))


if __name__ == "__main__":
    unittest.main()

