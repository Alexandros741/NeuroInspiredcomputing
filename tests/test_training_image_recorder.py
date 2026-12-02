import unittest
from pathlib import Path

import cv2
import numpy as np

from camera import TrackedForegroundExtractor
from training_image_recorder import (
    FOREGROUND_MODE,
    RGB_MODE,
    normalize_label,
    prepare_training_image,
    save_jpeg,
    save_png,
)


class TrainingImageRecorderTests(unittest.TestCase):
    def test_rgb_mode_resizes_the_complete_frame(self):
        frame = np.full((40, 60, 3), 123, dtype=np.uint8)
        image = prepare_training_image(frame, RGB_MODE, 16)

        self.assertEqual(image.shape, (16, 16, 3))
        self.assertTrue(np.all(image == 123))

    def test_foreground_mode_saves_the_full_binary_camera_mask(self):
        rng = np.random.default_rng(42)
        previous = rng.integers(0, 256, (160, 160), dtype=np.uint8)
        current = cv2.warpAffine(
            previous, np.float32([[1, 0, 4], [0, 1, 0]]), (160, 160)
        )
        previous_frame = cv2.cvtColor(previous, cv2.COLOR_GRAY2BGR)
        current_frame = cv2.cvtColor(current, cv2.COLOR_GRAY2BGR)
        extractor = TrackedForegroundExtractor()
        expected_extractor = TrackedForegroundExtractor()
        extractor.extract(previous_frame)
        expected_extractor.extract(previous_frame)

        image = prepare_training_image(
            current_frame, FOREGROUND_MODE, 32, extractor
        )
        _, full_mask, _, _ = expected_extractor.extract(current_frame)
        expected_mask = cv2.resize(
            full_mask, (32, 32), interpolation=cv2.INTER_NEAREST
        )
        expected = cv2.cvtColor(expected_mask, cv2.COLOR_GRAY2BGR)

        self.assertEqual(image.shape, (32, 32, 3))
        self.assertGreater(np.count_nonzero(image), 0)
        self.assertTrue(set(np.unique(image)).issubset({0, 255}))
        np.testing.assert_array_equal(image, expected)

    def test_label_is_kept_in_one_safe_directory(self):
        self.assertEqual(normalize_label(" Person "), "Person")
        self.assertEqual(normalize_label("person/nah"), "person_nah")
        with self.assertRaises(ValueError):
            normalize_label("   ")

    def test_jpeg_is_written_and_readable(self):
        directory = Path(__file__).parent / "runtime_tmp" / "recorder"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "bild.jpg"
        try:
            save_jpeg(path, np.full((16, 16, 3), 200, dtype=np.uint8))
            decoded = cv2.imread(str(path))
        finally:
            path.unlink(missing_ok=True)

        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (16, 16, 3))

    def test_png_keeps_a_motion_mask_binary(self):
        directory = Path(__file__).parent / "runtime_tmp" / "recorder"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "maske.png"
        mask = np.zeros((16, 16, 3), dtype=np.uint8)
        mask[4:12, 6:10] = 255
        try:
            save_png(path, mask)
            decoded = cv2.imread(str(path))
        finally:
            path.unlink(missing_ok=True)

        np.testing.assert_array_equal(decoded, mask)


if __name__ == "__main__":
    unittest.main()
