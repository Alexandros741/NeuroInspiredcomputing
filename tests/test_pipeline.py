"""Run with: python -m unittest discover -s tests -v."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from camera import (
    PersistentBoxTracker,
    calculate_motion,
    classify_frame,
    cluster_flow_pixels,
    update_cluster_max,
)
from classifier import Classifier, IMAGENET_MEAN, IMAGENET_STD, uses_imagenet_labels
from config import TrainingConfig
from data import create_data_loaders
from export import export_checkpoint, export_from_args
from model import AlexNet, GoogLeNet, ProkrastCNN, create_model as create_training_model
from model_info import (
    create_model,
    format_model_report,
    save_architecture_diagram,
    summarize_layers,
)
from train import train


class PipelineTests(unittest.TestCase):
    def test_export_checkpoint_accepts_a_custom_output_name(self):
        models_dir = Path(__file__).parent / "runtime_tmp" / "named_export"
        models_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = models_dir / "rgb.pt"
        checkpoint_path.touch()
        expected_output = models_dir / "people-at-setup.onnx"

        with patch("export.export_onnx", return_value=expected_output) as mocked:
            result = export_checkpoint(
                "rgb", "people-at-setup", models_dir=models_dir
            )

        self.assertEqual(result, expected_output)
        mocked.assert_called_once_with(checkpoint_path, expected_output)

    def test_export_without_arguments_still_exports_every_checkpoint(self):
        models_dir = Path(__file__).parent / "runtime_tmp" / "export_all"
        with patch("export.export_all", return_value=[]) as mocked:
            self.assertEqual(export_from_args([], models_dir=models_dir), [])
        mocked.assert_called_once_with(models_dir)

    def test_model_info_builds_architecture_report(self):
        network = create_model("prokrast_cnn", 3)
        layers = summarize_layers(network, (2, 3, 32, 32))
        report = format_model_report(network, (2, 3, 32, 32))

        self.assertIsInstance(network, ProkrastCNN)
        self.assertEqual(layers[-1].output_shape, "(2, 3)")
        self.assertIn("Architecture", report)
        self.assertIn("Total parameters: 93,635", report)
        self.assertIn("Conv2d", report)

    def test_model_info_saves_graphical_architecture(self):
        output_path = Path(__file__).parent / "runtime_tmp" / "architecture.png"
        saved_path = save_architecture_diagram(
            ProkrastCNN(3), output_path, (1, 3, 32, 32), dpi=80
        )

        self.assertEqual(saved_path, output_path)
        self.assertTrue(output_path.is_file())
        self.assertGreater(output_path.stat().st_size, 1_000)

    def test_additional_model_architectures_return_class_logits(self):
        images = torch.zeros(2, 3, 64, 64)
        for model_class in (AlexNet, GoogLeNet):
            with self.subTest(model=model_class.__name__), torch.no_grad():
                logits = model_class(3).eval()(images)
                self.assertEqual(tuple(logits.shape), (2, 3))

    def test_training_model_factory_sets_alexnet_output_count(self):
        network = create_training_model("alexnet", 2).eval()
        with torch.no_grad():
            logits = network(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(logits.shape), (1, 2))

    def test_flow_distinguishes_stationary_and_translated_texture(self):
        import cv2
        image = np.random.default_rng(42).integers(0, 256, (160, 160), dtype=np.uint8)
        mask, visualization = calculate_motion(image, image)
        self.assertEqual(np.count_nonzero(mask), 0)
        self.assertEqual(visualization.shape, (160, 160, 3))
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, 0]]), (160, 160))
        mask, _ = calculate_motion(image, shifted)
        self.assertGreater(np.mean(mask[20:-20, 20:-20] > 0), 0.8)

    def test_flow_vector_clusters_create_min_max_boxes(self):
        flow = np.zeros((80, 120, 2), dtype=np.float32)
        mask = np.zeros((80, 120), dtype=np.uint8)
        mask[10:30, 5:25] = 255
        flow[10:30, 5:25] = (3.1, 0.2)
        flow[10:30, 15:25] = (3.4, -0.2)
        mask[40:70, 60:100] = 255
        flow[40:70, 60:100] = (-3.0, 0.1)

        clusters = cluster_flow_pixels(
            flow, mask, threshold=1.0, min_cluster_pixels=100
        )
        self.assertEqual(
            sorted(cluster["box"] for cluster in clusters),
            [(5, 10, 24, 29), (60, 40, 99, 69)],
        )

    def test_cluster_max_keeps_largest_cluster_in_spatial_range(self):
        cluster_max = []
        small = {"motion": (3.0, 0.0), "pixels": 100, "box": (0, 0, 9, 9)}
        smaller = {"motion": (-4.0, 2.0), "pixels": 80, "box": (8, 4, 15, 11)}
        larger = {"motion": (0.0, -5.0), "pixels": 150, "box": (7, 0, 21, 14)}
        different = {"motion": (-3.0, 0.0), "pixels": 90, "box": (60, 0, 68, 9)}

        for cluster in (small, smaller, larger, different):
            update_cluster_max(cluster_max, cluster, threshold=2)

        self.assertEqual(len(cluster_max), 2)
        self.assertIs(cluster_max[0]["cluster"], larger)
        self.assertIs(cluster_max[1]["cluster"], different)
        self.assertEqual(cluster_max[0]["min"], (5, -2))
        self.assertEqual(cluster_max[0]["max"], (23, 16))

    def test_tracker_keeps_static_box_and_reactivates_same_id(self):
        tracker = PersistentBoxTracker(match_threshold=10)
        first_cluster = {
            "box": (10, 10, 30, 30),
            "motion": (3.0, 0.0),
            "pixels": 200,
        }
        first_track = tracker.update([first_cluster])[0]
        object_id = first_track["id"]

        static_track = tracker.update([])[0]
        self.assertEqual(static_track["box"], (10, 10, 30, 30))
        self.assertEqual(static_track["frames_without_motion"], 1)

        moved_cluster = {
            "box": (18, 10, 38, 30),
            "motion": (2.5, 0.0),
            "pixels": 210,
        }
        reactivated_track = tracker.update([moved_cluster])[0]
        self.assertEqual(reactivated_track["id"], object_id)
        self.assertEqual(reactivated_track["box"], moved_cluster["box"])
        self.assertEqual(reactivated_track["frames_without_motion"], 0)

    def test_camera_frame_is_sent_to_classifier(self):
        class FakeClassifier:
            def predict(self, frame):
                self.frame = frame
                return {"objects": "kitchen/cup"}

        frame = np.zeros((10, 12, 3), dtype=np.uint8)
        classifier = FakeClassifier()
        self.assertEqual(
            classify_frame(frame, classifier), {"objects": "kitchen/cup"}
        )
        self.assertIs(classifier.frame, frame)

    def test_multiple_models_return_one_label_each(self):
        class FakeSession:
            def __init__(self, logits):
                self.logits = np.array([logits], dtype=np.float32)

            def run(self, _outputs, inputs):
                self.input = inputs["images"]
                return [self.logits]

        classifier = Classifier.__new__(Classifier)
        classifier.models = [
            {
                "name": "objects", "session": FakeSession([0.1, 0.9]),
                "input": "images", "image_size": 16,
                "labels": ["cup", "phone"],
            },
            {
                "name": "activity", "session": FakeSession([0.8, 0.2]),
                "input": "images", "image_size": 8,
                "labels": ["idle", "working"],
            },
        ]
        labels = classifier.predict(np.zeros((20, 30, 3), dtype=np.uint8))
        self.assertEqual(
            labels,
            {"objects": "phone (69.0%)", "activity": "idle (64.6%)"},
        )
        self.assertEqual(classifier.models[0]["session"].input.shape, (1, 3, 16, 16))
        self.assertEqual(classifier.models[1]["session"].input.shape, (1, 3, 8, 8))

    def test_imagenet_model_receives_normalized_tensor(self):
        class FakeSession:
            def run(self, _outputs, inputs):
                self.input = inputs["images"]
                return [np.array([[1.0, 0.0]], dtype=np.float32)]

        labels = ["n01440764 tench"] + ["unused"] * 998 + ["n15075141 tissue"]
        self.assertTrue(uses_imagenet_labels(labels))
        session = FakeSession()
        classifier = Classifier.__new__(Classifier)
        classifier.models = [{
            "name": "alexnet", "session": session, "input": "images",
            "image_size": 4, "labels": ["first", "second"], "imagenet": True,
        }]

        classifier.predict(np.zeros((4, 4, 3), dtype=np.uint8))

        expected = (np.zeros((1, 3, 4, 4), dtype=np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        np.testing.assert_allclose(session.input, expected)

    def test_training_split_checkpoint_and_reload(self):
        root = Path(__file__).parent / "runtime_tmp"
        rng = np.random.default_rng(42)
        for name in ("kitchen/cup", "office/phone"):
            folder = root / "data" / name
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(4):
                pixels = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{index}.png")
        config = TrainingConfig(
            dataset_dir=root / "data", output_dir=root / "models",
            image_size=16, epochs=1, batch_size=4,
        )
        training, validation, names = create_data_loaders(config)
        repeated_training, repeated_validation, _ = create_data_loaders(config)
        self.assertEqual(names, ["kitchen/cup", "office/phone"])
        self.assertEqual(training.dataset.indices, repeated_training.dataset.indices)
        self.assertEqual(validation.dataset.indices, repeated_validation.dataset.indices)
        training_set = set(training.dataset.indices)
        validation_set = set(validation.dataset.indices)
        self.assertFalse(training_set & validation_set)
        self.assertEqual(training_set | validation_set, set(range(8)))
        targets = training.dataset.dataset.targets
        self.assertEqual({targets[i] for i in training_set}, {0, 1})
        self.assertEqual({targets[i] for i in validation_set}, {0, 1})

        checkpoint_path = train(config)
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        self.assertEqual(checkpoint["architecture"], "prokrastcnn")
        self.assertEqual(checkpoint["class_names"], names)
        network = ProkrastCNN(len(names)).eval()
        network.load_state_dict(checkpoint["model_state_dict"])
        with torch.no_grad():
            logits = network(torch.zeros(2, 3, 16, 16))
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue((config.output_dir / "data.training.csv").is_file())
        self.assertTrue((config.output_dir / "data.training.png").is_file())


if __name__ == "__main__":
    unittest.main()
