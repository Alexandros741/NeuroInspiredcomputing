"""Small ONNX pipeline which automatically connects every exported model."""

import cv2
import numpy as np

from config import MODELS_DIR


IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)[None, :, None, None]
IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)[None, :, None, None]


def uses_imagenet_labels(labels):
    """Recognize the standard 1,000 ImageNet WordNet labels."""
    return (
        len(labels) == 1000
        and labels[0].startswith("n01440764 ")
        and labels[-1].startswith("n15075141 ")
    )


class Classifier:
    def __init__(self, models_dir=MODELS_DIR):
        import onnxruntime as ort

        self.models = []
        for path in sorted(models_dir.glob("*.onnx")):
            labels_path = path.with_suffix(".labels.txt")
            if not labels_path.is_file():
                raise ValueError(f"Labels missing for model: {path}")
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            model_input = session.get_inputs()[0]
            image_size = int(model_input.shape[-1])
            labels = labels_path.read_text(encoding="utf-8").splitlines()
            self.models.append({
                "name": path.stem,
                "session": session,
                "input": model_input.name,
                "image_size": image_size,
                "labels": labels,
                "imagenet": uses_imagenet_labels(labels),
            })

    def __len__(self):
        return len(self.models)

    def predict(self, frame):
        labels = {}
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for model in self.models:
            resized = cv2.resize(rgb, (model["image_size"], model["image_size"]))
            tensor = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            if model.get("imagenet", False):
                tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
            logits = model["session"].run(None, {model["input"]: tensor})[0][0]
            shifted_logits = logits - np.max(logits)
            probabilities = np.exp(shifted_logits)
            probabilities /= np.sum(probabilities)

            predicted_index = int(np.argmax(probabilities))
            predicted_label = model["labels"][predicted_index]
            confidence = float(probabilities[predicted_index]) * 100
            labels[model["name"]] = f"{predicted_label} ({confidence:.1f}%)"
        return labels
