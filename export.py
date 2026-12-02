"""Export one or all training checkpoints to ONNX."""

import sys
from pathlib import Path

import torch

from config import MODELS_DIR
from model import create_model


def export_onnx(checkpoint_path: Path, output_path=None):
    output_path = output_path or checkpoint_path.with_suffix(".onnx")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture")
    # Continue to support checkpoints created before architecture selection existed.
    if architecture == "ProkrastCNN-baseline-v1":
        architecture = "prokrastcnn"
    if not architecture:
        raise ValueError("Checkpoint does not contain an architecture")
    class_names = checkpoint["class_names"]
    image_size = checkpoint["image_size"]
    network = create_model(architecture, len(class_names))
    network.load_state_dict(checkpoint["model_state_dict"])
    network.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        network, (torch.zeros(1, 3, image_size, image_size),),
        f=str(output_path), input_names=["images"], output_names=["logits"],
        # The Dynamo exporter supports AlexNet's 3x3 -> 6x6 adaptive pooling
        # at the project's 128x128 input size; the legacy exporter does not.
        opset_version=18, dynamo=True, verbose=False, external_data=False,
    )
    output_path.with_suffix(".labels.txt").write_text(
        "\n".join(class_names) + "\n", encoding="utf-8"
    )
    print(f"ONNX model: {output_path}")
    return output_path


def export_all(models_dir=MODELS_DIR):
    checkpoints = sorted(models_dir.glob("*.pt"))
    if not checkpoints:
        raise ValueError(f"No checkpoints found in: {models_dir}")
    return [export_onnx(checkpoint) for checkpoint in checkpoints]


def export_checkpoint(checkpoint_name, output_name=None, models_dir=MODELS_DIR):
    """Export one checkpoint, optionally using a different output filename."""
    checkpoint_path = Path(checkpoint_name)
    if checkpoint_path.suffix.lower() != ".pt":
        checkpoint_path = checkpoint_path.with_name(checkpoint_path.name + ".pt")
    if not checkpoint_path.is_absolute():
        checkpoint_path = models_dir / checkpoint_path
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")

    output_path = None
    if output_name:
        output_path = Path(output_name)
        if output_path.suffix.lower() != ".onnx":
            output_path = output_path.with_name(output_path.name + ".onnx")
        if not output_path.is_absolute():
            output_path = models_dir / output_path

    return export_onnx(checkpoint_path, output_path)


def export_from_args(arguments, models_dir=MODELS_DIR):
    """Run the export command from zero, one, or two positional arguments."""
    if len(arguments) > 2:
        raise SystemExit(
            "Use: python main.py export [checkpoint-name [output-name]]"
        )
    if not arguments:
        return export_all(models_dir)
    output_name = arguments[1] if len(arguments) == 2 else None
    return export_checkpoint(arguments[0], output_name, models_dir)


def main():
    export_from_args(sys.argv[1:])


if __name__ == "__main__":
    main()
