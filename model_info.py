"""Inspect the project's PyTorch models and create readable architecture reports.

The functions in this module can be imported as a small library or used from the
command line, for example: ``python model_info.py googlenet --classes 10``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from model import AlexNet, BasicConv2d, GoogLeNet, ProkrastCNN


MODEL_CLASSES = {
    "prokrastcnn": ProkrastCNN,
    "alexnet": AlexNet,
    "googlenet": GoogLeNet,
}

ARCHITECTURE_DETAILS = {
    "ProkrastCNN": {
        "family": "Compact convolutional neural network",
        "introduced": "Project baseline",
        "description": (
            "Three convolution stages followed by global average pooling and "
            "a linear classifier."
        ),
        "characteristics": (
            "small parameter count",
            "adaptive pooling",
            "suited to quick baseline experiments",
        ),
    },
    "AlexNet": {
        "family": "Convolutional neural network",
        "introduced": "2012",
        "description": (
            "Five convolution layers extract image features; three fully "
            "connected layers perform classification."
        ),
        "characteristics": (
            "large early convolution kernels",
            "ReLU activations",
            "max pooling",
            "dropout in the classifier",
        ),
    },
    "GoogLeNet": {
        "family": "Inception convolutional neural network",
        "introduced": "2014",
        "description": (
            "Nine Inception blocks process features through parallel 1x1, "
            "3x3, 5x5 and pooling branches."
        ),
        "characteristics": (
            "parallel multi-scale feature extraction",
            "1x1 channel reduction",
            "global average pooling",
            "single classification output without auxiliary heads",
        ),
    },
}


@dataclass(frozen=True)
class LayerInfo:
    """Information recorded for one leaf module during a forward pass."""

    name: str
    layer_type: str
    output_shape: str
    parameters: int
    trainable_parameters: int


def available_models() -> tuple[str, ...]:
    """Return the model names accepted by :func:`create_model`."""

    return tuple(MODEL_CLASSES)


def create_model(name: str, number_of_classes: int) -> nn.Module:
    """Create a project model by a case-insensitive architecture name."""

    normalized_name = name.lower().replace("-", "").replace("_", "")
    try:
        model_class = MODEL_CLASSES[normalized_name]
    except KeyError as error:
        choices = ", ".join(available_models())
        raise ValueError(f"Unknown model {name!r}. Available models: {choices}") from error
    return model_class(number_of_classes)


def architecture_details(model: nn.Module) -> dict[str, Any]:
    """Return descriptive metadata for one of the project architectures."""

    name = model.__class__.__name__
    details = ARCHITECTURE_DETAILS.get(name, {})
    return {"name": name, **details}


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable


def model_state_size_bytes(model: nn.Module) -> int:
    """Estimate storage used by parameters and persistent model buffers."""

    tensors = list(model.parameters()) + list(model.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _output_shape(output: Any) -> str:
    if isinstance(output, torch.Tensor):
        return str(tuple(output.shape))
    if isinstance(output, (list, tuple)):
        return "[" + ", ".join(_output_shape(item) for item in output) + "]"
    if isinstance(output, dict):
        return "{" + ", ".join(
            f"{key}: {_output_shape(value)}" for key, value in output.items()
        ) + "}"
    return type(output).__name__


def summarize_layers(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 128, 128),
) -> list[LayerInfo]:
    """Run a dummy input and describe every leaf module's output and parameters."""

    if len(input_shape) != 4 or any(dimension < 1 for dimension in input_shape):
        raise ValueError("input_shape must contain four positive dimensions")

    layers: list[LayerInfo] = []
    hooks = []

    def create_hook(name: str):
        def record(module: nn.Module, _inputs, output):
            parameters = tuple(module.parameters(recurse=False))
            layers.append(
                LayerInfo(
                    name=name,
                    layer_type=module.__class__.__name__,
                    output_shape=_output_shape(output),
                    parameters=sum(parameter.numel() for parameter in parameters),
                    trainable_parameters=sum(
                        parameter.numel()
                        for parameter in parameters
                        if parameter.requires_grad
                    ),
                )
            )

        return record

    for name, module in model.named_modules():
        if name and not any(module.children()):
            hooks.append(module.register_forward_hook(create_hook(name)))

    first_parameter = next(model.parameters(), None)
    device = first_parameter.device if first_parameter is not None else torch.device("cpu")
    dtype = first_parameter.dtype if first_parameter is not None else torch.float32
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            model(torch.zeros(input_shape, device=device, dtype=dtype))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    return layers


def _format_table(layers: list[LayerInfo]) -> str:
    headings = ("#", "Module", "Type", "Output shape", "Parameters", "Trainable")
    rows = [
        (
            str(index),
            layer.name,
            layer.layer_type,
            layer.output_shape,
            f"{layer.parameters:,}",
            f"{layer.trainable_parameters:,}",
        )
        for index, layer in enumerate(layers, start=1)
    ]
    widths = [
        max(len(headings[column]), *(len(row[column]) for row in rows))
        for column in range(len(headings))
    ]

    def format_row(row):
        return "  ".join(value.ljust(width) for value, width in zip(row, widths))

    separator = "  ".join("-" * width for width in widths)
    return "\n".join((format_row(headings), separator, *(format_row(row) for row in rows)))


def format_model_report(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 128, 128),
) -> str:
    """Create a complete text report containing architecture and layer details."""

    details = architecture_details(model)
    layers = summarize_layers(model, input_shape)
    total_parameters, trainable_parameters = parameter_counts(model)
    size_mib = model_state_size_bytes(model) / (1024 ** 2)
    characteristics = details.get("characteristics", ())
    final_output = layers[-1].output_shape if layers else "unknown"

    overview = [
        f"Model: {details['name']}",
        f"Family: {details.get('family', 'Unknown')}",
        f"Introduced: {details.get('introduced', 'Unknown')}",
        f"Description: {details.get('description', 'No description available.')}",
        f"Characteristics: {', '.join(characteristics) or 'Unknown'}",
        f"Input shape: {input_shape}",
        f"Output shape: {final_output}",
        f"Total parameters: {total_parameters:,}",
        f"Trainable parameters: {trainable_parameters:,}",
        f"Estimated state size: {size_mib:.2f} MiB",
    ]
    return (
        "\n".join(overview)
        + "\n\nArchitecture\n------------\n"
        + str(model)
        + "\n\nLayer summary\n-------------\n"
        + _format_table(layers)
    )


def print_model_report(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 128, 128),
) -> None:
    """Print :func:`format_model_report` to standard output."""

    print(format_model_report(model, input_shape))


def _trace_model(model: nn.Module, input_shape: tuple[int, int, int, int]):
    """Create a compact FX graph while keeping BasicConv2d as one visual node."""

    from torch.fx import GraphModule, Tracer
    from torch.fx.passes.shape_prop import ShapeProp

    class ArchitectureTracer(Tracer):
        def is_leaf_module(self, module, qualified_name):
            if isinstance(module, BasicConv2d):
                return True
            return super().is_leaf_module(module, qualified_name)

    first_parameter = next(model.parameters(), None)
    device = first_parameter.device if first_parameter is not None else torch.device("cpu")
    dtype = first_parameter.dtype if first_parameter is not None else torch.float32
    was_training = model.training
    try:
        model.eval()
        tracer = ArchitectureTracer()
        graph = tracer.trace(model)
        traced_model = GraphModule(model, graph)
        ShapeProp(traced_model).propagate(
            torch.zeros(input_shape, device=device, dtype=dtype)
        )
    finally:
        model.train(was_training)
    return traced_model


def _diagram_node_label(node, traced_model) -> tuple[str, str]:
    """Return the visible label and color category for an FX node."""

    tensor_meta = node.meta.get("tensor_meta")
    shape = getattr(tensor_meta, "shape", None)
    shape_text = "×".join(str(value) for value in shape) if shape else ""

    if node.op == "placeholder":
        return f"INPUT\n{shape_text}", "input"
    if node.op == "output":
        return f"OUTPUT\n{shape_text}", "output"
    if node.op == "call_function":
        function_name = getattr(node.target, "__name__", str(node.target))
        label = "CONCAT" if function_name == "cat" else function_name.upper()
        return f"{label}\n{shape_text}", "merge"

    module = traced_model.get_submodule(str(node.target))
    path = str(node.target)
    short_path = path.replace("inception", "I").replace("branch", "B")
    short_path = short_path.replace("features.", "L").replace("classifier.", "FC")

    if isinstance(module, BasicConv2d):
        kernel = "×".join(str(value) for value in module.conv.kernel_size)
        operation = f"Conv {kernel} · {module.conv.out_channels}"
        category = "convolution"
    elif isinstance(module, nn.Conv2d):
        kernel = "×".join(str(value) for value in module.kernel_size)
        operation = f"Conv {kernel} · {module.out_channels}"
        category = "convolution"
    elif isinstance(module, (nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
        operation = "Global avg pool" if isinstance(
            module, nn.AdaptiveAvgPool2d
        ) else "Max pool"
        category = "pooling"
    elif isinstance(module, nn.Linear):
        operation = f"Linear · {module.out_features}"
        category = "linear"
    else:
        operation = module.__class__.__name__
        category = "other"

    return f"{short_path}\n{operation}\n{shape_text}", category


def save_architecture_diagram(
    model: nn.Module,
    output_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 128, 128),
    dpi: int = 160,
) -> Path:
    """Render a model's real execution graph as a PNG, SVG or PDF image.

    Parallel paths such as the four branches of every GoogLeNet Inception block
    are derived from the model with ``torch.fx`` and remain visible in the image.
    """

    if len(input_shape) != 4 or any(dimension < 1 for dimension in input_shape):
        raise ValueError("input_shape must contain four positive dimensions")
    output_path = Path(output_path)
    if output_path.suffix.lower() not in {".png", ".svg", ".pdf"}:
        raise ValueError("diagram output must use a .png, .svg or .pdf extension")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    traced_model = _trace_model(model, input_shape)
    all_nodes = list(traced_model.graph.nodes)
    skipped_types = (nn.ReLU, nn.Dropout, nn.Flatten)

    def is_visible(node):
        if node.op in {"placeholder", "output"}:
            return True
        if node.op == "call_function":
            return getattr(node.target, "__name__", "") == "cat"
        if node.op == "call_module":
            return not isinstance(
                traced_model.get_submodule(str(node.target)), skipped_types
            )
        return False

    visible_nodes = [node for node in all_nodes if is_visible(node)]
    visible_set = set(visible_nodes)

    def visible_inputs(node):
        found = set()
        pending = list(node.all_input_nodes)
        while pending:
            candidate = pending.pop()
            if candidate in visible_set:
                found.add(candidate)
            else:
                pending.extend(candidate.all_input_nodes)
        return found

    parents = {node: visible_inputs(node) for node in visible_nodes}
    depth = {}
    for node in visible_nodes:
        depth[node] = 0 if not parents[node] else 1 + max(
            depth[parent] for parent in parents[node]
        )

    columns = {}
    for node in visible_nodes:
        columns.setdefault(depth[node], []).append(node)

    max_rows = max(len(nodes) for nodes in columns.values())
    positions = {}
    x_spacing, y_spacing = 2.3, 1.65
    for column, nodes in columns.items():
        center = (len(nodes) - 1) / 2
        for row, node in enumerate(nodes):
            positions[node] = (column * x_spacing, (center - row) * y_spacing)

    number_of_columns = max(columns) + 1
    figure_width = max(12.0, number_of_columns * 1.65)
    figure_height = max(5.5, max_rows * 1.65 + 3.0)
    figure, axes = plt.subplots(figsize=(figure_width, figure_height))
    figure.patch.set_facecolor("#f6f8fb")
    axes.set_facecolor("#f6f8fb")
    axes.axis("off")

    colors = {
        "input": ("#e8eaf6", "#3949ab"),
        "output": ("#ede7f6", "#6a1b9a"),
        "convolution": ("#e3f2fd", "#1976d2"),
        "pooling": ("#fff3e0", "#ef6c00"),
        "linear": ("#fce4ec", "#c2185b"),
        "merge": ("#e8f5e9", "#388e3c"),
        "other": ("#eceff1", "#546e7a"),
    }
    node_width, node_height = 1.85, 0.92

    for target, target_parents in parents.items():
        target_x, target_y = positions[target]
        for source in target_parents:
            source_x, source_y = positions[source]
            arrow = FancyArrowPatch(
                (source_x + node_width / 2, source_y),
                (target_x - node_width / 2, target_y),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.8,
                color="#78909c",
                connectionstyle="arc3,rad=0.0",
                zorder=1,
            )
            axes.add_patch(arrow)

    for node in visible_nodes:
        label, category = _diagram_node_label(node, traced_model)
        x_position, y_position = positions[node]
        fill, border = colors[category]
        box = FancyBboxPatch(
            (x_position - node_width / 2, y_position - node_height / 2),
            node_width,
            node_height,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            facecolor=fill,
            edgecolor=border,
            linewidth=1.2,
            zorder=2,
        )
        axes.add_patch(box)
        axes.text(
            x_position,
            y_position,
            label,
            ha="center",
            va="center",
            fontsize=6.5,
            color="#263238",
            linespacing=1.25,
            zorder=3,
        )

    total_parameters, trainable_parameters = parameter_counts(model)
    title = f"{model.__class__.__name__} architecture"
    subtitle = (
        f"Input {input_shape}  ·  {total_parameters:,} parameters  ·  "
        f"{trainable_parameters:,} trainable"
    )
    figure.suptitle(title, fontsize=16, fontweight="bold", color="#263238", y=0.97)
    axes.set_title(subtitle, fontsize=9, color="#546e7a", pad=18)

    legend_items = [
        Patch(facecolor=colors[key][0], edgecolor=colors[key][1], label=label)
        for key, label in (
            ("convolution", "Convolution"),
            ("pooling", "Pooling"),
            ("merge", "Branch merge"),
            ("linear", "Classifier"),
        )
    ]
    axes.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    axes.set_xlim(-1.3, (number_of_columns - 1) * x_spacing + 1.3)
    vertical_limit = max(2.0, max_rows * y_spacing / 2 + 0.8)
    axes.set_ylim(-vertical_limit, vertical_limit)
    figure.subplots_adjust(left=0.015, right=0.985, top=0.84, bottom=0.17)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Show a PyTorch model architecture")
    parser.add_argument("model", help="prokrastcnn, alexnet or googlenet")
    parser.add_argument("--classes", type=int, default=10, help="number of output classes")
    parser.add_argument("--image-size", type=int, default=128, help="square input size")
    parser.add_argument("--batch-size", type=int, default=1, help="dummy batch size")
    parser.add_argument(
        "--diagram",
        type=Path,
        help="write a graphical architecture diagram (.png, .svg or .pdf)",
    )
    parser.add_argument(
        "--diagram-only",
        action="store_true",
        help="skip the console report when writing a diagram",
    )
    arguments = parser.parse_args()

    if arguments.diagram_only and not arguments.diagram:
        parser.error("--diagram-only requires --diagram")

    try:
        network = create_model(arguments.model, arguments.classes)
        input_shape = (
            arguments.batch_size,
            3,
            arguments.image_size,
            arguments.image_size,
        )
        if arguments.diagram:
            saved_path = save_architecture_diagram(
                network, arguments.diagram, input_shape
            )
            print(f"Architecture diagram: {saved_path}")
        if not arguments.diagram_only:
            print_model_report(network, input_shape)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
