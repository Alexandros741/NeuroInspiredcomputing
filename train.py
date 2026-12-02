import csv
import time
from dataclasses import replace

import torch
from torch import nn

from config import DATASETS_DIR, MODELS_DIR, TrainingConfig
from data import create_data_loaders
from model import create_model


from datetime import datetime
import pytz



def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(network, loader, loss_function, device, optimizer=None):
    training = optimizer is not None
    network.train(training)
    total_loss, correct, samples = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = network(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            samples += labels.size(0)
    return total_loss / samples, correct / samples


def train(config: TrainingConfig, model_name=None, architecture="prokrastcnn"):
    
    torch.manual_seed(config.random_seed)
    training_loader, validation_loader, class_names = create_data_loaders(config)
    device = select_device()
    architecture = architecture.lower()
    network = create_model(architecture, len(class_names)).to(device)
    loss_function = nn.CrossEntropyLoss()
    
    
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    model_name = model_name or config.dataset_dir.name
    checkpoint_path = config.output_dir / f"{model_name}.pt"
    best_loss = float("inf")
    epochs_without_improvement = 0
    history = []
    started_at = time.perf_counter()
    print(
        f"Architecture: {architecture} | Device: {device} | "
        f"Classes ({len(class_names)} outputs): {class_names}"
    )

    for epoch in range(1, config.epochs + 1):
        training_loss, training_accuracy = run_epoch(
            network, training_loader, loss_function, device, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            network, validation_loader, loss_function, device
        )
        scheduler.step(validation_loss)
        history.append((epoch, training_loss, training_accuracy,
                        validation_loss, validation_accuracy))
        if validation_loss < best_loss - config.early_stopping_min_delta:
            best_loss = validation_loss
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": network.state_dict(),
                "class_names": class_names,
                "image_size": config.image_size,
                "architecture": architecture,
                "epoch": epoch,
                "validation_loss": validation_loss,
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1
        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"Train loss: {training_loss:.4f}, accuracy: {training_accuracy:.2%} | "
            f"Validation loss: {validation_loss:.4f}, accuracy: {validation_accuracy:.2%}"
        )
        if epochs_without_improvement >= config.early_stopping_patience:
            print("Early stopping")
            break

    with (config.output_dir / f"{model_name}.training.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "training_loss", "training_accuracy",
                         "validation_loss", "validation_accuracy"))
        writer.writerows(history)

    # Save a plot without requiring a desktop window during training.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots()
    axes.plot([row[0] for row in history], [row[1] for row in history], label="Training")
    axes.plot([row[0] for row in history], [row[3] for row in history], label="Validation")
    axes.set(xlabel="Epoch", ylabel="Loss")
    axes.legend()
    figure.tight_layout()
    t = datetime.now(pytz.utc)
    figure.savefig(config.output_dir / f"{model_name}.{t.strftime('%Y-%m-%d_%H-%M-%S')}.training.png")
    plt.close(figure)
    print(f"Best checkpoint: {checkpoint_path} | {time.perf_counter() - started_at:.1f}s")
    return checkpoint_path


def train_all(
    dataset_root=DATASETS_DIR,
    output_dir=MODELS_DIR,
    architecture="prokrastcnn",
):
    """Train one model for every direct child folder of ``dataset_root``."""
    if not dataset_root.is_dir():
        raise ValueError(f"Dataset root not found: {dataset_root}")
    datasets = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if not datasets:
        raise ValueError(f"No model datasets found in: {dataset_root}")
    defaults = TrainingConfig()
    return [
        train(
            replace(defaults, dataset_dir=dataset, output_dir=output_dir),
            model_name=dataset.name,
            architecture=architecture,
        )
        for dataset in datasets
    ]


def main():
    train_all()


if __name__ == "__main__":
    main()
