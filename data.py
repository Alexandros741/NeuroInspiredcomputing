"""Load images from hierarchical class folders and split every class safely."""

import torch
from PIL import Image
import random
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from config import TrainingConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class HierarchicalImageDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        paths = sorted(
            path for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No images found in dataset: {root}")

        self.classes = sorted({
            path.parent.relative_to(root).as_posix() for path in paths
        })
        class_to_index = {name: index for index, name in enumerate(self.classes)}
        self.samples = [
            (path, class_to_index[path.parent.relative_to(root).as_posix()])
            for path in paths
        ]
        self.targets = [target for _, target in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)
        return image, target
    
    
class AddGaussianNoise:
    def __init__(self, std=0.03):
        self.std = std

    def __call__(self, image):
        noise = torch.randn_like(image) * self.std
        return (image + noise).clamp(0.0, 1.0)

class AddSaltPepperNoise:
    def __init__(self, amount=0.01):
        self.amount = amount

    def __call__(self, image):
        output = image.clone()
        random_values = torch.rand_like(image[:1])

        salt = random_values < self.amount / 2
        pepper = random_values > 1 - self.amount / 2

        # Apply the same noisy pixels to every color channel.
        output = torch.where(salt.expand_as(output), 1.0, output)
        output = torch.where(pepper.expand_as(output), 0.0, output)
        return output
    
    
class TransformedSubset(Dataset):

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, target = self.dataset[self.indices[index]]

        if self.transform is not None:
            image = self.transform(image)

        return image, target


def create_data_loaders(config: TrainingConfig):
    if not config.dataset_dir.is_dir():
        raise ValueError(
            f"Dataset not found: {config.dataset_dir}. "
            "Expected one subfolder per class containing images."
        )

    training_transform = transforms.Compose([
        transforms.Resize(
            (config.image_size, config.image_size),
            interpolation=InterpolationMode.BILINEAR,
        ),

        # Geometry
        transforms.RandomRotation(
            degrees=20,
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(p=0.5),

        # Color augmentation
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
        ),
        transforms.RandomGrayscale(p=0.05),

        transforms.ToTensor(),


        #RandomChannelShuffle(probability=0.1),

        # Pick one noise type, applied with probability 0.3
        transforms.RandomApply([
            transforms.RandomChoice([
                AddGaussianNoise(std=0.03),
                AddSaltPepperNoise(amount=0.01),
            ])
        ], p=0.3),
    ])

    validation_transform = transforms.Compose([
        transforms.Resize(
            (config.image_size, config.image_size),
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
    ])

    # The base dataset must return an untransformed PIL image when
    # transform=None.
    dataset = HierarchicalImageDataset(
        config.dataset_dir,
        transform=None,
    )

    generator = torch.Generator().manual_seed(config.random_seed)
    training_indices = []
    validation_indices = []

    for class_index, class_name in enumerate(dataset.classes):
        indices = [
            index
            for index, target in enumerate(dataset.targets)
            if target == class_index
        ]

        if len(indices) < 2:
            raise ValueError(
                f"Class {class_name!r} needs at least two images"
            )

        order = torch.randperm(
            len(indices),
            generator=generator,
        ).tolist()

        indices = [indices[index] for index in order]

        validation_count = min(
            len(indices) - 1,
            max(
                1,
                round(len(indices) * config.validation_fraction),
            ),
        )

        validation_indices.extend(indices[:validation_count])
        training_indices.extend(indices[validation_count:])

    training_dataset = TransformedSubset(
        dataset,
        training_indices,
        training_transform,
    )
    validation_dataset = TransformedSubset(
        dataset,
        validation_indices,
        validation_transform,
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    return training_loader, validation_loader, dataset.classes
