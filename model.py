"""CNN architectures available for training and export."""

import torch
from torch import nn


def _validate_number_of_classes(number_of_classes: int):
    if number_of_classes < 1:
        raise ValueError("number_of_classes must be positive")


class ProkrastCNN(nn.Module):
    def __init__(self, number_of_classes: int):
        super().__init__()
        _validate_number_of_classes(number_of_classes)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, number_of_classes)
        )

    def forward(self, images):
        return self.classifier(self.features(images))


class AlexNet(nn.Module):
    """AlexNet configured for a project-specific number of classes."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        _validate_number_of_classes(number_of_classes)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.average_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, number_of_classes),
        )

    def forward(self, images):
        features = self.features(images)
        features = self.average_pool(features)
        features = torch.flatten(features, 1)
        return self.classifier(features)


class BasicConv2d(nn.Module):
    """Convolution, batch normalization and ReLU used by GoogLeNet."""

    def __init__(self, input_channels, output_channels, **conv_options):
        super().__init__()
        self.conv = nn.Conv2d(
            input_channels, output_channels, bias=False, **conv_options
        )
        self.batch_norm = nn.BatchNorm2d(output_channels, eps=0.001)

    def forward(self, images):
        images = self.conv(images)
        images = self.batch_norm(images)
        return torch.relu(images)


class Inception(nn.Module):
    """Four parallel convolution branches from the GoogLeNet paper."""

    def __init__(
        self,
        input_channels,
        branch1_channels,
        branch2_reduced_channels,
        branch2_channels,
        branch3_reduced_channels,
        branch3_channels,
        pool_channels,
    ):
        super().__init__()
        self.branch1 = BasicConv2d(
            input_channels, branch1_channels, kernel_size=1
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(
                input_channels, branch2_reduced_channels, kernel_size=1
            ),
            BasicConv2d(
                branch2_reduced_channels,
                branch2_channels,
                kernel_size=3,
                padding=1,
            ),
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(
                input_channels, branch3_reduced_channels, kernel_size=1
            ),
            BasicConv2d(
                branch3_reduced_channels,
                branch3_channels,
                kernel_size=5,
                padding=2,
            ),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=True),
            BasicConv2d(input_channels, pool_channels, kernel_size=1),
        )

    def forward(self, images):
        branches = (
            self.branch1(images),
            self.branch2(images),
            self.branch3(images),
            self.branch4(images),
        )
        return torch.cat(branches, dim=1)


class GoogLeNet(nn.Module):
    """GoogLeNet with a single logits output for this project's pipeline."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        _validate_number_of_classes(number_of_classes)
        self.conv1 = BasicConv2d(
            3, 64, kernel_size=7, stride=2, padding=3
        )
        self.max_pool1 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1)
        self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1)
        self.max_pool2 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.max_pool3 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.max_pool4 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        self.average_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(1024, number_of_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, images):
        images = self.conv1(images)
        images = self.max_pool1(images)
        images = self.conv2(images)
        images = self.conv3(images)
        images = self.max_pool2(images)

        images = self.inception3a(images)
        images = self.inception3b(images)
        images = self.max_pool3(images)

        images = self.inception4a(images)
        images = self.inception4b(images)
        images = self.inception4c(images)
        images = self.inception4d(images)
        images = self.inception4e(images)
        images = self.max_pool4(images)

        images = self.inception5a(images)
        images = self.inception5b(images)
        images = self.average_pool(images)
        images = torch.flatten(images, 1)
        images = self.dropout(images)
        return self.classifier(images)


MODEL_ARCHITECTURES = {
    "prokrastcnn": ProkrastCNN,
    "alexnet": AlexNet,
    "googlenet": GoogLeNet,
}


def create_model(architecture: str, number_of_classes: int) -> nn.Module:
    """Create a project model with the requested number of output classes."""
    name = architecture.lower()
    try:
        model_class = MODEL_ARCHITECTURES[name]
    except KeyError as error:
        choices = ", ".join(MODEL_ARCHITECTURES)
        raise ValueError(
            f"Unknown architecture {architecture!r}; choose one of: {choices}"
        ) from error
    return model_class(number_of_classes)
