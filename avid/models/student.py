from __future__ import annotations

import pickle
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def _resnet_constructor(name: str):
    table = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "resnet101": models.resnet101,
        "resnet152": models.resnet152,
    }
    try:
        return table[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported student backbone: {name}") from exc


class ResBase(nn.Module):
    """ResNet feature extractor with the checkpoint-compatible module names."""

    def __init__(self, res_name: str, pretrained: bool = False):
        super().__init__()
        constructor = _resnet_constructor(res_name)
        model = constructor(weights="DEFAULT" if pretrained else None)
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.avgpool = model.avgpool
        self.in_features = model.fc.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return torch.flatten(self.avgpool(x), 1)


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class FeatureBottleneck(nn.Module):
    def __init__(self, feature_dim: int, bottleneck_dim: int = 512,
                 normalization: str = "bn"):
        super().__init__()
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bottleneck.apply(_init_linear)
        self.normalization = normalization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bottleneck(x)
        return self.bn(x) if self.normalization == "bn" else x


class FeatureClassifier(nn.Module):
    def __init__(self, class_num: int, bottleneck_dim: int = 512,
                 classifier_type: str = "wn"):
        super().__init__()
        if classifier_type == "wn":
            self.fc = nn.utils.weight_norm(nn.Linear(bottleneck_dim, class_num), name="weight")
        else:
            self.fc = nn.Linear(bottleneck_dim, class_num)
        self.fc.apply(_init_linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def load_three_part_student(cfg, checkpoint_root: str | None,
                            device: torch.device):
    feature = ResBase(cfg.target_arch).to(device)
    bottleneck = FeatureBottleneck(
        feature.in_features, int(cfg.bottleneck_dim), cfg.bottleneck_norm).to(device)
    classifier = FeatureClassifier(
        int(cfg.class_num), int(cfg.bottleneck_dim), cfg.classifier_type).to(device)
    if checkpoint_root:
        root = Path(checkpoint_root)
        for module, name in ((feature, "source_F.pt"),
                             (bottleneck, "source_B.pt"),
                             (classifier, "source_C.pt")):
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f"Source checkpoint not found: {path}")
            try:
                state = torch.load(path, map_location=device, weights_only=True)
            except (TypeError, RuntimeError, pickle.UnpicklingError):
                state = torch.load(path, map_location=device, weights_only=False)
            module.load_state_dict(state)
    return feature, bottleneck, classifier
