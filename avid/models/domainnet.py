from __future__ import annotations

import logging
import pickle
from pathlib import Path

import torch
from torch import nn
from torchvision import models

logger = logging.getLogger(__name__)


class DomainNetStudent(nn.Module):
    """DomainNet126 source-checkpoint-compatible ResNet student."""

    def __init__(self, arch: str = "resnet50", checkpoint_path: str | None = None,
                 num_classes: int = 126, bottleneck_dim: int = 256):
        super().__init__()
        constructor = getattr(models, arch)
        model = constructor(weights=None)
        if bottleneck_dim > 0:
            model.fc = nn.Linear(model.fc.in_features, bottleneck_dim)
            self.encoder = nn.Sequential(model, nn.BatchNorm1d(bottleneck_dim))
            output_dim = bottleneck_dim
        else:
            self.encoder = nn.Sequential(*list(model.children())[:-1])
            output_dim = model.fc.in_features
        self._output_dim = output_dim
        self.fc = nn.utils.weight_norm(nn.Linear(output_dim, num_classes), dim=0)
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)

    def forward(self, x: torch.Tensor, return_feats: bool = False):
        features = torch.flatten(self.encoder(x), 1)
        logits = self.fc(features)
        return (features, logits) if return_feats else logits

    def feature_vector(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.encoder(x), 1)

    def load_checkpoint(self, path: str) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Source checkpoint not found: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except (TypeError, RuntimeError, pickle.UnpicklingError):
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        state = {key.replace("module.", ""): value for key, value in state.items()}
        message = self.load_state_dict(state, strict=False)
        logger.info("Loaded source checkpoint %s; missing=%s unexpected=%s",
                    path, message.missing_keys, message.unexpected_keys)
