from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn


def clone_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


@torch.no_grad()
def extract_indexed_features(
    loader,
    feature_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features, labels, indices = [], [], []
    for batch in loader:
        images = batch[0][0].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            output = feature_fn(images)
        features.append(output.detach().float().cpu())
        labels.append(torch.as_tensor(batch[1]).long().cpu())
        indices.append(torch.as_tensor(batch[2]).long().cpu())
    features = torch.cat(features)
    labels = torch.cat(labels)
    indices = torch.cat(indices)
    order = torch.argsort(indices)
    return features[order], labels[order], indices[order]


@torch.no_grad()
def extract_student_features(student: nn.Module, loader, device: torch.device):
    was_training = student.training
    student.eval()
    result = extract_indexed_features(loader, student.feature_vector, device)
    student.train(was_training)
    return result


@torch.no_grad()
def extract_teacher_features(teacher: nn.Module, loader, device: torch.device):
    was_training = teacher.training
    teacher.eval()
    result = extract_indexed_features(loader, teacher.image_features, device)
    teacher.train(was_training)
    return result


def save_feature_archive(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if key.endswith("_features"):
            value = np.asarray(value, dtype=np.float16)
        arrays[key] = np.asarray(value)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return path
