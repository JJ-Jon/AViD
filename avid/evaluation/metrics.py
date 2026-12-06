from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


def balanced_accuracy(predictions: torch.Tensor, labels: torch.Tensor,
                      num_classes: int) -> tuple[float, list[float]]:
    predictions = predictions.detach().cpu().long()
    labels = labels.detach().cpu().long()
    per_class: list[float] = []
    for class_id in range(num_classes):
        mask = labels == class_id
        per_class.append(
            float(predictions[mask].eq(labels[mask]).float().mean().item() * 100.0)
            if mask.any() else 0.0
        )
    return float(np.mean(per_class)), per_class


def evaluate_student(loader, logits_fn, num_classes: int,
                     use_balanced: bool = False) -> tuple[float, float, list[float]]:
    logits, labels = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch[0][0] if isinstance(batch[0], (tuple, list)) else batch[0]
            target = batch[1]
            logits.append(logits_fn(images))
            labels.append(target)
    all_logits = torch.cat([x.detach().cpu() for x in logits])
    all_labels = torch.cat([x.detach().cpu() for x in labels]).long()
    predictions = all_logits.argmax(dim=1)
    overall = float(predictions.eq(all_labels).float().mean().item() * 100.0)
    mca, per_class = balanced_accuracy(predictions, all_labels, num_classes)
    return (mca if use_balanced else overall), overall, per_class

