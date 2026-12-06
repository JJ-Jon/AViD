from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def build_param_groups(cfg, feature: nn.Module, bottleneck: nn.Module,
                       classifier: nn.Module) -> list[dict]:
    groups: list[dict] = []

    def add(module: nn.Module, multiplier: float, name: str) -> None:
        params = list(module.parameters())
        if multiplier <= 0:
            for param in params:
                param.requires_grad = False
            return
        for param in params:
            param.requires_grad = True
        groups.append({
            "params": params,
            "lr": float(cfg.target_lr) * multiplier,
            "name": name,
        })

    add(feature, float(cfg.get("lr_decay_f_c", 0.1)), "student_feature")
    add(bottleneck, float(cfg.get("lr_decay_b", 1.0)), "student_bottleneck")
    add(classifier, float(cfg.get("lr_decay_f_c", 0.1)), "student_classifier")
    return groups


def op_copy(optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
    for group in optimizer.param_groups:
        group["lr0"] = group["lr"]
    return optimizer


def lr_scheduler(optimizer: torch.optim.Optimizer, step: int, total_steps: int,
                 gamma: float = 10.0, power: float = 0.75) -> None:
    total_steps = max(int(total_steps), 1)
    decay = (1.0 + gamma * step / total_steps) ** (-power)
    for group in optimizer.param_groups:
        group["lr"] = group["lr0"] * decay
        group["weight_decay"] = 1e-3
        group["momentum"] = 0.9
        group["nesterov"] = True


def trainable_parameters(modules: Iterable[nn.Module]):
    for module in modules:
        yield from (p for p in module.parameters() if p.requires_grad)

