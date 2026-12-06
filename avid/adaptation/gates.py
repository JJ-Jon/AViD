from __future__ import annotations

from dataclasses import dataclass

import torch


AVAILABLE_MODES = (
    "full",
    "no_align",
    "no_pl",
    "no_div",
    "no_kd",
    "no_vh",
    "source_only",
    "no_gate",
    "selector_diagnostic",
)


@dataclass
class GateResult:
    gate: torch.Tensor
    agreement_gate: torch.Tensor
    cosine: torch.Tensor


@torch.no_grad()
def select_gate(mode: str, agreement_gate: torch.Tensor) -> torch.Tensor:
    if mode == "no_gate":
        return torch.ones_like(agreement_gate)
    if mode not in AVAILABLE_MODES:
        raise ValueError(f"Unknown adaptation mode: {mode}")
    return agreement_gate


def reduce_loss(
    loss_vector: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    weighted = (loss_vector * gate).sum()
    denominator = loss_vector.new_tensor(float(loss_vector.numel()))
    return weighted / denominator, denominator
