from __future__ import annotations

import torch
import torch.nn.functional as F


def neighbor_kl(student_logits: torch.Tensor,
                neighbor_distribution: torch.Tensor) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(student_logits, dim=1),
        neighbor_distribution,
        reduction="none",
    ).sum(dim=1)


def update_cosine_gate(main_update: torch.Tensor,
                       neighbor_update: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample cosine compatibility and a hard positive gate."""
    cosine = F.cosine_similarity(
        main_update.float(), neighbor_update.float(), dim=1, eps=1e-8)
    return cosine, (cosine > 0).float()

