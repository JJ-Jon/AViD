from __future__ import annotations

import sys

import torch
import torch.nn.functional as F


def iid_loss(student_prob: torch.Tensor, fused_prob: torch.Tensor,
             coefficient: float = 1.0) -> torch.Tensor:
    """Symmetric joint-distribution mutual-information (IID) objective."""
    # Keep sys.float_info.epsilon and 1e-5 for numerical stability under FP16.
    eps = sys.float_info.epsilon
    if student_prob.shape != fused_prob.shape:
        raise ValueError("student_prob and fused_prob must have the same shape")
    joint = (student_prob.unsqueeze(2) * fused_prob.unsqueeze(1)).sum(dim=0)
    joint = (joint + joint.t()) * 0.5
    joint = joint / joint.sum()
    marginal_i = joint.sum(dim=1, keepdim=True)
    marginal_j = joint.sum(dim=0, keepdim=True)
    joint[joint < eps] = eps
    return (-joint * (
        torch.log(joint + 1e-5)
        - coefficient * torch.log(marginal_j + 1e-5)
        - coefficient * torch.log(marginal_i + 1e-5)
    )).sum()


def consensus_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                   lambda_align: float, lambda_pl: float,
                   lambda_div: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    student_prob = student_logits.softmax(dim=1)
    fused_logits = student_logits + teacher_logits.detach()
    fused_prob = fused_logits.detach().softmax(dim=1)
    alignment = iid_loss(student_prob, fused_prob)
    pseudo = fused_logits.argmax(dim=1)
    pseudo_label = F.cross_entropy(student_logits, pseudo)
    marginal = student_prob.mean(dim=0)
    diversity = -(marginal * torch.log(marginal + 1e-5)).sum()
    total = lambda_align * alignment + lambda_pl * pseudo_label - lambda_div * diversity
    return total, {
        "alignment": alignment,
        "pseudo_label": pseudo_label,
        "diversity": diversity,
        "fused_logits": fused_logits,
        "fused_pseudo": pseudo,
        "student_prob": student_prob,
    }
