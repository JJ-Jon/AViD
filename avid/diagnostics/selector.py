from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch


EPOCH_FIELDS = (
    "dataset", "task", "seed", "mode", "epoch", "samples", "steps",
    "retention_pct", "hard_retention_pct", "agreement_pct", "mean_cosine",
    "raw_kd_mean", "weighted_kd_per_sample", "weighted_kd_per_gate_mass",
    "optimized_kd_loss", "effective_kd_objective", "mean_main_grad_norm",
    "mean_effective_kd_grad_norm", "kd_to_main_grad_ratio", "helpful",
    "harmful", "selected_helpful", "selected_harmful", "selector_precision",
    "helpful_recall", "harmful_rejection", "helpful_vs_harmful_auc",
    "helpful_vs_harmful_ap",
)

QUADRANT_FIELDS = (
    "dataset", "task", "seed", "mode", "epoch", "quadrant", "n",
    "share_pct", "gate_mass_pct", "hard_selected_pct", "agreement_pct",
    "student_acc",
)

AGREEMENT_FIELDS = (
    "dataset", "task", "seed", "mode", "epoch", "group", "n",
    "share_pct", "neighbor_acc", "student_acc", "delta_acc", "helpful",
    "harmful", "helpful_rate", "harmful_rate", "net_correction",
    "mean_cosine",
)


def _binary_auc(scores, labels) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    positive_rank_sum = ranks[labels == 1].sum()
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _binary_average_precision(scores, labels) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = labels[order]
    cumulative_positives = np.cumsum(ranked_labels)
    ranks = np.arange(1, labels.size + 1)
    return float((cumulative_positives / ranks)[ranked_labels == 1].mean())


class SelectorEpochStats:
    """Accumulate selector statistics without using labels for selection."""

    quadrants = (
        "both_correct",
        "consensus_only",
        "neighbor_only",
        "both_wrong",
    )

    def __init__(self):
        self.samples = 0
        self.steps = 0
        self.gate_sum = 0.0
        self.hard_gate_sum = 0
        self.agreement_sum = 0
        self.cosine_sum = 0.0
        self.raw_kd_sum = 0.0
        self.weighted_kd_sum = 0.0
        self.optimized_kd_loss_sum = 0.0
        self.effective_kd_objective_sum = 0.0
        self.main_grad_norm_sum = 0.0
        self.effective_kd_grad_norm_sum = 0.0
        self.helpful = 0
        self.harmful = 0
        self.selected_helpful = 0
        self.selected_harmful = 0
        self.selector_scores: list[torch.Tensor] = []
        self.selector_labels: list[torch.Tensor] = []
        self.quadrant_stats = {
            name: {
                "n": 0,
                "gate_sum": 0.0,
                "hard_selected": 0,
                "agreement": 0,
                "student_correct": 0,
            }
            for name in self.quadrants
        }
        self.agreement_stats = {
            name: {
                "n": 0,
                "neighbor_correct": 0,
                "student_correct": 0,
                "helpful": 0,
                "harmful": 0,
                "cosine_sum": 0.0,
            }
            for name in ("positive", "nonpositive", "all")
        }

    @torch.no_grad()
    def update(
        self,
        cosine,
        gate,
        agreement_gate,
        kd_vector,
        main_grad,
        kd_grad,
        denominator: float,
        lambda_kd: float,
        kd_loss,
        consensus_logits,
        visual_distribution,
        student_logits,
        labels,
    ) -> None:
        batch_size = int(gate.numel())
        hard_gate = gate > 0.5
        labels = labels.to(student_logits.device, non_blocking=True).long()
        consensus_correct = consensus_logits.detach().argmax(dim=1).eq(labels)
        neighbor_correct = visual_distribution.argmax(dim=1).eq(labels)
        student_correct = student_logits.detach().argmax(dim=1).eq(labels)
        helpful = neighbor_correct & ~consensus_correct
        harmful = ~neighbor_correct & consensus_correct
        decisive = helpful | harmful

        self.samples += batch_size
        self.steps += 1
        self.gate_sum += float(gate.double().sum().item())
        self.hard_gate_sum += int(hard_gate.sum().item())
        self.agreement_sum += int(agreement_gate.sum().item())
        self.cosine_sum += float(cosine.double().sum().item())
        self.raw_kd_sum += float(kd_vector.detach().double().sum().item())
        self.weighted_kd_sum += float(
            (kd_vector.detach() * gate).double().sum().item()
        )
        self.optimized_kd_loss_sum += float(kd_loss.detach().item())
        self.effective_kd_objective_sum += float(lambda_kd * kd_loss.detach().item())
        self.main_grad_norm_sum += float(main_grad.float().norm().item())
        effective_kd_grad = (
            lambda_kd * gate.unsqueeze(1) * kd_grad.float()
            / max(float(denominator), 1.0)
        )
        self.effective_kd_grad_norm_sum += float(effective_kd_grad.norm().item())
        self.helpful += int(helpful.sum().item())
        self.harmful += int(harmful.sum().item())
        self.selected_helpful += int((hard_gate & helpful).sum().item())
        self.selected_harmful += int((hard_gate & harmful).sum().item())
        if decisive.any():
            self.selector_scores.append(cosine[decisive].float().cpu())
            self.selector_labels.append(helpful[decisive].long().cpu())

        masks = {
            "both_correct": consensus_correct & neighbor_correct,
            "consensus_only": consensus_correct & ~neighbor_correct,
            "neighbor_only": ~consensus_correct & neighbor_correct,
            "both_wrong": ~consensus_correct & ~neighbor_correct,
        }
        for name, mask in masks.items():
            count = int(mask.sum().item())
            if count == 0:
                continue
            group = self.quadrant_stats[name]
            group["n"] += count
            group["gate_sum"] += float(gate[mask].double().sum().item())
            group["hard_selected"] += int((hard_gate & mask).sum().item())
            group["agreement"] += int((agreement_gate.bool() & mask).sum().item())
            group["student_correct"] += int((student_correct & mask).sum().item())

        agreement_masks = {
            "positive": agreement_gate.bool(),
            "nonpositive": ~agreement_gate.bool(),
            "all": torch.ones_like(agreement_gate, dtype=torch.bool),
        }
        for name, mask in agreement_masks.items():
            count = int(mask.sum().item())
            if count == 0:
                continue
            group = self.agreement_stats[name]
            group["n"] += count
            group["neighbor_correct"] += int((neighbor_correct & mask).sum().item())
            group["student_correct"] += int((student_correct & mask).sum().item())
            group["helpful"] += int((helpful & mask).sum().item())
            group["harmful"] += int((harmful & mask).sum().item())
            group["cosine_sum"] += float(cosine[mask].double().sum().item())

    def rows(self, cfg, epoch: int) -> tuple[dict, list[dict]]:
        samples = max(self.samples, 1)
        steps = max(self.steps, 1)
        gate_mass = max(self.gate_sum, 1e-12)
        decisive_selected = self.selected_helpful + self.selected_harmful
        precision = (
            self.selected_helpful / decisive_selected
            if decisive_selected else float("nan")
        )
        helpful_recall = (
            self.selected_helpful / self.helpful
            if self.helpful else float("nan")
        )
        harmful_rejection = (
            1.0 - self.selected_harmful / self.harmful
            if self.harmful else float("nan")
        )
        if self.selector_scores:
            scores = torch.cat(self.selector_scores).numpy()
            labels = torch.cat(self.selector_labels).numpy()
            auc = _binary_auc(scores, labels)
            average_precision = _binary_average_precision(scores, labels)
        else:
            auc = float("nan")
            average_precision = float("nan")
        grad_ratio = (
            self.effective_kd_grad_norm_sum / self.main_grad_norm_sum
            if self.main_grad_norm_sum > 0 else float("nan")
        )
        metadata = {
            "dataset": cfg.dset_name,
            "task": cfg.task,
            "seed": cfg.seed,
            "mode": cfg.ablation,
            "epoch": epoch,
        }
        epoch_row = {
            **metadata,
            "samples": self.samples,
            "steps": self.steps,
            "retention_pct": 100.0 * self.gate_sum / samples,
            "hard_retention_pct": 100.0 * self.hard_gate_sum / samples,
            "agreement_pct": 100.0 * self.agreement_sum / samples,
            "mean_cosine": self.cosine_sum / samples,
            "raw_kd_mean": self.raw_kd_sum / samples,
            "weighted_kd_per_sample": self.weighted_kd_sum / samples,
            "weighted_kd_per_gate_mass": self.weighted_kd_sum / gate_mass,
            "optimized_kd_loss": self.optimized_kd_loss_sum / steps,
            "effective_kd_objective": self.effective_kd_objective_sum / steps,
            "mean_main_grad_norm": self.main_grad_norm_sum / steps,
            "mean_effective_kd_grad_norm": self.effective_kd_grad_norm_sum / steps,
            "kd_to_main_grad_ratio": grad_ratio,
            "helpful": self.helpful,
            "harmful": self.harmful,
            "selected_helpful": self.selected_helpful,
            "selected_harmful": self.selected_harmful,
            "selector_precision": precision,
            "helpful_recall": helpful_recall,
            "harmful_rejection": harmful_rejection,
            "helpful_vs_harmful_auc": auc,
            "helpful_vs_harmful_ap": average_precision,
        }
        quadrant_rows = []
        for name in self.quadrants:
            group = self.quadrant_stats[name]
            count = group["n"]
            denominator = max(count, 1)
            quadrant_rows.append({
                **metadata,
                "quadrant": name,
                "n": count,
                "share_pct": 100.0 * count / samples,
                "gate_mass_pct": 100.0 * group["gate_sum"] / denominator,
                "hard_selected_pct": 100.0 * group["hard_selected"] / denominator,
                "agreement_pct": 100.0 * group["agreement"] / denominator,
                "student_acc": 100.0 * group["student_correct"] / denominator,
            })
        return epoch_row, quadrant_rows

    def agreement_rows(self, cfg, epoch: int) -> list[dict]:
        """Return the paper-facing positive/non-positive agreement analysis."""
        total = max(self.agreement_stats["all"]["n"], 1)
        metadata = {
            "dataset": cfg.dset_name,
            "task": cfg.task,
            "seed": cfg.seed,
            "mode": cfg.get("ablation", "full"),
            "epoch": epoch,
        }
        rows = []
        for name in ("positive", "nonpositive", "all"):
            group = self.agreement_stats[name]
            count = group["n"]
            denom = max(count, 1)
            neighbor_acc = 100.0 * group["neighbor_correct"] / denom
            student_acc = 100.0 * group["student_correct"] / denom
            rows.append({
                **metadata,
                "group": name,
                "n": count,
                "share_pct": 100.0 * count / total,
                "neighbor_acc": neighbor_acc,
                "student_acc": student_acc,
                "delta_acc": neighbor_acc - student_acc,
                "helpful": group["helpful"],
                "harmful": group["harmful"],
                "helpful_rate": 100.0 * group["helpful"] / denom,
                "harmful_rate": 100.0 * group["harmful"] / denom,
                "net_correction": 100.0 * (
                    group["helpful"] - group["harmful"]
                ) / denom,
                "mean_cosine": group["cosine_sum"] / denom,
            })
        return rows


def append_tsv(path: str | Path, fields, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows if isinstance(rows, list) else [rows]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
