from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class VisualBank:
    """Frozen visual memory and its index-aligned pseudo-label vector."""

    features: torch.Tensor
    labels: torch.Tensor
    index_to_position: dict[int, int]

    @classmethod
    @torch.no_grad()
    def build(cls, teacher, loader, num_classes: int, feature_type: str,
              device: torch.device, logger=None) -> "VisualBank":
        """Build the frozen visual memory bank in two separate passes.

        The target loader applies stochastic training transforms. Making one
        pass for frozen visual features and a separate pass for initial
        text-aligned pseudo-labels keeps feature caching and initial labeling
        decoupled while matching the deterministic index mapping.
        """
        feature_cache: dict[int, torch.Tensor] = {}
        label_cache: dict[int, int] = {}
        teacher.eval()

        # Pass 1: cache features from the frozen backbone.
        for batch in loader:
            images = batch[0][0].to(device, non_blocking=True)
            indices = batch[2]
            features = teacher.backbone_features(images, feature_type).float().cpu()
            for row, index in enumerate(indices.tolist()):
                feature_cache[int(index)] = features[row]

        if not feature_cache:
            raise RuntimeError("Cannot build a visual bank from an empty loader")

        # Pass 2: compute initial DINOv3-Txt labels independently.
        for batch in loader:
            images = batch[0][0].to(device, non_blocking=True)
            indices = batch[2]
            logits, _ = teacher(images)
            labels = logits.argmax(dim=1).cpu()
            for row, index in enumerate(indices.tolist()):
                label_cache[int(index)] = int(labels[row])
        ordered = sorted(feature_cache)
        missing = [index for index in ordered if index not in label_cache]
        if missing:
            raise RuntimeError(
                f"Initial pseudo-label pass missed {len(missing)} bank samples"
            )
        index_to_position = {index: pos for pos, index in enumerate(ordered)}
        bank_features = torch.stack([feature_cache[index] for index in ordered])
        bank_features = F.normalize(bank_features, dim=-1).to(device)
        bank_labels = torch.tensor([label_cache[index] for index in ordered],
                                   dtype=torch.long, device=device)
        bank = cls(bank_features, bank_labels, index_to_position)
        if logger:
            counts = torch.bincount(bank_labels, minlength=num_classes).tolist()
            logger.info("Visual bank: %d samples, dim=%d, label counts=%s",
                        len(ordered), bank_features.shape[1], counts)
        return bank

    @torch.no_grad()
    def distribution(self, query_features: torch.Tensor,
                     query_indices: torch.Tensor, num_classes: int,
                     k: int) -> torch.Tensor:
        if self.features.shape[0] < 2:
            raise ValueError("Visual-neighbor retrieval requires at least two samples")
        query_features = F.normalize(query_features, dim=-1)
        similarities = query_features @ self.features.t()
        positions = torch.tensor(
            [self.index_to_position[int(index)] for index in query_indices.tolist()],
            device=similarities.device,
        )
        row_ids = torch.arange(similarities.shape[0], device=similarities.device)
        similarities[row_ids, positions] = -1e9
        k = min(int(k), self.features.shape[0] - 1)
        if k < 1:
            raise ValueError("knn_k must be positive")
        neighbors = similarities.topk(k, dim=1).indices
        return F.one_hot(self.labels[neighbors], num_classes).float().mean(dim=1)
