"""
Metric-learning losses for Part B, per tech_spec.md section 4.

Both losses assume embeddings are already L2-normalised (see
models.EmbeddingHead / RetrievalModel), and implement the batch-mining modes
required for Part B's online hard-mining protocol:

- TripletLoss:     tech_spec.md section 4.1's "batch_hard" calling convention
                    (forward(embeddings, labels) -> (loss, aux_dict)).
- ContrastiveLoss: tech_spec.md section 4.2's "all_pairs" calling convention
                    (forward(embeddings, labels) -> loss).
"""

import torch
import torch.nn.functional as F
from torch import nn


def _pairwise_euclidean_distance(embeddings: torch.Tensor) -> torch.Tensor:
    return torch.cdist(embeddings, embeddings, p=2)


class TripletLoss(nn.Module):
    """
    Margin-based triplet loss over L2-normalised embeddings, using online
    batch-hard mining: for each anchor, the hardest positive (same class,
    largest distance) and hardest negative (different class, smallest
    distance) within the batch are selected.

    Requires a class-balanced batch (see samplers.BalancedBatchSampler) so
    that most anchors have at least one same-class and one different-class
    partner to mine against.

    Args:
        margin: float   # from config.TRIPLET_MARGIN

    Forward:
        embeddings: (N, D) — L2-normalised
        labels:     (N,)   — integer class labels
    Returns:
        (scalar loss, {"num_valid_triplets": int, "mean_pos_dist": float, "mean_neg_dist": float})
    """

    def __init__(self, margin: float) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict]:
        distances = _pairwise_euclidean_distance(embeddings)

        labels = labels.view(-1, 1)
        same_label = labels == labels.t()
        not_self = ~torch.eye(embeddings.size(0), dtype=torch.bool, device=embeddings.device)

        positive_mask = same_label & not_self
        negative_mask = ~same_label

        hardest_positive = distances.masked_fill(~positive_mask, float("-inf")).max(dim=1).values
        hardest_negative = distances.masked_fill(~negative_mask, float("inf")).min(dim=1).values

        valid_anchor = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        num_valid_anchors = int(valid_anchor.sum().item())

        if num_valid_anchors == 0:
            loss = embeddings.sum() * 0.0
            return loss, {"num_valid_triplets": 0, "mean_pos_dist": float("nan"), "mean_neg_dist": float("nan")}

        valid_pos = hardest_positive[valid_anchor]
        valid_neg = hardest_negative[valid_anchor]
        per_anchor_loss = F.relu(valid_pos - valid_neg + self.margin)

        aux = {
            "num_valid_triplets": int((per_anchor_loss > 0).sum().item()),
            "mean_pos_dist": valid_pos.mean().item(),
            "mean_neg_dist": valid_neg.mean().item(),
        }
        return per_anchor_loss.mean(), aux


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss over L2-normalised embeddings, constructing all valid
    (unordered, i != j) pairs within the batch.

    Args:
        margin: float   # from config.CONTRASTIVE_MARGIN

    Forward:
        embeddings: (N, D) — L2-normalised
        labels:     (N,)   — integer class labels
    Returns:
        scalar loss, mean over all N*(N-1)/2 pairs:
        loss_ij = same_class_ij * d_ij^2 + (1 - same_class_ij) * max(0, margin - d_ij)^2
    """

    def __init__(self, margin: float) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        num_samples = embeddings.size(0)
        if num_samples < 2:
            return embeddings.sum() * 0.0

        idx_i, idx_j = torch.triu_indices(num_samples, num_samples, offset=1, device=embeddings.device)
        pair_distances = (embeddings[idx_i] - embeddings[idx_j]).norm(p=2, dim=1)
        same_class = (labels[idx_i] == labels[idx_j]).float()

        positive_term = same_class * pair_distances.pow(2)
        negative_term = (1.0 - same_class) * F.relu(self.margin - pair_distances).pow(2)
        return (positive_term + negative_term).mean()
