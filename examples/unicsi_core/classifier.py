"""Link-conditioned calibration and permutation-invariant set fusion."""

from __future__ import annotations

import torch
from torch import nn


class PoolingByMultiheadAttention(nn.Module):
    """Pool a variable set with shared learned seed queries."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_seeds: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(num_seeds, model_dim))
        self.query_norm = nn.LayerNorm(model_dim)
        self.value_norm = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(model_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim),
        )
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.seeds, std=0.02)

    def forward(
        self,
        values: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = values.shape[0]
        query = self.seeds[None, :, :].expand(batch_size, -1, -1)
        attended, _ = self.attention(
            self.query_norm(query),
            self.value_norm(values),
            self.value_norm(values),
            key_padding_mask=~valid,
            need_weights=False,
        )
        query = query + self.dropout(attended)
        query = query + self.dropout(
            self.feedforward(self.feedforward_norm(query))
        )
        return query


class LinkConditionedSetClassifier(nn.Module):
    """Calibrate each link and fuse the available links as an unordered set."""

    def __init__(
        self,
        model_dim: int,
        num_classes: int,
        rank: int,
        descriptor_dim: int,
        num_seeds: int,
        num_heads: int,
        post_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1 or rank >= model_dim:
            raise ValueError("rank must be positive and smaller than model_dim")
        self.descriptor = nn.Sequential(
            nn.Linear(model_dim, descriptor_dim),
            nn.GELU(),
            nn.Linear(descriptor_dim, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.calibration_down = nn.Linear(model_dim, rank, bias=False)
        self.calibration_gate = nn.Linear(model_dim, rank)
        self.calibration_up = nn.Linear(rank, model_dim, bias=False)
        nn.init.zeros_(self.calibration_up.weight)

        self.pma = PoolingByMultiheadAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_seeds=num_seeds,
            feedforward_dim=hidden_dim,
            dropout=dropout,
        )
        self.post_projection = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, post_dim),
        )
        self.seed_gates = nn.Parameter(torch.zeros(num_seeds))
        classifier_input = (num_seeds + 1) * post_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    @staticmethod
    def temporal_mean(
        encoded: torch.Tensor,
        patch_valid: torch.Tensor,
    ) -> torch.Tensor:
        weight = patch_valid[..., None].to(encoded.dtype)
        count = weight.sum(dim=2).clamp_min(1.0)
        return (encoded * weight).sum(dim=2) / count

    def calibrated_links(
        self,
        encoded: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
    ) -> torch.Tensor:
        evidence = self.temporal_mean(encoded, patch_valid)
        content_descriptor = self.descriptor(evidence.detach())
        correction = self.calibration_up(
            self.calibration_gate(content_descriptor)
            * self.calibration_down(evidence)
        )
        calibrated = evidence + correction
        return calibrated.masked_fill(~link_valid[..., None], 0.0)

    def representation(
        self,
        encoded: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(link_valid.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one valid link")
        calibrated = self.calibrated_links(
            encoded,
            patch_valid,
            link_valid,
        )
        count = link_valid.sum(dim=1, keepdim=True).to(encoded.dtype)
        global_mean = calibrated.sum(dim=1) / count
        attentive = self.pma(calibrated, link_valid)

        mean_projection = self.post_projection(global_mean)
        attentive_projection = self.post_projection(attentive)
        attentive_projection = (
            self.seed_gates[None, :, None] * attentive_projection
        )
        return torch.cat(
            [mean_projection, attentive_projection.flatten(start_dim=1)],
            dim=-1,
        )

    def forward(
        self,
        encoded: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
    ) -> torch.Tensor:
        return self.classifier(
            self.representation(encoded, patch_valid, link_valid)
        )
