"""End-to-end composition of the UniCSI core reference modules."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .classifier import LinkConditionedSetClassifier
from .encoder import HierarchyAwareEncoder
from .tokenization import (
    PreparedTokens,
    StratifiedTemporalTokenizer,
    balanced_context_and_mask,
)


@dataclass(frozen=True)
class CoreConfig:
    """Architecture values corresponding to the manuscript configuration."""

    patch_size: int = 16
    retained_subcarriers: int = 3
    frequency_embed_dim: int = 8
    model_dim: int = 768
    num_heads: int = 12
    num_layers: int = 4
    feedforward_dim: int = 3072
    dropout: float = 0.1
    mask_ratio: float = 0.3
    calibration_rank: int = 64
    descriptor_dim: int = 64
    num_seeds: int = 16
    classifier_num_heads: int = 8
    post_dim: int = 64
    classifier_hidden_dim: int = 1024
    num_classes: int = 10


class UniCSICore(nn.Module):
    """Reference model for masked pretraining and set-based classification."""

    def __init__(self, config: CoreConfig) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = StratifiedTemporalTokenizer(
            patch_size=config.patch_size,
            retained_subcarriers=config.retained_subcarriers,
            frequency_embed_dim=config.frequency_embed_dim,
            model_dim=config.model_dim,
        )
        self.encoder = HierarchyAwareEncoder(
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            feedforward_dim=config.feedforward_dim,
            dropout=config.dropout,
        )
        self.reconstruction_head = nn.Linear(
            config.model_dim,
            config.retained_subcarriers * config.patch_size,
        )
        self.classification_head = LinkConditionedSetClassifier(
            model_dim=config.model_dim,
            num_classes=config.num_classes,
            rank=config.calibration_rank,
            descriptor_dim=config.descriptor_dim,
            num_seeds=config.num_seeds,
            num_heads=config.classifier_num_heads,
            post_dim=config.post_dim,
            hidden_dim=config.classifier_hidden_dim,
            dropout=config.dropout,
        )

    def _prepare(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None,
        stochastic_subcarriers: bool,
        generator: torch.Generator | None,
    ) -> PreparedTokens:
        return self.tokenizer.prepare(
            amplitude=amplitude,
            link_valid=link_valid,
            subcarrier_valid=subcarrier_valid,
            time_valid=time_valid,
            frequency=frequency,
            stochastic_subcarriers=stochastic_subcarriers,
            generator=generator,
        )

    def encode(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, PreparedTokens]:
        """Encode an unmasked batch using deterministic stratum midpoints."""

        prepared = self._prepare(
            amplitude,
            link_valid,
            subcarrier_valid,
            time_valid,
            frequency,
            stochastic_subcarriers=False,
            generator=None,
        )
        tokens = self.tokenizer.embed(prepared)
        encoded = self.encoder(
            tokens,
            prepared.patch_valid,
            link_valid,
            device_ids,
        )
        return encoded, prepared

    def pretraining_loss(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute balanced masked reconstruction loss on valid amplitudes."""

        prepared = self._prepare(
            amplitude,
            link_valid,
            subcarrier_valid,
            time_valid,
            frequency,
            stochastic_subcarriers=True,
            generator=generator,
        )
        context_valid, masked_patches = balanced_context_and_mask(
            prepared.patch_valid,
            self.config.mask_ratio,
            generator,
        )
        tokens = self.tokenizer.embed(prepared, masked_patches)
        effective_links = link_valid & context_valid.any(dim=-1)
        encoded = self.encoder(
            tokens,
            context_valid,
            effective_links,
            device_ids,
        )
        prediction = self.reconstruction_head(encoded)
        loss_valid = masked_patches[..., None] & prepared.target_valid
        squared_error = (prediction - prepared.target).square()
        numerator = (squared_error * loss_valid.to(squared_error.dtype)).sum()
        denominator = loss_valid.sum().clamp_min(1).to(squared_error.dtype)
        return numerator / denominator

    def classify(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return class logits for a variable, unordered set of links."""

        encoded, prepared = self.encode(
            amplitude,
            link_valid,
            device_ids,
            subcarrier_valid,
            time_valid,
            frequency,
        )
        return self.classification_head(
            encoded,
            prepared.patch_valid,
            link_valid,
        )

    def forward(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.classify(
            amplitude,
            link_valid,
            device_ids,
            subcarrier_valid,
            time_valid,
            frequency,
        )
