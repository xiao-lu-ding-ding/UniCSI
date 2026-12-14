"""Learned relative-frequency augmentation for subcarrier-folded CSI patches."""

from __future__ import annotations

import torch
from torch import nn


class SubcarrierFrequencyTokenizer(nn.Module):
    """Implement ``concat_k [patch_k ; phi(relative_frequency_k)]``.

    The returned tensor is still a temporal sequence per link.  Frequency is
    encoded *inside* each token, while temporal positions remain token
    positions handled by the encoder's RoPE.
    """

    def __init__(self, patch_size: int, subcarrier_num: int, frequency_embed_dim: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.subcarrier_num = int(subcarrier_num)
        self.frequency_embed_dim = int(frequency_embed_dim)
        if self.patch_size < 1 or self.subcarrier_num < 1:
            raise ValueError(
                f"patch_size and subcarrier_num must be positive, got "
                f"{self.patch_size}, {self.subcarrier_num}"
            )
        if self.frequency_embed_dim < 1:
            raise ValueError(
                f"frequency_embed_dim must be positive, got {self.frequency_embed_dim}"
            )
        self.frequency_embedding = nn.Sequential(
            nn.Linear(1, self.frequency_embed_dim),
            nn.GELU(),
            nn.Linear(self.frequency_embed_dim, self.frequency_embed_dim),
        )

    @property
    def signal_dim(self) -> int:
        return self.subcarrier_num * self.patch_size

    @property
    def token_input_dim(self) -> int:
        return self.subcarrier_num * (
            self.patch_size + self.frequency_embed_dim
        )

    def forward(
        self,
        signal_patches: torch.Tensor,
        relative_frequency: torch.Tensor,
    ) -> torch.Tensor:
        """Augment ``[links, time_patch, K*P]`` with ``[links, K]`` coords."""

        if signal_patches.ndim != 3:
            raise ValueError(
                f"signal_patches must be rank 3, got {tuple(signal_patches.shape)}"
            )
        if signal_patches.shape[-1] != self.signal_dim:
            raise ValueError(
                f"signal patch dim {signal_patches.shape[-1]} != "
                f"K*P={self.signal_dim}"
            )
        if relative_frequency.ndim != 2:
            raise ValueError(
                "relative_frequency must be [links,K], got "
                f"{tuple(relative_frequency.shape)}"
            )
        if relative_frequency.shape != (
            signal_patches.shape[0],
            self.subcarrier_num,
        ):
            raise ValueError(
                f"relative_frequency shape {tuple(relative_frequency.shape)} "
                f"does not match ({signal_patches.shape[0]}, {self.subcarrier_num})"
            )

        n_link, n_patch, _ = signal_patches.shape
        signal = signal_patches.reshape(
            n_link,
            n_patch,
            self.subcarrier_num,
            self.patch_size,
        )
        coordinates = relative_frequency.to(
            device=signal_patches.device,
            dtype=signal_patches.dtype,
        )
        frequency = self.frequency_embedding(coordinates.unsqueeze(-1))
        frequency = frequency.unsqueeze(1).expand(
            n_link,
            n_patch,
            self.subcarrier_num,
            self.frequency_embed_dim,
        )
        return torch.cat([signal, frequency], dim=-1).reshape(
            n_link,
            n_patch,
            self.token_input_dim,
        )
