"""Subcarrier-aware temporal tokenization for heterogeneous CSI tensors."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class PreparedTokens:
    """Signal patches and masks produced before token projection."""

    signal: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    patch_valid: torch.Tensor
    relative_frequency: torch.Tensor
    selected_indices: torch.Tensor


def samplewise_standardize(
    amplitude: torch.Tensor,
    link_valid: torch.Tensor,
    subcarrier_valid: torch.Tensor,
    time_valid: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Standardize every sample over all of its valid CSI amplitudes."""

    valid = (
        link_valid[:, :, None, None]
        & subcarrier_valid[:, None, :, None]
        & time_valid[:, :, None, :]
    )
    weight = valid.to(amplitude.dtype)
    count = weight.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
    mean = (amplitude * weight).sum(dim=(1, 2, 3), keepdim=True) / count
    variance = (
        ((amplitude - mean).square() * weight).sum(
            dim=(1, 2, 3), keepdim=True
        )
        / count
    )
    normalized = (amplitude - mean) * torch.rsqrt(variance + eps)
    return normalized.masked_fill(~valid, 0.0)


class StratifiedTemporalTokenizer(nn.Module):
    """Fold frequency-distributed subcarriers into temporal link tokens.

    Inputs are padded dense tensors, but masks define each sample's native
    number of links, subcarriers, and temporal observations. Subcarrier indices
    are shared by all links of a sample so that antenna correspondence is
    preserved.
    """

    def __init__(
        self,
        patch_size: int,
        retained_subcarriers: int,
        frequency_embed_dim: int,
        model_dim: int,
    ) -> None:
        super().__init__()
        if patch_size < 1 or retained_subcarriers < 1:
            raise ValueError("patch_size and retained_subcarriers must be positive")
        self.patch_size = int(patch_size)
        self.retained_subcarriers = int(retained_subcarriers)
        self.frequency_embed_dim = int(frequency_embed_dim)
        self.model_dim = int(model_dim)

        self.frequency_embedding = nn.Sequential(
            nn.Linear(1, frequency_embed_dim),
            nn.GELU(),
            nn.Linear(frequency_embed_dim, frequency_embed_dim),
        )
        token_input_dim = retained_subcarriers * (
            patch_size + frequency_embed_dim
        )
        self.token_projection = nn.Linear(token_input_dim, model_dim)
        self.mask_patch = nn.Parameter(
            torch.zeros(retained_subcarriers, patch_size)
        )
        nn.init.normal_(self.mask_patch, std=0.02)

    def _select_indices(
        self,
        subcarrier_valid: torch.Tensor,
        stochastic: bool,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        batch_size = subcarrier_valid.shape[0]
        selected = torch.empty(
            batch_size,
            self.retained_subcarriers,
            dtype=torch.long,
            device=subcarrier_valid.device,
        )
        for batch_index in range(batch_size):
            native_indices = torch.nonzero(
                subcarrier_valid[batch_index], as_tuple=False
            ).flatten()
            native_count = int(native_indices.numel())
            if native_count < self.retained_subcarriers:
                raise ValueError(
                    "Each sample must provide at least retained_subcarriers "
                    f"valid tones; received {native_count}."
                )
            for stratum in range(self.retained_subcarriers):
                start = math.floor(
                    stratum * native_count / self.retained_subcarriers
                )
                stop = math.floor(
                    (stratum + 1) * native_count / self.retained_subcarriers
                )
                if stochastic:
                    offset = torch.randint(
                        stop - start,
                        (),
                        device=subcarrier_valid.device,
                        generator=generator,
                    )
                    position = start + int(offset)
                else:
                    position = (start + stop - 1) // 2
                selected[batch_index, stratum] = native_indices[position]
        return selected

    @staticmethod
    def _relative_frequency(
        frequency: torch.Tensor | None,
        subcarrier_valid: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch_size, max_subcarriers = subcarrier_valid.shape
        if frequency is None:
            frequency = torch.arange(
                max_subcarriers,
                device=subcarrier_valid.device,
                dtype=dtype,
            ).expand(batch_size, -1)
        else:
            frequency = frequency.to(
                device=subcarrier_valid.device,
                dtype=dtype,
            )
        if frequency.shape != subcarrier_valid.shape:
            raise ValueError("frequency must have shape [batch, subcarrier]")

        positive_inf = torch.full_like(frequency, float("inf"))
        negative_inf = torch.full_like(frequency, float("-inf"))
        minimum = torch.where(
            subcarrier_valid, frequency, positive_inf
        ).amin(dim=1, keepdim=True)
        maximum = torch.where(
            subcarrier_valid, frequency, negative_inf
        ).amax(dim=1, keepdim=True)
        span = (maximum - minimum).clamp_min(torch.finfo(dtype).eps)
        relative = (frequency - minimum) / span
        return relative.masked_fill(~subcarrier_valid, 0.0)

    def prepare(
        self,
        amplitude: torch.Tensor,
        link_valid: torch.Tensor,
        subcarrier_valid: torch.Tensor,
        time_valid: torch.Tensor,
        frequency: torch.Tensor | None = None,
        stochastic_subcarriers: bool = False,
        generator: torch.Generator | None = None,
    ) -> PreparedTokens:
        """Normalize, select tones, and split each link into temporal patches."""

        if amplitude.ndim != 4:
            raise ValueError("amplitude must have shape [batch, link, tone, time]")
        batch_size, link_count, subcarrier_count, time_count = amplitude.shape
        if link_valid.shape != (batch_size, link_count):
            raise ValueError("link_valid must have shape [batch, link]")
        if subcarrier_valid.shape != (batch_size, subcarrier_count):
            raise ValueError(
                "subcarrier_valid must have shape [batch, subcarrier]"
            )
        if time_valid.shape != (batch_size, link_count, time_count):
            raise ValueError("time_valid must have shape [batch, link, time]")
        if not bool(link_valid.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one valid link")

        normalized = samplewise_standardize(
            amplitude,
            link_valid,
            subcarrier_valid,
            time_valid,
        )
        selected = self._select_indices(
            subcarrier_valid,
            stochastic_subcarriers,
            generator,
        )
        gather_index = selected[:, None, :, None].expand(
            batch_size,
            link_count,
            self.retained_subcarriers,
            time_count,
        )
        selected_signal = torch.gather(normalized, 2, gather_index)

        relative = self._relative_frequency(
            frequency,
            subcarrier_valid,
            amplitude.dtype,
        )
        selected_relative = torch.gather(relative, 1, selected)

        patch_count = math.ceil(time_count / self.patch_size)
        padded_time = patch_count * self.patch_size
        pad_amount = padded_time - time_count
        selected_signal = F.pad(selected_signal, (0, pad_amount))
        padded_time_valid = F.pad(time_valid, (0, pad_amount), value=False)

        signal = selected_signal.reshape(
            batch_size,
            link_count,
            self.retained_subcarriers,
            patch_count,
            self.patch_size,
        ).permute(0, 1, 3, 2, 4)
        temporal_valid = padded_time_valid.reshape(
            batch_size,
            link_count,
            patch_count,
            self.patch_size,
        )
        target_valid = temporal_valid[:, :, :, None, :].expand(
            batch_size,
            link_count,
            patch_count,
            self.retained_subcarriers,
            self.patch_size,
        )
        target_valid = target_valid & link_valid[:, :, None, None, None]
        target = signal.reshape(
            batch_size, link_count, patch_count, -1
        )
        target_valid_flat = target_valid.reshape(
            batch_size, link_count, patch_count, -1
        )
        patch_valid = target_valid_flat.any(dim=-1)

        return PreparedTokens(
            signal=signal,
            target=target,
            target_valid=target_valid_flat,
            patch_valid=patch_valid,
            relative_frequency=selected_relative,
            selected_indices=selected,
        )

    def embed(
        self,
        prepared: PreparedTokens,
        masked_patches: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project signal content while keeping frequency coordinates visible."""

        signal = prepared.signal
        batch_size, link_count, patch_count, _, _ = signal.shape
        if masked_patches is not None:
            if masked_patches.shape != prepared.patch_valid.shape:
                raise ValueError("masked_patches must match patch_valid")
            replacement = self.mask_patch.to(signal.dtype).view(
                1,
                1,
                1,
                self.retained_subcarriers,
                self.patch_size,
            )
            signal = torch.where(
                masked_patches[:, :, :, None, None],
                replacement,
                signal,
            )

        coordinates = self.frequency_embedding(
            prepared.relative_frequency.to(signal.dtype).unsqueeze(-1)
        )
        coordinates = coordinates[:, None, None, :, :].expand(
            batch_size,
            link_count,
            patch_count,
            self.retained_subcarriers,
            self.frequency_embed_dim,
        )
        token_input = torch.cat([signal, coordinates], dim=-1).reshape(
            batch_size, link_count, patch_count, -1
        )
        tokens = self.token_projection(token_input)
        return tokens.masked_fill(~prepared.patch_valid[..., None], 0.0)


def balanced_context_and_mask(
    patch_valid: torch.Tensor,
    mask_ratio: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select an equal valid context length and mask count for every link."""

    if not 0.0 < mask_ratio < 1.0:
        raise ValueError("mask_ratio must lie strictly between zero and one")
    counts = patch_valid.sum(dim=-1)
    active = counts > 0
    if not bool(active.any()):
        raise ValueError("At least one valid link sequence is required")
    shortest = int(counts[active].min())
    masked_count = max(1, math.ceil(mask_ratio * shortest))

    context = torch.zeros_like(patch_valid)
    masked = torch.zeros_like(patch_valid)
    for batch_index, link_index in torch.nonzero(active, as_tuple=False).tolist():
        positions = torch.nonzero(
            patch_valid[batch_index, link_index], as_tuple=False
        ).flatten()
        order = torch.randperm(
            positions.numel(),
            device=patch_valid.device,
            generator=generator,
        )
        selected = positions[order[:shortest]]
        context[batch_index, link_index, selected] = True
        masked_positions = selected[:masked_count]
        masked[batch_index, link_index, masked_positions] = True
    return context, masked
