"""Temporal and hierarchy-aware attention blocks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RotarySelfAttention(nn.Module):
    """Multi-head self-attention with rotary temporal positions."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        head_dim = model_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError("The per-head dimension must be even for RoPE")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = float(dropout)
        self.qkv = nn.Linear(model_dim, 3 * model_dim)
        self.output = nn.Linear(model_dim, model_dim)
        inverse_frequency = 1.0 / (
            rope_base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer(
            "inverse_frequency", inverse_frequency, persistent=False
        )

    def _apply_rotary(self, value: torch.Tensor) -> torch.Tensor:
        length = value.shape[-2]
        positions = torch.arange(
            length,
            device=value.device,
            dtype=self.inverse_frequency.dtype,
        )
        angles = torch.outer(positions, self.inverse_frequency)
        cosine = angles.cos().to(value.dtype)[None, None, :, :]
        sine = angles.sin().to(value.dtype)[None, None, :, :]
        paired = value.reshape(
            *value.shape[:-1], self.head_dim // 2, 2
        )
        even = paired[..., 0]
        odd = paired[..., 1]
        rotated = torch.stack(
            [even * cosine - odd * sine, even * sine + odd * cosine],
            dim=-1,
        )
        return rotated.flatten(-2)

    def forward(self, inputs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or valid.shape != inputs.shape[:2]:
            raise ValueError("Expected inputs [batch, time, dim] and valid [batch, time]")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("Every attention row must contain a valid position")

        batch_size, length, _ = inputs.shape
        qkv = self.qkv(inputs).reshape(
            batch_size,
            length,
            3,
            self.num_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)
        query = self._apply_rotary(query)
        key = self._apply_rotary(key)
        allowed_keys = valid[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=allowed_keys,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch_size, length, self.model_dim
        )
        output = self.output(attended)
        return output.masked_fill(~valid[..., None], 0.0)


def _pad_by_key(
    rows: torch.Tensor,
    key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad rows sharing an integer key into a dense group dimension."""

    _, inverse = torch.unique(key, sorted=True, return_inverse=True)
    group_count = int(inverse.max()) + 1
    counts = torch.bincount(inverse, minlength=group_count)
    position = torch.empty_like(inverse)
    for group_index in range(group_count):
        members = torch.nonzero(inverse == group_index, as_tuple=False).flatten()
        position[members] = torch.arange(members.numel(), device=key.device)
    max_members = int(counts.max())
    padded = rows.new_zeros((group_count, max_members) + rows.shape[1:])
    padded[inverse, position] = rows
    member_valid = torch.zeros(
        group_count,
        max_members,
        dtype=torch.bool,
        device=rows.device,
    )
    member_valid[inverse, position] = True
    return padded, member_valid, inverse, position


class HierarchicalLinkAttention(nn.Module):
    """Interact links within devices and then exchange device summaries."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.model_dim = model_dim
        self.norm = nn.LayerNorm(model_dim)
        self.within_device = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.across_devices = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.pool_query = nn.Parameter(torch.empty(model_dim))
        self.pool_key = nn.Linear(model_dim, model_dim, bias=False)
        self.back_projection = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.pool_query, std=0.02)

    @staticmethod
    def _attention_per_patch(
        attention: nn.MultiheadAttention,
        padded: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Apply set attention over members independently at every patch."""

        group_count, member_count, patch_count, model_dim = padded.shape
        rows = padded.permute(0, 2, 1, 3).reshape(
            group_count * patch_count, member_count, model_dim
        )
        row_valid = valid.permute(0, 2, 1).reshape(
            group_count * patch_count, member_count
        )
        active = row_valid.any(dim=1)
        output = torch.zeros_like(rows)
        if bool(active.any()):
            attended, _ = attention(
                rows[active],
                rows[active],
                rows[active],
                key_padding_mask=~row_valid[active],
                need_weights=False,
            )
            attended = attended.masked_fill(
                ~row_valid[active, :, None], 0.0
            )
            output[active] = attended
        return output.reshape(
            group_count, patch_count, member_count, model_dim
        ).permute(0, 2, 1, 3)

    def forward(
        self,
        tokens: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Apply HLA to ``[batch, link, patch, dim]`` tokens."""

        if tokens.ndim != 4 or patch_valid.shape != tokens.shape[:3]:
            raise ValueError("tokens and patch_valid have incompatible shapes")
        if link_valid.shape != tokens.shape[:2]:
            raise ValueError("link_valid must have shape [batch, link]")
        if device_ids.shape != tokens.shape[:2]:
            raise ValueError("device_ids must have shape [batch, link]")
        if bool((device_ids[link_valid] < 0).any()):
            raise ValueError("Valid links require non-negative device identifiers")

        batch_size, link_count, patch_count, model_dim = tokens.shape
        sample_grid = torch.arange(
            batch_size, device=tokens.device
        )[:, None].expand(batch_size, link_count)
        valid_rows = link_valid & patch_valid.any(dim=-1)
        sample_rows = sample_grid[valid_rows]
        device_rows = device_ids[valid_rows].long()
        original_rows = tokens[valid_rows]
        row_patch_valid = patch_valid[valid_rows]
        if original_rows.numel() == 0:
            return torch.zeros_like(tokens)

        normalized = self.norm(original_rows)
        device_base = int(device_rows.max()) + 1
        device_key = sample_rows.long() * device_base + device_rows
        within_padded, within_members, within_inverse, within_position = (
            _pad_by_key(normalized, device_key)
        )
        within_patch_valid = torch.zeros(
            within_padded.shape[:2] + (patch_count,),
            dtype=torch.bool,
            device=tokens.device,
        )
        within_patch_valid[within_inverse, within_position] = row_patch_valid
        within_patch_valid &= within_members[..., None]

        link_updates = self._attention_per_patch(
            self.within_device,
            within_padded,
            within_patch_valid,
        )

        scores = torch.einsum(
            "gmpd,d->gmp",
            self.pool_key(link_updates),
            self.pool_query,
        ) / (model_dim**0.5)
        score_rows = scores.permute(0, 2, 1)
        score_valid = within_patch_valid.permute(0, 2, 1)
        active_scores = score_valid.any(dim=-1)
        weights = torch.zeros_like(score_rows)
        if bool(active_scores.any()):
            active_logits = score_rows[active_scores].masked_fill(
                ~score_valid[active_scores], float("-inf")
            )
            weights[active_scores] = torch.softmax(active_logits, dim=-1)
        weights = weights.permute(0, 2, 1).unsqueeze(-1)
        device_summary = (weights * link_updates).sum(dim=1)
        device_patch_valid = within_patch_valid.any(dim=1)

        group_count = device_summary.shape[0]
        sample_per_device = sample_rows.new_empty(group_count)
        sample_per_device[within_inverse] = sample_rows
        across_padded, across_members, across_inverse, across_position = (
            _pad_by_key(device_summary, sample_per_device)
        )
        across_patch_valid = torch.zeros(
            across_padded.shape[:2] + (patch_count,),
            dtype=torch.bool,
            device=tokens.device,
        )
        across_patch_valid[across_inverse, across_position] = device_patch_valid
        across_patch_valid &= across_members[..., None]
        updated_device_summary = self._attention_per_patch(
            self.across_devices,
            across_padded,
            across_patch_valid,
        )
        updated_device_summary = updated_device_summary[
            across_inverse, across_position
        ]

        row_link_update = link_updates[within_inverse, within_position]
        row_device_update = self.back_projection(updated_device_summary)[
            within_inverse
        ]
        delta = (row_link_update + row_device_update).masked_fill(
            ~row_patch_valid[..., None], 0.0
        )
        updated_rows = original_rows + self.dropout(delta)

        output = torch.zeros_like(tokens)
        output[valid_rows] = updated_rows
        return output.masked_fill(~patch_valid[..., None], 0.0)


class EncoderBlock(nn.Module):
    """Temporal attention, HLA, and a position-wise feed-forward network."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.temporal_norm = nn.LayerNorm(model_dim)
        self.temporal_attention = RotarySelfAttention(
            model_dim,
            num_heads,
            dropout,
        )
        self.hla = HierarchicalLinkAttention(model_dim, num_heads, dropout)
        self.feedforward_norm = nn.LayerNorm(model_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, link_count, patch_count, model_dim = tokens.shape
        flat_tokens = tokens.reshape(
            batch_size * link_count, patch_count, model_dim
        )
        flat_valid = patch_valid.reshape(batch_size * link_count, patch_count)
        active = flat_valid.any(dim=-1)
        temporal_delta = torch.zeros_like(flat_tokens)
        if bool(active.any()):
            temporal_delta[active] = self.temporal_attention(
                self.temporal_norm(flat_tokens[active]),
                flat_valid[active],
            )
        tokens = flat_tokens + self.dropout(temporal_delta)
        tokens = tokens.reshape(
            batch_size, link_count, patch_count, model_dim
        )
        tokens = tokens.masked_fill(~patch_valid[..., None], 0.0)

        tokens = self.hla(tokens, patch_valid, link_valid, device_ids)
        feedforward_delta = self.feedforward(
            self.feedforward_norm(tokens)
        )
        tokens = tokens + self.dropout(feedforward_delta)
        return tokens.masked_fill(~patch_valid[..., None], 0.0)


class HierarchyAwareEncoder(nn.Module):
    """Stack hierarchy-aware encoder blocks and apply final normalization."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    model_dim,
                    num_heads,
                    feedforward_dim,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        patch_valid: torch.Tensor,
        link_valid: torch.Tensor,
        device_ids: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens, patch_valid, link_valid, device_ids)
        tokens = self.final_norm(tokens)
        return tokens.masked_fill(~patch_valid[..., None], 0.0)
