"""Subcarrier selection utilities for paper tokenization v2.

The historical path (``v1_fixed_fold``) selects a fixed, band-spanning subset
when a dataset is constructed and then concatenates those rows inside each
link token.  The paper path (``v2_stratified_frequency``) is intentionally
separate:

* candidates come from the native raw-Zarr frequency axis;
* one candidate is selected from each contiguous stratum;
* SSL training uses a deterministic per-sample/per-epoch random selection;
* validation, downstream training, and inference use deterministic midpoints;
* a single selection is shared by every link in the sample.

This module contains no dataset-global RNG state.  All random choices require
an explicit ``torch.Generator``, which makes DDP workers and resumed runs
reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from module.data import SUBCARRIER_TOKEN_V1, SUBCARRIER_TOKEN_V2

_VERSION_ALIASES = {
    "v1": SUBCARRIER_TOKEN_V1,
    "legacy": SUBCARRIER_TOKEN_V1,
    "fixed": SUBCARRIER_TOKEN_V1,
    "fixed_fold": SUBCARRIER_TOKEN_V1,
    SUBCARRIER_TOKEN_V1: SUBCARRIER_TOKEN_V1,
    "v2": SUBCARRIER_TOKEN_V2,
    "stratified": SUBCARRIER_TOKEN_V2,
    "stratified_frequency": SUBCARRIER_TOKEN_V2,
    SUBCARRIER_TOKEN_V2: SUBCARRIER_TOKEN_V2,
}


def normalize_subcarrier_token_version(value: Optional[str]) -> str:
    """Return a canonical tokenization version or fail closed."""

    key = str(value or SUBCARRIER_TOKEN_V1).strip().lower()
    try:
        return _VERSION_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown subcarrier_token_version={value!r}; expected one of "
            f"{sorted(set(_VERSION_ALIASES.values()))}"
        ) from exc


def stratified_seed(base_seed: int, epoch: int, sample_index: int, source_id: int) -> int:
    """Mix the selection coordinates into a positive 63-bit PyTorch seed."""

    return (
        int(base_seed) * 1_000_003
        + int(epoch) * 97_409
        + int(sample_index) * 131
        + int(source_id) * 7_919
    ) & ((1 << 63) - 1)


def contiguous_strata(size: int, count: int) -> tuple[tuple[int, int], ...]:
    """Partition ``range(size)`` into ``count`` non-empty contiguous strata.

    Bounds are half-open and exactly follow ``floor(k * size / count)`` from
    the manuscript.
    """

    size = int(size)
    count = int(count)
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if size < count:
        raise ValueError(
            f"cannot form {count} non-empty strata from {size} candidates"
        )
    bounds = tuple(
        (k * size // count, (k + 1) * size // count)
        for k in range(count)
    )
    if any(end <= start for start, end in bounds):
        raise AssertionError(f"internal empty stratum: size={size}, count={count}")
    return bounds


@dataclass(frozen=True)
class StratifiedSubcarrierSelection:
    """A group-major selection from the native frequency axis."""

    storage_indices: tuple[int, ...]
    relative_coordinates: tuple[float, ...]
    frequency_group_ids: tuple[int, ...]


def _as_unique_int_tuple(values: Iterable[int], name: str) -> tuple[int, ...]:
    result = tuple(int(value) for value in values)
    if not result:
        raise ValueError(f"{name} must not be empty")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate values: {result}")
    return result


def _normalize_coordinate_values(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("frequency coordinate values must be a non-empty vector")
    if not np.isfinite(array).all():
        raise ValueError("frequency coordinate values contain NaN or infinity")
    lo = float(array.min())
    hi = float(array.max())
    if hi == lo:
        return np.zeros_like(array, dtype=np.float64)
    return (array - lo) / (hi - lo)


def select_stratified_subcarriers(
    candidates: Sequence[int],
    count_per_group: int,
    *,
    mode: str,
    generator: Optional[torch.Generator] = None,
    frequency_group_ids: Optional[Sequence[int]] = None,
    coordinate_values: Optional[Sequence[float]] = None,
) -> StratifiedSubcarrierSelection:
    """Select one subcarrier per contiguous stratum in every frequency group.

    ``candidates`` are storage-axis indices in their native frequency order.
    ``coordinate_values`` are aligned physical frequencies (or affine-equivalent
    FFT/tone indices).  Coordinates are normalized over the complete native
    candidate pool, not independently per band, so separated bands retain their
    relative location.
    """

    candidates = _as_unique_int_tuple(candidates, "candidates")
    if any(left >= right for left, right in zip(candidates, candidates[1:])):
        raise ValueError(
            "candidates must follow the strictly increasing native frequency "
            f"order, got {candidates[:10]}"
        )
    count_per_group = int(count_per_group)
    mode = str(mode).strip().lower()
    if mode not in {"random", "midpoint"}:
        raise ValueError(f"mode must be 'random' or 'midpoint', got {mode!r}")
    if mode == "random" and generator is None:
        raise ValueError("random stratified selection requires an explicit generator")

    if frequency_group_ids is None:
        group_ids = (0,) * len(candidates)
    else:
        group_ids = tuple(int(value) for value in frequency_group_ids)
        if len(group_ids) != len(candidates):
            raise ValueError(
                "frequency_group_ids must align with candidates: "
                f"{len(group_ids)} != {len(candidates)}"
            )

    if coordinate_values is None:
        coordinate_values = tuple(float(value) for value in candidates)
    if len(coordinate_values) != len(candidates):
        raise ValueError(
            "coordinate_values must align with candidates: "
            f"{len(coordinate_values)} != {len(candidates)}"
        )
    normalized = _normalize_coordinate_values(coordinate_values)

    # Preserve native first-occurrence order rather than sorting arbitrary
    # external group labels.
    ordered_groups = tuple(dict.fromkeys(group_ids))
    selected_positions: list[int] = []
    selected_groups: list[int] = []
    for group_id in ordered_groups:
        positions = [
            position
            for position, current_group in enumerate(group_ids)
            if current_group == group_id
        ]
        for start, end in contiguous_strata(len(positions), count_per_group):
            if mode == "random":
                local = int(
                    torch.randint(
                        start,
                        end,
                        (),
                        generator=generator,
                    ).item()
                )
            else:
                # Lower midpoint for an even-width stratum; deterministic and
                # exactly inside the half-open interval.
                local = (start + end - 1) // 2
            selected_positions.append(positions[local])
            selected_groups.append(group_id)

    return StratifiedSubcarrierSelection(
        storage_indices=tuple(candidates[position] for position in selected_positions),
        relative_coordinates=tuple(
            float(normalized[position]) for position in selected_positions
        ),
        frequency_group_ids=tuple(selected_groups),
    )


def infer_frequency_coordinate_values(dataset, candidates: Sequence[int]) -> tuple[float, ...]:
    """Infer an affine physical-frequency coordinate from raw-Zarr metadata.

    Explicit per-subcarrier frequencies take priority.  Logical tone indices
    are the next choice.  If neither exists, storage/FFT indices are used.
    For uniformly spaced OFDM tones this fallback is *exactly equivalent* after
    min-max normalization:

    ``(f_s-f_min)/(f_max-f_min) == (s-s_min)/(s_max-s_min)``.
    """

    candidates = tuple(int(value) for value in candidates)
    root = getattr(dataset, "root", None)
    attrs = getattr(root, "attrs", {}) if root is not None else {}

    csi = getattr(dataset, "csi_amp", None)
    if csi is None:
        csi = getattr(dataset, "csi", None)
    native_size = int(csi.shape[-2]) if csi is not None else max(candidates) + 1

    def aligned_vector(value) -> Optional[tuple[float, ...]]:
        try:
            vector = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if vector.size == native_size:
            return tuple(float(vector[index]) for index in candidates)
        if vector.size == len(candidates):
            return tuple(float(item) for item in vector)
        return None

    explicit_frequency_keys = (
        "subcarrier_frequencies_hz",
        "subcarrier_frequency_hz",
        "frequencies_hz",
        "frequency_hz",
    )
    logical_index_keys = (
        "subcarrier_indices",
        "subcarrier_indices_0based",
        "subcarrier_tone_indices",
        "tone_indices",
    )
    for key in explicit_frequency_keys + logical_index_keys:
        if key in attrs:
            resolved = aligned_vector(attrs[key])
            if resolved is not None:
                return resolved
        if root is not None and key in root:
            resolved = aligned_vector(root[key][:])
            if resolved is not None:
                return resolved

    center = None
    spacing = None
    for key in ("center_frequency_hz", "carrier_frequency_hz", "fc_hz"):
        if key in attrs:
            try:
                center = float(attrs[key])
                break
            except (TypeError, ValueError):
                pass
    for key in ("subcarrier_spacing_hz", "tone_spacing_hz"):
        if key in attrs:
            try:
                spacing = float(attrs[key])
                break
            except (TypeError, ValueError):
                pass
    if center is not None and spacing is not None:
        midpoint = (native_size - 1) / 2.0
        return tuple(center + (index - midpoint) * spacing for index in candidates)

    return tuple(float(index) for index in candidates)


def infer_frequency_group_ids(dataset, candidates: Sequence[int]) -> tuple[int, ...]:
    """Infer virtual frequency bands, currently used by Exposing-the-CSI."""

    group_count = int(
        getattr(dataset, "paper_frequency_group_count", None)
        or getattr(dataset, "band_num", None)
        or 1
    )
    if group_count <= 1:
        return (0,) * len(candidates)

    csi = getattr(dataset, "csi_amp", None)
    if csi is None:
        csi = getattr(dataset, "csi", None)
    if csi is None:
        raise ValueError("frequency-band grouping requires a readable CSI array")
    native_size = int(csi.shape[-2])
    groups = tuple(
        min(int(index) * group_count // native_size, group_count - 1)
        for index in candidates
    )
    missing = set(range(group_count)) - set(groups)
    if missing:
        raise ValueError(
            f"native candidate pool does not cover frequency group(s) {sorted(missing)}"
        )
    return groups


def canonicalize_selected_amplitude(
    amplitude: torch.Tensor,
    *,
    count_per_group: int,
    relative_coordinates: Sequence[float],
    frequency_group_count: int,
    promote_first_link_axis_to_device: bool = False,
    device_ids: Optional[Sequence[int]] = None,
):
    """Convert raw amplitude to ``device -> link -> selected-subcarrier`` rows.

    Args:
        amplitude: ``[D, *link_axes, G*K, T]`` after complex magnitude.
        promote_first_link_axis_to_device: XRFv2 stores receivers inside the
            first link axis under a singleton outer modality slot.  Enabling
            this flag reinterprets that receiver axis as the device axis.

    Returns:
        ``(rows, row_coordinates, chan_geo_id, chan_dev_id)``.
    """

    if amplitude.ndim < 4:
        raise ValueError(
            f"expected [D,*link_axes,F,T] amplitude, got {tuple(amplitude.shape)}"
        )
    if promote_first_link_axis_to_device:
        if amplitude.shape[0] != 1 or amplitude.ndim < 5:
            raise ValueError(
                "device-axis promotion expects [1, receiver, *link_axes, F, T], "
                f"got {tuple(amplitude.shape)}"
            )
        amplitude = amplitude.squeeze(0)

    D = int(amplitude.shape[0])
    F = int(amplitude.shape[-2])
    T = int(amplitude.shape[-1])
    K = int(count_per_group)
    G = int(frequency_group_count)
    if F != G * K:
        raise ValueError(
            f"selected frequency width {F} does not equal G*K={G}*{K}"
        )

    link_shape = tuple(int(value) for value in amplitude.shape[1:-2])
    A = int(np.prod(link_shape, dtype=np.int64))
    if A < 1:
        raise ValueError(f"raw amplitude has no link axis: {tuple(amplitude.shape)}")

    # Selection is group-major, hence the raw F axis is [G,K].  Folding G into
    # the link axis gives one K-subcarrier token stream per physical-link/band.
    structured = amplitude.reshape(D, A, G, K, T)
    rows = structured.reshape(D * A * G * K, T)

    coord = torch.as_tensor(
        relative_coordinates,
        dtype=amplitude.dtype,
        device=amplitude.device,
    )
    if coord.numel() != G * K:
        raise ValueError(
            f"relative coordinate count {coord.numel()} does not equal G*K={G*K}"
        )
    row_coordinates = (
        coord.reshape(1, 1, G, K)
        .expand(D, A, G, K)
        .reshape(-1)
    )

    if device_ids is None:
        device_id_tensor = torch.arange(D, dtype=torch.long, device=amplitude.device)
    else:
        device_id_tensor = torch.as_tensor(
            tuple(int(value) for value in device_ids),
            dtype=torch.long,
            device=amplitude.device,
        )
        if device_id_tensor.numel() != D:
            raise ValueError(
                f"device_ids length {device_id_tensor.numel()} does not match D={D}"
            )

    links_per_device = A * G
    chan_dev_id = device_id_tensor.repeat_interleave(links_per_device * K)
    local_link = torch.arange(
        links_per_device,
        dtype=torch.long,
        device=amplitude.device,
    ).repeat_interleave(K)
    chan_geo_id = torch.cat(
        [
            device_id * links_per_device + local_link
            for device_id in device_id_tensor
        ],
        dim=0,
    )
    return rows, row_coordinates, chan_geo_id, chan_dev_id
