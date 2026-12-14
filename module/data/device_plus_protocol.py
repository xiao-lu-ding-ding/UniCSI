"""Frozen dataset/device partition for the Device+ experiment.

Device+ asks whether an encoder and downstream head can consume devices that
were absent from both SSL pretraining and labelled downstream training.  The
source/new-device split is therefore fixed before any Device+ result is read.

This module deliberately has no torch/zarr dependency so the protocol can be
audited on a login machine before a remote campaign is launched.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Dict, Tuple


DEVICE_PLUS_PROTOCOL_VERSION = "device-plus-v1"
UNIFIED_SPLIT = "613_unified_v2"


PRETRAIN10_KEYS: Tuple[str, ...] = (
    "widar3_0_amp_f16_sub3_ts200_v1",
    "xrf55_0_amp_f16_sub3_idx2_v1",
    "wicv_0_amp_f16_sub3_ts200_v1",
    "exposing_0_amp_f16_sub3band4_v1",
    "wigitation_0_amp_f16_sub3_v1",
    "wimans_0_amp_f16_sub3_v1",
    "wifitad_0_amp_f16_sub3_v1",
    "ntufi_har_0_amp_f16_sub3_v1",
    "mmfi_0_amp_f16_sub3_v1",
    "war_0_amp_f16_sub3_v1",
)

HELD_OUT_PRETRAIN_KEYS: Tuple[str, ...] = (
    "octonet_0_amp_f16_sub3_v1",
    "xrfv2_0_amp_f16_sub3_rec_v1",
    "csida_0_amp_f16_sub3_v1",
    "signfi_0_amp_f16_sub3_v1",
    "signfi_1_amp_f16_sub3_v1",
    "signfi_2_amp_f16_sub3_v1",
    "wiar_0_amp_f16_sub3_v1",
)


@dataclass(frozen=True)
class DevicePartition:
    source_key: str
    derived_key: str
    device_names: Tuple[str, ...]
    source_indices: Tuple[int, ...]
    new_indices: Tuple[int, ...]
    pretrain_included: bool
    note: str = ""

    @property
    def source_names(self) -> Tuple[str, ...]:
        return tuple(self.device_names[index] for index in self.source_indices)

    @property
    def new_names(self) -> Tuple[str, ...]:
        return tuple(self.device_names[index] for index in self.new_indices)


# Partitions are label-blind and frozen before training.  For WiCV and
# Wi-Gitation, the candidate new-device set is restricted to devices present in
# every usable recording; this prevents intrinsic source-data absence from
# silently turning a Device+ example into a source-only example.
DEVICE_PARTITIONS: Dict[str, DevicePartition] = {
    "widar3_0": DevicePartition(
        source_key="widar3_0",
        derived_key="widar3_0_amp_f16_sub3_ts200_v1",
        device_names=("r1", "r2", "r3", "r4", "r5", "r6"),
        source_indices=(0, 3, 4, 5),
        new_indices=(1, 2),
        pretrain_included=True,
    ),
    "xrf55_0": DevicePartition(
        source_key="xrf55_0",
        derived_key="xrf55_0_amp_f16_sub3_idx2_v1",
        device_names=("lb", "lf", "rb"),
        source_indices=(1, 2),
        new_indices=(0,),
        pretrain_included=True,
    ),
    "wicv_0": DevicePartition(
        source_key="wicv_0",
        derived_key="wicv_0_amp_f16_sub3_ts200_v1",
        device_names=("r1", "r2", "r3"),
        source_indices=(1, 2),
        new_indices=(0,),
        pretrain_included=True,
        note="r1 is used as N; the choice is independent of activity labels.",
    ),
    "exposing_0": DevicePartition(
        source_key="exposing_0",
        derived_key="exposing_0_amp_f16_sub3band4_v1",
        device_names=("a", "b", "c"),
        source_indices=(0, 2),
        new_indices=(1,),
        pretrain_included=True,
    ),
    "wigitation_0": DevicePartition(
        source_key="wigitation_0",
        derived_key="wigitation_0_amp_f16_sub3_v1",
        device_names=("0", "1", "3", "4"),
        source_indices=(0, 2, 3),
        new_indices=(1,),
        pretrain_included=True,
        note="node 1 is used as N because it is available in every usable recording.",
    ),
    "octonet_0": DevicePartition(
        source_key="octonet_0",
        derived_key="octonet_0_amp_f16_sub3_v1",
        device_names=("node_1", "node_2", "node_3", "node_4"),
        source_indices=(0, 2, 3),
        new_indices=(1,),
        pretrain_included=False,
    ),
    "xrfv2_0": DevicePartition(
        source_key="xrfv2_0",
        derived_key="xrfv2_0_amp_f16_sub3_seg_v1",
        device_names=("receiver_1", "receiver_2", "receiver_3"),
        source_indices=(0, 1),
        new_indices=(2,),
        pretrain_included=False,
        note="The derived axis is three receivers, each with three antenna links.",
    ),
}


XRFV2_DEVICE_NAMES: Tuple[str, ...] = DEVICE_PARTITIONS["xrfv2_0"].device_names


def _round_one_third(device_count: int) -> int:
    """Round D/3 to nearest integer (half-up), with at least one new device."""

    return max(1, floor(device_count / 3.0 + 0.5))


def validate_device_plus_protocol() -> None:
    """Fail closed if the frozen partition or pretraining pool is inconsistent."""

    if len(PRETRAIN10_KEYS) != 10 or len(set(PRETRAIN10_KEYS)) != 10:
        raise ValueError("PRETRAIN10_KEYS must contain exactly ten unique datasets")
    overlap = set(PRETRAIN10_KEYS) & set(HELD_OUT_PRETRAIN_KEYS)
    if overlap:
        raise ValueError(f"held-out datasets leaked into SSL pretraining: {sorted(overlap)}")

    included_multi = set()
    for source_key, partition in DEVICE_PARTITIONS.items():
        if source_key != partition.source_key:
            raise ValueError(f"partition key mismatch: {source_key} != {partition.source_key}")
        device_count = len(partition.device_names)
        source_set = set(partition.source_indices)
        new_set = set(partition.new_indices)
        expected = set(range(device_count))
        if not source_set or not new_set:
            raise ValueError(f"{source_key}: source and new device sets must both be non-empty")
        if source_set & new_set or source_set | new_set != expected:
            raise ValueError(f"{source_key}: S and N must be a disjoint partition of all devices")
        if len(new_set) != _round_one_third(device_count):
            raise ValueError(
                f"{source_key}: expected |N|={_round_one_third(device_count)}, "
                f"got {len(new_set)}"
            )
        if partition.pretrain_included:
            included_multi.add(partition.derived_key)

    expected_multi = set(PRETRAIN10_KEYS[:5])
    if included_multi != expected_multi:
        raise ValueError(
            "Device+ pretraining partitions do not match the five multi-device "
            f"members of PRETRAIN10_KEYS: {sorted(included_multi ^ expected_multi)}"
        )


def pretrain_source_devices_by_dataset() -> Dict[str, Tuple[int, ...]]:
    """Return per-derived-dataset S-device indices for addition-safe SSL."""

    validate_device_plus_protocol()
    return {
        partition.derived_key: partition.source_indices
        for partition in DEVICE_PARTITIONS.values()
        if partition.pretrain_included
    }


validate_device_plus_protocol()
