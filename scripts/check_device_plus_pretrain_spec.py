#!/usr/bin/env python3
"""Fail-closed preflight for the frozen Device+ SSL campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module.data.locations import default_params
from module.data.device_plus_protocol import (
    DEVICE_PLUS_PROTOCOL_VERSION,
    DEVICE_PARTITIONS,
    HELD_OUT_PRETRAIN_KEYS,
    PRETRAIN10_KEYS,
    UNIFIED_SPLIT,
    XRFV2_DEVICE_NAMES,
    pretrain_source_devices_by_dataset,
    validate_device_plus_protocol,
)


PRETRAIN_SOURCE_KEYS = (
    "widar3_0",
    "xrf55_0",
    "wicv_0",
    "exposing_0",
    "wigitation_0",
    "wimans_0",
    "wifitad_0",
    "ntufi_har_0",
    "mmfi_0",
    "war_0",
)


def _nonempty_line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def check_split(split_root: Path) -> None:
    info_path = split_root / "0_training_info.json"
    with info_path.open("r", encoding="utf-8") as handle:
        info = json.load(handle)
    datasets_info = info.get("datasets_info") or {}

    missing_sources = set(PRETRAIN_SOURCE_KEYS) - set(datasets_info)
    if missing_sources:
        raise ValueError(f"split metadata is missing SSL sources: {sorted(missing_sources)}")

    for split_name in ("train", "val"):
        for source_key in PRETRAIN_SOURCE_KEYS:
            path = split_root / f"{split_name}_{source_key}.txt"
            count = _nonempty_line_count(path)
            if count <= 0:
                raise ValueError(f"{path} is empty")

    for source_key, partition in DEVICE_PARTITIONS.items():
        attrs = (datasets_info.get(source_key) or {}).get("attrs") or {}
        raw_names = tuple(str(name) for name in attrs.get("devices") or ())
        if source_key == "xrfv2_0":
            if raw_names != ("wifi",):
                raise ValueError(
                    "XRFv2 raw metadata changed; review the receiver-axis override before running: "
                    f"{raw_names}"
                )
        elif raw_names != partition.device_names:
            raise ValueError(
                f"{source_key}: split devices {raw_names} != frozen protocol "
                f"{partition.device_names}"
            )


def check_campaign_spec(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("protocol_version") != DEVICE_PLUS_PROTOCOL_VERSION:
        raise ValueError(f"{path}: protocol_version drift")
    if spec.get("preset") != "v2_pretrain_device_plus":
        raise ValueError(f"{path}: wrong preset")
    if spec.get("split") != UNIFIED_SPLIT:
        raise ValueError(f"{path}: split drift")
    if tuple(spec.get("pretrain_keys") or ()) != PRETRAIN10_KEYS:
        raise ValueError(f"{path}: pretrain pool drift")
    spec_map = {
        key: tuple(indices)
        for key, indices in (spec.get("pretrain_source_devices_by_dataset") or {}).items()
    }
    if spec_map != pretrain_source_devices_by_dataset():
        raise ValueError(f"{path}: Device+ SSL source-device map drift")
    if tuple(spec.get("held_out_from_ssl") or ()) != HELD_OUT_PRETRAIN_KEYS:
        raise ValueError(f"{path}: held-out pool drift")
    spec_partitions = spec.get("device_partitions") or {}
    for source_key, partition in DEVICE_PARTITIONS.items():
        current = spec_partitions.get(source_key) or {}
        if tuple(current.get("S") or ()) != partition.source_names:
            raise ValueError(f"{path}: {source_key} S-name drift")
        if tuple(current.get("N") or ()) != partition.new_names:
            raise ValueError(f"{path}: {source_key} N-name drift")


def _split_sample_names(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        return {
            line.split(",", 1)[0].strip()
            for line in handle
            if line.strip()
        }


def check_live_stores(machine: str, split_root: Path) -> None:
    import numpy as np
    import zarr

    from module.datasets_info import (
        get_derived_zarr_config,
        get_derived_zarr_path,
    )

    selected_map = pretrain_source_devices_by_dataset()
    source_by_derived = dict(zip(PRETRAIN10_KEYS, PRETRAIN_SOURCE_KEYS))
    keys = list(PRETRAIN10_KEYS) + [
        DEVICE_PARTITIONS["octonet_0"].derived_key,
        "xrfv2_0_amp_f16_sub3_seg_v1",
    ]
    for key in keys:
        path = Path(get_derived_zarr_path(key, machine))
        root = zarr.open(str(path), mode="r")
        cfg = get_derived_zarr_config(key)
        stored_names = tuple(str(name) for name in root.attrs.get("devices", ()))
        effective_names = tuple(cfg.get("device_names_override") or stored_names)
        subcarrier_count = len(root.attrs.get("subcarrier_indices", ()))
        sample_names = np.asarray(root["sample_names"][:]).astype(str)
        stored_samples = {
            str(name): index for index, name in enumerate(sample_names.tolist())
        }
        geometry_indices = None
        if key in source_by_derived:
            referenced_samples = set()
            for split_name in ("train", "val"):
                split_samples = _split_sample_names(
                    split_root / f"{split_name}_{source_by_derived[key]}.txt"
                )
                missing = split_samples - set(stored_samples)
                if missing:
                    raise ValueError(
                        f"{key}: {len(missing)} {split_name} samples are absent from "
                        f"the derived store; examples={sorted(missing)[:3]}"
                    )
                referenced_samples.update(split_samples)
            geometry_indices = [
                stored_samples[name] for name in sorted(referenced_samples)
            ]
        all_channel_counts = np.asarray(root["channel_count"][:], dtype=np.int64)
        geometry_channel_counts = (
            all_channel_counts
            if geometry_indices is None
            else all_channel_counts[geometry_indices]
        )
        channel_counts = np.unique(geometry_channel_counts)
        denominator = len(effective_names) * subcarrier_count
        if not effective_names or subcarrier_count <= 0:
            raise ValueError(f"{key}: missing effective device/subcarrier metadata")
        if np.any(channel_counts % denominator):
            raise ValueError(
                f"{key}: channel_count={channel_counts.tolist()} is incompatible with "
                f"D={len(effective_names)}, S={subcarrier_count}"
            )
        antenna_counts = np.unique(channel_counts // denominator)
        if antenna_counts.size != 1:
            raise ValueError(f"{key}: inconsistent antenna counts {antenna_counts.tolist()}")
        selected = selected_map.get(key, tuple(range(len(effective_names))))
        if any(index < 0 or index >= len(effective_names) for index in selected):
            raise ValueError(f"{key}: invalid selected device indices {selected}")
        print(
            f"[live] {key}: samples={int(root.attrs['num_samples'])} "
            f"D={len(effective_names)} A={int(antenna_counts[0])} S={subcarrier_count} "
            f"selected={tuple(effective_names[index] for index in selected)}"
        )

    xrf_cfg = get_derived_zarr_config("xrfv2_0_amp_f16_sub3_seg_v1")
    if tuple(xrf_cfg.get("device_names_override") or ()) != XRFV2_DEVICE_NAMES:
        raise ValueError("XRFv2 receiver-axis override does not match the frozen protocol")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split-root",
        type=Path,
        default=Path(default_params["separate_file_path"]) / UNIFIED_SPLIT,
    )
    parser.add_argument(
        "--campaign-spec",
        type=Path,
        default=Path("scripts/campaign_specs/device_plus_pretrain_20260725.json"),
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--machine",
        choices=("local",),
        default="local",
    )
    args = parser.parse_args()

    validate_device_plus_protocol()
    check_campaign_spec(args.campaign_spec)
    if set(PRETRAIN10_KEYS) & set(HELD_OUT_PRETRAIN_KEYS):
        raise ValueError("held-out pretraining leakage")
    check_split(args.split_root)
    print(
        "[spec] Device+ protocol OK: 10 SSL datasets, five multi-device S-only "
        "sources, seven held-out derived views absent"
    )
    if args.live:
        check_live_stores(args.machine, args.split_root)


if __name__ == "__main__":
    main()
