#!/usr/bin/env python3
"""Fail-closed data preflight for one paired Device+ downstream task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module.data.classification_tasks import resolve_classification_task
from module.data.locations import default_params
from module.data.device_plus_protocol import DEVICE_PARTITIONS, UNIFIED_SPLIT


def _split_sample_names(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        return {line.split(",", 1)[0].strip() for line in handle if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DEVICE_PARTITIONS), required=True)
    parser.add_argument(
        "--split-root", type=Path,
        default=Path(default_params["separate_file_path"]) / UNIFIED_SPLIT,
    )
    parser.add_argument("--machine", choices=("local",), default="local")
    args = parser.parse_args()

    import numpy as np
    import zarr

    from module.datasets_info import get_derived_zarr_config, get_derived_zarr_path

    partition = DEVICE_PARTITIONS[args.dataset]
    task = resolve_classification_task(args.dataset)
    if task.source_keys != (partition.source_key,):
        raise ValueError(f"{args.dataset}: classification task/source mismatch")
    layout = task.classification_layout("amp")
    split_key = str(layout[partition.derived_key]["split_key"])
    split_sets = {
        split: _split_sample_names(args.split_root / f"{split}_{split_key}.txt")
        for split in ("train", "val", "test")
    }
    if not all(split_sets.values()):
        raise ValueError(f"{args.dataset}: an S-only downstream split is empty")
    if (split_sets["train"] & split_sets["val"] or
            split_sets["train"] & split_sets["test"] or
            split_sets["val"] & split_sets["test"]):
        raise ValueError(f"{args.dataset}: train/val/test sample membership overlaps")

    path = Path(get_derived_zarr_path(partition.derived_key, args.machine))
    root = zarr.open(str(path), mode="r")
    cfg = get_derived_zarr_config(partition.derived_key)
    stored_names = tuple(str(name) for name in root.attrs.get("devices", ()))
    effective_names = tuple(cfg.get("device_names_override") or stored_names)
    if effective_names != partition.device_names:
        raise ValueError(
            f"{args.dataset}: effective devices {effective_names} != frozen {partition.device_names}"
        )
    subcarrier_count = len(root.attrs.get("subcarrier_indices", ()))
    if subcarrier_count <= 0:
        raise ValueError(f"{args.dataset}: missing stored subcarrier metadata")
    sample_names = np.asarray(root["sample_names"][:]).astype(str)
    index_by_name = {str(name): index for index, name in enumerate(sample_names.tolist())}
    required = set().union(*split_sets.values())
    missing = required - set(index_by_name)
    if missing:
        raise ValueError(
            f"{args.dataset}: {len(missing)} split samples absent from {path}; "
            f"examples={sorted(missing)[:3]}"
        )
    channel_counts = np.asarray(
        root["channel_count"][[index_by_name[name] for name in sorted(required)]],
        dtype=np.int64,
    )
    denominator = len(effective_names) * subcarrier_count
    if np.any(channel_counts % denominator):
        raise ValueError(
            f"{args.dataset}: split channel counts are incompatible with D={len(effective_names)}, "
            f"S={subcarrier_count}"
        )
    antenna_counts = np.unique(channel_counts // denominator)
    if antenna_counts.size != 1:
        raise ValueError(f"{args.dataset}: split has inconsistent A={antenna_counts.tolist()}")
    print(
        f"[device-plus-downstream] {args.dataset}: D={len(effective_names)} "
        f"A={int(antenna_counts[0])} S={subcarrier_count}; "
        f"S={partition.source_names}; N={partition.new_names}; "
        f"split={split_key} train/val/test="
        f"{len(split_sets['train'])}/{len(split_sets['val'])}/{len(split_sets['test'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
