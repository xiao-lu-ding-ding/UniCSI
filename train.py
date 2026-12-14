"""Command-line interface for UniCSI self-supervised pretraining."""

import argparse
import os
from pathlib import Path

from module.data.locations import (
    default_params, get_derived_zarr_path, get_source_key,
    get_zarr_data_path, is_derived_key,
)
from runner import PRESETS, build_config, run


def check_data(config):
    """List resolved paths without importing the training stack or reading CSI."""
    split, keys = config["train_file"]
    root = Path(default_params["separate_file_path"]) / split
    files = [root / "0_training_info.json"]
    missing = []
    print(f"Split directory: {root}")
    for key in keys:
        resolve = get_derived_zarr_path if is_derived_key(key) else get_zarr_data_path
        path = Path(resolve(key))
        found = (path / ".zgroup").is_file() or (path / ".zmetadata").is_file()
        print(f"[{'found' if found else 'missing'}] {key} -> {path}")
        if not found:
            missing.append(key)
        files.extend(root / f"{role}_{get_source_key(key)}.txt" for role in ("train", "val"))
    absent = [f for f in files if not f.is_file() or not f.stat().st_size]
    for path in absent:
        print(f"[missing or empty] {path}")
    if missing or absent:
        raise SystemExit(f"Missing {len(missing)} Zarr stores and {len(absent)} split files.")
    print("Paths found. Array contents and label mappings have not been checked.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(PRESETS),
                        default=os.environ.get("RUN", "v2_pretrain_10ds_subcarrier_v2"))
    parser.add_argument("--check-data", action="store_true",
                        help="Check split files and Zarr group paths, then exit.")
    args = parser.parse_args()
    if args.check_data:
        _, config = build_config(args.preset)
        check_data(config)
    else:
        run(args.preset)


if __name__ == "__main__":
    main()
