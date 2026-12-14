#!/usr/bin/env python3
"""Read-only checker for the frozen K=3 encoder-ablation campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from module.data.locations import default_params
from module.data.device_plus_protocol import PRETRAIN10_KEYS, UNIFIED_SPLIT, pretrain_source_devices_by_dataset


def _count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-root", type=Path, default=Path(default_params["separate_file_path"]) / UNIFIED_SPLIT)
    args = parser.parse_args()
    root = args.split_root
    info = json.loads((root / "0_training_info.json").read_text(encoding="utf-8"))
    source_keys = [key.rsplit("_amp_", 1)[0] for key in PRETRAIN10_KEYS]
    missing = [key for key in source_keys if key not in (info.get("datasets_info") or {})]
    if missing:
        raise ValueError(f"split metadata missing pretraining sources: {missing}")
    counts = {}
    for source in source_keys:
        for role in ("train", "val"):
            path = root / f"{role}_{source}.txt"
            if not path.exists() or _count(path) == 0:
                raise ValueError(f"missing or empty split: {path}")
            counts[f"{role}_{source}"] = _count(path)
    print(json.dumps({
        "status": "OK",
        "split": root.name,
        "keys": list(PRETRAIN10_KEYS),
        "split_counts": counts,
        "addition_devices": {key: list(value) for key, value in pretrain_source_devices_by_dataset().items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
