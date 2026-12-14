"""Audit downstream split coverage, overlap, and label validity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import zarr


def read_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--store", action="append", nargs=2, metavar=("DATASET", "PATH"), required=True)
    args = parser.parse_args()

    result = {}
    for dataset, store_path in args.store:
        group = zarr.open_group(store_path, mode="r")
        names = np.asarray(group["sample_names"][:]).astype(str)
        labels = np.asarray(group["label"][:], dtype=np.int64)
        mapping = dict(zip(names.tolist(), labels.tolist()))
        split_names = {
            split: read_names(args.split / f"{split}_{dataset}.txt")
            for split in ("train", "val", "test")
        }
        all_classes = sorted(set(labels[labels >= 0].tolist()))
        per_split = {}
        for split, selected in split_names.items():
            missing = [name for name in selected if name not in mapping]
            selected_labels = [mapping[name] for name in selected if name in mapping]
            classes = sorted(set(label for label in selected_labels if label >= 0))
            per_split[split] = {
                "n": len(selected),
                "missing_names": len(missing),
                "negative_labels": sum(label < 0 for label in selected_labels),
                "classes": len(classes),
                "missing_classes": sorted(set(all_classes) - set(classes)),
            }
        sets = {key: set(value) for key, value in split_names.items()}
        result[dataset] = {
            "store_classes": len(all_classes),
            "train_val_overlap": len(sets["train"] & sets["val"]),
            "train_test_overlap": len(sets["train"] & sets["test"]),
            "val_test_overlap": len(sets["val"] & sets["test"]),
            "splits": per_split,
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
