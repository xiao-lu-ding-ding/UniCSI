"""Build a class-complete smoke split from a frozen classification split.

Truncating each split file can silently omit
classes, especially for SignFi.  This materializer instead selects a fixed
number of examples per class, independently inside each already-frozen
train/val/test partition.  It never moves samples across partitions, so all
recording/group leakage guarantees of the parent split are preserved.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from module.data.classification_tasks import benchmark_classification_tasks
from module.datasets_info import get_derived_zarr_path
from scripts.build_classification_split import SPLITS, read_names, store_index, write_names


def choose_per_class(
    names: list[str],
    labels_by_name: dict[str, int],
    num_classes: int,
    samples_per_class: int,
    seed: int,
) -> tuple[list[str], dict[int, int]]:
    by_class: dict[int, list[str]] = defaultdict(list)
    for name in names:
        if name not in labels_by_name:
            raise ValueError(f"split sample {name!r} is absent from its derived store")
        label = labels_by_name[name]
        if label < 1:
            raise ValueError(f"split sample {name!r} has negative label {label}")
        by_class[label].append(name)

    expected = set(range(1, num_classes + 1))
    missing = sorted(expected - set(by_class))
    if missing:
        raise ValueError(f"parent split is missing classes {missing}")

    selected: list[str] = []
    counts: dict[int, int] = {}
    for label in range(1, num_classes + 1):
        candidates = sorted(by_class[label])
        random.Random(seed + label * 1_000_003).shuffle(candidates)
        take = min(samples_per_class, len(candidates))
        if take < samples_per_class:
            raise ValueError(
                f"class {label} has only {len(candidates)} sample(s), "
                f"needs {samples_per_class}"
            )
        selected.extend(candidates[:take])
        counts[label] = take
    random.Random(seed + 97).shuffle(selected)
    return selected, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--output-split", type=Path, required=True)
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples_per_class <= 0:
        raise ValueError("--samples-per-class must be positive")
    if args.output_split.exists():
        raise FileExistsError(
            f"output split already exists and will not be overwritten: {args.output_split}"
        )

    source_info_path = args.source_split / "0_training_info.json"
    source_info = json.loads(source_info_path.read_text())
    args.output_split.mkdir(parents=True)
    report: dict[str, object] = {}
    try:
        for task_index, task in enumerate(benchmark_classification_tasks()):
            for source_index, (source, derived_key) in enumerate(
                zip(task.sources, task.dataset_keys("amp"))
            ):
                _, labels_by_name = store_index(
                    Path(get_derived_zarr_path(derived_key))
                )
                source_report = {}
                for split_index, split in enumerate(SPLITS):
                    parent_names = read_names(
                        args.source_split / f"{split}_{source.source_key}.txt"
                    )
                    selected, counts = choose_per_class(
                        parent_names,
                        labels_by_name,
                        task.num_classes,
                        args.samples_per_class,
                        args.seed
                        + task_index * 100_003
                        + source_index * 10_007
                        + split_index * 997,
                    )
                    write_names(
                        args.output_split / f"{split}_{source.source_key}.txt",
                        selected,
                    )
                    source_report[split] = {
                        "samples": len(selected),
                        "classes": len(counts),
                        "samples_per_class": args.samples_per_class,
                    }
                report.setdefault(task.name, {})[source.source_key] = source_report

        output_info = dict(source_info)
        output_info["classification_smoke"] = True
        output_info["classification_parent_split"] = str(args.source_split)
        output_info["classification_smoke_samples_per_class"] = args.samples_per_class
        output_info["classification_smoke_seed"] = args.seed
        (args.output_split / "0_training_info.json").write_text(
            json.dumps(output_info, indent=2, ensure_ascii=False) + "\n"
        )
        (args.output_split / "classification_smoke_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    except Exception:
        shutil.rmtree(args.output_split)
        raise

    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
