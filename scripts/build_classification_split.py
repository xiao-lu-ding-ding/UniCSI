"""Materialize the canonical downstream classification split.

All heads and comparison methods must consume the files produced here instead
of implementing their own label filtering or random split.  The source split
contains recording/sample membership from the raw stores.  This script applies
only the task-level transformations declared in
``module.data.classification_tasks``:

* filter samples without a single class label (WiMANS);
* expand recording splits to activity segments (XRFv2/WAR/WiFiTAD);
* keep all OctoNet segments from one recording together;
* stratify sparse/high-cardinality tasks such as SignFi.

The output is immutable-by-default: an existing directory is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import zarr

from module.data.classification_tasks import (
    ClassificationTask,
    benchmark_classification_tasks,
    resolve_classification_task,
)
from module.datasets_info import (
    ZARR_DATA_PATH,
    default_params,
    get_derived_zarr_path,
)


SPLITS = ("train", "val", "test")


def read_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"missing source split file: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_names(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in names))


def split_counts(n: int, ratios: tuple[int, int, int]) -> tuple[int, int, int]:
    """Largest-remainder allocation; 7 samples at 6:1:3 becomes 4/1/2."""

    total = sum(ratios)
    exact = [n * ratio / total for ratio in ratios]
    counts = [int(value) for value in exact]
    remainder = n - sum(counts)
    order = sorted(
        range(len(ratios)),
        key=lambda i: (exact[i] - counts[i], ratios[i], -i),
        reverse=True,
    )
    for i in order[:remainder]:
        counts[i] += 1
    return tuple(counts)  # type: ignore[return-value]


def store_index(path: Path) -> tuple[list[str], dict[str, int]]:
    root = zarr.open_group(str(path), mode="r")
    names = np.asarray(root["sample_names"][:]).astype(str).tolist()
    labels = np.asarray(root["label"][:], dtype=np.int64).tolist()
    if len(names) != len(labels) or len(names) != len(set(names)):
        raise ValueError(f"invalid or duplicate sample_names in {path}")
    return names, dict(zip(names, labels))


def validate_label_space(
    task: ClassificationTask,
    derived_key: str,
    labels_by_name: dict[str, int],
) -> None:
    positive = sorted({label for label in labels_by_name.values() if label >= 1})
    expected = list(range(1, task.num_classes + 1))
    if positive != expected:
        raise ValueError(
            f"{task.name}/{derived_key}: expected contiguous labels "
            f"1..{task.num_classes}, got {positive[:5]}...{positive[-5:] if positive else []}"
        )


def stratified_split(
    names: list[str],
    labels_by_name: dict[str, int],
    ratios: tuple[int, int, int],
    seed: int,
) -> dict[str, list[str]]:
    by_class: dict[int, list[str]] = defaultdict(list)
    for name in names:
        label = labels_by_name[name]
        if label < 1:
            continue
        by_class[label].append(name)

    result = {split: [] for split in SPLITS}
    for label in sorted(by_class):
        items = sorted(by_class[label])
        random.Random(seed + label * 1_000_003).shuffle(items)
        n_train, n_val, n_test = split_counts(len(items), ratios)
        result["train"].extend(items[:n_train])
        result["val"].extend(items[n_train:n_train + n_val])
        result["test"].extend(items[n_train + n_val:n_train + n_val + n_test])

    for split_idx, split in enumerate(SPLITS):
        random.Random(seed + 97 * split_idx).shuffle(result[split])
    return result


def octonet_recording_name(segment_name: str) -> str:
    recording, marker, _ = segment_name.rpartition("-seg_")
    if not marker or not recording:
        raise ValueError(f"OctoNet segment lacks '-seg_' recording marker: {segment_name}")
    return recording


def grouped_stratified_split(
    names: list[str],
    labels_by_name: dict[str, int],
    ratios: tuple[int, int, int],
    seed: int,
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        groups[octonet_recording_name(name)].append(name)

    group_labels: dict[str, int] = {}
    for group, members in groups.items():
        labels = {labels_by_name[name] for name in members}
        if len(labels) != 1:
            raise ValueError(f"OctoNet recording {group!r} spans labels {sorted(labels)}")
        group_labels[group] = labels.pop()

    grouped = stratified_split(list(groups), group_labels, ratios, seed)
    return {
        split: [name for group in grouped[split] for name in sorted(groups[group])]
        for split in SPLITS
    }


def expand_recording_split(
    source_split: Path,
    source_key: str,
    segment_names: list[str],
) -> dict[str, list[str]]:
    by_recording: dict[str, list[str]] = defaultdict(list)
    for segment in segment_names:
        recording, marker, _ = segment.partition("#")
        if not marker:
            raise ValueError(f"segment name lacks '#': {segment}")
        by_recording[recording].append(segment)

    result = {}
    assigned: set[str] = set()
    for split in SPLITS:
        recordings = read_names(source_split / f"{split}_{source_key}.txt")
        unknown = [name for name in recordings if name not in by_recording]
        # Some source recordings can legitimately have no labeled segment.  They
        # contribute nothing; segment stores must never contain an unassigned item.
        if unknown:
            print(
                f"[classification_split] {source_key}/{split}: "
                f"{len(unknown)} recording(s) have no labeled segment"
            )
        selected = [
            segment
            for recording in recordings
            for segment in sorted(by_recording.get(recording, ()))
        ]
        result[split] = selected
        assigned.update(selected)

    missing = set(segment_names) - assigned
    if missing:
        raise ValueError(
            f"{source_key}: {len(missing)} segment(s) were not assigned by the recording split; "
            f"examples={sorted(missing)[:3]}"
        )
    return result


def validate_output(
    task: ClassificationTask,
    source_key: str,
    split_names: dict[str, list[str]],
    labels_by_name: dict[str, int],
) -> dict[str, object]:
    sets = {split: set(names) for split, names in split_names.items()}
    if any(len(sets[split]) != len(split_names[split]) for split in SPLITS):
        raise ValueError(f"{task.name}/{source_key}: duplicate name inside a split")
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise ValueError(f"{task.name}/{source_key}: split overlap detected")

    report: dict[str, object] = {}
    for split in SPLITS:
        missing = [name for name in split_names[split] if name not in labels_by_name]
        if missing:
            raise ValueError(
                f"{task.name}/{source_key}/{split}: {len(missing)} names absent from derived store"
            )
        labels = [labels_by_name[name] for name in split_names[split]]
        negatives = [label for label in labels if label < 1]
        if negatives:
            raise ValueError(
                f"{task.name}/{source_key}/{split}: selected {len(negatives)} negative labels"
            )
        classes = sorted(set(labels))
        report[split] = {
            "samples": len(labels),
            "classes": len(classes),
            "missing_classes": sorted(set(range(1, task.num_classes + 1)) - set(classes)),
        }
    return report


def parse_store_overrides(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not key or not path:
            raise ValueError(f"--store expects DERIVED_KEY=/absolute/path, got {value!r}")
        result[key] = Path(path)
    return result


def selected_tasks(names: list[str]) -> tuple[ClassificationTask, ...]:
    if not names:
        return benchmark_classification_tasks()
    tasks = []
    seen = set()
    for name in names:
        task = resolve_classification_task(name)
        if task.name not in seen:
            tasks.append(task)
            seen.add(task.name)
    return tuple(tasks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--output-split", type=Path, required=True)
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--store", action="append", default=[], metavar="KEY=PATH")
    parser.add_argument("--ratios", nargs=3, type=int, default=(6, 1, 3))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ratios = tuple(args.ratios)
    if any(value <= 0 for value in ratios):
        raise ValueError(f"all split ratios must be positive, got {ratios}")
    if args.output_split.exists():
        raise FileExistsError(
            f"output split already exists and will not be overwritten: {args.output_split}"
        )

    tasks = selected_tasks(args.task)
    overrides = parse_store_overrides(args.store)
    source_info_path = args.source_split / "0_training_info.json"
    source_info = json.loads(source_info_path.read_text())

    args.output_split.mkdir(parents=True)
    report: dict[str, object] = {}
    written_sources: set[str] = set()
    try:
        for task in tasks:
            derived_keys = task.dataset_keys("amp")
            for source_index, (source, derived_key) in enumerate(zip(task.sources, derived_keys)):
                if source.source_key in written_sources:
                    raise ValueError(
                        f"source {source.source_key!r} is selected by more than one materialized task; "
                        "choose either the canonical combined task or a direction-only diagnostic"
                    )
                written_sources.add(source.source_key)

                store_path = overrides.get(derived_key, Path(get_derived_zarr_path(derived_key)))
                names, labels_by_name = store_index(store_path)
                validate_label_space(task, derived_key, labels_by_name)
                policy = task.split_policy
                task_seed = args.seed + sum(ord(char) for char in task.name) + source_index * 10_007

                if policy == "stratified_class":
                    split_names = stratified_split(names, labels_by_name, ratios, task_seed)
                elif policy == "grouped_stratified_class":
                    split_names = grouped_stratified_split(names, labels_by_name, ratios, task_seed)
                elif policy == "recording_to_segment":
                    split_names = expand_recording_split(
                        args.source_split,
                        source.source_key,
                        names,
                    )
                elif policy in {"direct", "labeled_only"}:
                    split_names = {
                        split: read_names(
                            args.source_split / f"{split}_{source.source_key}.txt"
                        )
                        for split in SPLITS
                    }
                    if policy == "labeled_only":
                        split_names = {
                            split: [
                                name
                                for name in selected
                                if labels_by_name.get(name, -1) >= 1
                            ]
                            for split, selected in split_names.items()
                        }
                else:
                    raise ValueError(f"unknown split policy {policy!r} for task {task.name!r}")

                report.setdefault(task.name, {})[source.source_key] = validate_output(
                    task,
                    source.source_key,
                    split_names,
                    labels_by_name,
                )
                for split in SPLITS:
                    write_names(
                        args.output_split / f"{split}_{source.source_key}.txt",
                        split_names[split],
                    )

        source_datasets_info = dict(source_info.get("datasets_info", {}))
        missing_info = written_sources - set(source_datasets_info)
        if missing_info:
            # Older manually assembled source splits sometimes copied the txt
            # files but forgot to refresh 0_training_info.json.  Reconstruct the
            # missing read-only metadata from the registered raw stores rather
            # than silently omitting a task from the canonical split.
            from module.data.zarr_dataset_utils import get_zarr_info

            machine = default_params["machine"]
            for source_key in sorted(missing_info):
                source_datasets_info[source_key] = get_zarr_info(
                    ZARR_DATA_PATH[source_key][machine]
                )
                print(
                    f"[classification_split] rebuilt missing metadata for {source_key}"
                )
        output_info = dict(source_info)
        output_info["datasets_info"] = {
            key: value
            for key, value in source_datasets_info.items()
            if key in written_sources
        }
        output_info["classification_contract_version"] = 1
        output_info["classification_source_split"] = str(args.source_split)
        output_info["classification_tasks"] = {
            task.name: {
                "source_keys": list(task.source_keys),
                "derived_keys": list(task.dataset_keys("amp")),
                "num_classes": task.num_classes,
                "label_space": task.label_space,
                "sample_unit": task.sample_unit,
                "split_policy": task.split_policy,
                "max_clip_time": task.max_clip_time,
            }
            for task in tasks
        }
        (args.output_split / "0_training_info.json").write_text(
            json.dumps(output_info, indent=2, ensure_ascii=False) + "\n"
        )
        (args.output_split / "classification_split_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    except Exception:
        # The directory did not exist before this invocation, so removing a
        # partial output is safe and keeps failed builds from looking valid.
        shutil.rmtree(args.output_split)
        raise

    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
