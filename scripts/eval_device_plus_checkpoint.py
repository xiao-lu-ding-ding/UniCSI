#!/usr/bin/env python3
"""Paired no-update Device+ evaluation: source S versus full S union N."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from module.data.classification_tasks import resolve_classification_task
from module.data.device_plus_protocol import DEVICE_PARTITIONS, UNIFIED_SPLIT
from module.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DEVICE_PARTITIONS), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Device+ paired result: {output}")
    partition = DEVICE_PARTITIONS[args.dataset]
    task = resolve_classification_task(args.dataset)
    if task.source_keys != (partition.source_key,):
        raise RuntimeError(f"{args.dataset}: task/source mismatch")

    # Remove the S-only construction filter saved in the training checkpoint.
    # The two views below are then built from exactly the same held-out samples.
    pipe = Pipeline.from_pretrained(
        args.checkpoint,
        output_dir=str(output.parent / "eval_runtime"),
        chosen_devices_by_dataset={},
        device="cuda:0",
        eval_batch_size=args.batch_size,
        dataloader_num_workers=4,
    )
    configured_split, configured_keys = pipe.config["train_file"]
    if configured_split != UNIFIED_SPLIT or tuple(configured_keys) != (partition.derived_key,):
        raise RuntimeError(
            "checkpoint is not a matching Device+ downstream run: "
            f"train_file={(configured_split, configured_keys)!r}"
        )
    variants = [
        {"devices": list(partition.source_indices), "name": "S"},
        {"devices": list(range(len(partition.device_names))), "name": "S_plus_N"},
    ]
    results = pipe.evaluate_probes(names=["w"], test_channel_variation=variants, batch_size=args.batch_size)
    paired = results["w"]
    source, full = paired["S"], paired["S_plus_N"]
    if source["total"] != full["total"]:
        raise RuntimeError(
            f"paired Device+ views must use the same test examples: S={source['total']} vs S+N={full['total']}"
        )
    payload = {
        "protocol": "device-plus-v1",
        "split": UNIFIED_SPLIT,
        "dataset": args.dataset,
        "source_devices": list(partition.source_names),
        "new_devices": list(partition.new_names),
        "checkpoint": args.checkpoint,
        "metrics": paired,
        "delta_accuracy_s_plus_n_minus_s": full["accuracy"] - source["accuracy"],
        "delta_macro_f1_s_plus_n_minus_s": full["macro_f1"] - source["macro_f1"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("DEVICE_PLUS_PAIRED_EVAL " + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
