#!/usr/bin/env python3
"""对已训练 probe checkpoint 做一次独立、只读的完整 channel-variation 评估。"""
import argparse
import json
import os
import re

_VARIANT_LABEL = re.compile(r"^(dev|ant|rand)([1-9][0-9]*)$")


def normalize_variants(variants):
    """Expand compact display labels into channel-variation specifications.

    The training launcher historically stored final columns as labels such as
    ``dev3`` or ``rand9``.  ``ChannelVariationDataset`` consumes the equivalent
    dictionary form, so resolve the labels here without changing the frozen
    evaluation suite.
    """

    normalized = []
    for variant in variants:
        if variant == "raw" or isinstance(variant, dict):
            normalized.append(variant)
            continue
        if not isinstance(variant, str):
            raise ValueError(
                f"channel-variation entry must be 'raw', a compact label, or a dict: {variant!r}"
            )
        match = _VARIANT_LABEL.fullmatch(variant)
        if match is None:
            raise ValueError(f"unknown compact channel-variation label: {variant!r}")
        axis, count_text = match.groups()
        count = int(count_text)
        if axis == "dev":
            normalized.append({"devices": list(range(count)), "name": variant})
        elif axis == "ant":
            normalized.append({"antennas": list(range(count)), "name": variant})
        else:
            normalized.append({"random": count, "name": variant})
    return normalized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--variants-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    variants = normalize_variants(json.loads(args.variants_json))
    from module.pipeline import Pipeline

    out_dir = os.path.join(os.path.dirname(args.output), "eval_runtime")
    pipe = Pipeline.from_pretrained(
        args.checkpoint,
        output_dir=out_dir,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        dataloader_num_workers=4,
        device="cuda:0",
    )
    result = pipe.evaluate_probes(names=["w"], test_channel_variation=variants, batch_size=args.batch_size)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print("FINAL FIVE-COLUMN EVAL " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
