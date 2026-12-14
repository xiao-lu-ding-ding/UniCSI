#!/usr/bin/env python3
"""Materialize the immutable unified split used by the current 10-source SSL pool.

The previous ``613_unified_v1`` predates WAR's recording-level SSL view and
contains only ``war_0__segment`` classification files.  This migration copies
the complete unified split, derives label-blind WAR recording membership from
the segment membership, and freezes the current ten-source pretraining list.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")
PRETRAIN10_SOURCE_KEYS = (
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


def read_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate sample names in {path}")
    return names


def write_names(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in names))


def war_recording_name(segment_name: str) -> str:
    recording, marker, suffix = segment_name.partition("#")
    if not marker or not suffix.startswith("seg"):
        raise ValueError(f"unexpected WAR segment name: {segment_name!r}")
    return recording


def validate_disjoint(output: Path, source_key: str) -> dict[str, int]:
    sets = {
        split: set(read_names(output / f"{split}_{source_key}.txt"))
        for split in SPLITS
    }
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise ValueError(f"{source_key}: train/val/test overlap")
    return {split: len(sets[split]) for split in SPLITS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-split", type=Path, required=True)
    parser.add_argument("--output-split", type=Path, required=True)
    args = parser.parse_args()

    if args.output_split.exists():
        raise FileExistsError(
            f"output split already exists and will not be overwritten: {args.output_split}"
        )
    shutil.copytree(args.input_split, args.output_split)
    try:
        # Every current WAR activity segment maps to its parent raw recording.
        # Membership is inherited before any model result is observed.
        for split in SPLITS:
            segments = read_names(args.output_split / f"{split}_war_0__segment.txt")
            recordings = [war_recording_name(name) for name in segments]
            if len(recordings) != len(set(recordings)):
                raise ValueError(
                    f"WAR {split}: multiple activity segments map to the same recording"
                )
            write_names(args.output_split / f"{split}_war_0.txt", recordings)

        report = {
            source_key: validate_disjoint(args.output_split, source_key)
            for source_key in PRETRAIN10_SOURCE_KEYS
        }

        info_path = args.output_split / "0_training_info.json"
        info = json.loads(info_path.read_text())
        info["pretrain_sources"] = list(PRETRAIN10_SOURCE_KEYS)
        info["unified_split_revision"] = "pretrain10-v2"
        info["parent_unified_split"] = str(args.input_split)
        info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")

        report_path = args.output_split / "unified_split_report.json"
        old_report = json.loads(report_path.read_text()) if report_path.exists() else {}
        old_report["pretrain10_v2"] = report
        old_report["war_recording_membership_source"] = "war_0__segment"
        report_path.write_text(
            json.dumps(old_report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    except Exception:
        shutil.rmtree(args.output_split)
        raise

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
