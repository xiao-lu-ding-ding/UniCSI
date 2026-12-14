#!/usr/bin/env python3
"""Fail-closed launcher for the controlled encoder-ablation SSL campaign.

This launcher deliberately owns the small set of environment variables which
choose encoder structure.  It is used for both the real-data smoke
and the formal primary/addition jobs, so a stale shell cannot turn one
ablation into another.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module.data.device_plus_protocol import PRETRAIN10_KEYS, UNIFIED_SPLIT, pretrain_source_devices_by_dataset
from module.pipeline import Pipeline
from runner import build_config


VARIANTS: dict[str, dict[str, Any]] = {
    "nofold_k3": {
        "paper_name": "w/o subcarrier folding (K=3)",
        "csi_exp": "pma",
        "csi_attn": "HierarchicalLinkAttention",
        "fold_s": 1,
        "attention": "HierarchicalLinkAttention",
    },
    "flat": {
        "paper_name": "Flat link MSA (w/o device hierarchy)",
        "csi_exp": "exp1",
        "csi_attn": None,
        "fold_s": 3,
        "attention": "GroupSelfAttention_zp",
    },
    "nohla": {
        "paper_name": "w/o HLA",
        "csi_exp": "noattn",
        "csi_attn": None,
        "fold_s": 3,
        "attention": None,
    },
}

STRUCTURE_ENV = (
    "CSI_EXP",
    "CSI_ATTN",
    "CSI_LAYER_NUM",
    "CSI_STAGE",
    "CSI_SUBCARRIER_NUM",
)


def configure_variant_environment(variant: str) -> dict[str, Any]:
    """Clear stale structure knobs, then install exactly one known variant."""

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choices={sorted(VARIANTS)}")
    for name in STRUCTURE_ENV:
        os.environ.pop(name, None)
    spec = VARIANTS[variant]
    os.environ["CSI_EXP"] = str(spec["csi_exp"])
    os.environ["CSI_LAYER_NUM"] = "4"
    os.environ["CSI_STAGE"] = "pretrain"
    if spec["csi_attn"] is not None:
        os.environ["CSI_ATTN"] = str(spec["csi_attn"])
    return dict(spec)


def build_runtime_config(
    *,
    variant: str,
    pool: str,
    mode: str,
    output_dir: Path,
    batch_size: int,
    gradient_accumulation_steps: int,
    stop_after_steps: int | None,
    workers: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve a complete run config without launching a trainer."""

    if pool not in {"primary", "addition"}:
        raise ValueError("pool must be primary or addition")
    if mode not in {"smoke", "preflight", "formal"}:
        raise ValueError("mode must be smoke, preflight, or formal")
    if batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    # In a torchrun launch every rank resolves the same immutable config.  Only
    # rank 0 owns output-directory admission; nonzero ranks must be allowed to
    # observe the directory created by rank 0 rather than racing it.
    is_rank_zero = int(os.environ.get("RANK", "0")) == 0
    if output_dir.exists() and is_rank_zero:
        raise FileExistsError(f"refusing to reuse output directory: {output_dir}")
    if mode == "smoke" and stop_after_steps != 5:
        raise ValueError("the controlled smoke must stop after exactly 5 optimizer steps")
    if mode == "preflight" and stop_after_steps != 2:
        raise ValueError("the host preflight must stop after exactly 2 optimizer steps")
    if mode == "formal" and stop_after_steps is not None:
        raise ValueError("formal runs must not use stop_after_steps")

    spec = configure_variant_environment(variant)
    preset = "v2_pretrain_10ds" if pool == "primary" else "v2_pretrain_device_plus"
    overrides: dict[str, Any] = {
        "output_dir": str(output_dir),
        "batch_size": int(batch_size),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "epochs": 60,
        "learning_rate": 1e-4,
        "seed": 42,
        "initial_norm": "LN",
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "eval_reconstruction_loss": True,
        "save_only_model": False,
        "max_grad_norm": 1.0,
    }
    if workers is not None:
        overrides["dataloader_num_workers"] = int(workers)
        overrides["dataloader_persistent_workers"] = False
        overrides["dataloader_prefetch_factor"] = None
    if mode in {"smoke", "preflight"}:
        overrides.update(
            stop_after_steps=5 if mode == "smoke" else 2,
            # Smoke validates five real optimizer updates only.  It must not
            # turn the planned-stop callback into a full validation pass.
            stop_evaluate_on_stop=False,
            logging_steps=1,
            eval_strategy="no",
            track_best_model=False,
            save_steps=1_000_000,
            save_total_limit=1,
        )
    else:
        overrides.update(
            logging_steps=1000,
            eval_steps=1000,
            save_steps=1000,
            save_total_limit=3,
        )
    _run_name, config = build_config(preset, overrides)
    if tuple(config["train_file"][1]) != PRETRAIN10_KEYS:
        raise AssertionError("pretraining pool drifted from PRETRAIN10_KEYS")
    if config["train_file"][0] != UNIFIED_SPLIT:
        raise AssertionError("pretraining split drifted from 613_unified_v2")
    if pool == "addition" and config.get("chosen_devices_by_dataset") != pretrain_source_devices_by_dataset():
        raise AssertionError("addition-safe selected-device map drifted")
    return config, spec


def _channel_attention_name(pipe: Pipeline) -> str | None:
    module = getattr(pipe.model.encoder.attn_block_list[0], "channel_attn", None)
    return None if module is None else type(module).__name__


def verify_structure(pipe: Pipeline, spec: dict[str, Any]) -> dict[str, Any]:
    """Inspect the instantiated model rather than trusting environment text."""

    actual_fold = int(pipe.model.fold_S)
    actual_attention = _channel_attention_name(pipe)
    if actual_fold != int(spec["fold_s"]):
        raise AssertionError(f"fold_S={actual_fold}, expected {spec['fold_s']}")
    if actual_attention != spec["attention"]:
        raise AssertionError(
            f"channel attention={actual_attention!r}, expected {spec['attention']!r}"
        )
    return {
        "fold_S": actual_fold,
        "channel_attention": actual_attention,
        "input_contract": "derived amp_f16_sub3 only (not all original subcarriers)",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--pool", choices=("primary", "addition"), required=True)
    parser.add_argument("--mode", choices=("smoke", "preflight", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--gradient-accumulation-steps", type=int, required=True)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config, spec = build_runtime_config(
        variant=args.variant,
        pool=args.pool,
        mode=args.mode,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        stop_after_steps=args.stop_after_steps,
        workers=args.workers,
    )
    pipe = Pipeline(config)
    structure = verify_structure(pipe, spec)
    manifest = {
        "variant": args.variant,
        "paper_name": spec["paper_name"],
        "pool": args.pool,
        "mode": args.mode,
        "structure": structure,
        "run_config": {key: value for key, value in config.items() if key != "device"},
        "chosen_devices_by_dataset": config.get("chosen_devices_by_dataset"),
    }
    if int(os.environ.get("RANK", "0")) == 0:
        with (args.output_dir / "encoder_ablation_manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        print(json.dumps({"encoder_ablation": manifest}, sort_keys=True), flush=True)
    if args.validate_only:
        return
    pipe.train()


if __name__ == "__main__":
    main()
