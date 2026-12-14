#!/usr/bin/env python3
"""Train one no-update Device+ downstream model on the frozen source devices.

This launcher is intentionally separate from the generic LODO helper.  It
constructs train *and* validation datasets with only the registered source
device set S, so checkpoint selection cannot observe the new-device set N.
The paired S / S+N evaluation is performed by
``eval_device_plus_checkpoint.py`` after training has completed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from module.data.classification_tasks import resolve_classification_task
from module.data.device_plus_protocol import (
    DEVICE_PARTITIONS,
    PRETRAIN10_KEYS,
    UNIFIED_SPLIT,
    pretrain_source_devices_by_dataset,
)
from module.pipeline import Pipeline


def _require_env(name: str, value: str) -> None:
    current = os.environ.get(name)
    if current is not None and current.strip().lower() != value.lower():
        raise RuntimeError(f"{name}={current!r} conflicts with frozen Device+ value {value!r}")
    os.environ[name] = value


def _partition_and_task(dataset: str):
    partition = DEVICE_PARTITIONS[dataset]
    task = resolve_classification_task(dataset)
    if task.source_keys != (partition.source_key,):
        raise RuntimeError(
            f"{dataset}: canonical classification task sources {task.source_keys} do not match "
            f"Device+ source {partition.source_key}"
        )
    return partition, task


def _assert_addition_safe_encoder(checkpoint: str) -> None:
    """Reject a primary or incomplete encoder before labelled fine-tuning.

    A matching architecture alone is insufficient here: loading the primary
    encoder would silently invalidate Device+ even though every downstream
    loader were S-only.  The pretraining run config is therefore part of the
    input contract, not just provenance written to a report afterwards.
    """
    checkpoint_dir = Path(checkpoint)
    config_path = checkpoint_dir.parent / "config.json"
    state_path = checkpoint_dir / "trainer_state.json"
    if not config_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(
            "Device+ encoder checkpoint must include its experiment config and trainer state: "
            f"{checkpoint_dir}"
        )
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    run_config = payload.get("run_config")
    if not isinstance(run_config, dict):
        raise ValueError(f"{config_path}: missing format-v2 run_config")
    split, keys = run_config.get("train_file", (None, None))
    if split != UNIFIED_SPLIT or tuple(keys or ()) != PRETRAIN10_KEYS:
        raise ValueError(
            "encoder is not the frozen Device+ SSL pool: "
            f"train_file={(split, keys)!r}"
        )
    observed = {
        key: tuple(indices)
        for key, indices in (run_config.get("chosen_devices_by_dataset") or {}).items()
    }
    expected = pretrain_source_devices_by_dataset()
    if observed != expected:
        raise ValueError(
            "encoder does not carry the frozen Device+ SSL device selection: "
            f"observed={observed!r}, expected={expected!r}"
        )
    states = [
        (json.loads(path.read_text(encoding="utf-8")), path)
        for path in checkpoint_dir.parent.glob("checkpoint-*/trainer_state.json")
    ]
    if not states:
        raise ValueError(f"{checkpoint_dir.parent}: no checkpoint trainer states found")
    completed = [item for item in states if item[0].get("global_step") == item[0].get("max_steps")]
    if not completed:
        raise ValueError(
            "Device+ encoder experiment is not fully completed: no checkpoint has global_step=max_steps"
        )
    final_state, final_state_path = max(completed, key=lambda item: int(item[0]["global_step"]))
    # A copied downstream deployment preserves the original absolute path in
    # trainer_state.json, so compare the selected checkpoint identity rather
    # than the host-specific parent path.  The enclosing config/pool checks
    # above bind that identity to this Device+ experiment.
    selected_best = Path(str(final_state.get("best_model_checkpoint", "")))
    if selected_best.name != checkpoint_dir.name:
        raise ValueError(
            "requested encoder is not the completed Device+ experiment's selected best checkpoint: "
            f"requested={checkpoint_dir}, selected={selected_best}, final_state={final_state_path}"
        )


def _reject_ambient_protocol_overrides() -> None:
    """Do not let an inherited tmux environment alter this frozen protocol."""
    forbidden = (
        "CSI_ATTN", "CSI_TASK", "CSI_MASK_RATIO", "CSI_FC_H", "CSI_SUBARRAY_F",
        "CSI_INPUT_DIFF", "CSI_INPUT_MC", "CSI_MC_WIN", "CSI_CLS_SUMMARY",
        "CSI_PMA_SEEDS", "CSI_PMA_LAYERS", "CSI_PMA_ID", "CSI_PMA_SAB",
        "CSI_PMA_ID_MODE", "CSI_PMA_ID_RANK", "CSI_PMA_ID_SRC", "CSI_PMA_ID_COORD",
        "CSI_ICR_AGG_DIM", "CSI_ICR_POST_DIM", "CSI_ICR_IDENTITY_S1",
        "CSI_ICR_STABLE_READOUT", "CSI_HEAD_HIER", "CSI_TS_LR_INPUT",
        "CSI_TS_AGG_DIM", "CSI_TS_POST_DIM", "CSI_PROBE_HEAD", "CSI_ADV_A",
        "CSI_CLS_A", "CSI_CLS_B", "CSI_CLS_CH", "CSI_TRAIN_DROP",
        "CSI_TRAIN_DROP_MODE", "CSI_TRAIN_DROP_RAW_P", "CSI_MAX_GRAD_NORM",
    )
    inherited = {name: os.environ[name] for name in forbidden if name in os.environ}
    if inherited:
        raise RuntimeError(
            "refusing inherited CSI protocol overrides in Device+ downstream run: "
            f"{inherited}"
        )


def build_device_plus_config(args: argparse.Namespace) -> dict:
    partition, task = _partition_and_task(args.dataset)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse Device+ output directory: {output_dir}")

    # These are the current canonical HLA downstream settings.  N is excluded
    # at dataset construction, not merely hidden in an evaluation wrapper.
    _require_env("CSI_EXP", "hla")
    _require_env("CSI_LAYER_NUM", "4")
    _require_env("CSI_STAGE", "finetune")
    _require_env("CSI_HEAD_VERSION", "v1.1")

    cfg = dict(
        model_config_name="csi_pretrain_config",
        train_file=(UNIFIED_SPLIT, [partition.derived_key]),
        classification_layout=task.classification_layout("amp"),
        max_clip_time=task.max_clip_time,
        # This is only consumed by the fixed-channel concat baseline.  Record
        # the S width anyway, so a future accidental concat substitution fails
        # loudly rather than silently treating N as seen.
        probe_multivariate_num=len(partition.source_indices),
        chosen_devices_by_dataset={partition.derived_key: list(partition.source_indices)},
        batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        epochs=args.epochs,
        learning_rate=args.encoder_lr,
        max_grad_norm=1.0,
        initial_norm="LN",
        feat_cache=False,
        downstream=[{
            "name": "w",
            "datasets": [partition.source_key],
            "lr": args.head_lr,
            "start_step": 0,
            # Both train and val already contain S only.  The explicit raw
            # entry documents that the selected metric is F1/accuracy of S,
            # never a full-device view.
            "channel_variation": ["raw"],
        }],
        metric_for_best_model="eval_probe_w_raw_acc",
        greater_is_better=True,
        dataloader_num_workers=4,
        bucket_by_length_size=2000,
        eval_batch_size=args.batch_size,
        eval_accumulation_steps=1,
        logging_steps=args.log_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        output_dir=str(output_dir),
        seed=args.seed,
        device="cuda:0",
    )
    if args.stop_after_steps is not None:
        cfg.update(
            stop_after_steps=args.stop_after_steps,
            eval_on_start=True,
            track_best_model=False,
            save_only_model=False,
        )
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DEVICE_PARTITIONS), required=True)
    parser.add_argument("--encoder", required=True, help="addition-safe pretraining checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--log-steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-after-steps", type=int)
    args = parser.parse_args()

    partition, _ = _partition_and_task(args.dataset)
    if not Path(args.encoder, "model.safetensors").is_file():
        raise FileNotFoundError(f"Device+ encoder checkpoint is unreadable: {args.encoder}")
    _assert_addition_safe_encoder(args.encoder)
    _reject_ambient_protocol_overrides()
    config = build_device_plus_config(args)
    print(
        "[device-plus] train/val use S only: "
        f"dataset={args.dataset} S={partition.source_names} N={partition.new_names}; "
        "selection=eval_probe_w_raw_acc on the S-only validation view",
        flush=True,
    )
    pipe = Pipeline(config)
    pipe.fit(finetune_mode="full_finetuning", pretrained_model_path=args.encoder)
    print("DEVICE_PLUS_DOWNSTREAM_DONE", flush=True)


if __name__ == "__main__":
    main()
