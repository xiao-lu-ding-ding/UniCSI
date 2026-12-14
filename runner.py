"""Training presets for the ten-source UniCSI and Device+ protocols."""
import os
from module.data.device_plus_protocol import (
    PRETRAIN10_KEYS,
    UNIFIED_SPLIT,
    pretrain_source_devices_by_dataset,
)
from module.data import SUBCARRIER_TOKEN_V2
from module.data.locations import get_source_key

# 当前论文主 encoder 的冻结 10-source 池。Device+ encoder 保持完全相同的
# 数据集 membership，只在五个多设备源内部移除预注册的 N 设备。
_V2_PRETRAIN10 = (UNIFIED_SPLIT, list(PRETRAIN10_KEYS))
_V2_PRETRAIN10_RAW = (
    UNIFIED_SPLIT,
    list(dict.fromkeys(get_source_key(key) for key in PRETRAIN10_KEYS)),
)
_V2_DEVICE_PLUS_SOURCE_DEVICES = pretrain_source_devices_by_dataset()
_V2_DEVICE_PLUS_SOURCE_DEVICES_RAW = {
    get_source_key(key): tuple(devices)
    for key, devices in _V2_DEVICE_PLUS_SOURCE_DEVICES.items()
}


_RAW_V2 = dict(
    csi_exp="hla", stage="pretrain", subcarrier_token_version=SUBCARRIER_TOKEN_V2,
    subcarrier_num=3, subcarrier_freq_embed_dim=8, subcarrier_seed=42,
    train_subcarrier_sampling_mode="random", val_subcarrier_sampling_mode="midpoint",
    test_subcarrier_sampling_mode="midpoint",
)


def _pretrain_60(train_file, *, source_devices=None, **model_options):
    """十源共用的 60 epoch 配方。多卡 batch_size 以每个 rank 为单位。"""
    selection = {} if source_devices is None else dict(chosen_devices_by_dataset=source_devices)
    return dict(
        model_config_name="csi_pretrain_config", **model_options,
        batch_size=8, gradient_accumulation_steps=1, epochs=60, learning_rate=1e-4,
        train_file=train_file, initial_norm="LN", **selection,
        metric_for_best_model="eval_loss", greater_is_better=False,
        eval_reconstruction_loss=True,
        dataloader_num_workers=4, dataloader_persistent_workers=True,
        dataloader_prefetch_factor=8, bucket_by_length_size=2000,
        eval_batch_size=40, eval_accumulation_steps=1,
        logging_steps=1000, save_steps=1000, save_total_limit=3,
    )


PRESETS = {
    # 十源主线。派生 sub3 和原始 Zarr 使用不同输入契约。
    "v2_pretrain_10ds": _pretrain_60(_V2_PRETRAIN10),
    "v2_pretrain_10ds_subcarrier_v2": _pretrain_60(_V2_PRETRAIN10_RAW, **_RAW_V2),
    # Device+ 保持十源划分，五个多设备源只允许使用预注册的设备集 S。
    "v2_pretrain_device_plus": _pretrain_60(
        _V2_PRETRAIN10, source_devices=_V2_DEVICE_PLUS_SOURCE_DEVICES,
    ),
    "v2_pretrain_device_plus_subcarrier_v2": _pretrain_60(
        _V2_PRETRAIN10_RAW, source_devices=_V2_DEVICE_PLUS_SOURCE_DEVICES_RAW, **_RAW_V2,
    ),
}


def build_config(run_name=None, overrides=None):
    '''Select a preset, apply runtime overrides and resolve the local device.'''
    run_name = run_name or os.environ.get("RUN")
    if run_name is None:
        raise SystemExit("Choose a preset from " + ", ".join(PRESETS))
    if run_name not in PRESETS:
        raise SystemExit(f"未知 RUN={run_name!r}; 可选: {', '.join(PRESETS)}")
    cfg = dict(PRESETS[run_name])
    if overrides:
        cfg.update(overrides)
    # DDP: 每个 rank 用自己的 GPU (torchrun 注入 LOCAL_RANK); 单卡默认 cuda:0
    local_rank = os.environ.get("LOCAL_RANK")
    cfg.setdefault("device", f"cuda:{local_rank}" if local_rank is not None else "cuda:0")
    return run_name, cfg


def run(run_name=None, action="train", overrides=None):
    '''装配并执行。action: 'train'(从零/续训) | 'fit'(加载预训练 encoder 微调/探针, 需 cfg['fit_kwargs'])。'''
    run_name, cfg = build_config(run_name, overrides)
    if os.environ.get("LOCAL_RANK", "0") == "0":  # 仅主 rank 打印
        print(f"[runner] RUN={run_name} ACTION={action} overrides={list(overrides or {})}", flush=True)
        print(f"[runner] model={cfg['model_config_name']} batch={cfg['batch_size']} "
              f"train_file={cfg['train_file']} device={cfg['device']} "
              f"subcarrier_token_version={cfg.get('subcarrier_token_version', 'v1_fixed_fold')}",
              flush=True)
    from module.pipeline import Pipeline

    pipe = Pipeline(cfg)
    if action == "train":
        pipe.train()
    elif action == "fit":
        pipe.fit(**(cfg.get("fit_kwargs") or {}))
    else:
        raise SystemExit(f"未知 ACTION={action!r}; 可选 train | fit")
    return pipe
