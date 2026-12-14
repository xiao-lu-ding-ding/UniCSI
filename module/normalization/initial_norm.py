from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

INITIAL_NORM_GLOBAL = "global_standlization"
INITIAL_NORM_GLOBAL_CANONICAL = "global_standardization"
INITIAL_NORM_CHRONOS_IN = "chronos_IN"
INITIAL_NORM_LN = "LN"
INITIAL_NORM_DA = "device_antenna_norm"
INITIAL_NORM_IDENTITY = "none"

'''
# initial_norm 配置速查：
# 1) 训练集全局 per-channel 标准化（dataset-side，推荐 baseline）
#    initial_norm = "global_standlization"  # 兼容别名: "global_standardization", "standardization"
#    统计维度: 对每个 channel，在 train samples + time 上计算 mean/std；NaN-aware。
#
# 2) Chronos-style per-channel InstanceNorm（model-side）
#    initial_norm = "chronos_IN"  # 兼容别名: "initial_IN", "IN"
#    initial_norm = {"name": "chronos_IN", "use_arcsinh": False, "eps": 1e-5}
#    统计维度: 每个 channel 单独沿 time 计算 mean/std；可选 arcsinh。
#
# 3) 样本整体 LayerNorm（model-side）
#    initial_norm = "LN"  # 兼容别名: "layer_norm"
#    统计维度: 每个样本内所有 multivariate/channel + time 共同计算一个 mean/std。
#
# 4) Device-Antenna Norm（model-side）
#    initial_norm = {"name": "device_antenna_norm", "subcarrier_num": 3, "eps": 1e-6}
#    兼容别名: "da_norm", "device_antenna", "subcarrier_time_norm"
#    统计维度: 输入 channel 排列需满足 [..., subcarrier, time]，即 subcarrier 是 time 前一层；
#             每个样本内按 view(-1, subcarrier_num, time) 拆分，
#             每个 device/antenna 等上层组合沿 subcarrier+time 计算 mean/std。
#    适合多数据集组合：不要求固定 device/antenna 数，只要求 subcarrier_num 固定。
#    示例 subcarrier_num=3: {"name": "device_antenna_norm", "subcarrier_num": 3}
#
# 5) 不做初始标准化
#    initial_norm = "none"  # 兼容别名: "identity"
'''

''''
研究发现，对单个channel做全局标准化可以，但是单个样本内做IN完全不行，很有可能后者抹直接除了样本间的相对关系。或者channel间的，因为全局的标准化时，channel统一，可能会保留channel间的相对关系f
'''

_ALIASES = {
    None: None,
    "global_standlization": INITIAL_NORM_GLOBAL,
    "global_standardization": INITIAL_NORM_GLOBAL,
    "standardization": INITIAL_NORM_GLOBAL,
    "chronos_IN": INITIAL_NORM_CHRONOS_IN,
    "initial_IN": INITIAL_NORM_CHRONOS_IN,
    "IN": INITIAL_NORM_CHRONOS_IN,
    "LN": INITIAL_NORM_LN,
    "layer_norm": INITIAL_NORM_LN,
    "device_antenna_norm": INITIAL_NORM_DA,
    "da_norm": INITIAL_NORM_DA,
    "device_antenna": INITIAL_NORM_DA,
    "subcarrier_time_norm": INITIAL_NORM_DA,
    "none": INITIAL_NORM_IDENTITY,
    "identity": INITIAL_NORM_IDENTITY,
}

VALID_INITIAL_NORMS = {
    INITIAL_NORM_GLOBAL,
    INITIAL_NORM_GLOBAL_CANONICAL,
    INITIAL_NORM_CHRONOS_IN,
    INITIAL_NORM_LN,
    INITIAL_NORM_DA,
    INITIAL_NORM_IDENTITY,
    "identity",
}

MODEL_SIDE_NORMS = {INITIAL_NORM_CHRONOS_IN, INITIAL_NORM_LN, INITIAL_NORM_DA}


def _canonical_name(name):
    if name not in _ALIASES:
        raise ValueError(f"Unsupported initial_norm={name!r}. Expected one of {sorted(k for k in _ALIASES if k is not None)}")
    return _ALIASES[name]


def resolve_initial_norm_config(initial_norm=None, use_initial_IN=None, standlization=None):
    if isinstance(initial_norm, dict):
        cfg = dict(initial_norm)
        name = cfg.get("name")
    else:
        cfg = {}
        name = initial_norm

    if name is None:
        if use_initial_IN is True:
            name = INITIAL_NORM_CHRONOS_IN
        elif standlization is True:
            name = INITIAL_NORM_GLOBAL
        else:
            name = INITIAL_NORM_CHRONOS_IN

    canonical = _canonical_name(name)
    cfg["name"] = canonical
    return cfg


def resolve_initial_norm(initial_norm=None, use_initial_IN=None, standlization=None):
    cfg = resolve_initial_norm_config(initial_norm, use_initial_IN, standlization)
    return cfg["name"] if len(cfg) == 1 else cfg


def normalize_runtime_config(config: dict) -> dict:
    normalized = dict(config)
    norm_cfg = resolve_initial_norm_config(
        initial_norm=normalized.get("initial_norm"),
        use_initial_IN=normalized.get("use_initial_IN"),
        standlization=normalized.get("standlization"),
    )
    normalized["initial_norm"] = norm_cfg if len(norm_cfg) > 1 else norm_cfg["name"]
    normalized["initial_norm_config"] = norm_cfg
    normalized["standlization"] = norm_cfg["name"] == INITIAL_NORM_GLOBAL
    normalized["use_initial_IN"] = norm_cfg["name"] == INITIAL_NORM_CHRONOS_IN
    return normalized


def normalize_model_config(model_config: dict) -> dict:
    normalized = dict(model_config)
    norm_cfg = resolve_initial_norm_config(
        initial_norm=normalized.get("initial_norm"),
        use_initial_IN=normalized.get("use_initial_IN"),
        standlization=normalized.get("standlization"),
    )
    normalized["initial_norm"] = norm_cfg if len(norm_cfg) > 1 else norm_cfg["name"]
    normalized["initial_norm_config"] = norm_cfg
    normalized.pop("use_initial_IN", None)
    normalized.pop("standlization", None)
    return normalized


def make_initial_norm_strategy(initial_norm=None, use_initial_IN=None, standlization=None):
    norm_cfg = resolve_initial_norm_config(initial_norm, use_initial_IN, standlization)
    name = norm_cfg["name"]
    if name == INITIAL_NORM_GLOBAL:
        return GlobalStandardizationStrategy(norm_cfg)
    if name in MODEL_SIDE_NORMS:
        return ModelSideNormStrategy(norm_cfg)
    if name == INITIAL_NORM_IDENTITY:
        return IdentityNormStrategy(norm_cfg)
    raise ValueError(f"Unsupported initial_norm={initial_norm!r}")


def unwrap_dataset(dataset):
    while hasattr(dataset, "base_dataset"):
        dataset = dataset.base_dataset
    return dataset


@dataclass
class IdentityNormStrategy:
    config: dict
    name: str = INITIAL_NORM_IDENTITY
    stage: str = "none"

    def model_config(self):
        return self.config if len(self.config) > 1 else self.config["name"]

    def prepare_datasets(self, train_dataset, val_dataset):
        return train_dataset, val_dataset, {"name": self.config["name"], "stage": self.stage}


@dataclass
class ModelSideNormStrategy:
    config: dict
    stage: str = "model"

    @property
    def name(self):
        return self.config["name"]

    def model_config(self):
        return self.config if len(self.config) > 1 else self.config["name"]

    def prepare_datasets(self, train_dataset, val_dataset):
        return train_dataset, val_dataset, {"name": self.name, "stage": self.stage}


@dataclass
class GlobalStandardizationStrategy:
    config: dict
    stage: str = "dataset"

    @property
    def name(self):
        return self.config["name"]

    def model_config(self):
        return self.config["name"]

    def prepare_datasets(self, train_dataset, val_dataset):
        stats = fit_global_standardization(train_dataset)
        train_wrapped = FittedGlobalStandardizationDataset(train_dataset, stats)  # 在进行一层包装
        val_wrapped = FittedGlobalStandardizationDataset(val_dataset, stats)
        meta = {
            "name": self.name,
            "stage": self.stage,
            "groups": sorted(stats.keys(), key=str),
            "per_channel": True,
            "nan_aware": True,
        }
        return train_wrapped, val_wrapped, meta


class FittedGlobalStandardizationDataset(Dataset):
    def __init__(self, base_dataset, stats):
        self.base_dataset = base_dataset
        self.stats = stats
        if hasattr(base_dataset, "lengths"):
            self.lengths = base_dataset.lengths

    def __len__(self):
        return len(self.base_dataset)

    def __getattr__(self, name):
        return getattr(self.base_dataset, name)

    def __getitem__(self, index):
        sample = dict(self.base_dataset[index])
        key = _sample_value_key(sample)
        group = _sample_group_key(self.base_dataset, index)
        mean, std = self.stats[group]
        sample[key] = _standardize_tensor(sample[key], mean, std)
        return sample


def _sample_value_key(sample):
    if "inputs" in sample:
        return "inputs"
    if "csi" in sample:
        return "csi"
    raise KeyError("Cannot find normalizable data key: expected 'inputs' or 'csi'")


def _sample_group_key(dataset, index):
    if hasattr(dataset, "global_idx"):
        dataset_key, _ = dataset.global_idx[index]
        return dataset_key
    return "__default__"


def _standardize_tensor(x, mean, std):
    mean = mean.to(device=x.device, dtype=x.dtype)
    std = std.to(device=x.device, dtype=x.dtype)
    while mean.dim() < x.dim():
        mean = mean.unsqueeze(-1)
        std = std.unsqueeze(-1)
    return (x - mean) / std


def fit_global_standardization(dataset):
    sums: dict[Any, torch.Tensor] = {}
    sq_sums: dict[Any, torch.Tensor] = {}
    counts: dict[Any, torch.Tensor] = {}

    for idx in tqdm(range(len(dataset)), desc="fit global standardization"):
        sample = dataset[idx]
        key = _sample_value_key(sample)
        group = _sample_group_key(dataset, idx)
        x = sample[key].to(torch.float64)
        valid = torch.isnan(x).logical_not()
        safe_x = torch.where(valid, x, torch.zeros_like(x))
        dims = tuple(range(1, x.dim()))
        sample_sum = safe_x.sum(dim=dims) if dims else safe_x
        sample_sq_sum = (safe_x * safe_x).sum(dim=dims) if dims else safe_x * safe_x
        sample_count = valid.sum(dim=dims).to(torch.float64) if dims else valid.to(torch.float64)

        if group not in sums:
            sums[group] = sample_sum
            sq_sums[group] = sample_sq_sum
            counts[group] = sample_count
        else:
            if sums[group].shape != sample_sum.shape:
                raise ValueError(
                    f"global_standlization requires stable channel count within dataset group {group!r}: "
                    f"got {tuple(sums[group].shape)} and {tuple(sample_sum.shape)}"
                )
            sums[group] += sample_sum
            sq_sums[group] += sample_sq_sum
            counts[group] += sample_count

    stats = {}
    for group in sums:
        count = counts[group].clamp(min=1.0)
        mean = sums[group] / count
        var = sq_sums[group] / count - mean.square()
        std = var.clamp(min=0.0).sqrt().clamp(min=1e-6)
        stats[group] = (mean.float(), std.float())
    return stats
