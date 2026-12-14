"""
派生 zarr 数据集加载器。

直接读取 derived_zarr_builder.py 生成的预处理 zarr，几乎无需运行时计算。
与 zarr_dataset.py 的原始 loader 并列，不修改原有逻辑。
"""

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from core.registries import DATASET
from module.datasets_info import (
    default_params,
    get_derived_zarr_config,
    get_derived_zarr_path,
)


def expand_clips(total_time, max_clip_time):
    """把长度 total_time 的样本沿时间轴均分成 ⌈T/max_clip_time⌉ 段等长非重叠 clip。
    返回 [(clip_start, clip_end), ...]; T<=max_clip_time 或 max_clip_time 为 None → [(0, T)] 不切。
    等长切分(而非只取首段)保证每段长度 ~T/n, 不产生过短碎片, 故无需再设最短限制。
    (zarr_dataset.MultiZarrDataset 复用同一函数)"""
    total_time = int(total_time)
    if max_clip_time is None or total_time <= max_clip_time:
        return [(0, total_time)]
    n = int(np.ceil(total_time / max_clip_time))
    b = np.linspace(0, total_time, n + 1).astype(np.int64)
    return [(int(b[i]), int(b[i + 1])) for i in range(n)]


class DerivedZarrDataset:
    """
    单个派生 zarr 的读取接口。
    channel 排列: device, antenna, subcarrier (row-major, devices stacked)
    """

    def __init__(
        self,
        zarr_path,
        label_offset=0,
        chosen_devices=None,
        chosen_antennas=None,
        chosen_subcarriers=None,
        chosen_subcarrier_num=None,
        device_names_override=None,
        geometry_sample_names=None,
    ):
        self.root = zarr.open(zarr_path, mode="r")
        self.amplitude = self.root["amplitude"]
        # Per-sample metadata is small; preload it to avoid tiny random Zarr
        # reads in every worker and every epoch.
        self.amp_offset = np.asarray(self.root["amplitude_offset"][:], dtype=np.int64)
        self.timestamp = self.root["timestamp"]
        self.ts_offset = np.asarray(self.root["timestamp_offset"][:], dtype=np.int64)
        self.channel_count = np.asarray(self.root["channel_count"][:], dtype=np.int64)
        self.time_len = np.asarray(self.root["time_len"][:], dtype=np.int64)
        self.labels = np.asarray(self.root["label"][:])
        self.sample_names = np.asarray(self.root["sample_names"][:])
        self.label_offset = label_offset

        self.name_to_idx = {name: i for i, name in enumerate(self.sample_names)}

        # 存储结构信息
        stored_devices = list(self.root.attrs.get("devices", []))
        self.devices = (
            list(device_names_override)
            if device_names_override is not None
            else stored_devices
        )
        self.stored_devices = stored_devices
        self.stored_subcarrier_indices = list(self.root.attrs.get("subcarrier_indices", list(range(30))))
        self.num_subcarriers_stored = len(self.stored_subcarrier_indices)
        # 从实际会被本次 split 引用的 channel_count 推断天线数
        # (channel_count / devices / subcarriers)。旧派生库可能保留已从冻结
        # split 排除的历史异常样本；它们不应改变本次运行的有效几何，但只要
        # 被当前 split 引用，下面的检查仍会 fail closed。
        # XRFv2 的原始 attrs 把三台 receiver 合称为一个 "wifi" device；
        # device_names_override 只重解释已经按 receiver-major 写入的派生行，
        # 不改变数值和顺序。
        if len(self.devices) > 0 and self.num_subcarriers_stored > 0:
            denominator = len(self.devices) * self.num_subcarriers_stored
            geometry_channel_counts = self.channel_count
            if geometry_sample_names is not None:
                geometry_names = list(dict.fromkeys(str(name) for name in geometry_sample_names))
                if not geometry_names:
                    raise ValueError("geometry_sample_names must not be empty")
                missing_geometry_names = [
                    name for name in geometry_names if name not in self.name_to_idx
                ]
                if missing_geometry_names:
                    raise ValueError(
                        f"{len(missing_geometry_names)} geometry samples are absent from "
                        f"{zarr_path}; examples={missing_geometry_names[:3]}"
                    )
                geometry_indices = [self.name_to_idx[name] for name in geometry_names]
                geometry_channel_counts = self.channel_count[geometry_indices]
            unique_channel_counts = np.unique(geometry_channel_counts)
            invalid = unique_channel_counts[unique_channel_counts % denominator != 0]
            if invalid.size:
                raise ValueError(
                    f"channel_count {invalid.tolist()} is incompatible with "
                    f"D={len(self.devices)}, S={self.num_subcarriers_stored} in {zarr_path}"
                )
            antenna_counts = np.unique(unique_channel_counts // denominator)
            if antenna_counts.size != 1 or int(antenna_counts[0]) <= 0:
                raise ValueError(
                    f"inconsistent antenna count {antenna_counts.tolist()} in {zarr_path}"
                )
            self.num_antennas = int(antenna_counts[0])
        else:
            self.num_antennas = 3  # fallback

        # 选择参数
        self.chosen_devices = self._validate_indices(
            chosen_devices, len(self.devices), "chosen_devices"
        )
        self.chosen_antennas = self._validate_indices(
            chosen_antennas, self.num_antennas, "chosen_antennas"
        )
        if chosen_subcarriers is not None and chosen_subcarrier_num is not None:
            raise ValueError("pass chosen_subcarriers or chosen_subcarrier_num, not both")
        if chosen_subcarrier_num is not None:
            chosen_subcarrier_num = int(chosen_subcarrier_num)
            if not 0 < chosen_subcarrier_num <= self.num_subcarriers_stored:
                raise ValueError(
                    f"chosen_subcarrier_num={chosen_subcarrier_num} exceeds stored "
                    f"subcarriers {self.num_subcarriers_stored} in {zarr_path}"
                )
            local = np.linspace(
                0,
                self.num_subcarriers_stored - 1,
                chosen_subcarrier_num,
                dtype=np.int64,
            ).tolist()
            chosen_subcarriers = [self.stored_subcarrier_indices[i] for i in local]

        # chosen_subcarriers 是原始子载波编号，映射到存储索引
        if chosen_subcarriers is not None:
            missing = [s for s in chosen_subcarriers if s not in self.stored_subcarrier_indices]
            if missing:
                raise ValueError(
                    f"子载波 {missing} 不在派生 zarr 存储的子载波 {self.stored_subcarrier_indices} 中。"
                    f"如需使用这些子载波，请重建派生 zarr（subcarrier_num=None 存全量）。"
                )
            self._chosen_sub_local = [self.stored_subcarrier_indices.index(s) for s in chosen_subcarriers]
        else:
            self._chosen_sub_local = None

    @staticmethod
    def _validate_indices(indices, size, name):
        if indices is None:
            return None
        values = list(indices)
        if not values:
            raise ValueError(f"{name} must not be empty")
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in values):
            raise TypeError(f"{name} must contain integer indices, got {values!r}")
        values = [int(value) for value in values]
        if len(values) != len(set(values)):
            raise ValueError(f"{name} contains duplicate indices: {values}")
        invalid = [value for value in values if value < 0 or value >= size]
        if invalid:
            raise IndexError(f"{name} contains out-of-range indices {invalid}; valid range is [0, {size})")
        return values

    def _select_channels(self, csi):
        """根据 chosen_devices/chosen_antennas/chosen_subcarriers 筛选通道行。"""
        D = len(self.devices)
        A = self.num_antennas
        S = self.num_subcarriers_stored

        devices = self.chosen_devices if self.chosen_devices is not None else list(range(D))
        antennas = self.chosen_antennas if self.chosen_antennas is not None else list(range(A))
        sub_locals = self._chosen_sub_local if self._chosen_sub_local is not None else list(range(S))

        indices = []
        for d in devices:
            for a in antennas:
                for s in sub_locals:
                    indices.append(d * (A * S) + a * S + s)
        return csi[indices]

    def __len__(self):
        return int(self.root.attrs["num_samples"])

    def get_sample_length(self, sample_name):
        idx = self.name_to_idx[sample_name]
        return int(np.asarray(self.time_len[idx]))

    def get_sample(self, sample_name):
        idx = self.name_to_idx[sample_name]
        return self.get_sample_by_idx(idx)

    def get_sample_by_idx(self, idx):
        a_start = int(np.asarray(self.amp_offset[idx]))
        a_end = int(np.asarray(self.amp_offset[idx + 1]))
        t_start = int(np.asarray(self.ts_offset[idx]))
        t_end = int(np.asarray(self.ts_offset[idx + 1]))
        ch = int(np.asarray(self.channel_count[idx]))
        t_len = int(np.asarray(self.time_len[idx]))

        csi = torch.from_numpy(
            np.asarray(self.amplitude[a_start:a_end]).reshape(ch, t_len)   # 读存储原生 dtype(float16/float32), 勿强转float16(否则float32存储会被再次降级溢出)
        ).to(torch.float32)

        # 通道选择（设备/天线/子载波）
        if self.chosen_devices is not None or self.chosen_antennas is not None or self._chosen_sub_local is not None:
            csi = self._select_channels(csi)

        ts = torch.from_numpy(np.asarray(self.timestamp[t_start:t_end], dtype=np.float32))
        label = torch.tensor(int(np.asarray(self.labels[idx])) + self.label_offset, dtype=torch.long)

        return {"csi": csi, "timestamp": ts, "label": label}


# ── 数据集特定包装 ──────────────────────────────────────────────────

@DATASET.register_module("multi_derived_zarr_dataset")
class MultiDerivedZarrDataset(Dataset):
    """聚合多个派生 zarr 数据集，与 MultiZarrDataset 接口一致。"""

    def __init__(
        self,
        _type="train",
        sub_datasets=None,
        subcarrier_num=3,
        chosen_devices=None,
        chosen_devices_by_dataset=None,
        chosen_antennas=None,
        max_clip_time=3000,
        **kwargs,
    ):
        self._type = _type
        self.max_clip_time = max_clip_time
        self.datasets = {}
        self.global_idx = []
        self.clip_ranges = []   # 与 global_idx 平行: 每条目的 (clip_start, clip_end); global_idx 仍是 2-tuple 不破坏下游解包
        self.lengths = []
        # dataset_key -> 整数 id (有序, = label_offset 堆叠顺序); 供下游探针按数据集分流样本 (方案A)
        self.dataset_keys = list((sub_datasets or {}).keys())
        self.dataset_id_of = {k: i for i, k in enumerate(self.dataset_keys)}
        from module.datasets_info import get_source_key as _gsk
        self.dataset_id_by_source = {_gsk(k): i for i, k in enumerate(self.dataset_keys)}  # 探针条目用 source key 指定
        self.dataset_label_ranges = {}   # key -> (global_label_lo, num_classes); 循环里填
        self.dataset_label_spaces = {}   # key -> 逻辑标签空间; 多个物理 key 可显式共享
        self.label_space_ranges = {}     # label_space -> (global_label_lo, num_classes)

        machine = default_params["machine"]
        chosen_devices_by_dataset = dict(chosen_devices_by_dataset or {})
        unknown_device_keys = set(chosen_devices_by_dataset) - set(self.dataset_keys)
        if unknown_device_keys:
            raise ValueError(
                "chosen_devices_by_dataset contains unselected derived key(s): "
                f"{sorted(unknown_device_keys)}"
            )
        if chosen_devices is not None and chosen_devices_by_dataset:
            raise ValueError(
                "pass either global chosen_devices or chosen_devices_by_dataset, not both"
            )

        for dataset_key, sub_cfg in tqdm(sub_datasets.items(), desc="加载派生数据集"):
            derived_path = get_derived_zarr_path(dataset_key, machine)
            derived_cfg = get_derived_zarr_config(dataset_key)
            dataset_devices = chosen_devices_by_dataset.get(dataset_key, chosen_devices)
            geometry_sample_names = [
                item[0] if isinstance(item, tuple) else item
                for item in sub_cfg["data_list"]
            ]
            ds = DerivedZarrDataset(
                derived_path, label_offset=sub_cfg["label_offset"],
                chosen_devices=dataset_devices, chosen_antennas=chosen_antennas,
                chosen_subcarrier_num=subcarrier_num,
                device_names_override=derived_cfg.get("device_names_override"),
                geometry_sample_names=geometry_sample_names,
            )
            self.datasets[dataset_key] = ds
            if sub_cfg.get("num_classes") is not None:
                label_range = (sub_cfg["label_offset"] + 1, sub_cfg["num_classes"])
                label_space = sub_cfg.get("label_space", f"dataset:{dataset_key}")
                previous = self.label_space_ranges.setdefault(label_space, label_range)
                if previous != label_range:
                    raise ValueError(
                        f"label_space {label_space!r} maps to inconsistent ranges: "
                        f"{previous} vs {label_range}"
                    )
                self.dataset_label_ranges[dataset_key] = label_range
                self.dataset_label_spaces[dataset_key] = label_space

            for item in sub_cfg["data_list"]:
                if isinstance(item, tuple):
                    sample_name = item[0] if len(item) == 3 else item[0]
                else:
                    sample_name = item

                if sample_name in ds.name_to_idx:
                    total_time = ds.get_sample_length(sample_name)
                    for (cs, ce) in expand_clips(total_time, max_clip_time):
                        self.global_idx.append((dataset_key, sample_name))
                        self.clip_ranges.append((cs, ce))
                        self.lengths.append(ce - cs)

    def __len__(self):
        return len(self.global_idx)

    def __getitem__(self, index):
        dataset_key, sample_name = self.global_idx[index]
        sample = dict(self.datasets[dataset_key].get_sample(sample_name))
        cs, ce = self.clip_ranges[index]
        if ce - cs < sample["csi"].shape[-1]:   # 长样本切出 [cs:ce) 段 (csi 时间轴在末维, timestamp 同步切)
            sample["csi"] = sample["csi"][..., cs:ce]
            sample["timestamp"] = sample["timestamp"][cs:ce]
        sample["dataset_id"] = self.dataset_id_of[dataset_key]
        sample["chan_geo_id"] = self._chan_geo_id(dataset_key, sample["csi"].shape[0])
        sample["chan_dev_id"] = self._chan_dev_id(dataset_key, sample["csi"].shape[0])
        return sample

    def _chan_geo_id(self, dataset_key, n_ch):
        '''每通道行(折叠前 das: device→antenna→subcarrier)的几何槽 id = device*A + antenna (0..D*A-1);
        每 S 个连续行同槽(子载波), 折叠后每槽一个 token。供 episode 指纹/matching 按通道几何对齐。'''
        ds = self.datasets[dataset_key]
        antennas = (
            ds.chosen_antennas
            if ds.chosen_antennas is not None
            else list(range(ds.num_antennas))
        )
        A = len(antennas)
        S = len(ds._chosen_sub_local) if ds._chosen_sub_local is not None else ds.num_subcarriers_stored
        devices = ds.chosen_devices if ds.chosen_devices is not None else list(range(len(ds.devices)))
        device_ids = torch.tensor(devices, dtype=torch.long).repeat_interleave(A * S)
        antenna_ids = torch.tensor(antennas, dtype=torch.long).repeat_interleave(S).repeat(len(devices))
        geo_ids = device_ids * ds.num_antennas + antenna_ids
        if geo_ids.numel() != n_ch:
            raise ValueError(
                f"{dataset_key}: channel geometry has {geo_ids.numel()} rows, sample has {n_ch}"
            )
        return geo_ids

    def _chan_dev_id(self, dataset_key, n_ch):
        '''每通道行的 device(收发对)归属 (0..D-1) —— D1: per-dataset 链路元数据, 取代全局 CSI_NANT 除法
        (A 因数据集而异: widar3/xrf55/wicv=3, wimans=9(tx3×rx3 单对), octonet=2, exposing=4(band), wigitation=9)。
        HLA(encoder 层级注意力)与两段式读出头的 link→device 分组都读它; 随 channel_variation 行级子集/换序走。'''
        ds = self.datasets[dataset_key]
        A = len(ds.chosen_antennas) if ds.chosen_antennas is not None else ds.num_antennas
        S = len(ds._chosen_sub_local) if ds._chosen_sub_local is not None else ds.num_subcarriers_stored
        devices = ds.chosen_devices if ds.chosen_devices is not None else list(range(len(ds.devices)))
        dev_ids = torch.tensor(devices, dtype=torch.long).repeat_interleave(A * S)
        if dev_ids.numel() != n_ch:
            raise ValueError(
                f"{dataset_key}: device metadata has {dev_ids.numel()} rows, sample has {n_ch}"
            )
        return dev_ids


# ── Collator ────────────────────────────────────────────────────────

@DATASET.register_module("derived_zarr_collator")
class DerivedZarrCollator:
    """与 ZarrRawCollator 输出格式完全一致，但不做任何运行时计算。"""

    def __call__(self, samples):
        batch_context_list = []
        batch_group_ids_list = []
        batch_labels_list = []
        batch_timestamp_list = []
        batch_dataset_ids_list = []

        for group_id, sample in enumerate(samples):
            csi = sample["csi"]  # [channels, time]
            group_ids = torch.full((csi.shape[0],), fill_value=group_id)
            batch_group_ids_list.append(group_ids)
            batch_context_list.append(csi)
            batch_labels_list.append(sample["label"])
            batch_timestamp_list.append(sample["timestamp"])
            batch_dataset_ids_list.append(int(sample.get("dataset_id", 0)))  # per-sample 数据集归属 (下游探针分流)

        max_len = max(t.shape[-1] for t in batch_context_list)
        padded_csi = []
        padded_timestamp = []
        for idx in range(len(batch_context_list)):
            csi = batch_context_list[idx]
            timestamp = batch_timestamp_list[idx]
            if csi.shape[-1] < max_len:
                padding = torch.full(
                    (*csi.shape[:-1], max_len - csi.shape[-1]), torch.nan, dtype=torch.float32
                )
                csi = torch.cat([padding, csi], dim=-1)
                timestamp = torch.cat([padding[0], timestamp], dim=-1)
            padded_csi.append(csi)
            padded_timestamp.append(timestamp)

        batch_csi = torch.cat(padded_csi, dim=0)
        batch_labels = torch.tensor(batch_labels_list, dtype=torch.long)
        batch_group_ids = torch.cat(batch_group_ids_list, dim=0)

        out = {
            "inputs": batch_csi,
            "labels": batch_labels,
            "group_ids": batch_group_ids,
            "timestamps": padded_timestamp,
            "dataset_ids": torch.tensor(batch_dataset_ids_list, dtype=torch.long),  # [num_samples]
        }
        if "chan_geo_id" in samples[0]:   # per-row 通道几何槽 (ICR 头身份按真 geo 索引, 解缺失/换序错位)
            out["chan_geo_id"] = torch.cat([s["chan_geo_id"] for s in samples], dim=0)   # [combined_bs]
        if "chan_dev_id" in samples[0]:   # per-row device 归属 (D1; HLA/两段式头分组)
            out["chan_dev_id"] = torch.cat([s["chan_dev_id"] for s in samples], dim=0)   # [combined_bs]
        if "soft_label" in samples[0]:    # D7/SCCD: 教师 logits [C] per-sample (软 KL 蒸馏目标)
            out["soft_labels"] = torch.stack([s["soft_label"] for s in samples])         # [num_samples, C]
        return out


@DATASET.register_module("episode_derived_collator")
class EpisodeDerivedCollator(DerivedZarrCollator):
    """在 DerivedZarrCollator 之上加 episode 结构键。samples = E*n 个 (每 n 连续 = 一个 episode, 末 1 = query)。"""

    def __init__(self, episode_size):
        self.n = int(episode_size)

    def __call__(self, samples):
        batch = super().__call__(samples)        # inputs/labels/group_ids/timestamps/dataset_ids
        n, m = self.n, len(samples)
        E = m // n
        batch["episode_id"] = torch.tensor([i // n for i in range(m)], dtype=torch.long)   # [num_samples]
        role = torch.zeros(m, dtype=torch.bool)
        for e in range(E):
            role[e * n + n - 1] = True           # 每 episode 末 1 个 = query
        batch["role"] = role                     # [num_samples] True=query / False=support
        batch["chan_geo_id"] = torch.cat([s["chan_geo_id"] for s in samples], dim=0)   # [combined_bs] per-row
        batch["chan_dev_id"] = torch.cat([s["chan_dev_id"] for s in samples], dim=0)   # [combined_bs] per-row (D1)
        return batch
