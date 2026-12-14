import multiprocessing as mp
import random

import numpy as np
import torch
import zarr
from torch.utils.data import Sampler

from core.registries import UTILS, DATASET, build_dataset
from module.datasets_info import get_zarr_data_path
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V2,
    canonicalize_selected_amplitude,
    infer_frequency_coordinate_values,
    infer_frequency_group_ids,
    normalize_subcarrier_token_version,
    select_stratified_subcarriers,
    stratified_seed,
)
from tqdm import tqdm

class ZarrDataset:
    # 每子数据集单设备是否原生带 tx 轴。False=发射机单天线(老三/exposing/octonet)，
    # 加载时补一个 tx=1 → 统一规范为 [2, tx, rx, subcarrier, time]。子类按需覆写为 True(如 wimans 原生 tx=3)。
    raw_has_tx_axis = False
    # zarr 内时间戳数组名；子类可覆写(如 wimans = "timestamp_low")。
    timestamp_array_name = "timestamp"
    # zarr 内 CSI 数组名；子类可覆写(如 octonet = "frames")。
    csi_array_name = "csi"

    def __init__(
        self,
        zarr_path,
        data_list=None,
        time_downsample_mode="timestamp",  # "index" or "timestamp" or "None"
        time_stride=1,
        target_frequency=None,
        timestamp_unit="us",  # 不需要auto，数字，或者字符
        label_offset = 0
    ):
        '''
        最原始的通用的读取，不添加任何的修正。只返回原本的数据
        给定路径 和 list 就行
        只提供根据 名称 访问样本的功能
        time_downsample_mode : 选择时间下采样的方式 ,index就是按照等间隔样本点进行
        '''
        if zarr_path is None:
            raise ValueError("zarr_path is required")
        if not isinstance(time_stride, int) or time_stride <= 0:
            raise ValueError("time_stride must be a positive integer")
        if timestamp_unit not in {"s", "ms", "us", "ns"}:
            raise ValueError("timestamp_unit must be one of 's', 'ms', 'us', 'ns'")
        if time_downsample_mode == "timestamp" and target_frequency is None:
            raise ValueError("target_frequency is required when time_downsample_mode is 'timestamp'")
        self.zarr_path = zarr_path
        self.data_list = data_list
        self.time_downsample_mode = time_downsample_mode
        self.time_stride = time_stride
        self.target_frequency = target_frequency
        self.timestamp_unit = timestamp_unit

        self.root = zarr.open(self.zarr_path, mode="r")
        self.name_to_idx = self.root.attrs.get("name_to_idx")  # 存储的多设备样本索引list
        # These arrays are small and touched for every sample.  Keeping them as
        # Zarr arrays turns each lookup into a tiny random I/O/decompression
        # operation, which is especially costly on slow disks.
        self.offset = np.asarray(self.root["offset"][:], dtype=np.int64)
        self.csi = self.root[self.csi_array_name]  # 相当于只创建了索引
        self.timestamp = self.root[self.timestamp_array_name] if self.timestamp_array_name in self.root else None
        if time_downsample_mode == "timestamp":
            assert self.timestamp is not None
            self.timestamp_unit = self._timestamp_unit_scale()  # 变成数字
        self.labels = np.asarray(self.root["label"][:]) if "label" in self.root else None
        self.label_offset = label_offset
        # ``None`` is the canonical "load every stored subcarrier" selector.
        # Older source-specific loaders only assigned this attribute when a
        # reduced count was requested, which made raw full-subcarrier consumers
        # fail before the first sample was read.
        self.chosen_subcarriers = None

    def __len__(self):
        return len(self.data_list)

    @staticmethod
    def parse_data_item(item):
        if isinstance(item, str):
            return item, None
        if len(item) == 2:
            first, second = item
            if isinstance(second, int):
                return first, second
            return second, None
        if len(item) == 3:
            _, sample_name, label = item
            return sample_name, int(label)
        raise ValueError(f"Unsupported zarr split item: {item}")

    def _idx_list(self, sample_name):
        '''name_to_idx 值兼容 list(多设备) 与 int(单设备, 如 wimans)。'''
        v = self.name_to_idx[sample_name]
        return list(v) if isinstance(v, (list, tuple)) else [int(v)]

    def get_device_samples(self, sample_name, chosen_devices:list=None, chosen_antennas:list=None, chosen_subcarriers:list=None):
        '''
        第一步至少确保单个sample能组合起来。
        不同设备的长度有微小差别，然后会有少量异常数据集，明显长度不一致。。。
        '''
        idx_list = self._idx_list(sample_name)
        if chosen_devices is not None:
            idx_list = [idx_list[i] for i in chosen_devices]
        device_samples = []

        for local_idx in idx_list:
            if local_idx < 0:
                device_samples.append(None)
                continue
            device_sample = self._load_device_sample(local_idx, chosen_antennas, chosen_subcarriers)
            device_samples.append(device_sample)

        return device_samples

    def get_sample_length(self, sample_name, chosen_devices:list=None):
        idx_list = self._idx_list(sample_name)
        if chosen_devices is not None:
            idx_list = [idx_list[i] for i in chosen_devices]

        lengths = []
        for local_idx in idx_list:
            if local_idx < 0:
                continue
            start, end = self._local_bounds(local_idx)
            if self.time_downsample_mode is None:
                length = end - start
            elif self.time_downsample_mode == "index":
                length = (end - start + self.time_stride - 1) // self.time_stride
            else:
                length = len(self._get_time_indices(start, end))
            lengths.append(length)

        if not lengths:
            return 0
        return max(lengths)

    def form_sample(self, sample_name, chosen_devices:list=None, chosen_antennas:list=None, chosen_subcarriers:list=None):
        '''
        csi 合并， 用 Nan 填充左边。
        timestamp 和 label 只取一个
        '''
        device_samples = self.get_device_samples(sample_name, chosen_devices, chosen_antennas, chosen_subcarriers)
        valid_samples = [sample for sample in device_samples if sample is not None]
        if not valid_samples:
            raise ValueError(f"sample {sample_name!r} has no valid device samples")

        max_len = max(sample["csi"].shape[-1] for sample in valid_samples)
        reference_sample = max(valid_samples, key=lambda sample: sample["csi"].shape[-1])
        padded_csi = []

        for sample in device_samples:
            if sample is None:
                sample_csi = torch.full((*reference_sample["csi"].shape[:-1], max_len), torch.nan, dtype=torch.float32)
            else:
                csi = sample["csi"]
                pad_len = max_len - csi.shape[-1]
                if pad_len > 0:
                    pad = torch.full((*csi.shape[:-1], pad_len), torch.nan, dtype=csi.dtype, device=csi.device)
                    sample_csi = torch.cat([pad, csi], dim=-1)
                else:
                    sample_csi = csi
            padded_csi.append(sample_csi)

        return {
            "csi": torch.stack(padded_csi, dim=0),
            "timestamp": reference_sample["timestamp"],
            "label": self._get_label(sample_name, reference_sample["local_idx"]),
        }

    def _get_index_downsample_indices(self, length):
        return np.arange(0, length, self.time_stride)

    def _timestamp_unit_scale(self):
        if self.timestamp_unit == "s":
            return 1.0
        if self.timestamp_unit == "ms":
            return 1e3
        if self.timestamp_unit == "us":
            return 1e6
        if self.timestamp_unit == "ns":
            return 1e9

    def _get_timestamp_downsample_indices(self, timestamp):
        timestamp = np.asarray(timestamp)
        if len(timestamp) <= 1:
            return np.arange(len(timestamp))
        target_interval = self.timestamp_unit / self.target_frequency
        target_times = np.arange(timestamp[0], timestamp[-1] + target_interval * 0.5, target_interval)
        # 目前是通过匹配去搜索的最近的的。（确实最简单高效）
        indices = np.searchsorted(timestamp, target_times)
        indices = np.clip(indices, 0, len(timestamp) - 1)
        prev_indices = np.maximum(indices - 1, 0)
        use_prev = np.abs(timestamp[prev_indices] - target_times) <= np.abs(timestamp[indices] - target_times)
        indices = np.where(use_prev, prev_indices, indices)
        return np.unique(indices)

    def _get_time_indices(self, start, end):
        if self.time_downsample_mode == "index":
            return slice(start, end, self.time_stride)
        timestamp = self.timestamp[start:end]
        return start + self._get_timestamp_downsample_indices(timestamp)

    @staticmethod
    def _selector(indices):
        return slice(None) if indices is None else indices

    def _local_bounds(self, local_idx):
        return (
            int(np.asarray(self.offset[local_idx])),
            int(np.asarray(self.offset[local_idx + 1])),
        )

    def _output_time_selection(self, start, end, output_time_range=None):
        """Map a range in loader-output coordinates back to raw Zarr indices."""
        full_selection = (
            self._get_time_indices(start, end)
            if self.time_downsample_mode is not None
            else slice(start, end)
        )
        if output_time_range is None:
            return full_selection

        output_start, output_end = (int(value) for value in output_time_range)
        if output_start < 0 or output_end < output_start:
            raise ValueError(
                f"invalid output_time_range: {output_time_range}"
            )
        if isinstance(full_selection, slice):
            raw_step = full_selection.step or 1
            raw_start = full_selection.start or 0
            raw_stop = full_selection.stop or raw_start
            output_length = len(range(raw_start, raw_stop, raw_step))
            output_start = min(output_start, output_length)
            output_end = min(output_end, output_length)
            return slice(
                raw_start + output_start * raw_step,
                raw_start + output_end * raw_step,
                raw_step,
            )
        return full_selection[output_start:output_end]

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas: list=None,
        chosen_subcarriers: list=None,
        output_time_range=None,
    ):
        '''公共单设备加载: 只出 csi + timestamp, 不碰 label(label 是每样本级、数据集专属, 走 _get_label 钩子)。'''
        start, end = self._local_bounds(local_idx)
        if end <= start:            # 空样本(如 octonet 零长度 node) → 视为缺失, get_device_samples 当 None 处理
            return None
        if self.csi is None:
            raise ValueError(f"zarr store {self.zarr_path!r} has no readable csi array metadata")

        subcarrier_sel = self._selector(chosen_subcarriers)
        time_sel = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        storage_time_sel = time_sel
        gather_time = None
        if not isinstance(time_sel, slice):
            time_indices = np.asarray(time_sel, dtype=np.int64)
            if not len(time_indices):
                return None
            storage_start = int(time_indices[0])
            storage_end = int(time_indices[-1]) + 1
            storage_time_sel = slice(storage_start, storage_end)
            gather_time = time_indices - storage_start

        # ndim-自适应切片: 轴0=real/imag, 倒数第二=subcarrier, 倒数第一=time,
        # 中间的天线/链路轴(1个=[ant] 或 2个=[tx,rx])默认全取。兼容 4维(老三/exposing/octonet)与 5维(wimans)。
        # 注: chosen_antennas 在多天线轴下语义不唯一, 通用路径默认全取(当前调用方均传 None)。
        mid = self.csi.ndim - 3
        sel = tuple(
            [slice(None)]
            + [slice(None)] * mid
            + [subcarrier_sel, storage_time_sel]
        )
        csi_array = np.asarray(self.csi.oindex[sel], dtype=np.float32)
        if gather_time is not None:
            csi_array = csi_array[..., gather_time]
        csi = torch.from_numpy(csi_array)
        # tx 轴规范: 无 tx 轴的数据集补 tx=1 → 统一 [2, tx, rx, subcarrier, time]
        if not self.raw_has_tx_axis:
            csi = csi.unsqueeze(1)

        timestamp = self._load_timestamp(time_sel)
        return {"csi": csi, "timestamp": timestamp, "local_idx": local_idx}

    def form_sample_window(
        self,
        sample_name,
        output_time_range,
        chosen_devices=None,
        chosen_antennas=None,
        chosen_subcarriers=None,
    ):
        """Load only one aligned output-time window from a grouped sample.

        Device streams retain the existing left-padding convention.  This
        method is additive: the historical ``form_sample`` and ``get_sample``
        paths continue to read complete samples exactly as before.
        """
        idx_list = self._idx_list(sample_name)
        if chosen_devices is not None:
            idx_list = [idx_list[index] for index in chosen_devices]

        local_lengths = []
        for local_idx in idx_list:
            if local_idx < 0:
                local_lengths.append(None)
                continue
            start, end = self._local_bounds(local_idx)
            if self.time_downsample_mode is None:
                length = end - start
            elif self.time_downsample_mode == "index":
                length = (end - start + self.time_stride - 1) // self.time_stride
            else:
                length = len(self._get_time_indices(start, end))
            local_lengths.append(length)

        valid_lengths = [length for length in local_lengths if length is not None]
        if not valid_lengths:
            raise ValueError(f"sample {sample_name!r} has no valid device samples")
        max_len = max(valid_lengths)
        window_start, window_end = (int(value) for value in output_time_range)
        if window_start < 0 or window_end <= window_start or window_end > max_len:
            raise ValueError(
                f"invalid output window {output_time_range} for length {max_len}"
            )
        window_len = window_end - window_start

        loaded = []
        for local_idx, local_len in zip(idx_list, local_lengths):
            if local_idx < 0:
                loaded.append(None)
                continue
            left_pad_full = max_len - local_len
            overlap_start = max(window_start, left_pad_full)
            overlap_end = min(window_end, max_len)
            if overlap_end <= overlap_start:
                loaded.append(None)
                continue
            local_range = (
                overlap_start - left_pad_full,
                overlap_end - left_pad_full,
            )
            sample = self._load_device_sample(
                local_idx,
                chosen_antennas,
                chosen_subcarriers,
                output_time_range=local_range,
            )
            if sample is None:
                loaded.append(None)
                continue
            left_pad = overlap_start - window_start
            right_pad = window_end - overlap_end
            loaded.append((sample, left_pad, right_pad))

        valid_samples = [item for item in loaded if item is not None]
        if not valid_samples:
            raise ValueError(
                f"sample {sample_name!r} has no data in window {output_time_range}"
            )
        reference_sample = max(
            valid_samples,
            key=lambda item: item[0]["csi"].shape[-1],
        )[0]
        padded_csi = []
        for item in loaded:
            if item is None:
                sample_csi = torch.full(
                    (*reference_sample["csi"].shape[:-1], window_len),
                    torch.nan,
                    dtype=torch.float32,
                )
            else:
                sample, left_pad, right_pad = item
                sample_csi = torch.nn.functional.pad(
                    sample["csi"],
                    (left_pad, right_pad),
                    mode="constant",
                    value=float("nan"),
                )
            padded_csi.append(sample_csi)

        return {
            "csi": torch.stack(padded_csi, dim=0),
            "timestamp": reference_sample["timestamp"],
            "label": self._get_label(
                sample_name, reference_sample["local_idx"]
            ),
        }

    def _load_timestamp(self, time_sel):
        '''取时间戳张量。基类默认把数值时间戳直接张量化；子类可覆写(如 octonet 把 datetime 转相对 us)。'''
        if self.timestamp is None:
            return None
        return torch.from_numpy(np.asarray(self.timestamp[time_sel]))

    def _get_label(self, sample_name, ref_local_idx):
        '''标签钩子: 基类默认从 zarr 的 label 数组按参考设备下标取(+label_offset)。
        子类可覆写(如 wimans 无 label 数组、动态从内部标注按 label_mode 算单人/多人/计数)。'''
        if self.labels is None:
            return torch.tensor(-1, dtype=torch.long)
        return torch.tensor(int(self.labels[ref_local_idx]), dtype=torch.long) + self.label_offset

'''
最终发现，每个数据集的样本都会有自己的一些问题，
所以基本都要针对数据集高一些额外的配置，处理，
所以就得为每个数据集单独写一个类,
附带一些说明
'''
@DATASET.register_module('widar3_0')
class ZarrDataset_widar3_int8(ZarrDataset):
    def __init__(self,
                data_list=None,
                label_offset = -1,
                subcarrier_num=None,
                *args, **kwargs):
        zarr_path = get_zarr_data_path("widar3_0")
        time_downsample_mode="timestamp"  # "index" or "timestamp" or "None"
        target_frequency=200 # 以前用的就是200
        timestamp_unit="us"  # 不需要auto，数字，或者字符

        super().__init__(
            zarr_path=zarr_path, data_list=data_list, time_downsample_mode=time_downsample_mode,target_frequency=target_frequency, timestamp_unit=timestamp_unit, label_offset=label_offset,
            *args, **kwargs)
        '''
        widar3涉及到一些异常样本的处理，他有一个 device_mask 属性，用来屏蔽问题样本。。
        先直接默认不加载这些问题样本。。。
        '''
        self.device_mask = self.root.attrs["device_mask"]  # 字典，里面是list，用0屏蔽。
        if subcarrier_num is not None:  # 一共30个子载波
            self.chosen_subcarriers = np.linspace(0, 29, subcarrier_num, dtype=np.int64).tolist()

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        # 关键要考虑的问题在于，或者，训练干脆就不用这批样本算了，fk, 为了这300来个还得去调试，很不划算。。。作为训练样本就应该统一！
        # device_mask = self.device_mask[sample_name]  # list
        result = super().form_sample(sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas, chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)

        timestamp = result['timestamp'].to(torch.float64)
        timestamp = timestamp - timestamp[0]   # 从0开始
        result['timestamp'] = timestamp.to(torch.float32)
        return result

@DATASET.register_module('xrf55_0')
class ZarrDataset_xrf55_0(ZarrDataset):
    def __init__(self,
                data_list=None,
                label_offset = -1,
                subcarrier_num=None,
                *args, **kwargs):
        '''
        它本身就是200hz, 1000个样本点（我默认用的是500，这个对性能几乎没什么影响）
        timestamp需要额外考虑如何返回timestamp。。。
        这样就是绑定了具体了zarr文件，所以path不需要传入
        '''
        zarr_path = get_zarr_data_path("xrf55_0")
        time_downsample_mode="index"  # "index" or "timestamp" or "None"
        time_stride=2

        super().__init__(zarr_path=zarr_path, data_list=data_list, time_downsample_mode=time_downsample_mode, time_stride=time_stride, label_offset=label_offset, *args, **kwargs)

        # 它的timestamp需要重构, 目前就是，根据降采样计算就行
        # fre = 200
        raw_timestamp =torch.linspace(0, 5*1e6, 1001, dtype=torch.float32)[0:1000]
        self.new_timestamp = raw_timestamp[::time_stride]

        if subcarrier_num is not None:  # 一共30个子载波
            self.chosen_subcarriers = np.linspace(0, 29, subcarrier_num, dtype=np.int64).tolist()

    # 还是重写吧，timestamp这个从头来。。。
    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        result = super().form_sample(sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas, chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)
        result["timestamp"] = self.new_timestamp
        return result


@DATASET.register_module('wicv_0')
class ZarrDataset_wicv_int8(ZarrDataset):
    def __init__(self,
                data_list=None,
                label_offset=-1,
                subcarrier_num=None,
                *args, **kwargs):
        zarr_path = get_zarr_data_path("wicv_0")
        time_downsample_mode="timestamp"  # "index" or "timestamp" or "None"
        target_frequency=200 # 试用200看看吧
        timestamp_unit="us"  #
        super().__init__(
            zarr_path=zarr_path, data_list=data_list, time_downsample_mode=time_downsample_mode,target_frequency=target_frequency, timestamp_unit=timestamp_unit, label_offset=label_offset, *args, **kwargs)
        '''
        wicv 里面有一些样本会缺失部分设备,比如 1-13-1-1-5-4 原始就缺失device 3的数据,name_to_idx中用 -1 表示缺失
        '''
        if subcarrier_num is not None:  # 一共30个子载波
            self.chosen_subcarriers = np.linspace(0, 29, subcarrier_num, dtype=np.int64).tolist()

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        result = super().form_sample(sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas, chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)

        timestamp = result['timestamp'].to(torch.float64)
        timestamp = timestamp - timestamp[0]
        result['timestamp'] = timestamp.to(torch.float32)
        return result


@DATASET.register_module('wimans_0')
class ZarrDataset_wimans_0(ZarrDataset):
    '''WiMANS: 单收发对, 发射机3天线 × 接收机3天线 = 9 链路。原生带 tx 轴 → raw_has_tx_axis=True。
    zarr 单设备原生 [2, tx=3, rx=3, subcarrier=30, time]; name_to_idx 为 int(单设备)。
    标签: zarr 无 label 数组; annotation.csv 已折入 (num_users / user_activity_id[N,6] / user_location_id / environment_id / wifi_band_id, 类表见 attrs)。
    多人天生无单一 softmax 标签 → 动态 _get_label 按 label_mode:
      single(默认): 仅 num_users==1 有效, 标签=活跃槽活动 id(0-8, +label_offset); 0人/多人 → -1(不进单人分类)。
      count : [9] 每类活动人数(身份无关计数, 供将来多人)。
      multi : [6] 每槽活动 id(缺席 -1, 供将来复刻官方 6×9)。
    时间: timestamp_low(us) 降采样到 200Hz, 归零。活动 id 顺序对齐 WiMANS 官方(0=nothing..8=stand_up)。'''
    raw_has_tx_axis = True
    timestamp_array_name = "timestamp_low"

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, label_mode="single", **kwargs):
        zarr_path = get_zarr_data_path("wimans_0")
        super().__init__(
            zarr_path=zarr_path, data_list=data_list,
            time_downsample_mode="timestamp", target_frequency=200, timestamp_unit="us",
            label_offset=label_offset, **kwargs)
        self.label_mode = label_mode
        self.user_activity_id = np.asarray(self.root["user_activity_id"][:])   # [N, 6], 缺席 -1
        self.num_users = np.asarray(self.root["num_users"][:])
        self.activity_classes = list(self.root.attrs["activity_classes"])
        self.chosen_subcarriers = (np.linspace(0, 29, subcarrier_num, dtype=np.int64).tolist()
                                   if subcarrier_num is not None else None)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        result = super().form_sample(
            sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)
        t = result['timestamp'].to(torch.float64)
        result['timestamp'] = (t - t[0]).to(torch.float32)
        return result

    def _get_label(self, sample_name, ref_local_idx):
        '''wimans 标签是每样本级(单设备 → ref_local_idx 即样本 idx)。'''
        acts = np.asarray(self.user_activity_id[ref_local_idx])   # [6], 缺席 -1
        if self.label_mode == "single":
            present = acts[acts >= 0]
            if len(present) == 1:
                # activity_id 0基 → +1 视作"1基类号"(与老三 zarr 的 1 基 raw 一致), 再 +label_offset。
                # 默认 label_offset=-1 → 独立探针得 0基 [0,8]; 池内偏移则与老三同规。
                return torch.tensor(int(present[0]) + 1 + self.label_offset, dtype=torch.long)
            return torch.tensor(-1, dtype=torch.long)   # 0人/多人: 不进单人分类(-1 作 ignore 哨兵)

        if self.label_mode == "count":
            cnt = np.bincount(acts[acts >= 0], minlength=len(self.activity_classes))
            return torch.tensor(cnt.astype(np.int64), dtype=torch.long)   # [9]
        if self.label_mode == "multi":
            return torch.tensor(acts.astype(np.int64), dtype=torch.long)   # [6], 缺席 -1
        raise ValueError("unknown label_mode: %s" % self.label_mode)


@DATASET.register_module('octonet_0')
class ZarrDataset_octonet_0(ZarrDataset):
    '''OctoNet WiFi: Intel AX200 网卡 @40MHz = 802.11n HT40 → 114 子载波(协议布局, 非网卡特性)。
    CSI 数组名 = "frames" int16 [2, 2, 114, time] = [real/imag, txrx_link(2), subcarrier, time]; 4 node/segment。
    ─ 采样率 75.62Hz(官方常量) 远低于 200 → 不降采样(time_downsample_mode=None), 保原生时序。
    ─ timestamp 存的是 datetime 对象(非均匀 ~10-13ms)→ _load_timestamp 覆写转"相对微秒(零基)"。
    ─ 114 子载波含 6 个 HT40 导频(协议固定 逻辑 ±{11,25,53} → 数组索引 [5,33,47,66,80,108], 幅度仅3-5%非数据)
      → 丢弃 → 108 有效数据子载波; 从有效池等间隔选 subcarrier_num 个(默认存全 108)。
    ─ 样本单元 = segment(每段 = 一次活动实例 ~8-12s)。recording = subject-activity-trial 单一活动,
      切成 ~7 个同活动 segment(实例); 分类/预训练均以 segment 为单元(不拼回 recording, 段间有裁切间隙)。
    ─ 标签: activity 字符串按 segment 存(64 类)→ _get_label 覆写 segment→activity→id(sorted-unique 稳定,
      +1 对齐老三 1 基约定)。
    ─ name_to_idx: segment名→[4 node全局idx], 缺 node = -1(基类 NaN 填充; 仅 7 段有缺 node);
      477 个空段(T=0)由 separate_file 的 octonet 分支跳过。
    ─ tx 轴: 发射单天线, 2 个 link 当作 rx → raw_has_tx_axis=False(unsqueeze tx=1)。'''
    csi_array_name = "frames"
    raw_has_tx_axis = False
    timestamp_array_name = "timestamp"
    PILOT_SUBCARRIERS = [5, 33, 47, 66, 80, 108]   # 802.11n HT40 导频(协议固定), 丢弃

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        zarr_path = get_zarr_data_path("octonet_0")
        super().__init__(
            zarr_path=zarr_path, data_list=data_list,
            time_downsample_mode=None,   # 75.62Hz 原生, 不降采样
            label_offset=label_offset, **kwargs)
        # 有效子载波池 = 114 去掉 6 导频 = 108
        pilots = set(self.PILOT_SUBCARRIERS)
        valid = [i for i in range(114) if i not in pilots]
        if subcarrier_num is not None:
            self.chosen_subcarriers = [valid[j] for j in np.linspace(0, len(valid) - 1, subcarrier_num, dtype=np.int64)]
        else:
            self.chosen_subcarriers = valid    # 默认也丢导频, 存全部 108 有效
        # activity 字符串 → id (sorted unique, 稳定映射)
        acts = [str(a) for a in self.root["activity"][:]]     # per-segment [num_segments]
        self.activity_classes = sorted(set(acts))
        self.activity_to_id = {a: i for i, a in enumerate(self.activity_classes)}
        self._seg_activity = acts
        self._segment_index = np.asarray(self.root["segment_index"][:])   # per-node → seg idx

    def _load_timestamp(self, time_sel):
        # datetime 对象 → 相对微秒(零基)
        ts = np.asarray(self.timestamp[time_sel], dtype="datetime64[us]")
        rel = (ts - ts[0]).astype("int64").astype("float32")
        return torch.from_numpy(rel)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)

    def _get_label(self, sample_name, ref_local_idx):
        # ref_local_idx = 参考 node 全局 idx → segment idx → activity 字符串 → id
        seg_idx = int(self._segment_index[ref_local_idx])
        aid = self.activity_to_id[self._seg_activity[seg_idx]]
        return torch.tensor(aid + 1 + self.label_offset, dtype=torch.long)


@DATASET.register_module('xrfv2_0')
class ZarrDataset_xrfv2_0(ZarrDataset):
    '''XRFV2 WiFi: 原始存的是幅度+相位(csi_amp/csi_phase float32 [recv3, ant3, sub30, time]), 非复数。
    ─ 统一策略: 保持原始 amp/phase 存储(最精确、相位在, 源本就是amp/pha非复数), 加载时**重建复数**
      real=amp·cos(pha), imag=amp·sin(pha) → [2, recv, ant, sub, time]; 下游 vector_norm 还原幅度,
      相位/复数保留(atan2 可还原, 可做 ratio 派生)。amp/phase↔复数无损(amp恒>0)。
    ─ 散布 NaN(0.3-7%, CSI抽取质量缺口): 重建后对 real/imag 沿时间**线性插值**填(避开相位±π wrap)。
    ─ 采样率 200Hz(官方), 无 timestamp → 合成相对 us(零基), **不降采样**。
    ─ 连续动作定位: 一个 recording 内多个不同动作。unit 两粒度:
        "recording"(默认, 预训练): 整条 recording, 多动作无单一标签(-1)。
        "segment"(分类): 按 segment_start/end 切单动作, 标签=action_id(30类)。
      segment 名="{recording}#seg{k}"; 由元数据构造段级绝对时间范围(_abs_start/_abs_end), 复用基类切片。
    ─ raw Zarr 把整块 Wi-Fi 模态记为一个 sample(name_to_idx int)，但 3 recv 是三台
      物理接收设备。派生 loader 将 recv 轴提升为 device 轴，即 D=3,A=3；不能把它
      解释成一个 device 的 A=9。'''
    csi_array_name = "csi_amp"     # base __init__ 用它设 self.csi(占位; 实际读 amp+phase)
    # 原始文件把三台 receiver 放在单个 Wi-Fi 模态槽的首个 link 轴。
    # 论文 v2 token 路径将该轴提升为 device，得到 D=3,A=3。
    promote_first_link_axis_to_device = True

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, unit="recording", **kwargs):
        zarr_path = get_zarr_data_path("xrfv2_0")
        super().__init__(zarr_path=zarr_path, data_list=data_list,
                         time_downsample_mode=None, label_offset=label_offset, **kwargs)
        self.csi_amp = self.root["csi_amp"]; self.csi_phase = self.root["csi_phase"]
        self.unit = unit
        n_sub = int(self.csi_amp.shape[2])
        self.chosen_subcarriers = (np.linspace(0, n_sub - 1, subcarrier_num, dtype=np.int64).tolist()
                                   if subcarrier_num is not None else None)
        rec_off = np.asarray(self.root["offset"][:])
        if unit == "recording":
            self._abs_start = rec_off[:-1]; self._abs_end = rec_off[1:]
            self._sample_action = None                     # 多动作 → 无单一标签
        elif unit == "segment":
            loff = np.asarray(self.root["label_offset"][:])
            ss = np.asarray(self.root["segment_start"][:]); se = np.asarray(self.root["segment_end"][:])
            aid = np.asarray(self.root["action_id"][:]); fn = [str(x) for x in self.root["file_names"][:]]
            seg_rec = np.zeros(len(aid), dtype=np.int64)
            for rr in range(len(fn)):
                seg_rec[int(loff[rr]):int(loff[rr + 1])] = rr
            self._abs_start = rec_off[seg_rec] + ss        # 段级绝对时间起
            self._abs_end = rec_off[seg_rec] + se
            self._sample_action = aid
            self.name_to_idx = {f"{fn[seg_rec[s]]}#seg{int(s - loff[seg_rec[s]])}": s for s in range(len(aid))}
        else:
            raise ValueError(f"unknown unit: {unit}")

    @staticmethod
    def _interp_nan_time(x):
        '''沿最后一维(时间)逐通道线性插值填 NaN(整行 NaN → 置 0)。'''
        flat = x.reshape(-1, x.shape[-1])
        t = np.arange(x.shape[-1])
        for row in flat:
            m = np.isnan(row)
            if m.any():
                row[m] = np.interp(t[m], t[~m], row[~m]) if (~m).any() else 0.0
        return x

    def _local_bounds(self, local_idx):
        return int(self._abs_start[local_idx]), int(self._abs_end[local_idx])

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        start, end = self._local_bounds(local_idx)
        time_sel = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        sub_sel = self._selector(chosen_subcarriers)
        amp = np.asarray(self.csi_amp.oindex[:, :, sub_sel, time_sel], dtype=np.float32)    # [recv, ant, sub, T]
        pha = np.asarray(self.csi_phase.oindex[:, :, sub_sel, time_sel], dtype=np.float32)
        real = self._interp_nan_time(amp * np.cos(pha))
        imag = self._interp_nan_time(amp * np.sin(pha))
        csi = torch.from_numpy(np.stack([real, imag], axis=0))    # [2, recv, ant, sub, T]
        timestamp = torch.arange(csi.shape[-1], dtype=torch.float32) * (1e6 / 200.0)   # 200Hz 相对 us
        return {"csi": csi, "timestamp": timestamp, "local_idx": local_idx}

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(sample_name, chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)

    def _get_label(self, sample_name, ref_local_idx):
        if self._sample_action is None:
            return torch.tensor(-1, dtype=torch.long)      # recording 模式: 多动作无单一标签
        return torch.tensor(int(self._sample_action[ref_local_idx]) + 1 + self.label_offset, dtype=torch.long)


@DATASET.register_module('exposing_0')
class ZarrDataset_exposing_0(ZarrDataset):
    '''Exposing-the-CSI (160MHz 802.11ax): csi int32 [2, rxant4, subcarrier2048, time], 4维 real/imag 与基类同构。
    ─ 2048点FFT, 58个协议空/保护/DC子载波(左右边缘 + 两个80MHz段界), attrs valid_subcarrier_indices_0based=1990有效。
    ─ 3 接收机 a/b/c **同步**记录同一场景+动作(实测各恒12000点)→ **分组为多设备样本**(用 recording_name_to_idx),
      3机×4天线=12 通道/子载波。契合多接收机融合。
    ─ 子载波极局部冗余(相邻corr0.997)但160MHz频选强(PCA有效维度~7-11: 90%需7/95%需11/99%需28)
      → 从1990有效池等间隔抽 subcarrier_num 个; **均匀抽3太少(<90%方差), 建议~15-30**。
    ─ band_num(推荐4): 160MHz=4个40MHz RU半块(物理); 每带内抽 subcarrier_num 个、band-major 排 →
      配模型 subcarrier_num=每带数, 折叠后 (device×antenna×band) 成独立 token, "把带当天线"(不改模型架构)。
    ─ 无 timestamp → 150Hz 合成(零基), 不降采样。标签 activity_id(12类)。单发射天线→raw_has_tx_axis=False。
    ─ base _load_device_sample 直接可用(4维切片+tx unsqueeze); 仅覆写 timestamp/label + 换 name_to_idx/子载波池。'''
    csi_array_name = "csi"
    raw_has_tx_axis = False
    # Paper-v2 treats the four 40 MHz regions as virtual links and samples K
    # native tones inside each.  Legacy loaders still honor their historical
    # ``band_num`` argument independently.
    paper_frequency_group_count = 4

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, band_num=None, **kwargs):
        zarr_path = get_zarr_data_path("exposing_0")
        super().__init__(zarr_path=zarr_path, data_list=data_list,
                         time_downsample_mode=None, label_offset=label_offset, **kwargs)   # 150Hz原生, 不降采样
        # 分组: a/b/c 三机同步 → 用 recording_name_to_idx(组名→[3机全局idx])
        self.name_to_idx = dict(self.root.attrs["recording_name_to_idx"])
        self.band_num = band_num
        # 有效子载波池(去58协议空)
        valid = list(self.root.attrs["valid_subcarrier_indices_0based"])
        if band_num is not None and subcarrier_num is not None:
            # ── 分带(band_num=4 = 160MHz 的 4 个 40MHz RU半块): 按 bin 均分 band_num 组, 每组内等间隔取
            # subcarrier_num 个, band-major 排序 → 配合模型 subcarrier_num=每带数, 子载波折叠后
            # (device×antenna×band) 成独立 token = "把带当天线"(不改模型架构, 只多了 band 这个变量轴)。
            groups = {}
            for sc in valid:
                b = min(sc * band_num // 2048, band_num - 1)
                groups.setdefault(b, []).append(sc)
            chosen = []
            for b in range(band_num):
                g = groups.get(b, [])
                if g:
                    chosen += [g[j] for j in np.linspace(0, len(g) - 1, subcarrier_num, dtype=np.int64)]
            self.chosen_subcarriers = chosen
        elif subcarrier_num is not None:                 # 均匀抽(不分带): 从1990有效等间隔取 subcarrier_num 个
            self.chosen_subcarriers = [valid[j] for j in np.linspace(0, len(valid) - 1, subcarrier_num, dtype=np.int64)]
        else:
            self.chosen_subcarriers = valid              # None=全1990(通道很多, 建议设值)
        self._activity_id = np.asarray(self.root["activity_id"][:])   # per 单机样本 [252]

    def _load_timestamp(self, time_sel):
        # 无 timestamp → 150Hz 合成相对 us(零基)
        n = (time_sel.stop - time_sel.start) if isinstance(time_sel, slice) else len(time_sel)
        return torch.arange(n, dtype=torch.float32) * (1e6 / 150.0)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas,
                                   chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)

    def _get_label(self, sample_name, ref_local_idx):
        # activity_id 按单机样本 idx; 组内 3 机同活动 → 取参考机
        return torch.tensor(int(self._activity_id[ref_local_idx]) + 1 + self.label_offset, dtype=torch.long)


@DATASET.register_module('wigitation_0')
class ZarrDataset_wigitation_0(ZarrDataset):
    '''Wi-Gitation: 单发单收但 tx=rx=3(3×3 MIMO), **仅幅度**(csi_amp float16 [antA3, antB3, sub30, time], 无相位)。
    ─ 已平滑 + 降采样到 100Hz, 时序恒 12000; 100<200 → 不降采样(time_downsample_mode=None)。
    ─ 4 个节点 {0,1,3,4}(无节点2)= 多设备, 按 (活动-位置-人员) 分组; name_to_idx 缺节点填 -1(105/343 组缺1个,
      恒为节点3或4)→ 基类 NaN 填充。标签=活动(9类, zarr 存 1 基, +label_offset=-1 → 0基)。
    ─ 幅度并入管线: 覆写 _load_device_sample 读 csi_amp → 加一个 size-1 的 "real/imag" 轴, 下游 vector_norm
      对 size-1 取模 = 幅度本身(无相位可留)。无 timestamp → 100Hz 合成。'''
    csi_array_name = "csi_amp"

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        zarr_path = get_zarr_data_path("wigitation_0")
        super().__init__(zarr_path=zarr_path, data_list=data_list,
                         time_downsample_mode=None, label_offset=label_offset, **kwargs)   # 100Hz原生, 不降采样
        self.chosen_subcarriers = (np.linspace(0, 29, subcarrier_num, dtype=np.int64).tolist()
                                   if subcarrier_num is not None else None)

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        start, end = self._local_bounds(local_idx)
        if end <= start:
            return None
        time_sel = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        sub_sel = self._selector(chosen_subcarriers)
        amp = np.asarray(self.csi.oindex[:, :, sub_sel, time_sel], dtype=np.float32)   # [antA, antB, sub, time]
        csi = torch.from_numpy(amp).unsqueeze(0)   # [1, antA, antB, sub, time]: size-1 "real/imag" 轴, vector_norm 还原幅度
        timestamp = torch.arange(csi.shape[-1], dtype=torch.float32) * (1e6 / 100.0)      # 100Hz 相对 us
        return {"csi": csi, "timestamp": timestamp, "local_idx": local_idx}

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(sample_name, chosen_devices=chosen_devices, chosen_antennas=chosen_antennas,
                                   chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers)


@DATASET.register_module("multi_zarr_dataset")
class MultiZarrDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        _type="train",
        sub_datasets: dict = None,
        subcarrier_num=3,
        subcarrier_token_version="v1_fixed_fold",
        subcarrier_sampling_mode=None,
        subcarrier_seed=42,
        chosen_devices=None,
        chosen_devices_by_dataset=None,
        chosen_antennas=None,
        max_clip_time=3000,
        **kwargs,
    ):
        self._type = _type
        self.max_clip_time = max_clip_time
        self.chosen_devices = chosen_devices
        self.chosen_devices_by_dataset = {
            str(key): tuple(int(value) for value in values)
            for key, values in dict(
                chosen_devices_by_dataset or {}
            ).items()
        }
        unknown_device_keys = set(self.chosen_devices_by_dataset) - set(
            (sub_datasets or {}).keys()
        )
        if unknown_device_keys:
            raise ValueError(
                "chosen_devices_by_dataset contains unselected raw source "
                f"key(s): {sorted(unknown_device_keys)}"
            )
        if self.chosen_devices is not None and self.chosen_devices_by_dataset:
            raise ValueError(
                "pass either global chosen_devices or "
                "chosen_devices_by_dataset, not both"
            )
        self.chosen_antennas = chosen_antennas
        self.subcarrier_token_version = normalize_subcarrier_token_version(
            subcarrier_token_version
        )
        self.subcarrier_num = int(subcarrier_num) if subcarrier_num is not None else None
        if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2:
            if self.subcarrier_num is None or self.subcarrier_num < 1:
                raise ValueError(
                    "v2_stratified_frequency requires a positive subcarrier_num"
                )
            default_mode = "random" if _type == "train" else "midpoint"
            self.subcarrier_sampling_mode = str(
                subcarrier_sampling_mode or default_mode
            ).strip().lower()
            if self.subcarrier_sampling_mode not in {"random", "midpoint"}:
                raise ValueError(
                    "subcarrier_sampling_mode must be random or midpoint, got "
                    f"{self.subcarrier_sampling_mode!r}"
                )
        else:
            self.subcarrier_sampling_mode = "fixed"
        self.subcarrier_seed = int(subcarrier_seed)
        self._subcarrier_epoch = mp.Value("q", 0, lock=True)
        self._subcarrier_selection_info = {}
        # Only the count is common across sources.  The actual original
        # subcarrier indices are selected by each per-dataset loader (30- and
        # 114-subcarrier sources must not share one hard-coded index list).
        self.chosen_subcarriers = list(range(subcarrier_num)) if subcarrier_num else None
        # v1 asks each source loader to choose its historical fixed K values.
        # v2 keeps the loader's complete valid native pool and selects K only
        # when a concrete sample is read.
        loader_subcarrier_num = (
            None
            if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2
            else subcarrier_num
        )
        self.datasets, self.global_idx, self.clip_ranges, self.lengths = self._build_datasets(
            sub_datasets,
            subcarrier_num=loader_subcarrier_num,
        )
        self._frequency_info = {}
        self._availability_info = {}
        self._first_index_by_source = {}
        for index, (source_key, _sample_name) in enumerate(self.global_idx):
            self._first_index_by_source.setdefault(source_key, index)
        # 下游探针: dataset_key -> 整数 id + 全局 label 区间 (镜像 MultiDerivedZarrDataset)
        self.dataset_keys = list((sub_datasets or {}).keys())
        self.dataset_id_of = {k: i for i, k in enumerate(self.dataset_keys)}
        from module.datasets_info import get_source_key as _gsk
        self.dataset_id_by_source = {_gsk(k): i for i, k in enumerate(self.dataset_keys)}
        self.dataset_label_ranges = {}
        self.dataset_label_spaces = {}
        self.label_space_ranges = {}
        for k in self.dataset_keys:
            sc = sub_datasets[k]
            if sc.get('num_classes') is not None:
                label_range = (sc['label_offset'] + 1, sc['num_classes'])
                label_space = sc.get('label_space', f'dataset:{k}')
                previous = self.label_space_ranges.setdefault(label_space, label_range)
                if previous != label_range:
                    raise ValueError(
                        f"label_space {label_space!r} maps to inconsistent ranges: "
                        f"{previous} vs {label_range}"
                    )
                self.dataset_label_ranges[k] = label_range
                self.dataset_label_spaces[k] = label_space

    def _chosen_devices_for(self, source_key):
        chosen = self.chosen_devices_by_dataset.get(
            source_key,
            self.chosen_devices,
        )
        return None if chosen is None else list(chosen)

    def _build_datasets(self, sub_datasets, subcarrier_num=3):
        '''
        聚合数据集，构建全局索引。
        '''
        from module.data.derived_zarr_dataset import expand_clips   # 复用等长 clip 切分 (local import 避免 load-time 环)
        datasets = {}
        # global_dict= {}  # 全局索引
        global_idx = []
        clip_ranges = []   # 与 global_idx 平行: 每条目 (clip_start, clip_end); global_idx 仍 2-tuple 不破坏下游解包
        lengths = []
        for dataset in sub_datasets.keys():
            sub_dataset = sub_datasets[dataset]
            zarr_dataset_config = dict(
                name = dataset,
                data_list=sub_dataset['data_list'],
                label_offset=sub_dataset['label_offset'],
                subcarrier_num=subcarrier_num
            )
            zarr_dataset_config.update(sub_dataset.get("loader_kwargs") or {})
            datasets[dataset] = build_dataset(zarr_dataset_config)
            # global_dict.update(data_lists[dataset])
            for sample_name in tqdm(sub_dataset['data_list']):
                total_time = datasets[dataset].get_sample_length(
                    sample_name,
                    chosen_devices=self._chosen_devices_for(dataset),
                )
                for (cs, ce) in expand_clips(total_time, self.max_clip_time):
                    global_idx.append((dataset, sample_name))
                    clip_ranges.append((cs, ce))
                    lengths.append(ce - cs)
        return datasets, global_idx, clip_ranges, lengths


    def __len__(self):
        return len(self.global_idx)

    @property
    def subcarrier_epoch(self):
        with self._subcarrier_epoch.get_lock():
            return int(self._subcarrier_epoch.value)

    def set_epoch(self, epoch):
        """Refresh deterministic SSL selections without relying on worker RNG."""

        with self._subcarrier_epoch.get_lock():
            self._subcarrier_epoch.value = int(epoch)

    def _selection_info(self, source_key):
        cached = self._subcarrier_selection_info.get(source_key)
        if cached is not None:
            return cached
        dataset = self.datasets[source_key]
        candidates = tuple(self._physical_subcarriers(dataset))
        group_ids = infer_frequency_group_ids(dataset, candidates)
        coordinate_values = infer_frequency_coordinate_values(dataset, candidates)
        group_count = len(tuple(dict.fromkeys(group_ids)))
        # Validate every group at dataset construction/use time rather than
        # failing in a worker after training has already started.
        counts = {
            group_id: group_ids.count(group_id)
            for group_id in dict.fromkeys(group_ids)
        }
        too_small = {
            group_id: size
            for group_id, size in counts.items()
            if size < self.subcarrier_num
        }
        if too_small:
            raise ValueError(
                f"{source_key}: frequency group(s) too small for K={self.subcarrier_num}: "
                f"{too_small}"
            )
        cached = {
            "candidates": candidates,
            "group_ids": group_ids,
            "coordinate_values": coordinate_values,
            "group_count": group_count,
        }
        self._subcarrier_selection_info[source_key] = cached
        return cached

    def _select_subcarriers(self, index, source_key):
        info = self._selection_info(source_key)
        generator = None
        if self.subcarrier_sampling_mode == "random":
            generator = torch.Generator().manual_seed(
                stratified_seed(
                    self.subcarrier_seed,
                    self.subcarrier_epoch,
                    index,
                    self.dataset_id_of[source_key],
                )
            )
        return select_stratified_subcarriers(
            info["candidates"],
            self.subcarrier_num,
            mode=self.subcarrier_sampling_mode,
            generator=generator,
            frequency_group_ids=info["group_ids"],
            coordinate_values=info["coordinate_values"],
        )

    def __getitem__(self, index):
        dataset, sample_name = self.global_idx[index]
        chosen_devices = self._chosen_devices_for(dataset)
        selection = None
        if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2:
            selection = self._select_subcarriers(index, dataset)
        sample = self.datasets[dataset].get_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=self.chosen_antennas,
            chosen_subcarriers=(
                list(selection.storage_indices) if selection is not None else None
            ),
        )
        csi = sample["csi"]
        csi = torch.linalg.vector_norm(csi, dim=1)  # 采用幅度
        if selection is None:
            csi = csi.view(-1, csi.shape[-1])
        else:
            source_dataset = self.datasets[dataset]
            group_count = self._selection_info(dataset)["group_count"]
            if getattr(source_dataset, "promote_first_link_axis_to_device", False):
                selected_device_ids = None
            elif chosen_devices is not None:
                selected_device_ids = chosen_devices
            else:
                selected_device_ids = None
            csi, subcarrier_coords, chan_geo_id, chan_dev_id = (
                canonicalize_selected_amplitude(
                    csi,
                    count_per_group=self.subcarrier_num,
                    relative_coordinates=selection.relative_coordinates,
                    frequency_group_count=group_count,
                    promote_first_link_axis_to_device=getattr(
                        source_dataset,
                        "promote_first_link_axis_to_device",
                        False,
                    ),
                    device_ids=selected_device_ids,
                )
            )
        cs, ce = self.clip_ranges[index]
        if ce - cs < csi.shape[-1]:   # 长样本切出 [cs:ce) 段 (时间轴在末维, timestamp 同步切)
            csi = csi[..., cs:ce]
            if sample.get("timestamp") is not None:
                sample["timestamp"] = sample["timestamp"][cs:ce]
        sample['csi'] = csi
        sample['dataset_id'] = self.dataset_id_of[dataset]
        if selection is not None:
            sample["subcarrier_coords"] = subcarrier_coords
            sample["chan_geo_id"] = chan_geo_id
            sample["chan_dev_id"] = chan_dev_id
            # Kept at sample level for audits/tests; the collator intentionally
            # does not send integer storage indices into the model.
            sample["selected_subcarrier_indices"] = torch.tensor(
                selection.storage_indices,
                dtype=torch.long,
            )
        return sample

    @staticmethod
    def _physical_subcarriers(dataset):
        chosen = getattr(dataset, "chosen_subcarriers", None)
        if chosen is not None:
            return list(chosen)
        csi = getattr(dataset, "csi_amp", None)
        if csi is None:
            csi = dataset.csi
        return list(range(int(csi.shape[-2])))

    def _get_frequency_info(self, source_key):
        cached = self._frequency_info.get(source_key)
        if cached is not None:
            return cached

        index = self._first_index_by_source[source_key]
        _dataset_key, sample_name = self.global_idx[index]
        dataset = self.datasets[source_key]
        physical_subcarriers = self._physical_subcarriers(dataset)
        probe = dataset.form_sample_window(
            sample_name,
            (0, 1),
            chosen_devices=self._chosen_devices_for(source_key),
            chosen_antennas=self.chosen_antennas,
            chosen_subcarriers=physical_subcarriers[:1],
        )
        amplitude = torch.linalg.vector_norm(probe["csi"], dim=1)
        channels = int(amplitude.reshape(-1, amplitude.shape[-1]).shape[0])
        info = {
            "channels": channels,
            "subcarriers": physical_subcarriers,
            "frequency": channels * len(physical_subcarriers),
        }
        self._frequency_info[source_key] = info
        return info

    def get_source_frequency_size(self, source_key):
        return self._get_frequency_info(source_key)["frequency"]

    @staticmethod
    def _local_output_length(dataset, local_idx):
        if local_idx < 0:
            return 0
        start, end = dataset._local_bounds(local_idx)
        if end <= start:
            return 0
        if dataset.time_downsample_mode is None:
            return end - start
        if dataset.time_downsample_mode == "index":
            return (
                end - start + dataset.time_stride - 1
            ) // dataset.time_stride
        return len(dataset._get_time_indices(start, end))

    def is_window_available(
        self,
        index,
        *,
        frequency_range,
        time_range,
    ):
        """Return whether a window intersects at least one real device stream."""
        source_key, sample_name = self.global_idx[index]
        dataset = self.datasets[source_key]
        availability = self._availability_info.get(index)
        if availability is None:
            idx_list = dataset._idx_list(sample_name)
            chosen_devices = self._chosen_devices_for(source_key)
            if chosen_devices is not None:
                idx_list = [idx_list[value] for value in chosen_devices]
            local_lengths = [
                self._local_output_length(dataset, local_idx)
                for local_idx in idx_list
            ]
            info = self._get_frequency_info(source_key)
            availability = {
                "local_lengths": local_lengths,
                "max_len": max(local_lengths, default=0),
                "subcarrier_count": len(info["subcarriers"]),
                "channels_per_device": (
                    info["channels"] // len(idx_list) if idx_list else 0
                ),
            }
            self._availability_info[index] = availability

        local_lengths = availability["local_lengths"]
        max_len = availability["max_len"]
        if max_len <= 0:
            return False

        subcarrier_count = availability["subcarrier_count"]
        channels_per_device = availability["channels_per_device"]
        frequency_start, frequency_end = (
            int(value) for value in frequency_range
        )
        first_channel = frequency_start // subcarrier_count
        last_channel = (frequency_end - 1) // subcarrier_count
        selected_devices = {
            channel // channels_per_device
            for channel in range(first_channel, last_channel + 1)
        }

        clip_start, clip_end = self.clip_ranges[index]
        local_time_start, local_time_end = (int(value) for value in time_range)
        window_start = clip_start + local_time_start
        window_end = clip_start + local_time_end
        if window_end > clip_end:
            return False

        for device_index in selected_devices:
            if not 0 <= device_index < len(local_lengths):
                continue
            local_len = local_lengths[device_index]
            if local_len <= 0:
                continue
            stream_start = max_len - local_len
            if max(window_start, stream_start) < min(window_end, max_len):
                return True
        return False

    def get_window(
        self,
        index,
        *,
        frequency_range,
        time_range,
    ):
        """Read one flattened amplitude window directly from the raw Zarr."""
        source_key, sample_name = self.global_idx[index]
        clip_start, clip_end = self.clip_ranges[index]
        local_time_start, local_time_end = (int(value) for value in time_range)
        if (
            local_time_start < 0
            or local_time_end <= local_time_start
            or local_time_end > clip_end - clip_start
        ):
            raise ValueError(
                f"invalid clip-local time range {time_range} for "
                f"[{clip_start}, {clip_end})"
            )

        info = self._get_frequency_info(source_key)
        frequency_start, frequency_end = (
            int(value) for value in frequency_range
        )
        if (
            frequency_start < 0
            or frequency_end <= frequency_start
            or frequency_end > info["frequency"]
        ):
            raise ValueError(
                f"invalid frequency range {frequency_range} for "
                f"{source_key} size {info['frequency']}"
            )

        subcarrier_count = len(info["subcarriers"])
        requested = list(range(frequency_start, frequency_end))
        channel_indices = [value // subcarrier_count for value in requested]
        subcarrier_positions = [value % subcarrier_count for value in requested]
        selected_positions = sorted(set(subcarrier_positions))
        requested_physical = [
            info["subcarriers"][position] for position in selected_positions
        ]
        physical_start = int(min(requested_physical))
        physical_end = int(max(requested_physical)) + 1

        dataset = self.datasets[source_key]
        sample = dataset.form_sample_window(
            sample_name,
            (
                clip_start + local_time_start,
                clip_start + local_time_end,
            ),
            chosen_devices=self._chosen_devices_for(source_key),
            chosen_antennas=self.chosen_antennas,
            # A contiguous physical slice is much faster than an orthogonal
            # list on the raw stores' chunk layout.  Invalid/gap carriers are
            # removed exactly by ``row_indices`` below.
            chosen_subcarriers=slice(physical_start, physical_end),
        )
        amplitude = torch.linalg.vector_norm(sample["csi"], dim=1)
        flattened = amplitude.reshape(-1, amplitude.shape[-1])
        selected_count = physical_end - physical_start
        row_indices = [
            channel * selected_count
            + int(info["subcarriers"][subcarrier])
            - physical_start
            for channel, subcarrier in zip(
                channel_indices, subcarrier_positions
            )
        ]
        sample["csi"] = flattened[row_indices]
        sample["dataset_id"] = self.dataset_id_of[source_key]
        return sample

    def preprocessing(self, mean=None, std=None):
        raise NotImplementedError("multi_zarr_dataset raw group output does not support global_standlization yet")


class BucketByLengthSampler(Sampler):
    def __init__(
        self,
        lengths,
        batch_size,
        bucket_size=None,
        shuffle=True,
        drop_last=False,
        seed=42,
        num_replicas=1,
        rank=0,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.bucket_size = bucket_size or batch_size * 50
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _build_batches(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))

        if self.shuffle:
            rng.shuffle(indices)

        batches = []
        for bucket_start in range(0, len(indices), self.bucket_size):
            bucket = indices[bucket_start:bucket_start + self.bucket_size]
            bucket.sort(key=lambda idx: self.lengths[idx])
            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start:batch_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        if self.num_replicas > 1:
            if self.drop_last:
                usable = len(batches) // self.num_replicas * self.num_replicas
                batches = batches[:usable]
            else:
                remainder = len(batches) % self.num_replicas
                if remainder != 0 and len(batches) > 0:
                    batches.extend(batches[:self.num_replicas - remainder])
            batches = batches[self.rank::self.num_replicas]

        return batches

    def __iter__(self):
        for batch in self._build_batches():
            yield from batch

    def __len__(self):
        if self.drop_last:
            num_batches = len(self.lengths) // self.batch_size
        else:
            num_batches = (len(self.lengths) + self.batch_size - 1) // self.batch_size

        if self.num_replicas > 1:
            if self.drop_last:
                num_batches = num_batches // self.num_replicas
            else:
                num_batches = (num_batches + self.num_replicas - 1) // self.num_replicas

        return num_batches * self.batch_size


class ZarrRawCollator:
    def __call__(self, samples):
        '''
        sample:
            'csi': [device*antenna*subcarrier, time] [即 multivariate_num, time], 注, 不用样本的 multivariate_num 不一定相同, 然后同一个batch 的time 接近但是可能有轻微差别, 所以需要下面的padding操作
            'timestamp': 都是从 0 开始， 单位 us
            'label': 统一过的全局标签
        '''
        # 为同样本内的channel安排id
        batch_context_list = []
        batch_group_ids_list = []
        batch_labels_list = []
        batch_timestamp_list = []  # 这个也padding nan
        batch_dataset_ids_list = []
        for group_id, sample in enumerate(samples):
            # 暂时考虑 所有样本的 subcarrier 数量都是一致的！，方便后续处理
            csi = sample['csi']
            group_ids = torch.full((csi.shape[0],), fill_value=group_id)
            batch_group_ids_list.append(group_ids)
            batch_context_list.append(csi)
            batch_labels_list.append(sample['label'])
            batch_timestamp_list.append(sample['timestamp'])
            batch_dataset_ids_list.append(int(sample.get('dataset_id', 0)))

        max_len = max(tensor.shape[-1] for tensor in batch_context_list)
        padded_csi = []
        padded_timestamp = []
        for idx in range(len(batch_context_list)):
            csi = batch_context_list[idx]
            timestamp = batch_timestamp_list[idx]
            if csi.shape[-1] < max_len:
                padding = torch.full((*csi.shape[:-1], max_len - csi.shape[-1]), torch.nan, dtype=torch.float32)
                csi = torch.cat([padding, csi], dim=-1)

                timestamp = torch.cat([padding[0], timestamp], dim=-1)
            padded_csi.append(csi)
            padded_timestamp.append(timestamp)
        batch_csi = torch.cat(padded_csi, dim=0)
        # batch_timestamp = torch.stack(padded_timestamp, dim=0) # 就用list 没问题

        batch_labels = torch.tensor(batch_labels_list, dtype=torch.long)
        batch_group_ids = torch.cat(batch_group_ids_list, dim=0)

        # 注意，符合transformers的使用规范，这里的 键 命名应该和model输入一致
        return {
            "inputs": batch_csi,   # [combined_bs,  time]
            "labels": batch_labels, # [num_samples]
            "group_ids": batch_group_ids,
            'timestamps': padded_timestamp,
            'dataset_ids': torch.tensor(batch_dataset_ids_list, dtype=torch.long),  # [num_samples] 下游探针分流
            **(
                {
                    "subcarrier_coords": torch.cat(
                        [sample["subcarrier_coords"] for sample in samples],
                        dim=0,
                    ),
                    "chan_geo_id": torch.cat(
                        [sample["chan_geo_id"] for sample in samples],
                        dim=0,
                    ),
                    "chan_dev_id": torch.cat(
                        [sample["chan_dev_id"] for sample in samples],
                        dim=0,
                    ),
                }
                if "subcarrier_coords" in samples[0]
                else {}
            ),
        }
