import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import torch
from tqdm import tqdm

from core.registries import UTILS


class CsiDataset(torch.utils.data.Dataset):
    """
    Transformers-friendly CSI dataset.

    load_to_memory=True keeps the old dataset.py behavior.
    load_to_memory=False keeps the SSD/on-demand behavior without duplicating
    the data loading and normalization code.
    """

    def __init__(
        self,
        dataset_name,
        _type,  #   'train'  'test'
        data_list: list[tuple[str, int]],
        data_path: str,
        chosen_antenna_idx=None,
        load_to_memory: bool = True,
        num_load_workers: int = 4,
        subcarrier_stride: int = 10,
        subcarrier_num: int | None = None,
        chosen_devices: list | None = None,
        chosen_antennas: list | None = None,
    ):
        assert dataset_name in ["xrf55_official", "widar3"]
        self.dataset_name = dataset_name
        self._type = _type
        self.data_list = data_list
        self.data_len = len(self.data_list)
        self.data_path = data_path
        self.chosen_antenna_idx = chosen_antenna_idx
        self.load_to_memory = load_to_memory
        self.subcarrier_stride = subcarrier_stride
        self.subcarrier_num = subcarrier_num
        self.chosen_subcarriers = self._resolve_subcarriers()
        # 设备/天线选择：None 表示全量
        # test 模式下如果没有显式指定 chosen_devices，则使用默认的设备重排
        if chosen_devices is not None:
            self.chosen_devices = chosen_devices
        else:
            self.chosen_devices = None
        self.chosen_antennas = chosen_antennas
        self.data_shape = self.get_data_shape()
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self._standardized = False

        if self.load_to_memory:
            self.datas, self.labels = self.init_loader(num_workers=num_load_workers)
        else:
            self.datas = None
            self.labels = [label for _, label in self.data_list]

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        if self.load_to_memory:
            assert self.datas is not None
            data = self.datas[index]
            label = self.labels[index]
            sample_index = index
        else:
            sample_index, data, label = self.load_single_data(index)
            if self._standardized:
                assert self.mean is not None and self.std is not None
                data = (data - self.mean.squeeze(0)) / self.std.squeeze(0)

        return {
            "inputs": data,
            "labels": torch.tensor(label, dtype=torch.long),
            "sample_index": sample_index,
        }

    def _resolve_subcarriers(self):
        if self.subcarrier_num is not None:
            return np.linspace(0, 29, self.subcarrier_num, dtype=np.int64).tolist()
        return list(range(0, 30, self.subcarrier_stride))

    def get_data_shape(self):
        n_sub = len(self.chosen_subcarriers)
        n_ant = len(self.chosen_antennas) if self.chosen_antennas is not None else 3
        if self.dataset_name == "widar3":
            n_dev = len(self.chosen_devices) if self.chosen_devices is not None else 6
            return n_dev * n_ant * n_sub, 500
        if self.dataset_name == "xrf55_official":
            n_dev = len(self.chosen_devices) if self.chosen_devices is not None else 3
            return n_dev * n_sub * n_ant, 500
        raise ValueError(f"Unsupported dataset_name: {self.dataset_name}")

    def load_single_data(self, idx: int):
        file_name, label = self.data_list[idx]
        sub = self.chosen_subcarriers

        if self.dataset_name == "widar3":
            csi = torch.load(os.path.join(self.data_path, file_name), weights_only=True)
            # 天线选择
            if self.chosen_antennas is not None:
                csi = csi[:, self.chosen_antennas, :, :]
            # 子载波选择
            csi = csi[:, :, sub, :]
            # 设备选择/重排
            if self.chosen_devices is not None:
                csi = csi[self.chosen_devices, :, :, :]
            csi = csi.reshape(-1, 500).to(torch.float32)

        elif self.dataset_name == "xrf55_official":
            csi = np.load(os.path.join(self.data_path, file_name), mmap_mode="r")
            csi = torch.tensor(csi).to(torch.float32).view(3, 30, 3, 1000)
            # 天线选择（xrf55 维度顺序: device, subcarrier, antenna, time）
            if self.chosen_antennas is not None:
                csi = csi[:, :, self.chosen_antennas, :]
            # 子载波选择 + 时间降采样
            csi = csi[:, sub, :, ::2]
            # 设备选择/重排
            if self.chosen_devices is not None:
                csi = csi[self.chosen_devices, :, :, :]
            csi = csi.reshape(-1, 500).to(torch.float32)

        else:
            raise ValueError(f"Unsupported dataset_name: {self.dataset_name}")

        return idx, csi, label

    def init_loader(self, num_workers=4):
        """Load all samples into RAM."""
        labels: list[int | None] = [None] * len(self.data_list)
        datas = torch.empty(len(self.data_list), *self.data_shape, dtype=torch.float32)

        with tqdm(total=len(self.data_list), desc="load to RAM") as bar:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(self.load_single_data, i) for i in range(len(self.data_list))]
                pending = set(futures)
                while pending:
                    try:
                        done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                        for future in done:
                            idx, csi, label = future.result()
                            datas[idx] = csi
                            labels[idx] = label
                            bar.update(1)
                    except KeyboardInterrupt:
                        print("\n正在取消剩余任务...")
                        for future in pending:
                            future.cancel()
                        raise

        return datas, labels

    def preprocessing(self, mean: torch.Tensor | None = None, std: torch.Tensor | None = None):
        """
        Z-score normalization over sample and sequence dimensions.

        For both memory and on-demand modes, mean/std have shape [1, dim, 1],
        matching torch.mean(datas, dim=[0, 2], keepdim=True).
        """
        if mean is None and std is None:
            if self.load_to_memory:
                assert self.datas is not None
                mean, std = self._compute_stats_from_tensor(self.datas)
            else:
                mean, std = self._compute_stats_from_files()
        elif mean is None or std is None:
            raise ValueError("mean and std must be provided together")

        self.mean = mean
        self.std = std.clamp(min=1e-6)
        self._standardized = True

        print(f"[preprocessing] mean shape: {self.mean.shape}, std shape: {self.std.shape}")
        print(f"[preprocessing] mean range: [{self.mean.min():.4f}, {self.mean.max():.4f}]")
        print(f"[preprocessing] std range:  [{self.std.min():.4f}, {self.std.max():.4f}]")

        if self.load_to_memory:
            assert self.datas is not None
            chunk_size = max(1, min(512, len(self.datas) // 4))
            for start in range(0, len(self.datas), chunk_size):
                end = min(start + chunk_size, len(self.datas))
                self.datas[start:end] = (self.datas[start:end] - self.mean) / self.std

    def _compute_stats_from_tensor(self, datas: torch.Tensor):
        chunk_size = max(1, min(512, len(datas) // 4))
        n_samples = len(datas)
        dim = datas.shape[1]
        seq_len = datas.shape[2]
        count = n_samples * seq_len

        mean_sum = torch.zeros(1, dim, 1, dtype=torch.float64)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            chunk = datas[start:end].to(torch.float64)
            mean_sum += chunk.sum(dim=[0, 2], keepdim=True)
        mean = mean_sum / count

        sq_sum = torch.zeros(1, dim, 1, dtype=torch.float64)
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            chunk = datas[start:end].to(torch.float64)
            diff = chunk - mean
            sq_sum += (diff * diff).sum(dim=[0, 2], keepdim=True)
        std = torch.sqrt(sq_sum / (count - 1))

        return mean.to(datas.dtype), std.to(datas.dtype)

    def _compute_stats_from_files(self):
        dim, seq_len = self.data_shape
        count = len(self.data_list) * seq_len

        mean_sum = torch.zeros(1, dim, 1, dtype=torch.float64)
        for i in tqdm(range(len(self.data_list)), desc="compute mean"):
            _, data, _ = self.load_single_data(i)
            mean_sum += data.to(torch.float64).unsqueeze(0).sum(dim=[0, 2], keepdim=True)
        mean = mean_sum / count

        sq_sum = torch.zeros(1, dim, 1, dtype=torch.float64)
        for i in tqdm(range(len(self.data_list)), desc="compute std"):
            _, data, _ = self.load_single_data(i)
            diff = data.to(torch.float64).unsqueeze(0) - mean
            sq_sum += (diff * diff).sum(dim=[0, 2], keepdim=True)
        std = torch.sqrt(sq_sum / (count - 1))

        return mean.float(), std.float()


class LegacyFixedShapeCollator:
    def __call__(self, samples):
        batch_context_list = []
        batch_group_ids_list = []
        batch_labels_list = []

        for group_id, sample in enumerate(samples):
            csi = sample["inputs"]
            group_ids = torch.full((csi.shape[0],), fill_value=group_id)
            batch_context_list.append(csi)
            batch_group_ids_list.append(group_ids)
            batch_labels_list.append(sample["labels"])

        return {
            "inputs": torch.cat(batch_context_list, dim=0),
            "labels": torch.stack(batch_labels_list).long(),
            "group_ids": torch.cat(batch_group_ids_list, dim=0),
            "timestamps": None,
        }


@UTILS.register_module("dataset")
class dataset(CsiDataset):
    # 纯注册别名: 所有参数透传给 CsiDataset(含 subcarrier_stride 等), 避免新增参数时遗漏
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
