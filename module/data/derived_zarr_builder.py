"""
派生 zarr 数据集构建脚本（重构版）。

**读取全部通过 per-dataset 加载类 `ZarrDataset_xxx`（单一真相源）**：builder 实例化对应
加载类，调 `get_sample(name)` 取原始 real/imag CSI（已含降采样/5维/缺设备NaN/timestamp/tx轴规范），
只在此做 幅度 / CSI-ratio + 拍平 + float16 写盘。这样每子数据集的特性只在加载类里写一次，
派生自动继承，不再手抄、不再写死老三结构。

用法：直接修改 __main__ 中调用运行。
"""

import os
import shutil
import numpy as np
import zarr
import torch
from numcodecs import Blosc
from tqdm import tqdm

from core.register import init_register
from core.registries import build_dataset
from module.datasets_info import (
    default_params, get_derived_zarr_path, get_derived_zarr_config,
    get_source_key, get_zarr_data_path,
)

COMPRESSOR = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)


# ── 值变换（幅度 / 天线间 CSI-ratio），输入=加载类给的原始复数 CSI ────────────────

def _value_transform(csi, value_mode, eps=1e-2, clip=8.0):
    """csi: 加载类 form_sample 的输出 [D, 2, tx, rx, subcarrier, time]（real/imag 在 dim1，
    缺设备/时间padding 处为 NaN）。返回拍平后的 [channels, time] float32。
    - amplitude: 复数模 |H|，通道序 device→tx→rx→subcarrier（老三 tx=1，与旧派生一致）。
    - ratio: 同设备内每天线 k 对参考天线 0 的比值 q_k=H_k·conj(H_0)/(|H_0|²+eps)，
             re/im 占天线维（[r1_re,r1_im,r2_re,r2_im,...]），消公共CFO相位+归一化增益。
    NaN 在两种模式下都自然传播（缺设备/padding 仍为 NaN）。"""
    if value_mode == "amplitude":
        amp = torch.linalg.vector_norm(csi, dim=1)              # [D, tx, rx, sub, T]
        return amp.reshape(-1, amp.shape[-1])                    # [D*tx*rx*sub, T]
    if value_mode == "ratio":
        D, T, S = csi.shape[0], csi.shape[-1], csi.shape[-2]
        x = csi.reshape(D, 2, -1, S, T)                          # [D, 2, A=tx*rx, sub, T]
        re, im = x[:, 0], x[:, 1]                                # 各 [D, A, sub, T]
        r0, i0 = re[:, 0:1], im[:, 0:1]                          # 参考天线 0
        denom = r0 * r0 + i0 * i0 + eps
        rows = []                                               # [r1_re, r1_im, r2_re, r2_im, ...]
        for k in range(1, x.shape[2]):
            q_re = (re[:, k:k+1] * r0 + im[:, k:k+1] * i0) / denom
            q_im = (im[:, k:k+1] * r0 - re[:, k:k+1] * i0) / denom
            rows.append(torch.clamp(q_re, -clip, clip))
            rows.append(torch.clamp(q_im, -clip, clip))
        ratio = torch.cat(rows, dim=1)                           # [D, 2*(A-1), sub, T]
        return ratio.reshape(-1, T)
    raise ValueError(f"unknown value_mode: {value_mode}")


# ── 派生 zarr 写入（经加载类读取） ──────────────────────────────────────────────

def build_derived_zarr(source_key, output_path, subcarrier_num=None, overwrite=False,
                       value_mode="amplitude", label_mode=None, loader_kwargs=None,
                       value_dtype="float16"):
    """从原始 zarr 构建派生 zarr——读取全部走 per-dataset 加载类。

    Args:
        source_key: 原始 zarr 的 key（ZARR_DATA_PATH / DATASET 注册名，如 'widar3_0'/'wimans_0'）。
        output_path: 派生 zarr 输出路径。
        subcarrier_num: 存储的子载波数量（传给加载类）。None=全量存储。
        value_mode: "amplitude" | "ratio"。
        label_mode: 传给加载类（如 wimans 的 'single'/'count'/'multi'）；None=用加载类默认。
        value_dtype: 幅值存储精度 "float16"(默认,省空间) | "float32"。**幅值可能超 float16 上限
            65504 的数据集(如 exposing 的 S7 场景幅值达百万级)必须用 float32, 否则溢出成 inf**;
            用 float16 时若检测到超限会直接报错(不再静默溢出)。
    注：降采样(index/timestamp、频率、步长)全部由加载类自身决定，不再从外部传入。
    """
    if os.path.exists(output_path):
        if overwrite:
            shutil.rmtree(output_path)
        else:
            print(f"派生 zarr 已存在，跳过: {output_path}")
            return

    init_register()  # 确保 DATASET 注册表已填充（加载类可被 build_dataset 找到）
    machine = default_params["machine"]
    raw_path = get_zarr_data_path(source_key, machine)
    raw_root = zarr.open(raw_path, mode="r")

    # 加载类 = 唯一读取入口。**先建它**(可能覆写 name_to_idx, 如 exposing 分组/xrfv2 segment),
    # 用它的 name_to_idx 作样本名(否则取原始 attrs 会错)。label_offset=0 → get_sample 返回“原始”每数据集
    # 标签(1基/0基不含全局偏移), offset 由派生 loader 加载时施加 → 与旧派生逐位一致。
    ld_cfg = dict(name=source_key, data_list=[], subcarrier_num=subcarrier_num, label_offset=0)
    if label_mode is not None:
        ld_cfg["label_mode"] = label_mode
    if loader_kwargs:
        ld_cfg.update(loader_kwargs)          # 透传 unit(xrfv2)/band_num(exposing) 等加载类专属参数
    loader = build_dataset(ld_cfg)
    all_names = list(loader.name_to_idx.keys())

    devices = list(raw_root.attrs.get("devices", ["dev0"]))       # 单设备(如wimans)无 devices attr → 占位1个
    n_sub = int(loader.csi.shape[-2])                             # 子载波恒为倒数第二维(loader.csi 已按 csi_array_name 解析, 兼容 frames)
    stored_sub = getattr(loader, "chosen_subcarriers", None)
    chosen_subcarriers = list(stored_sub) if stored_sub is not None else list(range(n_sub))

    print(f"原始 zarr: {raw_path}")
    print(f"样本数: {len(all_names)}, 设备: {devices}, value_mode: {value_mode}, label_mode: {label_mode}")
    print(f"子载波: {chosen_subcarriers}")

    # 第一遍：逐样本经加载类取值
    sample_names, all_csi, all_ts, all_labels, all_ch_counts, all_t_lens = [], [], [], [], [], []
    skipped = 0
    for name in tqdm(all_names, desc="派生(经加载类)"):
        try:
            s = loader.get_sample(name)
        except ValueError:
            skipped += 1
            continue  # 全缺设备样本（加载类 form_sample 抛 ValueError）
        val = _value_transform(s["csi"], value_mode)                              # float32 [C, T]
        if value_dtype == "float16":                                              # 加固: float16 溢出即报错, 不再静默产 inf
            fin = val[torch.isfinite(val)]
            if fin.numel() and float(fin.abs().max()) > 65504.0:
                raise ValueError(
                    f"[derived] {source_key} 样本 {name} 幅值 max={float(fin.abs().max()):.0f} 超 float16 上限 65504 "
                    f"→ 会溢出为 inf。请在该派生配置里设 value_dtype='float32' 后重建。")
        flat = val.to(getattr(torch, value_dtype)).numpy()                        # [C, T]
        ts = np.asarray(s["timestamp"], dtype=np.float32)
        sample_names.append(name)
        all_csi.append(flat)
        all_ts.append(ts)
        all_labels.append(int(s["label"]))
        all_ch_counts.append(flat.shape[0])
        all_t_lens.append(flat.shape[1])

    num_samples = len(sample_names)
    print(f"跳过全缺设备: {skipped} | 有效样本: {num_samples}")

    amp_offsets = np.zeros(num_samples + 1, dtype=np.int64)
    ts_offsets = np.zeros(num_samples + 1, dtype=np.int64)
    for i in range(num_samples):
        amp_offsets[i + 1] = amp_offsets[i] + all_ch_counts[i] * all_t_lens[i]
        ts_offsets[i + 1] = ts_offsets[i] + all_t_lens[i]
    total_amp = int(amp_offsets[-1]); total_ts = int(ts_offsets[-1])
    _itembytes = 2 if value_dtype == "float16" else 4
    print(f"总 amplitude: {total_amp:,} ({total_amp * _itembytes / 1e9:.2f} GB {value_dtype}) | 总 timestamp: {total_ts:,}")

    out = zarr.open_group(output_path, mode="w")
    amp_chunk = min(total_amp, 1_048_576) or 1
    ts_chunk = min(total_ts, 65_536) or 1
    meta_chunk = min(num_samples, 16_384) or 1

    amp_ds = out.zeros("amplitude", shape=(total_amp,), dtype=value_dtype, chunks=(amp_chunk,), compressor=COMPRESSOR)
    ts_ds = out.zeros("timestamp", shape=(total_ts,), dtype="float32", chunks=(ts_chunk,), compressor=COMPRESSOR)
    out.create_dataset("amplitude_offset", data=amp_offsets, chunks=(meta_chunk,))
    out.create_dataset("timestamp_offset", data=ts_offsets, chunks=(meta_chunk,))
    out.create_dataset("channel_count", data=np.array(all_ch_counts, dtype=np.int32), chunks=(meta_chunk,))
    out.create_dataset("time_len", data=np.array(all_t_lens, dtype=np.int32), chunks=(meta_chunk,))
    out.create_dataset("label", data=np.array(all_labels, dtype=np.int64), chunks=(meta_chunk,))
    out.create_dataset("sample_names", data=np.array(sample_names, dtype=str), chunks=(min(num_samples, 4096) or 1,))

    print("写入数据...")
    for i in tqdm(range(num_samples), desc="写入"):
        amp_ds[amp_offsets[i]:amp_offsets[i + 1]] = all_csi[i].flatten()
        ts_ds[ts_offsets[i]:ts_offsets[i + 1]] = all_ts[i].flatten()

    out.attrs["schema_version"] = 1
    out.attrs["source_zarr_path"] = raw_path
    out.attrs["source_key"] = source_key
    out.attrs["devices"] = devices
    out.attrs["storage_dtype"] = value_dtype
    out.attrs["value_semantics"] = "ratio_reim" if value_mode == "ratio" else "amplitude"
    out.attrs["channel_order"] = "device,antenna(tx*rx),subcarrier (row-major, devices stacked)"
    out.attrs["subcarrier_indices"] = chosen_subcarriers
    out.attrs["nan_padding"] = True
    out.attrs["left_pad_time"] = True
    out.attrs["num_samples"] = num_samples
    out.attrs["loader_kwargs"] = dict(loader_kwargs or {})
    out.attrs["sample_unit"] = (loader_kwargs or {}).get("unit", "sample")
    if label_mode is not None:
        out.attrs["label_mode"] = label_mode

    print(f"完成: {output_path}  样本数: {num_samples}")


# ── 数据集专用构建函数 ──────────────────────────────────────────────

def build_derived_for_dataset(derived_key, machine=None, overwrite=False):
    """根据 datasets_info.py 中的 DERIVED_ZARR_CONFIG 构建派生 zarr。"""
    source_key = get_source_key(derived_key)
    out = get_derived_zarr_path(derived_key, machine)
    cfg = get_derived_zarr_config(derived_key)
    build_derived_zarr(
        source_key, out,
        subcarrier_num=cfg["subcarrier_num"],
        overwrite=overwrite,
        value_mode=cfg.get("value_mode", "amplitude"),
        label_mode=cfg.get("label_mode"),
        loader_kwargs=cfg.get("loader_kwargs"),
        value_dtype=cfg.get("value_dtype", "float16"),
    )


def build_widar3_ratio(machine=None, overwrite=False):
    build_derived_for_dataset("widar3_0_ratio_f16_sub3_ts200_v1", machine, overwrite)


def build_xrf55_ratio(machine=None, overwrite=False):
    build_derived_for_dataset("xrf55_0_ratio_f16_sub3_idx2_v1", machine, overwrite)


def build_widar3_derived(machine=None, overwrite=False):
    build_derived_for_dataset("widar3_0_amp_f16_sub3_ts200_v1", machine, overwrite)


def build_xrf55_derived(machine=None, overwrite=False):
    build_derived_for_dataset("xrf55_0_amp_f16_sub3_idx2_v1", machine, overwrite)


def build_wicv_derived(machine=None, overwrite=False):
    build_derived_for_dataset("wicv_0_amp_f16_sub3_ts200_v1", machine, overwrite)


if __name__ == "__main__":
    # build_widar3_derived(overwrite=False)
    # build_xrf55_derived(overwrite=False)
    build_wicv_derived(overwrite=False)
