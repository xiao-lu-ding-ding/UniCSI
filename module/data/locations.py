"""Dataset locations and split metadata. Usable without PyTorch or Zarr."""

import json
import os
from pathlib import Path


PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


def _root(variable, directory):
    path = os.environ.get(variable) or os.path.join(PROJECT_ROOT, directory)
    return os.path.abspath(os.path.expanduser(path))


DATA_ROOT = _root("CSI_DATA_ROOT", "data")
default_params = dict(
    machine="local",
    default_output_dir=_root("CSI_OUTPUT_ROOT", "train_record"),
    separate_file_path=_root("CSI_SPLIT_ROOT", "data_separation_files"),
)


DATA_PATH = {
    "widar3": {"local": os.path.join(DATA_ROOT, "widar3/raw_csi_amplitude_unified_length_500")},
    "xrf55": {"local": os.path.join(DATA_ROOT, "xrf55/gesture/WiIDD_250_32")},
    "xrf55_official": {"local": os.path.join(DATA_ROOT, "xrf55/official")},
}


ZARR_DATA_PATH = {
    "widar3_0": {"local": os.path.join(DATA_ROOT, "widar3/type1_int8")},
    "xrf55_0": {"local": os.path.join(DATA_ROOT, "xrf55/xrf55_int8")},
    "wicv_0": {"local": os.path.join(DATA_ROOT, "wicv/wicv_int8")},
    "wimans_0": {"local": os.path.join(DATA_ROOT, "wimans/wimans_int8")},
    "octonet_0": {"local": os.path.join(DATA_ROOT, "octonet/octonet_int16")},
    "xrfv2_0": {"local": os.path.join(DATA_ROOT, "xrfv2/xrfv2_wifi_float32")},
    "exposing_0": {"local": os.path.join(DATA_ROOT, "exposing/exposing_csi_int32")},
    "wigitation_0": {"local": os.path.join(DATA_ROOT, "wigitation/wigitation_amp_f16")},
    "ntufi_har_0": {"local": os.path.join(DATA_ROOT, "ntu-fi/ntufi_har_h2_u32")},
    "csida_0": {"local": os.path.join(DATA_ROOT, "csida/csida_int16")},
    "war_0": {"local": os.path.join(DATA_ROOT, "war/war_f32")},
    "wiar_0": {"local": os.path.join(DATA_ROOT, "wiar/wiar_int8")},
    "wifitad_0": {"local": os.path.join(DATA_ROOT, "wifitad/wifitad_h2_u16")},
    "signfi_0": {"local": os.path.join(DATA_ROOT, "signfi/signfi_0/signfi_dl_int8")},
    "signfi_1": {"local": os.path.join(DATA_ROOT, "signfi/signfi_1/signfi_ul_int8")},
    "signfi_2": {"local": os.path.join(DATA_ROOT, "signfi/signfi_2/signfi150_dl_f32")},
    "mmfi_0": {"local": os.path.join(DATA_ROOT, "mmfi/mmfi_int16")},
}


def get_zarr_data_path(source_key, machine=None):
    """Resolve a raw Zarr path, with an optional per-run absolute-path override.

    ``CSI_ZARR_PATH_OVERRIDES_JSON`` is intended for storage-local hot copies,
    for example::

        CSI_ZARR_PATH_OVERRIDES_JSON='{
          "exposing_0": "/path/to/exposing_csi_int32"
        }'

    The override is deliberately keyed by the canonical raw source key.  It
    changes only where the raw loader reads bytes; split membership, labels,
    and derived-Zarr locations remain unchanged.
    """
    overrides_text = os.environ.get("CSI_ZARR_PATH_OVERRIDES_JSON")
    if overrides_text:
        try:
            overrides = json.loads(overrides_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "CSI_ZARR_PATH_OVERRIDES_JSON must be a JSON object"
            ) from exc
        if not isinstance(overrides, dict):
            raise ValueError("CSI_ZARR_PATH_OVERRIDES_JSON must be a JSON object")
        override = overrides.get(source_key)
        if override is not None:
            if not isinstance(override, str) or not os.path.isabs(override):
                raise ValueError(
                    f"raw Zarr override for {source_key!r} must be an absolute path"
                )
            return override

    machine = machine or default_params["machine"]
    return ZARR_DATA_PATH[source_key][machine]

# 派生 zarr 配置：每个子数据集的预处理参数和命名
# key = "原始key_派生名称"，自动与 ZARR_DATA_PATH 区分
# source_key 指向原始 zarr，用于查找 split 文件和原始路径
DERIVED_ZARR_CONFIG = {
    "widar3_0_amp_f16_sub3_ts200_v1": {
        "source_key": "widar3_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "timestamp",
        "target_frequency": 200,
        "timestamp_unit": "us",
        "time_stride": 1,
    },
    "xrf55_0_amp_f16_sub3_idx2_v1": {
        "source_key": "xrf55_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "index",
        "time_stride": 2,
    },
    "wicv_0_amp_f16_sub3_ts200_v1": {
        "source_key": "wicv_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "timestamp",
        "target_frequency": 200,
        "timestamp_unit": "us",
        "time_stride": 1,
    },
    "wicv_0_amp_f16_sub3_ts200_v2": {
        "source_key": "wicv_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "timestamp",
        "target_frequency": 200,
        "timestamp_unit": "us",
        "time_stride": 1,
    },
    # CSI-ratio 派生: 天线间复数比值 q_k=H_k·conj(H_0)/(|H_0|²+eps), re/im 占天线维 (A'=2*(A-1)=4)。
    # 消公共CFO相位+归一化增益 → 去环境保运动/姿态; 与 amp 同 subcarrier/降采样, 只换 value_mode。
    "widar3_0_ratio_f16_sub3_ts200_v1": {
        "source_key": "widar3_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "timestamp",
        "target_frequency": 200,
        "timestamp_unit": "us",
        "time_stride": 1,
        "value_mode": "ratio",
    },
    "xrf55_0_ratio_f16_sub3_idx2_v1": {
        "source_key": "xrf55_0",
        "subcarrier_num": 3,
        "time_downsample_mode": "index",
        "time_stride": 2,
        "value_mode": "ratio",
    },
    # ── 4 个新数据集的 amp 派生(降采样规则由加载类决定: 原生>200Hz→200, ≤200 用原生) ──
    # wimans: 单人 9 类; label_mode=single。
    "wimans_0_amp_f16_sub3_v1": {
        "source_key": "wimans_0", "subcarrier_num": 3, "label_mode": "single",
    },
    # octonet: segment 单元, 64 类。
    "octonet_0_amp_f16_sub3_v1": {
        "source_key": "octonet_0", "subcarrier_num": 3,
    },
    # xrfv2: 两份 —— recording(预训练, 整条多动作) 和 segment(分类, 30 类切片)。
    # 原始库 attrs.devices=["wifi"] 只描述模态，不是设备轴；派生行实际按
    # receiver→receiver_antenna→subcarrier 排列，即 D=3,A=3。读取时只重解释
    # 设备元数据，不需要重建数值。
    "xrfv2_0_amp_f16_sub3_rec_v1": {
        "source_key": "xrfv2_0", "subcarrier_num": 3, "loader_kwargs": {"unit": "recording"},
        "device_names_override": ["receiver_1", "receiver_2", "receiver_3"],
    },
    "xrfv2_0_amp_f16_sub3_seg_v1": {
        "source_key": "xrfv2_0", "subcarrier_num": 3, "loader_kwargs": {"unit": "segment"},
        "device_names_override": ["receiver_1", "receiver_2", "receiver_3"],
    },
    # exposing: 3机分组 + band_num=4(每带 subcarrier_num=3 → 4带×3=12, 带当天线)。
    # value_dtype=float32: S7(Hall)场景幅值达百万级, 远超 float16 上限 65504, 必须 float32 否则溢出成 inf。
    # (key 名含 f16 是历史沿用, 实际按 value_dtype 存 float32; 模型 per-sample LN 对量程免疫。)
    "exposing_0_amp_f16_sub3band4_v1": {
        "source_key": "exposing_0", "subcarrier_num": 3, "loader_kwargs": {"band_num": 4},
        "value_dtype": "float32",
    },
    # wigitation: 4节点多设备, 仅幅度, 9 类。
    "wigitation_0_amp_f16_sub3_v1": {
        "source_key": "wigitation_0", "subcarrier_num": 3,
    },
    "ntufi_har_0_amp_f16_sub3_v1": {
        "source_key": "ntufi_har_0", "subcarrier_num": 3,
    },
    "csida_0_amp_f16_sub3_v1": {
        "source_key": "csida_0", "subcarrier_num": 3,
    },
    # WAR keeps the historical whole-recording derived view for SSL and adds a
    # separate activity-segment view for classification.
    "war_0_amp_f16_sub3_v1": {
        "source_key": "war_0", "subcarrier_num": 3,
        "loader_kwargs": {"unit": "recording"},
    },
    "war_0_amp_f16_sub3_seg_v1": {
        "source_key": "war_0", "subcarrier_num": 3,
        "loader_kwargs": {"unit": "segment"},
    },
    "wiar_0_amp_f16_sub3_v1": {
        "source_key": "wiar_0", "subcarrier_num": 3,
    },
    # WiFiTAD has an untrimmed recording view for SSL and an annotation-exact
    # segment view for seven-class activity classification.
    "wifitad_0_amp_f16_sub3_v1": {
        "source_key": "wifitad_0", "subcarrier_num": 3,
        "loader_kwargs": {"unit": "recording"},
    },
    "wifitad_0_amp_f16_sub3_seg_v1": {
        "source_key": "wifitad_0", "subcarrier_num": 3,
        "loader_kwargs": {"unit": "segment"},
    },
    "signfi_0_amp_f16_sub3_v1": {
        "source_key": "signfi_0", "subcarrier_num": 3,
    },
    "signfi_1_amp_f16_sub3_v1": {
        "source_key": "signfi_1", "subcarrier_num": 3,
    },
    "signfi_2_amp_f16_sub3_v1": {
        "source_key": "signfi_2", "subcarrier_num": 3,
    },
    "mmfi_0_amp_f16_sub3_v1": {
        "source_key": "mmfi_0", "subcarrier_num": 3,
    },
}


def is_derived_key(dataset_key):
    """判断 key 是否为派生数据集。"""
    return dataset_key in DERIVED_ZARR_CONFIG


def get_source_key(dataset_key):
    """获取派生 key 对应的原始 key。如果是原始 key 则返回自身。"""
    if is_derived_key(dataset_key):
        return DERIVED_ZARR_CONFIG[dataset_key]["source_key"]
    return dataset_key


def get_derived_zarr_path(derived_key, machine=None):
    """获取派生 zarr 的绝对路径。derived_key 必须在 DERIVED_ZARR_CONFIG 中。"""
    machine = machine or default_params["machine"]
    cfg = DERIVED_ZARR_CONFIG[derived_key]
    source_key = cfg["source_key"]
    raw_path = ZARR_DATA_PATH[source_key][machine]
    # 派生目录名 = derived_key 去掉 source_key 前缀
    derived_dir = derived_key[len(source_key) + 1:]  # +1 for the underscore
    return os.path.join(os.path.dirname(raw_path), derived_dir)


def get_derived_zarr_config(derived_key):
    """获取派生 zarr 的构建参数。"""
    return DERIVED_ZARR_CONFIG[derived_key]
