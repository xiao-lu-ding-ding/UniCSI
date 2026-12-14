import zarr
import numpy as np

'''
记录一些信息,
然后统一一些有用的函数,
'''
def get_zarr_info(zarr_path):
    root = zarr.open(zarr_path, mode="r")
    print(f"zarr_path: {zarr_path}")
    print("\nattrs:")
    attrs = {}
    for key, value in root.attrs.items():
        if isinstance(value, dict) or isinstance(value, list) and len(value) > 10:
        # if key == "name_to_idx" or key == 'ts_issues':
            print(f"  {key}: <{len(value)} entries>")
            attrs[key] = f"<{len(value)} entries>"
        else:
            print(f"  {key}: {value}")
            attrs[key] = value

    print("\narrays:")
    arrays = {}
    for key in root.array_keys():
        arr = root[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}, chunks={arr.chunks}")
        arrays[key] = f"shape={arr.shape}, dtype={arr.dtype}, chunks={arr.chunks}"

    dataset_info = {
        'attrs': attrs,
        'arrays': arrays
    }
    return dataset_info


def _build_name_to_idx(file_names, devices):
    """从文件名列表构建 name_to_idx 映射。"""
    dev_set = set(devices)
    base_to_dev_idx = {}
    for i, fname in enumerate(file_names):
        last_dash = fname.rfind("-")
        if last_dash != -1 and fname[last_dash + 1:] in dev_set:
            base_name = fname[:last_dash]
            suffix = fname[last_dash + 1:]
        else:
            base_name = fname
            suffix = ""
        if base_name not in base_to_dev_idx:
            base_to_dev_idx[base_name] = {}
        base_to_dev_idx[base_name][suffix] = i

    return {
        base_name: [dev_map.get(dev, -1) for dev in devices]
        for base_name, dev_map in base_to_dev_idx.items()
    }


def _check_length_consistency(name_to_idx, lengths, devices):
    """检查同一样本不同设备的长度是否一致，报告异常。"""
    print("\n长度一致性检查...")
    anomalies = []
    for base_name, idx_list in name_to_idx.items():
        dev_lengths = {}
        for j, idx in enumerate(idx_list):
            if idx >= 0:
                dev_lengths[devices[j]] = lengths[idx]
        if len(dev_lengths) < 2:
            continue
        lens = list(dev_lengths.values())
        mean_l = np.mean(lens)
        max_diff = max(abs(l - mean_l) for l in lens)
        if max_diff > mean_l * 0.05:
            anomalies.append((base_name, dev_lengths, max_diff))

    if anomalies:
        print(f"  发现 {len(anomalies)} 个异常样本：")
        for base_name, dev_lengths, diff in anomalies[:10]:
            print(f"    {base_name}: {dev_lengths} (差异 {diff:.0f})")
        if len(anomalies) > 10:
            print(f"    ... 还有 {len(anomalies) - 10} 个")
    else:
        print("  所有样本长度一致，无异常。")


def update_name_to_idx(zarr_path, devices):
    """在已有 zarr 文件上更新 name_to_idx 映射（不重写数据）。"""
    root = zarr.open(zarr_path, mode="a")
    file_names = root["file_names"][:]
    offset = np.asarray(root["offset"][:])
    lengths = np.diff(offset).tolist()

    name_to_idx = _build_name_to_idx(file_names, devices)
    root.attrs["name_to_idx"] = name_to_idx
    root.attrs["devices"] = devices

    # _check_length_consistency(name_to_idx, lengths, devices)

    print(f"已更新 {zarr_path} 的 name_to_idx")
    print(f"  样本组数: {len(name_to_idx)}")
