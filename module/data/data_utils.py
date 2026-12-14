"""
数据配置（通用）

支持多个数据集的配置，通过 dataset 参数切换
"""

import json
import os
from core.registries import build_utils, build_dataset
from module.datasets_info import (
    DATA_PATH,
    default_params,
    get_zarr_data_path,
    is_derived_key,
    get_source_key,
)
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V2,
    normalize_subcarrier_token_version,
)
# ============================================================
# 数据路径配置（通过 CSI_DATA_ROOT 指定）
# ============================================================

'''
将基础的构建与加载函数都  统一放在一起，对应上，
因为怎么构建，就应该怎么加载，改动啥的都应该是对应的
应该就是一个文件夹对应一种训练方式，直接跑完整的，如果有需要局部的，再创一个呗，
反正一个文件夹里面就包括了《训练集，验证集，测试集》三个文件，直接读取就行了
最多可能测试集没有。
工具类就这么写
'''
class BaseDataUtils:
    '''
    用于加载控制训练文件流程，
    有多少加多少，
    如果有需求，那应该直接创建新的训练文件，而不是在原来的基础扣扣嗖嗖
    这样方便维护
    '''
    def __init__(self, seprated_file_path):
        self.seprated_file_path = seprated_file_path
        self.dataset_info = self.get_dataset_info()

    def get_dataset_info(self):
        '''
        还得兼容下老版本。。。 老版本是txt，新版本是json
        老版本也就只能读个max_turn和validition_or_kfold
        '''
        if os.path.exists(os.path.join(self.seprated_file_path, "0_training_info.txt")):
            with open(os.path.join(self.seprated_file_path, "0_training_info.txt"), 'r', encoding='utf-8') as f:
                dataset_info = dict()
                for line in f:
                    if "max_turn" in line:
                        dataset_info['max_turn'] = int(line.split(":")[1].strip())
                    elif "validition_or_kfold" in line:
                        dataset_info['validition_or_kfold'] = bool(line.split(":")[1].strip())
        else:
            dataset_info = json.load(open(os.path.join(self.seprated_file_path, "0_training_info.json"), 'r', encoding='utf-8'))
        return dataset_info

    # train 和 val 是一体的
    def get_train_lists_v1(self):
        results = []
        for i in range(self.dataset_info['max_turn']):
            train_list = read_list_from_file(os.path.join(self.seprated_file_path, "train_{}.txt".format(i)))
            val_list = read_list_from_file(os.path.join(self.seprated_file_path, "val_{}.txt".format(i)))
            results.append((train_list, val_list))
        return results

    def get_val_list_v1(self, idx=0):
        path = os.path.join(self.seprated_file_path, "val_{}.txt".format(idx))
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cannot find val split: {path}")
        return read_list_from_file(path)

    def get_test_list_v1(self, idx=0):
        candidates = [
            os.path.join(self.seprated_file_path, "test_{}.txt".format(idx)),
            os.path.join(self.seprated_file_path, "test.txt"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return read_list_from_file(path)
        raise FileNotFoundError(
            f"Cannot find v1 test split. Expected one of: {', '.join(candidates)}"
        )


def _parse_list_item(item):
    if len(item) == 1:
        return item[0]
    if len(item) == 2:
        try:
            return item[0], int(item[1])
        except ValueError:
            return item[0], item[1]
    if len(item) == 3:
        return item[0], item[1], int(item[2])
    raise ValueError(f"Unsupported split line with {len(item)} columns: {item}")


# 将文本转变为list
def read_list_from_file(file_path):  # 加载
    result_list = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = [part.strip() for part in line.split(',')]
            result_list.append(_parse_list_item(item))
    return result_list


def load_training_info(full_path):
    '''
    改名为 training_info
    '''
    with open(os.path.join(full_path, "0_training_info.json"), 'r', encoding='utf-8') as file:
        return json.load(file)


def infer_one_based_num_classes(labels):
    """Infer a class count from numeric or numeric-string 1-based labels."""
    import numpy as np

    numeric_labels = np.asarray(labels).reshape(-1).astype(np.int64)
    unique_labels = np.unique(numeric_labels)
    if (
        unique_labels.size == 0
        or unique_labels[0] != 1
        or not np.array_equal(
            unique_labels,
            np.arange(1, unique_labels[-1] + 1),
        )
    ):
        raise ValueError(
            "raw zarr labels must be consecutive 1-based integers; "
            f"got range={unique_labels[:10].tolist()}..."
        )
    return int(unique_labels[-1])


'''
将数据集格式分开来， 配合dataset去使用
将读取list等操作放在这里
直接返回dataset
'''
class DatasetUtils():
    '''
    v1: 单数据集，按 DATA_PATH 找路径，按 max_turn 循环 train/val
        separate file 只有路径名称
    v2: 多数据集 zarr，路径来自 dataset_info['datasets']，无 data_path
        seperate file 为tuple，(路径：[子数据集])
    '''
    def __init__(self, separate_file):
        if isinstance(separate_file, tuple) or isinstance(separate_file, list):
            self.chosen_sub_datasets = separate_file[1]  # v2
            separate_file = separate_file[0]
        else:
            self.chosen_sub_datasets = 'all'
        full_path = os.path.join(default_params['separate_file_path'], separate_file)
        assert os.path.exists(full_path)
        self.full_path = full_path
        self.training_info = load_training_info(full_path)
        self.version = self.training_info.get('version', 1)

    def get_dataset(
        self,
        _type: str = 'train',  # train, val, test
        idx: int = 0,
        standlization: bool = True,
        load_to_memory: bool = False,
        **kwargs
    ):
        if _type not in ('train', 'val', 'test'):
            raise ValueError(f"get_dataset _type must be 'train', 'val', or 'test', got {_type!r}")
        if self.version == 2:
            return self._get_dataset_v2(_type, **kwargs)
        return self._get_dataset_v1(_type, idx, standlization, load_to_memory, **kwargs)

    def _get_dataset_v1(self, _type, idx, standlization, load_to_memory, **kwargs):
        self.base_data_utils = BaseDataUtils(self.full_path)
        self.machine = default_params['machine']
        self.dataset_name = self.training_info['dataset_name']
        self.dataset_loader = self.training_info.get('dataset_loader', 'dataset')
        self.data_path = DATA_PATH.get(self.dataset_name, {}).get(self.machine)
        dataset_config = dict(
            name=self.dataset_loader,
            _type='train',
            dataset_name=self.dataset_name,
            data_path=self.data_path,
            chosen_antenna_idx=None,
            load_to_memory=load_to_memory,
        )
        dataset_config.update(kwargs)

        if _type == 'train':
            self.data_list = self.base_data_utils.get_train_lists_v1()
            train_list, _ = self.data_list[idx]
            dataset_config['data_list'] = train_list
            print(f"initial order {idx} train dataset")
            dataset = build_utils(dataset_config)
            if standlization:
                print('global_standlization ~~~~~~~~~~~ train')
                dataset.preprocessing()
            return dataset

        if _type == 'val':
            self.data_list = self.base_data_utils.get_train_lists_v1()
            _, val_list = self.data_list[idx]
            dataset_config['data_list'] = val_list
            dataset_config['_type'] = 'train'  # val 保持与训练相同的设备顺序
            print(f"initial order {idx} val dataset")
            dataset = build_utils(dataset_config)
            if standlization:
                raise ValueError("global_standlization for val-only dataset requires fitted train stats; use Pipeline.evaluate_test() after training.")
            return dataset

        # test
        test_list = self.base_data_utils.get_test_list_v1(idx)
        dataset_config['data_list'] = test_list
        dataset_config['_type'] = 'test'  # test 使用设备重排，用于鲁棒性测试
        print(f"initial order {idx} test dataset")
        dataset = build_utils(dataset_config)
        if standlization:
            raise ValueError("global_standlization for v1 test-only dataset requires fitted train stats.")
        return dataset

    def _get_dataset_v2(self, _type, **kwargs):
        '''
          根据dataset_info中提供的信息,去进行数据集的加载
          自动根据 key 名判断使用原始 loader 还是派生 loader
          每次只返回 _type 对应的单个数据集
        '''

        subcarrier_num = kwargs.get('subcarrier_num', None)
        subcarrier_token_version = normalize_subcarrier_token_version(
            kwargs.get("subcarrier_token_version")
        )
        subcarrier_sampling_mode = kwargs.get("subcarrier_sampling_mode")
        subcarrier_seed = int(kwargs.get("subcarrier_seed", 42))
        classification_layout = kwargs.get("classification_layout") or {}
        if not isinstance(classification_layout, dict):
            raise ValueError(
                "classification_layout must be a dict keyed by the selected raw/derived dataset key"
            )
        chosen_devices_by_dataset = kwargs.get("chosen_devices_by_dataset") or {}
        if not isinstance(chosen_devices_by_dataset, dict):
            raise ValueError(
                "chosen_devices_by_dataset must be keyed by the selected "
                "raw or derived dataset key"
            )

        training_info = load_training_info(self.full_path)
        zarr_datasets = training_info.get('datasets_info')

        if self.chosen_sub_datasets == 'all':
            self.chosen_sub_datasets = list(zarr_datasets.keys())

        raw_keys = []
        derived_keys = []
        for key in self.chosen_sub_datasets:
            if is_derived_key(key):
                derived_keys.append(key)
            else:
                raw_keys.append(key)
                assert key in zarr_datasets.keys(), f"原始子数据集 {key} 不在 training_info 中"
        unknown_layout_keys = set(classification_layout) - set(self.chosen_sub_datasets)
        if unknown_layout_keys:
            raise ValueError(
                "classification_layout contains unselected dataset key(s): "
                f"{sorted(unknown_layout_keys)}"
            )
        unknown_device_keys = set(chosen_devices_by_dataset) - set(self.chosen_sub_datasets)
        if unknown_device_keys:
            raise ValueError(
                "chosen_devices_by_dataset contains unselected dataset key(s): "
                f"{sorted(unknown_device_keys)}"
            )
        if raw_keys and derived_keys:
            raise ValueError(
                "one v2 dataset cannot mix raw and derived keys in the same loader; "
                f"raw={raw_keys}, derived={derived_keys}"
            )
        if derived_keys and subcarrier_token_version == SUBCARRIER_TOKEN_V2:
            raise ValueError(
                "v2_stratified_frequency must read native candidates from raw Zarr; "
                "the existing derived stores contain a fixed subcarrier subset. "
                f"Use raw source keys instead of {derived_keys}."
            )
        if kwargs.get("chosen_devices") is not None and chosen_devices_by_dataset:
            raise ValueError(
                "pass either global chosen_devices or chosen_devices_by_dataset, not both"
            )

        def form(dataset_key, label_offset, split_key=None):
            source_key = get_source_key(dataset_key)
            split_key = str(split_key or source_key)
            if os.path.basename(split_key) != split_key:
                raise ValueError(
                    f"split_key must be a plain file-key, got {split_key!r}"
                )
            split_path = os.path.join(
                self.full_path, f"{_type}_{split_key}.txt"
            )
            if not os.path.exists(split_path) and split_key != source_key:
                # Historical classification_v1/v2 directories predate named
                # recording/segment views and store the classification list
                # under the plain source key.  Keep them readable while the
                # unified split uses explicit non-colliding view names.
                legacy_path = os.path.join(
                    self.full_path, f"{_type}_{source_key}.txt"
                )
                if os.path.exists(legacy_path):
                    split_path = legacy_path
            return dict(
                data_list=read_list_from_file(split_path),
                label_offset=label_offset
            )

        def _real_num_classes(key, source_key, expected_classes=None):
            # 真实类数 = derived/raw zarp 的 label 实际 max (raw 1-based 连续 → max = 类数)。
            # 不信 training_info 的 lablels: 613_zarr_v2 里 lablels=6/12/8 与实际 9/55/10 不符,
            # 旧版用错的声明值堆叠 label_offset → 跨数据集 global label 重叠 (统一头 label 体系坏)。
            import zarr as _zarr, numpy as _np
            from module.datasets_info import get_derived_zarr_path
            machine = default_params["machine"]
            try:
                path = (
                    get_derived_zarr_path(key, machine)
                    if is_derived_key(key)
                    else get_zarr_data_path(source_key, machine)
                )
                labels = _np.asarray(
                    _zarr.open(path, mode="r")["label"][:]
                ).reshape(-1)
                # Some source-faithful raw stores (notably XRF55/WiCV)
                # preserve numeric labels as object strings.  NumPy's max on
                # an object/string array is lexicographic ("9" > "55"), which
                # silently turns 55/10 classes into 9.  Canonical raw labels
                # are 1-based consecutive integers, so normalize explicitly
                # before deriving the class count.
                return infer_one_based_num_classes(labels)
            except Exception as e:
                attrs = zarr_datasets[source_key].get("attrs", {})
                for attr_name in ("lablels", "labels", "activity_classes"):
                    values = attrs.get(attr_name)
                    if values is not None:
                        fb = len(values)
                        print(
                            f"[build_split_configs] 读 {key} 实际类数失败({e}); "
                            f"回退 training_info {attr_name}={fb}",
                            flush=True,
                        )
                        return fb
                if expected_classes is not None:
                    print(
                        f"[build_split_configs] {key} 使用动态标签 loader，"
                        f"采用 classification contract 类数={expected_classes} "
                        f"(通用 label 元数据不可用: {e})",
                        flush=True,
                    )
                    return int(expected_classes)
                raise ValueError(
                    f"cannot infer class count for {key!r}: {e}"
                ) from e

        def build_split_configs(keys):
            configs = {}
            label_offset = -1
            label_space_state = {}
            for key in keys:
                source_key = get_source_key(key)
                layout = classification_layout.get(key, {})
                expected_source = layout.get("source_key")
                if expected_source is not None and expected_source != source_key:
                    raise ValueError(
                        f"classification_layout[{key!r}] expects source {expected_source!r}, "
                        f"but registry resolves it to {source_key!r}"
                    )
                expected_classes = layout.get("num_classes")
                num_classes = _real_num_classes(
                    key, source_key, expected_classes=expected_classes
                )
                if expected_classes is not None and int(expected_classes) != num_classes:
                    raise ValueError(
                        f"classification task expects {expected_classes} classes for {key!r}, "
                        f"but the zarr label range contains {num_classes}"
                    )

                # Historical behavior remains the default: every physical key gets
                # a disjoint global label interval.  A canonical classification
                # task may explicitly assign several stores to one label_space
                # (currently SignFi DL+UL), in which case they reuse the same
                # offset and therefore the same local class ids.
                label_space = str(layout.get("label_space", f"dataset:{key}"))
                if label_space in label_space_state:
                    shared_offset, shared_classes = label_space_state[label_space]
                    if shared_classes != num_classes:
                        raise ValueError(
                            f"shared label_space {label_space!r} has inconsistent class counts: "
                            f"{shared_classes} vs {num_classes} ({key!r})"
                        )
                    current_offset = shared_offset
                else:
                    current_offset = label_offset
                    label_space_state[label_space] = (current_offset, num_classes)
                    label_offset += num_classes

                cfg = form(key, current_offset, layout.get("split_key"))
                cfg['num_classes'] = num_classes      # 供下游探针建头 / 算 全局->条目内local label 映射
                cfg['source_key'] = source_key
                cfg['split_key'] = str(layout.get("split_key", source_key))
                cfg['label_space'] = label_space
                cfg['loader_kwargs'] = dict(layout.get("loader_kwargs") or {})
                configs[key] = cfg
            return configs

        def build_one(loader_name, cfg):
            build_cfg = dict(
                name=loader_name,
                _type=_type,
                sub_datasets=cfg,
                subcarrier_num=subcarrier_num,
                subcarrier_token_version=subcarrier_token_version,
                subcarrier_sampling_mode=subcarrier_sampling_mode,
                subcarrier_seed=subcarrier_seed,
                chosen_devices=kwargs.get('chosen_devices', None),
                chosen_devices_by_dataset=chosen_devices_by_dataset,
                chosen_antennas=kwargs.get('chosen_antennas', None),
                # 长序列 load-time 切分: 样本 >max_clip_time 时间点则沿时间轴均分成多个等长 clip
                # (默认 3000 点 = 15s@200Hz, 避免 exposing/wigitation 长序列 OOM)。下游 eval 若需整条可传 None。
                max_clip_time=kwargs.get('max_clip_time', 3000),
            )
            print(f"initial {_type} dataset ({loader_name})")
            return build_dataset(build_cfg)

        if raw_keys:
            configs = build_split_configs(raw_keys)
            return build_one('multi_zarr_dataset', configs)
        if derived_keys:
            configs = build_split_configs(derived_keys)
            return build_one('multi_derived_zarr_dataset', configs)
        raise ValueError(f"No datasets found for _type={_type!r}")
