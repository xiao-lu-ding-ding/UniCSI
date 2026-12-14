from enum import Enum
from dataclasses import dataclass, field
import os
from module.data.locations import (
    DATA_PATH, DATA_ROOT, DERIVED_ZARR_CONFIG, PROJECT_ROOT, ZARR_DATA_PATH,
    default_params, get_derived_zarr_config, get_derived_zarr_path,
    get_source_key, get_zarr_data_path, is_derived_key,
)
from module.normalization.initial_norm import (
    INITIAL_NORM_GLOBAL,
    INITIAL_NORM_CHRONOS_IN,
    INITIAL_NORM_LN,
    INITIAL_NORM_IDENTITY,
    VALID_INITIAL_NORMS,
    resolve_initial_norm,
    normalize_runtime_config,
    normalize_model_config,
)
'''
定义一些通用的变量，无关乎版本的
'''
class TaskName(str, Enum):
    PRETRAIN = 'pretrain'
    CLASSIFICATION = 'classification'
    DUAL_TASK = 'dual_task'
    FINETUNE = 'finetune'
    FEATURE_EXTRACTION = 'feature_extraction'


class DatasetName(str, Enum):
    widar3 = 'widar3'
    xrf55 = 'xrf55'
    xrf55_official = 'xrf55_official'


DATASETS_INFO = {
    "widar3": dict(
        sample_raw_shape=[6, 3, 30, 500],
        total_sample_num = 12750,
        nclasses=6,
        seq_len=500,
        multivariate_num=54,
        total_antenna_num=6,
        antennas=[0, 1, 2, 3, 4, 5],
    ),
    "xrf55": dict(
        nclasses=8,
        seq_len=250,
        multivariate_num=32,
        total_antenna_num=3,
        antennas=[0, 1, 2],
    ),
    "xrf55_official": dict(
        sample_raw_shape=[270, 1000],
        total_sample_num = 22000,
        nclasses=55,
        seq_len=500,
        multivariate_num=27,
        total_antenna_num=3,
        antennas=[0],
    ),
}


def cfg_or_env(kwargs, key, env, default=None, cast=str):
    """模型 config 旋钮取值优先级: runtime config 键 (kwargs, 由 Pipeline 透传) > 环境变量 > 默认。
    这样 csi_exp/stage/layer_num... 既能写在 config(OVERRIDES) 里, 也能用 `CSI_X=.. python train.py` 临时覆盖。"""
    val = kwargs.get(key)
    if val is None:
        val = os.environ.get(env, default)
    return cast(val) if val is not None else default


@dataclass
class BaseConfig():
    '''
    用来规范给main调用的配置
    main中调用这个构建配置，传给pipeline
    通过这个传入初始的参数
    相当于是打一个样板，创建时自定义
    只用于存储数据
    '''
    task_name: TaskName = field(default=TaskName.PRETRAIN, metadata={"description": "task name"})
    dataset_name: DatasetName = field(default=DatasetName.widar3)  # DatasetName.widar3

    batch_size: int = 1

    # loader的一些参数
    train_or_test: str = field(default='train')  # 'train'
    num_workers: int = 4
    shuffle = True
    data_path = None
    remove_or_fill_last_batch=0
    shuffle=False
    world_size=1
    chosen_antenna_set=None
    standlization=True
    # 没法这样构建
