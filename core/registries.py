"""
注册器定义模块
包含所有预定义的注册器实例和对应的build函数
"""
from typing import Optional, Dict
from .register import register, build_module

# 全局注册器映射，用于根据名称查找注册器
# 注意：这个映射必须在registries.py中定义，以避免循环导入
_REGISTER_MAP: Dict[str, register] = {}


# 模型，暂时用model
MODEL = register("model")
_REGISTER_MAP["model"] = MODEL
def build_model(cfg, base_register: Optional[register] = None):
    return build_module(cfg, MODEL, base_register)


# 预处理注册器
PREPROCESSING = register("preprocessing")
_REGISTER_MAP["preprocessing"] = PREPROCESSING
def build_preprocessing(cfg, base_register: Optional[register] = None):
    return build_module(cfg, PREPROCESSING, base_register)


TRAIN = register("train")
_REGISTER_MAP["train"] = TRAIN
def build_train(cfg: dict, base_register: Optional[register] = None):
    return build_module(cfg, TRAIN, base_register)

# 训练注册器
TRAINER = register("trainer")
_REGISTER_MAP["trainer"] = TRAINER
def build_trainer(cfg: dict, base_register: Optional[register] = None):
    return build_module(cfg, TRAINER, base_register)

# 配置注册器
CONFIG = register("config")
_REGISTER_MAP["config"] = CONFIG
def build_config(cfg, base_register: Optional[register] = None):
    return build_module(cfg, CONFIG, base_register)


# 配置工具类
UTILS = register("utils")
_REGISTER_MAP["utils"] = UTILS
def build_utils(cfg, base_register: Optional[register] = None):
    return build_module(cfg, UTILS, base_register)

# 配置数据集类
DATASET = register('dataset')
_REGISTER_MAP['dataset'] = DATASET
def build_dataset(cfg, base_register: Optional[register] = None):
    return build_module(cfg, DATASET, base_register)
