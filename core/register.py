import importlib
import os
from typing import Any, Callable, Dict, Optional, Type, Union
import inspect

'''
想了下，自己写一个带注解的注册器，用于注册各种函数，类，变量等等
类装饰+元类
# 我想了下，好像其实就是把创建类的代码copy过去而已,没什么特殊的
###
加载module下的模块

继承功能说明：
支持在配置中通过 'base' 键来动态指定父类，实现继承关系的动态加载。
base的格式可以是：
1. 字符串：类名（从同一个注册器查找）或 "register:class_name" 格式
2. 字典：{"register": "register_name", "name": "class_name"}

示例：
    # 方式1：从同一个注册器查找父类
    cfg = {
        "name": "ChildClass",
        "base": "BaseClass",
        "param1": "value1"
    }

    # 方式2：从其他注册器查找父类（使用冒号分隔）
    cfg = {
        "name": "ChildClass",
        "base": "base:BaseClass",  # 从base注册器查找BaseClass
        "param1": "value1"
    }

    # 方式3：使用字典格式
    cfg = {
        "name": "ChildClass",
        "base": {"register": "base", "name": "BaseClass"},
        "param1": "value1"
    }
'''

class register:
    """A registry to map strings to classes or functions.

    Args:
        module_name: The name of this registry
    """
    def __init__(self, module_name: str):
        self.module_name = module_name
        self.module_dict: Dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.module_dict)

    def __contains__(self, key: str) -> bool:
        return key in self.module_dict

    def get(self, key: str) -> Optional[Any]:
        """Get a registered module by name."""
        return self.module_dict.get(key, None)

    def list_modules(self) -> list:
        """List all registered module names."""
        return list(self.module_dict.keys())

    def _register_module(self, module_cls: Any, module_name: Optional[str] = None) -> None:
        """Internal method to register a module."""
        if module_name is None:
            module_name = module_cls.__name__

        if module_name in self.module_dict:
            raise ValueError(
                f"Module {module_name} is already registered in {self.module_name}. "
                f"Current: {self.module_dict[module_name]}, New: {module_cls}"
            )

        self.module_dict[module_name] = module_cls

    def register_module(self, module_name: Optional[str] = None) -> Callable:
        """Register a class."""

        def _register(cls: Any) -> Any:
            self._register_module(cls, module_name)
            return cls
        return _register

    def register_function(self, function_name: Optional[str] = None) -> Callable:
        """Register a function."""

        def _register(func: Callable) -> Callable:
            self._register_module(func, function_name)
            return func
        return _register

    def unregister(self, name: str) -> None:
        """Unregister a module by name."""
        if name in self.module_dict:
            del self.module_dict[name]

def _get_register_by_name(register_name: str) -> Optional[register]:
    """根据名称获取注册器实例。
    Args:
        register_name: 注册器名称（如 "base", "classification" 等）
    Returns:
        注册器实例，如果未找到则返回None
    """
    # 延迟导入以避免循环导入
    from .registries import _REGISTER_MAP
    return _REGISTER_MAP.get(register_name.lower(), None)

def build_module(cfg, register_instance: register, base_register: Optional[register] = None) -> Any:
    """Build a module from config dict.

    Args:
        cfg: Config dict must contain 'name' key, optionally 'base' key for inheritance.
             base可以是字符串（类名）或字典{"register": "register_name", "name": "class_name"}，
             或 "register:class_name" 格式的字符串
        register_instance: Register instance to get module from

    Returns:
        Instantiated module
    """
    is_function = False
    if not isinstance(cfg, dict): # 判断是否是字典
        if isinstance(cfg, str): # 判断是否是字符串，返回函数用这个
            is_function = True
            cfg = dict(name=cfg)
        else:
            raise TypeError(f"Config must be a dict, got {type(cfg)}")

    # 复制配置以避免修改原始配置
    cfg = cfg.copy()

    if "name" not in cfg:
        raise KeyError("Config must contain 'name' key")

    # 保存base配置，稍后处理
    base_cfg = cfg.pop("base", None)
    base_register_name = None
    if isinstance(base_cfg, dict):
        # 如果base是字典，可能包含register和name
        base_register_name = base_cfg.get("register", None)
        base_cfg = base_cfg.get("name", None)
    elif isinstance(base_cfg, str):
        # 如果base是字符串，可能是 "register:name" 格式
        if ":" in base_cfg:
            base_register_name, base_cfg = base_cfg.split(":", 1)
        # 否则就是简单的类名

    module_name = cfg.pop("name")
    module = register_instance.get(module_name)

    if module is None:
        raise ValueError(
            f"Unknown module name: {module_name}. "
            f"Available modules in {register_instance.module_name}: {register_instance.list_modules()}"
        )

    # 处理继承关系
    if base_cfg is not None and inspect.isclass(module):
        # 查找父类注册器
        if base_register_name is not None:
            # 从全局注册器中查找指定的注册器
            base_reg = _get_register_by_name(base_register_name)
            if base_reg is None:
                raise ValueError(f"Unknown base register name: {base_register_name}")
        else:
            # 默认使用base_register或当前register_instance
            base_reg = base_register if base_register is not None else register_instance

        # 获取父类
        base_class = base_reg.get(base_cfg)
        if base_class is None:
            raise ValueError(
                f"Unknown base class name: {base_cfg}. "
                f"Available modules in {base_reg.module_name}: {base_reg.list_modules()}"
            )

        if not inspect.isclass(base_class):
            raise TypeError(f"Base must be a class, got {type(base_class)}")

        # 动态创建继承类
        # 检查module是否已经继承自base_class
        if not issubclass(module, base_class):
            # 创建新的继承类，让module的方法优先（放在前面）
            # 这样如果module和base_class有同名方法，module的方法会被使用
            #
            # 关于共同基类的处理：
            # 如果module和base_class有共同的基类（菱形继承），Python的MRO（方法解析顺序）
            # 使用C3线性化算法会自动处理，确保共同基类在MRO中只出现一次，不会冲突。
            # 例如：如果module继承自A，base_class也继承自A，那么MRO会是：
            # [新类, module, base_class, A, object] - A只出现一次，这是正确的行为。
            class_name = f"{module.__name__}_{base_class.__name__}"
            module = type(class_name, (module, base_class), {})  # 直接用type进行构建，高明啊

    # 判断是类还是函数
    if is_function and not inspect.isfunction(module):
        raise TypeError(f"这个注解应该是用在函数上的，而不是类上 {type(module)}")
    elif inspect.isclass(module):
        return module(**cfg)  # 如果是类，使用参数实例化
    else:
        return module  # 如果是函数，直接返回函数对象


# 延迟导入注册器，避免循环导入
# 使用 __getattr__ 实现延迟导入
def __getattr__(name: str):
    """延迟导入注册器和build函数，避免循环导入"""
    if name in [
        'CLASSFICATION', 'SCA', 'TSA', 'TRANSFORMER', 'POSITIONALENCODING',
        'UTILS', 'FEATUREEXTRACTOR', 'ENCODER', 'DECODER', 'RECONSTRUCTION',
        'PREPROCESSING', 'VSSFORMER', 'TRAIN', 'CONFIG', 'BASE',
        'build_classification', 'build_SCA', 'build_TSA', 'build_transformer',
        'build_positional_encoding', 'build_utils', 'build_feature_extractor',
        'build_encoder', 'build_decoder', 'build_reconstruction',
        'build_preprocessing', 'build_vssformer', 'build_train',
        'build_config', 'build_base'
    ]:
        from . import registries
        return getattr(registries, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


# 确保只初始化一次
_initialized = False
# 扫描的模块目录
SCANNING_MODULE_OBJECT = dict.fromkeys([  # 使用 dict.fromkeys 创建有序集合
    "config",
    "module",
])
# 配置文件目录，文件（允许直接传文件）
SCANNING_CONFIG_OBJECT = dict.fromkeys([  # 专门只扫描config
    "config",
])
EXCLUDE_MODULES = dict.fromkeys([  # 手动排除一些模块，目录或者文件
    '__init__',
])

_EXPERIMENTAL_REGISTRY_PREFIXES = (
    "config/model/experimental/",
    "module/models/experimental/",
)


def _experimental_registry_enabled() -> bool:
    """Whether frozen negative-result models should be auto-registered."""
    return os.environ.get("CSI_ENABLE_EXPERIMENTAL_REGISTRY", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _skip_registry_path(rel_path: str) -> bool:
    """Keep the submitted main-line registry independent of archived studies."""
    normalized = rel_path.replace(os.sep, "/")
    if _experimental_registry_enabled():
        return False
    return normalized.startswith(_EXPERIMENTAL_REGISTRY_PREFIXES)


def init_register(force: bool = False, config_only: bool = False, exclude_module=None) -> None:
    global _initialized
    if config_only:  # 最初初始化时，只加载配置文件
        SCANNING_OBJECT = SCANNING_CONFIG_OBJECT
    else:
        SCANNING_OBJECT = SCANNING_MODULE_OBJECT
        if _initialized and not force:
            return
        _initialized = True
    if exclude_module is not None:
        assert isinstance(exclude_module, list)
        for m in exclude_module:
            try:
                assert os.path.isfile(m) or os.path.isdir(m) # 比如完整的路径
                EXCLUDE_MODULES[m] = None
            except:
                raise TypeError("exclude_model must be a list of file or directory")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def import_module(module_name: str) :
        # print(module_name)
        importlib.import_module(module_name)
    # Import all valid modules
    for path in SCANNING_OBJECT.keys():  # 过滤
        if os.path.isdir(os.path.join(base_dir, path)):
            path = os.path.join(base_dir, path)
            # print('start to scan modules from', path)
            for root, _, files in os.walk(path): # 返回所有的文件和路径
                files = sorted(files, key=str.lower)  # 为了保证加载的顺序
                for file in files:
                    if file.endswith('.py') and file != '__init__.py':
                        rel_path = os.path.relpath(os.path.join(root, file), base_dir)
                        if rel_path in EXCLUDE_MODULES:
                            continue
                        if _skip_registry_path(rel_path):
                            continue
                        module_name = rel_path.replace(os.sep, '.')[:-3] # 转成模块名
                        try:
                            import_module(module_name)
                            # print(f"Imported module: {module_name}")
                            del module_name
                        except Exception as e:
                            print(f"Warning: Failed to import {module_name}, file_path: {os.path.join(root, file)}: {str(e)}")
        else:
            try: # 有可能就是配置文件而非目录
                import_module(path)
                # print(f"Imported module: {module_name}")
                del path #  忘记为什么要删除了。。。
            except Exception as e:
                print(f"Warning: Failed to import {path}, file_path: {path}: {str(e)}")
