"""Training, adaptation and checkpoint loading for UniCSI."""

import os
import time
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Tuple

from core.register import init_register
from core.registries import build_model, build_config, build_trainer
from module.training.trainer import (
    CsiTrainer,
    SyncInstanceWeightsCallback,
    FormatMetricsCallback,
    CsiTrainingArguments,
    PlannedStopCallback,
)

from safetensors.torch import load_file
import json
from module.datasets_info import default_params, normalize_runtime_config, normalize_model_config, resolve_initial_norm, INITIAL_NORM_GLOBAL
from module.normalization.initial_norm import make_initial_norm_strategy, unwrap_dataset, FittedGlobalStandardizationDataset
from module.data.data_utils import DatasetUtils
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V1,
    SUBCARRIER_TOKEN_V2,
    normalize_subcarrier_token_version,
)

# ============================================================
# Pipeline - 高层次统一接口
# ============================================================

class Pipeline:
    """
    CSI Pipeline - 高层次的统一接口

    整合了：
    - 数据集构建
    - 模型构建
    - 训练/微调/特征提取

    支持的任务：
    - pretrain: 预训练（掩膜 + 重构）
    - classification: 分类（无掩膜 + 分类头）
    - dual_task: 双任务（掩膜 + 重构 + 分类）
    - finetune: 微调（加载预训练 encoder + 分类头）
    - feature_extraction: 特征提取（无任务头）
    """

    @staticmethod
    def _extract_model_config(config_payload):
        # 兼容两种格式：
        # 1) 旧格式: 整个 config.json 就是 model_config
        # 2) 新格式: config.json 是总 payload，其中 model_config 单独放在 model_config 字段
        if isinstance(config_payload, dict) and 'model_config' in config_payload:
            return config_payload['model_config']
        return config_payload

    @staticmethod
    def _checkpoint_root(checkpoint_path):
        checkpoint_path = os.path.normpath(checkpoint_path)
        if os.path.isfile(checkpoint_path):
            checkpoint_dir = os.path.dirname(checkpoint_path)
        else:
            checkpoint_dir = checkpoint_path

        if os.path.basename(checkpoint_dir).startswith('checkpoint-'):
            return os.path.dirname(checkpoint_dir), checkpoint_dir

        checkpoint_candidates = [
            name for name in os.listdir(checkpoint_dir)
            if name.startswith('checkpoint-') and os.path.isdir(os.path.join(checkpoint_dir, name))
        ] if os.path.isdir(checkpoint_dir) else []
        if checkpoint_candidates:
            checkpoint_candidates.sort(key=lambda name: int(name.split('-')[-1]) if name.split('-')[-1].isdigit() else -1)
            return checkpoint_dir, os.path.join(checkpoint_dir, checkpoint_candidates[-1])

        return checkpoint_dir, checkpoint_dir

    @classmethod
    def from_pretrained(cls, checkpoint_path, **overrides):
        experiment_dir, checkpoint_dir = cls._checkpoint_root(checkpoint_path)
        config_path = os.path.join(experiment_dir, 'config.json')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Cannot find config.json for checkpoint: {config_path}")
        with open(config_path, 'r') as f:
            config_payload = json.load(f)

        if isinstance(config_payload, dict) and 'run_config' in config_payload:
            config = dict(config_payload['run_config'])
        else:
            raise ValueError(
                "Pipeline.from_pretrained() requires a format_version=2 config.json with run_config. "
                "For older checkpoints, instantiate Pipeline manually with checkpoint=... and the original run config."
            )

        override_keys = set(overrides)
        config.update(overrides)
        config['checkpoint'] = checkpoint_dir
        config['_skip_save_config'] = True
        config['_initial_norm_overridden'] = 'initial_norm' in override_keys or 'initial_norm_config' in override_keys
        if config.get('output_dir') is None:
            config['output_dir'] = os.path.join(experiment_dir, 'eval')
        return cls(config)

    @staticmethod
    def _model_config_for_build(model_config):
        model_config = dict(model_config)
        model_config.pop('initial_norm_config', None)
        return model_config

    def _build_config_payload(self, model_config, training_args=None):
        run_config = {key: value for key, value in self.config.items() if not key.startswith('_')}
        payload = dict(
            format_version=2,
            model_config_name=self.config.get('model_config_name'),
            run_config=run_config,
            model_config=model_config,
        )
        if training_args is not None:
            payload['training_args'] = training_args.to_dict()
        if hasattr(self, 'initial_norm_meta'):
            payload['initial_norm_meta'] = self.initial_norm_meta
        return payload

    def _save_config_payload(self, model_config, training_args=None):
        payload = self._build_config_payload(model_config, training_args)
        with open(os.path.join(self.output_dir, 'config.json'), 'w') as f:
            json.dump(payload, f, indent=2)

    def __init__(
        self,
        config,
        # checkpoint: Optional[str] = None,
        # pretrained_model = None
    ):
        # 初始化注册器
        init_register()
        self.config = normalize_runtime_config(config)
        self.initial_norm_strategy = make_initial_norm_strategy(self.config.get('initial_norm_config', self.config['initial_norm']))
        self.initial_norm = self.initial_norm_strategy.model_config()
        # self.device = config['device']

        if config.get('output_dir') is None:
            # 创建记录目录
            time_fix = time.strftime("%y-%m-%d_%H-%M-%S", time.localtime())
            trian_file = config['train_file']
            if isinstance(trian_file, list) or isinstance(trian_file, tuple):
                trian_file = trian_file[0]
            output_dir = os.path.join(default_params["default_output_dir"], f"{time_fix}_{trian_file}")
        else:
            output_dir = config['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        # ``fit()`` reuses the ordinary training loop, but it is a downstream
        # protocol even when the loaded model keeps ``stage="pretrain"`` for
        # the online-probe code path.  Dataset construction uses this flag to
        # keep paper-v2 subcarrier selection deterministic during all
        # downstream train/val/test phases.
        self._downstream_fit_active = False

        self.initial_model(self.config)

        # 根据配置开启 gradient checkpointing（用计算换显存）
        if config.get('gradient_checkpointing', False):
            if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'gradient_checkpointing'):
                self.model.encoder.gradient_checkpointing = True
                print("Gradient checkpointing enabled for encoder")

    def initial_model(self, config: dict):
        # 可以选择只加载权重，或者全部恢复，包括优化器状态等
        '''
        checkpoint为完整路径，配置放在其同级目录下的config.json中
        '''
        if config.get('checkpoint') is not None:  # 加载预训练模型
            _, checkpoint = self._checkpoint_root(config['checkpoint'])
            config_json_path = os.path.join(os.path.dirname(checkpoint), 'config.json')
            assert os.path.exists(config_json_path), f"Cannot find config.json in the same directory as checkpoint: {checkpoint}"
            # 先构造模型
            with open (os.path.join(config_json_path), 'r') as f:
                config_payload = json.load(f)
            model_config = normalize_model_config(self._extract_model_config(config_payload))
            if self.config.get('_initial_norm_overridden', False):
                model_config['initial_norm'] = self.initial_norm
            elif 'initial_norm' in model_config:
                self.initial_norm_strategy = make_initial_norm_strategy(model_config['initial_norm'])
                self.initial_norm = self.initial_norm_strategy.model_config()
            self.model = build_model(self._model_config_for_build(model_config))  # 不要 .to(device)，Trainer 会处理
            # 从预训练模型加载, 只加载权重
            state_dict = load_file(os.path.join(checkpoint, "model.safetensors"))
            # csi_pretrain/fingerprint: probe_heads 由 set_probes 动态建, 构造时为空 → 先剥离探针权重严格加载其余
            # (encoder/recon/forecast); 探针留给测试期 load_probes 按名选择性加载。其它模型无此前缀, 行为不变。
            base_sd = {k: v for k, v in state_dict.items() if not k.startswith('probe_heads.')}
            self.model.load_state_dict(base_sd, strict=True)
            self._loaded_checkpoint = checkpoint   # 供 load_probes 默认使用
            '''
            接下来再考虑是否要替换的问题。。。
            根据任务头参数来，如果有新的才决定是否替换，而且替换部分必然不涉及参数加载（两个阶段是断层的呀）
            '''
            if config.get('head_config_name', None) is not None:
                head_config_func = build_config(dict(name=config['head_config_name']))
                head_config = head_config_func(dataset_name=config['dataset'])
                self.model.replace_head(head_config)  # 逻辑应该没毛病

        else:
            model_config_name = config.get('model_config_name', None)
            model_config_func = build_config(dict(name=model_config_name))
            # 把 runtime config 的其余键也透传给 model-config 函数 (它们都有 **kwargs), 这样模型旋钮
            # (csi_exp/stage/task/layer_num/mask_ratio...) 可以写在 config(OVERRIDES) 里, 不必全靠环境变量。
            # 排除显式参数 + 内部键(下划线开头), 避免重复/污染。
            _explicit = {'dataset_name', 'batch_size', 'subcarrier_stride', 'initial_norm'}
            extra = {k: v for k, v in config.items() if k not in _explicit and not k.startswith('_')}
            # device 参数仅用于初始化，实际运行时会动态获取
            model_config = model_config_func(
                dataset_name=config.get('dataset_name', None),
                batch_size=config['batch_size'],
                subcarrier_stride=config.get('subcarrier_stride', 10),
                initial_norm=self.initial_norm,
                **extra,
            )
            self.model = build_model(model_config)

        self.model_config = model_config

        # 保存当前实验的完整配置：run_config + model_config + (可选)training_args
        if not self.config.get('_skip_save_config', False):
            self._save_config_payload(self.model_config)
        # 不需要 .to(device)，Trainer 会自动处理设备分配
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Total parameters: {total_params/1e6:.4f}M")
        print("~~~~~~~~~~~~~~~~~")


    def _dataset_kwargs(self, split=None):
        dataset_kwargs = dict(
            subcarrier_stride=self.config.get('subcarrier_stride', 10),
        )
        for key in (
            'subcarrier_num',
            'chosen_devices',
            'chosen_devices_by_dataset',
            'chosen_antennas',
            'classification_layout',
            'max_clip_time',
        ):
            if self.config.get(key) is not None:
                dataset_kwargs[key] = self.config[key]

        model_version = normalize_subcarrier_token_version(
            getattr(self.model, "subcarrier_token_version", SUBCARRIER_TOKEN_V1)
        )
        runtime_version = normalize_subcarrier_token_version(
            self.config.get("subcarrier_token_version", model_version)
        )
        if runtime_version != model_version:
            raise ValueError(
                "run/model subcarrier tokenization mismatch: "
                f"run={runtime_version}, model={model_version}"
            )
        dataset_kwargs["subcarrier_token_version"] = runtime_version
        dataset_kwargs["subcarrier_seed"] = int(
            self.config.get(
                "subcarrier_seed",
                self.config.get("seed", 42),
            )
        )
        if runtime_version == SUBCARRIER_TOKEN_V2:
            explicit_mode = self.config.get(
                f"{split}_subcarrier_sampling_mode"
            ) if split is not None else None
            if explicit_mode is None:
                is_ssl_train = (
                    split == "train"
                    and getattr(self.model, "stage", None) == "pretrain"
                    and not self._downstream_fit_active
                )
                explicit_mode = "random" if is_ssl_train else "midpoint"
            dataset_kwargs["subcarrier_sampling_mode"] = explicit_mode

        if split is not None:
            split_kwargs = self.config.get(f'{split}_dataset_kwargs', {}) or {}
            if not isinstance(split_kwargs, dict):
                raise ValueError(f"{split}_dataset_kwargs must be a dict, got {type(split_kwargs).__name__}")
            dataset_kwargs.update(split_kwargs)
        return dataset_kwargs

    def _build_collator(self, dataset):
        from module.data.derived_zarr_dataset import MultiDerivedZarrDataset
        from module.data.dataset import CsiDataset
        collator_dataset = unwrap_dataset(dataset)
        if isinstance(collator_dataset, MultiDerivedZarrDataset):
            # 指纹版 (csi_fingerprint_mae) 需要 episode 结构键 (episode_id/role/chan_geo_id)
            episode_size = getattr(self.model, 'episode_size', None)
            if episode_size is not None:
                from module.data.derived_zarr_dataset import EpisodeDerivedCollator
                return EpisodeDerivedCollator(episode_size=episode_size)
            from module.data.derived_zarr_dataset import DerivedZarrCollator
            return DerivedZarrCollator()
        if isinstance(collator_dataset, CsiDataset):
            from module.data.dataset import LegacyFixedShapeCollator
            return LegacyFixedShapeCollator()
        from module.data.zarr_dataset import ZarrRawCollator
        return ZarrRawCollator()

    def _maybe_wrap_channel_variation(self, dataset, split):
        '''若设置了 {split}_channel_variation, 用 ChannelVariationDataset 把 1 个样本派生成 K 个 (训练增强)。给 train 用 (single 扩展集)。'''
        from module.data.channel_variation import (
            ChannelVariationDataset, DynamicChannelVariationDataset, normalize_channel_variation,
        )
        mode = str(self.config.get(f'{split}_channel_variation_mode', 'static4')).strip().lower()
        if mode in ('dynamic', 'dynamic_cover'):
            if split != 'train':
                raise ValueError(f"{mode} channel variation 只允许用于 train split")
            counts = self.config.get('train_channel_variation_keep_counts')
            if counts is None:
                raise ValueError(f"{mode} channel variation 需要 train_channel_variation_keep_counts")
            seed = self.config.get('channel_variation_seed', 12345)
            raw_p = self.config.get('train_channel_variation_raw_probability', 0.5)
            ensure_all_devices = bool(
                self.config.get('train_channel_variation_require_all_devices', mode == 'dynamic_cover')
            )
            wrapped = DynamicChannelVariationDataset(
                dataset, counts, raw_probability=raw_p, seed=seed,
                initial_epoch=self.config.get('train_channel_variation_initial_epoch', 0),
                ensure_all_devices=ensure_all_devices,
            )
            print(f"[channel_variation] {split}: {mode} single-view N={len(wrapped)} "
                  f"raw_p={raw_p} keep_counts={counts} "
                  f"all_devices={int(ensure_all_devices)}", flush=True)
            return wrapped
        if mode not in ('static4', 'static', 'expanded'):
            raise ValueError(f"未知 {split}_channel_variation_mode={mode!r}")
        _, variants = normalize_channel_variation(self.config.get(f'{split}_channel_variation'))
        if variants is None:
            return dataset
        seed = self.config.get('channel_variation_seed', 12345)
        wrapped = ChannelVariationDataset(dataset, variants, seed=seed)
        print(f"[channel_variation] {split}: {len(dataset)} -> {len(wrapped)} 样本")
        return wrapped

    def _wrap_val_variation(self, val_dataset):
        '''
        训练期 val 的通道变体: 读 val_channel_variation。
          mode='separate' -> 返回 {标签: dataset} dict, HF Trainer 每次评估逐个评, 日志各出 eval_<标签>_accuracy (训练时随时观察各变体);
          mode='combined' -> 单个扩展集 (所有变体合并成一个 eval_accuracy);
          未配置 -> 原样返回。
        '''
        from module.data.channel_variation import ChannelVariationDataset, normalize_channel_variation
        mode, variants = normalize_channel_variation(self.config.get('val_channel_variation'))
        if variants is None:
            return val_dataset
        seed = self.config.get('channel_variation_seed', 12345)
        if mode == 'combined':
            wrapped = ChannelVariationDataset(val_dataset, variants, seed=seed)
            print(f"[channel_variation] val combined: {len(val_dataset)} -> {len(wrapped)} 样本")
            return wrapped
        eval_sets = {label: ChannelVariationDataset(val_dataset, single, seed=seed)
                     for label, single in self._iter_separate_specs(variants)}
        print(f"[channel_variation] val separate: {len(val_dataset)} base -> {len(eval_sets)} 个 eval 集 {list(eval_sets)}")
        return eval_sets

    def _prepare_train_val_datasets(self):
        dataset_utils = DatasetUtils(self.config['train_file'])
        train_dataset = dataset_utils.get_dataset(
            'train',
            standlization=False,
            load_to_memory=False,
            **self._dataset_kwargs('train'),
        )
        val_dataset = dataset_utils.get_dataset(
            'val',
            standlization=False,
            load_to_memory=False,
            **self._dataset_kwargs('val'),
        )
        if self.config.get('pseudo_label_file'):   # 幸存通道自蒸馏: train label ← 教师伪标签 (包在变体扩展之下, 按 base 索引对齐)
            from module.data.pseudo_label import PseudoLabelDataset
            train_dataset = PseudoLabelDataset(train_dataset, self.config['pseudo_label_file'])
        train_dataset = self._maybe_wrap_channel_variation(train_dataset, 'train')
        train_dataset, val_dataset, self.initial_norm_meta = self.initial_norm_strategy.prepare_datasets(train_dataset, val_dataset)
        if isinstance(train_dataset, FittedGlobalStandardizationDataset):
            self.initial_norm_stats = train_dataset.stats
        # val 变体放在 norm 之后包: separate -> {标签: dataset} dict (训练期每个变体各 log 一个 eval_<标签>_accuracy);
        #                          combined -> 单个扩展集; 未配置 -> 原样
        val_dataset = self._wrap_val_variation(val_dataset)
        return train_dataset, val_dataset

    def _prepare_test_dataset(self, test_file=None):
        test_file = test_file or self.config.get('test_file') or self.config.get('eval_file') or self.config['train_file']
        dataset_utils = DatasetUtils(test_file)
        test_dataset = dataset_utils.get_dataset(
            'test',
            standlization=False,
            load_to_memory=False,
            **self._dataset_kwargs('test'),
        )
        if hasattr(self, 'initial_norm_stats'):
            test_dataset = FittedGlobalStandardizationDataset(test_dataset, self.initial_norm_stats)
        elif getattr(self.initial_norm_strategy, 'stage', None) == 'dataset':
            raise RuntimeError(
                "evaluate_test() with global_standlization requires fitted train stats. "
                "Run train() first in this Pipeline instance, or use model-side initial_norm for standalone checkpoint evaluation."
            )
        return test_dataset

    def _setup_probes(self, train_dataset):
        '''解析 config['downstream'] 条目 -> 按条目类别数建探针头 + 算 dsids/g2l(全局->条目内local) -> model.set_probes。
        条目: {'name','datasets':[source_key...],'lr','start_step','channel_variation'(可选)}。返回 specs(供 optimizer/callback)。'''
        downstream = self.config.get('downstream')
        if not downstream:
            return []
        id_by_source = getattr(train_dataset, 'dataset_id_by_source', None)
        label_ranges = getattr(train_dataset, 'dataset_label_ranges', None)
        label_spaces = getattr(train_dataset, 'dataset_label_spaces', None) or {}
        if not id_by_source or not label_ranges:
            raise RuntimeError("downstream 探针需要 v2 多数据集 (dataset_id_by_source/label_ranges); 当前数据集不支持。")
        template = getattr(self.model, 'probe_head_template', None)
        if template is None:
            raise RuntimeError("model 无 probe_head_template; 下游探针请用 model_config_name='csi_pretrain_config'。")
        from module.datasets_info import get_source_key
        global_nclass = max(lo + nc for (lo, nc) in label_ranges.values())
        range_by_source = {get_source_key(k): v for k, v in label_ranges.items()}
        space_by_source = {
            get_source_key(k): label_spaces.get(k, f"dataset:{get_source_key(k)}")
            for k in label_ranges
        }
        heads, metas, specs = [], [], []
        for item in downstream:
            ds_keys = item['datasets']
            g2l = torch.full((global_nclass,), -1, dtype=torch.long)   # 全局 label -> 条目内 local(越界 -1)
            dsids, local_off = [], 0
            local_range_by_space = {}
            for sk in ds_keys:
                if sk not in id_by_source or sk not in range_by_source:
                    raise RuntimeError(f"探针 {item.get('name')!r} 的数据集 {sk!r} 不在训练集 {list(id_by_source)} 中。")
                dsids.append(id_by_source[sk])
                glo, nc = range_by_source[sk]
                label_space = space_by_source[sk]
                if label_space in local_range_by_space:
                    prev_glo, prev_nc, _ = local_range_by_space[label_space]
                    if (prev_glo, prev_nc) != (glo, nc):
                        raise RuntimeError(
                            f"探针 {item.get('name')!r} 的共享标签空间 {label_space!r} "
                            f"对应不一致区间 {(prev_glo, prev_nc)} / {(glo, nc)}"
                        )
                    continue
                g2l[glo:glo + nc] = torch.arange(local_off, local_off + nc)
                local_range_by_space[label_space] = (glo, nc, local_off)
                local_off += nc
            head = build_model(dict(template, class_num=local_off))
            heads.append(head)
            metas.append(dict(name=item['name'], num_classes=local_off,
                              dsids=torch.tensor(dsids, dtype=torch.long), g2l=g2l,
                              start_step=int(item.get('start_step', 0)), lr=float(item.get('lr', 1e-3))))
            specs.append(dict(
                item,
                num_classes=local_off,
                label_spaces=list(local_range_by_space),
            ))
            print(f"[probe] {item['name']!r} datasets={ds_keys} "
                  f"label_spaces={list(local_range_by_space)} -> {local_off}cls dsids={dsids} "
                  f"lr={item.get('lr')} start_step={item.get('start_step', 0)}", flush=True)
        self.model.set_probes(heads, metas)
        # LP-FT 阶段2: 载入 linear-probe 已训好的分类头 (避免随机头 full-FT 失稳)
        _head_ckpt = self.config.get('pretrained_head_path')
        if _head_ckpt:
            _, _hd = self._checkpoint_root(_head_ckpt)
            _hsd = load_file(os.path.join(_hd, "model.safetensors"))
            _hk = {k: v for k, v in _hsd.items() if k.startswith("probe_heads.")}
            _miss, _unexp = self.model.load_state_dict(_hk, strict=False)
            print(f"[probe] LP-FT 阶段2: 从 {_head_ckpt} 载入训练好的分类头 ({len(_hk)} 张量, unexp={len(_unexp)})", flush=True)
        # A: 探针元数据落盘到实验根 (g2l/dsids 是 persistent=False buffer, 不进 checkpoint; 测试期 load_probes 据此
        #    重建结构 + 按名选择性加载某几个头)。写在 output_dir(= from_pretrained 读 config.json 的 experiment_dir)。
        if self._is_main_process():
            probe_meta = [dict(idx=i, name=m['name'], num_classes=m['num_classes'],
                               datasets=list(specs[i]['datasets']),
                               label_spaces=list(specs[i].get('label_spaces', [])),
                               dsids=m['dsids'].tolist(), g2l=m['g2l'].tolist(),
                               start_step=m['start_step'], lr=m['lr'])
                          for i, m in enumerate(metas)]
            with open(os.path.join(self.output_dir, 'probe_meta.json'), 'w') as f:
                json.dump(probe_meta, f)
            print(f"[probe] 落盘 probe_meta.json ({len(probe_meta)} 头) -> {self.output_dir}", flush=True)
        return specs

    def _setup_episode_sampler(self, trainer, train_dataset):
        '''指纹版 (csi_fingerprint_mae): 算每样本 sig + 把 episode 配置塞给 trainer，
        trainer.get_train_dataloader 据此用 EpisodeBatchSampler 组 episode batch。其它模型不动。'''
        episode_size = getattr(self.model, 'episode_size', None)
        if episode_size is None:
            return
        base = unwrap_dataset(train_dataset)
        if base is not train_dataset:
            raise RuntimeError("episode 模式不兼容 train 端包装 (如 train_channel_variation): sig/index 会错位。"
                               " 指纹预训练请勿设 train_channel_variation。")
        if not hasattr(base, 'dataset_id_of') or not hasattr(base, 'global_idx'):
            raise RuntimeError("episode 模式需要 v2 派生多数据集 (MultiDerivedZarrDataset)。")
        # sig = dataset_id (单数据集内 D/A/S 固定 → 同 sig 即同通道几何); 多源时不同数据集自动不同桶
        sigs = [base.dataset_id_of[k] for (k, _) in base.global_idx]
        episodes_per_batch = self.config.get('episodes_per_batch')
        if episodes_per_batch is None:
            episodes_per_batch = max(1, self.config['batch_size'] // episode_size)
        trainer._episode_cfg = dict(
            lengths=list(base.lengths), sigs=sigs,
            episode_size=int(episode_size), episodes_per_batch=int(episodes_per_batch),
        )
        print(f"[episode] episode_size={episode_size} episodes_per_batch={episodes_per_batch} "
              f"-> {episode_size * episodes_per_batch} 样本/batch; n_samples={len(sigs)} sigs={sorted(set(sigs))}",
              flush=True)

    def _build_probe_evals(self, specs):
        '''为每个探针条目建 {变体标签: dataset} (全 val + 条目 channel_variation; eval_probe 内按 dsids 筛本条目样本)。返回 (evals, collator)。'''
        du = DatasetUtils(self.config['train_file'])
        base_val = du.get_dataset('val', standlization=False, load_to_memory=False, **self._dataset_kwargs('val'))
        collator = self._build_collator(base_val)
        from module.data.channel_variation import ChannelVariationDataset, normalize_channel_variation
        seed = self.config.get('channel_variation_seed', 12345)
        evals = []
        for spec in specs:
            cv = spec.get('channel_variation')
            variants = {}
            if cv:
                _, vlist = normalize_channel_variation(cv)
                for label, single in self._iter_separate_specs(vlist):
                    variants[label] = ChannelVariationDataset(base_val, single, seed=seed)
            else:
                variants['raw'] = base_val
            evals.append({'name': spec['name'], 'num_classes': spec.get('num_classes'), 'variants': variants})
        return evals, collator

    def fit(
        self,
        finetune_mode: str = "full_finetuning",
        use_lora: bool = False,
        pretrained_model_path: str = None,
        checkpoint: str = None,
    ):
        '''
        微调入口。

        这里主要做三件事：
        1. 加载预训练权重
        2. 根据微调模式冻结/解冻 encoder
        3. 复用现有 train() 流程

        Args:
            finetune_mode:
                - "full_finetuning": 全量微调 encoder
                - "linear_probing": 冻结 encoder，只训练任务头
            use_lora:
                是否对当前模型挂 LoRA（可选）
            pretrained_model_path:
                预训练权重目录，支持直接传 checkpoint 目录
            checkpoint:
                若 pretrained_model_path 是实验根目录，则可额外指定 checkpoint 子目录
        '''
        valid_modes = {"full_finetuning", "linear_probing"}
        if finetune_mode not in valid_modes:
            raise ValueError(f"Unknown finetune_mode: {finetune_mode}. Available: {sorted(valid_modes)}")

        # === 加载预训练权重: 只加载 encoder + recon_head, 分类头保持随机初始化 (head-probe 测新头) ===
        if pretrained_model_path is None:
            pretrained_model_path = self.config.get("pretrained_model_path")
        if pretrained_model_path is not None:
            base = pretrained_model_path if checkpoint is None else os.path.join(pretrained_model_path, checkpoint)
            _, ckpt_dir = self._checkpoint_root(base)
            safetensor_path = os.path.join(ckpt_dir, "model.safetensors")
            if not os.path.exists(safetensor_path):
                raise FileNotFoundError(f"找不到 model.safetensors: {safetensor_path}")
            state_dict = load_file(safetensor_path)
            # 只保留 encoder/其输入前端/recon_head 权重；分类头不加载 →
            # 用当前 config 的新头(随机初始化)。v2 的 frequency tokenizer
            # 是预训练表征的一部分，不能在下游重新随机初始化。
            keep = {k: v for k, v in state_dict.items()
                    if (
                        k.startswith("encoder.")
                        or k.startswith("subcarrier_tokenizer.")
                        or k.startswith("recon_head.")
                    )}
            missing, unexpected = self.model.load_state_dict(keep, strict=False)
            n_enc = sum(1 for k in keep if k.startswith("encoder."))
            n_tok = sum(
                1 for k in keep if k.startswith("subcarrier_tokenizer.")
            )
            print(f"[fit] 从 {safetensor_path} 加载 encoder({n_enc}) + "
                  f"subcarrier_tokenizer({n_tok}) + recon_head 权重"
                  f"(共 {len(keep)} 张量); "
                  f"分类头保持随机初始化 (missing={len(missing)}, unexpected={len(unexpected)})。"
                  f" 注意: 预训练 encoder 架构须与当前实验一致(同折叠模式/in_dim/通道数)。")


        if finetune_mode == "linear_probing":
            print("linear probing mode: freezing encoder")
            self.model.freeze_encoder()
        else:
            print("full finetuning mode")
            _ufr = self.config.get('unfreeze_regex')
            if _ufr:   # 部分解冻: encoder 仅 regex 命中的参数可训 (如 'channel_attn'), 头不受限
                import re
                n_train = 0
                for n, p in self.model.named_parameters():
                    if n.startswith('encoder.'):
                        p.requires_grad = bool(re.search(_ufr, n))
                        n_train += p.numel() if p.requires_grad else 0
                print(f"[fit] 部分解冻: encoder 仅 /{_ufr}/ 可训 ({n_train/1e6:.2f}M) + 分类头", flush=True)
            if use_lora:
                print("using lora")
                from peft import LoraConfig, get_peft_model

                lora_config = LoraConfig(
                    r=self.config.get("lora_r", 8),
                    lora_alpha=self.config.get("lora_alpha", 16),
                    lora_dropout=self.config.get("lora_dropout", 0.05),
                    target_modules=self.config.get("lora_target_modules", ["q", "k", "v", "o"]),
                )
                self.model = get_peft_model(self.model, lora_config)
                if hasattr(self.model, "print_trainable_parameters"):
                    self.model.print_trainable_parameters()


        # 接下来是数据集的问题。。，还是不调用了。
        # 既然还属于训练的范畴，那么基本的trian还是应该有的，只是train_file可能要变化。
        self._downstream_fit_active = True
        try:
            self.train()
        finally:
            self._downstream_fit_active = False



    def train(self):
        '''
        应该将train或者一些参数的初始化放在这里
        然后直接通过 TrainingArguments 这玩意儿进行传递就行，里面包含的可太多了
        自己在上面封装了一层CsiTrainingArguments，导入一些自定义参数
        全部并入到csiTrainingArguments中
        config 也属于标准接口，管你有什么东西，只挑选我这里要用到的
            应包含，数据集信息，训练信息
        '''
        '''
        根据我的配置， 加载数据集
        loader不变动，dataset会发生变动
        因为数据集，和加载方式，格式等都可能会发生变动，所以这个得做成动态加载的
        '''
        # === 多卡守卫: 禁止 DataParallel (n_gpu>1 且非 DDP) ===
        # HF Trainer 在「单进程 + 多张可见 GPU」时会退化成 nn.DataParallel, 按 dim0 盲拆 batch。
        # 但本模型的 collator 把样本展平成 [combined_bs, time] + group_ids, 各样本通道数不一,
        # 盲拆会错位 group_ids/labels/timestamps (v2 直接崩, v1 仅因 54 行整除偶然不崩但结果不可信),
        # 且各卡标量 loss 被 gather 成 [n_gpu] 向量。必须单卡或 DDP。
        import torch.distributed as dist
        # torchrun 启动时, 进程组可能要到 TrainingArguments 构造才初始化 (晚于这里), 所以不能只看
        # dist.is_initialized(); 还要认 torchrun 注入的 LOCAL_RANK/WORLD_SIZE 环境变量, 否则会误伤 DDP。
        launched_ddp = dist.is_initialized() or ('LOCAL_RANK' in os.environ) or ('WORLD_SIZE' in os.environ)
        if torch.cuda.is_available() and torch.cuda.device_count() > 1 and not launched_ddp:
            raise RuntimeError(
                f"检测到 {torch.cuda.device_count()} 张可见 GPU 但未用 DDP 启动 → HF Trainer 会用 "
                f"nn.DataParallel, 本模型不支持 (展平 batch + group_ids 会被 dim0 盲拆错位)。\n"
                f"请二选一:\n"
                f"  单卡: CUDA_VISIBLE_DEVICES=0 python train.py\n"
                f"  多卡 DDP: torchrun --nproc_per_node={torch.cuda.device_count()} train.py"
            )

        train_dataset, val_dataset = self._prepare_train_val_datasets()
        self.probe_specs = self._setup_probes(train_dataset)   # 下游探针: 建头 + 注入 model (无 downstream 则空)

        # val 是 dict(按变体分别评估)时, best-model 指标名要带变体前缀 (HF 对 dict eval 会 log eval_<key>_accuracy);
        # 默认取第一个变体(通常 raw)。否则 load_best_model_at_end 会因找不到 eval_accuracy 报错。
        if self.config.get("metric_for_best_model") is not None:
            metric_for_best_model = self.config["metric_for_best_model"]
        elif isinstance(val_dataset, dict):
            metric_for_best_model = f"eval_{next(iter(val_dataset))}_accuracy"
        else:
            metric_for_best_model = "eval_accuracy"
        track_best_model = bool(self.config.get('track_best_model', True))

        # use_cpu = str(self.model.device) == "cpu"
        has_sm80 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8

        dataloader_num_workers = self.config.get('dataloader_num_workers', 8)
        dataloader_persistent_workers = self.config.get('dataloader_persistent_workers', True) and dataloader_num_workers > 0
        dataloader_prefetch_factor = self.config.get('dataloader_prefetch_factor', 4) if dataloader_num_workers > 1 else None

        training_args = CsiTrainingArguments(  # 影响训练过程的东西
            output_dir=self.output_dir,
            seed=int(self.config.get('seed', 42)),   # 多 seed 稳定性实验用 (cfg['seed'] / probe_eval CSI_SEED)
            num_train_epochs=self.config['epochs'],
            # max_steps=config['epochs'],

            per_device_train_batch_size=self.config['batch_size'],  # 实际每步跑的样本
            # 因为测试也会占用显存，所以这里可以控制
            per_device_eval_batch_size=self.config.get('eval_batch_size', self.config['batch_size']),
            eval_accumulation_steps=self.config.get('eval_accumulation_steps', None),
            # 控制梯度累积的,
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 1),  # 累积多少步后进行更新, 这样实际上更新步数为 bs*这个

            # logging_dir=os.path.join(default_params['default_output_dir'], 'logs'),
            logging_steps=self.config.get('logging_steps', 1000),

            eval_strategy= self.config.get("eval_strategy", "steps"), # 没有显示指明 eval_steps, 则与logging_steps一致
            eval_steps=self.config.get('eval_steps', self.config.get('logging_steps', 1000)),
            eval_on_start=bool(self.config.get('eval_on_start', False)),

            save_steps=self.config.get('save_steps', 1000),
            save_total_limit=3,
            save_strategy="steps",  # 根据save_steps进行保存
            save_only_model= self.config.get('save_only_model', False),  # resume训练时需要改为False
            load_best_model_at_end=track_best_model,
            metric_for_best_model=metric_for_best_model if track_best_model else None,  # gate 的 step-0 eval 不参与 best 跟踪
            greater_is_better=self.config.get("greater_is_better", True),  # 就额是是否metric越大越好

            report_to=["tensorboard"],
            logging_dir=os.path.join(self.output_dir, "logs"),

            # 多卡相关
            ddp_find_unused_parameters=self.config.get('ddp_find_unused_parameters', bool(getattr(self, 'probe_specs', None))),   # 有下游探针时默认 True (分类头内部 flow control 会在后续迭代产生 unused-param); 纯训练 False 加速。可 OVERRIDES 覆盖
            local_rank=-1,  # -1 表示自动检测
            # ddp_backend="nccl",  # GPU 用 nccl，CPU 用 gloo
            dataloader_num_workers=dataloader_num_workers,  # 每个进程的 DataLoader worker 数
            dataloader_pin_memory=self.config.get('dataloader_pin_memory', True),  # 加速 GPU 传输
            dataloader_persistent_workers=dataloader_persistent_workers,
            dataloader_prefetch_factor=dataloader_prefetch_factor,
            remove_unused_columns=False,  # zarr collator 需要原始 csi/timestamp/label 字段自行组 batch trainer会根据forward中的参数名称去过滤dataset的输出, 哪怕用了collator

            # 优化器相关
            learning_rate=self.config.get('learning_rate',  1e-4), # 好像启用bf16后得下降一个数量级
            weight_decay=0.001,  # 本质上是一个L2正则化，防止过拟合
            lr_scheduler_type=self.config.get('lr_scheduler_type', 'cosine_with_restarts'),
            # lr_scheduler_type="linear",
            warmup_steps=int(self.config.get('warmup_steps', 100)),
            warmup_ratio=float(self.config.get('warmup_ratio', 0.0)),
            lr_scheduler_kwargs=self.config.get('lr_scheduler_kwargs', {"num_cycles": 1}),
            max_grad_norm=float(self.config.get('max_grad_norm', 1.0)),
            optim="adamw_torch_fused",

            # 确实能减少不少的显存占用呢
            # fp16 = True,
            tf32=has_sm80,
            bf16=has_sm80,

            # task_name=self.config['task_name'],
            log_module_grad_norm=self.config.get('log_module_grad_norm', False),
            grad_norm_module_depth=self.config.get('grad_norm_module_depth', 2),  # 调试用的，查看哪个地方可能梯度爆照
            bucket_by_length_size=self.config.get('bucket_by_length_size'),  # 新的数据集加载方式中，将数据集分块排序，然后长度相近的组合成batch. 减少构成batch时的padding。理论上块越大，越容易找到相近的，但是同时也可能导致那些相近的数据组合在一起，有可能类别覆盖。。。因此需要权衡
            eval_reconstruction_loss=self.config.get('eval_reconstruction_loss', False),  # 双任务时，控制验证时计不计算重构损失。大部分时候不需要
        )
        self._save_config_payload(self.model_config, training_args)

        # 构建 callbacks
        callbacks = []
        # DDP 模式下添加 instance_weights 同步 callback
        import torch.distributed as dist
        if dist.is_initialized():
            callbacks.append(SyncInstanceWeightsCallback())
        if self.config.get('stop_after_steps') is not None:
            callbacks.append(
                PlannedStopCallback(
                    self.config['stop_after_steps'],
                    evaluate_on_stop=self.config.get('stop_evaluate_on_stop', True),
                )
            )
        # 下游探针 acc: 改在 trainer.evaluation_loop 里算 → 进 output.metrics (TB + 可当 metric_for_best_model);
        # 主进程另渲染控制台表格 (键 eval_probe_<name>_<variant>_acc 被 FormatMetricsCallback 从 dict 行过滤掉)。
        probe_evals = probe_collator = probe_eval_bs = None
        if getattr(self, 'probe_specs', None):
            probe_evals, probe_collator = self._build_probe_evals(self.probe_specs)
            probe_eval_bs = self.config.get('eval_batch_size', self.config['batch_size'])

        collator = self._build_collator(train_dataset)

        # 冻结 encoder 探针训练 + feat_cache: 给 train 盖样本 index、collator 收 sample_indices、注入模型内存缓存。
        # encoder 冻结 → 池化特征恒定 → epoch1 边算边缓存, 之后 encoder 零前向 (见 csi_pretrain._FeatCache)。
        if self.config.get('feat_cache') and getattr(self.model, 'skip_recon', False):
            from module.models.csi_pretrain import _FeatCache
            from module.data.probe_cache import IndexStamped, IndexedCollator
            self.model._feat_cache = _FeatCache()
            train_dataset = IndexStamped(train_dataset)
            collator = IndexedCollator(collator)
            if self._is_main_process():
                print("[feat_cache] 已启用: 冻结 encoder 池化特征内存缓存 (epoch1 后 encoder 零前向)", flush=True)

        trainer = CsiTrainer(
            model=self.model,
            args=training_args,
            # data_collator=None,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            callbacks=callbacks,
            data_collator=collator,
            # compute_loss_func=None,
            # compute_metrics=model.compute_metrics
            )
        # 下游探针评估集注入 trainer → 在 evaluation_loop 里算 acc 进 output.metrics (见 CsiTrainer._eval_probes)
        trainer._probe_evals = probe_evals
        trainer._probe_collator = probe_collator
        trainer._probe_eval_bs = probe_eval_bs
        '''
        callbacks
        compute_metrics,
        '''

        # 指纹版: 注入 episode batch_sampler (trainer.get_train_dataloader 据 _episode_cfg 切换)
        self._setup_episode_sampler(trainer, train_dataset)

        """训练模型"""
        print("=" * 60)
        resume_from = self.config.get('resume_from_checkpoint', None)
        trainer.train(resume_from_checkpoint=resume_from)
        # trainer.save_model(os.path.join(self.output_dir, 'final_model'))

        print(f"\n训练完成！")
        if self.config.get('do_test', False) and self._is_main_process():
            self.evaluate_test(output_confusion_matrix=self.config.get('eval_confusion_matrix', False))


    @staticmethod
    def _is_main_process():
        import torch.distributed as dist
        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0

    @staticmethod
    def _move_batch_to_device(batch, device):
        if isinstance(batch, torch.Tensor):
            return batch.to(device, non_blocking=True)
        if isinstance(batch, dict):
            return {key: Pipeline._move_batch_to_device(value, device) for key, value in batch.items()}
        if isinstance(batch, list):
            return [Pipeline._move_batch_to_device(value, device) for value in batch]
        if isinstance(batch, tuple):
            return tuple(Pipeline._move_batch_to_device(value, device) for value in batch)
        return batch

    @staticmethod
    def _update_confusion_matrix(confusion, labels, predictions, class_num):
        labels = labels.detach().cpu().long().view(-1)
        predictions = predictions.detach().cpu().long().view(-1)
        if labels.numel() == 0:
            return confusion
        required = max(class_num, int(labels.max().item()) + 1, int(predictions.max().item()) + 1)
        if confusion is None:
            confusion = torch.zeros(required, required, dtype=torch.long)
        elif confusion.shape[0] < required:
            expanded = torch.zeros(required, required, dtype=torch.long)
            expanded[:confusion.shape[0], :confusion.shape[1]] = confusion
            confusion = expanded
        for label, prediction in zip(labels.tolist(), predictions.tolist()):
            confusion[label, prediction] += 1
        return confusion

    @staticmethod
    def _parse_prediction_output(output):
        if isinstance(output, dict):
            return output['loss'], output['logits'], output['labels'], output.get('metrics', {})
        if len(output) < 3:
            raise ValueError(f"_prediction_step() must return at least (loss, logits, labels), got {len(output)} values")
        loss, logits, labels = output[:3]
        extras = output[3] if len(output) > 3 and isinstance(output[3], dict) else {}
        return loss, logits, labels, extras

    def _evaluate_dataset(self, test_dataset, batch_size, output_confusion_matrix, show_progress):
        '''在给定 dataset 上跑一次评估, 返回 metrics dict。evaluate_test 的核心循环 (不含数据集构造/变体编排)。'''
        from torch.utils.data import DataLoader
        from tqdm.auto import tqdm

        collator = self._build_collator(test_dataset)
        dataloader_num_workers = self.config.get('dataloader_num_workers', 8)
        dataloader_kwargs = dict(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=dataloader_num_workers,
            pin_memory=self.config.get('dataloader_pin_memory', True),
        )
        if dataloader_num_workers > 0:
            dataloader_kwargs['persistent_workers'] = self.config.get('dataloader_persistent_workers', True)
            if dataloader_num_workers > 1:
                dataloader_kwargs['prefetch_factor'] = self.config.get('dataloader_prefetch_factor', 4)
        dataloader = DataLoader(**dataloader_kwargs)

        if self.config.get('device') is not None:
            device = torch.device(self.config['device'])
        elif torch.cuda.is_available():
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
            device = torch.device(f'cuda:{local_rank}')
        else:
            device = torch.device('cpu')
        self.model.to(device)
        was_training = self.model.training
        self.model.eval()

        total = 0
        correct = 0
        loss_sum = 0.0
        extra_sums = {}
        confusion = None

        progress = tqdm(dataloader, desc='test', total=len(dataloader),
                        disable=not show_progress, dynamic_ncols=True)

        with torch.inference_mode():
            for batch in progress:
                batch = self._move_batch_to_device(batch, device)
                loss, logits, labels, extras = self._parse_prediction_output(self.model._prediction_step(batch))
                predictions = logits.argmax(dim=-1)
                labels = labels.to(predictions.device)
                bs = labels.numel()
                total += bs
                correct += (predictions == labels).sum().item()
                loss_sum += loss.detach().float().item() * bs
                if show_progress:
                    progress.set_postfix(acc=f"{correct / total:.4f}", loss=f"{loss_sum / total:.4f}")
                for key, value in extras.items():
                    if torch.is_tensor(value):
                        value = value.detach().float().item()
                    if isinstance(value, (int, float)):
                        extra_sums[key] = extra_sums.get(key, 0.0) + float(value) * bs
                if output_confusion_matrix:
                    confusion = self._update_confusion_matrix(confusion, labels, predictions, logits.shape[-1])

        if was_training:
            self.model.train()

        metrics = {
            'test_loss': loss_sum / total if total else float('nan'),
            'test_accuracy': correct / total if total else float('nan'),
            'test_total': total,
        }
        for key, value_sum in extra_sums.items():
            metrics[f'test_{key}'] = value_sum / total if total else float('nan')
        print(f"Test metrics: {metrics}")

        if output_confusion_matrix:
            matrix = confusion.tolist() if confusion is not None else []
            metrics['confusion_matrix'] = matrix
            print("Confusion matrix (rows=true, cols=pred):")
            print(matrix)
            matrix_path = self.config.get('confusion_matrix_path')
            if matrix_path:
                if not os.path.isabs(matrix_path):
                    matrix_path = os.path.join(self.output_dir, matrix_path)
                matrix_dir = os.path.dirname(matrix_path)
                if matrix_dir:
                    os.makedirs(matrix_dir, exist_ok=True)
                with open(matrix_path, 'w') as f:
                    json.dump(matrix, f, indent=2)
                print(f"Confusion matrix saved to: {matrix_path}")

        return metrics

    def evaluate_test(self, test_file=None, output_confusion_matrix=None, test_channel_variation=None,
                      show_progress=None, batch_size=None):
        '''
        在测试集上评估。模型/数据加载方式与普通评估完全一致, 通道变体只是可选叠加层。

        test_channel_variation: **调用时显式传入** (不从 self.config 读 —— test 变体是测试期才决定的;
          训练期只在 config 配 train_/val_channel_variation。要复用 val 的变体, 自己读
          config['val_channel_variation'] 再传进来)。形式见 channel_variation.py:
            - None              -> 普通单次评估, 返回单个 metrics dict;
            - mode='combined'   -> 所有变体合一个数据集跑一次, 返回单个 metrics dict;
            - mode='separate'   -> 每个 spec 各跑一次, 返回 {标签: metrics}。
        test_file 默认 config 的 test_file/eval_file/train_file; batch_size 默认 eval_batch_size。
        '''
        from module.data.channel_variation import ChannelVariationDataset, normalize_channel_variation
        if not self._is_main_process():
            return None
        if show_progress is None:
            show_progress = self.config.get('eval_show_progress', True)
        if output_confusion_matrix is None:
            output_confusion_matrix = self.config.get(
                'eval_confusion_matrix', self.config.get('output_confusion_matrix', False))
        if batch_size is None:
            batch_size = self.config.get('eval_batch_size', self.config['batch_size'])

        base_test = self._prepare_test_dataset(test_file)
        mode, variants = normalize_channel_variation(test_channel_variation)

        # 无变体 -> 普通单次评估
        if variants is None:
            return self._evaluate_dataset(base_test, batch_size, output_confusion_matrix, show_progress)

        seed = self.config.get('channel_variation_seed', 12345)
        # combined -> 所有变体合成一个数据集
        if mode == 'combined':
            wrapped = ChannelVariationDataset(base_test, variants, seed=seed)
            print(f"[channel_variation] test combined: {len(base_test)} -> {len(wrapped)} 样本")
            return self._evaluate_dataset(wrapped, batch_size, output_confusion_matrix, show_progress)

        # separate -> 每个 spec 各一个结果
        results = {}
        for label, single in self._iter_separate_specs(variants):
            wrapped = ChannelVariationDataset(base_test, single, seed=seed)
            print(f"[channel_variation] test variant '{label}': {len(wrapped)} 样本")
            results[label] = self._evaluate_dataset(wrapped, batch_size, output_confusion_matrix, show_progress)
        print("[channel_variation] separate results: " +
              ", ".join(f"{k}=acc{v['test_accuracy']:.4f}" for k, v in results.items() if v))
        return results

    # ───────────────────── 下游探针: 测试期选择性加载 + 评估 (csi_pretrain/fingerprint) ─────────────────────
    def load_probes(self, names=None, checkpoint=None):
        '''
        测试期【选择性】加载下游探针头。训练时 set_probes 的头都存进了 model.safetensors, 元数据(类别数/dataset 归属/
        label 映射 g2l)在同级 probe_meta.json (A 落盘)。names=None 加载全部; 给名字(str 或 list)则只重建+加载这几个
        (原索引 -> 新连续索引重映射, 其余头不进显存)。前提: 模型有 probe_head_template (csi_pretrain/fingerprint),
        且 Pipeline 已由 from_pretrained(ckpt) 构造好 encoder。
        '''
        checkpoint = checkpoint or getattr(self, '_loaded_checkpoint', None) or self.config.get('checkpoint')
        if checkpoint is None:
            raise RuntimeError("load_probes 需要 checkpoint: 用 Pipeline.from_pretrained(ckpt) 构造, 或显式传 checkpoint=。")
        _, ckpt_dir = self._checkpoint_root(checkpoint)
        meta_path = os.path.join(os.path.dirname(ckpt_dir), 'probe_meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"找不到 {meta_path}: 该 checkpoint 训练时没带 downstream 探针(或旧代码训的, 未落盘 probe_meta)。")
        template = getattr(self.model, 'probe_head_template', None)
        if template is None:
            raise RuntimeError("当前模型无 probe_head_template (需 csi_pretrain_config / csi_fingerprint_config)。")
        with open(meta_path) as f:
            all_meta = json.load(f)
        by_name = {m['name']: m for m in all_meta}
        if names is None:
            sel = all_meta
        else:
            names = [names] if isinstance(names, str) else list(names)
            miss = [n for n in names if n not in by_name]
            if miss:
                raise ValueError(f"探针 {miss} 不在该 checkpoint; 可选: {list(by_name)}")
            sel = [by_name[n] for n in names]
        # 重建选中头 + 注入 (set_probes 把 probe_heads/buffers 重置为这个子集, 索引 0..k-1)
        heads = [build_model(dict(template, class_num=m['num_classes'])) for m in sel]
        metas = [dict(name=m['name'], num_classes=m['num_classes'],
                      dsids=torch.tensor(m['dsids'], dtype=torch.long),
                      g2l=torch.tensor(m['g2l'], dtype=torch.long),
                      start_step=m.get('start_step', 0), lr=m.get('lr', 1e-3)) for m in sel]
        self.model.set_probes(heads, metas)
        # 选中头权重: 原 probe_heads.{orig_idx}.* -> 新 probe_heads.{new_idx}.*
        sd = load_file(os.path.join(ckpt_dir, "model.safetensors"))
        remap = {}
        for new_idx, m in enumerate(sel):
            pref = f"probe_heads.{m['idx']}."
            for k, v in sd.items():
                if k.startswith(pref):
                    remap[f"probe_heads.{new_idx}.{k[len(pref):]}"] = v
        missing, unexpected = self.model.load_state_dict(remap, strict=False)   # missing 含所有非探针键(已加载), 正常
        bad = [k for k in missing if k.startswith('probe_heads.')] + list(unexpected)
        if bad:
            raise RuntimeError(f"探针权重加载不完整/有多余键: {bad[:6]}")
        self._loaded_probe_names = [m['name'] for m in sel]
        print(f"[load_probes] 已加载 {self._loaded_probe_names} (共 {len(sel)} 个头)", flush=True)
        return self._loaded_probe_names

    def evaluate_probes(self, test_file=None, names=None, test_channel_variation=None, batch_size=None):
        '''
        在 test 集上评估下游探针头 (每个头只评属于它数据集的样本; eval_probe 内按 dataset_id 筛, 故可直接喂全 test)。
          names: 只测这几个头 (None=已加载的全部; 若还没 load_probes 则先 load_probes(names))。
          test_channel_variation: 可选, 对每个变体各出一档 (None -> 只 'raw')。
        返回 {head_name: {变体标签: {'accuracy','correct','total'}}}。
        '''
        from torch.utils.data import DataLoader
        from module.metrics import classification_metrics_from_confusion
        from module.data.channel_variation import ChannelVariationDataset, normalize_channel_variation
        if not self._is_main_process():
            return None
        if not getattr(self.model, 'probe_heads', None) or len(self.model.probe_heads) == 0:
            self.load_probes(names=names)

        base_test = self._prepare_test_dataset(test_file)
        collator = self._build_collator(base_test)
        seed = self.config.get('channel_variation_seed', 12345)
        bs = batch_size or self.config.get('eval_batch_size', self.config['batch_size'])
        _, variants = normalize_channel_variation(test_channel_variation)
        variant_sets = ({'raw': base_test} if variants is None else
                        {label: ChannelVariationDataset(base_test, single, seed=seed)
                         for label, single in self._iter_separate_specs(variants)})

        if self.config.get('device') is not None:
            device = torch.device(self.config['device'])
        elif torch.cuda.is_available():
            device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")
        else:
            device = torch.device('cpu')
        self.model.to(device)
        was_training = self.model.training
        self.model.eval()

        results = {}
        with torch.inference_mode():
            for pi, meta in enumerate(self.model.probe_meta):
                results[meta['name']] = {}
                for vlabel, vds in variant_sets.items():
                    dl = DataLoader(vds, batch_size=bs, collate_fn=collator, shuffle=False,
                                    num_workers=self.config.get('dataloader_num_workers', 4))
                    n_classes = int(meta['num_classes'])
                    confusion = torch.zeros((n_classes, n_classes), dtype=torch.long)
                    for batch in dl:
                        pred, target = self.model.eval_probe(
                            pi, self._move_batch_to_device(batch, device), return_predictions=True)
                        if target.numel() == 0:
                            continue
                        encoded = (target.to(torch.long) * n_classes + pred.to(torch.long)).detach().cpu()
                        confusion += torch.bincount(encoded, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
                    summary = classification_metrics_from_confusion(confusion.tolist())
                    results[meta['name']][vlabel] = dict(
                        **summary,
                        confusion_matrix=confusion.tolist(),
                    )
        if was_training:
            self.model.train()
        for name, accs in results.items():
            print(f"[probe test] {name}: " +
                  ", ".join(
                      f"{v}=acc{d['accuracy']:.4f}/macroF1{d['macro_f1']:.4f}(n{d['total']})"
                      for v, d in accs.items()
                  ), flush=True)
        return results

    @staticmethod
    def _iter_separate_specs(variants):
        '''separate 模式逐个产出 (标签, 单 spec variants)。list -> 每个 spec; dict -> 按 index 对齐各 key。'''
        from module.data.channel_variation import variant_label
        if isinstance(variants, list):
            for i, spec in enumerate(variants):
                yield variant_label(spec, i), [spec]
        elif isinstance(variants, dict):
            n = max((len(v) for v in variants.values()), default=0)
            for i in range(n):
                single = {k: ([v[i]] if i < len(v) else ['raw']) for k, v in variants.items()}
                yield f"variant_{i}", single

    # def evaluate(self) -> Dict[str, float]:
    #     """评估模型"""
    #     return self.trainer.evaluate()

    # def extract(self, inputs: torch.Tensor) -> torch.Tensor:
    #     """提取特征"""
    #     raise NotImplementedError("FeatureExtractor 已移除；如需导出特征，请基于当前模型前向路径单独实现。")

    # def save_model(self, path: str):
    #     """保存模型"""
    #     self.trainer.save_model(path)

    # def load_model(self, path: str):
    #     """加载模型"""
    #     state_dict = torch.load(path, map_location=self.device)
    #     self.model.load_state_dict(state_dict)
    #     print(f"Model loaded from {path}")


    def load_model(self, path):
        state_dict = torch.load(path)
        self.model.load_state_dict(state_dict)
        print(f"Model loaded from {path}")


# if __name__ == '__main__':
#     pipe = Pipeline()
#     config = dict(
#         task_name=TaskName.DUAL_TASK,
#         dataset_name=DatasetName.widar3,
#         batch_size=32,
#         epochs=100,
#         train_file = 'widar3_indomain_tiny',

#     )
#     pipe.train(config)
