"""
Base Trainer - 包含公共逻辑

所有任务的 Trainer 都继承自这个基类
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

from transformers import Trainer, TrainingArguments
from transformers import TrainerCallback, PrinterCallback, ProgressCallback
from module.data.zarr_dataset import BucketByLengthSampler

# ============================================================
# 自定义 TrainingArguments
# ============================================================

@dataclass
class CsiTrainingArguments(TrainingArguments):
    """自定义训练参数"""

    # 调试相关
    log_module_grad_norm: bool = field(default=False)
    grad_norm_module_depth: int = field(default=2)
    bucket_by_length_size: Optional[int] = field(default=None)
    eval_reconstruction_loss: bool = field(default=False)


# ============================================================
# Data Collator
# ============================================================

def csi_data_collator(features):
    """
    自定义 data collator

    将数据集返回的元组 (data, label, index) 转换为 batch tensor
    """
    data_list = [f[0] for f in features]
    label_list = [f[1] for f in features]
    index_list = [f[2] for f in features]

    data = torch.stack(data_list)
    labels = torch.stack(label_list) if isinstance(label_list[0], torch.Tensor) else torch.tensor(label_list)
    indices = torch.tensor(index_list)

    return (data, labels, indices)


# ============================================================
# 数据预处理
# ============================================================

class DataPreprocessor:
    """数据预处理工具"""

    @staticmethod
    def instance_norm(x, loc_scale=None, eps=1e-5, use_arcsinh=True):
        orig_dtype = x.dtype
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(x, dim=-1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num((x - loc).square().nanmean(dim=-1, keepdim=True).sqrt(), nan=1.0)
            scale = torch.where(scale == 0, eps, scale)
        else:
            loc, scale = loc_scale

        scaled_x = (x - loc) / scale
        if use_arcsinh:
            scaled_x = torch.arcsinh(scaled_x)

        return scaled_x.to(orig_dtype), (loc, scale)

    @staticmethod
    def reverse_instance_norm(x, loc_scale, use_arcsinh=True):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        loc, scale = loc_scale

        if use_arcsinh:
            x = torch.sinh(x)
        x = x * scale + loc

        return x.to(orig_dtype)

    @staticmethod
    def patch_and_pad(x, patch_size, device='cpu'):
        bs, seq_len = x.shape
        if seq_len % patch_size != 0:
            pad_len = patch_size - seq_len % patch_size
            x = torch.cat((torch.zeros(bs, pad_len, device=device), x), dim=1)

        patch_num = x.shape[-1] // patch_size
        patched_x = x.view(bs, patch_num, patch_size)

        return patched_x, patch_num



# class SaveConfigCallback(TrainerCallback):
#     def on_save(self, args, state, control, **kwargs):
#             """每次保存时调用"""
#             checkpoint_dir = os.path.join(args.output_dir,f"checkpoint-{state.global_step}")
#             # 保存自定义内容
#             # trainer = kwargs.get('trainer')
#             # if trainer and hasattr(trainer, 'instance_weights_all'):
#             #     torch.save(
#             #         trainer.instance_weights_all,
#             #         os.path.join(checkpoint_dir, 'instance_weights.pt')
#             #     )
#             with open(os.path.join(checkpoint_dir, 'config.json'), 'w') as f:
#                 json.dump(vars(args), f)
# ============================================================
# DDP 同步 Callback
# ============================================================

class SyncInstanceWeightsCallback(TrainerCallback):
    """
    在每个 epoch 结束时同步各卡的 instance_weights_all。

    原理：
    1. epoch 开始前拍快照 (snapshot)
    2. epoch 内各卡独立更新自己处理的样本（DistributedSampler 保证不重叠）
    3. epoch 结束时计算 delta = 当前值 - 快照
    4. all_reduce(delta, SUM) 汇总所有卡的更新
    5. 新值 = snapshot + aggregated_delta

    因为各卡处理的样本互不重叠，delta 的非零位置不会冲突，SUM 等价于合并。
    """

    def _get_real_model(self, model=None, **kwargs):
        """获取真实模型（DDP 包装后在 .module 里）"""
        if model is None:
            model = kwargs.get('model')
        if model is None:
            return None
        return model.module if hasattr(model, 'module') else model

    # def on_epoch_begin(self, args, state, control, model=None, **kwargs):
    #     """epoch 开始：拍快照"""
    #     if not dist.is_initialized():
    #         return
    #     real_model = self._get_real_model(model, **kwargs)
    #     if real_model is not None and hasattr(real_model, 'instance_weights_all'):
    #         self._snapshot = real_model.instance_weights_all.clone().to(real_model.instance_weights_all.device)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        """epoch 结束：计算 delta 并 all_reduce 同步"""
        if not dist.is_initialized():
            return
        real_model = self._get_real_model(model, **kwargs)
        if real_model is None or not hasattr(real_model, 'instance_weights_all'):
            return
        if not hasattr(self, '_snapshot'):
            return

        weights = real_model.instance_weights_all
        # 计算本卡的更新量
        # delta = weights - self._snapshot
        # # 汇总所有卡的更新（非重叠，所以 SUM 就是合并）
        # dist.all_reduce(delta, op=dist.ReduceOp.SUM)
        # # 应用汇总后的更新
        # real_model.instance_weights_all = self._snapshot + delta

        # del self._snapshot
        dist.all_reduce(weights, op=dist.ReduceOp.SUM)
        real_model.instance_weights_all = weights


# 格式化输出
class FormatMetricsCallback(ProgressCallback):
    def _format_value(self, key, value):
        if not isinstance(value, (int, float)):
            return value
        if key == "grad_norm" or key.startswith("grad_norm/"):
            return f"{value:.4f}"
        if key == "learning_rate":
            return f"{value:.2e}"
        if key.endswith("loss") or key == "loss":
            return f"{value:.4f}"
        if key == "epoch":
            return f"{value:.2f}"
        if key.startswith("eval_"):
            return f"{value:.4f}"
        return value

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_local_process_zero or logs is None:
            return

        # 过滤: total_flos; 以及探针 acc 键 (eval_probe_*_acc) —— 它们已在控制台另渲染成对齐表格, 不再挤进 dict 行刷屏
        logs = {k: v for k, v in logs.items() if k != "total_flos" and "_probe_" not in k}
        formatted = {key: self._format_value(key, value) for key, value in logs.items()}
        if self.training_bar is not None:
            self.training_bar.write(str(formatted))
        else:
            print(formatted)


class EpisodeEpochCallback(TrainerCallback):
    '''每 epoch 开始把递增 epoch 传给 EpisodeBatchSampler → 跨 epoch 重新洗牌 (不依赖 accelerate 是否转发 set_epoch)。
    非 episode 运行 (trainer._episode_sampler 未设) → no-op。'''

    def __init__(self, trainer):
        self._trainer = trainer
        self._ep = 0

    def on_epoch_begin(self, args, state, control, **kwargs):
        sampler = getattr(self._trainer, "_episode_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self._ep)
        self._ep += 1


class RuntimeStepScheduleCallback(TrainerCallback):
    """让断点续训采用本次运行的日志/评估/保存间隔。

    Transformers 会从 ``trainer_state.json`` 恢复这三个字段；若本次运行
    调大了间隔，旧 checkpoint 中的值会覆盖新的 TrainingArguments，导致
    续训仍按旧频率评估。on_train_begin 发生在 checkpoint 状态加载之后，
    因而在这里以当前 args 为准即可，同时不影响 optimizer/scheduler/RNG。
    """

    def on_train_begin(self, args, state, control, **kwargs):
        changed = []
        for name in ("logging_steps", "eval_steps", "save_steps"):
            runtime_value = getattr(args, name, None)
            if runtime_value is None:
                continue
            checkpoint_value = getattr(state, name, None)
            if checkpoint_value != runtime_value:
                changed.append(f"{name}:{checkpoint_value}->{runtime_value}")
                setattr(state, name, runtime_value)
        if changed and state.is_local_process_zero:
            print(f"[resume schedule] runtime intervals applied: {', '.join(changed)}", flush=True)


class PlannedStopCallback(TrainerCallback):
    """在完整训练日程的指定 step 做一次可恢复的计划停机。

    这与把 ``max_steps`` 改小不同：Trainer 仍按正式 epoch 数构造 optimizer
    和 scheduler，只在目标 step 请求 log/eval/save 后退出。门禁通过时可从该
    checkpoint 恢复，因此早期诊断和正式运行使用完全相同的 LR 轨迹。
    """

    def __init__(self, stop_after_steps, *, evaluate_on_stop=True):
        stop_after_steps = int(stop_after_steps)
        if stop_after_steps <= 0:
            raise ValueError("stop_after_steps must be a positive integer")
        self.stop_after_steps = stop_after_steps
        self.evaluate_on_stop = bool(evaluate_on_stop)
        self._triggered = False

    def on_step_end(self, args, state, control, **kwargs):
        if self._triggered or state.global_step < self.stop_after_steps:
            return control
        self._triggered = True
        control.should_log = True
        control.should_evaluate = self.evaluate_on_stop
        control.should_save = True
        control.should_training_stop = True
        if state.is_local_process_zero:
            print(
                f"[planned stop] step={state.global_step}: forcing log/"
                f"{'eval/' if self.evaluate_on_stop else ''}save for scientific-health gate",
                flush=True,
            )
        return control


class DatasetEpochCallback(TrainerCallback):
    """把 HF 当前 epoch 写入支持 ``set_epoch`` 的训练数据包装器。

    动态 channel mask 使用 multiprocessing shared epoch，因此这个写入会被
    persistent workers 立即观察到。恢复 checkpoint 时 ``state.epoch`` 已由 HF
    载入，故首个恢复 epoch 不会错误地从 0 重新开始。
    """

    def __init__(self, trainer):
        self._trainer = trainer

    @staticmethod
    def _find_set_epoch(dataset):
        seen = set()
        cur = dataset
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if hasattr(cur, 'set_epoch'):
                return cur
            cur = getattr(cur, 'base_dataset', None)
        return None

    def on_epoch_begin(self, args, state, control, **kwargs):
        dataset = self._find_set_epoch(getattr(self._trainer, 'train_dataset', None))
        if dataset is None:
            return
        epoch = int(state.epoch or 0)
        dataset.set_epoch(epoch)
        if state.is_local_process_zero:
            print(f"[dataset epoch] set_epoch({epoch})", flush=True)


# ============================================================
# Base Trainer
# ============================================================
# 如果有需要自定义，这么搞
class CsiTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.remove_callback(PrinterCallback)
        self.remove_callback(ProgressCallback)
        self.add_callback(FormatMetricsCallback())
        self.add_callback(EpisodeEpochCallback(self))   # episode 模式下跨 epoch 重排; 否则 no-op
        self.add_callback(DatasetEpochCallback(self))   # dynamic channel mask / resume epoch 同步
        self.add_callback(RuntimeStepScheduleCallback())  # resume 后用本次 args 覆盖 checkpoint 内旧间隔
        # 直接在这里进行metric的初始化

        '''
        这个
        '''
        # self.data_collator = self.model._data_collator
        self.compute_metrics = self.model._compute_metrics
        self._last_module_grad_norms = {}
        self._last_loss_components = {}
        self._eval_loss_component_sums = {}
        self._eval_loss_component_count = 0
        # 下游探针评估集 (Pipeline 注入): 在 evaluation_loop 里算 acc → 进 output.metrics (TB + 可当 best-model 指标)
        self._probe_evals = None       # [{'name','num_classes','variants':{label: dataset}}]
        self._probe_collator = None
        self._probe_eval_bs = None

    def get_train_dataloader(self):
        '''指纹版 (Pipeline 设了 _episode_cfg): 用 EpisodeBatchSampler 组 episode batch (batch_sampler 注入)。
        其它情况退回 HF 默认 (走 _get_train_sampler 的 BucketByLengthSampler)。
        DDP("三卡点"解法): **sampler 自己按 rank 等量分片**(num_replicas/rank; drop 到整除 → 各 rank batch 数相同,
             不会 epoch 末 DDP 挂; 整 batch=整 episode 留在同 rank), 然后**直接返回原始 DataLoader, 不走
             accelerate.prepare** —— accelerate 对「无 batch_size 的 batch_sampler」会 BatchSamplerShard 再分片并要求
             even_batches=False(且偶数 batch 才不挂)。单进程(num_replicas=1)仍走 accelerate.prepare(已验证)。
             batch 上设备搬运由 HF Trainer._prepare_inputs 负责, 模型的 DDP 包装由 accelerate 在别处完成, 与 dataloader 无关。'''
        cfg = getattr(self, "_episode_cfg", None)
        if cfg is None:
            return super().get_train_dataloader()
        from torch.utils.data import DataLoader
        from module.data.episode_sampler import EpisodeBatchSampler
        if dist.is_initialized():
            num_replicas, rank = dist.get_world_size(), dist.get_rank()
        else:
            num_replicas, rank = 1, 0
        sampler = EpisodeBatchSampler(
            lengths=cfg["lengths"], sigs=cfg["sigs"],
            episode_size=cfg["episode_size"], episodes_per_batch=cfg["episodes_per_batch"],
            bucket_size=getattr(self.args, "bucket_by_length_size", None),
            shuffle=True, drop_last=True, seed=self.args.seed,
            num_replicas=num_replicas, rank=rank,             # DDP: sampler 按 rank 等量分片(见 docstring)
        )
        self._episode_sampler = sampler                       # 跨 epoch 重排由 EpisodeEpochCallback.set_epoch 驱动
        nw = self.args.dataloader_num_workers
        dl_kwargs = dict(batch_sampler=sampler, collate_fn=self.data_collator,
                         num_workers=nw, pin_memory=self.args.dataloader_pin_memory)
        if nw > 0:
            dl_kwargs["persistent_workers"] = getattr(self.args, "dataloader_persistent_workers", False)
            if nw > 1 and getattr(self.args, "dataloader_prefetch_factor", None):
                dl_kwargs["prefetch_factor"] = self.args.dataloader_prefetch_factor
        dl = DataLoader(self.train_dataset, **dl_kwargs)
        print(f"[episode] train batches={len(sampler)} num_replicas={num_replicas} rank={rank} (batch_sampler 注入)", flush=True)
        if num_replicas > 1:
            return dl                                         # 已按 rank 分片; 不让 accelerate 再分片(避免 even_batches 报错/挂)
        return self.accelerator.prepare(dl)

    def _get_train_sampler(self, train_dataset=None):
        train_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if train_dataset is None:
            return None
        if hasattr(train_dataset, "lengths"):
            # 常规 DataLoader 会在 Trainer.get_train_dataloader() 末尾交给
            # Accelerate.prepare；BatchSamplerShard 已负责按 rank 分片。这里若再让
            # BucketByLengthSampler 自行分片，DDP 会把数据集重复除以 world_size，
            # 造成 epoch/max_steps 过短。episode 路径直接返回未 prepare 的 DataLoader，
            # 因而仍在 get_train_dataloader() 中显式按 rank 分片，不受此处影响。
            return BucketByLengthSampler(
                lengths=train_dataset.lengths,
                batch_size=self.args.train_batch_size,
                bucket_size=getattr(self.args, "bucket_by_length_size", self.args.train_batch_size * 50),
                shuffle=True,
                drop_last=self.args.dataloader_drop_last,
                seed=self.args.seed,
                num_replicas=1,
                rank=0,
            )
        return super()._get_train_sampler(train_dataset)

    @staticmethod
    def _grad_module_name(param_name: str, depth: int) -> str:
        parts = param_name.split(".")
        if len(parts) <= 1:
            return parts[0]
        depth = max(1, depth)
        return ".".join(parts[: min(depth, len(parts) - 1)])

    def _compute_module_grad_norms(self) -> dict[str, float]:
        if not getattr(self.args, "log_module_grad_norm", False):
            return {}

        model = self.model.module if hasattr(self.model, "module") else self.model
        depth = getattr(self.args, "grad_norm_module_depth", 2)
        squared_norms: dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            module_name = self._grad_module_name(name, depth)
            grad_norm_sq = grad.float().norm(2).pow(2)
            if module_name in squared_norms:
                squared_norms[module_name] = squared_norms[module_name] + grad_norm_sq
            else:
                squared_norms[module_name] = grad_norm_sq

        return {
            f"grad_norm/{module_name}": norm_sq.sqrt().item()
            for module_name, norm_sq in squared_norms.items()
        }

    def create_optimizer(self):
        '''下游探针头各用自己的 lr (param group); encoder/recon/forecast 用 args.learning_rate。无探针则退回 HF 默认。'''
        if self.optimizer is not None:
            return self.optimizer
        model = self.model.module if hasattr(self.model, "module") else self.model
        probe_heads = getattr(model, "probe_heads", None)
        probe_lrs = getattr(model, "probe_lrs", None)
        if not probe_heads or not probe_lrs:
            return super().create_optimizer()
        wd = self.args.weight_decay
        probe_ids, groups = set(), []
        for i, head in enumerate(probe_heads):
            ps = [p for p in head.parameters() if p.requires_grad]
            for p in ps:
                probe_ids.add(id(p))
            if ps:
                groups.append({"params": ps, "lr": float(probe_lrs[i]), "weight_decay": wd})
        base = [p for p in model.parameters() if p.requires_grad and id(p) not in probe_ids]
        groups.insert(0, {"params": base, "lr": self.args.learning_rate, "weight_decay": wd})
        try:
            optim_cls, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, model)
        except TypeError:
            optim_cls, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        optim_kwargs.pop("lr", None)   # 各组自带 lr
        self.optimizer = optim_cls(groups, **optim_kwargs)
        print(f"[optimizer] base_lr={self.args.learning_rate} probe_lrs={list(probe_lrs)} groups={len(groups)}", flush=True)
        return self.optimizer

    def compute_loss(
        self,
        model: nn.Module,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        m = model.module if hasattr(model, "module") else model
        if hasattr(m, "current_step"):
            m.current_step = int(self.state.global_step)   # 供下游探针 start_step 门控
        outputs = model(**inputs)
        if isinstance(outputs, dict):
            loss = outputs["loss"]
            # .mean() 兜底: DataParallel(n_gpu>1) 下各卡标量 loss 会被 gather 成 [n_gpu] 向量,
            # 直接 .item() 会 "a Tensor with N elements cannot be converted to Scalar"。
            # 对单卡/DDP 的 0 维标量, .mean() 是 no-op。(注: 本模型并不支持 DataParallel, 见 Pipeline.train 的守卫)
            self._last_loss_components = {
                key: value.detach().float().mean().item()
                for key, value in outputs.items()
                if key.endswith("_loss") and key != "loss" and torch.is_tensor(value)
            }
            return (loss, outputs) if return_outputs else loss
        loss = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        self._last_loss_components = {}
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, *args, **kwargs):
        loss = super().training_step(model, inputs, *args, **kwargs)
        self._last_module_grad_norms = self._compute_module_grad_norms()
        return loss

    def log(self, logs, *args, **kwargs):
        # eval log 用 eval_loss；训练 log 用 loss
        if 'eval_loss' not in logs:
            if self._last_loss_components:
                logs.update(self._last_loss_components)
            self._last_loss_components = {}
        if self._last_module_grad_norms:
            logs.update(self._last_module_grad_norms)
        return super().log(logs, *args, **kwargs)

    '''
    这个不进行重写还不行。。。因为和训练是有差异的
    '''
    def prediction_step(self, model, inputs, prediction_loss_only=False, ignore_keys=None):
        '''
        直接调用模型里的就行, 这里的inputs是模型所有输入列表
        return
            loss, 至少要有这个，
            logits 就是输出结果
            labels 可选
            然后这两个会交给compute_metrics去进行下一步计算
        '''
        try:
            result = self.model._prediction_step(
                inputs,
                eval_reconstruction_loss=getattr(self.args, "eval_reconstruction_loss", False),
            )
        except TypeError:
            result = self.model._prediction_step(inputs)
        loss_components = None
        if len(result) == 4:
            loss, out_task, y, loss_components = result
        else:
            loss, out_task, y = result
        if loss_components:
            for key, value in loss_components.items():
                if torch.is_tensor(value):
                    value = value.detach().float().mean().item()  # .mean(): 兜底 DataParallel 的 [n_gpu] 向量
                self._eval_loss_component_sums[key] = self._eval_loss_component_sums.get(key, 0.0) + float(value)
            self._eval_loss_component_count += 1
        return (loss, out_task, y)

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix='eval'):
        self._eval_loss_component_sums = {}
        self._eval_loss_component_count = 0
        output = super().evaluation_loop(
            dataloader,
            description,
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        if self._eval_loss_component_count > 0:
            output.metrics.update({
                f"{metric_key_prefix}_{key}": value / self._eval_loss_component_count
                for key, value in self._eval_loss_component_sums.items()
            })
        # 下游探针 acc → 进 output.metrics (在 log 之前 → TB 能收 + 可当 metric_for_best_model); 主进程另渲染表格
        output.metrics.update(self._eval_probes(metric_key_prefix))
        return output

    def _eval_probes(self, metric_key_prefix='eval'):
        '''每个下游探针条目 × channel_variation 变体跑 acc。返回 {f"{prefix}_probe_{name}_{variant}_acc": acc}。
        主进程把同一组 acc 渲染成控制台对齐表格(dict 行里这些键被 FormatMetricsCallback 过滤掉, 避免重复刷屏)。'''
        probe_evals = self._probe_evals
        if not probe_evals:
            return {}
        from torch.utils.data import DataLoader
        m = self.model.module if hasattr(self.model, "module") else self.model
        dev = next(m.parameters()).device
        was_training = m.training
        m.eval()
        flat, rows, variant_labels = {}, [], []
        with torch.no_grad():
            for pi, pe in enumerate(probe_evals):
                accs = {}
                for vlabel, vds in pe["variants"].items():
                    dl = DataLoader(vds, batch_size=self._probe_eval_bs, collate_fn=self._probe_collator, shuffle=False)
                    corr = tot = 0
                    _k = int(os.environ.get("CSI_TOPK", "0") or 0)
                    if _k > 1:                       # 每变体重置 top-k / 混淆累加器
                        m._topk_hit = 0; m._topk_cm = {}
                    for batch in dl:
                        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
                        c, t = m.eval_probe(pi, batch)
                        corr += c; tot += t
                    acc = (corr / tot) if tot else float("nan")
                    accs[vlabel] = acc
                    if _k > 1 and tot and self.is_world_process_zero():
                        topk_acc = m._topk_hit / tot
                        cm = m._topk_cm; classes = set()
                        for (t_, p_) in cm: classes.add(t_); classes.add(p_)
                        f1s = []
                        for c_ in classes:
                            tp = cm.get((c_, c_), 0)
                            fp = sum(v for (tt, pp), v in cm.items() if pp == c_ and tt != c_)
                            fn = sum(v for (tt, pp), v in cm.items() if tt == c_ and pp != c_)
                            prec = tp / (tp + fp) if (tp + fp) else 0.0
                            rec = tp / (tp + fn) if (tp + fn) else 0.0
                            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
                        macro_f1 = sum(f1s) / len(f1s) if f1s else float("nan")
                        print(f"[topk] probe={pe['name']} variant={vlabel} top1={acc:.4f} top{_k}={topk_acc:.4f} macroF1={macro_f1:.4f}", flush=True)
                    flat[f"{metric_key_prefix}_probe_{pe['name']}_{vlabel}_acc"] = acc
                    if vlabel not in variant_labels:
                        variant_labels.append(vlabel)
                rows.append((pe["name"], pe.get("num_classes"), accs))
        if was_training:
            m.train()
        if self.is_world_process_zero():
            self._print_probe_table(rows, variant_labels, self.state.global_step)
        return flat

    @staticmethod
    def _print_probe_table(rows, variant_labels, step):
        tags = [f"{n}({nc})" if nc else str(n) for n, nc, _ in rows]
        w = max([len(t) for t in tags] + [6])
        head = " " * (w + 3) + " ".join(f"{v:>12}" for v in variant_labels)
        out = [f"── probe acc @ step {step} " + "─" * 8, head]
        for (name, nc, accs), tag in zip(rows, tags):
            cells = " ".join(f"{accs.get(v, float('nan')):>12.4f}" for v in variant_labels)
            out.append(f"{tag:>{w}} │ {cells}")
        print("\n".join(out), flush=True)


    # def compute_loss(self,
    #     model: nn.Module,
    #     inputs,
    #     return_outputs: bool = False,
    #     num_items_in_batch: Optional[torch.Tensor] = None,):
    #     '''
    #     训练和默认的prediction_step会调用这个
    #     '''

    #     loss, out_task = self.model(inputs)

    #     return (loss, out_task) if return_outputs else loss


# class BaseCsiTrainer(Trainer):
#     """
#     Base Trainer - 包含所有任务的公共逻辑

#     子类需要重写：
#     - compute_loss(): 计算损失
#     - prediction_step(): 预测步骤
#     - compute_metrics(): 评估指标
#     """

#     def __init__(
#         self,
#         model=None,
#         args: CsiTrainingArguments = None,
#         masking_strategy=None,
#         data_collator=None,
#         compute_metrics=None,
#         # train_dataloader=None,
#         # eval_dataloader=None,
#         **kwargs
#     ):
#         if data_collator is None:
#             data_collator = csi_data_collator

#         # 将子类的 compute_metrics 方法赋值给 self.compute_metrics
#         # 因为 Trainer 内部使用 self.compute_metrics 属性，而不是调用子类方法
#         if compute_metrics is None and hasattr(self, 'compute_metrics'):
#             compute_metrics = self.compute_metrics

#         super().__init__(model=model, args=args, data_collator=data_collator,
#                          compute_metrics=compute_metrics, **kwargs)

#         self.args: CsiTrainingArguments = args
#         self.preprocessor = DataPreprocessor()

#         # # 保存外部传入的 DataLoader，避免 Trainer 自己重新包装
#         # self._custom_train_dataloader = train_dataloader
#         # self._custom_eval_dataloader = eval_dataloader

#         # 掩膜策略
#         if masking_strategy is not None:
#             self.masking_strategy = masking_strategy
#         elif args.masking_strategy and args.masking_strategy != 'none':
#             self.masking_strategy = get_masking_strategy(
#                 strategy_name=args.masking_strategy,
#                 mask_ratio=args.masking_ratio,
#                 ratio_highest_attention=args.ratio_highest_attention,
#             )
#         else:
#             self.masking_strategy = None

#         # Instance weights（预分配 tensor，延迟初始化）
#         self.instance_weights_all: Optional[torch.Tensor] = None

#     # ============================================================
#     # DataLoader 重写 — 使用外部传入的 DataLoader
#     # ============================================================

#     # def get_train_dataloader(self):
#     #     """返回外部构建好的 train DataLoader，跳过 Trainer 的默认包装"""
#     #     if self._custom_train_dataloader is not None:
#     #         return self._custom_train_dataloader
#     #     return super().get_train_dataloader()

#     # def get_eval_dataloader(self, eval_dataset=None):
#     #     """返回外部构建好的 eval DataLoader，跳过 Trainer 的默认包装"""
#     #     if eval_dataset is None and self._custom_eval_dataloader is not None:
#     #         return self._custom_eval_dataloader
#     #     return super().get_eval_dataloader(eval_dataset)

#     # ============================================================
#     # 数据预处理
#     # ============================================================

#     def _prepare_batch(self, batch):
#         """预处理批次数据"""
#         X, y, batch_indices = batch
#         bs, multivariate_num, seq_len = X.shape

#         device = self.model.device
#         X = X.to(device)
#         y = y.to(device)
#         batch_indices = batch_indices.to(device)

#         loc_scale = None
#         if self.args.initial_norm_batch:
#             X, loc_scale = self.preprocessor.instance_norm(X)

#         X = X.view(-1, seq_len)
#         X_patched, patch_num = self.preprocessor.patch_and_pad(X, self.args.patch_size, device)

#         return X_patched, y, batch_indices, patch_num, bs, multivariate_num, loc_scale

#     def _reverse_output(self, output, loc_scale, bs, multivariate_num, patch_num):
#         """反向 Instance Normalization"""
#         if self.args.initial_norm_batch and loc_scale is not None:
#             output = output.view(bs, multivariate_num, patch_num, self.args.patch_size)
#             output = self.preprocessor.reverse_instance_norm(output, loc_scale)
#             output = output.view(-1, patch_num, self.args.patch_size)
#         return output

#     # ============================================================
#     # Instance Weights 管理
#     # ============================================================

#     def _ensure_instance_weights(self, max_index, device):
#         """确保 instance_weights_all 已初始化且足够大"""
#         if self.instance_weights_all is None:
#             self.instance_weights_all = torch.rand(
#                 max_index + 1000,
#                 self.args.multivariate_num,
#                 self.args.max_patch_num,
#                 device=device,
#                 requires_grad=False,
#             )
#         elif max_index >= self.instance_weights_all.shape[0]:
#             new_size = max_index + 1000
#             new_weights = torch.rand(
#                 new_size,
#                 self.args.multivariate_num,
#                 self.args.max_patch_num,
#                 device=device,
#                 requires_grad=False,
#             )
#             new_weights[:self.instance_weights_all.shape[0]] = self.instance_weights_all
#             self.instance_weights_all = new_weights

#     def _get_instance_weights(self, batch_indices, patch_num, device):
#         """获取 instance weights"""
#         max_index = batch_indices.max().item()
#         self._ensure_instance_weights(max_index, device)

#         weights = self.instance_weights_all[batch_indices]
#         weights = weights[:, :patch_num].reshape(-1, patch_num)
#         return weights.clone().detach()

#     def _update_instance_weights(self, batch_indices, attn, bs, multivariate_num, patch_num):
#         """更新 instance weights"""
#         new_weights = (torch.sum(attn, dim=1) - torch.diagonal(attn, offset=0, dim1=1, dim2=2))
#         new_weights = new_weights.view(bs, multivariate_num, patch_num)
#         self.instance_weights_all[batch_indices] = new_weights.detach().clone()

#     # ============================================================
#     # 掩膜操作
#     # ============================================================

#     def _apply_masking(self, X_patched, instance_weights, device):
#         """应用掩膜策略"""
#         if self.masking_strategy is not None:
#             return self.masking_strategy(X_patched, instance_weights, device)
#         else:
#             bs, patch_num, patch_dim = X_patched.shape
#             mask = torch.ones(bs, patch_num, device=device)
#             return X_patched, None, None, None, None, mask

#     # ============================================================
#     # 模型加载
#     # ============================================================

#     def _load_pretrained_encoder(self, model_path: str, freeze: bool = False):
#         """加载预训练 encoder"""
#         state_dict = torch.load(model_path, map_location=self.model.device)
#         encoder_state_dict = {k.replace('encoder.', ''): v for k, v in state_dict.items() if k.startswith('encoder.')}
#         self.model.encoder.load_state_dict(encoder_state_dict)

#         if freeze:
#             self.model.freeze_encoder()

#         print(f"Loaded pretrained encoder from {model_path}")
