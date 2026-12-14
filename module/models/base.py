import torch.nn as nn
from abc import abstractmethod
from transformers import EvalPrediction
from typing import Dict, NamedTuple
import torch
from transformers import PreTrainedModel
# from transformers import PreTrainedModel
from einops import repeat
from module.datasets_info import (
    INITIAL_NORM_GLOBAL,
    INITIAL_NORM_CHRONOS_IN,
    INITIAL_NORM_LN,
    resolve_initial_norm,
)
from module.normalization.initial_norm import INITIAL_NORM_IDENTITY, INITIAL_NORM_DA, resolve_initial_norm_config

class EvalOutput(NamedTuple):
    loss: torch.Tensor
    output: torch.Tensor
    labels: torch.Tensor

'''
抽象类，定义要写的接口的，然后减少爆红
'''
class BaseModel(nn.Module):

    '''
    子类必须实现的一些方法
    加上@abstractmethod
    或者raise NotImplementedError
    两者都行，前者强制，ide会报错，后者弱一些
    '''
    def __init__(self,
                #  patch_size,
                 ):
        super().__init__()
        self.initial_norm = INITIAL_NORM_GLOBAL

    def _set_initial_norm(self, initial_norm=None):
        self.initial_norm_config = resolve_initial_norm_config(initial_norm=initial_norm)
        self.initial_norm = self.initial_norm_config["name"]
        self.use_initial_IN = self.initial_norm == INITIAL_NORM_CHRONOS_IN

    # @abstractmethod
    # def _data_collator(features) -> tuple:
    #     '''
    #     input: list, 每个元素就是一个tuple，里面包含了dataset的返回
    #     配合dataset
    #     要么dataset返回字典形式，（同时model中处理也要改）
    #     要么就自定义这个。
    #     就是
    #     '''
    #     pass

    '''
    chronos中使用的，基本上就是IN
    chronos 在最后的预测头，会用这个，别说，好像还挺有道理的，消除量纲的影响
    '''
    def chronos_IN(self, x, loc_scale=None, eps=1e-5, use_arcsinh=True):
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

    def reverse_chronos_IN(self, x, loc_scale: tuple[torch.Tensor, torch.Tensor], use_arcsinh=True):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        loc, scale = loc_scale
        while loc.dim() < x.dim():
            loc = loc.unsqueeze(-1)
            scale = scale.unsqueeze(-1)

        if use_arcsinh:
            x = torch.sinh(x)
        x = x * scale + loc
        return x.to(orig_dtype)

    # 兼容旧命名
    def initial_IN(self, x, loc_scale=None, eps=1e-5, use_arcsinh=True):
        return self.chronos_IN(x, loc_scale=loc_scale, eps=eps, use_arcsinh=use_arcsinh)

    def reverse_IN(self, x, loc_scale: tuple[torch.Tensor, torch.Tensor], use_arcsinh=True):
        return self.reverse_chronos_IN(x, loc_scale, use_arcsinh=use_arcsinh)

    '''
    不过考虑到自己的数据的多通道特性，怀疑还是LN, 更加适合一点。。。
    standardlization 无非就是全局LN
    然后Reverse还是加上
    '''
    @staticmethod
    def _grouped_mean_std(x_float, group_ids, eps):
        '''
        向量化的分组(group_ids) NaN-aware 均值/标准差, 返回 (loc, scale), 形状 [N,1], 组内常数。
        语义与原 `initial_LN` 2D 循环逐位等价 (max|diff|~1e-6):
          - loc   = nanmean(组内全部元素), 全 NaN 组 -> 0.0
          - scale = sqrt(nanmean((x-loc)^2)), 全 NaN 组 -> 1.0, 再把 ==0 的置 eps
        两遍法 (先 mean 再 (x-mean)^2) 与原循环用同一公式, 避免 E[x^2]-E[x]^2 的 fp 误差。
        '''
        N = x_float.shape[0]
        gid = group_ids.long()
        G = int(gid.max().item()) + 1 if N > 0 else 0
        valid = torch.isnan(x_float).logical_not()
        safe = torch.where(valid, x_float, torch.zeros_like(x_float))

        row_sum = safe.sum(dim=1)                       # [N]
        row_cnt = valid.sum(dim=1).to(x_float.dtype)    # [N]
        g_sum = torch.zeros(G, dtype=x_float.dtype, device=x_float.device).index_add_(0, gid, row_sum)
        g_cnt = torch.zeros(G, dtype=x_float.dtype, device=x_float.device).index_add_(0, gid, row_cnt)
        g_mean = torch.nan_to_num(g_sum / g_cnt, nan=0.0)          # 全 NaN 组 (cnt=0) -> 0.0

        # 第二遍: (x - group_mean)^2 的分组 nanmean
        # 注意必须用 where 把无效位直接置 0, 不能 *(valid) —— NaN*0 仍是 NaN, 会污染 g_sq。
        centered = torch.where(valid, x_float - g_mean[gid].unsqueeze(1), torch.zeros_like(x_float))
        row_sq = centered.square().sum(dim=1)                      # [N]
        g_sq = torch.zeros(G, dtype=x_float.dtype, device=x_float.device).index_add_(0, gid, row_sq)
        g_scale = torch.nan_to_num((g_sq / g_cnt).sqrt(), nan=1.0)  # 全 NaN 组 -> 1.0
        g_scale = torch.where(g_scale == 0, torch.as_tensor(eps, dtype=x_float.dtype, device=x_float.device), g_scale)

        loc = g_mean[gid].unsqueeze(1)
        scale = g_scale[gid].unsqueeze(1)
        return loc, scale

    def initial_LN(self, x, loc_scale=None, eps=1e-6, group_ids=None):
        orig_dtype = x.dtype
        if loc_scale is None:
            if x.dim() == 3:
                loc = torch.nan_to_num(torch.nanmean(x, dim=[1, 2], keepdim=True), nan=0.0)
                scale = torch.nan_to_num((x - loc).square().nanmean(dim=[1, 2], keepdim=True).sqrt(), nan=1.0)
            elif x.dim() == 2:
                if group_ids is None:
                    raise ValueError("LN initial_norm for flattened 2D inputs requires group_ids")
                # 向量化的 per-group LN: 用 index_add 在 group 维做分段归约, 替代原先的
                # `for gid in group_ids.unique(): ...` Python 循环 (O(batch) 次迭代, 每次 ~5 个
                # 小 kernel, batch=48 实测 ~47ms / batch=72 ~64ms, 占整步 20%+; 向量化后 <1ms,
                # 数值与循环版逐位一致 (max|diff|~1e-6, NaN 语义一并保持)。
                loc, scale = self._grouped_mean_std(x.to(torch.float32), group_ids, eps)
            else:
                raise ValueError(f"LN initial_norm expects 2D or 3D input, got shape {tuple(x.shape)}")
            scale = torch.where(scale == 0, eps, scale)
        else:
            loc, scale = loc_scale
        scaled_x = (x - loc.to(dtype=x.dtype)) / scale.to(dtype=x.dtype)
        return scaled_x.to(orig_dtype), (loc, scale)

    def reverse_LN(self, x, loc_scale: tuple[torch.Tensor, torch.Tensor]):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        loc, scale = loc_scale
        while loc.dim() < x.dim():
            loc = loc.unsqueeze(-1)
            scale = scale.unsqueeze(-1)
        x = x * scale + loc
        return x.to(orig_dtype)

    def initial_DA_norm(self, x, loc_scale=None, eps=1e-6, group_ids=None, subcarrier_num=None):
        orig_dtype = x.dtype
        if subcarrier_num is None:
            subcarrier_num = self.initial_norm_config.get("subcarrier_num")
        if not subcarrier_num:
            raise ValueError("device_antenna_norm requires subcarrier_num, e.g. {'name': 'device_antenna_norm', 'subcarrier_num': 3}")

        if loc_scale is None:
            if x.dim() == 2 and group_ids is not None:
                loc = torch.empty(x.shape[0], 1, dtype=torch.float32, device=x.device)
                scale = torch.empty(x.shape[0], 1, dtype=torch.float32, device=x.device)
                x_float = x.to(torch.float32)
                for gid in group_ids.unique(sorted=True):
                    mask = group_ids == gid
                    group_x = x_float[mask]
                    group_len = group_x.shape[0]
                    if group_len % subcarrier_num != 0:
                        raise ValueError(
                            f"device_antenna_norm: group {int(gid)} has {group_len} channels, "
                            f"not divisible by subcarrier_num={subcarrier_num}. "
                            f"This norm assumes channels are ordered as [device/antenna..., subcarrier]."
                        )
                    group_x = group_x.view(group_len // subcarrier_num, subcarrier_num, -1)
                    valid = group_x.isnan().logical_not()
                    safe = torch.where(valid, group_x, torch.zeros_like(group_x))
                    count = valid.sum(dim=(-2, -1)).clamp(min=1.0)
                    group_loc = safe.sum(dim=(-2, -1)) / count
                    group_var = ((safe - group_loc[..., None, None]).square() * valid).sum(dim=(-2, -1)) / count
                    group_scale = group_var.clamp(min=0.0).sqrt().clamp(min=eps)
                    group_loc = group_loc[:, None, None].expand_as(group_x).reshape(group_len, -1)
                    group_scale = group_scale[:, None, None].expand_as(group_x).reshape(group_len, -1)
                    loc[mask] = torch.nan_to_num(group_loc[:, :1], nan=0.0)
                    scale[mask] = torch.nan_to_num(group_scale[:, :1], nan=1.0)
            else:
                raise ValueError("device_antenna_norm currently requires 2D flattened input with group_ids")
        else:
            loc, scale = loc_scale

        scaled_x = (x - loc.to(dtype=x.dtype)) / scale.to(dtype=x.dtype)
        return scaled_x.to(orig_dtype), (loc, scale)

    def reverse_DA_norm(self, x, loc_scale: tuple[torch.Tensor, torch.Tensor]):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        loc, scale = loc_scale
        while loc.dim() < x.dim():
            loc = loc.unsqueeze(-1)
            scale = scale.unsqueeze(-1)
        x = x * scale + loc
        return x.to(orig_dtype)

    def apply_initial_norm(self, x, loc_scale=None, *, group_ids=None, timestamps=None):
        if getattr(self, "input_mc", False):
            # 滑窗背景减除 (温和运动中心化): x − moving_mean(x, win)。静态多径/环境渲染≈慢变分量被减掉,
            # 但不像一阶差分那样按频率放大噪声 (平坦 ~低频高通)。NaN-aware: valid-count 法, NaN 位置保持 NaN。
            assert not getattr(self, "input_diff", False), "input_mc 与 input_diff 互斥"
            import torch.nn.functional as _F
            win = int(getattr(self, "mc_win", 100))
            k = win if win % 2 == 1 else win + 1
            valid = ~torch.isnan(x)
            safe = torch.where(valid, x, torch.zeros_like(x))
            num = _F.avg_pool1d(safe.unsqueeze(1).float(), k, stride=1, padding=k // 2, count_include_pad=False).squeeze(1)
            den = _F.avg_pool1d(valid.unsqueeze(1).float(), k, stride=1, padding=k // 2, count_include_pad=False).squeeze(1)
            mu = (num / den.clamp(min=1e-6)).to(x.dtype)
            x = torch.where(valid, x - mu, x)
        if getattr(self, "input_diff", False):
            # 时间一阶差分 (运动中心化): 静态多径/环境渲染≈常数 → 差分归零, 只留运动引起的变化。
            # NaN 左 padding 差分后自动多一列 NaN (real-NaN=NaN) → 下游 nan_mask 自洽; timestamps 已废弃不需对齐。
            x = x.diff(dim=-1)
        if self.initial_norm == INITIAL_NORM_CHRONOS_IN:
            return self.chronos_IN(
                x,
                loc_scale=loc_scale,
                eps=self.initial_norm_config.get("eps", 1e-5),
                use_arcsinh=self.initial_norm_config.get("use_arcsinh", True),
            )
        if self.initial_norm == INITIAL_NORM_LN:
            return self.initial_LN(
                x,
                loc_scale=loc_scale,
                eps=self.initial_norm_config.get("eps", 1e-6),
                group_ids=group_ids,
            )
        if self.initial_norm == INITIAL_NORM_DA:
            return self.initial_DA_norm(
                x,
                loc_scale=loc_scale,
                eps=self.initial_norm_config.get("eps", 1e-6),
                group_ids=group_ids,
                subcarrier_num=self.initial_norm_config.get("subcarrier_num"),
            )
        return x, None

    def reverse_initial_norm(self, x, loc_scale):
        if loc_scale is None:
            return x
        if self.initial_norm == INITIAL_NORM_CHRONOS_IN:
            return self.reverse_chronos_IN(
                x,
                loc_scale,
                use_arcsinh=self.initial_norm_config.get("use_arcsinh", True),
            )
        if self.initial_norm == INITIAL_NORM_LN:
            return self.reverse_LN(x, loc_scale)
        if self.initial_norm == INITIAL_NORM_DA:
            return self.reverse_DA_norm(x, loc_scale)
        return x

    @staticmethod
    def _norm_stats_from_loc_scale(loc_scale):
        '''
        把 apply_initial_norm 返回的 (loc, scale) 拼成 per-channel 统计量 [combined_bs, 2],
        供分类头 concat (IN/LN/DA 的 loc/scale 都是 [combined_bs, 1])。
        没有 model-side norm (global/none) 时返回 None。
        '''
        if loc_scale is None:
            return None
        loc, scale = loc_scale
        return torch.cat([loc, scale], dim=-1)

    def freeze_encoder(self, freeze_recon=True, skip_recon=True):
        '''
        冻结 encoder (可选连同 recon_head), 只训练分类头 —— linear probing / head-probe。
        配合 cls_path_no_grad=True: 分类梯度本就到不了 encoder, 这里进一步保证 encoder 不被任何梯度(含重构)更新,
        且 skip_recon=True 时直接跳过重构前向, 省一半算量。
        前提: 模型已用 fit(pretrained_model_path=...) 或 checkpoint= 载入了一个预训练 encoder。
        '''
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        encoder_frontend = getattr(self, 'subcarrier_tokenizer', None)
        if encoder_frontend is not None:
            for p in encoder_frontend.parameters():
                p.requires_grad_(False)
            encoder_frontend.eval()
        # ``Trainer`` calls ``model.train()`` at the start of every training
        # loop.  Calling encoder.eval() only here is therefore insufficient:
        # nn.Module.train() recursively switches the frozen encoder (and its
        # Dropout layers) back to training mode.  Remember the stronger
        # freeze contract so train() can keep frozen features deterministic.
        self._keep_frozen_encoder_eval = True
        self.encoder.eval()
        if freeze_recon and getattr(self, 'recon_head', None) is not None:
            for p in self.recon_head.parameters():
                p.requires_grad_(False)
        self.skip_recon = skip_recon

    def unfreeze_encoder(self):
        '''解冻 encoder + recon_head, 恢复全量训练 (full finetuning)。'''
        self._keep_frozen_encoder_eval = False
        for p in self.encoder.parameters():
            p.requires_grad_(True)
        encoder_frontend = getattr(self, 'subcarrier_tokenizer', None)
        if encoder_frontend is not None:
            for p in encoder_frontend.parameters():
                p.requires_grad_(True)
            encoder_frontend.train()
        self.encoder.train()
        if getattr(self, 'recon_head', None) is not None:
            for p in self.recon_head.parameters():
                p.requires_grad_(True)
        self.skip_recon = False

    def train(self, mode=True):
        """Set model mode while preserving the frozen-encoder contract.

        PyTorch recursively propagates ``train(mode)`` to every child module.
        A linear probe needs its task head in train mode but its frozen encoder
        in eval mode; otherwise encoder Dropout makes train-time features differ
        from validation features even under ``torch.no_grad()``.
        """
        super().train(mode)
        if mode and getattr(self, '_keep_frozen_encoder_eval', False):
            self.encoder.eval()
            encoder_frontend = getattr(self, 'subcarrier_tokenizer', None)
            if encoder_frontend is not None:
                encoder_frontend.eval()
        return self

    '''
    通用的patch预处理
    需要考虑，向chorons那样的变长处理了。。。
    '''
    def _prepare_input_old(self,
                       inputs,
                       patch_size,
                       return_group_ids=False
                       ):
        '''
        动态获取设备（从输入数据）这个是交给Trainer的
        包含patch, 以及掩膜操作
        inputs: [bs, multivariate_num, seq_len] 输入的shape
        return_group_ids: multivariate的编号，控制cross_attention的
        '''
        bs, multivariate_num, seq_len = inputs.shape

        inputs = inputs.view(-1, seq_len)  # 先全部合并到batch去
        # 对该batch 进行填充。。。因为可能全部放在内存，要不放在dataset中？
        if seq_len % self.patch_size != 0:  # 前面填充
            pad_len = self.patch_size - seq_len % self.patch_size
            inputs = torch.cat((torch.zeros(inputs.shape[0], pad_len, device=inputs.device), inputs), dim=1)

        # patch_num = inputs.shape[-1] // patch_size
        patched_inputs = inputs.view(inputs.shape[0], -1, patch_size)  # [bs*m_num, patch_num, patch_size]

        if return_group_ids:
            group_ids = torch.arange(bs, dtype=torch.long, device=inputs.device)
            group_ids = repeat(group_ids, "m -> m p", p=multivariate_num).flatten()
        else:
            group_ids = None

        return patched_inputs, group_ids

    def _prepare_input_v1(self,
                       inputs,
                       patch_size,
                       ):
        '''
        动态获取设备（从输入数据）这个是交给Trainer的
        包含patch, 以及掩膜操作
        inputs: [combined_bs, seq_len] 输入的shape
        '''
        combined_bs, seq_len = inputs.shape

        # 对该batch 进行填充。。。因为可能全部放在内存，要不放在dataset中？
        if seq_len % self.patch_size != 0:  # 前面填充
            pad_len = self.patch_size - seq_len % self.patch_size
            inputs = torch.cat((torch.zeros(inputs.shape[0], pad_len, device=inputs.device), inputs), dim=1)
        # patch_num = inputs.shape[-1] // patch_size
        patched_inputs = inputs.view(combined_bs, -1, patch_size)  # [bs*m_num, patch_num, patch_size]

        return patched_inputs

    def _prepare_input_v1_folded(self,
                       inputs,
                       patch_size,
                       S,
                       ):
        '''
        子载波折叠 (concat, Layout A): token 从 (device,antenna,subcarrier) 变为 (device,antenna), S 折进每个 token 特征维。
        inputs: [combined_bs = B*D*A*S, seq_len], S 为最内层 (widar3 row-major: device 外层, subcarrier 内层)。
        与 _prepare_input_v1 用同样的时间维左侧零填充。返回 [B*D*A, patch_num, S*patch_size]。
        '''
        n_chan, seq_len = inputs.shape
        assert n_chan % S == 0, f"channels {n_chan} 不能被 subcarrier_num S={S} 整除"
        da = n_chan // S

        if seq_len % patch_size != 0:  # 前面填充, 与 _prepare_input_v1 一致
            pad_len = patch_size - seq_len % patch_size
            inputs = torch.cat((torch.zeros(n_chan, pad_len, device=inputs.device, dtype=inputs.dtype), inputs), dim=1)
            seq_len = inputs.shape[1]

        p = seq_len // patch_size
        # [da, S, p, patch_size] -> [da, p, S, patch_size] -> [da, p, S*patch_size]
        return inputs.view(da, S, p, patch_size).permute(0, 2, 1, 3).reshape(da, p, S * patch_size)

    '''
    为大规模合并数据集准备的，相比上面要做更多的处理

    '''
    def _prepare_input_v2(
            self,
            context:torch.Tensor,
            patch_size,
            timestamps,  # us 单位的时间戳
                        ):
        '''
        batch_context: [bs, seq_len]， 里面包含了空，表示确实不存在
        group_ids: [bs]
        '''

        if context.shape[-1] % patch_size != 0:  # 前面填充
            pad_len = patch_size - context.shape[-1] % patch_size
            padding = torch.full((*context.shape[:-1], pad_len), torch.nan, dtype=context.dtype, device=context.device)
            context = torch.cat((padding, context), dim=-1)

        context_mask = torch.isnan(context).logical_not().to(context.dtype)  # 标注真正的数据, 重构时通过这个取数据集
        patched_context = context.view(context.shape[0], -1, patch_size)
        patched_mask = context_mask.view(context_mask.shape[0], -1, patch_size)
        patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)  # 去掉0，现有patch_mask就够了。

        # 接下来就是给 attention的掩膜了， 涉及到上面的mask, 和新生成的 mask的组合，交给外层
        attention_mask = patched_mask.sum(dim=-1) > 0   # 至少有一个可见

        # patch_len =

        '''
        chronos中的，只是按照样本点来的。。。然后它是预测，使用的是负数，最后一个是时间戳为0. 与future区分开
        考虑到我可能也会用预测，所以也用负数
        nan的地方会屏蔽，用0也无所谓
        但是它这个时间点，压根也不是考虑采样率的，纯粹是为了区分past和future的么？
        而且在我这，最终采样率都是压缩到200左右了。。都差不多。。。
        '''
        # timestamps = torch.
        # context_time_enc = 1
        # patched_timestamp = timestamps.view(timestamps.shape[0], -1, patch_size)

        return patched_context, attention_mask, patched_mask

    def _prepare_input_v2_folded(self, context, patch_size, timestamps, S):
        '''
        v2 NaN-aware 子载波折叠 (exp1 在 v2 上的对应): 在 _prepare_input_v2 基础上把 S 折进每个 token 特征维。
        context: [combined_bs = (...)*S, seq_len], S 最内层 (row-major device->antenna->subcarrier)。
        返回 (folded_context [da,p,S*ps], folded_attn [da,p], folded_mask [da,p,S*ps])。
        同一 (device,antenna) 的 S 条子载波共享 NaN 时间模式, 故 mask 折叠 / attention 取 OR 都精确。
        '''
        pc, attn, pmask = self._prepare_input_v2(context, patch_size, timestamps)
        if S <= 1:
            return pc, attn, pmask
        n, p, ps = pc.shape
        assert n % S == 0, f"v2 fold: channels {n} 不能被 subcarrier_num S={S} 整除"
        da = n // S
        fc = pc.view(da, S, p, ps).permute(0, 2, 1, 3).reshape(da, p, S * ps)
        fm = pmask.view(da, S, p, ps).permute(0, 2, 1, 3).reshape(da, p, S * ps)
        fa = attn.view(da, S, p).any(dim=1)
        return fc, fa, fm

    def _fold_group_aux(self, group_ids, norm_stats, S):
        '''折叠时同步把 group_ids/norm_stats 按 S 折叠 (S 最内层连续); norm_stats 可能为 None。'''
        if S <= 1:
            return group_ids, norm_stats
        group_ids = group_ids.view(-1, S)[:, 0]
        norm_stats = norm_stats.view(-1, S, 2).mean(dim=1) if norm_stats is not None else None
        return group_ids, norm_stats



    @abstractmethod
    def _prediction_step(self, batch_data) -> EvalOutput:
        '''
        评估batch_data的方法
        必须返回三个
        loss
        output
        labels： 这个可以为None
        '''
        raise NotImplementedError


    @abstractmethod
    def _compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        pass
