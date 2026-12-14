"""
掩膜策略模块

提供不同的掩膜策略用于预训练任务。

使用方式：
    from module.data.masking import PatchMasking

    masking = PatchMasking(mask_ratio=0.3)
    masked_inputs, masked_part, unmasked_part, mask_indices, unmask_indices, mask = masking(inputs, device='cuda')
"""

import torch
from abc import ABC, abstractmethod
from typing import Optional, Tuple
from core.registries import UTILS


class BaseMasking(ABC):
    """掩膜策略基类"""

    @abstractmethod
    def __call__(
        self,
        inputs: torch.Tensor,
        instance_weights: Optional[torch.Tensor] = None,
        device: str = 'cpu',
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        应用掩膜

        Args:
            inputs: [bs, patch_num, patch_size] 输入数据（已经是 patch 格式）
            instance_weights: [bs, patch_num] 注意力权重（可选）
            device: 设备

        Returns:
            masked_inputs: 掩膜后的输入
            masked_part: 被掩膜的部分
            unmasked_part: 未被掩膜的部分
            boolean_indices_masked: 掩膜区域的布尔索引
            boolean_indices_unmasked: 未掩膜区域的布尔索引
            mask: 注意力掩膜 (1=保留, 0=移除)
        """
        pass

@UTILS.register_module('PatchMasking')
class PatchMasking(BaseMasking):
    """
    Patch 级别的随机掩膜（默认策略）

    参考自其他项目的实现，简化版本：
    1. 随机生成噪声
    2. 对噪声排序
    3. 选择 mask_ratio 比例的 patch 进行掩膜
    """

    def __init__(self, mask_ratio: float = 0.3):
        """
        Args:
            mask_ratio: 掩膜比例
        """
        self.mask_ratio = mask_ratio

    def __call__(self, inputs, masking=None, device='cpu'):
        '''
        inputs : [bs, patch_num, patch_dim]
        masking: [bs, patch_num], 1/True 表示有效 patch，0/False 表示 NaN patch
                 NaN patch 不参与随机 mask 分割，始终视作 unmasked
        '''
        bs, patch_num, patch_dim = inputs.shape

        # len_keep 基于有效 patch 数量计算
        if masking is None:
            valid_num = torch.full((bs,), patch_num, device=device)
        else:
            valid_mask = masking.to(device=device, dtype=torch.bool)
            if valid_mask.shape != (bs, patch_num):
                raise ValueError(f"masking shape should be {(bs, patch_num)}, got {tuple(valid_mask.shape)}")
            valid_num = valid_mask.sum(dim=1)

        valid_num_for_mask = valid_num.min()
        len_keep = (valid_num_for_mask.float() * (1 - self.mask_ratio)).long()

        # 随机排序，NaN patch 排到最后（不参与 mask 分割）
        noise = torch.rand(bs, patch_num, device=device)
        if masking is not None:
            noise = noise.masked_fill(~valid_mask, float('inf'))
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)

        # 前 len_keep 个有效 patch 保留，len_keep之后到 valid_num_for_mask 的有效 patch 被 mask；其余有效patch和NaN都只作为保留上下文
        keep_rank = torch.arange(patch_num, device=device).unsqueeze(0).expand(bs, -1)
        shuffled_active = keep_rank < valid_num_for_mask
        shuffled_keep = keep_rank < len_keep
        active_indices = torch.gather(shuffled_active, dim=1, index=ids_restore)
        keep_indices_for_loss = torch.gather(shuffled_keep, dim=1, index=ids_restore)
        mask_indices_for_loss = active_indices & ~keep_indices_for_loss

        # attention/encoder 使用的 mask: 1=保留上下文, 0=被重构mask；NaN patch 保留给外层处理
        mask = keep_indices_for_loss.float()
        if masking is not None:
            mask = mask.masked_fill(~valid_mask, 1.0)
            keep_indices_for_loss = keep_indices_for_loss & valid_mask

        boolean_indices_masked = mask_indices_for_loss.unsqueeze(2).expand(-1, -1, patch_dim)
        boolean_indices_unmasked = keep_indices_for_loss.unsqueeze(2).expand(-1, -1, patch_dim)

        masked_inputs = inputs * mask.unsqueeze(-1).to(dtype=inputs.dtype)
        masked_part = inputs[boolean_indices_masked].view(bs, -1)
        unmasked_part = inputs[boolean_indices_unmasked].view(bs, -1)

        return masked_inputs, masked_part, unmasked_part, boolean_indices_masked, boolean_indices_unmasked, mask

@UTILS.register_module('AttentionBasedMasking')
class AttentionBasedMasking(BaseMasking):
    """
    基于注意力权重的掩膜策略

    选择注意力权重最高的 patch 进行掩膜
    """

    def __init__(self, masking_ratio: float = 0.15, ratio_highest_attention: float = 0.5):
        self.masking_ratio = masking_ratio
        self.ratio_highest_attention = ratio_highest_attention

    def __call__(self, inputs, instance_weights=None):
        import math
        bs, seq_len, seq_dim = inputs.shape

        _, index = instance_weights.topk(
            int(math.ceil(self.ratio_highest_attention * seq_len))
        )

        chosen_masking_num = int(math.ceil(self.masking_ratio * seq_len))
        indices = torch.rand(bs, index.shape[1]).argsort(dim=1)[:, :chosen_masking_num].sort(dim=1)[0]

        idx_x = torch.arange(bs).view(-1, 1).repeat(1, chosen_masking_num)
        indices = index[idx_x, indices]

        boolean_indices = torch.zeros((bs, seq_len), dtype=torch.bool, device=inputs.device)
        idx_x = torch.arange(bs).repeat_interleave(chosen_masking_num).contiguous()
        idx_y = indices.flatten()
        boolean_indices[idx_x, idx_y] = True

        boolean_indices_masked = boolean_indices.unsqueeze(2).expand(-1, -1, seq_dim)
        boolean_indices_unmasked = torch.logical_not(boolean_indices_masked)

        # inputs_clone = inputs.clone().detach()
        masked_inputs = torch.where(boolean_indices_unmasked, inputs, 0.)
        # masked_part = inputs_clone[boolean_indices_masked].view(bs, -1)
        # unmasked_part = inputs_clone[boolean_indices_unmasked].view(bs, -1)
        with torch.no_grad():
            masked_part = inputs[boolean_indices_masked].view(bs, -1)
            unmasked_part = inputs[boolean_indices_unmasked].view(bs, -1)

        # mask: 1=保留，0=移除 转变为
        attention_mask_tar = (~boolean_indices).float()
        # attention_mask_tar = _expand_and_invert_time_attention_mask(attention_mask_tar, inputs.dtype)
        # attention_mask_task = torch.ones(attention_mask_tar.shape).to(inputs.device)
        # attention_mask_task = _expand_and_invert_time_attention_mask(attention_mask_task, inputs.dtype)
        return masked_inputs, masked_part, unmasked_part, boolean_indices_masked, boolean_indices_unmasked, attention_mask_tar
