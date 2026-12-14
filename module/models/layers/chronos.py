# SPDX-License-Identifier: Apache-2.0
# Portions copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# UniCSI contributors modified the Chronos-2 and Transformers layers for
# registry-based construction and hierarchical attention over CSI links.
# See NOTICE for the upstream sources.

import torch.nn as nn
import torch
from dataclasses import dataclass
from einops import rearrange
from core.registries import build_model, MODEL
from transformers.activations import ACT2FN
from transformers.utils.generic import ModelOutput

'''
还是套用chronos的那个transformer结构，主要代码看着清爽。
'''

class RoPE(nn.Module):
    """Applies rotary position embeddings (RoPE) to input tensors.
    Implementation adapted from:
    https://github.com/huggingface/transformers/blob/965cf677695dd363285831afca8cf479cf0c600c/src/transformers/models/llama/modeling_llama.py#L95
    """
    def __init__(self, dim: int, base: float = 10000):
        super().__init__()

        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        self.inv_freq: torch.Tensor  # type hint for type checker
        self.register_buffer("inv_freq", tensor=inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [bs, num_attention_heads, seq_len, head_size]
        # self.inv_freq.to(x.device)
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 since bfloat16 loses precision on long contexts
        # See https://github.com/huggingface/transformers/pull/29285
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def rotate_half(x):
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_rotary_pos_emb(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Applies Rotary Position Embedding to the query and key tensors.

        Args:
            q (`torch.Tensor`): The query tensor.
            k (`torch.Tensor`): The key tensor.
            cos (`torch.Tensor`): The cosine part of the rotary embedding.
            sin (`torch.Tensor`): The sine part of the rotary embedding.
            unsqueeze_dim (`int`, *optional*, defaults to 1):
                The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
                sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
                that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
                k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
                cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
                the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
        Returns:
            `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
        """
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (RoPE.rotate_half(q) * sin)
        k_embed = (k * cos) + (RoPE.rotate_half(k) * sin)
        return q_embed, k_embed

@dataclass
class AttentionOutput(ModelOutput):
    hidden_states: torch.Tensor | None = None
    attn_weights: torch.Tensor | None = None

@MODEL.register_module("Chronos2LayerNorm")
class Chronos2LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        """
        Construct a layernorm module in the T5 style. No bias and no subtraction of mean.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        # convert into half-precision if necessary
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)

        return self.weight * hidden_states

@MODEL.register_module("Chronos2MLP")
class MLP(nn.Module):
    def __init__(self,
                 d_model: int = 768,
                 d_ff: int = 3072,
                 dropout_rate: float = 0.1,
                 dense_act_fn: str = "relu",
                 ):
        super().__init__()
        self.wi = nn.Linear(d_model, d_ff, bias=False)
        self.wo = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.act = ACT2FN[dense_act_fn]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states

@MODEL.register_module("Chronos2FeedForward")
class FeedForward(nn.Module):
    def __init__(self,
                 is_gated_act: bool = False,
                 dropout_rate: float = 0.1,
                 MLP_config=None,
                 Norm_config=None,
                 ly_dim=0,
                 ):
        super().__init__()

        assert not is_gated_act, "gated activations are unsupported"
        self.mlp: nn.Module = build_model(MLP_config)
        self.norm = build_model(Norm_config)
        self.dropout = nn.Dropout(dropout_rate)
        self.ly_dim = ly_dim

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # 拆分，norm, 合并
        if self.ly_dim > 0:
            bs, patch_num, dim = hidden_states.shape
            forwarded_states = hidden_states.view(-1, self.ly_dim, patch_num, dim)
            forwarded_states = self.norm(forwarded_states)
            forwarded_states =  forwarded_states.view(bs, patch_num, dim)
        else:
            forwarded_states = self.norm(hidden_states)
        forwarded_states = self.mlp(forwarded_states)
        hidden_states = hidden_states + self.dropout(forwarded_states)
        return hidden_states

@MODEL.register_module("Chronos2MHA")
class MHA(nn.Module):
    """Multi-head Attention Layer"""
    def __init__(self,
                 d_model: int = 768,
                 d_kv: int = 64,
                 num_heads: int = 12,
                 dropout_rate: float = 0.1,
                 use_rope: bool = True,
                 rope_theta = 10000.0,
                 attn_implementation = 'sdpa'
                 ):
        super().__init__()
        self.d_model: int = d_model
        self.kv_proj_dim: int = d_kv
        self.n_heads: int = num_heads
        self.dropout: float = dropout_rate
        self.inner_dim: int = self.n_heads * self.kv_proj_dim


        self.q = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=False)

        self.use_rope = use_rope
        if use_rope:
            self.rope_embed = RoPE(dim=self.kv_proj_dim, base=rope_theta)

        self.attn_implementation = attn_implementation

    def _eager_attention(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager attention implementation using manual matmul.

        Args:
            query_states: [batch, n_heads, seq_len, kv_proj_dim]
            key_states: [batch, n_heads, seq_len, kv_proj_dim]
            value_states: [batch, n_heads, seq_len, kv_proj_dim]
            mask: [batch, n_heads, q_len, kv_len]

        Returns:
            attn_output: [batch, n_heads, seq_len, kv_proj_dim]
            attn_weights: [batch, n_heads, q_len, kv_len]
        """
        # Compute attention weights (no scaling - this is the original Chronos-2 implementation)
        scores = torch.matmul(query_states, key_states.transpose(3, 2))  # "bnqd,bnkd->bnqk"
        scores += mask
        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        return attn_output, attn_weights

    def _sdpa_attention(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        """SDPA attention implementation using torch.nn.functional.scaled_dot_product_attention.

        Args:
            query_states: [batch, n_heads, seq_len, kv_proj_dim]
            key_states: [batch, n_heads, seq_len, kv_proj_dim]
            value_states: [batch, n_heads, seq_len, kv_proj_dim]
            mask: [batch, n_heads, q_len, kv_len] - additive mask (0 for valid, -inf for invalid)

        Returns:
            attn_output: [batch, n_heads, seq_len, kv_proj_dim]
            attn_weights: None (SDPA doesn't return weights)
        """
        attn_output = nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            # scale=1.0,  # Match eager implementation (no scaling)  # 需要做标准缩放么? 正常是，除以sqrt(d_kv)=8, scale=0.125
        )

        '''
        关于这个scale的问题，T5风格就是不进行缩放。。。它讲这个尺度控制转移到了初始化和结构设计里
        使用pre-norm，（这个我没抛弃）
        RMSNorm, 我用的layernorm，应该比它更强势呀
        attention线性层属实还方式与普通Transformer不一样
        使用relatvie position bias
        目前来说，我这里做预训练得将它去掉。。。。，还是使用偏置
        '''

        return attn_output, None

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        encoder_states: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> AttentionOutput:
        """Multi-head attention forward pass.

        Args:
            hidden_states : Input tensor of shape [batch_size, seq_len, d_model]
            mask : Attention mask tensor of shape [batch_size, num_heads, q_len, kv_len]
            encoder_states : Encoder states for cross-attention. Defaults to None.
            position_ids : Position IDs for RoPE. Defaults to None.
            output_attentions : Whether to return attention weights. Defaults to False.

        Returns:
            AttentionOutput: Contains:
                - hidden_states : Output tensor of shape [batch_size, seq_len, d_model]
                - attn_weights : Attention weights if output_attentions=True
        """
        if self.use_rope:
            assert position_ids is not None, "position_ids must be provided when self.use_rope=True"

        # Force eager attention if output_attentions is True (only eager returns weights)
        attn_implementation = self.attn_implementation
        if output_attentions:
            attn_implementation = "eager"

        seq_length = hidden_states.shape[1]

        def shape(states: torch.Tensor) -> torch.Tensor:
            """(batch, seq_len, inner_dim) -> (batch, n_heads, seq_len, kv_proj_dim)"""
            return rearrange(states, "b s (h d) -> b h s d", h=self.n_heads, s=seq_length, d=self.kv_proj_dim)

        def unshape(states: torch.Tensor) -> torch.Tensor:
            """(batch, n_heads, seq_len, kv_proj_dim) -> (batch, seq_len, inner_dim)"""
            return rearrange(states, "b h s d -> b s (h d)", h=self.n_heads, s=seq_length, d=self.kv_proj_dim)

        # Construct query states
        query_states = shape(self.q(hidden_states))
        is_cross_attention = encoder_states is not None

        # Construct key/value states
        if is_cross_attention:
            key_states = shape(self.k(encoder_states))
            value_states = shape(self.v(encoder_states))
        else:
            key_states = shape(self.k(hidden_states))
            value_states = shape(self.v(hidden_states))
            if self.use_rope:
                cos, sin = self.rope_embed(value_states, position_ids)
                query_states, key_states = RoPE.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if attn_implementation == "sdpa":
            attn_output, attn_weights = self._sdpa_attention(query_states, key_states, value_states, mask)
        else:  # eager
            attn_output, attn_weights = self._eager_attention(query_states, key_states, value_states, mask)

        # Project attention output
        attn_output = unshape(attn_output)
        attn_output = self.o(attn_output)

        return AttentionOutput(hidden_states=attn_output, attn_weights=attn_weights if output_attentions else None)


@MODEL.register_module("TimeAttention")
class TimeAttention(nn.Module):
    def __init__(self,
                 MHA_config,
                 Norm_config,
                 dropout_rate,
                 ly_dim=0,
                 ):
        super().__init__()
        # self.self_attention = MHA(MHA_config, use_rope=True)
        # self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        # self.dropout = nn.Dropout(config.dropout_rate)
        self.norm = build_model(Norm_config)
        self.self_attention = build_model(MHA_config)
        self.dropout = nn.Dropout(dropout_rate)
        self.ly_dim=ly_dim
    def forward(
        self,
        hidden_states: torch.Tensor,  # 即使传入attention mask, 这个也还是要预处理。
        attention_mask: torch.Tensor,  # 还必须得有，0是mask, 1是有用的
        position_ids: torch.Tensor,  # 使用RoPE时必须有这个， 就是patch的编号，从0开始就行
        output_attentions: bool = False,  # 是否输出attn, 好像不输出能用另一个算法，能加快
    ) -> AttentionOutput:
        # normed_hidden_states = self.norm(hidden_states)

        # 拆分，norm, 合并
        if self.ly_dim > 0:
            bs, patch_num, dim = hidden_states.shape
            normed_hidden_states = hidden_states.view(-1, self.ly_dim, patch_num, dim)
            normed_hidden_states = self.norm(normed_hidden_states)
            normed_hidden_states =  normed_hidden_states.view(bs, patch_num, dim)
        else:
            normed_hidden_states = self.norm(hidden_states)

        attention_output: AttentionOutput = self.self_attention(  # 一个MHA而已
            normed_hidden_states, position_ids=position_ids, mask=attention_mask, output_attentions=output_attentions
        )
        hidden_states = hidden_states + self.dropout(attention_output[0])

        return AttentionOutput(hidden_states=hidden_states, attn_weights=attention_output.attn_weights)


@MODEL.register_module("GroupSelfAttention")
class GroupSelfAttention(nn.Module):
    """Self-attention applied along the batch axis masked by the group attention mask"""

    def __init__(self,
                 MHA_config,
                 Norm_config,
                 dropout_rate,
                 ly_dim=0,
                 ):
        super().__init__()
        # we don't use RoPE here because there's no natural ordering along the batch axis
        # self.self_attention = MHA(config, use_rope=False)
        # self.layer_norm = Chronos2LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        # self.dropout = nn.Dropout(config.dropout_rate)
        '''
        注意，这个一定不能用位置编码！！！
        '''
        self.norm = build_model(Norm_config)
        self.self_attention = build_model(MHA_config)
        self.dropout = nn.Dropout(dropout_rate)
        self.ly_dim=ly_dim

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor, output_attentions: bool = False
    ) -> AttentionOutput:
        '''
        输入依然是 bs, patch_num, embed_dim, 关键的一步就是转置
        然后norm的方式，值得考虑，因为做了转置，要是用后面的两个维度的话，那就变成batch_norm了，这个肯定不行。
        直接先做norm，再转置就行了~~~
        '''
        # # flip time and batch axes because attention operates along dim=-2
        # hidden_states = rearrange(hidden_states, "batch time d -> time batch d")
        # # normed_hidden_states = self.norm(hidden_states)
        # # 拆分，norm, 合并
        # if self.ly_dim > 0:
        #     bs, patch_num, dim = hidden_states.shape
        #     normed_hidden_states = hidden_states.view(-1, self.ly_dim, patch_num, dim)
        #     normed_hidden_states = self.norm(normed_hidden_states)
        #     normed_hidden_states =  normed_hidden_states.view(bs, patch_num, dim)
        # else:
        #     normed_hidden_states = self.norm(hidden_states)

        # attention_output: AttentionOutput = self.self_attention(
        #     normed_hidden_states, mask=attention_mask, output_attentions=output_attentions
        # )
        # hidden_states = hidden_states + self.dropout(attention_output[0])
        # # flip time and batch axes back to their original position
        # hidden_states = rearrange(hidden_states, "time batch d -> batch time d")

        # 避免影响老版本，直接另写一份
        if self.ly_dim > 0:
            bs, patch_num, dim = hidden_states.shape
            normed_hidden_states = hidden_states.view(-1, self.ly_dim, patch_num, dim)
            normed_hidden_states = self.norm(normed_hidden_states)
            normed_hidden_states =  normed_hidden_states.view(bs, patch_num, dim)
        else:
            normed_hidden_states = self.norm(hidden_states)
        # [bs, patch_num, dim]
        normed_hidden_states = rearrange(normed_hidden_states, "batch time d -> time batch d")
        hidden_states = rearrange(hidden_states, "batch time d -> time batch d")
        attention_output: AttentionOutput = self.self_attention(
            normed_hidden_states, mask=attention_mask, output_attentions=output_attentions
        )
        hidden_states = hidden_states + self.dropout(attention_output[0])
        hidden_states = rearrange(hidden_states, "time batch d -> batch time d")


        return AttentionOutput(hidden_states=hidden_states, attn_weights=attention_output.attn_weights)


@MODEL.register_module("GroupSelfAttention_zp")
class GroupSelfAttention_zp(nn.Module):
    """
    块对角(block-diagonal)通道自注意力 —— GroupSelfAttention 的省显存等价版。
    按 group_ids 把每个样本的 channel 分到独立的组, 只在样本自己的 channel 集合内做 self-attn,
    支持各样本 channel 数不同(变长 → padding + key mask)。
    显存/计算 O(bs·max_m²)  vs  原版"全局+N×N mask" 的 O((Σm)²); 不需要 group_time_mask。
    cls 路径(时间全可见)下与原版逐位等价。
    """
    needs_group_ids = True   # 告诉 AttentionBlock: 传 group_ids, 而非 group_time_mask

    def __init__(self, MHA_config, Norm_config, dropout_rate, ly_dim=0):
        super().__init__()
        self.norm = build_model(Norm_config)
        self.self_attention = build_model(MHA_config)   # use_rope 必须 False (channel 轴无序)
        self.dropout = nn.Dropout(dropout_rate)
        self.ly_dim = ly_dim

    def forward(self, hidden_states, group_ids, output_attentions=False, interact_mask=None):
        # hidden_states: [N, patch, d];  group_ids: [N];  interact_mask: [N] bool 或 None
        #   interact_mask=None → 全通道融合(原行为); 否则只有 True 的通道能被 attend(作 key),
        #   False 的通道维持原样(不作 key + 更新置零 → 纯残差 pass-through)。= SSF 随机虚拟子阵融合。
        N, patch, d = hidden_states.shape
        if group_ids is None:
            group_ids = hidden_states.new_zeros(N, dtype=torch.long)  # 退化: 整批一个组(仅 bs=1 正确)
        normed = self.norm(hidden_states)

        # 按样本 pad → [bs, max_m, patch, d] (group_ids 由 collator 按样本分块)
        unique, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        bs = unique.shape[0]
        counts = torch.bincount(inverse, minlength=bs)
        max_m = int(counts.max())
        offsets = torch.cumsum(counts, 0) - counts
        pos = torch.arange(N, device=hidden_states.device) - offsets[inverse]   # 样本内 channel 下标

        padded = normed.new_zeros(bs, max_m, patch, d)
        padded[inverse, pos] = normed
        ch_valid = torch.zeros(bs, max_m, device=hidden_states.device, dtype=torch.bool)
        ch_valid[inverse, pos] = True

        # SSF: held-out 通道从 key 里剔除 (不被别人 attend); 未启用时 key = 全部有效通道
        if interact_mask is not None:
            key_valid = torch.zeros_like(ch_valid)
            key_valid[inverse, pos] = interact_mask                              # 每样本 sampler 保证 ≥1 True → 不会全遮
        else:
            key_valid = ch_valid

        # 每个 patch 在 channel 维 self-attn: [bs, max_m, patch, d] → [bs*patch, max_m, d]
        q = padded.permute(0, 2, 1, 3).reshape(bs * patch, max_m, d)
        key_mask = (~key_valid).to(q.dtype) * torch.finfo(q.dtype).min          # [bs, max_m]
        key_mask = key_mask.unsqueeze(1).expand(bs, patch, max_m).reshape(bs * patch, max_m)
        key_mask = key_mask[:, None, None, :]                                    # [bs*patch, 1, 1, max_m]

        attn_out = self.self_attention(q, mask=key_mask, output_attentions=output_attentions)
        out = attn_out[0].reshape(bs, patch, max_m, d).permute(0, 2, 1, 3)       # [bs, max_m, patch, d]
        out = out[inverse, pos]                                                  # [N, patch, d] 取回真实 channel
        if interact_mask is not None:
            out = out * interact_mask[:, None, None].to(out.dtype)              # held-out: 更新置零 → 维持原样
        hidden_states = hidden_states + self.dropout(out)
        return AttentionOutput(hidden_states=hidden_states, attn_weights=attn_out.attn_weights)


@MODEL.register_module("HierarchicalLinkAttention")
class HierarchicalLinkAttention(nn.Module):
    """HLA v2 (tex §3.3, v2/D4): 每时间 patch 两级通道交互, 整体作为 AttentionBlock 的残差分支。
    级1 intra-device: 组键=(sample, device), 组内全链路 MSA → U (link 形状, 无组间混合);
    池化: 共享可学 pooling token 对组内 U 做 masked 注意力 → device 摘要 g_d;
    级2 inter-device: 组键=sample, 摘要间 MSA (无位置编码 → 设备置换等变/变数量);
    回写: 更新摘要投影后加回组内每条链路 → 返回 link 形状 delta (外层残差由本模块加, 同 GSA_zp 模式)。
    复杂度 O(D·A² + D²)/patch (flat 全链路 O(D²A²))。分组元数据 = D1 的 chan_dev_id (per-dataset)。
    ⚠️ 不与 CLS 通道瓶颈(n_cls)/SSF(interact_mask) 组合；输入路径必须提供
    row-aligned ``chan_dev_id``（派生 v1 与论文 raw-v2 均支持）。
    """
    needs_dev_ids = True     # AttentionBlock: 传 (hidden, group_ids, dev_ids)

    def __init__(self, MHA_config, Norm_config, dropout_rate, ly_dim=0):
        super().__init__()
        self.norm = build_model(Norm_config)
        self.attn_intra = build_model(MHA_config)    # use_rope 必须 False (链路轴无序)
        self.attn_inter = build_model(MHA_config)
        d = MHA_config["d_model"]
        self.pool_q = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.pool_q, std=0.02)
        self.pool_k = nn.Linear(d, d, bias=False)    # 池化 key 投影
        self.proj_back = nn.Linear(d, d)             # 摘要 → 链路 回加投影
        self.dropout = nn.Dropout(dropout_rate)

    @staticmethod
    def _pad_by_key(x, key):
        '''按整型组键把行 pad 成 [G, maxM, ...]; 返回 (padded, valid, ginv, gpos, G, maxM)。'''
        gu, ginv = torch.unique(key, sorted=True, return_inverse=True)
        G = gu.shape[0]
        cnt = torch.bincount(ginv, minlength=G)
        maxM = int(cnt.max())
        off = torch.cumsum(cnt, 0) - cnt
        gpos = torch.arange(key.shape[0], device=x.device) - off[ginv]
        padded = x.new_zeros((G, maxM) + tuple(x.shape[1:]))
        padded[ginv, gpos] = x
        valid = torch.zeros(G, maxM, dtype=torch.bool, device=x.device)
        valid[ginv, gpos] = True
        return padded, valid, ginv, gpos, G, maxM

    def _msa_per_patch(self, attn, padded, valid, patch, d):
        '''[G, maxM, patch, d] → 每 patch 在成员维 MSA → [G, maxM, patch, d] (纯变换, 无残差)。'''
        G, maxM = padded.shape[0], padded.shape[1]
        q = padded.permute(0, 2, 1, 3).reshape(G * patch, maxM, d)
        km = (~valid).to(q.dtype) * torch.finfo(q.dtype).min
        km = km.unsqueeze(1).expand(G, patch, maxM).reshape(G * patch, maxM)[:, None, None, :]
        out = attn(q, mask=km, output_attentions=False)[0]               # [G*patch, maxM, d]
        return out.reshape(G, patch, maxM, d).permute(0, 2, 1, 3)        # [G, maxM, patch, d]

    def forward(self, hidden_states, group_ids, dev_ids, output_attentions=False):
        # hidden_states [N, patch, d]; group_ids [N] 样本归属; dev_ids [N] 设备归属 (D1, per-dataset)
        N, patch, d = hidden_states.shape
        if dev_ids is None:
            raise ValueError(
                "HierarchicalLinkAttention 需要 row-aligned chan_dev_id"
            )
        if group_ids is None:
            group_ids = hidden_states.new_zeros(N, dtype=torch.long)
        x = self.norm(hidden_states)

        # ── 级1 intra-device: 组键 = sample × MAXDEV + device ──
        key = group_ids.long() * (int(dev_ids.max()) + 1) + dev_ids.long()
        pad1, valid1, ginv, gpos, G, maxA = self._pad_by_key(x, key)
        u = self._msa_per_patch(self.attn_intra, pad1, valid1, patch, d)     # [G, maxA, patch, d]

        # ── 共享 pooling token → device 摘要 [G, patch, d] ──
        score = torch.einsum("gapd,d->gap", self.pool_k(u), self.pool_q) / (d ** 0.5)   # [G, maxA, patch]
        score = score.masked_fill(~valid1.unsqueeze(-1), float("-inf"))
        w = torch.softmax(score, dim=1).unsqueeze(-1)                        # [G, maxA, patch, 1] 组内归一
        g = (w * u).sum(dim=1)                                               # [G, patch, d]

        # ── 级2 inter-device: 组键 = sample (每组一个摘要 token) ──
        samp_g = group_ids.new_zeros(G)
        samp_g[ginv] = group_ids.long()                                      # 每组的样本 id
        pad2, valid2, sinv, spos, BS, maxD = self._pad_by_key(g, samp_g)     # [bs, maxD, patch, d]
        gt = self._msa_per_patch(self.attn_inter, pad2, valid2, patch, d)    # [bs, maxD, patch, d]
        gt_per_group = gt[sinv, spos]                                        # [G, patch, d] 更新后摘要

        # ── 回写: delta = U + proj(更新摘要) 广播回组内链路; 外层残差 ──
        delta = u[ginv, gpos] + self.proj_back(gt_per_group)[ginv]           # [N, patch, d]
        hidden_states = hidden_states + self.dropout(delta)
        return AttentionOutput(hidden_states=hidden_states, attn_weights=None)


'''
根据些基础去构建可以叠加的base module, 给自己用, 用于堆叠的基础块
'''
@MODEL.register_module("AttentionBlock")
class AttentionBlock(nn.Module):
    def __init__(self,
                 SelfAttention_config,
                 FFN_config,
                 ChannelAttention_config = None,
                 ):
        super().__init__()
        self.attn = build_model(SelfAttention_config)
        if ChannelAttention_config is not None:
            self.channel_attn = build_model(ChannelAttention_config)
        self.ffn = build_model(FFN_config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        group_time_mask: torch.Tensor = None,  # 分组+时间掩码 (全局版 GroupSelfAttention 用)
        position_ids: torch.Tensor = None,
        output_attentions: bool = False,
        group_ids: torch.Tensor = None,        # 块对角版 GroupSelfAttention_zp 用
        n_cls: int = 0,                        # >0: 通道注意力只在前 n_cls 个 CLS 位算 (GroupSelfAttention_zp)
        interact_mask: torch.Tensor = None,    # [N] bool: SSF 随机虚拟子阵掩码 (None=全通道融合); 仅块对角版用
        dev_ids: torch.Tensor = None,          # [N] device 归属 (D1); HLA (needs_dev_ids) 用
    ):
        outputs = self.attn(hidden_states, attention_mask, position_ids, output_attentions)
        hidden_states = outputs[0]

        if hasattr(self, "channel_attn"):  # 通道间交互
            if getattr(self.channel_attn, "needs_dev_ids", False):
                # HLA v2 (D4): 两级 intra/inter-device; 不与 CLS 瓶颈(n_cls)/SSF(interact_mask) 组合
                channel_outputs = self.channel_attn(hidden_states, group_ids, dev_ids, False)
                hidden_states = channel_outputs[0]
            elif n_cls and getattr(self.channel_attn, "needs_group_ids", False):
                # 通道融合只在 CLS 位 (瓶颈 + O(N²) 省); patch 经下一层时序注意力间接获得跨通道信息
                ch = self.channel_attn(hidden_states[:, :n_cls, :], group_ids, False, interact_mask)[0]
                hidden_states = torch.cat([ch, hidden_states[:, n_cls:, :]], dim=1)
            elif getattr(self.channel_attn, "needs_group_ids", False):
                # 块对角版: 按 group_ids 在每个样本的 channel 集合内做注意力 (省显存, 无 N×N mask)
                channel_outputs = self.channel_attn(hidden_states, group_ids, False, interact_mask)
                hidden_states = channel_outputs[0]
            else:
                # 全局版: group_time_mask 限制只在同组(同样本)且时间有效的 channel 间 attend
                channel_outputs = self.channel_attn(hidden_states, group_time_mask, False)
                hidden_states = channel_outputs[0]

        hidden_states = self.ffn(hidden_states)
        return hidden_states, outputs.attn_weights if output_attentions else None

'''
patch embedding用的，
实际上就是之前用的trunk_net呀。。。
'''
@MODEL.register_module("residual_block")
class ResidualBlock(nn.Module):
    """A generic residual block which can be used for input and output embedding layers"""
    def __init__(
        self,
        in_dim: int=48,  # chronos中的默认参数
        h_dim: int=3072,
        out_dim: int=768,
        act_fn_name: str='relu',
        dropout_p: float = 0.1,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()

        '''
        结构为
        Linear()
        act()
        dropout()
        + Linear(x)  就是一个残差
        '''

        self.dropout = nn.Dropout(dropout_p)
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self.act = ACT2FN[act_fn_name]
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)

        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.layer_norm = Chronos2LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hid = self.act(self.hidden_layer(x))  # 线性层+激活函数
        out = self.dropout(self.output_layer(hid))
        res = self.residual_layer(x)
        out = out + res
        if self.use_layer_norm:
            return self.layer_norm(out)
        return out
