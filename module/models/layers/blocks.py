import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from core.registries import build_model, MODEL
from einops import rearrange

# ============================================================================
# 说明: 实验性 channel-attention (ChannelAttentionA/B/C + SeedClassificationHead)
#       已移至 heads_experimental.py。本文件保留主线在用的核心组件:
#         - encoder3                      : 当前 encoder
#         - FlexMHA / _PMABlock / _SABBlock: 注意力积木 (被分类头复用)
#         - SubcarrierFusion              : 占位标记 (旧实现已删, 见 docstring)
#         - DynamicHierarchicalClassificationHead : 主分类头 (子载波 conv + device/antenna PMA, 变长)
#         - MLPSetClassificationHead      : 最简 Deep-Sets 分类头 (floor 基线)
#       通道自注意力 GroupSelfAttention / GroupSelfAttention_zp 在 chronos.py。
# ============================================================================


# ============================================================================
# Encoder
# ============================================================================
@MODEL.register_module('encoder3')
class encoder3(nn.Module):
    def __init__(self,
                 layer_num,
                 residual_block_config,
                 AttentionBlock_config,  # 里面筛选要不要另一个attn了
                 Norm_config,
                 ly_dim=0,
                 multivariate_num=54,
                 gradient_checkpointing=False,
                 use_cls_a=False,
                 use_cls_b=False,
                 cls_channel_attn=False,
                 num_antennas=3,
                 subarray_f_lo=0.0):
        super(encoder3, self).__init__()
        self.block = build_model(residual_block_config)
        self.attn_block_list = nn.ModuleList()
        for i in range(layer_num):
            self.attn_block_list.append(build_model(AttentionBlock_config))
        self.final_norm = build_model(Norm_config)
        self.dropout = nn.Dropout(p=0.1)
        self.ly_dim=ly_dim
        self.gradient_checkpointing = gradient_checkpointing

        self.multivariate_num = multivariate_num
        # ── per-channel CLS (内容摘要 CLS-A + 可选身份 CLS-B) ──
        #   CLS 不进重构 (forward 末尾剥离); 只在时序注意力(吸内容/回写)+ 通道注意力(可选只在 CLS 位融合)参与。
        self.use_cls_a = bool(use_cls_a)
        self.use_cls_b = bool(use_cls_b)
        self.cls_channel_attn = bool(cls_channel_attn)
        self.num_antennas = int(num_antennas)
        self.subarray_f_lo = float(subarray_f_lo)   # SSF 随机虚拟子阵融合下界 (0=关)
        self._cls_out = None
        self._cls_b_out = None
        if self.use_cls_a:
            d_model = self.block.output_layer.out_features
            self.cls_a = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_a, std=0.02)
            if self.use_cls_b:   # 身份 = per-(dataset, 样本内通道槽) 嵌入 (跨样本共享; ★按数据集分配: 不同数据集同槽位≠同身份)
                self.MAXCH = 32
                self.cls_b_emb = nn.Embedding(8 * self.MAXCH, d_model)   # 8 数据集 × ≤32 通道槽
                nn.init.normal_(self.cls_b_emb.weight, std=0.02)

    @staticmethod
    def _within_slot(group_ids, N, device):
        """样本内 channel 序号 (与 GroupSelfAttention_zp 一致): 供 CLS-B 的 (device,antenna) 槽位查表。"""
        unique, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        counts = torch.bincount(inverse, minlength=unique.shape[0])
        offsets = torch.cumsum(counts, 0) - counts
        return torch.arange(N, device=device) - offsets[inverse]

    def _sample_interact_mask(self, group_ids, N, device):
        """SSF: per-sample 随机选 k=⌈f·m⌉ 条通道参与融合 (f~U[f_lo,1]); 返回 [N] bool (True=融合, False=维持原样)。
        跨样本独立采 f/子集 → 每样本一个不同大小的"虚拟子阵"。⌈·⌉ 使 k=m(全阵)自带一段概率(免单独 keep-full)。"""
        unique, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        bs = unique.shape[0]
        counts = torch.bincount(inverse, minlength=bs)                          # [bs] 每样本通道数 m
        max_m = int(counts.max())
        offsets = torch.cumsum(counts, 0) - counts
        pos = torch.arange(N, device=device) - offsets[inverse]                # 样本内下标
        r = torch.rand(bs, max_m, device=device)
        valid = torch.zeros(bs, max_m, dtype=torch.bool, device=device)
        valid[inverse, pos] = True
        r = r.masked_fill(~valid, float("inf"))                                # padding 排最后 → 永不入选
        f = self.subarray_f_lo + (1.0 - self.subarray_f_lo) * torch.rand(bs, device=device)
        k = torch.ceil(f * counts.to(r.dtype)).long().clamp(min=1)             # 每样本保留数 (≥1, 防空集 NaN)
        ranks = r.argsort(dim=1).argsort(dim=1)                                # 行内秩 (0=最小 r)
        sel_pad = (ranks < k[:, None]) & valid                                # [bs, max_m] 选中
        return sel_pad[inverse, pos]                                           # [N]


    ''''
    将01mask转变为加性mask,
    就是1变成0，0变成负无穷，这样经过softmax，负无穷那个才会被消除
    通用的
    '''
    @staticmethod
    def _expand_and_invert_time_attention_mask(
        attention_mask: torch.Tensor, floating_type: torch.dtype
    ) -> torch.Tensor:
        assert attention_mask.ndim == 2, "attention_mask must have shape (batch, seq_len)"
        # Add new dims for attention heads and q_len
        attention_mask = attention_mask[:, None, None, :]
        # Invert binary mask to float mask which can be added to attention scores
        attention_mask = attention_mask.to(dtype=floating_type)
        # 将1变成0，0变成负无穷
        attention_mask = (1.0 - attention_mask) * torch.finfo(floating_type).min
        return attention_mask

    '''
    给cross attn用的 (全局版 GroupSelfAttention 需要; 块对角版 GroupSelfAttention_zp 直接用 group_ids, 不用这个)
    '''
    @staticmethod
    def _construct_and_invert_group_time_mask(
        group_ids: torch.Tensor, attention_mask: torch.Tensor, floating_type: torch.dtype
    ) -> torch.Tensor:
        # construct group_mask (batch, batch) from group ids
        # a cell is True if both row and col had the same group id
        group_mask = group_ids[:, None] == group_ids[None, :]
        # outer product of group_mask and attention_mask (time_mask): 同组且时间有效才可 attend
        group_time_mask = torch.einsum("qb, bt -> qbt", group_mask, attention_mask)

        if torch.is_floating_point(group_time_mask):
            # this ensures that mixed precision training does not overflow
            floating_type = group_time_mask.dtype

        # reshape mask to shape of attention scores
        group_time_mask = rearrange(group_time_mask, "q b t -> t 1 q b")
        group_time_mask = (1.0 - group_time_mask) * torch.finfo(floating_type).min

        return group_time_mask


    def forward(self, x, attention_mask, group_ids, output_attentions, dataset_ids=None, chan_dev_id=None):
        '''
        x: [combined_bs, patch_num, patch_size] 已拆 patch (且已掩膜) 的输入
        dataset_ids: [num_samples] per-sample 数据集 id (CLS-B 身份按数据集分配用; None → 退化单数据集)
        attention_mask: [combined_bs, patch_num], 0=遮住 1=显露
        group_ids: [combined_bs], 每行 channel 属于哪个样本 (通道注意力分组用)
        chan_dev_id: [combined_bs] 每行 device 归属 (D1, per-dataset; HLA 两级通道注意力用, 其它注意力忽略)
        '''

        # 初始 embedding
        x = self.block(x)   # [combined_bs, patch_num, d_model]
        N = x.shape[0]

        # ── per-channel CLS: embedding 后、注意力前 prepend (forward 末尾剥离, 重构/池化见不到) ──
        n_cls = 0
        if self.use_cls_a:
            cls = self.cls_a.expand(N, 1, x.shape[-1])
            if self.use_cls_b and group_ids is not None:
                within = self._within_slot(group_ids, N, x.device).clamp(max=self.MAXCH - 1)   # 样本内通道槽
                # ★ 身份按数据集分配: group_ids=0基样本索引, dataset_ids[sample]=数据集 → 同槽位跨数据集≠同身份
                chan_ds = dataset_ids[group_ids].clamp(max=7) if dataset_ids is not None else torch.zeros_like(within)
                cls_b = self.cls_b_emb(chan_ds * self.MAXCH + within)                    # [N, d] per-channel 身份
                self._cls_b_out = cls_b                                                   # 暴露给 deform 头当坐标源
                cls = cls + cls_b.unsqueeze(1)                                            # (跨样本共享)加到 CLS-A 初值
            x = torch.cat([cls, x], dim=1)                                    # [N, 1+patch, d]
            attention_mask = torch.cat([attention_mask.new_ones(N, 1), attention_mask], dim=1)  # CLS 永远可见
            n_cls = 1

        patch_num = x.shape[1]
        extend_attention_mask = self._expand_and_invert_time_attention_mask(attention_mask, x.dtype)  # 加性时间掩码
        position_ids = torch.arange(0, patch_num, dtype=torch.long, device=x.device).unsqueeze(0)     # 给 patch 用 (RoPE)
        # 全局版通道注意力用的分组+时间掩码 (块对角版忽略它, 直接用 group_ids)
        if group_ids is not None:
            group_time_mask = self._construct_and_invert_group_time_mask(group_ids, attention_mask, x.dtype)
        else:
            group_time_mask = None

        # cls_channel_attn=True 时通道注意力只在 CLS 位算 (瓶颈); 否则全 token 通道注意力
        ch_n_cls = n_cls if self.cls_channel_attn else 0

        # ── SSF 随机虚拟子阵: 训练期每前向算一次 per-channel 融合掩码, 跨所有 block 复用 (每前向=一个确定虚拟阵拓扑) ──
        interact_mask = None
        if self.training and self.subarray_f_lo > 0.0 and group_ids is not None:
            interact_mask = self._sample_interact_mask(group_ids, N, x.device)

        if output_attentions:
            # 需要返回 attn 时不能用 checkpoint (checkpoint 不支持非 tensor 的额外输出); 只返回最后一层 attn
            for i, (layer_module) in enumerate(self.attn_block_list):
                if i == len(self.attn_block_list) - 1:
                    x, attn = layer_module(x, extend_attention_mask, group_time_mask, position_ids, True, group_ids, ch_n_cls, interact_mask, chan_dev_id)
                    attn = attn.mean(dim=1)
                else:
                    x, _ = layer_module(x, extend_attention_mask, group_time_mask, position_ids, False, group_ids, ch_n_cls, interact_mask, chan_dev_id)
        else:
            for i, (layer_module) in enumerate(self.attn_block_list):
                if self.gradient_checkpointing and self.training:
                    # checkpoint: 不保存中间激活, backward 时重算; use_reentrant=False 为新推荐模式
                    x, _ = torch_checkpoint(
                        layer_module,
                        x, extend_attention_mask, group_time_mask, position_ids, False, group_ids, ch_n_cls, interact_mask, chan_dev_id,
                        use_reentrant=False,
                    )
                else:
                    x, _ = layer_module(x, extend_attention_mask, group_time_mask, position_ids, False, group_ids, ch_n_cls, interact_mask, chan_dev_id)
            attn = None

        if self.ly_dim > 0:
            x = x.view(-1, self.ly_dim, x.shape[1], x.shape[-1])
            x = self.final_norm(x)
            x = x.view(-1, x.shape[2], x.shape[-1])
        else:
            x = self.final_norm(x)

        x = self.dropout(x)

        # ── 剥离 CLS: 重构/池化拿到的 x 与无 CLS 时同形 [N, patch, d]; CLS-A 摘要另存供下游可选取用 ──
        if n_cls > 0:
            self._cls_out = x[:, 0, :]      # [N, d] 通道已混的内容摘要
            x = x[:, n_cls:, :]
        else:
            self._cls_out = None

        return x, attn


# ============================================================================
# Attention primitives (共享积木)
# ============================================================================
@MODEL.register_module("FlexMHA")
class FlexMHA(nn.Module):
    """
    支持 q 与 kv 长度不同的多头注意力。
    - self-attn:  forward(hidden_states, mask=...)                                  →  kv = q
    - cross-attn: forward(hidden_states, mask=..., encoder_states=...)              →  kv = encoder_states
    可选 q 与 kv 分别使用不同 d_model (kv_d_model)。
    """
    def __init__(
        self,
        d_model: int = 768,
        d_kv: int = 64,
        num_heads: int = 12,
        dropout_rate: float = 0.1,
        kv_d_model: int = None,           # 不指定则与 d_model 相同
        attn_implementation: str = 'sdpa',  # 'sdpa' | 'eager'
        scale: float = None,               # 默认 1/sqrt(d_kv); 传 1.0 即可关闭缩放(T5/Chronos 风格)
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.kv_d_model = kv_d_model if kv_d_model is not None else d_model
        self.kv_proj_dim = d_kv
        self.n_heads = num_heads
        self.inner_dim = num_heads * d_kv
        self.dropout = dropout_rate
        self.attn_implementation = attn_implementation
        self.scale = scale if scale is not None else (d_kv ** -0.5)

        self.q = nn.Linear(self.d_model,    self.inner_dim, bias=bias)
        self.k = nn.Linear(self.kv_d_model, self.inner_dim, bias=bias)
        self.v = nn.Linear(self.kv_d_model, self.inner_dim, bias=bias)
        self.o = nn.Linear(self.inner_dim,  self.d_model,   bias=bias)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        # [bs, seq, inner_dim] -> [bs, n_heads, seq, d_kv]; seq 由实际 shape 推断,不写死
        return rearrange(x, "b s (h d) -> b h s d", h=self.n_heads, d=self.kv_proj_dim)

    def _unshape(self, x: torch.Tensor) -> torch.Tensor:
        # [bs, n_heads, seq, d_kv] -> [bs, seq, inner_dim]
        return rearrange(x, "b h s d -> b s (h d)")

    def _eager_attention(self, q, k, v, mask):
        # q: [bs, h, Lq, d], k/v: [bs, h, Lkv, d], mask: 加性, 可广播到 [bs, h, Lq, Lkv]
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale     # [bs, h, Lq, Lkv]
        if mask is not None:
            scores = scores + mask
        attn = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn = nn.functional.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)                                    # [bs, h, Lq, d]
        return out, attn

    def _sdpa_attention(self, q, k, v, mask):
        out = nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,                                            # 加性 mask, 0 表示有效, -inf 表示屏蔽
            dropout_p=self.dropout if self.training else 0.0,
            scale=self.scale,
        )
        return out, None

    def forward(
        self,
        hidden_states: torch.Tensor,                  # [bs, Lq, d_model]
        mask: torch.Tensor = None,                    # 加性 mask, 可广播到 [bs, n_heads, Lq, Lkv]
        encoder_states: torch.Tensor = None,          # [bs, Lkv, kv_d_model]; None 则为 self-attn
        output_attentions: bool = False,
    ):
        is_cross = encoder_states is not None
        kv_input = encoder_states if is_cross else hidden_states

        q = self._shape(self.q(hidden_states))        # [bs, h, Lq,  d_kv]
        k = self._shape(self.k(kv_input))             # [bs, h, Lkv, d_kv]
        v = self._shape(self.v(kv_input))             # [bs, h, Lkv, d_kv]

        # output_attentions 必须走 eager,因为 sdpa 不返回权重
        impl = "eager" if output_attentions else self.attn_implementation

        if impl == "sdpa":
            attn_output, attn_weights = self._sdpa_attention(q, k, v, mask)
        else:
            attn_output, attn_weights = self._eager_attention(q, k, v, mask)

        attn_output = self._unshape(attn_output)
        attn_output = self.o(attn_output)             # [bs, Lq, d_model]

        if output_attentions:
            return attn_output, attn_weights
        return attn_output, None


class _PMABlock(nn.Module):
    """单个 PMA 块: pre-norm cross-attn(q=seeds, kv=context) + FFN, 残差连接"""
    def __init__(self, d_model, num_heads, d_kv, ffn_hidden, dropout):
        super().__init__()
        self.norm_q   = nn.LayerNorm(d_model)
        self.norm_kv  = nn.LayerNorm(d_model)
        self.cross_attn = FlexMHA(
            d_model=d_model, d_kv=d_kv, num_heads=num_heads,
            dropout_rate=dropout, attn_implementation='sdpa',
        )
        self.norm_ff  = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q, kv, mask=None):
        # cross-attn 子层
        attn_out, _ = self.cross_attn(self.norm_q(q), mask=mask, encoder_states=self.norm_kv(kv))
        q = q + attn_out
        # FFN 子层
        q = q + self.ffn(self.norm_ff(q))
        return q


class _SABBlock(nn.Module):
    """Set Attention Block: pre-norm self-attn(q=k=v=x) + FFN, 残差。
    用于在 PMA 之前让 m 个 channel token 互相交流, 再被 seeds pool。
    Set Transformer 论文里 SAB+PMA 比纯 PMA 显著更强。"""
    def __init__(self, d_model, num_heads, d_kv, ffn_hidden, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = FlexMHA(
            d_model=d_model, d_kv=d_kv, num_heads=num_heads,
            dropout_rate=dropout, attn_implementation='sdpa',
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        # x: [bs, m, d_model]
        attn_out, _ = self.self_attn(self.norm_attn(x), mask=mask)
        x = x + attn_out
        x = x + self.ffn(self.norm_ff(x))
        return x


# ============================================================================
# Subcarrier 模块 (占位/标记 —— 旧实现已删, 待重做)
# ============================================================================
@MODEL.register_module("subcarrier_fusion")
class SubcarrierFusion(nn.Module):
    """
    [占位标记] encoder 前的子载波融合: 把每个 (device,antenna) 的 S 个子载波时序融合成 out_sub 个,
    大幅降 channel 数 (D*A*S → D*A*out_sub), 让 encoder 能吃全部子载波而不爆炸。

    这个想法仍要验证, 但旧的轻量 1D-ResNet 实现效果不佳已移除, 仅保留此标记。
    重新实现注意:
      - 当年还配套一个 SubcarrierExpand(子载波 MAE 的 decode 端, 已一并删除) 需补回;
      - 更优先的替代思路: 把子载波直接折进 patch 特征维 (在 patch embedding 处), 不单独成轴。
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "SubcarrierFusion 旧实现已移除, 仅保留标记。重做请见 docstring, "
            "或优先考虑'子载波折进 patch_dim'方案。"
        )


# ============================================================================
# Classification heads
# ============================================================================
@MODEL.register_module("dynamic_channel_hierarchical_head")          # 主名: 通道数可变 (多/单数据集通用)
@MODEL.register_module("dynamic_hierarchical_classification_head")   # 旧名 alias, 兼容已存 checkpoint 的 config.json
class DynamicHierarchicalClassificationHead(nn.Module):
    """
    层级分类头 (主力): channel = [device, antenna, subcarrier], 两级聚合, 支持每样本不同 device/antenna 数。
      Stage1 子载波: 每 S 个连续 channel 视为一个 (device,antenna) pair, 沿 S 做 Conv1d + pool (有序/平滑/便宜)。
      Stage2 device/antenna: 按 group_ids 把每样本的 pair 聚成变长集合, masked PMA 做置换+数量不变池化。
    输入: data [total_channels, patch_num, in_dim]; group_ids [total_channels] (每行属于哪个样本)。
    依赖: 模型需把 group_ids 传进来 (见 accepts_group_ids); 否则退化为"整批一个样本"(仅 bs=1 正确)。
    假设: subcarrier_num (S) 固定, 且 channel 排列 [...,S]-innermost。
    """
    def __init__(
        self,
        class_num,
        in_dim,
        subcarrier_num: int = 3,
        sub_embed_dim: int = 64,
        sub_kernel: int = 3,
        sub_pool_k: int = 1,
        num_seeds: int = 16,
        num_heads: int = 8,
        d_kv: int = 64,
        num_layers: int = 1,
        num_sab_layers: int = 0,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        pool: str = 'flatten',
        concat_norm_stats: bool = False,  # True=把 initial_norm 抹掉的 (loc,scale) per-channel 回灌
        norm_stat_dim: int = 2,           # 每 channel 统计量维度: loc + scale
        chan_id: bool = False,            # 每通道加可学身份码 (给置换不变 PMA 注入通道身份, 验证 identity-conditioned 池化)
        id_max: int = 32,
        id_mode: str = 'add',             # add | film | lowrank: 身份如何调制 per-channel 特征
        id_rank: int = 8,
        id_src: str = 'slot',             # slot=闭集(按 chan_geo_id 查表) | content=开集(从通道内容派生身份, 面向未见通道)
        id_coord_dim: int = 16,           # content 模式的身份瓶颈维 (蒸馏低维身份坐标)
        agg_dim=None,                     # ICR-D: pair/SAB/PMA token width; None=旧 sub_embed_dim
        post_dim=None,                    # ICR-D: PMA 后宽度; None=agg_dim
        identity_single_subcarrier: bool = False,  # S=1 且 agg=in 时跳过随机 in→in Conv/GELU
        stable_mean_path: bool = False,   # V1.1: flat global mean 直通 + beta=0 的 PMA 残差支路
        multivariate_num=None,
        reduction=None,
    ):
        super().__init__()
        self.S = subcarrier_num
        self.sub_pool_k = sub_pool_k
        self.num_seeds = num_seeds
        self.pool = pool
        self.in_dim = in_dim
        self.agg_dim = sub_embed_dim if agg_dim is None else int(agg_dim)
        self.post_dim = self.agg_dim if post_dim is None else int(post_dim)
        if self.agg_dim <= 0 or self.post_dim <= 0:
            raise ValueError(f"ICR 需要正维度, agg_dim={self.agg_dim}, post_dim={self.post_dim}")
        self.identity_pair_input = bool(identity_single_subcarrier)
        self.stable_mean_path = bool(stable_mean_path)
        if self.stable_mean_path and pool != 'flatten':
            raise ValueError("ICR stable_mean_path 当前仅支持 pool='flatten'")
        if self.identity_pair_input and not (
            subcarrier_num == 1 and sub_pool_k == 1 and self.agg_dim == in_dim
        ):
            raise ValueError(
                "ICR identity_single_subcarrier 仅支持 S=1, sub_pool_k=1, agg_dim=in_dim"
            )
        self.accepts_group_ids = True   # 本头按 group_ids 处理每样本可变 device/antenna 数
        self.concat_norm_stats = concat_norm_stats
        if concat_norm_stats:
            self.stat_fuse = nn.Linear(in_dim + norm_stat_dim, in_dim)
            with torch.no_grad():   # 初始化为恒等映射: 起步≈不加 stat, 再学着用
                self.stat_fuse.weight.zero_()
                self.stat_fuse.weight[:, :in_dim].copy_(torch.eye(in_dim))
                self.stat_fuse.bias.zero_()

        if self.identity_pair_input:
            # ICR-D (fold S=1): 完整 link evidence 直接进入 identity-conditioned PMA，
            # 不额外插入随机 768→768 Conv/GELU，隔离“延后降维”本身。
            self.sub_conv = nn.Identity()
            self.sub_act = nn.Identity()
            self.sub_pool = nn.Identity()
            self.sub_proj = nn.Identity()
        else:
            # 默认 ICR 逐位保持旧路径（显式 agg_dim=64 与未传参完全一致）。
            self.sub_conv = nn.Conv1d(in_dim, self.agg_dim, kernel_size=sub_kernel, padding=sub_kernel // 2)
            self.sub_act = nn.GELU()
            self.sub_pool = nn.AdaptiveAvgPool1d(sub_pool_k)
            self.sub_proj = nn.Linear(self.agg_dim * sub_pool_k, self.agg_dim) if sub_pool_k > 1 else nn.Identity()

        self.sab_blocks = nn.ModuleList([
            _SABBlock(self.agg_dim, num_heads, d_kv, hidden_dim, dropout)
            for _ in range(num_sab_layers)
        ])
        self.seeds = nn.Parameter(torch.randn(num_seeds, self.agg_dim) * 0.02)
        self.pma_blocks = nn.ModuleList([
            _PMABlock(self.agg_dim, num_heads, d_kv, hidden_dim, dropout)
            for _ in range(num_layers)
        ])
        if self.stable_mean_path:
            # Head V1.1 (ICR-stable): flat link mean 是确定性主路；PMA 只作为零门残差修正。
            # mean 与 seeds 共享 B，避免两套投影坐标系。beta 在 B 之后相乘，Linear bias
            # 不会破坏严格零起点。该分支不做 device 分组，仍属于 V1 单阶段家族。
            self.post_proj = (
                nn.Sequential(nn.LayerNorm(self.agg_dim), nn.Linear(self.agg_dim, self.post_dim))
                if self.post_dim != self.agg_dim else nn.LayerNorm(self.agg_dim)
            )
            self.betas = nn.Parameter(torch.zeros(num_seeds))
        else:
            # Head V1.0 / 历史 ICR-D 逐位保持原参数键、形状与前向路径。
            self.out_norm = nn.LayerNorm(self.agg_dim)
            self.post_proj = (
                nn.Linear(self.agg_dim, self.post_dim)
                if self.post_dim != self.agg_dim else nn.Identity()
            )
        self.chan_id = chan_id
        self.id_src = id_src                # slot=闭集(chan_geo_id 查表) | content=开集(通道内容派生身份)
        self.wants_chan_id = chan_id and id_src != 'content'   # content 不依赖闭集几何槽 → 无需模型喂 chan_geo_id
        self.id_mode = id_mode
        self.MAXCH = id_max
        if chan_id:
            if id_src == 'content':         # ★open-set: 身份 = g(通道内容), 带瓶颈蒸馏低维身份坐标; 任意通道(含未见)都有定义
                self.id_mlp = nn.Sequential(
                    nn.Linear(self.agg_dim, id_coord_dim), nn.GELU(),
                    nn.Linear(id_coord_dim, self.agg_dim), nn.LayerNorm(self.agg_dim),  # LN 约束身份尺度, 防调制发散
                )
            else:                           # 闭集: dataset×geo 槽查表 (复用 CLS-B 寻址 dataset*MAXCH+geo)
                self.id_emb = nn.Embedding(8 * id_max, self.agg_dim)
                nn.init.normal_(self.id_emb.weight, std=0.02)
            if id_mode == 'film':               # 身份调制 per-channel 变换 (恢复 concat 私有自由度); 起步=恒等
                self.film_g = nn.Linear(self.agg_dim, self.agg_dim)
                self.film_b = nn.Linear(self.agg_dim, self.agg_dim)
                for m in (self.film_g, self.film_b):
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
            elif id_mode == 'lowrank':          # 低秩 hypernetwork: 残差起步=0 → 恒等
                self.lr_V = nn.Linear(self.agg_dim, id_rank, bias=False)
                self.lr_g = nn.Linear(self.agg_dim, id_rank)
                self.lr_U = nn.Linear(id_rank, self.agg_dim, bias=False)
                nn.init.zeros_(self.lr_U.weight)

        head_in = (
            (num_seeds + 1) * self.post_dim
            if self.stable_mean_path else
            (num_seeds * self.post_dim if pool == 'flatten' else self.post_dim)
        )
        self.classifier = build_model(dict(
            name='common_MLP', in_dim=head_in, hidden_dim=hidden_dim,
            out_dim=class_num, num_layers=2,
        ))

    def forward(self, data, shuffle=False, num_channels=None, group_ids=None, norm_stats=None, chan_geo_id=None, dataset_ids=None):
        '''
        data: [total_channels, patch_num, in_dim]
        group_ids: [total_channels], 每个 channel token 的样本编号
        chan_geo_id: [total_channels] 每行真几何槽 (device*A+antenna); dataset_ids: [num_samples] 数据集归属
        '''
        S, d = self.S, self.in_dim
        total = data.shape[0]

        data = data.mean(dim=1)  # [total, d]  时间池化
        if self.concat_norm_stats and norm_stats is not None:
            stat = torch.arcsinh(norm_stats.to(data.dtype))  # [total, 2] 压重尾, 与 channel 行对齐
            data = self.stat_fuse(torch.cat([data, stat], dim=-1))  # [total, d] 维度不变
        assert total % S == 0, f"total channels {total} 不能被 subcarrier_num {S} 整除"
        # Stage1 子载波 collapse: 一次性对所有 (device,antenna) pair 做 Conv1d (已向量化, 无样本循环)
        pairs = total // S
        if self.identity_pair_input:
            pair_feat = data.view(pairs, S, d)[:, 0, :]      # S=1: [pairs, in_dim=agg_dim]
        else:
            x = data.view(pairs, S, d).permute(0, 2, 1)      # [pairs, d, S]
            x = self.sub_act(self.sub_conv(x))               # [pairs, agg_dim, S]
            x = self.sub_pool(x).flatten(1)                  # [pairs, agg_dim*k]
            pair_feat = self.sub_proj(x)                     # [pairs, agg_dim]

        if group_ids is not None:
            # 每 S 个连续 channel = 一个 (device,antenna) pair, 同 pair 共享样本 id
            pair_gid = group_ids.view(pairs, S)[:, 0]                                   # [pairs]
            unique_ids, inverse = torch.unique(pair_gid, sorted=True, return_inverse=True)
            bs = unique_ids.shape[0]
            counts = torch.bincount(inverse, minlength=bs)                              # [bs] 每样本 pair 数
            max_n = int(counts.max())
            # collator 按样本分块 → 同样本 pair 连续, 用前缀和得到样本内位置 (顺序对 PMA 无影响)
            offsets = torch.cumsum(counts, 0) - counts                                  # [bs] 各样本 pair 起点
            pos = torch.arange(pairs, device=data.device) - offsets[inverse]            # [pairs] 样本内下标
            data = pair_feat.new_zeros(bs, max_n, pair_feat.shape[1])                   # [bs, max_n, sub_embed]
            data[inverse, pos] = pair_feat
            pair_mask = torch.zeros(bs, max_n, device=data.device, dtype=torch.bool)
            pair_mask[inverse, pos] = True
            e = None
            if self.chan_id and self.id_src == 'content':   # ★open-set: 身份从通道内容派生 (瓶颈 MLP, 无需 chan_geo_id)
                e = self.id_mlp(data.detach())   # ★detach: 身份从内容"读出", 不让分类loss反向重塑内容(否则调制反馈→发散坍缩到chance)
            elif self.chan_id and chan_geo_id is not None:  # 闭集: 按真 chan_geo_id 索引身份槽, 解缺失/换序错位
                geo_pp = chan_geo_id.view(pairs, S)[:, 0].clamp(min=0, max=self.MAXCH - 1)        # [pairs] 每pair几何槽
                ds_pp = dataset_ids[pair_gid].clamp(min=0, max=7) if dataset_ids is not None else torch.zeros_like(geo_pp)
                slot_grid = torch.zeros(bs, max_n, dtype=torch.long, device=data.device)
                slot_grid[inverse, pos] = ds_pp * self.MAXCH + geo_pp                              # 槽 = dataset*MAXCH+geo
                e = self.id_emb(slot_grid)                                                        # [bs, max_n, sub_embed]
            if e is not None:                              # 身份调制 (film/lowrank 起步=恒等; add=残差)
                if self.id_mode == 'film':
                    data = data * (1 + self.film_g(e)) + self.film_b(e)
                elif self.id_mode == 'lowrank':
                    data = data + self.lr_U(self.lr_g(e) * self.lr_V(data))
                else:
                    data = data + e
        else:
            # 无 group_ids: 整批当作单一样本集合 (仅单样本/bs=1 场景正确)
            data = pair_feat.unsqueeze(0)                                               # [1, pairs, sub_embed]
            pair_mask = None

        # SAB + PMA (padding position does not attend / is not attended)
        add_mask = None
        if pair_mask is not None:
            add_mask = (~pair_mask).unsqueeze(1).unsqueeze(2).to(dtype=data.dtype) * torch.finfo(data.dtype).min
            data = data * pair_mask.unsqueeze(-1).to(dtype=data.dtype)
        for sab in self.sab_blocks:
            data = sab(data, mask=add_mask)
            if pair_mask is not None:
                data = data * pair_mask.unsqueeze(-1).to(dtype=data.dtype)

        if self.stable_mean_path:
            if pair_mask is None:
                g_bar = data.mean(dim=1)
            else:
                count = pair_mask.sum(dim=1, keepdim=True).clamp(min=1).to(data.dtype)
                g_bar = data.sum(dim=1) / count

        bs = data.shape[0]
        q = self.seeds.unsqueeze(0).expand(bs, -1, -1)
        for blk in self.pma_blocks:
            q = blk(q, data, mask=add_mask)   # PMA cross-attn: kv=data
        if self.stable_mean_path:
            g_bar = self.post_proj(g_bar)      # [bs, post_dim]，flat 全-link均值主路
            q = self.post_proj(q)              # [bs, seeds, post_dim]，与主路共享 B
            gated_q = self.betas.view(1, -1, 1) * q
            q = torch.cat([g_bar, gated_q.reshape(bs, -1)], dim=-1)
        else:
            q = self.out_norm(q)
            q = self.post_proj(q)              # ICR-D: PMA 完成后才 768→64；默认 Identity
            if self.pool == 'flatten':
                q = q.reshape(bs, -1)
            else:
                q = q.mean(dim=1)
        self._pooled_out = q   # ★暴露 PMA 集合表征 (disentangle 用: 分类/对齐/private 同读 q → 无 tap 分离)
        return self.classifier(q)


@MODEL.register_module("two_stage_hier_head")
class TwoStageHierarchicalReadout(nn.Module):
    """D6 (tex §3.5): link-conditioned hierarchical readout(两段式层级读出)。
    证据路 z=W_z·Mean_t(F)(eq:link-evidence, 梯度可回 encoder);
    只读描述子 c=LN(g_desc([Mean_t(sg F); Std_t(sg F)(; arcsinh(norm_stats))]))(eq:link-descriptor, sg=detach);
    低秩残差适配 z̃=z+U(γ(c)⊙Vs)(eq:low-rank-calibration, U 零初始化=恒等起步),
    s=z(默认 projected) 或 s=Mean_t(F)(full: 从完整证据读取、写回 agg_dim 聚合空间);
    Stage A 设备内: ḡ_d = mean + α·AttnPool(共享 query)(eq:device-readout, α=0 起步);
    Stage B 设备间: u=[ḡ; β_1·a_1; …; β_M·a_M](PMA seeds, β=0 起步)→ MLP(eq:sample-readout)。
    整头起步 = 层级均值池化, 注意力全为零起步残差修正("调制不替代"公理第三实例)。
    不变性: 组内 link 置换不变 + 设备置换不变(每设备一 token, 不因链路多而占权), 变数量兼容(mask);
    无扁平跨设备 SAB(锁定); flat 消融对照 = dynamic_channel_hierarchical_head。
    需要: chan_dev_id(wants_chan_dev, D1)+ 模型侧 mean‖std 池化(wants_time_std, feat_cache 缓存 2d);
    仅 fold 路径(head_S=1); 不与 CLS 摘要(probe_summary=cls/both)组合。
    """
    accepts_group_ids = True
    wants_chan_dev = True
    wants_time_std = True    # 模型 _summary 输出 mean‖std [total, 2·in_dim]

    def __init__(self, class_num, in_dim, h_dim=64, desc_dim=64,
                 id_mode='lowrank', id_rank=8, num_seeds=16, num_heads=8, d_kv=8,
                 num_layers=1, hidden_dim=1024, dropout=0.1,
                 concat_norm_stats=True, norm_stat_dim=2,
                 lowrank_input='projected', agg_dim=None, post_dim=None, **_ignore):
        super().__init__()
        self.in_dim = in_dim
        self.h = h_dim if agg_dim is None else int(agg_dim)
        self.post_dim = h_dim if post_dim is None else int(post_dim)
        if self.h <= 0 or self.post_dim <= 0:
            raise ValueError(
                f"two_stage_hier_head 需要正维度, agg_dim={self.h}, post_dim={self.post_dim}"
            )
        self.concat_norm_stats = concat_norm_stats
        # D: 完整 768 维证据贯穿聚合时不引入额外随机 768→768 base 投影。
        # 默认 B (agg_dim=h_dim=64) 仍实例化同名、同形状的 Linear，保护旧 checkpoint。
        self.w_in = nn.Identity() if self.h == in_dim else nn.Linear(in_dim, self.h)
        desc_in = 2 * in_dim + (norm_stat_dim if concat_norm_stats else 0)
        self.g_desc = build_model(dict(name='common_MLP', in_dim=desc_in, hidden_dim=hidden_dim,
                                       out_dim=desc_dim, num_layers=2))
        self.desc_ln = nn.LayerNorm(desc_dim)
        self.id_mode = id_mode
        self.lowrank_input = str(lowrank_input).strip().lower()
        if self.lowrank_input not in ('projected', 'full'):
            raise ValueError(
                f"two_stage_hier_head lowrank_input={lowrank_input!r}; "
                "可选 projected|full"
            )
        if id_mode == 'film':
            self.film_g = nn.Linear(desc_dim, self.h)
            self.film_b = nn.Linear(desc_dim, self.h)
            for m in (self.film_g, self.film_b):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        elif id_mode == 'lowrank':
            # projected(旧行为): V 只读降维后 z∈R^h;
            # full: V 直读完整 mean∈R^in；U 写回 agg_dim。
            # B 为 in→rank→64；D 为 in→rank→768，并在 PMA 后统一压到 post_dim。
            lr_in_dim = in_dim if self.lowrank_input == 'full' else self.h
            self.lr_V = nn.Linear(lr_in_dim, id_rank, bias=False)
            self.lr_g = nn.Linear(desc_dim, id_rank)
            self.lr_U = nn.Linear(id_rank, self.h, bias=False)
            nn.init.zeros_(self.lr_U.weight)
        else:                                     # add: 零初始化投影 → 恒等起步
            self.add_proj = nn.Linear(desc_dim, self.h)
            nn.init.zeros_(self.add_proj.weight); nn.init.zeros_(self.add_proj.bias)
        # Stage A: 共享 pooling query + 零初始化标量门
        self.poolA_q = nn.Parameter(torch.zeros(self.h))
        nn.init.normal_(self.poolA_q, std=0.02)
        self.poolA_k = nn.Linear(self.h, self.h, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        # Stage B: PMA seeds + 零初始化 per-seed 门
        self.seeds = nn.Parameter(torch.randn(num_seeds, self.h) * 0.02)
        self.pma_blocks = nn.ModuleList([
            _PMABlock(self.h, num_heads, d_kv, hidden_dim, dropout) for _ in range(num_layers)])
        self.use_post_projection = self.post_dim != self.h
        if self.use_post_projection:
            # D: g_bar 与所有 PMA seed 共享同一个 B。beta 必须在 B 之后相乘，
            # 否则 Linear bias 会破坏 beta=0 的严格零起点。
            self.post_proj = nn.Sequential(nn.LayerNorm(self.h), nn.Linear(self.h, self.post_dim))
        else:
            # 默认 B 逐位保持旧路径：只归一 PMA seeds，不归一 g_bar。
            self.out_norm = nn.LayerNorm(self.h)
        self.betas = nn.Parameter(torch.zeros(num_seeds))
        self.classifier = build_model(dict(
            name='common_MLP', in_dim=(num_seeds + 1) * self.post_dim, hidden_dim=hidden_dim,
            out_dim=class_num, num_layers=2))

    @staticmethod
    def _pad_rows(x, key):
        '''按整型组键 pad: [rows, h] → (padded [G, maxM, h], valid [G, maxM], ginv, gpos)。'''
        gu, ginv = torch.unique(key, sorted=True, return_inverse=True)
        G = gu.shape[0]
        cnt = torch.bincount(ginv, minlength=G)
        off = torch.cumsum(cnt, 0) - cnt
        gpos = torch.arange(key.shape[0], device=x.device) - off[ginv]
        padded = x.new_zeros((G, int(cnt.max())) + tuple(x.shape[1:]))
        padded[ginv, gpos] = x
        valid = torch.zeros(G, int(cnt.max()), dtype=torch.bool, device=x.device)
        valid[ginv, gpos] = True
        return padded, valid, ginv, gpos

    def forward(self, data, shuffle=False, num_channels=None, group_ids=None, norm_stats=None,
                chan_geo_id=None, dataset_ids=None, chan_dev_id=None):
        # data: [total, 1, D], D=2·in_dim(mean‖std, 正常路径)或 in_dim(退化: std 视作 0)
        x = data.mean(dim=1)                                           # 模型已时间池化 → 恒等
        if x.shape[-1] == 2 * self.in_dim:
            mean, std = x[:, :self.in_dim], x[:, self.in_dim:]
        else:
            mean, std = x, torch.zeros_like(x)
        if group_ids is None:
            group_ids = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        if chan_dev_id is None:
            raise ValueError("two_stage_hier_head 需要 chan_dev_id (走派生数据路径; D1)")

        z = self.w_in(mean)
        desc_in = [mean.detach(), std.detach()]                        # sg: 描述子只读, 分类梯度不得经此重塑内容
        if self.concat_norm_stats and norm_stats is not None:
            desc_in.append(torch.arcsinh(norm_stats.to(x.dtype)))      # LN 抹掉的 (loc,scale)=持久硬件特征 → 归描述子
        c = self.desc_ln(self.g_desc(torch.cat(desc_in, dim=-1)))
        if self.id_mode == 'film':
            z = z * (1 + self.film_g(c)) + self.film_b(c)
        elif self.id_mode == 'lowrank':
            lr_source = mean if self.lowrank_input == 'full' else z
            z = z + self.lr_U(self.lr_g(c) * self.lr_V(lr_source))
        else:
            z = z + self.add_proj(c)

        # ── Stage A: 设备内读出 (组键 = sample × MAXDEV + device) ──
        keyA = group_ids.long() * (int(chan_dev_id.max()) + 1) + chan_dev_id.long()
        padA, validA, ginvA, _ = self._pad_rows(z, keyA)               # [G, maxA, h]
        cntA = validA.sum(dim=1, keepdim=True).clamp(min=1).to(z.dtype)
        meanA = padA.sum(dim=1) / cntA                                 # 显式均值 = 稳定对称读出
        score = self.poolA_k(padA) @ (self.poolA_q / self.h ** 0.5)    # [G, maxA]
        score = score.masked_fill(~validA, float('-inf'))
        attnA = (torch.softmax(score, dim=1).unsqueeze(-1) * padA).sum(dim=1)
        g = meanA + self.alpha * attnA                                 # [G, h] (α=0 起步)

        # ── Stage B: 设备间读出 (组键 = sample; 每设备恰一 token) ──
        samp_g = group_ids.new_zeros(padA.shape[0])
        samp_g[ginvA] = group_ids.long()
        padB, validB, _, _ = self._pad_rows(g, samp_g)                 # [bs, maxD, h]
        cntB = validB.sum(dim=1, keepdim=True).clamp(min=1).to(z.dtype)
        g_bar = padB.sum(dim=1) / cntB                                 # [bs, h] 均值 token
        add_mask = (~validB).unsqueeze(1).unsqueeze(2).to(z.dtype) * torch.finfo(z.dtype).min
        kv = padB * validB.unsqueeze(-1).to(z.dtype)
        q = self.seeds.unsqueeze(0).expand(padB.shape[0], -1, -1)
        for blk in self.pma_blocks:
            q = blk(q, kv, mask=add_mask)
        if self.use_post_projection:
            g_bar = self.post_proj(g_bar)                              # [bs, post_dim]
            q = self.post_proj(q)                                      # [bs, M, post_dim], 共享 B
        else:
            q = self.out_norm(q)                                       # 默认 B 的原始路径 [bs, M, h]
        gated_q = self.betas.view(1, -1, 1) * q                         # beta 在 post-proj 后，零门严格为零
        u = torch.cat([g_bar, gated_q.reshape(padB.shape[0], -1)], dim=-1)
        self._pooled_out = u                                           # 集合表征暴露 (disent/诊断同款协议)
        return self.classifier(u)


@MODEL.register_module("mlp_set_classification_head")
class MLPSetClassificationHead(nn.Module):
    """
    最简的置换+数量不变分类头 (Deep Sets 形式), 作为 "encoder 是否已学好融合 / 简单头够不够" 的 floor 基线:
      [total, patch, in_dim] → mean(patch) → 每 channel 过 φ-MLP 抬维 → 按 group_ids 在样本内 mean → ρ-MLP → class
    无注意力。channel 融合 = (φ 抬维后) 样本内均值, 对 channel 顺序/数量天然不变。
    """
    accepts_group_ids = True

    def __init__(self, class_num, in_dim, hidden_dim=1024, embed_dim=None,
                 concat_norm_stats=False, norm_stat_dim=2, multivariate_num=None, reduction=None):
        super().__init__()
        self.in_dim = in_dim
        self.concat_norm_stats = concat_norm_stats
        embed_dim = embed_dim if embed_dim is not None else hidden_dim
        phi_in = in_dim + (norm_stat_dim if concat_norm_stats else 0)
        self.phi = build_model(dict(name='common_MLP', in_dim=phi_in, hidden_dim=hidden_dim,
                                    out_dim=embed_dim, num_layers=2))
        self.rho = build_model(dict(name='common_MLP', in_dim=embed_dim, hidden_dim=hidden_dim,
                                    out_dim=class_num, num_layers=2))

    def forward(self, data, shuffle=False, num_channels=None, group_ids=None, norm_stats=None):
        x = data.mean(dim=1)                                       # [total, in_dim] 时间池化
        if self.concat_norm_stats and norm_stats is not None:
            x = torch.cat([x, torch.arcsinh(norm_stats.to(x.dtype))], dim=-1)
        x = self.phi(x)                                           # [total, embed]  per-channel 抬维
        if group_ids is not None:                                # 样本内 mean (置换+数量不变)
            unique, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
            bs = unique.shape[0]
            pooled = x.new_zeros(bs, x.shape[1]).index_add_(0, inverse, x)
            counts = torch.bincount(inverse, minlength=bs).clamp(min=1).unsqueeze(-1).to(x.dtype)
            pooled = pooled / counts
        else:
            m = num_channels if num_channels is not None else data.shape[0]
            pooled = x.view(data.shape[0] // m, m, x.shape[1]).mean(dim=1)
        return self.rho(pooled)                                   # [bs, class]


@MODEL.register_module("deformable_set_head")
class DeformableSetHead(nn.Module):
    """坐标驱动的可变形集合融合头 (置换+数量不变)。
    每通道特征 → 内容派生坐标 c_i=tanh(MLP); M 个可学采样锚点 s_m 在坐标空间; 坐标核 w=exp(-‖c_i-s_m‖²/τ)
    在【样本内】软聚合通道 (kernel-weighted, 免 segmented-softmax, 稳) → 拼 M 个采样 → ρ → class。
    缺通道 = 坐标空间变稀疏可插值; floor 对照 = mlp_set_classification_head (盲均值) / PMA 层级头。"""
    accepts_group_ids = True

    def __init__(self, class_num, in_dim, hidden_dim=1024, embed_dim=256, coord_dim=8,
                 num_anchors=8, tau=1.0, concat_norm_stats=False, norm_stat_dim=2,
                 use_geo=False, num_antennas=3, compete=False, coord_val=False,
                 coord_src="content", clsb_dim=768, multivariate_num=None, reduction=None):
        super().__init__()
        self.in_dim = in_dim
        self.concat_norm_stats = concat_norm_stats
        self.M = int(num_anchors)
        self.tau = float(tau)
        self.use_geo = bool(use_geo)
        self.num_antennas = int(num_antennas)
        self.compete = bool(compete)
        self.coord_val = bool(coord_val)
        self.coord_src = str(coord_src)                 # content(内容MLP) | clsb(CLS-B身份当坐标, 跨样本稳定)
        self.wants_cls_b = (self.coord_src == "clsb")   # =True 时模型把 encoder._cls_b_out 传进 forward
        if self.wants_cls_b:
            self.clsb_proj = nn.Linear(clsb_dim, coord_dim)
        self.log_tau = nn.Parameter(torch.zeros(self.M))   # 每锚点可学带宽 (compete 模式用)
        phi_in = in_dim + (norm_stat_dim if concat_norm_stats else 0)
        self.coord = build_model(dict(name='common_MLP', in_dim=phi_in, hidden_dim=hidden_dim,
                                      out_dim=coord_dim, num_layers=2))
        self.value = build_model(dict(name='common_MLP', in_dim=phi_in, hidden_dim=hidden_dim,
                                      out_dim=embed_dim, num_layers=2))
        self.anchors = nn.Parameter(torch.randn(self.M, coord_dim) * 0.5)
        if self.coord_val:   # 坐标方向进 value (Point Transformer 式): v_i += θ(c_i - s_m)
            self.pos_proj = nn.Linear(coord_dim, embed_dim)
        if self.use_geo:   # 结构参考: 样本内 (device,antenna) 槽位的因子化可学嵌入 (加到坐标上)
            self.dev_emb = nn.Embedding(8, coord_dim)
            self.ant_emb = nn.Embedding(4, coord_dim)
            nn.init.normal_(self.dev_emb.weight, std=0.3)
            nn.init.normal_(self.ant_emb.weight, std=0.3)
        self.rho = build_model(dict(name='common_MLP', in_dim=embed_dim * self.M, hidden_dim=hidden_dim,
                                    out_dim=class_num, num_layers=2))

    def forward(self, data, shuffle=False, num_channels=None, group_ids=None, norm_stats=None, cls_b=None):
        x = data.mean(dim=1)                                              # [N, in_dim] 时间池化
        if self.concat_norm_stats and norm_stats is not None:
            x = torch.cat([x, torch.arcsinh(norm_stats.to(x.dtype))], dim=-1)
        if group_ids is not None:
            _, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
            bs = int(inverse.max()) + 1
        else:
            m = num_channels if num_channels is not None else x.shape[0]
            bs = x.shape[0] // m
            inverse = torch.arange(bs, device=x.device).repeat_interleave(m)
        if self.wants_cls_b and cls_b is not None:
            co = self.clsb_proj(cls_b.to(x.dtype))                        # [N, coord_dim] CLS-B 身份坐标(跨样本稳定)
        else:
            co = self.coord(x)                                            # [N, coord_dim] 内容派生坐标
        if self.use_geo:   # 结构参考: 样本内 token 序 → device=序//A、antenna=序%A 的因子化槽嵌入 (加到坐标)
            N = x.shape[0]
            cnt = torch.zeros(bs, device=x.device).index_add_(0, inverse, torch.ones(N, device=x.device)).long()
            start = torch.zeros(bs, device=x.device, dtype=torch.long)
            start[1:] = torch.cumsum(cnt, 0)[:-1]
            within = torch.arange(N, device=x.device) - start[inverse]
            co = co + self.dev_emb((within // self.num_antennas).clamp(max=7)) + self.ant_emb((within % self.num_antennas).clamp(max=3))
        c = torch.tanh(co)                                                # [N, coord_dim] 有界坐标
        v = self.value(x)                                                 # [N, embed]
        d2 = ((c.unsqueeze(1) - self.anchors.unsqueeze(0)) ** 2).sum(-1)   # [N, M]
        if self.compete:   # v2 锚点竞争: 每通道沿锚点维 softmax(责任度)+ 每锚点可学带宽 → 治"一通道点亮所有锚点"的冗余/塌缩
            tau_m = torch.nn.functional.softplus(self.log_tau).clamp(min=0.05)
            w = torch.softmax(-d2 / tau_m, dim=1).to(v.dtype)             # [N, M] 沿 m 归一(竞争)
        else:
            w = torch.exp(-d2 / self.tau).to(v.dtype)                     # [N, M] v1 独立高斯核
        embed = v.shape[1]
        samps, dens = [], []
        for mm in range(self.M):                                          # M 小, 逐锚点 segmented 加权和
            wm = w[:, mm]
            vm = (v + self.pos_proj(c - self.anchors[mm]).to(v.dtype)) if self.coord_val else v   # 坐标方向进 value
            samps.append(vm.new_zeros(bs, embed).index_add_(0, inverse, vm * wm.unsqueeze(-1)))
            dens.append(w.new_zeros(bs).index_add_(0, inverse, wm))
        samp = torch.stack(samps, 1) / (torch.stack(dens, 1).unsqueeze(-1) + 1e-6)   # [bs, M, embed]
        return self.rho(samp.reshape(bs, -1))                             # [bs, class]
