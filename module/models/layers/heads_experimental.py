"""
实验性 channel-attention 组件 (Dir-2 路线): 让 encoder 内部把通道池化进一组 seeds,
分类头 (SeedClassificationHead) 直接读这些 seeds 分类。

当前主线 (Dir-1) 用 head 侧聚合 (dynamic_channel_hierarchical_head / mlp_set_classification_head),
这些默认不启用, 保留作对照与后续实验。要用时在 encoder 的 AttentionBlock_config 里启用
ChannelAttentionA/B/C, 并把 cls_head 换成 seed_classification_head (需 model 构建后 bind 到最后一层)。
"""
import torch
import torch.nn as nn
from core.registries import build_model, MODEL
from .blocks import FlexMHA


@MODEL.register_module("ChannelCrossAttention")
@MODEL.register_module("ChannelAttentionA")
class ChannelAttentionA(nn.Module):
    '''Variant A: seeds read channels → flatten/MLP pool → broadcast/concat → MLP writeback (no attn on write)'''
    def __init__(
        self,
        d_model: int = 768,
        num_seeds: int = 16,
        num_heads: int = 8,
        d_kv: int = 64,
        multivariate_num: int = 54,
        dropout_rate: float = 0.1,
        ffn_hidden: int = None,
    ):
        super().__init__()
        self.multivariate_num = multivariate_num
        self.num_seeds = num_seeds
        self.d_model = d_model
        ffn_hidden = ffn_hidden if ffn_hidden is not None else d_model * 2

        # Prenorm + seeds read channels
        self.norm_seeds = nn.LayerNorm(d_model)
        self.norm_kv1   = nn.LayerNorm(d_model)
        self.attn_read  = FlexMHA(d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                                   dropout_rate=dropout_rate, attn_implementation='sdpa')

        # Seeds flatten → 1D summary MLP
        self.seeds_pool_mlp = nn.Sequential(
            nn.Linear(num_seeds * d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(ffn_hidden, d_model),
        )

        # Concat(x, broadcast(summary)) → MLP
        self.norm_ch   = nn.LayerNorm(d_model)
        self.norm_sum  = nn.LayerNorm(d_model)
        self.fuse_mlp = nn.Sequential(
            nn.Linear(2 * d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(ffn_hidden, d_model),
        )

        # Learnable seeds + stash
        self.seeds = nn.Parameter(torch.randn(num_seeds, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout_rate)
        self.last_seeds: torch.Tensor = None

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, output_attentions=False):
        m = self.multivariate_num
        bsm, patch_num, d = hidden_states.shape
        bs = bsm // m

        # [bs*m, p, d] → [bs*p, m, d]
        x = hidden_states.view(bs, m, patch_num, d).permute(0, 2, 1, 3).reshape(bs * patch_num, m, d)
        seeds = self.seeds.unsqueeze(0).expand(bs * patch_num, -1, -1)

        # Seeds read channels
        q_attn, attn_w = self.attn_read(
            self.norm_seeds(seeds), encoder_states=self.norm_kv1(x),
            output_attentions=output_attentions,
        )
        seeds = seeds + q_attn

        # Seeds flatten → MLP pool → broadcast → concat → MLP
        bsp, n_seeds, d_m = seeds.shape
        summary = self.seeds_pool_mlp(seeds.reshape(bsp, n_seeds * d_m))
        summary_b = summary.unsqueeze(1).expand(-1, m, -1)
        fused = torch.cat([self.norm_ch(x), self.norm_sum(summary_b)], dim=-1)
        x = x + self.dropout(self.fuse_mlp(fused))

        # Reshape back: [bs*p, m, d] → [bs*m, p, d]
        x = x.view(bs, patch_num, m, d).permute(0, 2, 1, 3).reshape(bsm, patch_num, d)

        # Stash seeds for cls_head
        self.last_seeds = seeds.view(bs, patch_num, self.num_seeds, d).mean(dim=1)

        return x, attn_w if output_attentions else None


@MODEL.register_module("ChannelAttentionB")
class ChannelAttentionB(nn.Module):
    '''Variant B: Perceiver-style two cross-attns (seeds read channels + channels read seeds) + channel identity'''
    def __init__(
        self,
        d_model: int = 768,
        num_seeds: int = 16,
        num_heads: int = 8,
        d_kv: int = 64,
        multivariate_num: int = 54,
        dropout_rate: float = 0.1,
        channel_identity_type: str = 'learnable',
    ):
        super().__init__()
        self.multivariate_num = multivariate_num
        self.num_seeds = num_seeds
        self.d_model = d_model
        self.channel_identity_type = channel_identity_type

        # Seeds read channels
        self.norm_seeds = nn.LayerNorm(d_model)
        self.norm_kv1   = nn.LayerNorm(d_model)
        self.attn_read  = FlexMHA(d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                                   dropout_rate=dropout_rate, attn_implementation='sdpa')

        # Channels read seeds
        self.norm_ch  = nn.LayerNorm(d_model)
        self.norm_kv2 = nn.LayerNorm(d_model)
        self.attn_write = FlexMHA(d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                                   dropout_rate=dropout_rate, attn_implementation='sdpa')

        # Learnable seeds + channel identity
        self.seeds = nn.Parameter(torch.randn(num_seeds, d_model) * 0.02)
        if channel_identity_type == 'learnable':
            self.channel_identity = nn.Parameter(torch.randn(multivariate_num, d_model) * 0.02)
        else:
            self.channel_identity = None

        self.dropout = nn.Dropout(dropout_rate)
        self.last_seeds: torch.Tensor = None

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, output_attentions=False):
        m = self.multivariate_num
        bsm, patch_num, d = hidden_states.shape
        bs = bsm // m

        # [bs*m, p, d] → [bs*p, m, d]
        x = hidden_states.view(bs, m, patch_num, d).permute(0, 2, 1, 3).reshape(bs * patch_num, m, d)

        # Add channel identity if enabled
        if self.channel_identity is not None:
            x = x + self.channel_identity.unsqueeze(0)

        seeds = self.seeds.unsqueeze(0).expand(bs * patch_num, -1, -1)

        # Step 1: Seeds read channels
        q_attn, _ = self.attn_read(
            self.norm_seeds(seeds), encoder_states=self.norm_kv1(x),
        )
        seeds = seeds + q_attn

        # Step 2: Channels read seeds
        x_attn, attn_w = self.attn_write(
            self.norm_ch(x), encoder_states=self.norm_kv2(seeds),
            output_attentions=output_attentions,
        )
        x = x + self.dropout(x_attn)

        # Reshape back: [bs*p, m, d] → [bs*m, p, d]
        x = x.view(bs, patch_num, m, d).permute(0, 2, 1, 3).reshape(bsm, patch_num, d)

        # Stash seeds for cls_head
        self.last_seeds = seeds.view(bs, patch_num, self.num_seeds, d).mean(dim=1)

        return x, attn_w if output_attentions else None


@MODEL.register_module("ChannelAttentionC")
class ChannelAttentionC(nn.Module):
    '''Variant C: Register-token style, one self-attn over [seeds; channels] concatenated'''
    def __init__(
        self,
        d_model: int = 768,
        num_seeds: int = 16,
        num_heads: int = 8,
        d_kv: int = 64,
        multivariate_num: int = 54,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.multivariate_num = multivariate_num
        self.num_seeds = num_seeds
        self.d_model = d_model

        # Single self-attn over [seeds; channels]
        self.norm_tokens = nn.LayerNorm(d_model)
        self.attn_self = FlexMHA(d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                                  dropout_rate=dropout_rate, attn_implementation='sdpa')

        # Learnable seeds
        self.seeds = nn.Parameter(torch.randn(num_seeds, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout_rate)
        self.last_seeds: torch.Tensor = None

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, output_attentions=False):
        m = self.multivariate_num
        bsm, patch_num, d = hidden_states.shape
        bs = bsm // m

        # [bs*m, p, d] → [bs*p, m, d]
        x = hidden_states.view(bs, m, patch_num, d).permute(0, 2, 1, 3).reshape(bs * patch_num, m, d)
        seeds = self.seeds.unsqueeze(0).expand(bs * patch_num, -1, -1)

        # Concatenate seeds and channels
        tokens = torch.cat([seeds, x], dim=1)  # [bs*p, num_seeds + m, d]

        # Single self-attn
        t_attn, attn_w = self.attn_self(
            self.norm_tokens(tokens), output_attentions=output_attentions,
        )
        tokens = tokens + self.dropout(t_attn)

        # Split back
        seeds_out = tokens[:, :self.num_seeds]
        x = tokens[:, self.num_seeds:]

        # Reshape back: [bs*p, m, d] → [bs*m, p, d]
        x = x.view(bs, patch_num, m, d).permute(0, 2, 1, 3).reshape(bsm, patch_num, d)

        # Stash seeds for cls_head
        self.last_seeds = seeds_out.view(bs, patch_num, self.num_seeds, d).mean(dim=1)

        return x, attn_w if output_attentions else None


@MODEL.register_module("seed_classification_head")
class SeedClassificationHead(nn.Module):
    """
    直接消费 encoder 内 ChannelAttention{A,B,C} 暂存的 last_seeds 作为输入。

    用法:
        cls_head = SeedClassificationHead(...)
        cls_head.bind(model.encoder.attn_block_list[-1].channel_attn)   # 绑定最后一层
        # 之后 forward 时, 传入的 `data` 参数被忽略, 直接从绑定模块读取 last_seeds

    输入: 绑定模块的 last_seeds [bs, num_seeds, d_model]
    流程: (可选 LayerNorm) → pool ('flatten' / 'mean') → MLP → class
    """
    def __init__(
        self,
        class_num,
        in_dim,                       # = d_model
        num_seeds: int = 16,
        hidden_dim: int = 1024,
        pool: str = 'flatten',        # 'flatten' | 'mean'
        use_norm: bool = True,
        multivariate_num=None,        # 为了配置兼容, 不使用
        reduction=None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_seeds = num_seeds
        self.pool = pool
        self.norm = nn.LayerNorm(in_dim) if use_norm else nn.Identity()
        # 用 object.__setattr__ 绕过 nn.Module 的自动子模块注册,
        # 避免被绑定的 ChannelAttention 出现在自己的 state_dict 里 (会触发 shared tensor 警告)
        object.__setattr__(self, '_bound_module', None)

        if pool == 'flatten':
            head_in = num_seeds * in_dim
        elif pool == 'mean':
            head_in = in_dim
        else:
            raise ValueError(f"unknown pool: {pool}")
        self.classifier = build_model(dict(
            name='common_MLP',
            in_dim=head_in, hidden_dim=hidden_dim,
            out_dim=class_num, num_layers=2,
        ))

    def bind(self, channel_attn_module):
        """运行时绑定到一个 ChannelAttention 实例, 之后 forward 自动取它的 last_seeds"""
        object.__setattr__(self, '_bound_module', channel_attn_module)

    def forward(self, data=None):
        if self._bound_module is None:
            raise RuntimeError(
                "SeedClassificationHead 未绑定 ChannelAttention; "
                "请在 model 构建后调用 cls_head.bind(<某层 channel_attn>)"
            )
        seeds = self._bound_module.last_seeds                            # [bs, num_seeds, d_model]
        if seeds is None:
            raise RuntimeError("bound module 还没有 forward 过, last_seeds 为空")
        seeds = self.norm(seeds)
        if self.pool == 'flatten':
            seeds = seeds.reshape(seeds.shape[0], -1)                    # [bs, num_seeds*d_model]
        else:
            seeds = seeds.mean(dim=1)                                    # [bs, d_model]
        return self.classifier(seeds)
