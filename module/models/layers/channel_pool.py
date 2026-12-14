import torch
import torch.nn as nn


class _ChannelSetPool(nn.Module):
    """置换+数量不变的通道集合池化 (SAB×k + 1-seed PMA), 逐样本对其通道做强 pooling。
    替代 v0 的 channel-mean (会抹平通道特性 → 无法"跨体系同语义同表征")。
    scatter/mask 语义镜像 DynamicHierarchicalClassificationHead.Stage2 (blocks.py, 已验证)。
    输入 pooled [n_ch, d] (已 time-pool 的每通道特征) + group_ids [n_ch] → s [n_samples, d]。"""
    def __init__(self, d_model, num_heads=8, d_kv=64, ffn_hidden=1024, dropout=0.1, num_sab=1):
        super().__init__()
        from .blocks import _SABBlock, _PMABlock   # 局部 import 避免 init_register 扫描期循环
        self.sab_blocks = nn.ModuleList([
            _SABBlock(d_model, num_heads, d_kv, ffn_hidden, dropout) for _ in range(num_sab)])
        self.seed = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.pma = _PMABlock(d_model, num_heads, d_kv, ffn_hidden, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, pooled, group_ids, n_samples):
        d = pooled.shape[1]
        uniq, inv = torch.unique(group_ids, sorted=True, return_inverse=True)   # 紧凑样本下标
        bs = uniq.shape[0]
        counts = torch.bincount(inv, minlength=bs)
        max_n = int(counts.max())
        offsets = torch.cumsum(counts, 0) - counts
        pos = torch.arange(pooled.shape[0], device=pooled.device) - offsets[inv]   # 样本内位置 (顺序对 PMA 无影响)
        grid = pooled.new_zeros(bs, max_n, d)
        grid[inv, pos] = pooled
        mask = torch.zeros(bs, max_n, device=pooled.device, dtype=torch.bool)
        mask[inv, pos] = True
        add_mask = (~mask).unsqueeze(1).unsqueeze(2).to(dtype=grid.dtype) * torch.finfo(grid.dtype).min
        grid = grid * mask.unsqueeze(-1).to(grid.dtype)
        for sab in self.sab_blocks:
            grid = sab(grid, mask=add_mask)
            grid = grid * mask.unsqueeze(-1).to(grid.dtype)
        q = self.seed.unsqueeze(0).expand(bs, -1, -1)
        q = self.pma(q, grid, mask=add_mask)     # [bs, 1, d]
        q = self.out_norm(q).squeeze(1)          # [bs, d]
        s = pooled.new_zeros(n_samples, d)
        s[uniq] = q                              # 散回原样本下标 (缺席样本=0; floor≥0.5 下不缺席)
        return s
