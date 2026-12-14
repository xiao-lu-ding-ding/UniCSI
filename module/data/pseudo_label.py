"""幸存通道自蒸馏的伪标签数据集包装器: 把 base 数据集每个样本的 label 换成教师伪标签。
教师 = 已部署校准的模型在"幸存通道子集"上的预测 (无标签适应的类结构信号来源)。
plabel_file: torch.save 的 dict {'plabels': LongTensor[N] (全局标签空间, 按 base 顺序), 'conf': FloatTensor[N], ...}
包装在 ChannelVariationDataset 之下 (base → PseudoLabel → ChannelVariation): 伪标签按 base 索引对齐, 变体扩展不影响。
"""
import torch
from torch.utils.data import Dataset


class PseudoLabelDataset(Dataset):

    def __init__(self, base, plabel_file):
        self.base_dataset = base   # 命名 base_dataset 以便 unwrap_dataset 解包
        d = torch.load(plabel_file, map_location='cpu')
        self._plabels = d['plabels'].long()
        # D7/SCCD: 文件带教师 logits 时附带软目标 (学生 τ²KL; 硬伪标签=退化特例)。fp16 存, 取样转 fp32。
        self._tlogits = d.get('tlogits', None)
        if len(self._plabels) != len(base):
            raise ValueError(f"伪标签数 {len(self._plabels)} != base 样本数 {len(base)} (顺序必须按 base 数据集对齐)")
        print(f"[pseudo_label] train labels ← {plabel_file} (N={len(self._plabels)}, "
              f"教师acc={d.get('acc', float('nan')):.4f}, 平均conf={d['conf'].mean():.3f}"
              f"{', 软目标(tlogits) ON' if self._tlogits is not None else ''})", flush=True)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, i):
        sample = dict(self.base_dataset[i])
        sample['label'] = self._plabels[i].clone()   # 0-dim long, 与原 label 同形
        if self._tlogits is not None:
            sample['soft_label'] = self._tlogits[i].float()   # [C] 教师 logits (SCCD 软 KL)
        return sample

    def __getattr__(self, name):   # lengths/global_idx 等全部透传 (顺序未变, 无需重排)
        if name in ('base_dataset', '_plabels', '_tlogits'):
            raise AttributeError(name)
        return getattr(self.__dict__['base_dataset'], name)
