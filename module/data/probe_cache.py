"""冻结探针特征缓存的 index 打通(包装式, 不动现有 dataset/collator, 如派生 zarr)。
- IndexStamped: 给每个样本盖全局 index (_index)。
- IndexedCollator: 在 batch 上收集成 sample_indices (供模型 _FeatCache 按样本查/填)。
val/test 等没盖 index 的样本会安全降级 (不加 sample_indices)。"""
import torch
from torch.utils.data import Dataset


class IndexStamped(Dataset):
    '''包装 base: __getitem__(i) 在样本 dict 里盖 _index=i。属性名 base_dataset → unwrap_dataset 能解包选对 collator;
    其余属性 (lengths/global_idx/dataset_id_by_source...) 透传 base。'''

    def __init__(self, base):
        self.base_dataset = base

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, i):
        s = dict(self.base_dataset[i])
        s['_index'] = i
        return s

    def __getattr__(self, name):
        if name == 'base_dataset':
            raise AttributeError(name)
        return getattr(self.__dict__['base_dataset'], name)


class IndexedCollator:
    '''包装 base collator: 输出 batch 加 sample_indices (样本全局 index)。样本没 _index (如 val) 则不加, 安全降级。'''

    def __init__(self, base):
        self.base = base

    def __call__(self, samples):
        batch = self.base(samples)
        if samples and all('_index' in s for s in samples):
            batch['sample_indices'] = torch.tensor([int(s['_index']) for s in samples], dtype=torch.long)
        return batch
