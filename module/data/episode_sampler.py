"""
Episode batch sampler (full 指纹版 channel-mask MAE 的数据根, C1/C4 共享)。

每个 batch = E 个 episode = E*n 个样本 index, 满足:
  - **同一 episode 内样本同配置** (同 sig=(dataset_id, ...))，这样指纹/matching 才能按通道几何槽对齐;
  - episode 内样本【连续】排布(每 n 个一组)，collator 据此切 episode、末 1 个标 query、前 n-1 标 support;
  - episode 内样本【长度相近】(复用 BucketByLengthSampler 的桶内长度排序), 减少 NaN padding。
这是个 **batch_sampler**(__iter__ 产出 list[int] = 一个 batch 的所有 index), 由 Trainer 的
get_train_dataloader 用 batch_sampler= 注入。DDP 下按 rank 分 batch。
"""
import random
from collections import defaultdict

from torch.utils.data import Sampler


class EpisodeBatchSampler(Sampler):
    def __init__(
        self,
        lengths,                 # per-index 序列长度 (用于桶内排序减 padding)
        sigs,                    # per-index 配置签名 (hashable; 同 sig 才进同 episode)
        episode_size,            # n: 每 episode 样本数 (含 1 个 query)
        episodes_per_batch,      # E: 每 batch 的 episode 数 → batch 含 E*n 样本
        bucket_size=None,
        shuffle=True,
        drop_last=True,          # episode 不满 n / batch 不满 E → 丢
        seed=42,
        num_replicas=1,
        rank=0,
    ):
        self.lengths = list(lengths)
        self.sigs = list(sigs)
        self.n = int(episode_size)
        self.E = int(episodes_per_batch)
        self.bucket_size = bucket_size or (self.n * self.E * 50)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.epoch = 0
        self._by_sig = defaultdict(list)
        for i, s in enumerate(self.sigs):
            self._by_sig[s].append(i)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _build_batches(self):
        rng = random.Random(self.seed + self.epoch)
        episodes = []   # 每项 = [n 个同 sig、长度相近的 index]
        for sig in sorted(self._by_sig, key=lambda x: str(x)):
            idxs = list(self._by_sig[sig])
            if self.shuffle:
                rng.shuffle(idxs)
            for b0 in range(0, len(idxs), self.bucket_size):
                bucket = idxs[b0:b0 + self.bucket_size]
                bucket.sort(key=lambda i: self.lengths[i])     # 桶内按长度排序
                for e0 in range(0, len(bucket), self.n):
                    ep = bucket[e0:e0 + self.n]
                    if len(ep) == self.n:
                        episodes.append(ep)
                    # 不满 n 的尾巴: drop (这里恒丢, 简单且 P0 够用)
        if self.shuffle:
            rng.shuffle(episodes)
        batches = []
        for s0 in range(0, len(episodes), self.E):
            grp = episodes[s0:s0 + self.E]
            if len(grp) < self.E and self.drop_last:
                continue
            batches.append([i for ep in grp for i in ep])      # flatten, episode 连续
        if self.shuffle:
            rng.shuffle(batches)
        if self.num_replicas > 1:                              # DDP: 按 rank 分 batch
            usable = len(batches) // self.num_replicas * self.num_replicas
            batches = batches[:usable]
            batches = batches[self.rank::self.num_replicas]
        return batches

    def __iter__(self):
        for batch in self._build_batches():
            yield batch

    def __len__(self):
        n_ep = sum(len(v) // self.n for v in self._by_sig.values())
        n_batch = n_ep // self.E
        return n_batch // self.num_replicas if self.num_replicas > 1 else n_batch
