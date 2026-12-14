"""
通道变体 (channel variation) —— eval / train 的 device/antenna 选择增强。

把每个样本按一组 variant spec 派生成多个变体样本 (类似数据增强), 用一个 Dataset 包装器实现,
不改各 dataset 的构造器 (避免侵入 v1/v2 的加载逻辑)。group_ids 由 collator 按 csi.shape[0] 重建,
所以每样本通道数变化天然支持。**不碰 subcarrier 维** (子载波仍由 config 的 subcarrier_num 等间隔采样控制)。

════════════════════════════ 怎么用 (USAGE) ════════════════════════════
- train / val 变体: 在 config 里配 train_channel_variation / val_channel_variation (训练期生效)。
- test 变体: **不放 config** —— 测试期调用时显式传给 evaluate_test (test 是测试时才决定的;
            要复用 val 的就把 config['val_channel_variation'] 读出来传进去)。
可选 channel_variation_seed (默认 12345)。

▶ 测试 (派生多种 device/antenna 配置, 评估鲁棒性): 变体调用时传入 (不放 config):
    cv = {'mode': 'separate',     # 'separate'=每变体各出一个结果 | 'combined'=合并出一个结果
          'variants': ['raw', {'da_index': [0, 4, 5]}, {'random': 3}]}
    results = pipe.evaluate_test(test_file='widar3_indomain_single', test_channel_variation=cv)
    # mode='separate' -> {标签: metrics};  'combined' -> 单个 metrics;  不传 cv -> 普通单次评估。
    # 默认用 eval_batch_size。

▶ 训练增强 (train_channel_variation): 把变体当数据增强, 1 样本 -> K 样本, 训练集扩大; 照常 pipe.train()。
    config['train_channel_variation'] = ['raw', {'random': 4}]    # 总是合并扩展, 不看 mode

▶ 训练期变体监控 (val_channel_variation): 训练中随时观察各变体的验证准确率。
    config['val_channel_variation'] = {'mode':'separate', 'variants':['raw', {'da_index':[0,4,5]}, {'random_device':2}]}
    # mode='separate' -> HF Trainer 每次评估各出一个 eval_<标签>_accuracy (训练日志 / TensorBoard 里分别可见;
    #                    评估频率 = logging_steps, 当前 1000 步一次); load_best_model 自动用第一个变体(通常 raw)。
    # mode='combined' -> 所有变体合并成一个 eval_accuracy。

▶ v2 多数据集 (device/antenna 数因数据集而异 -> 按 dataset_key 分别给):
    'variants': {'widar3_0': ['raw', {'da_index':[0,4,5]}], 'xrf55_0': ['raw', {'devices':[0,1]}]}
    # 缺省 key 走 'default'/'*'; 都没有则视为 ['raw']。单数据集直接给 list 即可。

────────────────────────── spec 类型 ──────────────────────────
  'raw'                                   原样, 不动
  {'devices':[...], 'antennas':[...]}     按序号显式选 (笛卡尔积; 缺省的维=全选)
  {'da_index':[...]}                      按展平 (device,antenna) 序号选, p = d*A + a (device-major,
                                          例: 2device×3antenna 共 6 根, 编号 0~5)
  {'random': k}                           在 D*A 个 (device,antenna) 位置里随机选 k 个
  {'random_cover': k}                     随机选 exact-k 个位置，同时保证每个 device 至少保留 1 条 link
  {'random_device': k}                    随机选 k 个 device, 天线全选
  {'zero_devices': [...]}                 保持原 D×A×S 形状，将指定 device 的所有 CSI 行置零
  {'zero_da_index': [...]}                保持原形状，将指定展平 (device,antenna) 槽位的 CSI 行置零
  (任意 dict spec 可加 'name':'xxx' 字段, 作为 separate 模式的结果标签; 否则按类型+序号自动命名)

────────────────────────── 实现要点 ──────────────────────────
通道布局: row-major device -> antenna -> subcarrier ('das', widar3 v1 + 所有 v2);
          xrf55_official v1 例外, 是 device -> subcarrier -> antenna ('dsa'), 已自动特判。
(D,A,S) 来源: v1 从 dataset_name + chosen_*; v2 derived 从 datasets[key] 的 devices/num_antennas/
          num_subcarriers_stored; v2 raw 从 name_to_idx 槽位数 + subcarrier_num。
随机按 (样本下标, spec 下标) 播种 -> 可复现。base 数据集应保持 "raw" (不要预先 chosen_devices),
变体选择基于完整通道集进行。
"""
import multiprocessing as mp

import torch
from torch.utils.data import Dataset


def _make_source_key_fn():
    '''返回把完整派生 key (widar3_0_amp_f16_sub3_ts200_v1) 映射到源 key (widar3_0) 的函数; 失败则恒等。'''
    try:
        from module.datasets_info import get_source_key
        return get_source_key
    except Exception:
        return lambda k: k


# ────────────────────────── spec 解析 ──────────────────────────
def _all_da_pairs(D, A):
    return [(d, a) for d in range(D) for a in range(A)]


def _random_pairs_covering_devices(D, A, k, rng):
    """抽取 exact-k 个 ``(device, antenna)``，并覆盖全部 device。

    先为每台设备独立抽取一条 anchor link，再从剩余位置无放回补足到 k。
    该构造保证不会把整台设备从训练视图中删除；返回前按 device-major 排序，
    因而不会把“顺序扰动”混入 Drop 增强。
    """
    total = D * A
    if D <= 0 or A <= 0:
        raise ValueError(f"random_cover 需要正拓扑，得到 D={D}, A={A}")
    if not (D <= k <= total):
        raise ValueError(
            f"random_cover={k} 无法覆盖全部 {D} 个 device；合法范围为 [{D}, {total}]"
        )

    selected = []
    for d in range(D):
        a = int(torch.randint(A, (), generator=rng).item())
        selected.append(d * A + a)

    extra = k - D
    if extra:
        selected_set = set(selected)
        remaining = [p for p in range(total) if p not in selected_set]
        pick = torch.randperm(len(remaining), generator=rng)[:extra].tolist()
        selected.extend(remaining[i] for i in pick)

    return [(p // A, p % A) for p in sorted(selected)]


def _spec_to_da_pairs(spec, D, A, rng):
    """把一个 spec 解析成保留的 (device, antenna) pair 列表; 'raw' 返回 None (全保留)。"""
    if spec == 'raw' or spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"无法识别的 channel variation spec: {spec!r}")

    if 'da_index' in spec:
        return [(p // A, p % A) for p in spec['da_index']]
    if 'random_cover' in spec:
        return _random_pairs_covering_devices(D, A, int(spec['random_cover']), rng)
    if 'random' in spec:
        k = int(spec['random'])
        allp = _all_da_pairs(D, A)
        if not (0 < k <= len(allp)):
            raise ValueError(f"random={k} 超出 (device,antenna) 总数 {len(allp)}")
        pick = torch.randperm(len(allp), generator=rng)[:k].tolist()
        return sorted(allp[i] for i in pick)
    if 'random_device' in spec:
        k = int(spec['random_device'])
        if not (0 < k <= D):
            raise ValueError(f"random_device={k} 超出 device 总数 {D}")
        devs = sorted(torch.randperm(D, generator=rng)[:k].tolist())
        return [(d, a) for d in devs for a in range(A)]
    if 'rand_ant_per_dev' in spec:   # 每个 device 独立随机选 k 根天线 (降算力: 每设备只留少数天线, 保设备覆盖)
        k = int(spec['rand_ant_per_dev'])
        if not (0 < k <= A):
            raise ValueError(f"rand_ant_per_dev={k} 超出天线总数 {A}")
        pairs = []
        for d in range(D):
            ants = sorted(torch.randperm(A, generator=rng)[:k].tolist())
            pairs.extend((d, a) for a in ants)
        return pairs
    # 显式 devices/antennas (缺省=全选)
    devs = spec.get('devices', list(range(D)))
    ants = spec.get('antennas', list(range(A)))
    return [(d, a) for d in devs for a in ants]


def _rows_for_pairs(pairs, D, A, S, order):
    """给定保留的 (d,a) pairs, 返回展平 channel 轴上要保留的行索引 (含每个 pair 的所有 subcarrier)。"""
    rows = []
    for (d, a) in pairs:
        for s in range(S):
            if order == 'das':       # device -> antenna -> subcarrier
                rows.append(d * (A * S) + a * S + s)
            elif order == 'dsa':     # device -> subcarrier -> antenna (xrf55_official v1)
                rows.append(d * (S * A) + s * A + a)
            else:
                raise ValueError(f"未知通道布局 order={order!r}")
    return torch.tensor(rows, dtype=torch.long)


def _zero_pairs(spec, D, A):
    """解析保持固定宽度的置零变体；非置零 spec 返回 ``None``。"""
    if not isinstance(spec, dict):
        return None
    if 'zero_devices' in spec:
        devices = [int(d) for d in spec['zero_devices']]
        if len(set(devices)) != len(devices) or any(d < 0 or d >= D for d in devices):
            raise ValueError(f"zero_devices 必须是不重复的合法 device index；D={D}, got={devices}")
        return [(d, a) for d in devices for a in range(A)]
    if 'zero_da_index' in spec:
        indices = [int(p) for p in spec['zero_da_index']]
        if len(set(indices)) != len(indices) or any(p < 0 or p >= D * A for p in indices):
            raise ValueError(
                f"zero_da_index 必须是不重复的合法 (device,antenna) 展平槽位；"
                f"D={D}, A={A}, got={indices}"
            )
        return [(p // A, p % A) for p in indices]
    return None


def variant_label(spec, i):
    if spec == 'raw' or spec is None:
        return 'raw'
    if isinstance(spec, dict):
        if 'name' in spec:
            return str(spec['name'])
        for k in (
            'zero_devices', 'zero_da_index', 'da_index', 'random_cover',
            'random', 'random_device', 'rand_ant_per_dev', 'devices',
        ):
            if k in spec:
                return f"{k}_{i}"
    return f"v{i}"


# ────────────────────────── 布局解析 ──────────────────────────
def _resolve_layout(base, base_idx, key, sample, csi_key):
    """返回该样本(基于其所属 dataset)的 (D, A, S, order)。"""
    # Paper-v2 raw samples carry row-aligned structural ids after native
    # subcarrier selection/canonicalization.  Prefer these ids over guessing
    # from source-specific storage shapes.  They also correctly account for
    # XRFv2 receiver-axis promotion and Exposing's four virtual frequency
    # groups.
    if (
        'subcarrier_coords' in sample
        and 'chan_dev_id' in sample
        and 'chan_geo_id' in sample
    ):
        dev = torch.as_tensor(sample['chan_dev_id']).reshape(-1)
        geo = torch.as_tensor(sample['chan_geo_id']).reshape(-1)
        total = int(sample[csi_key].shape[0])
        if dev.numel() != total or geo.numel() != total:
            raise ValueError(
                "row-level topology ids must align with CSI rows: "
                f"dev={dev.numel()}, geo={geo.numel()}, csi={total}"
            )
        chosen_sub = getattr(base, 'chosen_subcarriers', None)
        S = len(chosen_sub) if chosen_sub is not None else None
        if not S:
            raise ValueError(
                "row-level topology resolution requires a positive folded "
                "subcarrier count"
            )
        if total % S != 0:
            raise ValueError(
                f"raw sample row count {total} is not divisible by S={S}"
            )
        # Structural ids can preserve original device numbers after an
        # explicit subset; the variation API, however, indexes the present
        # device set locally.  Only cardinality is needed for canonical rows.
        devices = torch.unique(dev, sorted=True)
        D = int(devices.numel())
        links_per_device = []
        for device_id in devices:
            links_per_device.append(
                int(torch.unique(geo[dev == device_id]).numel())
            )
        if not links_per_device or len(set(links_per_device)) != 1:
            raise ValueError(
                "channel variation currently requires an equal number of "
                f"present links per device, got {links_per_device}"
            )
        A = links_per_device[0]
        if total != D * A * S:
            raise ValueError(
                f"topology ids imply D*A*S={D}*{A}*{S}, but CSI has {total} rows"
            )
        return D, A, S, 'das'

    # v1 CsiDataset
    if hasattr(base, 'dataset_name') and hasattr(base, 'chosen_subcarriers'):
        S = len(base.chosen_subcarriers)
        if base.dataset_name == 'widar3':
            D = len(base.chosen_devices) if base.chosen_devices is not None else 6
            A = len(base.chosen_antennas) if base.chosen_antennas is not None else 3
            return D, A, S, 'das'
        if base.dataset_name == 'xrf55_official':
            D = len(base.chosen_devices) if base.chosen_devices is not None else 3
            A = len(base.chosen_antennas) if base.chosen_antennas is not None else 3
            return D, A, S, 'dsa'
        raise NotImplementedError(f"channel variation 暂不支持 v1 dataset {base.dataset_name!r}")

    datasets = getattr(base, 'datasets', None)
    if datasets is not None and key in datasets:
        ds = datasets[key]
        # v2 derived (DerivedZarrDataset)
        if hasattr(ds, 'num_antennas') and hasattr(ds, 'devices'):
            D = len(ds.chosen_devices) if ds.chosen_devices is not None else len(ds.devices)
            A = len(ds.chosen_antennas) if ds.chosen_antennas is not None else ds.num_antennas
            S = len(ds._chosen_sub_local) if ds._chosen_sub_local is not None else ds.num_subcarriers_stored
            return D, A, S, 'das'
        # v2 raw (ZarrDataset): D=name_to_idx 槽位数(缺失设备 NaN 填充, 故恒定), S=chosen, A=total//(D*S)
        if hasattr(ds, 'name_to_idx'):
            sample_name = base.global_idx[base_idx][1]
            D = len(list(ds.name_to_idx[sample_name]))
            chosen_sub = getattr(base, 'chosen_subcarriers', None)
            if chosen_sub is None:
                raise NotImplementedError("v2 raw channel variation 需要设置 subcarrier_num (得到固定 S)")
            S = len(chosen_sub)
            total = int(sample[csi_key].shape[0])
            if total % (D * S) != 0:
                raise ValueError(f"raw 样本通道数 {total} 无法按 D={D},S={S} 拆出整数天线数")
            A = total // (D * S)
            return D, A, S, 'das'
    raise NotImplementedError("channel variation: 无法解析该数据集的通道布局 (仅支持 v1 widar3/xrf55, v2 derived/raw)")


# ────────────────────────── 包装器 ──────────────────────────
class ChannelVariationDataset(Dataset):
    """
    把 base 数据集每个样本按 variants 派生成多个变体 (1 -> K 扩展)。
    variants: list (单数据集/对所有 key 通用) 或 dict {dataset_key: [spec,...]} (v2 按 key)。
              dict 缺省 key 走 'default'/'*', 都没有则视为 ['raw']。
    代理 base 的 .lengths / .global_idx (按扩展后顺序), 其余属性透传 base。
    """

    def __init__(self, base, variants, seed=12345):
        self.base_dataset = base   # 命名为 base_dataset 以便 unwrap_dataset 自动解包 (选对 collator / 叠 global-norm)
        self.seed = int(seed)
        self._variants = variants
        self._source_key = _make_source_key_fn()

        gidx = getattr(base, 'global_idx', None)
        # 派生 zarr 的 global_idx key 是完整派生 key (widar3_0_amp_f16_...), 但用户常用源 key (widar3_0)。
        # 若 dict 里有 key 既不匹配完整 key 也不匹配其源 key, 会被静默当 raw (footgun) -> 这里显式告警。
        if isinstance(variants, dict) and gidx is not None:
            base_keys = {k for (k, _) in gidx}
            matchable = base_keys | {self._source_key(k) for k in base_keys} | {'default', '*'}
            unmatched = [k for k in variants if k not in matchable]
            if unmatched:
                import warnings
                warnings.warn(
                    f"[channel_variation] variant key {unmatched} 不匹配任何数据集, 将按 raw 处理 "
                    f"(不会施加任何通道变体!); 数据集 key={sorted(base_keys)}。"
                    f" 派生 zarr 可用源 key (如 widar3_0) 或完整 key。", stacklevel=2)
        plan = []
        for bi in range(len(base)):
            key = gidx[bi][0] if gidx is not None else 'default'
            for si, spec in enumerate(self._specs_for_key(key)):
                plan.append((bi, spec, si))
        self._plan = plan

        base_lengths = getattr(base, 'lengths', None)
        if base_lengths is not None:
            self.lengths = [base_lengths[bi] for (bi, _, _) in plan]
        if gidx is not None:
            self.global_idx = [gidx[bi] for (bi, _, _) in plan]

    def _specs_for_key(self, key):
        v = self._variants
        if not isinstance(v, dict):
            return v
        if key in v:                       # 完整派生 key (widar3_0_amp_f16_...)
            return v[key]
        sk = self._source_key(key)         # 源 key (widar3_0) —— 派生 zarr 常用
        if sk in v:
            return v[sk]
        return v.get('default', v.get('*', ['raw']))

    def __len__(self):
        return len(self._plan)

    def __getitem__(self, i):
        bi, spec, si = self._plan[i]
        sample = self.base_dataset[bi]
        if spec == 'raw' or spec is None:
            return sample
        csi_key = 'inputs' if 'inputs' in sample else 'csi'
        key = self.global_idx[i][0] if hasattr(self, 'global_idx') else 'default'
        D, A, S, order = _resolve_layout(self.base_dataset, bi, key, sample, csi_key)
        rng = torch.Generator().manual_seed(self.seed * 1_000_003 + bi * 131 + si)
        zero_pairs = _zero_pairs(spec, D, A)
        if zero_pairs is not None:
            rows = _rows_for_pairs(zero_pairs, D, A, S, order)
            sample = dict(sample)
            sample[csi_key] = sample[csi_key].clone()
            sample[csi_key][rows] = 0
            # 固定槽位仍然存在，因此 chan_geo_id / chan_dev_id 保持原样。
            return sample
        pairs = _spec_to_da_pairs(spec, D, A, rng)
        if pairs is None:
            return sample
        rows = _rows_for_pairs(pairs, D, A, S, order)
        sample = dict(sample)
        sample[csi_key] = sample[csi_key][rows]
        if 'subcarrier_coords' in sample:
            sample['subcarrier_coords'] = sample['subcarrier_coords'][rows]
        if 'chan_geo_id' in sample:   # 身份必须随保留通道走 (否则缺失/换序下 geo 错位 → ICR 头身份张冠李戴)
            sample['chan_geo_id'] = sample['chan_geo_id'][rows]
        if 'chan_dev_id' in sample:   # device 归属同理随行走 (D1; HLA/两段式头分组不错位)
            sample['chan_dev_id'] = sample['chan_dev_id'][rows]
        return sample

    def __getattr__(self, name):
        # 只在常规查找失败时触发; 透传 base 的其它属性/方法 (如 _type, preprocessing)
        if name in ('base_dataset', '_plan', '_variants', 'seed'):
            raise AttributeError(name)
        return getattr(self.__dict__['base_dataset'], name)


class DynamicChannelVariationDataset(Dataset):
    """每个 base sample / epoch 只生成一个确定性的动态通道视图。

    该包装器与 :class:`ChannelVariationDataset` 的 static4 扩集语义严格分离：
    ``len(dynamic) == len(base)``。每次取样先以 ``raw_probability`` 返回原样；
    否则从 ``keep_counts`` 均匀选择一个 k，并在 D×A link 集中抽取 exact-k。
    ``ensure_all_devices=True`` 时改用 coverage-constrained 抽样：每个训练视图
    至少保留每台设备的一条 link，因此整设备缺席仍可作为结构化测试外推。

    epoch 存在 multiprocessing shared value 中，因此 persistent DataLoader
    workers 会看到 Trainer callback 写入的新 epoch。随机性只由
    ``(seed, epoch, base_index)`` 决定，不依赖 worker/rank 的全局 RNG；DDP、
    persistent workers 与断点恢复下，同一个样本在同一 epoch 得到同一视图。
    """

    def __init__(
        self,
        base,
        keep_counts,
        raw_probability=0.5,
        seed=12345,
        initial_epoch=0,
        ensure_all_devices=False,
    ):
        self.base_dataset = base
        self.seed = int(seed)
        self.raw_probability = float(raw_probability)
        if not (0.0 <= self.raw_probability <= 1.0):
            raise ValueError(f"raw_probability 必须在 [0,1]，得到 {self.raw_probability}")
        self._keep_counts = keep_counts
        self.ensure_all_devices = bool(ensure_all_devices)
        self._source_key = _make_source_key_fn()
        self._epoch = mp.Value('q', int(initial_epoch), lock=True)

        gidx = getattr(base, 'global_idx', None)
        if isinstance(keep_counts, dict) and gidx is not None:
            base_keys = {k for (k, _) in gidx}
            matchable = base_keys | {self._source_key(k) for k in base_keys} | {'default', '*'}
            unmatched = [k for k in keep_counts if k not in matchable]
            if unmatched:
                import warnings
                warnings.warn(
                    f"[channel_variation:dynamic] keep-count key {unmatched} 不匹配任何数据集；"
                    f"数据集 key={sorted(base_keys)}。", stacklevel=2)

        base_lengths = getattr(base, 'lengths', None)
        if base_lengths is not None:
            self.lengths = list(base_lengths)
        if gidx is not None:
            self.global_idx = list(gidx)

    def __len__(self):
        return len(self.base_dataset)

    @property
    def epoch(self):
        with self._epoch.get_lock():
            return int(self._epoch.value)

    def set_epoch(self, epoch):
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)
        # The paper-v2 raw loader also changes its stratified subcarrier
        # representatives per SSL epoch.  Propagate the epoch through stacked
        # augmentation wrappers so both mechanisms remain deterministic.
        base_set_epoch = getattr(self.base_dataset, "set_epoch", None)
        if base_set_epoch is not None:
            base_set_epoch(epoch)

    def _counts_for_key(self, key):
        counts = self._keep_counts
        if isinstance(counts, dict):
            if key in counts:
                counts = counts[key]
            else:
                sk = self._source_key(key)
                counts = counts.get(sk, counts.get('default', counts.get('*')))
        if counts is None:
            raise KeyError(f"dynamic channel variation 没有数据集 {key!r} 的 keep_counts")
        counts = [int(k) for k in counts]
        if not counts:
            raise ValueError("dynamic channel variation 的 keep_counts 不能为空")
        return counts

    def _seed_for(self, base_index):
        # 大奇数混合；显式截到 torch manual_seed 支持的正 63-bit 范围。
        return (self.seed * 1_000_003 + self.epoch * 97_409 + int(base_index) * 131) & ((1 << 63) - 1)

    def _choice_for(self, base_index, key):
        rng = torch.Generator().manual_seed(self._seed_for(base_index))
        if torch.rand((), generator=rng).item() < self.raw_probability:
            return 'raw', rng
        counts = self._counts_for_key(key)
        ci = int(torch.randint(len(counts), (), generator=rng).item())
        kind = 'random_cover' if self.ensure_all_devices else 'random'
        return {kind: counts[ci]}, rng

    def __getitem__(self, i):
        bi = int(i)
        sample = self.base_dataset[bi]
        key = self.global_idx[bi][0] if hasattr(self, 'global_idx') else 'default'
        spec, rng = self._choice_for(bi, key)
        if spec == 'raw':
            return sample

        csi_key = 'inputs' if 'inputs' in sample else 'csi'
        D, A, S, order = _resolve_layout(self.base_dataset, bi, key, sample, csi_key)
        pairs = _spec_to_da_pairs(spec, D, A, rng)
        rows = _rows_for_pairs(pairs, D, A, S, order)
        sample = dict(sample)
        sample[csi_key] = sample[csi_key][rows]
        if 'subcarrier_coords' in sample:
            sample['subcarrier_coords'] = sample['subcarrier_coords'][rows]
        if 'chan_geo_id' in sample:
            sample['chan_geo_id'] = sample['chan_geo_id'][rows]
        if 'chan_dev_id' in sample:
            sample['chan_dev_id'] = sample['chan_dev_id'][rows]
        return sample

    def __getattr__(self, name):
        if name in (
            'base_dataset', '_keep_counts', '_source_key', '_epoch', 'seed',
            'raw_probability', 'ensure_all_devices',
        ):
            raise AttributeError(name)
        return getattr(self.__dict__['base_dataset'], name)


def normalize_channel_variation(cv):
    """把 channel_variation 配置规整为 (mode, variants)。cv 可为 None / list / dict。"""
    if cv is None:
        return None, None
    if isinstance(cv, list):
        return 'separate', cv
    if isinstance(cv, dict):
        if 'variants' in cv:
            return cv.get('mode', 'separate'), cv['variants']
        # 没有 'variants' 外层, 视整个 dict 为按 key 的 variants
        return 'separate', cv
    raise ValueError(f"无法识别的 channel_variation: {cv!r}")
