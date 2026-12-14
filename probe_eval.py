"""Downstream adaptation and evaluation. See README.md for checkpoint usage."""
import json
import os
# stage 默认 pretrain: fit(linear_probing) 会冻结 encoder+skip_recon, 下游在线探针在冻结特征上训 = linear probe

import numpy as np

from module.data.classification_tasks import (
    ClassificationTaskError,
    resolve_classification_task,
)
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V1,
    SUBCARRIER_TOKEN_V2,
    normalize_subcarrier_token_version,
)
from module.pipeline import Pipeline

CKPT = os.environ.get("CSI_FIT_FROM")        # 预训练 checkpoint 目录; 不给=from-scratch(encoder随机, 监督基线用)


def _checkpoint_contract(checkpoint):
    """Read the saved input contract without loading checkpoint tensors."""

    if not checkpoint:
        return {}, {}
    try:
        experiment_dir, _ = Pipeline._checkpoint_root(checkpoint)
    except (FileNotFoundError, NotADirectoryError):
        return {}, {}
    config_path = os.path.join(experiment_dir, "config.json")
    if not os.path.exists(config_path):
        return {}, {}
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    model_config = Pipeline._extract_model_config(payload)
    run_config = (
        payload.get("run_config", {})
        if isinstance(payload, dict)
        else {}
    )
    return (
        model_config if isinstance(model_config, dict) else {},
        run_config if isinstance(run_config, dict) else {},
    )


_CKPT_MODEL_CONFIG, _CKPT_RUN_CONFIG = _checkpoint_contract(CKPT)
_checkpoint_token_version = normalize_subcarrier_token_version(
    _CKPT_MODEL_CONFIG.get(
        "subcarrier_token_version",
        SUBCARRIER_TOKEN_V1,
    )
)
_explicit_token_version = os.environ.get("CSI_SUBCARRIER_TOKEN_VERSION")
_TOKEN_VERSION = normalize_subcarrier_token_version(
    _explicit_token_version or _checkpoint_token_version
)
if (
    CKPT
    and _explicit_token_version is not None
    and _TOKEN_VERSION != _checkpoint_token_version
):
    raise SystemExit(
        "[probe_eval] checkpoint/runtime subcarrier token versions differ: "
        f"checkpoint={_checkpoint_token_version}, runtime={_TOKEN_VERSION}"
    )
_SUBCARRIER_NUM = int(
    os.environ.get(
        "CSI_SUBCARRIER_NUM",
        _CKPT_MODEL_CONFIG.get("subcarrier_num", 3),
    )
)
_SUBCARRIER_FREQ_DIM = int(
    os.environ.get(
        "CSI_SUBCARRIER_FREQ_DIM",
        _CKPT_MODEL_CONFIG.get(
            "subcarrier_freq_embed_dim",
            8 if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2 else 0,
        ),
    )
)
if CKPT and _TOKEN_VERSION == SUBCARRIER_TOKEN_V2:
    checkpoint_k = int(_CKPT_MODEL_CONFIG.get("subcarrier_num", _SUBCARRIER_NUM))
    checkpoint_e = int(
        _CKPT_MODEL_CONFIG.get(
            "subcarrier_freq_embed_dim",
            _SUBCARRIER_FREQ_DIM,
        )
    )
    if checkpoint_k != _SUBCARRIER_NUM or checkpoint_e != _SUBCARRIER_FREQ_DIM:
        raise SystemExit(
            "[probe_eval] K/frequency-embedding width are checkpoint "
            "architecture fields and cannot change downstream: "
            f"checkpoint=({checkpoint_k},{checkpoint_e}), "
            f"runtime=({_SUBCARRIER_NUM},{_SUBCARRIER_FREQ_DIM})"
        )
if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2:
    if _SUBCARRIER_NUM < 1 or _SUBCARRIER_FREQ_DIM < 1:
        raise SystemExit(
            "[probe_eval] paper-v2 requires positive K and frequency embedding "
            f"dimension, got K={_SUBCARRIER_NUM}, E={_SUBCARRIER_FREQ_DIM}"
        )
else:
    _SUBCARRIER_FREQ_DIM = 0

# Preserve historical defaults, but let a versioned checkpoint restore its
# registered encoder preset automatically when the caller did not override it.
os.environ.setdefault(
    "CSI_EXP",
    str(
        _CKPT_RUN_CONFIG.get(
            "csi_exp",
            "hla" if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2 else "exp1",
        )
    ),
)

DS_REQUEST = os.environ.get("CSI_DS", "widar3_0")  # 逻辑分类任务名；兼容旧 source-key 别名
_RATIO = os.environ.get("CSI_RATIO", "0") == "1"   # 用天线间CSI-ratio派生zarr替代amp
if _RATIO and _TOKEN_VERSION == SUBCARRIER_TOKEN_V2:
    raise SystemExit(
        "[probe_eval] v2_stratified_frequency follows the paper's raw-amplitude "
        "input contract and cannot be combined with CSI_RATIO=1"
    )
try:
    _TASK = resolve_classification_task(DS_REQUEST)
    _REPRESENTATION = (
        "raw"
        if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2
        else ("ratio" if _RATIO else "amp")
    )
    _KEYS = _TASK.dataset_keys(_REPRESENTATION)
except ClassificationTaskError as exc:
    raise SystemExit(f"[probe_eval] {exc}") from exc

# 单源任务可沿用 CSI_KEY 覆盖；多源共享标签任务用逗号分隔 CSI_KEYS，数量必须保持一致。
_KEYS_OVERRIDE = os.environ.get("CSI_KEYS")
_KEY_OVERRIDE = os.environ.get("CSI_KEY")
if _KEYS_OVERRIDE:
    _KEYS = tuple(key.strip() for key in _KEYS_OVERRIDE.split(",") if key.strip())
elif _KEY_OVERRIDE:
    if len(_KEYS) != 1:
        raise SystemExit(
            f"[probe_eval] task {_TASK.name!r} 含 {len(_KEYS)} 个来源；"
            "请用 CSI_KEYS=key0,key1 覆盖，不能只给 CSI_KEY"
        )
    _KEYS = (_KEY_OVERRIDE,)
try:
    _CLASSIFICATION_LAYOUT = _TASK.classification_layout(
        _REPRESENTATION,
        dataset_keys=_KEYS,
        allow_noncanonical=(
            os.environ.get("CSI_ALLOW_NONCANONICAL_TASK", "0")
            in ("1", "true", "True")
        ),
    )
except ClassificationTaskError as exc:
    raise SystemExit(f"[probe_eval] {exc}") from exc

DS = _TASK.name
_SOURCE_KEYS = list(_TASK.source_keys)
_PRIMARY_SOURCE = _SOURCE_KEYS[0]
SPLIT = os.environ.get("CSI_SPLIT", "613_unified_v1")
_LOG = int(os.environ.get("CSI_LOG_STEPS", os.environ.get("CSI_LOG", "10000")))
_EVAL = int(os.environ.get("CSI_EVAL_STEPS", str(_LOG)))
_SAVE = int(os.environ.get("CSI_SAVE_STEPS", str(_EVAL)))


def _topology(derived_key):
    """从派生 zarr 的 attrs 读该数据集的 (设备数 D, 天线数 A)。

    与 DerivedZarrDataset / channel_variation._resolve_layout 同源公式:
    channel_count = D*A*S, S=存储的子载波数 → A = channel_count // (D*S)。
    拓扑跟数据走, 不在脚本里硬编码 —— 新数据集接入后无需改这里。
    """
    import zarr
    from module.datasets_info import get_derived_zarr_path
    path = get_derived_zarr_path(derived_key)
    root = zarr.open(path, mode="r")
    D = len(list(root.attrs.get("devices", [])))
    S = len(list(root.attrs.get("subcarrier_indices", list(range(30)))))
    if D == 0 or S == 0:
        raise SystemExit(f"[probe_eval] {derived_key} 的 attrs 缺 devices/subcarrier_indices, 无法定拓扑: {path}")
    A = int(np.asarray(root["channel_count"][0])) // (D * S)
    return D, A


def _auto_cv(D, A):
    """按 (D,A) 拓扑派生缺通道/重排 eval 套件。名字即 acc 表列标签。

    档位: 缺设备(保留 ~2/3、~1/2) / 缺天线(A≤3 去 1 根, A≥4 砍半) / 随机 (d,a) 子集(50%、25%)。
    D=1 的数据集(wimans/xrfv2 单设备)天然无缺设备档 —— 跳过而非报错。
    """
    cv = ['raw']
    if D >= 4:
        for k in dict.fromkeys([max(1, round(D * 2 / 3)), max(1, D // 2)]):
            if k < D:
                cv.append({'devices': list(range(k)), 'name': f'dev{k}'})
    elif D >= 2:
        cv.append({'devices': list(range(D - 1)), 'name': f'dev{D - 1}'})
    if A >= 2:
        k = A - 1 if A <= 3 else max(2, A // 2)
        cv.append({'antennas': list(range(k)), 'name': f'ant{k}'})
    P = D * A
    for k in dict.fromkeys([P // 2, P // 4]):
        if 1 <= k < P:
            cv.append({'random': k, 'name': f'rand{k}'})
    return cv


# 缺通道/重排鲁棒性变体 (不碰 subcarrier)。每项 name 即 acc 表的列标签。
# ★ 老三个数据集的 amp 套件逐字冻结 —— 已发表数字(Q3 主对照表 dev4/dev3/ant2/rand9、pma-verify)按这些列跑,
#   改档位会让新数与历史数不可比。新数据集走 _auto_cv 派生(D=6,A=3 下派生规则恰好复现 widar3 的档位;
#   xrf55/wicv 历史用的是 rand5/rand3 而非派生的 rand4/rand2, 故一并显式冻结)。
# ⚠️ 冻结只对 amp 生效: ratio 派生把 re/im 塞进天线维 → A'=2*(A-1), 拓扑与 amp 不同
#   (实测 widar3_ratio D=6,A=4 → P=24; xrf55_ratio D=3,A=2 → P=6)。老代码在 ratio 下照搬 amp 档位是错的
#   —— xrf55_ratio 只有 2 根天线, 'ant2'(取[0,1]) 等于全选 = 该列与 raw 无异; train drop 的 random 6 同理。
#   ratio 无已发表数字→ 走派生, 按真实拓扑给档位。
_CV_FROZEN = {
    "widar3_0": ['raw',
                 {'devices': [0, 1, 2, 3], 'name': 'dev4'},     # 6→4 设备
                 {'devices': [0, 2, 4],    'name': 'dev3'},     # 6→3 设备
                 {'antennas': [0, 2],      'name': 'ant2'},     # 3→2 天线
                 {'random': 9,             'name': 'rand9'}],   # 18 个(d,a)里随机 9 个
    "xrf55_0":  ['raw',
                 {'devices': [0, 1],  'name': 'dev2'},          # 3→2 设备 (6ch)
                 {'antennas': [0, 1], 'name': 'ant2'},          # 3→2 天线 (6ch)
                 {'random': 5,        'name': 'rand5'},
                 {'random': 3,        'name': 'rand3'}],
}
_CV_FROZEN["wicv_0"] = _CV_FROZEN["xrf55_0"]   # 同 3dev×3ant 拓扑, 历史共用一套

if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2:
    # Raw source contracts are authoritative for v2.  In particular,
    # Exposing's four frequency regions become four virtual links per antenna.
    _TOPOLOGIES = [source.raw_token_topology() for source in _TASK.sources]
else:
    _TOPOLOGIES = [_topology(key) for key in _KEYS]
if len(set(_TOPOLOGIES)) != 1:
    raise SystemExit(
        f"[probe_eval] task {DS!r} 的来源拓扑不一致 {_TOPOLOGIES}；"
        "需为各来源显式提供按 source-key 分组的 channel-variation 协议"
    )
_D, _A = _TOPOLOGIES[0]
if not _RATIO and _PRIMARY_SOURCE in _CV_FROZEN:
    CV = [dict(c) if isinstance(c, dict) else c for c in _CV_FROZEN[_PRIMARY_SOURCE]]
    print(f"[probe_eval] {DS} sources={_SOURCE_KEYS} D={_D} A={_A} → 冻结套件(历史可比)", flush=True)
else:
    CV = _auto_cv(_D, _A)
    print(f"[probe_eval] {DS} sources={_SOURCE_KEYS} D={_D} A={_A} → 派生套件 "
          f"{[c.get('name', c) if isinstance(c, dict) else c for c in CV]}", flush=True)

# 跨设备 LODO: 有标签 probe 头只在"见过设备"上训, 测留出设备。widar3 默认 0,1,2|3,4,5; 其它数据集(如 xrf55
# 3设备)须显式给 CSI_LODO_TRAIN/HELD (如 0,1|2)。注意 encoder SSL 阶段可能见过全部设备(无标签), 这里只限制有标签侧。
LODO = bool(os.environ.get("CSI_LODO"))
if LODO:
    # CSI_LODO_TRAIN / CSI_LODO_HELD: 逗号分隔的设备号。默认按拓扑对半分(前 ⌈D/2⌉ 训, 其余留出) —
    # D=6 → 训0,1,2 测3,4,5(复现历史 widar3 默认); D=3 → 训0,1 测2。
    # leave-one-out 诊断: CSI_LODO_TRAIN=0,1,2,3,4 CSI_LODO_HELD=5。
    if _D < 2:
        raise SystemExit(f"[probe_eval] {DS} 只有 {_D} 个设备(单设备数据集), 跨设备 LODO 无意义")
    _half = (_D + 1) // 2
    _tr = [int(x) for x in os.environ.get("CSI_LODO_TRAIN", ",".join(map(str, range(_half)))).split(",")]
    _ho = [int(x) for x in os.environ.get("CSI_LODO_HELD", ",".join(map(str, range(_half, _D)))).split(",")]
    CV = ['raw',
          {'devices': _tr, 'name': 'seen'},               # 见过设备 (in-dist 参考)
          {'devices': _ho, 'name': 'held'}]               # ★ 留出设备 (跨设备关键指标)
    if len(_ho) > 1:
        CV.append({'devices': _ho[:1], 'name': 'held1'})  # 单留出设备
    print(f"[probe_eval] LODO train devices={_tr} held-out={_ho}", flush=True)

if os.environ.get("CSI_CV_RAW"):   # 固定通道头(concat)只能评 raw; 缺通道变体会让 multivariate_num reshape 崩
    CV = ['raw']
    print("[probe_eval] CSI_CV_RAW=1 → 只评 raw (concat 固定通道头用)", flush=True)

_FIXED = os.environ.get("CSI_FIXED_DA")   # 固定通道子集 train+test (逗号 da_index, 如 0,1,2,3,4,5,6,7,8): 查"缺通道退化是否只是 train/test mismatch(偏置)非容量"
if _FIXED:
    _fx = [int(x) for x in _FIXED.split(",")]
    if not _fx or len(set(_fx)) != len(_fx):
        raise SystemExit(f"[probe_eval] CSI_FIXED_DA 必须是非空且不重复的 da_index 列表, got={_fx}")
    if min(_fx) < 0 or max(_fx) >= _D * _A:
        raise SystemExit(
            f"[probe_eval] CSI_FIXED_DA 越界: D={_D}, A={_A}, valid=[0,{_D * _A - 1}], got={_fx}"
        )
    CV = [{'da_index': _fx, 'name': 'fixed'}]
    print(f"[probe_eval] CSI_FIXED_DA: train+eval 只用 da_index={_fx} (固定子集, 无 mismatch)", flush=True)

_RANDANT = os.environ.get("CSI_RANDANT")  # 每设备随机选 k 根天线 train+test (降算力: 每设备只留 k 天线; k=1 → 6通道)
if _RANDANT:
    _ra = int(_RANDANT)
    CV = [{'rand_ant_per_dev': _ra, 'name': 'randant'}]
    print(f"[probe_eval] CSI_RANDANT: train+eval 每设备随机 {_ra} 天线 (按样本确定性播种, train/test一致)", flush=True)

_CVJ = os.environ.get("CSI_CV_JSON")      # JSON 直接指定 eval CV 列表 (eval-only 配置变化实验), 优先级最高
if _CVJ:
    import json as _j
    CV = _j.loads(_CVJ)
    print(f"[probe_eval] CSI_CV_JSON override: {CV}", flush=True)

# 正式训练默认只评 raw：配置变化五列不参与优化/选模，训练结束后再对 best checkpoint 做一次 eval-only。
# 显式 CSI_CV_FULL=1 恢复标准完整套件；LODO/FIXED/RANDANT/CV_JSON 属于专门协议，不被默认 raw 覆盖。
_CV_FULL = os.environ.get("CSI_CV_FULL", "0") in ("1", "true", "True")
if not (_CV_FULL or LODO or _FIXED or _RANDANT or _CVJ):
    CV = ['raw']
    print("[probe_eval] default train-time eval = raw only (CSI_CV_FULL=1 才跑完整配置套件)", flush=True)

_HEAD_VERSION = os.environ.get("CSI_HEAD_VERSION", "").strip().lower()
_IS_V11 = _HEAD_VERSION in ("1.1", "v1.1", "icr-stable", "icr_stable")
_FIT_MODE = os.environ.get("CSI_FIT_MODE", "linear_probing")
# ops-0 的 matched gate 显示：V1.1 direct full-FT 用 3e-5/1e-3 会停在 chance，
# 1e-5/1e-4 则在同一 step2000 达到 .5296。只为 V1.1 full-FT 提供安全默认；
# linear-probe 仍保留 head=1e-3，显式 CSI_LR/CSI_HEAD_LR 始终优先。
_default_encoder_lr = "1e-5" if (_IS_V11 and _FIT_MODE == "full_finetuning") else "1e-4"
_default_head_lr = "1e-4" if (_IS_V11 and _FIT_MODE == "full_finetuning") else "1e-3"
_encoder_lr = float(os.environ.get("CSI_LR", _default_encoder_lr))
_head_lr = float(os.environ.get("CSI_HEAD_LR", _default_head_lr))

cfg = dict(
    model_config_name="csi_pretrain_config",
    train_file=(SPLIT, list(_KEYS)),
    classification_layout=_CLASSIFICATION_LAYOUT,
    max_clip_time=_TASK.max_clip_time,
    subcarrier_token_version=_TOKEN_VERSION,
    subcarrier_num=_SUBCARRIER_NUM,
    subcarrier_freq_embed_dim=_SUBCARRIER_FREQ_DIM,
    # Concat 的 reshape 宽度必须匹配实际送入 encoder/head 的固定 link 数。
    # CSI_FIXED_DA 会在 train/eval 都裁剪 link；继续写完整 D*A 会在首 batch reshape 崩。
    probe_multivariate_num=(len(_fx) if _FIXED else _D * _A),
    batch_size=int(os.environ.get("CSI_BS", "48")),
    gradient_accumulation_steps=int(os.environ.get("CSI_GRAD_ACCUM", "1")),
    epochs=int(os.environ.get("CSI_EPOCHS", "60")),
    learning_rate=_encoder_lr, initial_norm="LN",
    feat_cache=os.environ.get("CSI_FEAT_CACHE", "1") in ("1", "true", "True"),  # 冻结探针特征缓存提速(epoch1 后 encoder 零前向); CSI_FEAT_CACHE=0 关(变长通道缓存出问题时的逃生口)
    downstream=[{'name': 'w', 'datasets': _SOURCE_KEYS, 'lr': _head_lr, 'start_step': 0,
                 'channel_variation': CV}],
    metric_for_best_model="eval_probe_w_raw_acc", greater_is_better=True,
    dataloader_num_workers=4, bucket_by_length_size=2000,
    logging_steps=_LOG, eval_steps=_EVAL, save_steps=_SAVE,
    device=(f"cuda:{os.environ['LOCAL_RANK']}" if os.environ.get('LOCAL_RANK') is not None else "cuda:0"),
)
if _TOKEN_VERSION == SUBCARRIER_TOKEN_V2:
    # Record the downstream contract explicitly in config.json rather than
    # relying only on Pipeline's protocol-aware default.
    cfg.update(
        train_subcarrier_sampling_mode="midpoint",
        val_subcarrier_sampling_mode="midpoint",
        test_subcarrier_sampling_mode="midpoint",
    )
# 训练期通道丢弃增强 (下游侧鲁棒性策略, CSI_TRAIN_DROP=1 开启)。
# static4: 1 样本扩成 raw+3 个固定子集；dynamic: 每 epoch 单视图、可删整设备(历史兼容)；
# dynamic_cover: 每 epoch 单视图且每台设备至少保留一条 link，整设备缺席留作结构化测试外推。
_DROP_MODE = os.environ.get("CSI_TRAIN_DROP_MODE", "static4").strip().lower()
if os.environ.get("CSI_TRAIN_DROP"):
    if _DROP_MODE in ("dynamic", "dynamic_cover"):
        if cfg["feat_cache"]:
            raise SystemExit(f"[probe_eval] {_DROP_MODE} channel mask 与 feat_cache 不兼容；必须设置 CSI_FEAT_CACHE=0")
        if LODO:
            raise SystemExit(f"[probe_eval] {_DROP_MODE} channel mask 暂不与 LODO 组合；请使用冻结的普通下游 split")
        _cover = _DROP_MODE == "dynamic_cover"
        _P = _D * _A
        _min_k = _D if _cover else 1
        _ks = [
            k for k in dict.fromkeys([round(_P * 2 / 3), _P // 2, _P // 3])
            if _min_k <= k < _P
        ]
        if _ks:
            cfg["train_channel_variation_mode"] = _DROP_MODE
            cfg["train_channel_variation_keep_counts"] = _ks
            cfg["train_channel_variation_require_all_devices"] = _cover
            # dynamic_cover 匹配旧 static4 的四视图权重：raw 与三个 keep-count 各约 1/4。
            _default_raw_p = "0.25" if _cover else "0.5"
            cfg["train_channel_variation_raw_probability"] = float(
                os.environ.get("CSI_TRAIN_DROP_RAW_P", _default_raw_p)
            )
            cfg["channel_variation_seed"] = int(os.environ.get("CSI_SEED", "42"))
            print(f"[probe_eval] {_DROP_MODE} single-view channel mask ON: N unchanged, "
                  f"raw_p={cfg['train_channel_variation_raw_probability']} keep_counts={_ks} "
                  f"all_devices={int(_cover)}", flush=True)
        else:
            print(f"[probe_eval] {_DROP_MODE}: D={_D}, A={_A} 下没有既能减少 link 又满足覆盖约束的 k；退化为 raw", flush=True)
    elif _DROP_MODE not in ("static4", "static", "expanded"):
        raise SystemExit(f"[probe_eval] 未知 CSI_TRAIN_DROP_MODE={_DROP_MODE!r}")
    elif LODO:   # 只在见过设备 _tr 内做结构化多视图 (绝不碰留出设备 _ho)
        cfg["train_channel_variation"] = [{'devices': _tr}, {'devices': _tr, 'antennas': [0, 1]},
                                          {'devices': _tr[:-1]}, {'devices': _tr[1:]}]
        if os.environ.get("CSI_LODO_WIDE") and len(_tr) >= 3:   # 更宽drop包络: 加3/2设备视图 → 扩大部署适应的教师安全区
            cfg["train_channel_variation"] += [{'devices': _tr[:3]}, {'devices': _tr[-3:]}, {'devices': _tr[:2]}]
    else:       # 按拓扑派生丢弃档 (~2/3, ~1/2, ~1/3 的 (d,a) 位置), 避免 random k 超 D*A 越界。
                # P=18(widar3) → 12/9/6, P=9(xrf55/wicv) → 6/4/3, 与历史写死的档位逐字一致。
        _P = _D * _A
        _ks = [k for k in dict.fromkeys([round(_P * 2 / 3), _P // 2, _P // 3]) if 1 <= k < _P]
        cfg["train_channel_variation"] = ['raw'] + [{'random': k} for k in _ks]
    if _DROP_MODE not in ("dynamic", "dynamic_cover"):
        print(f"[probe_eval] train_channel_variation ON: {cfg['train_channel_variation']}", flush=True)
elif LODO:     # LODO 无增强: 头只见 _tr 全通道 (固定单视图)
    cfg["train_channel_variation"] = [{'devices': _tr}]
    print(f"[probe_eval] LODO train on devices {_tr} only (no aug)", flush=True)
_BRIDGE = os.environ.get("CSI_SD_BRIDGE")   # D7/SCCD 桥视图 (tex §3.6): 学生输入 = 新设备 + 幸存子集增广 R~A(S)
if _BRIDGE:    # CSI_SD_BRIDGE=幸存设备列表, CSI_SD_NEW=新设备列表 → 视图 = raw(全阵 S∪N) + leave-1-survivor-out∪N
    _sv = [int(x) for x in _BRIDGE.split(",")]
    _nw = [int(x) for x in os.environ.get("CSI_SD_NEW", "").split(",") if x.strip() != ""]
    _views = ['raw'] + [{'devices': _sv[:k] + _sv[k + 1:] + _nw} for k in range(len(_sv))]
    cfg["train_channel_variation"] = _views
    print(f"[probe_eval] SCCD 桥视图 ON: 幸存={_sv} 新增={_nw} → {len(_views)} 视图 (限 drop 包络)", flush=True)
if _FIXED:     # 固定子集 train+test: 训练也只用这些通道 (与 eval 一致, 无 mismatch)
    cfg["train_channel_variation"] = [{'da_index': _fx}]
    cfg["metric_for_best_model"] = "eval_probe_w_fixed_acc"   # CV 无 raw 列 → 用 fixed 列选 best (否则 KeyError)
    print(f"[probe_eval] train 只用固定 da_index={_fx}", flush=True)
if _RANDANT:   # 每设备随机天线 train+test 一致 (按样本播种 → 同一样本 train/test 拿到同一组随机天线)
    cfg["train_channel_variation"] = [{'rand_ant_per_dev': _ra}]
    cfg["metric_for_best_model"] = "eval_probe_w_randant_acc"
    print(f"[probe_eval] train 每设备随机 {_ra} 天线", flush=True)
if _CVJ:       # metric 跟随 CV_JSON 第一列 (CV 里可能没有 raw/fixed)
    _n0 = CV[0].get('name') if isinstance(CV[0], dict) else str(CV[0])
    cfg["metric_for_best_model"] = f"eval_probe_w_{_n0}_acc"
print(f"[probe_eval] ckpt={CKPT} ds={DS} epochs={cfg['epochs']} feat_cache={cfg['feat_cache']} cv={[c.get('name', c) if isinstance(c, dict) else c for c in CV]}", flush=True)
print(
    f"[probe_eval] representation={_REPRESENTATION} "
    f"subcarrier_token_version={_TOKEN_VERSION} "
    f"K={_SUBCARRIER_NUM} freq_dim={_SUBCARRIER_FREQ_DIM} "
    f"sampling=midpoint(downstream train/val/test)",
    flush=True,
)
if cfg["gradient_accumulation_steps"] != 1:
    print(f"[probe_eval] gradient_accumulation_steps={cfg['gradient_accumulation_steps']} "
          f"effective_batch={cfg['batch_size'] * cfg['gradient_accumulation_steps']}", flush=True)
if os.environ.get("CSI_HEAD_FROM"):   # LP-FT 阶段2: 从 linear-probe checkpoint 载入已训好的分类头
    cfg["pretrained_head_path"] = os.environ["CSI_HEAD_FROM"]
if os.environ.get("CSI_PSEUDO_LABELS"):   # 幸存通道自蒸馏: train labels ← 教师伪标签文件
    cfg["pseudo_label_file"] = os.environ["CSI_PSEUDO_LABELS"]
    print(f"[probe_eval] 自蒸馏: train labels ← {cfg['pseudo_label_file']}", flush=True)
if os.environ.get("CSI_DISTILL"):   # 训练时视图蒸馏: 双头 A(教师,CE)+B(学生,KL→A); 模型侧 CSI_DISTILL 分支接管损失
    _bstart = int(os.environ.get("CSI_DSTL_BSTART", "2000"))
    cfg["downstream"] = [
        {'name': 'w', 'datasets': _SOURCE_KEYS, 'lr': _head_lr, 'start_step': 0,
         'channel_variation': CV},
        {'name': 'b', 'datasets': _SOURCE_KEYS, 'lr': _head_lr, 'start_step': _bstart,
         'channel_variation': CV},
    ]
    print(f"[probe_eval] 视图蒸馏双头: w=教师(CE,视图A) b=学生(KL,视图B, start_step={_bstart}) "
          f"tau={os.environ.get('CSI_DSTL_TAU','2.0')} w={os.environ.get('CSI_DSTL_W','1.0')}", flush=True)
if os.environ.get("CSI_OUT"):         # 显式输出目录 (LP-FT 两阶段衔接: phase1 输出 → phase2 的 CSI_FIT_FROM/CSI_HEAD_FROM)
    cfg["output_dir"] = os.environ["CSI_OUT"]
if os.environ.get("CSI_RESUME_FROM"):  # HF Trainer 真断点续训: model + optimizer + scheduler + rng + global_step
    cfg["resume_from_checkpoint"] = os.environ["CSI_RESUME_FROM"]
    print(f"[probe_eval] resume_from_checkpoint={cfg['resume_from_checkpoint']}", flush=True)
if os.environ.get("CSI_EVAL_ON_START", "0") in ("1", "true", "True"):
    cfg["eval_on_start"] = True
if os.environ.get("CSI_STOP_AFTER_STEPS"):
    cfg["stop_after_steps"] = int(os.environ["CSI_STOP_AFTER_STEPS"])
    cfg["save_only_model"] = False
    cfg["track_best_model"] = False
    print(
        f"[probe_eval] scientific-health gate: eval_on_start={cfg.get('eval_on_start', False)} "
        f"stop_after_steps={cfg['stop_after_steps']} intervals="
        f"log/{_LOG} eval/{_EVAL} save/{_SAVE}",
        flush=True,
    )
if os.environ.get("CSI_SEED"):        # 多 seed 稳定性实验
    cfg["seed"] = int(os.environ["CSI_SEED"])
    print(f"[probe_eval] seed={cfg['seed']}", flush=True)
if os.environ.get("CSI_LR_SCHEDULER"):
    cfg["lr_scheduler_type"] = os.environ["CSI_LR_SCHEDULER"]
    cfg["lr_scheduler_kwargs"] = {}
if os.environ.get("CSI_WARMUP_RATIO"):
    cfg["warmup_steps"] = 0
    cfg["warmup_ratio"] = float(os.environ["CSI_WARMUP_RATIO"])
if os.environ.get("CSI_WARMUP_STEPS"):
    cfg["warmup_steps"] = int(os.environ["CSI_WARMUP_STEPS"])
if os.environ.get("CSI_MAX_GRAD_NORM"):
    cfg["max_grad_norm"] = float(os.environ["CSI_MAX_GRAD_NORM"])
if os.environ.get("CSI_UNFREEZE"):    # 部分解冻 (full_finetuning 下 encoder 仅 regex 命中参数可训, 如 channel_attn)
    cfg["unfreeze_regex"] = os.environ["CSI_UNFREEZE"]
pipe = Pipeline(cfg)
_mode = _FIT_MODE   # full_finetuning 需配 CSI_STAGE=finetune (否则 probe 路径 detach, encoder 吃不到分类梯度)
_lora = os.environ.get("CSI_LORA", "0") in ("1", "true", "True")   # LoRA 微调: base 权重冻结, 只训低秩 delta (双账户友好)
print(f"[probe_eval] fit mode={_mode} stage={os.environ.get('CSI_STAGE','pretrain')} lr={cfg['learning_rate']} feat_cache={cfg['feat_cache']} lora={_lora}", flush=True)
if _IS_V11 and _mode == "full_finetuning" and (_encoder_lr > 1e-5 or _head_lr > 1e-4):
    print(
        f"[probe_eval] WARNING Head V1.1 full-FT 使用高于已验证稳定点的 LR: "
        f"encoder/head={_encoder_lr:g}/{_head_lr:g}; 已验证稳定锚为 1e-5/1e-4，"
        "建议先做 step2000 scientific-health gate。",
        flush=True,
    )
pipe.fit(finetune_mode=_mode, pretrained_model_path=CKPT, use_lora=_lora)
print("PROBE EVAL DONE", flush=True)
