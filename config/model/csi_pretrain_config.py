"""
csi_pretrain_model 的配置 (2026-06-23, 干净两阶段 + 下游探针)。

选用: model_config_name='csi_pretrain_config'。
以下参数优先读取运行配置，然后读取环境变量，最后使用默认值。
  CSI_EXP     = baseline|exp1|noattn|pma|exp2|hla   encoder/折叠 预设 (默认 exp1)
  CSI_STAGE   = pretrain|finetune               默认 pretrain
  CSI_TASK    = cls|forecast                    finetune 时的任务头类型 (默认 cls)
  CSI_MASK_RATIO = 0.3                          时间 patch 掩膜比例 (channel-mask/指纹版后续替换 Masking_config)
  CSI_FC_H    = 4                               短预测的未来 patch 数
  CSI_LAYER_NUM = 4                             encoder 层数
  CSI_HEAD_VERSION = v1.1                       Head V1.1/ICR-stable 精确结构预设（Drop 与训练协议仍单独配置）

下游探针不在这里配 (类别数随条目变): Pipeline 读 runtime config 的 `downstream` 列表条目, 用本 config 给的
`probe_head_template`(不含 class_num)按条目类别数建头, 再 set_probes 注入模型。
预训练存模型按重构: OVERRIDES 里设 metric_for_best_model='eval_loss', greater_is_better=False, eval_reconstruction_loss=True。
"""
import os

from core.registries import CONFIG
from module.datasets_info import cfg_or_env
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V2,
    normalize_subcarrier_token_version,
)


@CONFIG.register_module("csi_pretrain_config")
def get_csi_pretrain_config(dataset_name, batch_size, initial_norm=None, **kwargs):
    d_model = 768
    patch_size = 16
    dropout = 0.1
    num_heads = 12
    d_kv = 64
    d_ff = d_model * 4
    use_rope = True
    # Keep the historical default (3), while allowing controlled callers such as
    # the synthetic scaling benchmark to make the fold factor explicit.  This is
    # deliberately resolved through kwargs first so a benchmark manifest records
    # the instantiated architecture rather than relying on ambient environment.
    subcarrier_num = cfg_or_env(kwargs, 'subcarrier_num', 'CSI_SUBCARRIER_NUM', 3, int)
    if subcarrier_num < 1:
        raise ValueError(f"subcarrier_num must be >= 1, got {subcarrier_num}")
    subcarrier_token_version = normalize_subcarrier_token_version(
        cfg_or_env(
            kwargs,
            "subcarrier_token_version",
            "CSI_SUBCARRIER_TOKEN_VERSION",
            "v1_fixed_fold",
        )
    )
    subcarrier_freq_embed_dim = cfg_or_env(
        kwargs,
        "subcarrier_freq_embed_dim",
        "CSI_SUBCARRIER_FREQ_DIM",
        8 if subcarrier_token_version == SUBCARRIER_TOKEN_V2 else 0,
        int,
    )
    if subcarrier_token_version == SUBCARRIER_TOKEN_V2:
        if subcarrier_freq_embed_dim < 1:
            raise ValueError(
                "v2_stratified_frequency requires subcarrier_freq_embed_dim >= 1"
            )
    elif subcarrier_freq_embed_dim != 0:
        raise ValueError(
            "frequency embedding belongs to v2_stratified_frequency; "
            f"v1_fixed_fold requires dim=0, got {subcarrier_freq_embed_dim}"
        )
    ly_dim = -1

    Norm_config = dict(name="LayerNorm", sample_shape=[d_model])

    _PRESETS = {
        "baseline": dict(fold="none",   attn="GroupSelfAttention",    head="hier", head_S=3),
        "exp1":     dict(fold="concat", attn="GroupSelfAttention_zp", head="hier", head_S=1),
        "noattn":   dict(fold="concat", attn=None,                    head="hier", head_S=1),
        "pma":      dict(fold="none",   attn="GroupSelfAttention_zp", head="hier", head_S=1),
        "exp2":     dict(fold="none",   attn="GroupSelfAttention_zp", head="mean", head_S=1),
        "hla":      dict(fold="concat", attn="HierarchicalLinkAttention", head="hier", head_S=1),   # ★v2/D4 (tex §3.3): 两级 intra/inter-device; 需派生路径 chan_dev_id
    }
    # 旋钮优先级: config 键(OVERRIDES) > 环境变量 > 默认 (cfg_or_env)
    CSI_EXP = cfg_or_env(kwargs, 'csi_exp', 'CSI_EXP', 'exp1').strip().lower()
    if CSI_EXP not in _PRESETS:
        raise ValueError(f"未知 csi_exp={CSI_EXP!r}; 可选 {list(_PRESETS)}")
    _exp = _PRESETS[CSI_EXP]
    _attn_ovr = os.environ.get("CSI_ATTN", "").strip()   # 覆盖任意 preset 的通道注意力 (如 CSI_EXP=exp1 CSI_ATTN=HierarchicalLinkAttention 做同折叠 HLA-vs-flat 消融)
    if _attn_ovr:
        _exp = dict(_exp, attn=(None if _attn_ovr.lower() in ("none", "noattn") else _attn_ovr))
        print(f"[csi_pretrain_config] CSI_ATTN 覆盖: attn={_exp['attn']}", flush=True)

    stage = cfg_or_env(kwargs, 'stage', 'CSI_STAGE', 'pretrain').strip().lower()
    task = cfg_or_env(kwargs, 'task', 'CSI_TASK', 'cls').strip().lower()
    mask_ratio = cfg_or_env(kwargs, 'mask_ratio', 'CSI_MASK_RATIO', '0.3', float)
    forecast_horizon = cfg_or_env(kwargs, 'forecast_horizon', 'CSI_FC_H', '4', int)
    subarray_f_lo = cfg_or_env(kwargs, 'subarray_f', 'CSI_SUBARRAY_F', '0', float)  # SSF 随机虚拟子阵融合下界 (0=关)
    _in_diff = os.environ.get("CSI_INPUT_DIFF", "0") in ("1", "true", "True")   # 输入时间差分 (运动中心化, 跨环境实验)
    if _in_diff:
        print("[csi_pretrain_config] INPUT_DIFF ON: 输入=幅度一阶时间差分 (静态环境渲染→0)", flush=True)
    _in_mc = os.environ.get("CSI_INPUT_MC", "0") in ("1", "true", "True")       # 滑窗背景减除 (温和运动中心化, 阶0)
    _mc_win = int(os.environ.get("CSI_MC_WIN", "100"))
    if _in_mc:
        print(f"[csi_pretrain_config] INPUT_MC ON: 滑窗背景减除 win={_mc_win} ({_mc_win/200:.2f}s@200Hz)", flush=True)
    if subarray_f_lo > 0:
        print(f"[csi_pretrain_config] SSF 随机虚拟子阵融合 ON: f~U[{subarray_f_lo},1] per-sample/per-forward (跨block复用, train-only)", flush=True)
    layer_num = cfg_or_env(kwargs, 'layer_num', 'CSI_LAYER_NUM', '4', int)
    print(f"[csi_pretrain_config] CSI_EXP={CSI_EXP} CSI_LAYER_NUM={layer_num} stage={stage} task={task} "
          f"mask_ratio={mask_ratio} fc_H={forecast_horizon} -> {_exp}", flush=True)

    # ---- 子载波折叠 ----
    if _exp["fold"] == "none":
        if subcarrier_token_version == SUBCARRIER_TOKEN_V2:
            raise ValueError(
                "v2_stratified_frequency constructs one link token from K "
                "subcarriers and therefore requires a concat-fold preset"
            )
        fold_subcarrier_num, patch_in_dim = 1, patch_size
    elif _exp["fold"] == "concat":
        fold_subcarrier_num = subcarrier_num
        patch_in_dim = subcarrier_num * (
            patch_size + subcarrier_freq_embed_dim
        )
    else:
        raise ValueError(_exp["fold"])
    # Frequency coordinates remain visible context and are not reconstruction
    # targets.  The decoder predicts only the selected amplitude patches.
    recon_out_dim = patch_size * fold_subcarrier_num
    if subcarrier_token_version == SUBCARRIER_TOKEN_V2:
        print(
            "[csi_pretrain_config] subcarrier tokens v2: "
            f"K={fold_subcarrier_num} patch={patch_size} "
            f"freq_dim={subcarrier_freq_embed_dim} "
            f"token_in={patch_in_dim} recon_out={recon_out_dim}",
            flush=True,
        )

    # ---- encoder 通道注意力 ----
    if _exp["attn"] is None:
        channel_attn_config = None
    else:
        channel_attn_config = dict(
            name=_exp["attn"],
            MHA_config=dict(name="Chronos2MHA", d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                            dropout_rate=dropout, use_rope=False),
            Norm_config=Norm_config, ly_dim=ly_dim, dropout_rate=dropout,
        )

    # 下游每通道摘要 (CSI_CLS_SUMMARY=content|cls|both): both=拼接 mean+CLS → 头 in_dim 翻倍
    _summary_mode = os.environ.get("CSI_CLS_SUMMARY", "content").strip().lower()
    _in = d_model * 2 if _summary_mode == "both" else d_model

    # 版本预设只冻结“结构”，不偷偷开启 Drop、LP-FT 或学习率协议。
    # 未设置时必须逐位保持历史 env 默认；设置 v1.1 后，显式冲突配置会在下方报错。
    _head_version = os.environ.get("CSI_HEAD_VERSION", "").strip().lower()
    if _head_version in ("1.1", "v1.1", "icr-stable", "icr_stable"):
        _head_version = "v1.1"
    elif _head_version:
        raise ValueError(f"未知 CSI_HEAD_VERSION={_head_version!r}; 当前支持 v1.1")
    _is_v11 = _head_version == "v1.1"

    # PMA(hier)头容量旋钮 (默认 16/1; 加大看冻结特征能否被更强读出头榨出更多)
    _pma_seeds = int(os.environ.get("CSI_PMA_SEEDS", "16"))
    _pma_layers = int(os.environ.get("CSI_PMA_LAYERS", "1"))
    # ★v1 默认(2026-07-12 钦定): 身份头默认开 + content(开集) + lowrank(hypernetwork)。
    #   裸 PMA(旧默认 0/add/slot)= "0.21 假象"之源(ledger pma-head-verify); lowrank 冻结 0.83≫add 0.71,
    #   LP-FT 0.935≈concat 0.9427(ledger icr-lpft-reverify)。要复现旧行为显式给 CSI_PMA_ID=0。
    _pma_id = os.environ.get("CSI_PMA_ID", "1") in ("1", "true", "True")   # 每通道身份码加进 PMA token (identity-conditioned 不变池化)
    _pma_sab = int(os.environ.get("CSI_PMA_SAB", "0"))   # SAB 层数: 池化前通道↔通道自注意力 (置换等变, 让通道充分交流; 默认0=不交流)
    _pma_id_mode = os.environ.get("CSI_PMA_ID_MODE", "lowrank").strip().lower()   # add|film|lowrank: 身份如何调制 per-channel
    _pma_id_rank = int(os.environ.get("CSI_PMA_ID_RANK", "64" if _is_v11 else "8"))
    _pma_id_src = os.environ.get("CSI_PMA_ID_SRC", "content").strip().lower()    # slot=闭集查表 | content=开集内容派生身份(open-set, P0)
    _pma_id_coord = int(os.environ.get("CSI_PMA_ID_COORD", "16"))             # content 模式身份瓶颈维
    _icr_agg_dim = int(os.environ.get("CSI_ICR_AGG_DIM", "768" if _is_v11 else "64"))
    _icr_post_dim = int(os.environ.get("CSI_ICR_POST_DIM", "64" if _is_v11 else str(_icr_agg_dim)))
    _icr_identity_s1 = os.environ.get("CSI_ICR_IDENTITY_S1", "1" if _is_v11 else "0") in ("1", "true", "True")
    _icr_stable = os.environ.get("CSI_ICR_STABLE_READOUT", "1" if _is_v11 else "0") in ("1", "true", "True")

    # ---- 探针头模板 (不含 class_num; Pipeline 按条目类别数填充并建多个头) ----
    if _exp["head"] == "mean":
        probe_head_template = dict(name="mlp_set_classification_head", in_dim=_in,
                                   hidden_dim=1024, embed_dim=None, concat_norm_stats=True, norm_stat_dim=2)
    else:
        _head_S = _exp["head_S"]
        probe_head_template = dict(name="dynamic_channel_hierarchical_head", in_dim=_in,
                                   subcarrier_num=_head_S, sub_embed_dim=64, sub_kernel=3,
                                   sub_pool_k=(3 if _head_S == 3 else 1), num_seeds=_pma_seeds, num_heads=8, d_kv=8,
                                   num_layers=_pma_layers, num_sab_layers=_pma_sab, hidden_dim=1024, dropout=dropout,
                                   pool="flatten", concat_norm_stats=True, chan_id=_pma_id,
                                   id_mode=_pma_id_mode, id_rank=_pma_id_rank, id_src=_pma_id_src, id_coord_dim=_pma_id_coord,
                                   agg_dim=_icr_agg_dim, post_dim=_icr_post_dim,
                                   identity_single_subcarrier=_icr_identity_s1,
                                   stable_mean_path=_icr_stable)
        if _pma_seeds != 16 or _pma_layers != 1 or _pma_id or _pma_sab:
            print(f"[csi_pretrain_config] PMA(hier) 头: num_seeds={_pma_seeds} num_layers={_pma_layers} num_sab={_pma_sab} chan_id={_pma_id} id_mode={_pma_id_mode} id_src={_pma_id_src}", flush=True)
        if _icr_agg_dim != 64 or _icr_post_dim != _icr_agg_dim or _icr_identity_s1:
            print(f"[csi_pretrain_config] ICR fullwidth: agg_dim={_icr_agg_dim} post_dim={_icr_post_dim} "
                  f"identity_s1={int(_icr_identity_s1)} rank={_pma_id_rank}", flush=True)
        if _icr_stable:
            print("[csi_pretrain_config] Head V1.1 ICR-stable: flat global-mean path + beta-gated PMA", flush=True)

    # D6 (tex §3.5): 两段式层级读出头 (CSI_HEAD_HIER=two_stage)。默认 flat=现状头(保护在跑 campaign 的可比性),
    # two_stage 验证后再翻默认。描述子=Mean+Std(+norm_stats), α/β 零初始化门, 每设备一 token。需派生路径 chan_dev_id。
    _head_hier = os.environ.get("CSI_HEAD_HIER", "flat").strip().lower()
    if _is_v11:
        exact = {
            "CSI_HEAD_HIER=flat": _head_hier == "flat",
            "CSI_CLS_SUMMARY=content": _summary_mode == "content",
            "folded S=1": _exp["head"] != "mean" and _exp["head_S"] == 1,
            "CSI_PMA_ID=1": _pma_id,
            "CSI_PMA_ID_SRC=content": _pma_id_src == "content",
            "CSI_PMA_ID_MODE=lowrank": _pma_id_mode == "lowrank",
            "CSI_PMA_ID_RANK=64": _pma_id_rank == 64,
            "CSI_PMA_SEEDS=16": _pma_seeds == 16,
            "CSI_PMA_LAYERS=1": _pma_layers == 1,
            "CSI_PMA_SAB=0": _pma_sab == 0,
            "CSI_ICR_AGG_DIM=768": _icr_agg_dim == 768,
            "CSI_ICR_POST_DIM=64": _icr_post_dim == 64,
            "CSI_ICR_IDENTITY_S1=1": _icr_identity_s1,
            "CSI_ICR_STABLE_READOUT=1": _icr_stable,
        }
        bad = [name for name, ok in exact.items() if not ok]
        if bad:
            raise ValueError(
                "CSI_HEAD_VERSION=v1.1 与显式配置冲突: " + ", ".join(bad)
            )
        print("[csi_pretrain_config] CSI_HEAD_VERSION=v1.1 -> Head V1.1 (ICR-stable) exact preset", flush=True)
    if _head_hier == "two_stage" and _exp["head"] != "mean":
        _ts_lr_input = os.environ.get("CSI_TS_LR_INPUT", "projected").strip().lower()
        _ts_agg_dim = int(os.environ.get("CSI_TS_AGG_DIM", "64"))
        _ts_post_dim = int(os.environ.get("CSI_TS_POST_DIM", "64"))
        probe_head_template = dict(name="two_stage_hier_head", in_dim=_in,
                                   h_dim=64, desc_dim=64, id_mode=_pma_id_mode, id_rank=_pma_id_rank,
                                   num_seeds=_pma_seeds, num_heads=8, d_kv=8, num_layers=_pma_layers,
                                   hidden_dim=1024, dropout=dropout, concat_norm_stats=True,
                                   lowrank_input=_ts_lr_input,
                                   agg_dim=_ts_agg_dim, post_dim=_ts_post_dim)
        print(f"[csi_pretrain_config] 头 = two_stage_hier_head (tex §3.5: Mean+Std 描述子 + α/β 零门; "
              f"id_mode={_pma_id_mode} rank={_pma_id_rank} lr_input={_ts_lr_input} "
              f"agg_dim={_ts_agg_dim} post_dim={_ts_post_dim} seeds={_pma_seeds})", flush=True)

    # 下游头选择 (CSI_PROBE_HEAD): deformable(几何) / mean(Deep Sets) / concat(固定通道基线) / 默认 hier(PMA)
    _probe_head = os.environ.get("CSI_PROBE_HEAD", "").strip().lower()
    if _is_v11 and _probe_head:
        raise ValueError(
            f"CSI_HEAD_VERSION=v1.1 选择 ICR-stable，不能再用 CSI_PROBE_HEAD={_probe_head!r} 覆盖"
        )
    if _probe_head == "deformable":
        _cns = os.environ.get("CSI_DFM_NORMSTAT", "0") in ("1", "true", "True")   # norm_stats 增强坐标
        _geo = os.environ.get("CSI_DFM_GEO", "0") in ("1", "true", "True")        # geo_emb 结构参考点
        _cmp = os.environ.get("CSI_DFM_COMPETE", "0") in ("1", "true", "True")    # v2 锚点竞争
        _cv = os.environ.get("CSI_DFM_COORDVAL", "0") in ("1", "true", "True")    # 坐标方向进 value
        _coord_src = os.environ.get("CSI_DFM_COORD", "content").strip().lower()   # content(内容MLP) | clsb(CLS-B身份当坐标)
        probe_head_template = dict(name="deformable_set_head", in_dim=_in, hidden_dim=1024,
                                   embed_dim=256, coord_dim=8, num_anchors=8, tau=1.0,
                                   concat_norm_stats=_cns, norm_stat_dim=2, compete=_cmp, coord_val=_cv,
                                   use_geo=_geo, num_antennas=int(os.environ.get("CSI_ADV_A", "3")),
                                   coord_src=_coord_src)
        print(f"[csi_pretrain_config] probe head = deformable_set_head (coord_src={_coord_src})", flush=True)
    elif _probe_head == "mean":   # Simple-BEV 强基线: Deep Sets 盲均值池化 (无几何)
        probe_head_template = dict(name="mlp_set_classification_head", in_dim=_in,
                                   hidden_dim=1024, embed_dim=None, concat_norm_stats=False, norm_stat_dim=2)
        print("[csi_pretrain_config] probe head = mlp_set (Deep Sets 盲均值基线)", flush=True)
    elif _probe_head == "concat":   # 固定通道拼接基线 (域内, 不支持变通道); multivariate_num 按数据集
        _legacy_mv = {
            "widar3_0": 18, "widar3": 18,
            "xrf55_0": 9, "xrf55": 9,
            "wicv_0": 9, "wicv": 9,
        }.get(os.environ.get("CSI_DS", "widar3_0"), 18)
        _mv = cfg_or_env(
            kwargs,
            "probe_multivariate_num",
            "CSI_MULTIVAR",
            _legacy_mv,
            int,
        )
        # channel-order 打乱增强 (CSI_CONCAT_SHUFFLE=off|train|eval|both): 用增强换取 concat 头的顺序不变性
        _sh = os.environ.get("CSI_CONCAT_SHUFFLE", "").strip().lower()
        _sh_tr = _sh in ("train", "both", "always", "1", "true")
        _sh_ev = _sh in ("eval", "both", "always", "1", "true")
        _cid = os.environ.get("CSI_CONCAT_ID", "0") in ("1", "true", "True")   # 每 channel 拼可学身份码(随特征过 shuffle)
        _cid_dim = int(os.environ.get("CSI_CONCAT_ID_DIM", "16"))
        probe_head_template = dict(name="classification_head", in_dim=_in,
                                   multivariate_num=_mv, reduction="concat", embed_dim=32,
                                   shuffle_train=_sh_tr, shuffle_eval=_sh_ev, chan_id=_cid, id_dim=_cid_dim)
        print(f"[csi_pretrain_config] probe head = classification_head (concat, multivariate_num={_mv}, "
              f"shuffle_train={_sh_tr} shuffle_eval={_sh_ev} chan_id={_cid} id_dim={_cid_dim if _cid else 0})", flush=True)

    # per-channel CLS 开关 (CLS-A 内容摘要 / CLS-B 身份 / cls_channel_attn 通道注意力只在 CLS 位)
    _cls_a = os.environ.get("CSI_CLS_A", "0") in ("1", "true", "True")
    _cls_b = os.environ.get("CSI_CLS_B", "0") in ("1", "true", "True")
    _cls_ch = os.environ.get("CSI_CLS_CH", "0") in ("1", "true", "True")
    if _cls_a:
        print(f"[csi_pretrain_config] per-channel CLS-A=1 CLS-B={int(_cls_b)} cls_channel_attn={int(_cls_ch)}", flush=True)

    encoder_config = dict(
        name="encoder3",
        layer_num=layer_num,  # 加载历史 L2 checkpoint 时需显式指定 2
        ly_dim=ly_dim,
        use_cls_a=_cls_a, use_cls_b=_cls_b, cls_channel_attn=_cls_ch,
        num_antennas=int(os.environ.get("CSI_ADV_A", "3")),
        subarray_f_lo=subarray_f_lo,   # SSF 随机虚拟子阵融合 (CSI_SUBARRAY_F)
        residual_block_config=dict(name="residual_block", in_dim=patch_in_dim, h_dim=1024, out_dim=d_model,
                                   act_fn_name="relu", dropout_p=dropout, use_layer_norm=False),
        AttentionBlock_config=dict(
            name="AttentionBlock",
            SelfAttention_config=dict(name="TimeAttention",
                MHA_config=dict(name="Chronos2MHA", d_model=d_model, d_kv=d_kv, num_heads=num_heads,
                                dropout_rate=dropout, use_rope=use_rope),
                Norm_config=Norm_config, ly_dim=ly_dim, dropout_rate=dropout),
            ChannelAttention_config=channel_attn_config,
            FFN_config=dict(name="Chronos2FeedForward", is_gated_act=False, dropout_rate=dropout,
                Norm_config=Norm_config, ly_dim=ly_dim,
                MLP_config=dict(name="Chronos2MLP", d_model=d_model, d_ff=d_ff, dropout_rate=dropout,
                                dense_act_fn="relu")),
        ),
        Norm_config=Norm_config,
    )

    model_config = dict(
        name="csi_pretrain_model",
        patch_size=patch_size,
        input_diff=_in_diff,
        input_mc=_in_mc, mc_win=_mc_win,
        subcarrier_num=fold_subcarrier_num,
        subcarrier_token_version=subcarrier_token_version,
        subcarrier_freq_embed_dim=subcarrier_freq_embed_dim,
        lamb=float(os.environ.get("CSI_RECON_LAMB", "1.0")),   # ★v2/D5 默认 1.0 = masked-only(tex eq:reconstruction); 旧行为=0.8(0.8*masked+0.2*visible)
        initial_norm=initial_norm,
        stage=stage,
        task=task,
        forecast_horizon=forecast_horizon,
        probe_head_template=probe_head_template,   # 模型存着供 Pipeline 读 (模型自身不建头)
        probe_summary=_summary_mode,                # 下游每通道摘要 content|cls|both
        Masking_config=dict(name="PatchMasking", mask_ratio=mask_ratio),
        encoder_config=encoder_config,
        recon_head_config=dict(name="common_MLP", in_dim=d_model, hidden_dim=1024, out_dim=recon_out_dim, num_layers=2),
        forecast_head_config=dict(name="common_MLP", in_dim=d_model, hidden_dim=1024,
                                  out_dim=forecast_horizon * recon_out_dim, num_layers=2),
    )
    return model_config
