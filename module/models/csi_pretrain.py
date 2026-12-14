"""
干净两阶段 CSI 模型 (2026-06-23)。

stage='pretrain'  纯 SSL: MAE 重构是【唯一回传 encoder】的梯度。eval/存模型只看重构 eval_loss。
                  可选挂【多个"下游探针"条目】(Pipeline 注入): 在线训练但与重构彻底解耦 ——
                    · 梯度: 探针读 encoder 特征的 detach 版 (no_grad 前向 encoder), 故只更新探针头、不碰 encoder;
                    · 学习率: 探针头各自一组 param-group lr (Trainer 分组);
                    · 启动: start_step 之前不算该探针 (前期纯重构, 等表征稳);
                    · 数据: 共享预训练 batch, 按 dataset_id 只挑属于本条目数据集的样本 (方案A)。
                  每条目一个独立头, 类别数 = 条目内各数据集类别和 (不合并同名, 条目内 label 重映射)。
stage='finetune'  无重构; probe_heads[0] 作主任务头, encoder 冻结(linear_probing)或微调(full)。

探针由 Pipeline.set_probes(heads, metas) 注入 (config 只给不含 class_num 的 probe_head_template)。
探针的【验证/打表】走 Trainer 的自定义 callback (不塞 HF dict-eval), 见 trainer。
复用 BaseModel: _prepare_input_v2(_folded)/apply_initial_norm/_fold_group_aux/freeze_encoder/encoder3/common_MLP。
"""
import os
import torch
import torch.nn.functional as F
from typing import Optional, Dict, Any, List

from core.registries import build_model, build_utils, MODEL
from transformers import EvalPrediction
from .base import BaseModel
from module.data.subcarrier_sampling import (
    SUBCARRIER_TOKEN_V2,
    normalize_subcarrier_token_version,
)
from .layers.subcarrier_tokenizer import SubcarrierFrequencyTokenizer


class _FeatCache:
    '''冻结 encoder 探针训练用的【内存】特征缓存。存的是 masked-time-pooled 的 per-channel 特征 [rows, d]
    (头第一步就把 patch 维 mean 掉, 所以只缓存池化后的 → ~0.85GB/47k, 不是 [rows,patch,d] 的 27GB)。
    key = 样本全局 index; 每卡(DDP)各存自己那片。第 1 epoch 边算边填, 之后 encoder 零前向。'''

    def __init__(self):
        self.store = {}   # global_idx -> cpu fp16 tensor [rows, d]

    def has_all(self, sample_indices):
        return all(int(i) in self.store for i in sample_indices.tolist())

    def put(self, sample_indices, pooled, group_ids):
        # pooled [total, d] (sample 顺序, 与 group_ids 一致); group_ids 值 0..bs-1 对齐 sample_indices[j]
        pooled_cpu = pooled.detach().to(torch.float16).cpu()
        gids = group_ids.detach().cpu()
        si = sample_indices.tolist()
        for j in range(len(si)):
            rows = (gids == j).nonzero(as_tuple=True)[0]
            if rows.numel():
                self.store[int(si[j])] = pooled_cpu[rows]

    def gather(self, sample_indices, device):
        parts = [self.store[int(i)] for i in sample_indices.tolist()]   # 各样本 [rows, d], 按 batch 内样本顺序
        return torch.cat(parts, dim=0).to(device=device, dtype=torch.float32)   # [total, d], 与 group_ids 同序


@MODEL.register_module("csi_pretrain_model")
class CsiPretrainModel(BaseModel):
    _keys_to_ignore_on_save = None   # HF Trainer._load_best_model 末尾查它; 非 PreTrainedModel 缺此属性 → 补 None

    def __init__(
        self,
        encoder_config: Dict[str, Any],
        recon_head_config: Optional[Dict[str, Any]] = None,
        Masking_config: Optional[Dict[str, Any]] = None,
        forecast_head_config: Optional[Dict[str, Any]] = None,
        patch_size: int = 16,
        subcarrier_num: int = 1,          # >1: 子载波 concat 折进 token 特征维 (exp1)
        subcarrier_token_version: str = "v1_fixed_fold",
        subcarrier_freq_embed_dim: int = 0,
        lamb: float = 0.8,
        initial_norm=None,
        stage: str = "pretrain",          # 'pretrain' | 'finetune'
        task: str = "cls",                # finetune: 'cls' | 'forecast'
        forecast_horizon: int = 4,
        probe_head_template: Optional[Dict[str, Any]] = None,  # 探针头模板(不含 class_num); Pipeline 据此按条目建头
        probe_summary: str = "content",   # 下游每通道摘要: content(mean-pool patch) | cls(CLS-A token) | both(拼接)
        input_diff: bool = False,         # 输入时间一阶差分 (运动中心化: 静态多径/环境渲染→0; 跨环境实验用)
        input_mc: bool = False,           # 输入滑窗背景减除 (温和运动中心化, 阶0 cross-env 主实验; 与 input_diff 互斥)
        mc_win: int = 100,                # 滑窗宽 (100=0.5s@200Hz)
        **_legacy,
    ):
        super().__init__()
        if _legacy:
            import warnings
            warnings.warn(f"[CsiPretrainModel] 忽略未知/弃用键: {sorted(_legacy)}", stacklevel=2)
        self._set_initial_norm(initial_norm=initial_norm)

        self.encoder = build_model(encoder_config)
        self.recon_head = build_model(recon_head_config)
        self.forecast_head = build_model(forecast_head_config)
        self.Masking = build_utils(Masking_config)

        self.patch_size = patch_size
        self.input_diff = bool(input_diff)   # BaseModel.apply_initial_norm 读它 (所有前向路径的必经点)
        self.input_mc = bool(input_mc)
        self.mc_win = int(mc_win)
        self.fold_S = subcarrier_num
        self.subcarrier_token_version = normalize_subcarrier_token_version(
            subcarrier_token_version
        )
        self.subcarrier_freq_embed_dim = int(subcarrier_freq_embed_dim)
        if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2:
            if self.fold_S < 1 or self.subcarrier_freq_embed_dim < 1:
                raise ValueError(
                    "v2_stratified_frequency requires fold_S>=1 and "
                    "subcarrier_freq_embed_dim>=1"
                )
            self.subcarrier_tokenizer = SubcarrierFrequencyTokenizer(
                patch_size=self.patch_size,
                subcarrier_num=self.fold_S,
                frequency_embed_dim=self.subcarrier_freq_embed_dim,
            )
        else:
            if self.subcarrier_freq_embed_dim != 0:
                raise ValueError(
                    "v1_fixed_fold cannot instantiate a frequency embedding"
                )
            self.subcarrier_tokenizer = None
        self._subcarrier_coords_f = None
        self.lamb = lamb
        self.stage = stage
        self.task = task
        self.forecast_horizon = forecast_horizon
        self.probe_head_template = probe_head_template
        self.probe_summary = probe_summary
        self.skip_recon = False           # 兼容 BaseModel.freeze_encoder
        self._feat_cache = None           # 冻结探针时由 Pipeline 注入 _FeatCache (内存池化特征缓存)

        # ── 下游探针 (Pipeline 注入; 注入前为空 → 纯重构) ──
        self.probe_heads = torch.nn.ModuleList()
        self.probe_meta: List[dict] = []  # 每条: {name, num_classes, start_step}
        self.current_step = 0             # Trainer callback 每步更新 (start_step 门控)
        # 训练时视图蒸馏 (CSI_DISTILL=1): head0=教师A(真标签CE, 视图A), head1=学生B(KL→sg(A), 视图B);
        # 视图=per-step per-sample 随机通道子集(head输入行级, 与feat_cache兼容)。
        self._distill_pair = os.environ.get("CSI_DISTILL", "0") in ("1", "true", "True")
        self._sccd_tau = float(os.environ.get("CSI_SD_TAU", "2.0"))   # D7/SCCD 软蒸馏温度 (tex eq:sccd-loss)
        self._soft_labels_cur = None                                   # forward 每步刷新 (batch 的教师 logits 或 None)
        self._adapt_ent = os.environ.get("CSI_ADAPT_ENT", "0") in ("1", "true", "True")   # D8: 熵最小化基线臂 (Tent 式, 无标签)

        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=-1)   # 未映射/越界 local label = -1 → 忽略

        # D5 (tex §3.4): 被掩 patch 换可学 mask token(先例=指纹线 channel_mask_token)。dim = patch_size×fold_S。
        self.mask_token = torch.nn.Parameter(torch.zeros(self.patch_size * max(1, getattr(self, "fold_S", 1))))
        torch.nn.init.normal_(self.mask_token, std=0.02)

        # forecast_head 仅在 finetune+forecast 训练; 其它情况(pretrain/cls)它永不参与 loss → 冻结避免 DDP unused-param
        if self.forecast_head is not None and not (self.stage == "finetune" and self.task == "forecast"):
            for p in self.forecast_head.parameters():
                p.requires_grad = False

    # ───────────────────── 探针注入 (绕开 config 透传) ─────────────────────
    def set_probes(self, heads, metas):
        """heads: list[nn.Module]; metas: list[{name, num_classes, dsids:LongTensor, g2l:LongTensor, start_step}]。
        dsids = 该条目包含的 dataset_id 集合; g2l[全局label] = 条目内 local label (越界填 -1)。"""
        self.probe_heads = torch.nn.ModuleList(heads)
        self.probe_meta = []
        self.probe_lrs = []           # 每探针头的 lr (供 Trainer.create_optimizer 分组)
        for i, m in enumerate(metas):
            self.register_buffer(f"_probe_dsids_{i}", m["dsids"].long(), persistent=False)
            self.register_buffer(f"_probe_g2l_{i}", m["g2l"].long(), persistent=False)
            self.probe_meta.append({"name": m["name"], "num_classes": m["num_classes"],
                                    "start_step": int(m.get("start_step", 0))})
            self.probe_lrs.append(float(m.get("lr", 1e-3)))
        # PCL 类代理对比 (阶1, CSI_PCL_W>0 时启用; finetune 分支加 λ·proxy-CE):
        # 样本级嵌入(通道mean→投影→归一化) 拉向本类可学代理、推离他类 —— 类代理天然跨域共享, 挤压环境分量;
        # 相比原始样本对硬拉(SupCon), PCL 不强迫跨大域差的样本直接对齐 (文献: 硬拉有害)。
        self._pcl_w = float(os.environ.get("CSI_PCL_W", "0"))
        if self._pcl_w > 0:
            d_in = 2 * 768 if getattr(self, "probe_summary", "content") == "both" else 768
            d_p = int(os.environ.get("CSI_PCL_DIM", "128"))
            self._pcl_tau = float(os.environ.get("CSI_PCL_TAU", "0.1"))
            self.pcl_proj = torch.nn.Sequential(torch.nn.Linear(d_in, d_p), torch.nn.GELU(), torch.nn.Linear(d_p, d_p))
            self.pcl_proxies = torch.nn.Embedding(metas[0]["num_classes"], d_p)
            # ★ 集合级 PCL (CSI_PCL_POOL=set): SAB+PMA 池化替通道均值 —— 跨体系对齐塑的是"整个系统感知到什么"(集合级 s),
            # 非逐通道扁平均值。跨体系同类(随机设备子集)→ 共享类原型 = 系统不变的类锚。默认 mean(向后兼容旧 PCL)。
            self._pcl_pool = None
            if os.environ.get("CSI_PCL_POOL", "mean") == "set":
                from .layers.channel_pool import _ChannelSetPool
                self._pcl_pool = _ChannelSetPool(d_in, num_heads=8, d_kv=64, ffn_hidden=1024, dropout=0.1, num_sab=1)
            print(f"[csi_pretrain] PCL ON: w={self._pcl_w} tau={self._pcl_tau} dim={d_p} "
                  f"pool={'set(SAB+PMA)' if self._pcl_pool is not None else 'mean'} C={metas[0]['num_classes']}", flush=True)

        # ★★ 双头解耦 de-risk (SFT 阶段, 读 ICR 头暴露的集合表征 q; 见 SPEC disent-derisk):
        # shared(活动)= q 上类原型对齐(CSI_DISENT_ALIGN_W) / private(系统)= q→private VICReg(var/cov, 无负例) + q⊥private 正交(CSI_DISENT_PRIV_W)。
        # 门控问题: 给系统一个家(private)后, shared 的跨体系分类 > shared-单独(PCL) 吗?
        self._disent_align_w = float(os.environ.get("CSI_DISENT_ALIGN_W", "0"))
        self._disent_priv_w = float(os.environ.get("CSI_DISENT_PRIV_W", "0"))
        if (self._disent_align_w > 0 or self._disent_priv_w > 0) and len(self.probe_heads) > 0:
            def _first_lin_in(m):                       # 稳健取 q 维 = 分类器首个 Linear 的 in_features
                for mod in m.modules():
                    if isinstance(mod, torch.nn.Linear):
                        return mod.in_features
                return 768
            qd = _first_lin_in(getattr(self.probe_heads[0], "classifier", self.probe_heads[0]))
            dp = int(os.environ.get("CSI_DISENT_DIM", "256"))
            C = metas[0]["num_classes"]
            self._disent_tau = float(os.environ.get("CSI_DISENT_TAU", "0.1"))
            self._disent_orth_w = float(os.environ.get("CSI_DISENT_ORTH_W", "1.0"))
            self._disent_var_w = float(os.environ.get("CSI_DISENT_VAR_W", "25.0"))
            self._disent_cov_w = float(os.environ.get("CSI_DISENT_COV_W", "1.0"))
            self.disent_shared_proj = torch.nn.Sequential(torch.nn.Linear(qd, dp), torch.nn.GELU(), torch.nn.Linear(dp, dp))
            self.disent_proxies = torch.nn.Embedding(C, dp)   # 活动类原型 (只覆盖已知类, open-set 非目标)
            self.disent_private = (torch.nn.Sequential(torch.nn.Linear(qd, qd), torch.nn.GELU(), torch.nn.Linear(qd, dp))
                                   if self._disent_priv_w > 0 else None)
            print(f"[csi_pretrain] DISENT ON: align_w={self._disent_align_w} priv_w={self._disent_priv_w} "
                  f"qd={qd} dp={dp} orth={self._disent_orth_w} C={C}", flush=True)

    # ───────────────────── 公共: patch 化 ─────────────────────
    def _patchify(
        self,
        inputs,
        timestamps,
        group_ids,
        norm_stats,
        chan_geo_id=None,
        subcarrier_coords=None,
    ):
        self._subcarrier_coords_f = None
        if self.fold_S > 1:
            patched, attn_mask, patched_mask = self._prepare_input_v2_folded(inputs, self.patch_size, timestamps, self.fold_S)
            if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2:
                if subcarrier_coords is None:
                    raise ValueError(
                        "v2_stratified_frequency requires row-level "
                        "subcarrier_coords from the raw-Zarr loader"
                    )
                if subcarrier_coords.numel() != inputs.shape[0]:
                    raise ValueError(
                        f"subcarrier_coords has {subcarrier_coords.numel()} rows, "
                        f"inputs has {inputs.shape[0]}"
                    )
                self._subcarrier_coords_f = subcarrier_coords.reshape(
                    -1,
                    self.fold_S,
                )
            group_ids, norm_stats = self._fold_group_aux(group_ids, norm_stats, self.fold_S)
            if chan_geo_id is not None:   # 折叠 chan_geo_id 同 group_ids (S 最内层连续, 同 pair 各 subcarrier 同 geo)
                chan_geo_id = chan_geo_id.view(-1, self.fold_S)[:, 0]
        else:
            if self.subcarrier_token_version == SUBCARRIER_TOKEN_V2:
                raise ValueError(
                    "v2_stratified_frequency requires folded K-subcarrier tokens"
                )
            patched, attn_mask, patched_mask = self._prepare_input_v2(inputs, self.patch_size, timestamps)
        return patched, attn_mask, patched_mask, group_ids, norm_stats, chan_geo_id

    def _tokenize_subcarriers(self, signal_patches):
        """Attach relative-frequency context while keeping MAE targets signal-only."""

        if self.subcarrier_tokenizer is None:
            return signal_patches
        if self._subcarrier_coords_f is None:
            raise RuntimeError(
                "subcarrier coordinates were not prepared before tokenization"
            )
        return self.subcarrier_tokenizer(
            signal_patches,
            self._subcarrier_coords_f,
        )

    def _fold_dev(self, chan_dev_id):
        '''D1: 折叠 chan_dev_id(同 chan_geo_id 规则, S 最内层连续同 device)。独立于 _patchify —— 保持其
        6 值返回不变, 免破坏继承方(fingerprint/experimental 六模型)的解包。fold_S=1 或 None 原样返回。'''
        if chan_dev_id is not None and self.fold_S > 1:
            chan_dev_id = chan_dev_id.view(-1, self.fold_S)[:, 0]
        return chan_dev_id

    def _stash_chan_id(self, chan_geo_id, dataset_ids, chan_dev_id=None):
        '''供 _head_logits 读 (ICR 头身份按真 geo 索引); 同 encoder._cls_b_out 的暴露模式。'''
        self._chan_geo_f = chan_geo_id
        self._chan_ds = dataset_ids
        self._chan_dev_f = chan_dev_id   # 折叠后 per-token device 归属 (D1; HLA/两段式头共用)

    # ───────────────────── 重构 (MAE) ─────────────────────
    def _apply_mask_token(self, input_masked, bi_masked):
        '''D5 (tex §3.4): 被掩 patch 位置(PatchMasking 已置 0)加上可学 mask token。
        bi_masked: [bs, patch, dim] bool(整 patch 同值)→ 取 [...,0] 得 patch 级掩膜。'''
        pos = bi_masked[..., 0].unsqueeze(-1).to(input_masked.dtype)         # [bs, patch, 1]
        return input_masked + pos * self.mask_token.to(input_masked.dtype)

    def _compute_tar_loss(self, features, bi_masked, bi_unmasked, masked_part, unmasked_part, nan_mask):
        out_tar = self.recon_head(features)
        out_m = out_tar[bi_masked].reshape(out_tar.shape[0], -1)
        nan_m = nan_mask[bi_masked].reshape(out_tar.shape[0], -1)
        loss_m = ((out_m - masked_part).pow(2) * nan_m).sum() / (nan_m.sum() + 1e-8)
        if self.lamb >= 1.0:                                                 # D5 (tex eq:reconstruction): masked-only, 省 visible 项计算
            return loss_m
        out_u = out_tar[bi_unmasked].reshape(out_tar.shape[0], -1)
        nan_u = nan_mask[bi_unmasked].reshape(out_tar.shape[0], -1)
        loss_u = ((out_u - unmasked_part).pow(2) * nan_u).sum() / (nan_u.sum() + 1e-8)
        return self.lamb * loss_m + (1 - self.lamb) * loss_u

    # ───────────────────── 探针头前向 ─────────────────────
    def _head_logits(self, head, feats, group_ids, norm_stats):
        kw = {}
        if getattr(head, "accepts_group_ids", False):
            kw["group_ids"] = group_ids
        if norm_stats is not None and getattr(head, "concat_norm_stats", False):
            kw["norm_stats"] = norm_stats
        if getattr(head, "wants_cls_b", False):          # deform 头 coord_src=clsb: 用 encoder 的 per-channel CLS-B 当坐标
            kw["cls_b"] = getattr(self.encoder, "_cls_b_out", None)
        if getattr(head, "wants_chan_id", False):        # ICR 头: 按真 chan_geo_id (+dataset_id) 索引身份槽
            kw["chan_geo_id"] = getattr(self, "_chan_geo_f", None)
            kw["dataset_ids"] = getattr(self, "_chan_ds", None)
        if getattr(head, "wants_chan_dev", False):       # 两段式读出头: link→device 分组 (D1/D6)
            kw["chan_dev_id"] = getattr(self, "_chan_dev_f", None)
        return head(feats, **kw)                         # [num_samples, num_classes]

    def _masked_time_pool(self, feat, attn_mask):
        '''沿 patch(时间)维 masked 平均(只算真实 patch, 屏蔽 padding)→ [total, d]。头第一步本就是 mean(dim=1),
        这里挪到模型侧并加 mask: 使池化特征与 batch padding 无关(可按样本缓存)+ 正确(不平均 padding)。
        喂给头时 unsqueeze(1) → 头内 mean(dim=1) 退化为恒等, 头其余逻辑不变。'''
        valid = attn_mask.unsqueeze(-1)                                     # [total, patch, 1]
        m = valid.to(feat.dtype)
        # Attention rows whose every key is masked may contain NaN.  Multiplying by
        # zero does not remove it (NaN * 0 == NaN), so select the valid branch
        # explicitly.  NaNs at genuinely valid patches remain visible on purpose.
        safe_feat = torch.where(valid, feat, torch.zeros_like(feat))
        return safe_feat.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)           # [total, d]

    def _masked_time_stats(self, feat, attn_mask):
        '''D6 (tex eq:link-descriptor): mean‖std 沿时间 masked 统计 → [total, 2d]。
        两段式头的描述子需要 Std_t; feat_cache 直接缓存 2d(put/gather 维度无关)。'''
        valid = attn_mask.unsqueeze(-1)
        m = valid.to(feat.dtype)
        safe_feat = torch.where(valid, feat, torch.zeros_like(feat))
        cnt = m.sum(dim=1).clamp(min=1.0)
        mean = safe_feat.sum(dim=1) / cnt
        # D6 defines the descriptor standard deviation on stop-gradient
        # features.  Detach before sqrt, rather than later in the head:
        # sqrt'(0)=inf and a downstream zero gradient still produces 0*inf=NaN
        # in SqrtBackward.  The evidence mean remains differentiable.
        safe_desc = safe_feat.detach()
        mean_desc = mean.detach()
        var = safe_desc.pow(2).sum(dim=1) / cnt - mean_desc.pow(2)
        return torch.cat([mean, var.clamp(min=0).sqrt()], dim=-1)

    def _head_wants_std(self):
        return len(self.probe_heads) > 0 and getattr(self.probe_heads[0], "wants_time_std", False)

    def _summary(self, feat, attn_mask):
        '''下游每通道摘要: content=masked-time-pool / cls=encoder CLS-A token / both=拼接 ([2d])。
        cls/both 但 encoder 无 CLS-A(_cls_out=None) → 退回 content。'''
        mode = getattr(self, 'probe_summary', 'content')
        if mode in ('cls', 'both'):
            cls = getattr(self.encoder, '_cls_out', None)
            if cls is None:
                return self._masked_time_pool(feat, attn_mask)
            if mode == 'cls':
                return cls
            return torch.cat([self._masked_time_pool(feat, attn_mask), cls], dim=-1)
        if self._head_wants_std():                     # D6: 两段式头要 mean‖std (不与 cls/both 摘要组合)
            return self._masked_time_stats(feat, attn_mask)
        return self._masked_time_pool(feat, attn_mask)

    def _cached_or_pool(self, patched, full_mask, attn_mask, group_ids, sample_indices, dataset_ids=None):
        '''返回 masked-time-pooled 特征 [total, d]。冻结+缓存命中 → 跳过 encoder; 否则 encoder(no_grad)+池化, 顺带填缓存。'''
        cache = self._feat_cache
        if cache is not None and sample_indices is not None and cache.has_all(sample_indices):
            if not getattr(cache, "_hit_logged", False):
                cache._hit_logged = True
                print("[feat_cache] 命中缓存, encoder 跳过 (此后对已见样本零前向)", flush=True)
            return cache.gather(sample_indices, patched.device)
        with torch.no_grad():
            feat_full, _ = self.encoder(patched, full_mask, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))
        pooled = self._summary(feat_full, attn_mask)
        if cache is not None and sample_indices is not None:
            cache.put(sample_indices, pooled, group_ids)
        return pooled

    def _probe_step(self, i, feats, group_ids, labels, dataset_ids, norm_stats=None):
        """在属于探针 i 的样本子集上算 CE。feats 应已 detach(不回 encoder)。返回 (loss|None, n)。"""
        if dataset_ids is None:
            return None, 0
        dsids = getattr(self, f"_probe_dsids_{i}")
        g2l = getattr(self, f"_probe_g2l_{i}")
        sample_mask = torch.isin(dataset_ids, dsids)     # [num_samples] bool
        if int(sample_mask.sum()) == 0:
            return None, 0
        logits = self._head_logits(self.probe_heads[i], feats, group_ids, norm_stats=norm_stats)
        # 全局 label -> 条目内 local; 越界 g2l / 未映射 -> -1 (CE ignore_index, 防 device assert)
        valid = (labels >= 0) & (labels < g2l.shape[0])
        local = torch.full_like(labels, -1)
        local[valid] = g2l[labels[valid]]
        sel = sample_mask & (local != -1)
        n = int(sel.sum())
        if n == 0:
            return None, 0
        # D8: 熵最小化基线 (CSI_ADAPT_ENT=1, tex §4 基线臂): 无标签, loss = 预测熵 (Tent 式, 只训头)。
        if getattr(self, "_adapt_ent", False):
            p = F.softmax(logits[sample_mask], dim=-1)
            ent = -(p * p.clamp_min(1e-8).log()).sum(dim=-1).mean()
            return ent, int(sample_mask.sum())
        # D7/SCCD (tex eq:sccd-loss): 有教师 logits → τ²·KL(softmax(t/τ) ‖ softmax(s/τ)); 硬伪标签=退化特例(CE)。
        soft = getattr(self, "_soft_labels_cur", None)
        if soft is not None and soft.shape[-1] == logits.shape[-1]:
            tau = self._sccd_tau
            log_p = F.log_softmax(logits[sel] / tau, dim=-1)
            q = F.softmax(soft[sel].to(logits.dtype) / tau, dim=-1)
            loss = F.kl_div(log_p, q, reduction="batchmean") * (tau * tau)
        else:
            loss = self.criterion(logits[sel], local[sel])
        return loss, n

    # ───────────────────── 训练时视图蒸馏 (A教B, 通道子集视图) ─────────────────────
    @staticmethod
    def _sample_view(group_ids, keep_lo, keep_hi, p_full):
        '''per-sample 随机通道子集视图: [N] bool (True=保留)。每样本保留 k=⌈f·m⌉ 行, f~U[lo,hi]; p_full 概率整样本全保留。'''
        N = group_ids.shape[0]
        uniq, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        bs = uniq.shape[0]
        counts = torch.bincount(inverse, minlength=bs)
        offsets = torch.cumsum(counts, 0) - counts
        pos = torch.arange(N, device=group_ids.device) - offsets[inverse]
        r = torch.rand(bs, int(counts.max()), device=group_ids.device)
        valid = torch.zeros_like(r, dtype=torch.bool)
        valid[inverse, pos] = True
        r = r.masked_fill(~valid, float("inf"))
        f = keep_lo + (keep_hi - keep_lo) * torch.rand(bs, device=group_ids.device)
        f = torch.where(torch.rand(bs, device=group_ids.device) < p_full, torch.ones_like(f), f)
        k = torch.ceil(f * counts.float()).long().clamp(min=1)
        sel = (r.argsort(1).argsort(1) < k[:, None]) & valid
        return sel[inverse, pos]

    def _distill_pair_step(self, feats, group_ids, labels, dataset_ids, norm_stats, train_b=True):
        '''head0=A: 视图A上真标签CE (=per-step随机版通道dropout增强); head1=B: 视图B上 KL→stop-grad(A)。
        视图方向部署同构: A偏小子集(教师=幸存通道), B偏大/全集(学生=新全阵)。两头输出都是 per-sample [bs,C] → KL 行对齐。'''
        tau = float(os.environ.get("CSI_DSTL_TAU", "2.0"))
        w = float(os.environ.get("CSI_DSTL_W", "1.0"))
        cgi_full = self._chan_geo_f
        va = self._sample_view(group_ids, float(os.environ.get("CSI_DSTL_A_LO", "0.4")),
                               float(os.environ.get("CSI_DSTL_A_HI", "0.8")), 0.2)
        # A: 教师视图 (偏小)
        self._chan_geo_f = cgi_full[va] if cgi_full is not None else None
        logitsA = self._head_logits(self.probe_heads[0], feats[va], group_ids[va],
                                    norm_stats[va] if norm_stats is not None else None)
        g2l = getattr(self, "_probe_g2l_0")
        valid = (labels >= 0) & (labels < g2l.shape[0])
        local = torch.full_like(labels, -1)
        local[valid] = g2l[labels[valid]]
        lossA = self.criterion(logitsA, local)
        lossB = None
        if train_b:
            vb = self._sample_view(group_ids, float(os.environ.get("CSI_DSTL_B_LO", "0.7")), 1.0,
                                   float(os.environ.get("CSI_DSTL_B_FULL", "0.4")))
            self._chan_geo_f = cgi_full[vb] if cgi_full is not None else None
            logitsB = self._head_logits(self.probe_heads[1], feats[vb], group_ids[vb],
                                        norm_stats[vb] if norm_stats is not None else None)
            pA = F.softmax(logitsA.detach() / tau, dim=-1)        # stop-grad: 蒸馏只更新B, 不许B拖A
            logB = F.log_softmax(logitsB / tau, dim=-1)
            lossB = F.kl_div(logB, pA, reduction="batchmean") * (tau * tau) * w
            if os.environ.get("CSI_DSTL_B_CE", "0") in ("1", "true", "True"):
                lossB = lossB + self.criterion(logitsB, local)    # B 补真标签 CE (调研结论: 严格占优; 纯KL会晚期发散)
        self._chan_geo_f = cgi_full   # 恢复 (供后续/eval)
        return lossA, lossB

    # ───────────────────── 短预测 (逐通道时序外推, 归一化空间) ─────────────────────
    def _forecast_loss(self, patched, group_ids):
        H = self.forecast_horizon
        p = patched.shape[1]
        if self.forecast_head is None or p <= H:
            return patched.new_zeros(())
        context_signal, target = patched[:, : p - H, :], patched[:, p - H:, :]
        context = self._tokenize_subcarriers(context_signal)
        ctx_mask = torch.ones(context.shape[0], context.shape[1], device=patched.device)
        feats, _ = self.encoder(context, ctx_mask, group_ids, False, chan_dev_id=getattr(self, "_chan_dev_f", None))
        pred = self.forecast_head(feats[:, -1, :]).reshape(target.shape[0], H, target.shape[2])
        return F.mse_loss(pred, target)

    # ───────────────────── 前向 ─────────────────────
    def forward(
        self,
        inputs,
        labels,
        group_ids,
        timestamps,
        dataset_ids=None,
        sample_indices=None,
        chan_geo_id=None,
        chan_dev_id=None,
        subcarrier_coords=None,
        soft_labels=None,
    ) -> dict:
        self._soft_labels_cur = soft_labels   # D7/SCCD: [num_samples, C] 教师 logits (无软目标时 None; 每步刷新防串批)
        inputs, loc_scale = self.apply_initial_norm(inputs, group_ids=group_ids, timestamps=timestamps)
        norm_stats = self._norm_stats_from_loc_scale(loc_scale)
        patched, attn_mask, patched_mask, group_ids, norm_stats, chan_geo_id = self._patchify(
            inputs,
            timestamps,
            group_ids,
            norm_stats,
            chan_geo_id,
            subcarrier_coords,
        )
        tokenized = self._tokenize_subcarriers(patched)
        self._stash_chan_id(chan_geo_id, dataset_ids, self._fold_dev(chan_dev_id))
        # 可见 mask = 真实 attn_mask(屏蔽变长左 padding)。原来用全1 → padding patch 被当真数据(泄漏) +
        # 特征随所在 batch 的 padding 量变化(无法按样本缓存)。重构遍用 attn_mask_tar, 探针/分类遍同样要尊重 padding。
        full_mask = attn_mask.to(patched.dtype)

        if self.stage == "finetune":
            if self.task == "forecast":
                loss = self._forecast_loss(patched, group_ids)
                return dict(loss=loss, forecast_loss=loss)
            feats, _ = self.encoder(tokenized, full_mask, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))   # probe 时 encoder.requires_grad=False
            pooled = self._summary(feats, attn_mask).unsqueeze(1)  # [total,1,d]: 头内 mean(dim=1) 退化为恒等
            logits = self._head_logits(self.probe_heads[0], pooled, group_ids, norm_stats)
            g2l = getattr(self, "_probe_g2l_0")
            _valid = (labels >= 0) & (labels < g2l.shape[0])
            _local = torch.full_like(labels, -1)
            _local[_valid] = g2l[labels[_valid]]
            loss = self.criterion(logits, _local)
            # ★★ 双头解耦 de-risk (读 ICR 头 _pooled_out=q, 与分类同源→无 tap 分离): shared 原型对齐 + private VICReg + q⊥private 正交
            if (getattr(self, "_disent_align_w", 0) > 0 or getattr(self, "_disent_priv_w", 0) > 0) and self.training and _local.shape[0] >= 2:
                q = getattr(self.probe_heads[0], "_pooled_out", None)
                if q is not None:
                    out_d = {}
                    if self._disent_align_w > 0:                    # shared: q 上类原型对齐 (跨体系同类→共享原型)
                        s = F.normalize(self.disent_shared_proj(q), dim=-1)
                        prox = F.normalize(self.disent_proxies.weight, dim=-1).to(s.dtype)
                        align = self.criterion(s @ prox.t() / self._disent_tau, _local)
                        loss = loss + self._disent_align_w * align
                        out_d["disent_align"] = align.detach()
                    if self._disent_priv_w > 0:                     # private: VICReg(var/cov 无负例) + q⊥private 正交
                        p = self.disent_private(q)
                        std = torch.sqrt(p.var(dim=0, unbiased=False) + 1e-4)
                        var = F.relu(1.0 - std).mean()
                        pc = p - p.mean(0, keepdim=True)
                        covm = (pc.t() @ pc) / max(1, p.shape[0] - 1)
                        cov = (covm - torch.diag(torch.diagonal(covm))).pow(2).sum() / p.shape[1]
                        qc = q - q.mean(0, keepdim=True)
                        orth = ((qc.t() @ pc) / max(1, p.shape[0] - 1)).pow(2).mean()
                        loss = loss + self._disent_priv_w * (self._disent_var_w * var + self._disent_cov_w * cov + self._disent_orth_w * orth)
                        out_d["disent_var"] = var.detach(); out_d["disent_orth"] = orth.detach()
                    return dict(loss=loss, task_loss=loss, **out_d)
            if getattr(self, "_pcl_w", 0) > 0 and self.training:   # PCL 类代理对比 (跨体系同类→共享原型; 系统不变类锚)
                if getattr(self, "_pcl_pool", None) is not None:   # ★set 级: SAB+PMA 聚合 (跨体系不变性洞察, CSI_PCL_POOL=set)
                    zc = self._pcl_pool(pooled.squeeze(1), group_ids, _local.shape[0])   # [n_samples, d]
                else:                                              # 通道均值 (旧, 向后兼容)
                    uniq, inv = torch.unique(group_ids, sorted=True, return_inverse=True)
                    cnt = torch.bincount(inv, minlength=uniq.shape[0]).clamp(min=1).unsqueeze(1).to(pooled.dtype)
                    zc = torch.zeros(uniq.shape[0], pooled.shape[-1], device=pooled.device, dtype=pooled.dtype)
                    zc.index_add_(0, inv, pooled.squeeze(1)); zc = zc / cnt
                z = F.normalize(self.pcl_proj(zc), dim=-1)
                prox = F.normalize(self.pcl_proxies.weight, dim=-1).to(z.dtype)
                pcl = self.criterion(z @ prox.t() / self._pcl_tau, _local)
                loss = loss + self._pcl_w * pcl
                return dict(loss=loss, task_loss=loss, pcl_loss=pcl.detach())
            if os.environ.get("CSI_FT_DBG") and int(self.current_step) % 100 == 0:
                print(f"[ft-dbg] step{int(self.current_step)} pooled.std={pooled.std(0).mean().item():.4f} "
                      f"feats.std={feats.std(0).mean().item():.4f} logits.std={logits.std(0).mean().item():.4f} "
                      f"loss={loss.item():.4f} nvalid={int((_local>=0).sum())}/{labels.numel()} "
                      f"logits.shape={tuple(logits.shape)} label.range=[{int(_local.min())},{int(_local.max())}]", flush=True)
            return dict(loss=loss, task_loss=loss)

        # ── pretrain: MAE 重构 (唯一回传 encoder); encoder 冻结(skip_recon, 来自 fit linear_probing)时跳过 ──
        #   冻结下 encoder+recon_head 都不训, 这遍掩膜 encoder 前向 + 重构头纯浪费(loss 梯度=0) → 跳过,
        #   只剩下面探针那一遍 encoder 前向 → 冻结探针训练 ~2x 提速 (Phase 1; Phase 2 缓存特征再质变)。
        if self.skip_recon:
            out, loss = {}, patched.new_zeros(()) + self.mask_token.sum() * 0.0   # 0×锚: 冻结分支 mask_token 不参与 → 防 DDP unused-param
        else:
            input_masked, masked_part, unmasked_part, bi_masked, bi_unmasked, attn_mask_tar = \
                self.Masking(patched, masking=attn_mask, device=inputs.device)
            input_masked = self._apply_mask_token(input_masked, bi_masked)   # D5: 被掩位置 0 → 可学 mask token
            masked_tokens = self._tokenize_subcarriers(input_masked)
            feats_m, _ = self.encoder(masked_tokens, attn_mask_tar, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))
            tar_loss = self._compute_tar_loss(feats_m, bi_masked, bi_unmasked, masked_part, unmasked_part, nan_mask=patched_mask)
            out, loss = dict(tar_loss=tar_loss), tar_loss

        # ── 在线探针: detach encoder 特征 → 只训探针头; start_step 门控; 按 dataset_id 分流 ──
        if len(self.probe_heads) > 0:
            # masked-time-pooled 特征 [total,d] (冻结+缓存命中则跳过 encoder, epoch1 后零前向); 喂头时 unsqueeze(1)
            pooled_in = self._cached_or_pool(tokenized, full_mask, attn_mask, group_ids, sample_indices, dataset_ids).unsqueeze(1)
            if self._distill_pair and self.training and len(self.probe_heads) >= 2:
                # 训练时视图蒸馏: A(CE,视图A) + B(KL→sg(A),视图B); B 由 meta[1].start_step 门控 (预热 A)
                loss = loss + sum(p.sum() for h in self.probe_heads for p in h.parameters()) * 0.0
                lossA, lossB = self._distill_pair_step(
                    pooled_in, group_ids, labels, dataset_ids, norm_stats,
                    train_b=self.current_step >= self.probe_meta[1]["start_step"])
                loss = loss + lossA + (lossB if lossB is not None else 0.0)
                out[f"probe_{self.probe_meta[0]['name']}_loss"] = lossA.detach()
                if lossB is not None:
                    out[f"probe_{self.probe_meta[1]['name']}_loss"] = lossB.detach()
                out["loss"] = loss
                return out
            for i, meta in enumerate(self.probe_meta):
                # DDP 一致性: 探针头每步【总是】加 0×参数和占位, 兜底 head 内部 flow control / start_step 门控 /
                # 本 rank batch 无该条目样本 等情况下某些参数无梯度 → 各 rank used 不一致 → DDP 报 unused-param/hang。
                loss = loss + sum(p.sum() for p in self.probe_heads[i].parameters()) * 0.0
                if self.current_step < meta["start_step"]:
                    continue
                p_loss, n = self._probe_step(i, pooled_in, group_ids, labels, dataset_ids, norm_stats=norm_stats)
                if p_loss is None:
                    continue
                loss = loss + p_loss
                out[f"probe_{meta['name']}_loss"] = p_loss.detach()
        out["loss"] = loss
        return out

    # ───────────────────── eval: 只报重构 (探针 eval 由 callback 打表) ─────────────────────
    def _prediction_step(self, batch_data, eval_reconstruction_loss=False):
        with torch.no_grad():
            inputs = batch_data["inputs"]
            labels = batch_data["labels"]
            group_ids = batch_data["group_ids"]
            timestamps = batch_data.get("timestamps", None)
            dataset_ids = batch_data.get("dataset_ids", None)
            chan_geo_id = batch_data.get("chan_geo_id", None)
            chan_dev_id = batch_data.get("chan_dev_id", None)
            subcarrier_coords = batch_data.get("subcarrier_coords", None)

            inputs, loc_scale = self.apply_initial_norm(inputs, group_ids=group_ids, timestamps=timestamps)
            norm_stats = self._norm_stats_from_loc_scale(loc_scale)
            patched, attn_mask, patched_mask, group_ids, norm_stats, chan_geo_id = self._patchify(
                inputs,
                timestamps,
                group_ids,
                norm_stats,
                chan_geo_id,
                subcarrier_coords,
            )
            tokenized = self._tokenize_subcarriers(patched)
            self._stash_chan_id(chan_geo_id, dataset_ids, self._fold_dev(chan_dev_id))
            full_mask = attn_mask.to(patched.dtype)   # 屏蔽 padding (同 forward, 训练/评估一致)

            if self.stage == "finetune" and self.task == "forecast":
                loss = self._forecast_loss(patched, group_ids)
                return loss, torch.zeros(labels.shape[0], 1, device=inputs.device), labels, {"forecast_loss": loss}
            if self.stage == "finetune":
                feats, _ = self.encoder(tokenized, full_mask, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))
                pooled = self._summary(feats, attn_mask).unsqueeze(1)   # 与训练遍一致 (masked 池化)
                logits = self._head_logits(self.probe_heads[0], pooled, group_ids, norm_stats)
                g2l = getattr(self, "_probe_g2l_0")
                valid = (labels >= 0) & (labels < g2l.shape[0])
                local = torch.full_like(labels, -1)
                local[valid] = g2l[labels[valid]]
                loss = self.criterion(logits, local)
                return loss, logits, local, {"task_loss": loss}

            # pretrain: 重构 eval_loss (选模型用)
            input_masked, masked_part, unmasked_part, bi_masked, bi_unmasked, attn_mask_tar = \
                self.Masking(patched, masking=attn_mask, device=inputs.device)
            input_masked = self._apply_mask_token(input_masked, bi_masked)   # D5: 与训练遍一致
            masked_tokens = self._tokenize_subcarriers(input_masked)
            feats_m, _ = self.encoder(masked_tokens, attn_mask_tar, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))
            tar_loss = self._compute_tar_loss(feats_m, bi_masked, bi_unmasked, masked_part, unmasked_part, nan_mask=patched_mask)
            return tar_loss, torch.zeros(labels.shape[0], 1, device=inputs.device), labels, {"tar_loss": tar_loss}

    # ───────────────────── 探针自定义 eval (供 callback 打表; 绕过 HF dict-eval) ─────────────────────
    @torch.no_grad()
    def eval_probe(self, probe_idx, batch_data, return_predictions=False):
        """Evaluate one probe batch.

        The default ``(correct, total)`` return keeps the historical callback
        path unchanged.  ``return_predictions=True`` is used by final
        evaluation to compute a reproducible macro-F1 from the full confusion
        matrix without changing the training-time selection metric.
        """
        inputs = batch_data["inputs"]
        labels = batch_data["labels"]
        group_ids = batch_data["group_ids"]
        timestamps = batch_data.get("timestamps", None)
        dataset_ids = batch_data.get("dataset_ids", None)   # CLS-B 身份按数据集分配 (encoder 用)
        chan_geo_id = batch_data.get("chan_geo_id", None)
        chan_dev_id = batch_data.get("chan_dev_id", None)
        subcarrier_coords = batch_data.get("subcarrier_coords", None)
        inputs, loc_scale = self.apply_initial_norm(inputs, group_ids=group_ids, timestamps=timestamps)
        norm_stats = self._norm_stats_from_loc_scale(loc_scale)
        patched, attn_mask, _, group_ids, norm_stats, chan_geo_id = self._patchify(
            inputs,
            timestamps,
            group_ids,
            norm_stats,
            chan_geo_id,
            subcarrier_coords,
        )
        tokenized = self._tokenize_subcarriers(patched)
        self._stash_chan_id(chan_geo_id, dataset_ids, self._fold_dev(chan_dev_id))
        full_mask = attn_mask.to(patched.dtype)   # 屏蔽 padding (同训练遍)
        feat_full, _ = self.encoder(tokenized, full_mask, group_ids, False, dataset_ids, chan_dev_id=getattr(self, "_chan_dev_f", None))
        pooled = self._summary(feat_full, attn_mask).unsqueeze(1)   # 与训练遍一致 (masked 池化)
        logits = self._head_logits(self.probe_heads[probe_idx], pooled, group_ids, norm_stats)
        dsids = getattr(self, f"_probe_dsids_{probe_idx}")
        g2l = getattr(self, f"_probe_g2l_{probe_idx}")
        dataset_ids = batch_data.get("dataset_ids", None)
        valid = (labels >= 0) & (labels < g2l.shape[0])
        local = torch.full_like(labels, -1)
        local[valid] = g2l[labels[valid]]
        sel = local != -1                                    # 只算映射到本条目的样本
        if dataset_ids is not None:
            sel = sel & torch.isin(dataset_ids, dsids)       # 全 val batch 里按 dataset_id 筛本条目样本
        if int(sel.sum()) == 0:
            if return_predictions:
                empty = torch.empty(0, dtype=torch.long, device=labels.device)
                return empty, empty
            return 0, 0
        pred = logits[sel].argmax(dim=-1)
        if return_predictions:
            return pred, local[sel]
        _k = int(os.environ.get("CSI_TOPK", "0") or 0)
        if _k > 1:                                   # top-k 累加 (macro-F1 用混淆累加); 默认关, 不影响 top-1
            kk = min(_k, logits.shape[-1])
            topk_idx = logits[sel].topk(kk, dim=-1).indices
            self._topk_hit = getattr(self, "_topk_hit", 0) + int((topk_idx == local[sel].unsqueeze(-1)).any(dim=-1).sum())
            cm = getattr(self, "_topk_cm", None)
            if cm is None:
                cm = self._topk_cm = {}              # (true,pred)->count, 供 macro-F1
            for t_, p_ in zip(local[sel].tolist(), pred.tolist()):
                cm[(t_, p_)] = cm.get((t_, p_), 0) + 1
        return int((pred == local[sel]).sum()), int(sel.sum())

    @staticmethod
    def _compute_metrics(eval_pred: EvalPrediction):
        predictions, labels = eval_pred
        # pretrain 时 _prediction_step 返回的 logits 是占位 zeros[N,1] (模型在做重构、不分类) → argmax 恒 0,
        # accuracy = label==0 比例, 毫无意义 → 不报 (避免 TB/控制台出现误导的 eval_accuracy)。
        # finetune (单任务头) 时 logits 是真的 [N, class_num] → 正常报 accuracy。探针 acc 由 trainer 单独打表/记 TB。
        import numpy as np
        if getattr(predictions, "ndim", np.ndim(predictions)) < 2 or predictions.shape[-1] <= 1:
            return {}
        predictions = predictions.argmax(axis=-1)
        return {"accuracy": (predictions == labels).mean().item()}
