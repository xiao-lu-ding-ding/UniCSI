import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from core.registries import build_model, MODEL
from einops import rearrange

@MODEL.register_module('encoder2')
class encoder2(nn.Module):
    def __init__(self,
                 layer_num,
                 residual_block_config,
                 AttentionBlock_config,  # 里面筛选要不要另一个attn了
                 Norm_config,
                 ly_dim=0,
                 gradient_checkpointing=False):
        super(encoder2, self).__init__()
        self.block = build_model(residual_block_config)
        self.attn_block_list = nn.ModuleList()
        for i in range(layer_num):
            self.attn_block_list.append(build_model(AttentionBlock_config))
        self.final_norm = build_model(Norm_config)
        self.dropout = nn.Dropout(p=0.1)
        self.ly_dim=ly_dim
        self.gradient_checkpointing = gradient_checkpointing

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
    给cross attn用的
    '''
    @staticmethod
    def _construct_and_invert_group_time_mask(
        group_ids: torch.Tensor, attention_mask: torch.Tensor, floating_type: torch.dtype
    ) -> torch.Tensor:
        # construct group_mask (batch, batch) from group ids
        # a cell is True if both row and col had the same group id
        group_mask = group_ids[:, None] == group_ids[None, :]
        # outer product of group_mask and attention_mask (time_mask)
        # group_time_mask combines group and time masks to ensure that attention only uses
        # tokens from the same group which are also not masked in time
        group_time_mask = torch.einsum("qb, bt -> qbt", group_mask, attention_mask)  # md，就是吧b*b但是没有求和，相当于把每个b都和b的每一个都乘了一下，位乘,但是这样计算冗余的呀。。。大致理解就是，还是q组（或者说这里的batch，或者说单个时序样本），分别得到一个attention_mask.
        # 简单来说，应该就是分组attention。

        if torch.is_floating_point(group_time_mask):
            # this ensures that mixed precision training does not overflow
            floating_type = group_time_mask.dtype

        # reshape mask to shape of attention scores
        group_time_mask = rearrange(group_time_mask, "q b t -> t 1 q b")
        group_time_mask = (1.0 - group_time_mask) * torch.finfo(floating_type).min

        return group_time_mask


    def forward(self, x, attention_mask, group_ids, output_attentions):
        '''
        使用的是chronos中的内容
        x: [batch_size, patch_num, patch_size], 这里是已经拆解为patch的结果， 需要已经掩膜过的
        attention_mask: [bs, patch_num] 注, 0表述遮住, 1表述显露
        position_ids: patch的编号，使用RoPE需要这个
        然后他还得做初步的标准化，这个得在输入前就搞定。。
        '''
        _, patch_num, _ = x.shape
        extend_attention_mask = self._expand_and_invert_time_attention_mask(attention_mask, x.dtype)  # 变成加性
        position_ids = torch.arange(0, patch_num, dtype=torch.long, device=x.device).unsqueeze(0)  # 给patch用的
        # corss attention
        if group_ids is not None:
            group_time_mask = self._construct_and_invert_group_time_mask(group_ids, attention_mask, x.dtype)
        else:
            group_time_mask = None

        # 初始的embedding
        x = self.block(x)

        if output_attentions:
            '''
            需要返回 attn 时不能用 checkpoint（checkpoint 不支持非 tensor 的额外输出）
            只返回最后一层的 attn
            '''
            for i, (layer_module) in enumerate(self.attn_block_list):
                if i == len(self.attn_block_list) - 1:
                    x, attn = layer_module(x, extend_attention_mask, group_time_mask, position_ids, True)
                    attn = attn.mean(dim=1)
                else:
                    x, _ = layer_module(x, extend_attention_mask, group_time_mask, position_ids, False)
        else:
            for i, (layer_module) in enumerate(self.attn_block_list):
                if self.gradient_checkpointing and self.training:
                    # checkpoint: 不保存中间激活值，backward 时重新计算
                    # use_reentrant=False 是 PyTorch 推荐的新模式
                    x, _ = torch_checkpoint(
                        layer_module,
                        x, extend_attention_mask, group_time_mask, position_ids, False,
                        use_reentrant=False,
                    )
                else:
                    x, _ = layer_module(x, extend_attention_mask, group_time_mask, position_ids, False)
            attn = None

        if self.ly_dim > 0:
            x = x.view(-1, self.ly_dim, patch_num, x.shape[-1])
            x = self.final_norm(x)
            x = x.view(-1, patch_num, x.shape[-1])
        else:
            x = self.final_norm(x)

        x = self.dropout(x)
        return x, attn

'''
重塑网络结构，上面这个感觉太垃圾了，不规范
根据另外两个时序模型总结，抽象出一个简单的transformer架构
1. 输入预处理可由 `initial_norm` 统一控制：dataset 侧 `global_standlization`，或 model 侧 `chronos_IN` / `LN`
2. 随后经过patch
3. embedding 加上位置编码， chronos是RoPE
4. Mask也要传进来
5. 然后经过encoder
6. 再来一个norm + dropout （用它提供的InstanceNorm）
7. 然后就是下游的两个任务，重构直接用这个残差块，分类，按照moment的结构吧
总体结构跟上面差不多，改的是encoder，和下面两个网络
'''
@MODEL.register_module("chronos_base")
class ChronosBase(nn.Module):
    def __init__(self,
                task_name,
                device,
                raw_batch_size,
                nclasses,
                encoder_config,
                tar_net_config,
                class_dim=1,
                dropout=0.1,

        ):
        super(ChronosBase, self).__init__()
        # self.chosen_antenna_num = len(chosen_antenna_idx)
        self.device = device
        self.raw_batch_size = raw_batch_size
        self.encoder = build_model(encoder_config)
        '''
        moment是直接一个dropout+线性层,重构和分类都是如此。。。
        确实，如果真能达到表征学习的话，理应如此, 前提也得是表征够丰富

        如果只有一层的话，在widar3上无法收敛，（其实本质就是表征的不够好吧。。。）
        还是维持双层的配置暂时
        '''
        # [bs, patch_num, embed_dim]
        if task_name == 'reconstruction':
            self.tar_net = build_model(tar_net_config)

            # 听从cladue建议，还是加深一下看看
            # self.tar_net = nn.Sequential(
            #     nn.Linear(768, 1024),
            #     nn.ReLU(),
            #     nn.LayerNorm([32, 1024]),
            #     nn.Dropout(p=dropout),

            #     # nn.Linear(1024, 1024),
            #     # nn.ReLU(),
            #     # nn.LayerNorm([32, 1024]),
            #     # nn.Dropout(p=dropout),

            #     nn.Linear(1024, 16)
            # )

        elif task_name == 'classification':
            self.output_embed = nn.Linear(768, 32)  # 先tm降低一下
            self.class_net = nn.Sequential( # 为什么减少一层好像收敛变慢了？
                # nn.Dropout(p=dropout),
                # nn.Linear(class_dim, nclasses),

                # nn.Dropout(p=dropout),
                nn.Linear(class_dim, 1024),  # 感觉这一块的几个是规范结构
                nn.ReLU(),
                nn.LayerNorm(1024),
                nn.Dropout(p=dropout),

                # nn.Linear(1024, 1024),  # 感觉这一块的几个是规范结构
                # nn.ReLU(),
                # nn.LayerNorm(1024),
                # nn.Dropout(p=dropout),

                nn.Linear(1024, nclasses)
            )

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


    def forward(self, x, mask, task_type):
        '''
        shape: [bs, patch_num, patch_size]  目前的bs是拼接上device和sub的
        bool_indices: [bs, patch_num]
        '''
        bs, patch_num, _ = x.shape
        attention_mask = self._expand_and_invert_time_attention_mask(mask, x.dtype)
        position_ids = torch.arange(0, patch_num, dtype=torch.long, device=self.device).unsqueeze(0)
        # output_attentions = True
        x, attn = self.encoder(x, attention_mask, position_ids)
        # 得到的应该是 [bs, patch_num, embed_dim]

        if task_type == 'reconstruction':
            output = self.tar_net(x)
        elif task_type == 'classification':
            # 这一套是按照momnet来的
            data = self.output_embed(x) # 先降低维度

            data = data.view(self.raw_batch_size, -1, data.shape[1], data.shape[-1])  # [bs, multi, patch_size, 32]
            data = data.permute(0, 2, 1, 3).reshape(self.raw_batch_size, data.shape[2], -1)
            data = data.mean(dim=1)  # patch上求均值

            output = self.class_net(data)  # 原始的分类网络

        return output, attn

'''
# 重新注册个真正的LN
他用的实际上是IN
'''
@MODEL.register_module("LayerNorm")
class LayerNorm(nn.Module):
    def __init__(self, sample_shape: list):
        """
        Construct a layernorm module in the T5 style. No bias and no subtraction of mean.
        """
        super().__init__()
        self.bn = nn.LayerNorm(sample_shape)

    def forward(self, hidden_states):
        return self.bn(hidden_states)


@MODEL.register_module("CustomNorm")
class CustomNorm(nn.Module):

    def __init__(self, dim: int | tuple[int, ...] | list[int]):
        """
        Construct a layernorm module in the T5 style. No bias and no subtraction of mean.
        """
        super().__init__()
        if isinstance(dim, int):
            dim = (dim,)
        else:
            dim = tuple(dim)
        self.dim = dim

    def norm(
        self,
        x: torch.Tensor,

        eps: float = 1e-5,
    ) -> torch.Tensor:
        """
        对指定维度做 LayerNorm 风格的归一化，不需要提前固定 normalized_shape。

        例子:
            x.shape == [N, C, L]
            norm(x, dim=1)       -> 只沿 C 维归一化
            norm(x, dim=(1, 2))  -> 沿 C 和 L 两个维度归一化
        """
        ndim = x.dim()
        dim = tuple(sorted({d if d >= 0 else ndim + d for d in self.dim}))
        if any(d < 0 or d >= ndim for d in dim):
            raise ValueError(f"Invalid dim {dim} for tensor with {ndim} dims")

        mean = x.mean(dim=dim, keepdim=True)
        var = (x - mean).pow(2).mean(dim=dim, keepdim=True)
        return (x - mean) / torch.sqrt(var + eps)

    def forward(self, x):
        return self.norm(x)


@MODEL.register_module("GroupNorm")
class GroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, num_channels)

    def forward(self, x):
        return self.norm(x)


@MODEL.register_module("classification_head")
class ClassificationHead(nn.Module):
    def __init__(self, class_num, in_dim, multivariate_num, reduction=None, embed_dim=32,
                 shuffle_train=False, shuffle_eval=False, chan_id=False, id_dim=16):
        super().__init__()
        self.multivariate_num = multivariate_num
        # chan_id: 拼接前给每 channel 附一个可学身份编码(按 canonical 通道下标), 在 shuffle 前拼 → 身份随特征走、不靠位置。
        # 验证"concat 优势=靠固定位置识别 channel-specific 特征": 乱序+身份码若能恢复精度→特征确为通道特异且身份可携带。
        self.chan_id = chan_id
        self.id_dim = id_dim if chan_id else 0
        if chan_id:
            self.id_emb = nn.Embedding(multivariate_num, id_dim)
        # channel-order 增强: 拼接前每样本随机置换 channel 顺序。shuffle_train=训练时打乱(=顺序无关增强);
        # shuffle_eval=eval 时也打乱(=测随机序鲁棒性)。encoder 对 channel 置换等变(块对角注意力无位置编码),
        # feat_cache 存每通道特征 → 在此(gather 之后)置换正确且与缓存兼容。
        self.shuffle_train = shuffle_train
        self.shuffle_eval = shuffle_eval

        # 降维 bottleneck: embed_dim=32 即原版 768→32; embed_dim=None 则不降维(直接用 in_dim)
        self.embed_dim = embed_dim if embed_dim is not None else in_dim
        if embed_dim is not None:
            self.output_embed = build_model(
                dict(
                    name="residual_block",
                    in_dim=in_dim,
                    h_dim=1024,
                    out_dim=embed_dim,
                    act_fn_name="relu",
                    dropout_p=0.1,
                    use_layer_norm=False,
                )
            )
        else:
            self.output_embed = nn.Identity()

        # 决定如何进行聚合
        self.reduction = 'concat' if reduction is None else reduction

        if self.reduction == 'concat':
            class_dim = multivariate_num * (self.embed_dim + self.id_dim)
        self.mlp = build_model(
            dict(
                name='common_MLP',
                in_dim=class_dim,
                hidden_dim=1024,
                out_dim=class_num,
                num_layers=2,
            )
        )

        # import random
        # self.order = [i for i in range(54)]
        # random.shuffle(self.order)

    def forward(self, data, shuffle=False):
        '''
        x [bs, patch_num, model_dim]  输入应该是这个。
        在最初的版本，我是使用了moment的方案，直接将multivariate 与 model_dim 进行拼接，patch求均值，效果凑合吧
        拓展分类的方式
        其实解偶了之后还好，基本上分类的秩序问题和提特征应该也没什么关系了
            加上了CrossAttn

            multivar取均值，patch平铺显然不行
            试一下原始的，和全拼接的
        '''
        data = self.output_embed(data) # 先降低维度
        data = data.view(-1, self.multivariate_num, data.shape[1], data.shape[-1])
        # [bs, multi, patch_size, dim]

        # data = data.mean(dim=1)  # 经过cross attn了，直接平均， patch_size就不消除了
        # data = data.view(data.shape[0], -1)

        data = data.permute(0, 2, 1, 3)                       # [bs, patch, multi, embed]
        if self.chan_id:                                      # 拼身份码(canonical 下标), 在 shuffle 前 → 身份随特征走
            ids = torch.arange(self.multivariate_num, device=data.device)
            e = self.id_emb(ids)[None, None, :, :].expand(data.shape[0], data.shape[1], -1, -1)  # [bs,patch,multi,id_dim]
            data = torch.cat([data, e], dim=-1)               # [bs, patch, multi, embed+id_dim]
        do_shuffle = shuffle or (self.shuffle_train and self.training) or (self.shuffle_eval and not self.training)
        if do_shuffle:
            B, P, M, E = data.shape
            perm = torch.argsort(torch.rand(B, M, device=data.device), dim=1)          # [B, M] 每样本独立置换
            data = torch.gather(data, 2, perm[:, None, :, None].expand(B, P, M, E))     # 沿 channel 维按样本各自置换

        data = data.reshape(-1, data.shape[1], data.shape[2] * data.shape[3])
        data = data.mean(dim=1)  # patch上求均值

        output = self.mlp(data)  # 原始的分类网络

        return output


'''
来一个，前面的几个都不行
通用等宽mlp
'''
@MODEL.register_module("common_MLP")
class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        use_norm: bool = True,
        use_residual: bool = False,
    ):
        super().__init__()

        act_fn = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]

        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                if use_norm:
                    layers.append(nn.LayerNorm(dims[i+1]))
                layers.append(act_fn())
                layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)
        self.use_residual = use_residual and (in_dim == out_dim)

    def forward(self, x):
        out = self.net(x)
        if self.use_residual:
            out = out + x
        return out


# 支持的层类型
LAYER_REGISTRY = {
    "linear": lambda in_dim, out_dim, **kwargs: nn.Linear(in_dim, out_dim, bias=kwargs.get("bias", True)),
    "layernorm": lambda dim, **kwargs: nn.LayerNorm(dim),
    "batchnorm": lambda dim, **kwargs: nn.BatchNorm1d(dim),
    "relu": lambda **kwargs: nn.ReLU(),
    "gelu": lambda **kwargs: nn.GELU(),
    "silu": lambda **kwargs: nn.SiLU(),
    "leaky_relu": lambda **kwargs: nn.LeakyReLU(kwargs.get("negative_slope", 0.01)),
    "dropout": lambda **kwargs: nn.Dropout(kwargs.get("p", 0.1)),
    "identity": lambda **kwargs: nn.Identity(),
}

@MODEL.register_module("custom_mlp")
class CustomMLP(nn.Module):
    """
    通用 MLP，通过字典列表定义每一层
    使用示例：
        mlp = MLP(layers=[
            {"type": "linear", "in_dim": 768, "out_dim": 256},
            {"type": "layernorm", "dim": 256},
            {"type": "gelu"},
            {"type": "dropout", "p": 0.1},
            {"type": "linear", "in_dim": 256, "out_dim": 10},
        ])
    """
    def __init__(self, layers: list[dict], use_residual: bool = False):
        super().__init__()

        self.use_residual = use_residual
        self.net = nn.Sequential()

        # 记录首尾维度，用于残差连接
        self.in_dim: int = 0
        self.out_dim: int = 0

        for i, layer_cfg in enumerate(layers):
            layer = self._build_layer(layer_cfg)
            self.net.add_module(f"layer_{i}", layer)

            # 记录维度
            if layer_cfg["type"] == "linear":
                if self.in_dim is None:
                    self.in_dim = layer_cfg["in_dim"]
                self.out_dim = layer_cfg["out_dim"]

        # 残差连接需要首尾维度相同
        if use_residual and self.in_dim != self.out_dim:
            self.proj = nn.Linear(self.in_dim, self.out_dim)
        else:
            self.proj = None

    def _build_layer(self, cfg: dict) -> nn.Module:
        layer_type = cfg["type"]
        if layer_type not in LAYER_REGISTRY:
            raise ValueError(f"Unknown layer type: {layer_type}. Available: {list(LAYER_REGISTRY.keys())}")

        # 提取参数，排除 "type"
        kwargs = {k: v for k, v in cfg.items() if k != "type"}
        return LAYER_REGISTRY[layer_type](**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.use_residual:
            res = self.proj(x) if self.proj is not None else x
            out = out + res
        return out

    @staticmethod
    def register_layer(name: str, builder):
        """注册自定义层类型"""
        LAYER_REGISTRY[name] = builder
