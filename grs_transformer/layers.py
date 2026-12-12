"""Backbone, feature pyramid and encoder gate for the PCB detector.

HGNetv2 backbone adapted from D-FINE and PaddleDetection.
https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.

Encoder layers from DEIM, modified from D-FINE (https://github.com/Peterande/D-FINE/).
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.

Convolution and concatenation helpers adapted from Ultralytics YOLO, AGPL-3.0.
Gated convolution adapted from Yu and Wang, MambaOut (2024).
https://github.com/yuweihao/MambaOut
Stochastic depth follows timm. Copyright 2020 Ross Wightman.
"""

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "StemBlock",
    "HG_Stage",
    "ConvNormLayer_fuse",
    "SCDown",
    "TransformerEncoderBlock",
    "Concat",
    "DSM",
    "SRGEncoderGate",
]


# HGNetv2 backbone


class LearnableAffineBlock(nn.Module):
    """Apply a learned scalar scale and bias to the activation."""

    def __init__(self, scale_value=1.0, bias_value=0.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale_value]), requires_grad=True)
        self.bias = nn.Parameter(torch.tensor([bias_value]), requires_grad=True)

    def forward(self, x):
        return self.scale * x + self.bias


class ConvBNAct(nn.Module):

    def __init__(
        self,
        in_chs,
        out_chs,
        kernel_size,
        stride=1,
        groups=1,
        padding="",
        use_act=True,
        use_lab=False,
    ):
        super().__init__()
        self.use_act = use_act
        self.use_lab = use_lab
        if padding == "same":
            self.conv = nn.Sequential(
                nn.ZeroPad2d([0, 1, 0, 1]),
                nn.Conv2d(in_chs, out_chs, kernel_size, stride, groups=groups, bias=False),
            )
        else:
            self.conv = nn.Conv2d(
                in_chs,
                out_chs,
                kernel_size,
                stride,
                padding=(kernel_size - 1) // 2,
                groups=groups,
                bias=False,
            )
        self.bn = nn.BatchNorm2d(out_chs)
        if self.use_act:
            self.act = nn.ReLU()
        else:
            self.act = nn.Identity()
        if self.use_act and self.use_lab:
            self.lab = LearnableAffineBlock()
        else:
            self.lab = nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.lab(x)
        return x


class LightConvBNAct(nn.Module):

    def __init__(self, in_chs, out_chs, kernel_size, groups=1, use_lab=False):
        super().__init__()
        self.conv1 = ConvBNAct(in_chs, out_chs, kernel_size=1, use_act=False, use_lab=use_lab)
        self.conv2 = ConvBNAct(
            out_chs, out_chs, kernel_size=kernel_size, groups=out_chs, use_act=True, use_lab=use_lab
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class StemBlock(nn.Module):
    """HGNetv2 input stem with convolution and pooling paths."""

    def __init__(self, in_chs, mid_chs, out_chs, use_lab=False):
        super().__init__()
        self.stem1 = ConvBNAct(in_chs, mid_chs, kernel_size=3, stride=2, use_lab=use_lab)
        self.stem2a = ConvBNAct(mid_chs, mid_chs // 2, kernel_size=2, stride=1, use_lab=use_lab)
        self.stem2b = ConvBNAct(mid_chs // 2, mid_chs, kernel_size=2, stride=1, use_lab=use_lab)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, ceil_mode=True)
        self.stem3 = ConvBNAct(mid_chs * 2, mid_chs, kernel_size=3, stride=2, use_lab=use_lab)
        self.stem4 = ConvBNAct(mid_chs, out_chs, kernel_size=1, stride=1, use_lab=use_lab)

    def forward(self, x):
        x = self.stem1(x)
        x = F.pad(x, (0, 1, 0, 1))
        x2 = self.stem2a(x)
        x2 = F.pad(x2, (0, 1, 0, 1))
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class EseModule(nn.Module):

    def __init__(self, chs):
        super().__init__()
        self.conv = nn.Conv2d(chs, chs, kernel_size=1, stride=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x
        x = x.mean((2, 3), keepdim=True)
        x = self.conv(x)
        x = self.sigmoid(x)
        return torch.mul(identity, x)


class HG_Block(nn.Module):
    """Concatenate the input and intermediate features before aggregation."""

    def __init__(
        self,
        in_chs,
        mid_chs,
        out_chs,
        layer_num,
        kernel_size=3,
        residual=False,
        light_block=False,
        use_lab=False,
        agg="ese",
        drop_path=0.0,
    ):
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList()
        for i in range(layer_num):
            if light_block:
                self.layers.append(
                    LightConvBNAct(
                        in_chs if i == 0 else mid_chs,
                        mid_chs,
                        kernel_size=kernel_size,
                        use_lab=use_lab,
                    )
                )
            else:
                self.layers.append(
                    ConvBNAct(
                        in_chs if i == 0 else mid_chs,
                        mid_chs,
                        kernel_size=kernel_size,
                        stride=1,
                        use_lab=use_lab,
                    )
                )
        total_chs = in_chs + layer_num * mid_chs
        if agg == "se":
            aggregation_squeeze_conv = ConvBNAct(
                total_chs, out_chs // 2, kernel_size=1, stride=1, use_lab=use_lab
            )
            aggregation_excitation_conv = ConvBNAct(
                out_chs // 2, out_chs, kernel_size=1, stride=1, use_lab=use_lab
            )
            self.aggregation = nn.Sequential(aggregation_squeeze_conv, aggregation_excitation_conv)
        elif agg == "ese":
            aggregation_conv = ConvBNAct(total_chs, out_chs, kernel_size=1, stride=1, use_lab=use_lab)
            att = EseModule(out_chs)
            self.aggregation = nn.Sequential(aggregation_conv, att)
        else:
            raise ValueError(f"Unsupported HG aggregation {agg!r}")
        self.drop_path = nn.Dropout(drop_path) if drop_path else nn.Identity()

    def forward(self, x):
        identity = x
        output = [x]
        for layer in self.layers:
            x = layer(x)
            output.append(x)
        x = torch.cat(output, dim=1)
        x = self.aggregation(x)
        if self.residual:
            x = self.drop_path(x) + identity
        return x


class HG_Stage(nn.Module):
    """Optional depthwise downsampling followed by HG blocks."""

    def __init__(
        self,
        in_chs,
        mid_chs,
        out_chs,
        block_num,
        layer_num,
        downsample=True,
        light_block=False,
        kernel_size=3,
        use_lab=False,
        agg="se",
        drop_path=0.0,
    ):
        super().__init__()
        if downsample:
            self.downsample = ConvBNAct(
                in_chs,
                in_chs,
                kernel_size=3,
                stride=2,
                groups=in_chs,
                use_act=False,
                use_lab=use_lab,
            )
        else:
            self.downsample = nn.Identity()
        blocks_list = []
        for i in range(block_num):
            blocks_list.append(
                HG_Block(
                    in_chs if i == 0 else out_chs,
                    mid_chs,
                    out_chs,
                    layer_num,
                    residual=i > 0,
                    kernel_size=kernel_size,
                    light_block=light_block,
                    use_lab=use_lab,
                    agg=agg,
                    drop_path=drop_path[i] if isinstance(drop_path, (list, tuple)) else drop_path,
                )
            )
        self.blocks = nn.Sequential(*blocks_list)

    def forward(self, x):
        x = self.downsample(x)
        x = self.blocks(x)
        return x


# Pyramid projections and attention


def get_activation(act: str, inpace: bool = True):
    if act is None:
        return nn.Identity()
    if isinstance(act, nn.Module):
        return act
    choices = {
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "gelu": nn.GELU,
        "hardsigmoid": nn.Hardsigmoid,
    }
    if act.lower() not in choices:
        raise RuntimeError(f"Unsupported activation {act!r}")
    layer = choices[act.lower()]()
    if hasattr(layer, "inplace"):
        layer.inplace = inpace
    return layer


class ConvNormLayer_fuse(nn.Module):

    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size - 1) // 2 if padding is None else padding
        self.conv = nn.Conv2d(ch_in, ch_out, kernel_size, stride, groups=g, padding=padding, bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.ch_in, self.ch_out, self.kernel_size, self.stride, self.g, self.padding, self.bias = (
            ch_in,
            ch_out,
            kernel_size,
            stride,
            g,
            padding,
            bias,
        )

    def forward(self, x):
        if hasattr(self, "conv_bn_fused"):
            y = self.conv_bn_fused(x)
        else:
            y = self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, "conv_bn_fused"):
            self.conv_bn_fused = nn.Conv2d(
                self.ch_in,
                self.ch_out,
                self.kernel_size,
                self.stride,
                groups=self.g,
                padding=self.padding,
                bias=True,
            )
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_bn_fused.weight.data = kernel
        self.conv_bn_fused.bias.data = bias
        self.__delattr__("conv")
        self.__delattr__("norm")

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor()
        return (kernel3x3, bias3x3)

    def _fuse_bn_tensor(self):
        kernel = self.conv.weight
        running_mean = self.norm.running_mean
        running_var = self.norm.running_var
        gamma = self.norm.weight
        beta = self.norm.bias
        eps = self.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return (kernel * t, beta - running_mean * gamma / std)


class SCDown(nn.Module):
    """Pointwise projection followed by depthwise downsampling. Both convolutions use identity activations."""

    def __init__(self, c1, c2, k, s, act=None):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(c1, c2, 1, 1)
        self.cv2 = ConvNormLayer_fuse(c2, c2, k, s, c2)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class TransformerEncoderBlock(nn.Module):
    """Apply self-attention with 2D sinusoidal positions at the coarsest scale."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        pe_temperature=10000,
        normalize_before=False,
    ):
        super().__init__()
        self.normalize_before = normalize_before
        self.pe_temperature = pe_temperature
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def build_2d_sincos_position_embedding(self, w, h, embed_dim=256, temperature=10000.0):
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        assert (
            embed_dim % 4 == 0
        ), "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / temperature**omega
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, src, src_mask=None) -> torch.Tensor:
        b, c, h, w = src.size()
        src = src.flatten(2).permute(0, 2, 1)
        pos_embed = self.build_2d_sincos_position_embedding(w, h, c, self.pe_temperature).to(src.device)
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)
        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)
        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src.permute(0, 2, 1).reshape(-1, c, h, w).contiguous()


# Ultralytics YOLO, AGPL-3.0 license


def fuse_conv_and_bn(conv, bn):
    fusedconv = (
        nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        .requires_grad_(False)
        .to(conv.weight.device)
    )
    w_conv = conv.weight.view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))
    b_conv = (
        torch.zeros(conv.weight.shape[0], device=conv.weight.device) if conv.bias is None else conv.bias
    )
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)
    return fusedconv


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Convolution followed by batch normalization and an optional activation."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

    def convert_to_deploy(self):
        if hasattr(self, "bn"):
            self.conv = fuse_conv_and_bn(self.conv, self.bn)
            delattr(self, "bn")
            self.forward = self.forward_fuse


class DWConv(Conv):

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DSConv(nn.Module):
    """Depthwise convolution followed by a pointwise projection."""

    def __init__(self, c1, c2, k=3, s=1, d=1, act=True) -> None:
        super().__init__()
        self.dwconv = DWConv(c1, c1, k, s=s, d=d, act=act)
        self.pwconv = Conv(c1, c2, 1, act=act)

    def forward(self, x):
        return self.pwconv(self.dwconv(x))


class Concat(nn.Module):
    """Concatenate features along the selected dimension."""

    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


# Directional strip mixing


class DropPath(nn.Module):
    """Per-sample stochastic depth. The PCB configuration uses zero drop probability."""

    def __init__(self, drop_prob):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.size(0),) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        if keep > 0:
            mask.div_(keep)
        return x * mask


class LayerNormGeneral(nn.Module):
    """Normalize over the specified axes and apply broadcastable affine parameters."""

    def __init__(self, affine_shape=None, normalized_dim=(-1,), scale=True, bias=True, eps=1e-05):
        super().__init__()
        self.normalized_dim = normalized_dim
        self.use_scale = scale
        self.use_bias = bias
        self.weight = nn.Parameter(torch.ones(affine_shape)) if scale else None
        self.bias = nn.Parameter(torch.zeros(affine_shape)) if bias else None
        self.eps = eps

    def forward(self, x):
        c = x - x.mean(self.normalized_dim, keepdim=True)
        s = c.pow(2).mean(self.normalized_dim, keepdim=True)
        x = c / torch.sqrt(s + self.eps)
        if self.use_scale:
            x = x * self.weight
        if self.use_bias:
            x = x + self.bias
        return x


class MambaOut(nn.Module):
    """Gated convolution with a spatial branch and a bypass branch."""

    def __init__(
        self,
        inc,
        dim,
        expansion_ratio=8 / 3,
        kernel_size=7,
        conv_ratio=1.0,
        norm_layer=partial(LayerNormGeneral, eps=1e-06, normalized_dim=(1, 2, 3)),
        act_layer=nn.GELU,
        drop_path=0.0,
        **kwargs,
    ):
        super().__init__()
        self.norm = norm_layer((dim, 1, 1))
        hidden = int(expansion_ratio * dim)
        self.fc1 = nn.Conv2d(dim, hidden * 2, 1)
        self.act = act_layer()
        conv_channels = int(conv_ratio * dim)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.conv = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=conv_channels,
        )
        self.fc2 = nn.Conv2d(hidden, dim, 1)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.conv1x1 = Conv(inc, dim, 1) if inc != dim else nn.Identity()

    def forward(self, x):
        x = self.conv1x1(x)
        shortcut = x
        x = self.norm(x)
        g, i, c = torch.split(self.fc1(x), self.split_indices, dim=1)
        c = self.conv(c.contiguous())
        x = self.fc2(self.act(g) * torch.cat((i, c), dim=1))
        x = self.drop_path(x)
        return x + shortcut


class DSMStripConv(nn.Module):
    """Sum four independently normalized depthwise branches."""

    def __init__(self, ch, k=7):
        super().__init__()
        self.k = k
        p = k // 2
        self.dw_kk = nn.Conv2d(ch, ch, k, padding=p, groups=ch, bias=False)
        self.dw_1k = nn.Conv2d(ch, ch, (1, k), padding=(0, p), groups=ch, bias=False)
        self.dw_k1 = nn.Conv2d(ch, ch, (k, 1), padding=(p, 0), groups=ch, bias=False)
        self.dw_33 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.bn_kk = nn.BatchNorm2d(ch)
        self.bn_1k = nn.BatchNorm2d(ch)
        self.bn_k1 = nn.BatchNorm2d(ch)
        self.bn_33 = nn.BatchNorm2d(ch)

    def forward(self, x):
        return (
            self.bn_kk(self.dw_kk(x))
            + self.bn_1k(self.dw_1k(x))
            + self.bn_k1(self.dw_k1(x))
            + self.bn_33(self.dw_33(x))
        )


class DSM(MambaOut):
    """Directional strip mixer at a scale-fused pyramid merge node."""

    def __init__(
        self,
        inc,
        dim,
        expansion_ratio=8 / 3,
        kernel_size=7,
        conv_ratio=1.0,
        norm_layer=partial(LayerNormGeneral, eps=1e-06, normalized_dim=(1, 2, 3)),
        act_layer=nn.GELU,
        drop_path=0.0,
        **kwargs,
    ):
        super().__init__(
            inc,
            dim,
            expansion_ratio,
            kernel_size,
            conv_ratio,
            norm_layer,
            act_layer,
            drop_path,
            **kwargs,
        )
        conv_channels = int(conv_ratio * dim)
        self.conv = DSMStripConv(conv_channels, k=kernel_size)


# Encoder-side semantic reliability gate


class SRGEncoderGate(nn.Module):
    """Gate the coarsest feature map with the abnormal-minus-normal text direction."""

    def __init__(
        self,
        c1: int,
        c2: int,
        gc: int = 256,
        tau: float = 0.1,
        gamma_init: float = 0.001,
        gamma_max: float | None = None,
        eps: float = 1e-06,
    ):
        super().__init__()
        self.tau = float(tau)
        self.eps = float(eps)
        self.gamma_max = None if gamma_max is None else float(gamma_max)
        self.image_proj = Conv(c1, c2, k=1, act=False) if c1 != c2 else nn.Identity()
        self.guide_proj = nn.Linear(gc, c2)
        self.refine = DSConv(c1, c2, k=3, s=1, act=False)
        self.shortcut = Conv(c1, c2, k=1, act=False) if c1 != c2 else nn.Identity()
        if self.gamma_max is None:
            self.gamma_raw = nn.Parameter(torch.full((), float(gamma_init)))
        else:
            if self.gamma_max <= 0:
                raise ValueError(f"gamma_max must be positive, got {self.gamma_max}")
            gamma_ratio = min(max(float(gamma_init) / self.gamma_max, 1e-06), 1.0 - 1e-06)
            self.gamma_raw = nn.Parameter(torch.tensor(math.log(gamma_ratio / (1.0 - gamma_ratio))))
        self.last_gate_map = None

    @property
    def gamma(self) -> torch.Tensor:
        if self.gamma_max is None:
            return self.gamma_raw
        return self.gamma_max * torch.sigmoid(self.gamma_raw)

    def forward(self, x: torch.Tensor, anchor_feats: torch.Tensor) -> torch.Tensor:
        if anchor_feats.dim() == 2:
            anchor_feats = anchor_feats.unsqueeze(0).repeat(x.shape[0], 1, 1)
        if anchor_feats.shape[1] != 2:
            raise ValueError(
                f"SRGEncoderGate expects normal/abnormal anchors with shape [B, 2, C], got {tuple(anchor_feats.shape)}"
            )
        if anchor_feats.shape[0] != x.shape[0]:
            raise ValueError(
                f"SRGEncoderGate batch mismatch: anchors={anchor_feats.shape[0]}, x={x.shape[0]}"
            )
        normal_feat = anchor_feats[:, 0]
        abnormal_feat = anchor_feats[:, 1]
        guide = F.normalize(abnormal_feat - normal_feat, p=2, dim=-1, eps=self.eps)
        guide = F.normalize(self.guide_proj(guide), p=2, dim=-1, eps=self.eps)
        image_embed = F.normalize(self.image_proj(x), p=2, dim=1, eps=self.eps)
        gate_logits = torch.einsum("bchw,bc->bhw", image_embed, guide) / max(self.tau, self.eps)
        gate = gate_logits.sigmoid().unsqueeze(1)
        self.last_gate_map = gate.detach()
        return self.shortcut(x) + self.gamma.to(x.dtype) * self.refine(x * gate)
