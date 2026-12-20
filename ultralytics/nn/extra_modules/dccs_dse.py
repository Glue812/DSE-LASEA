# -*- coding: utf-8 -*-
"""
DCCS-Det 主干移植模块 —— DSE（Dual-stream Saliency Enhancement，双流显著性增强）
================================================================================
论文 : DCCS-Det: Directional Context and Cross-Scale-Aware Detector for Infrared
       Small Target (arXiv:2601.16428, IEEE TGRS 2026)
官方代码: https://github.com/ML202010/DCCS-Det   （model/auxiliary.py）

与官方实现的对应关系（本文件为忠实移植，仅做框架适配）:
    DSEChannelAttention  <- 官方 ChannelAttentionModule   （GAP+GMP → 两层1×1卷积 → Sigmoid）
    dse_channel_shuffle  <- 官方 channel_shuffle          （BHWC 域通道混洗）
    DSESS2D              <- 官方 SS2D                     （四方向选择性扫描 + z分支通道注意力门控
                                                          + out_norm + 内部残差 out+a）
    DSEBlock             <- 官方 SS_Conv_SSM（即论文 DSE Block）:
                            通道折半 → 左支路[BN+3×3+BN+ReLU+3×3+BN+ReLU+1×1+ReLU，乘通道注意力]
                                     + 右支路[LayerNorm → DSESS2D]
                            → Concat → Channel Shuffle(groups=2) → 残差
    Blocks_DSE           <- 官方 DCCS 主干的"双流并联"结构:
                            ResNet Bottleneck 组（框架原生 Blocks）与 DSE 支路同输入并联,
                            两支路输出 Concat 后经 1×1 Conv 融合（对应官方 post_fuse）,
                            融合后通道数不变, 因此 yaml 中索引与 RT-DETR50 基线完全一致。

依赖: torch, einops, timm, 以及 selective scan CUDA 实现（二选一）:
    pip install mamba-ssm                # 推荐, 与你框架 mamba.py 同源
    # 或 pip install selective-scan      # VMamba v1 内核（备选）

框架适配说明:
    - ultralytics 流水线中特征图为 (B, C, H, W)，官方 SS_Conv_SSM 在 (B, H, W, C) 域运算,
      DSEBlock 内部完成 BCHW↔BHWC 转换, 对外保持 BCHW 接口。
    - Blocks_DSE 的主支路属性名为 self.blocks, 与基线 RT-DETR50 的 state_dict 键名一致,
      因此基线预训练权重的主干部分可以直接迁移（DSE 分支与 fuse 为新初始化）。
    - tasks.py 注册（两处, 详见集成说明）:
        import 区: from ultralytics.nn.extra_modules.dccs_dse import Blocks_DSE
        parse_model 中 elif m is Blocks: 分支之后新增（通道计算与 Blocks 分支完全相同）:
            elif m is Blocks_DSE:
                block_type = globals()[args[1]] if isinstance(args[1], str) else args[1]
                c1, c2 = ch[f], args[0] * block_type.expansion   # 与 Blocks 分支一致（BottleNeck.expansion=4）
                args = [c1, args[0], block_type, *args[2:]]
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from timm.models.layers import DropPath

# ----------------------------------------------------------------------
# selective scan 内核导入（与官方 DCCS-Det 相同的两个来源）
# ----------------------------------------------------------------------
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    selective_scan_fn = None

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
except Exception:
    selective_scan_fn_v1 = None

# ----------------------------------------------------------------------
# 框架原生组件导入（已在用户框架实测确认定义位置）:
#   Blocks / BottleNeck 均定义于核心 ultralytics/nn/modules/block.py
#   （BottleNeck: torchvision 风格, expansion=4, 签名 (ch_in, ch_out, stride, shortcut, act, variant)）
# ----------------------------------------------------------------------
try:
    from ..modules.block import Blocks, BottleNeck            # 真实定义处（相对导入）
except Exception:
    try:
        from ultralytics.nn.modules.block import Blocks, BottleNeck   # 绝对导入兜底
    except Exception:
        Blocks = None
        BottleNeck = None


class DSEChannelAttention(nn.Module):
    """通道注意力（GAP 与 GMP 共享两层 1×1 卷积, 相加后 Sigmoid）。对应官方 ChannelAttentionModule。"""

    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
        return self.sigmoid(out)


def dse_channel_shuffle(x, groups: int = 2):
    """通道混洗（输入 BHWC）。对应官方 channel_shuffle。"""
    batch_size, height, width, num_channels = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, height, width, groups, channels_per_group)
    x = torch.transpose(x, 3, 4).contiguous()
    x = x.view(batch_size, height, width, -1)
    return x


class DSESS2D(nn.Module):
    """四方向选择性扫描单元（忠实移植官方 SS2D）。

    - 输入/输出均为 (B, H, W, C)，内部残差: return out + a
    - z 分支经过 DSEChannelAttention 门控（官方在 VMamba 原版基础上加入的改进）
    - out_norm: LayerNorm(d_inner)，作用于扫描输出后再与 silu(z) 相乘
    """

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.0,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))      # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)                        # (K=4, D)

        # 选择内核: mamba_ssm 优先, 其次 VMamba selective_scan
        if selective_scan_fn is not None:
            self.forward_core = self.forward_corev0
        elif selective_scan_fn_v1 is not None:
            self.forward_core = self.forward_corev1
        else:
            raise RuntimeError(
                "[DSESS2D] 未找到 selective scan CUDA 实现。请先安装:\n"
                "    pip install mamba-ssm\n"
                "（编译需要 nvcc 与 CUDA_HOME; 若编译失败可用官方预编译 wheel, 见集成说明文档）"
            )

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
        self.channel_attention = DSEChannelAttention(in_channels=self.d_inner)

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        """x: (B, d_inner, H, W)。mamba_ssm 内核, 返回四个扫描方向的输出 (B, d_inner, L)。"""
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack(
            [x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1
        ).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)                 # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)              # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)              # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)                  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)          # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward_corev1(self, x: torch.Tensor):
        """x: (B, d_inner, H, W)。VMamba selective_scan 内核, 返回同 forward_corev0。"""
        self.selective_scan = selective_scan_fn_v1

        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack(
            [x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1
        ).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, a: torch.Tensor, **kwargs):
        """a: (B, H, W, C) → (B, H, W, C)，内部含残差 out + a。"""
        B, H, W, C = a.shape

        xz = self.in_proj(a)
        x, z = xz.chunk(2, dim=-1)
        z = z.permute(0, 3, 1, 2)
        z = self.channel_attention(z) * z
        z = z.permute(0, 2, 3, 1).contiguous()
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out + a


class DSEBlock(nn.Module):
    """双流显著性增强模块（忠实移植官方 SS_Conv_SSM，即论文 DSE Block）。

    对外接口为 (B, C, H, W)（ultralytics 流水线），内部转 BHWC 运算:
        通道折半 → 左支路[BN+3×3+BN+ReLU+3×3+BN+ReLU+1×1+ReLU，乘 GAP/GMP 通道注意力]
                 + 右支路[LayerNorm → DSESS2D（内含门控与残差）]
        → Concat → Channel Shuffle(groups=2) → 残差相加
    """

    def __init__(self, dim, d_state=16, drop_path=0.0, **kwargs):
        super().__init__()
        c_b = dim // 2
        self.ln_1 = nn.LayerNorm(c_b, eps=1e-6)  # 与官方 norm_layer 一致
        self.self_attention = DSESS2D(d_model=c_b, dropout=0.0, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.local_conv = nn.Sequential(
            nn.BatchNorm2d(c_b),
            nn.Conv2d(in_channels=c_b, out_channels=c_b, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c_b),
            nn.ReLU(),
            nn.Conv2d(in_channels=c_b, out_channels=c_b, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(c_b),
            nn.ReLU(),
            nn.Conv2d(in_channels=c_b, out_channels=c_b, kernel_size=1, stride=1),
            nn.ReLU(),
        )
        self.channel_attention = DSEChannelAttention(in_channels=c_b)

    def forward(self, x: torch.Tensor):
        """x: (B, C, H, W) → (B, C, H, W)"""
        xb = x.permute(0, 2, 3, 1).contiguous()  # → BHWC
        input_left, input_right = xb.chunk(2, dim=-1)
        input_right = self.ln_1(input_right)
        input_left = self.ln_1(input_left)

        # 右支路: 方向感知全局上下文（SS2D）
        x_att = self.drop_path(self.self_attention(input_right))

        # 左支路: 局部细节 + 通道注意力门控
        b0 = input_left.permute(0, 3, 1, 2).contiguous()  # → BCHW
        b1 = self.local_conv(b0)
        b2 = self.channel_attention(b0)
        input_left = (b1 * b2).permute(0, 2, 3, 1).contiguous()  # → BHWC

        output = dse_channel_shuffle(torch.cat((input_left, x_att), dim=-1), groups=2)
        output = output.permute(0, 3, 1, 2).contiguous()  # → BCHW
        return output + x


class Blocks_DSE(nn.Module):
    """RT-DETR 主干阶段封装：原生 ResNet Bottleneck 组 与 DSE 支路 并联融合。

    结构（对应官方 DCCS 主干的双流设计: VSSM 支路 ∥ ResNet 支路, post_fuse 1×1 融合）:
        主支路  : Blocks(ch_in, ch_out, block, block_nums, stage_num, act)   ← 框架原生, 与基线完全一致
                  输出通道 = ch_out × block.expansion（本框架 BottleNeck.expansion=4, torchvision 风格）
        DSE支路 : [对齐层(跨阶段时 3×3 stride-2, 对应官方 PatchEmbed/PatchMerging 的角色)]
                  → DSEBlock × dse_depth（运行在基宽 ch_out 上, 对应官方 DCCS 的 64/128/256/512 布局,
                    因此各阶段 DSE 参数量与官方一致）
        融合    : Concat(主支路, DSE支路) → 1×1 Conv（对应官方 post_fuse）→ 输出 ch_out × expansion
                  与基线 Blocks 输出通道一致, S3/S4/S5 送入 head 的通道数与 RT-DETR50 完全相同。

    yaml 用法（与 RT-DETR50.yaml 唯一区别是 Blocks → Blocks_DSE）:
        - [-1, 1, Blocks_DSE, [64, BottleNeck, 3, 2, 'relu']]
    可选: dse_depth（DSE 支路堆叠数, 默认 1; 论文消融最优为 2, 可作对照实验）:
        - [-1, 1, Blocks_DSE, [64, BottleNeck, 3, 2, 'relu', 2]]

    注: 主支路属性名保持 self.blocks, 与基线 RT-DETR50 的 Blocks 属性结构一致。
    """

    def __init__(self, ch_in, ch_out, block, block_nums, stage_num, act='relu', dse_depth=1):
        super().__init__()
        if Blocks is None or BottleNeck is None:
            raise RuntimeError(
                "[Blocks_DSE] 未找到框架 Blocks/BottleNeck。已实测二者定义于 "
                "ultralytics/nn/modules/block.py, 若仍报错请检查框架文件完整性或修改本文件顶部 import。"
            )
        co_full = ch_out * getattr(block, 'expansion', 1)   # 主支路实际输出通道（expansion=4 → 256/512/1024/2048）

        self.blocks = Blocks(ch_in, ch_out, block, block_nums, stage_num, act)

        # DSE 支路与主支路同输入; 跨阶段(stage_num != 2)时与主支路首 cell 一样做 stride-2 对齐
        if ch_in != ch_out or stage_num != 2:
            self.align = nn.Sequential(
                nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=2 if stage_num != 2 else 1, padding=1, bias=False),
                nn.BatchNorm2d(ch_out),
                nn.ReLU(inplace=True),
            )
        else:
            self.align = nn.Identity()

        # DSE 支路运行在基宽 ch_out 上（与官方 DCCS-Det 各阶段宽度一致, 参数量与论文对齐）
        self.dse_branch = nn.ModuleList([DSEBlock(ch_out) for _ in range(max(1, int(dse_depth)))])
        self.fuse = nn.Conv2d(co_full + ch_out, co_full, kernel_size=1)  # 对应官方 post_fuse, 输出与基线 Blocks 一致

    def forward(self, x):
        y_main = self.blocks(x)      # 主支路: ResNet Bottleneck 组
        y_dse = self.align(x)        # DSE 支路: 同输入, 先对齐分辨率/通道
        for blk in self.dse_branch:
            y_dse = blk(y_dse)
        return self.fuse(torch.cat([y_main, y_dse], dim=1))
# 注：部分内容可能由AI生成
