# -*- coding: utf-8 -*-
"""DSE 主干移植 —— 服务器冒烟测试（训练前必跑）

用法（在服务器上, rtdetr 环境, Code 目录下）:
    python smoke_test_dse.py

通过标准: 三组测试全部打印 OK, 且无报错。
"""
import torch

print('torch:', torch.__version__, '| CUDA 可用:', torch.cuda.is_available())
if not torch.cuda.is_available():
    print('（未检测到 GPU, 将用 CPU 跑小规模测试, 速度较慢但足以验证）')

from ultralytics.nn.extra_modules.dccs_dse import DSEBlock, Blocks_DSE  # noqa: E402

try:
    from ultralytics.nn.extra_modules.block import BottleNeck
except Exception:
    from ultralytics.nn.extra_modules import BottleNeck  # 兜底: 若 BottleNeck 在包 __init__ 导出


def params_m(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# ------------------------------------------------------------------
# [1] 单个 DSEBlock（论文 DSE Block 本体）
# ------------------------------------------------------------------
x = torch.randn(2, 64, 64, 64, device=dev)
blk = DSEBlock(64).to(dev)
y = blk(x)
y.sum().backward()
print(f'[1] DSEBlock(64): {tuple(x.shape)} -> {tuple(y.shape)} | 参数 {params_m(blk):.2f}M | 前向+反向 OK')

# ------------------------------------------------------------------
# [2] 四个主干阶段封装 Blocks_DSE（imgsz=256 对应的真实输入分辨率）
# ------------------------------------------------------------------
stages = [
    # (ch_in, ch_out, block_nums, stage_num, 输入特征边长)
    (64, 64, 3, 2, 64),    # stage1 -> P2
    (64, 128, 4, 3, 64),   # stage2 -> P3
    (128, 256, 6, 4, 32),  # stage3 -> P4
    (256, 512, 3, 5, 16),  # stage4 -> P5
]
total = 0.0
for ci, co, bn, sn, s in stages:
    m = Blocks_DSE(ci, co, BottleNeck, bn, sn, 'relu').to(dev)
    xi = torch.randn(2, ci, s, s, device=dev, requires_grad=True)
    yo = m(xi)
    yo.sum().backward()
    p = params_m(m)
    total += p
    print(f'[2] Stage{sn}: {tuple(xi.shape)} -> {tuple(yo.shape)} | 参数 {p:.2f}M | 前向+反向 OK')
print(f'[2] 主干四阶段合计参数（含原 ResNet 部分）: {total:.2f}M')

# ------------------------------------------------------------------
# [3] AMP 半精度前向（模拟训练时 amp=True 的 autocast 环境）
# ------------------------------------------------------------------
amp_ok = False
if dev.startswith('cuda'):
    with torch.autocast('cuda'):
        m = Blocks_DSE(64, 128, BottleNeck, 4, 3, 'relu').to(dev)
        yo = m(torch.randn(1, 64, 64, 64, device=dev))
    amp_ok = True
else:
    m = Blocks_DSE(64, 128, BottleNeck, 4, 3, 'relu')
    yo = m(torch.randn(1, 64, 64, 64))
print(f'[3] AMP 半精度前向 OK: {tuple(yo.shape)}' if amp_ok else f'[3] CPU 前向 OK: {tuple(yo.shape)}')

print('\n全部通过 ✓  可以把 DSE-RTDETR.yaml 接入 train.py 开始训练')
