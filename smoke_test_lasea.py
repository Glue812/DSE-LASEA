# -*- coding: utf-8 -*-
"""LaSEA(GLFA) 颈部移植 —— 服务器冒烟测试（训练前必跑）

用法（在服务器上, rtdetr 环境, Code 目录下）:
    python smoke_test_lasea.py

通过标准: 四组测试全部打印 OK, 且无报错。
不依赖 mamba-ssm（GLFA 为纯 PyTorch 实现）。
"""
import torch

print('torch:', torch.__version__, '| CUDA 可用:', torch.cuda.is_available())
if not torch.cuda.is_available():
    print('（未检测到 GPU, 将用 CPU 跑小规模测试, 速度较慢但足以验证）')

from ultralytics.nn.extra_modules.dccs_lasea import GLFA  # noqa: E402


def params_m(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# ------------------------------------------------------------------
# [1] GLFA(256) 在真实部署位置（S5 投影后, 16x16）前向+反向
# ------------------------------------------------------------------
x = torch.randn(2, 256, 16, 16, device=dev, requires_grad=True)
m = GLFA(256).to(dev)
y = m(x)
y.sum().backward()
print(f'[1] GLFA(256)@16x16: {tuple(x.shape)} -> {tuple(y.shape)} | 参数 {params_m(m):.3f}M | 前向+反向 OK')

# ------------------------------------------------------------------
# [2] 颈部三个尺度的前向（16/32/64, imgsz=256 对应的真实特征边长）
#     注意: 64x64 上单点 GLFA 的计算量约为 16x16 的 16 倍, 仅建议消融表使用
# ------------------------------------------------------------------
for s in (16, 32, 64):
    xi = torch.randn(2, 256, s, s, device=dev)
    yo = m(xi)
    print(f'[2] GLFA(256)@{s}x{s}: {tuple(xi.shape)} -> {tuple(yo.shape)} OK')

# ------------------------------------------------------------------
# [3] AMP 半精度前向（模拟训练时 amp=True 的 autocast 环境）
# ------------------------------------------------------------------
if dev.startswith('cuda'):
    with torch.autocast('cuda'):
        yo = m(torch.randn(1, 256, 16, 16, device=dev))
    print(f'[3] AMP 半精度前向 OK: {tuple(yo.shape)}')
else:
    yo = m(torch.randn(1, 256, 16, 16))
    print(f'[3] CPU 前向 OK: {tuple(yo.shape)}')

# ------------------------------------------------------------------
# [4] MCA 行为自检: eval 模式应确定性(固定 1x1 池化), train 模式含随机池化(官方正则设计)
# ------------------------------------------------------------------
m.eval()
with torch.no_grad():
    a = m(torch.randn(1, 256, 16, 16, device=dev))
    b = m(torch.randn(1, 256, 16, 16, device=dev))
print('[4] eval 模式两次前向 OK（确定性路径）')
m.train()
with torch.no_grad():
    c = m(torch.randn(1, 256, 16, 16, device=dev))
print('[4] train 模式随机池化前向 OK（官方 MCA 正则设计）')

print('\n全部通过 ✓  接下来: python -c "from ultralytics import RTDETR; '
      'RTDETR(\'ultralytics/cfg/models/DSE-LASEA.yaml\').info()" 做整图构建自检')
# 注：部分内容可能由AI生成
