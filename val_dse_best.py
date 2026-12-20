#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对 DSE-RTDETR 的 best.pt 重新做一次干净的 val（结案测试用）。
用法（务必在仓库根目录 /home/hao/workspace/Code 下、rtdetr 环境中运行）:
    python val_dse_best.py

关键点: imgsz=256 必须与训练一致（train_args 实测 imgsz=256）。
       之前那张 0.638 的表疑似用了默认 640，本脚本显式锁定 256。
跑完后重点看输出表里 all 行的 mAP50 / mAP50-95:
    ≈0.688 / 0.370 → 结案，DSE ≥ 基线成立
    ≈0.638 / 0.342 → 把本脚本完整输出发回，查加载路径
"""
from ultralytics import RTDETR

WEIGHTS = 'runs/train/DSE-RTDETR/weights/best_ema.pt'
DATA = '/home/hao/workspace/Code/data.yaml'  # 与训练时同一个 data.yaml（/home/hao/workspace/Code/data.yaml）

model = RTDETR(WEIGHTS)
metrics = model.val(
    data=DATA,
    imgsz=256,       # ★ 与训练协议一致，勿改
    batch=8,         # 与训练一致
    device=0,
    split='val',     # 与基线口径一致；若基线验的是 test 集，改成 'test'
    project='runs/val',
    name='DSE-RTDETR-val256',
    verbose=True,
)

# 打印关键指标（不同版本属性名略有差异，做兜底）
try:
    box = metrics.box
    print('\n>>> mAP50    = %.4f' % box.map50)
    print('>>> mAP50-95 = %.4f' % box.map)
except Exception as e:
    print('metrics 提取失败（不影响上面表格）:', e)
# 注：部分内容可能由AI生成
