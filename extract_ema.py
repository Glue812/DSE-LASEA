import torch
c = torch.load('runs/train/DSE-RTDETR/weights/last.pt', map_location='cpu')
m = c.get('ema') or c['model']
torch.save({'model': m, 'train_args': c.get('train_args'),
            'train_metrics': c.get('train_metrics'), 'version': c.get('version')},
           'runs/train/DSE-RTDETR/weights/best_ema.pt')
print('已导出 EMA 权重 -> best_ema.pt')