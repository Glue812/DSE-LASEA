import warnings
warnings.filterwarnings('ignore')
import argparse, yaml, copy
from ultralytics.models.rtdetr.compress import RTDETRCompressor, RTDETRFinetune

def compress(param_dict):
    with open(param_dict['sl_hyp'], errors='ignore') as f:
        sl_hyp = yaml.safe_load(f)
    param_dict.update(sl_hyp)
    param_dict['name'] = f'{param_dict["name"]}-prune'
    param_dict['patience'] = 0
    compressor = RTDETRCompressor(overrides=param_dict)
    prune_model_path = compressor.compress()
    return prune_model_path

def finetune(param_dict, prune_model_path):
    param_dict['model'] = prune_model_path
    param_dict['name'] = f'{param_dict["name"]}-finetune'
    trainer = RTDETRFinetune(overrides=param_dict)
    trainer.train()

if __name__ == '__main__':
    param_dict = {
        # origin
        'model': './runs/train/rtdetr-r50/weights/best.pt',
        'data':'./datasets/data.yaml',
        'imgsz': 256,
        'epochs': 400,
        'batch': 24,
        'workers': 8,
        'cache': True,
        'device': '0',
        'project':'。/runs/prune',
        # 'resume': True,
        'name':'rtdetr-r50',
        
        # prune
        'prune_method':'lamp',
        'global_pruning': True, # 全局剪枝参数
        'speed_up': 1.3, # 剪枝前计算量/剪枝后计算量
        'reg': 0.0005,
        'sl_epochs': 500,
        'sl_hyp': './ultralytics/cfg/hyp.scratch.sl.yaml',
        'sl_model': None,
        'iterative_steps': 5
    }
    
    prune_model_path = compress(copy.deepcopy(param_dict))
    finetune(copy.deepcopy(param_dict), prune_model_path)