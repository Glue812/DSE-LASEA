import warnings
warnings.filterwarnings('ignore')
import os
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('/home/hao/workspace/Code/ultralytics/cfg/models/DSE-LASEA.yaml')
    current_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(current_dir, "data.yaml")
    # model.load('') # loading pretrain weights
    model.train(data=yaml_path,
                cache=False,
                imgsz=256,
                epochs=20,
                batch=8,
                workers=8,
                device='0',
                project='runs/train',
                name='DSE-LASEA',
                )
