import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('/Users/admin/Desktop/Liu/Code/CARL-RTDETR.pt') # select your model.pt path
    model.predict(source='/Users/admin/Desktop/Liu/Code/datasets/images/test',
                  project='runs/detect',
                  name='CARL-RTDETR',
                  save=True,
                  conf=0.25,
                  imgsz=256,
                  iou=0.7,
                  device='cuda:0'
                  )
