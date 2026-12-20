import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('C:/Users/admin/Desktop/Liu/Code/CARL-RTDETR.pt')
    model.val(
              split='val',
              imgsz=256,
              batch=4,
              save_json=True, # if you need to cal hotdata metrice
              project='runs/val',
              name='CARL-RTDETR',
              )
