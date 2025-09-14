# Training notebook link: https://colab.research.google.com/drive/1Muzj1vpP_RSAX4s13WCnWAAhq3hECTeP#scrollTo=8oqdirKuC3f9

from ultralytics import YOLO
import torch

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO('yolov8m.pt').to(device)

model.train(
    data="/kaggle/working/license-plate-2/data.yaml",
    epochs=90,
    imgsz=640,
    batch=-1,
    device=0,
    workers=2,
    optimizer='SGD',
    lr0=0.0025,
    momentum=0.937,
    cos_lr=True,
    patience=10,
    cache=True,
    deterministic=False,
    mosaic=0.2,
    scale=0.4,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    translate=0.05,
    mixup=0.0
)
