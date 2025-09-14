from ultralytics import YOLO
import torch
import os

img = '/home/cagan/license-plate-recognition/dataset/test/images/20220711_132737_535_ATS018_1178_A_jpg.rf.44a1aa24d331603bcfe2ce5c1bb8fee8.jpg'
assert os.path.exists(img), f"Path not found: {img}"

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO('models/best.pt', task='detect').to(device)

model.predict(
    source=img,
    conf=0.25,
    iou=0.6,
    imgsz=640,
    save=True,
    stream=False
)