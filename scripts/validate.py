from ultralytics import YOLO
import torch

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO('models/best.pt', task='detect').to(device)

model.val(
    data="/home/cagan/license-plate-recognition/dataset/data.yaml",
    imgsz=640,
    iou=0.6,
    conf=0.25,
    workers=4,
    save_json=True
)