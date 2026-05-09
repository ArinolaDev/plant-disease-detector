from ultralytics import YOLO

# ============================================================
# TRAIN YOLOv8 ON PLANT DISEASE DATASET
# ============================================================

model = YOLO('yolov8n.pt')

results = model.train(
    data="data.yaml",
    epochs=30,
    imgsz=416,
    batch=4,
    device='cpu',
    workers=2,
    name='plant_disease',
    verbose=True
)

print("Training complete!")
print("Best model saved at: runs/detect/plant_disease/weights/best.pt")