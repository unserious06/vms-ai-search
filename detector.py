# YOLO11 large model and BOTSORT for object detection and tracking

from ultralytics import YOLO
from PIL import Image

model = YOLO("yolo11l.pt")

def detect_objects(image_path):
    results = model(image_path)
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        coords = box.xyxy[0].tolist()
        detections.append({
            "label": label,
            "confidence": round(confidence, 2),
            "box": coords
        })
    return detections

def detect_and_crop(image_path, target_label="person"):
    image = Image.open(image_path)
    results = model(image_path)
    crops = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        if label == target_label:
            x1, y1, x2, y2 = [int(c) for c in box.xyxy[0].tolist()]
            crop = image.crop((x1, y1, x2, y2))
            crops.append(crop)
    return crops

def track_frame(frame_rgb, tracker="botsort.yaml"):

   # yOLO + Botsort tracker on a single RGB frame
   # Returns list of tracked detections with track IDs

    results = model.track(frame_rgb, tracker=tracker, persist=True, verbose=False)
    tracked = []

    if results[0].boxes.id is None: #if no tracks detected in this frame
        return tracked

    for box, track_id in zip(results[0].boxes, results[0].boxes.id):
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        coords = [int(c) for c in box.xyxy[0].tolist()]
        tracked.append({
            "track_id": int(track_id),
            "label": label,
            "confidence": round(confidence, 2),
            "box": coords  #[x1, y1, x2, y2]
        })

    return tracked