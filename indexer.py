import cv2
from embedder import get_embedding
from vector_store import VectorStore
from detector import track_frame
from appearance import get_dominant_colors, describe_crop
from datetime import datetime, timedelta
from PIL import Image
import numpy as np
import base64
import io

store = VectorStore()
store.load()


def index_video_with_tracking(video_path, camera_id, frame_interval_seconds=1):
    """
    Reads a video file, runs YOLO + BoT-SORT tracker on each sampled frame,
    crops each tracked object, extracts appearance info and CLIP embedding,
    then stores everything in FAISS with full metadata.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: could not open video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_seconds = total_frames / fps
    frame_step = int(fps * frame_interval_seconds)

    print(f"Video: {video_path}")
    print(f"FPS: {fps:.1f} | Duration: {duration_seconds:.1f}s | Sampling every {frame_interval_seconds}s")

    # base timestamp for the video (can be adjusted as needed)
    base_time = datetime(2024, 1, 15, 9, 0, 0)

    frame_number = 0
    indexed_count = 0
    skipped_confidence = 0
    skipped_size = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % frame_step == 0:
            # convert BGR (OpenCV default) to RGB (PIL/CLIP expects)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)

            # calculate timestamp for this frame
            seconds_into_video = frame_number / fps
            timestamp = base_time + timedelta(seconds=seconds_into_video)

            # run YOLO + BoT-SORT tracker on this frame
            tracked_objects = track_frame(frame_rgb)

            if not tracked_objects:
                frame_number += 1
                continue

            for obj in tracked_objects:
                # skip low confidence detections — noisy crops hurt search quality
                if obj["confidence"] < 0.5:
                    skipped_confidence += 1
                    continue

                x1, y1, x2, y2 = obj["box"]

                # crop the detected object from the frame
                crop = pil_frame.crop((x1, y1, x2, y2))

                # skip crops too small to be meaningful
                if crop.width < 20 or crop.height < 20:
                    skipped_size += 1
                    continue

                # convert crop to base64 string
                buffer = io.BytesIO()
                crop.save(buffer, format="JPEG", quality=70)
                crop_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

                # generate CLIP embedding for the crop
                embedding = get_embedding(crop)

                # extract appearance info
                dominant_colors = get_dominant_colors(crop)
                appearance_desc = describe_crop(crop, obj["label"])

                # store everything in FAISS
                store.add(
                    embedding=embedding,
                    camera_id=camera_id,
                    timestamp=timestamp,
                    track_id=obj["track_id"],
                    label=obj["label"],
                    bbox=obj["box"],
                    dominant_colors=dominant_colors,
                    appearance_description=appearance_desc,
                    crop_b64=crop_b64
                )

                print(
                    f"Frame {frame_number} | {timestamp} | "
                    f"track #{obj['track_id']} | {obj['label']} | "
                    f"{appearance_desc} | colors: {dominant_colors}"
                )
                indexed_count += 1

        frame_number += 1

    cap.release()
    store.save()

    print(f"\n--- Indexing complete ---")
    print(f"Indexed:           {indexed_count} objects")
    print(f"Skipped (conf):    {skipped_confidence} detections below 0.4 confidence")
    print(f"Skipped (size):    {skipped_size} crops too small")
    print(f"Total in index:    {store.index.ntotal} entries")


if __name__ == "__main__":
    index_video_with_tracking("VideoTest4.mp4", camera_id="cam1", frame_interval_seconds=5)