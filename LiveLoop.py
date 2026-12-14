"""
LiveLoop.py :

Polls a live frame from every XProtect camera, runs YOLO detection and
tracking on it, and sends an Analytics Event to XProtect when a target
object is detected.

The alert appears in the Smart Client Alarm Manager once a matching Alarm
Definition exists in Management Client (see the setup notes at the bottom
of this file).

Usage:
    python LiveLoop.py

Environment variables (in .env):
    XPROTECT_URL              e.g. http://192.168.163.128:8081
    XPROTECT_USERNAME         your XProtect basic/windows user
    XPROTECT_PASSWORD         password
    XPROTECT_ANALYTICS_PORT   default 9090
    POLL_INTERVAL_SECONDS     pause between two frames of a camera (default 2)
    DETECTION_COOLDOWN        min seconds between alerts for a camera (default 10)
    MIN_CONFIDENCE            YOLO confidence threshold (default 0.5)
    TARGET_LABELS             comma-separated labels to alert on
                              (default: person,car,truck,cell phone,bottle)
    EMBED_DETECTIONS          "true" to also index alerted detections in FAISS
                              (default false)
"""

import os
import time
import threading
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
from PIL import Image

from xprotect_client import XProtectClient
from detector import track_frame

# Optional FAISS indexing — only imported if EMBED_DETECTIONS=true
EMBED_DETECTIONS = os.getenv("EMBED_DETECTIONS", "false").lower() == "true"
if EMBED_DETECTIONS:
    from embedder import get_embedding
    from appearance import get_dominant_colors, describe_crop
    from vector_store import VectorStore
    import io, base64

load_dotenv()

POLL_INTERVAL    = float(os.getenv("POLL_INTERVAL_SECONDS", 2))
COOLDOWN         = float(os.getenv("DETECTION_COOLDOWN", 10))
MIN_CONFIDENCE   = float(os.getenv("MIN_CONFIDENCE", 0.5))
TARGET_LABELS    = set(
    l.strip() for l in os.getenv("TARGET_LABELS", "person,car,truck,cell phone,bottle").split(",")
)

client = XProtectClient()

# Recording server GUID, resolved once in main() and reused for every
# analytics event's FQID source (see xprotect_client.send_analytics_event).
_server_id = None

if EMBED_DETECTIONS:
    store = VectorStore()
    store.load()

# Per-camera cooldown tracker  {camera_id: last_alert_unix_time}
_last_alert: dict[str, float] = {}
_cooldown_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Core per-frame logic
# ---------------------------------------------------------------------------

def process_frame(camera: dict, frame_pil: Image.Image, camera_ip: str):
    """
    Run YOLO on a single PIL frame.
    If target objects are detected, fire an analytics event.
    Optionally embed and index detections in FAISS.
    """
    camera_id   = camera["id"]
    camera_name = camera["name"]

    frame_rgb = np.array(frame_pil.convert("RGB"))
    tracked   = track_frame(frame_rgb)

    if not tracked:
        return

    # Filter to target labels above confidence threshold
    relevant = [
        d for d in tracked
        if d["label"] in TARGET_LABELS and d["confidence"] >= MIN_CONFIDENCE
    ]

    if not relevant:
        return

    now = time.time()
    with _cooldown_lock:
        last = _last_alert.get(camera_id, 0)
        if now - last < COOLDOWN:
            return                          # still in cooldown, skip alert
        _last_alert[camera_id] = now

    # Build a human-readable description for the alarm
    summary_parts = []
    for d in relevant:
        summary_parts.append(f"{d['label']} (conf {d['confidence']:.0%}, track #{d['track_id']})")
    description = f"[{camera_name}] Detected: {', '.join(summary_parts)}"

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] ALERT — {description}")

    # Fire analytics event → Smart Client alarm.
    # camera_id + _server_id give a precise FQID source (resolves
    # "Warning: Device not known" seen with IP-only matching); camera_ip
    # is still passed as a fallback in case server_id lookup ever fails.
    client.send_analytics_event(
        event_name  = "AI Detection",   # must match your Alarm Definition in Management Client
        camera_ip   = camera_ip,
        detections  = relevant,
        description = description,
        camera_id   = camera_id,
        server_id   = _server_id,
    )

    # Optional: embed and index into FAISS for later search
    if EMBED_DETECTIONS:
        timestamp = datetime.now()
        for obj in relevant:
            try:
                x1, y1, x2, y2 = obj["box"]
                crop = frame_pil.crop((x1, y1, x2, y2))
                if crop.width < 20 or crop.height < 20:
                    continue

                buffer   = io.BytesIO()
                crop.save(buffer, format="JPEG", quality=70)
                crop_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

                embedding    = get_embedding(crop)
                dom_colors   = get_dominant_colors(crop)
                appearance   = describe_crop(crop, obj["label"])

                store.add(
                    embedding            = embedding,
                    camera_id            = camera_id,
                    timestamp            = timestamp,
                    track_id             = obj["track_id"],
                    label                = obj["label"],
                    bbox                 = obj["box"],
                    dominant_colors      = dom_colors,
                    appearance_description = appearance,
                    crop_b64             = crop_b64,
                )
            except Exception as e:
                print(f"  [embed] error for track #{obj['track_id']}: {e}")

        store.save()


# ---------------------------------------------------------------------------
# Per-camera polling thread
# ---------------------------------------------------------------------------

def camera_loop(camera: dict):
    """
    Dedicated thread for one camera. Grabs a live snapshot every
    POLL_INTERVAL seconds and passes it to process_frame().
    """
    camera_id   = camera["id"]
    camera_name = camera["name"]

    # Derive camera IP from XProtect metadata if available,
    # otherwise fall back to the server IP (alerts will still fire,
    # but bounding box overlay in Smart Client requires the real camera IP).
    camera_ip = camera.get("address") or \
        client.base_url.replace("http://", "").replace("https://", "").split(":")[0]

    print(f"[loop] Starting camera: {camera_name} ({camera_id})")

    while True:
        try:
            frame = client.get_snapshot(camera_id)
            if frame is not None:
                process_frame(camera, frame, camera_ip)
        except Exception as e:
            print(f"[loop] Error on {camera_name}: {e}")

        time.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    global _server_id

    print("=== XProtect Live AI Detection Loop ===")
    print(f"  Poll interval : {POLL_INTERVAL}s")
    print(f"  Alert cooldown: {COOLDOWN}s")
    print(f"  Min confidence: {MIN_CONFIDENCE:.0%}")
    print(f"  Target labels : {', '.join(sorted(TARGET_LABELS))}")
    print(f"  FAISS indexing: {'ON' if EMBED_DETECTIONS else 'OFF'}")
    print()

    # Authenticate once upfront
    client.authenticate()

    # Resolve the recording server GUID once — reused by every analytics
    # event to build a precise FQID source (see process_frame()).
    _server_id = client.get_recording_server_id()
    print(f"Recording server id: {_server_id}")

    cameras = client.get_cameras()
    if not cameras:
        print("ERROR: No cameras returned from XProtect. Check URL, credentials, and API Gateway.")
        return

    print(f"Found {len(cameras)} camera(s):")
    for cam in cameras:
        print(f"  • {cam['name']}  ({cam['id']})")
    print()

    # Spin up one thread per camera
    threads = []
    for cam in cameras:
        t = threading.Thread(target=camera_loop, args=(cam,), daemon=True)
        t.start()
        threads.append(t)

    # Keep main thread alive
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[live_loop] Stopped by user.")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# XProtect Management Client setup (do this once before running)
# ---------------------------------------------------------------------------
#
# 1. ENABLE ANALYTICS EVENTS
#    Management Client → Tools → Options → Analytics Events tab
#    ✓ Enabled
#    ✓ Allow from: All network addresses  (or add your host PC IP)
#    Port: 9090  (default)
#
# 2. CREATE AN ANALYTICS EVENT
#    Management Client → Rules and Events → Analytics Events
#    Right-click → Add New
#    Name: "AI Detection"    ← must match event_name in send_analytics_event()
#
# 3. CREATE AN ALARM DEFINITION
#    Management Client → Alarms → Alarm Definitions
#    Right-click → Add New
#    Name: anything (e.g. "AI Person/Object Alert")
#    Triggering event: Analytics Events → "AI Detection"
#    Sources: select your camera(s)
#    Save.
#
# 4. VIEW ALARMS IN SMART CLIENT
#    Smart Client → Alarm Manager tab
#    Alarms will appear here with timestamp, camera thumbnail, and bounding boxes.