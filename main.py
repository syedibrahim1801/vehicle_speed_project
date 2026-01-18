import cv2
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ====================
# CONFIG
# ====================
VIDEO_PATH = "data/road.mp4"
MODEL_PATH = "models/yolov8n.pt"
SPEED_LIMIT = 60  # km/h
CALIBRATION_METERS = 25  # real road approx mapping

# ====================
# CREATE OUTPUT FOLDERS
# ====================
os.makedirs("output", exist_ok=True)
os.makedirs("output/plates", exist_ok=True)

# ====================
# OCR SETUP
# ====================
ocr = PaddleOCR(use_angle_cls=True, lang='en')

# ====================
# TRACK DATA
# ====================
track_positions = {}     # id → (x,y,timestamp)
overspeed_list = []      # store overspeed car info

# ====================
# HELPER FUNCTIONS
# ====================
def pixel_to_kmh(pixel_distance, frame_width, meters, dt):
    dist_m = (pixel_distance / frame_width) * meters
    speed_mps = dist_m / dt
    return speed_mps * 3.6  # m/s → km/h

def read_plate(crop):
    result = ocr.ocr(crop)
    if result and result[0]:
        return result[0][0][1][0]
    return "UNKNOWN"

# ====================
# MODEL LOAD
# ====================
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

# ====================
# PROCESSING LOOP
# ====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    results = model(frame)

    for det in results[0].boxes:
        cls = int(det.cls[0])
        if cls not in [2, 7]:  # 2=car, 7=truck
            continue

        x1, y1, x2, y2 = map(int, det.xyxy[0])
        track_id = int(det.id[0]) if det.id is not None else None
        if track_id is None:
            continue

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        timestamp = time.time()

        if track_id not in track_positions:
            track_positions[track_id] = (cx, cy, timestamp)
            continue

        px, py, pt = track_positions[track_id]
        distance_pixels = np.sqrt((cx - px)**2 + (cy - py)**2)
        dt = timestamp - pt
        if dt <= 0:
            continue

        speed = pixel_to_kmh(distance_pixels, w, CALIBRATION_METERS, dt)

        cv2.putText(frame, f"{speed:.1f} km/h", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # overspeed logic
        if speed > SPEED_LIMIT:
            crop = frame[y1:y2, x1:x2]
            plate = read_plate(crop)

            filename = f"output/plates/{plate}_{int(timestamp)}.jpg"
            cv2.imwrite(filename, crop)

            overspeed_list.append({
                "plate": plate,
                "speed": round(speed, 2),
                "timestamp": timestamp
            })

            cv2.putText(frame, "OVERSPEED!", (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        track_positions[track_id] = (cx, cy, timestamp)

    cv2.imshow("Road Speed Detection", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ====================
# DATAFRAME SAVE + TIME CONVERSION
# ====================
df = pd.DataFrame(overspeed_list)

if not df.empty:
    df["time"] = df["timestamp"].apply(lambda x: datetime.fromtimestamp(x))
    df.to_csv("output/overspeed.csv", index=False)

    print("\n=== OVERSPEED VEHICLES ===")
    print(df)
else:
    print("\nNo overspeed vehicles detected.")
