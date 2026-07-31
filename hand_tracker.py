import os
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.VIDEO,
)

cap = None
for index in (0, 1):
    trial = cv2.VideoCapture(index)
    if trial.isOpened():
        for _ in range(15):
            ok, _ = trial.read()
            if ok:
                break
            time.sleep(0.1)
        if ok:
            cap = trial
            break
    trial.release()

if cap is None:
    print("ERROR: Could not get video from any camera.")
    print("Close apps like Zoom/Teams/browser tabs, then try again.")
    print("Also check: Settings > Privacy > Camera > allow apps.")
    exit()

start_time = time.time()

PIP = [6, 10, 14, 18]
TIP = [8, 12, 16, 20]


def fingers_up(hand):
    count = 0
    for tip, pip in zip(TIP, PIP):
        if hand[tip].y < hand[pip].y:
            count += 1
    return count


def gesture_name(count):
    if count == 4:
        return "OPEN HAND - HELP REQUESTED"
    if count == 0:
        return "FIST"
    return f"{count} FINGERS UP"


# ---- Step 3: sliding-window buffer (coarticulation filter) ----
# Remembers the last 20 frame-readings (~1/3 of a second).
# A gesture is only "announced" when it wins at least half of them.
BUFFER = deque(maxlen=20)
MIN_AGREE = 10


def smooth_reading():
    if len(BUFFER) < 5:
        return None
    top, votes = Counter(BUFFER).most_common(1)[0]
    if votes >= MIN_AGREE:
        return top
    return None


WINDOW_NAME = "SignBridge AI - Step 3: Noise Filter"
window_created = False

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            h, w, _ = frame.shape
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12),
                (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
            ]
            for a, b in connections:
                x1, y1 = int(hand[a].x * w), int(hand[b].x * h)
                x2, y2 = int(hand[b].x * w), int(hand[b].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for lm in hand:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

            BUFFER.append(fingers_up(hand))
            smoothed = smooth_reading()

            if smoothed is not None:
                label = gesture_name(smoothed)
                if smoothed == 4:
                    color = (0, 255, 0)
                elif smoothed == 0:
                    color = (0, 165, 255)
                else:
                    color = (255, 255, 255)
            else:
                label = "reading gesture..."
                color = (128, 128, 128)

            cv2.putText(frame, label, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        else:
            BUFFER.clear()

        if window_created:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.imshow(WINDOW_NAME, frame)
        window_created = True

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
