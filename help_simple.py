import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision



def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))



base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=1)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS


finger_angle_points = ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))
open_angle = 150   
fold_angle = 120   
time_limit = 3.0   


pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

step = 0         
open_time = 0    
alert_time = 0   

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    
    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    h, w = frame.shape[:2]
    now = time.time()
    pose = "NONE"

    for hand in result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]

        
        open_count = 0
        fold_count = 0
        for i1, i2, i3 in finger_angle_points:
            angle = calculate_angle(hand[i1], hand[i2], hand[i3])
            if angle >= open_angle:
                open_count += 1
            elif angle <= fold_angle:
                fold_count += 1

        
        thumb = np.linalg.norm(np.array(points[4]) - np.array(points[17]))
        palm = np.linalg.norm(np.array(points[5]) - np.array(points[17]))
        thumb_in = thumb < palm

        
        if open_count == 4 and not thumb_in:
            pose = "OPEN"
        elif open_count == 4 and thumb_in:
            pose = "TUCK"
        elif fold_count == 4:
            pose = "FIST"

        
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (255, 0, 0), -1)

    if now - open_time > time_limit:
        step = 0

    if pose == "OPEN":
        step = 1
        open_time = now
    elif pose == "TUCK" and step == 1:
        step = 2
    elif pose == "FIST":
        if step == 2:
            alert_time = now
            cv2.imwrite("help.jpg", frame)
            print("구조 신호 감지!")
        step = 0


    cv2.putText(frame, f"{pose}  step {step}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if now - alert_time < 5:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)
        cv2.putText(frame, "HELP SIGNAL DETECTED", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Help Signal", frame)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
