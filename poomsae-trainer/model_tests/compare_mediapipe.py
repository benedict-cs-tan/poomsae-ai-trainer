# Same strip as compare_frames.py, but with MediaPipe Pose Landmarker.
# Usage: python compare_mediapipe.py <video> <model.task> <start> <end> <out.jpg> [step]
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from ultralytics import YOLO

video, model_path, start, end, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
step = int(sys.argv[6]) if len(sys.argv) > 6 else 1

opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path),
                                    running_mode=vision.RunningMode.VIDEO, num_poses=1)
landmarker = vision.PoseLandmarker.create_from_options(opts)
yolo = YOLO("models/yolo11m-pose.pt")  # only used to crop around the athlete the same way as before

# MediaPipe landmark ids: shoulders 11/12, elbows 13/14, wrists 15/16, hips 23/24, knees 25/26, ankles 27/28
SK = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24), (23, 24),
      (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
warmup = start - int(fps)  # feed 1 second before the kick so tracking settles
cap.set(cv2.CAP_PROP_POS_FRAMES, warmup)

tiles = []
for fi in range(warmup, end):
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(fi * 1000 / fps))
    if fi < start or (fi - start) % step != 0:
        continue

    h, w = frame.shape[:2]
    if result.pose_landmarks:
        p = np.array([[l.x * w, l.y * h] for l in result.pose_landmarks[0]]).astype(int)
        for a, b in SK:
            cv2.line(frame, tuple(p[a]), tuple(p[b]), (255, 120, 0), 3)
        for j in (27, 28):
            cv2.circle(frame, tuple(p[j]), 9, (0, 0, 255), -1)
    cv2.putText(frame, str(fi), (10, 40), 0, 1.2, (0, 0, 255), 3)

    boxes = yolo(frame, verbose=False)[0].boxes.xyxy.numpy()
    k = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    x0, y0, x1, y1 = boxes[k].astype(int)
    pad = 150
    crop = frame[max(0, y0 - pad):y1 + 40, max(0, x0 - pad):x1 + pad]
    tiles.append(cv2.resize(crop, (260, int(260 * crop.shape[0] / crop.shape[1]))))

hmax = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, 0) for t in tiles]
cv2.imwrite(out, np.hstack(tiles))
print("saved", out)
