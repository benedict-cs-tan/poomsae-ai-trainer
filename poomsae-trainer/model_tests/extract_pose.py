# Step 1 of the pipeline: run a pose model on a video and save the athlete's keypoints.
# Usage: python extract_pose.py <video> <output.npz> [fps_to_sample]
import sys
import cv2
import numpy as np
from ultralytics import YOLO

video_path = sys.argv[1]
out_path = sys.argv[2]
target_fps = float(sys.argv[3]) if len(sys.argv) > 3 else 10

model = YOLO("models/yolo11m-pose.pt")
cap = cv2.VideoCapture(video_path)
video_fps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, round(video_fps / target_fps))

frames, times, keypoints, boxes, n_people = [], [], [], [], []
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        result = model(frame, verbose=False)[0]
        n = len(result.boxes)
        n_people.append(n)
        frames.append(i)
        times.append(i / video_fps)
        if n == 0:
            keypoints.append(np.full((17, 3), np.nan))
            boxes.append(np.full(4, np.nan))
        else:
            # assume the athlete is the biggest person in frame
            xyxy = result.boxes.xyxy.numpy()
            areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
            best = int(np.argmax(areas))
            kp = np.concatenate([result.keypoints.xy.numpy()[best],
                                 result.keypoints.conf.numpy()[best][:, None]], axis=1)
            keypoints.append(kp)
            boxes.append(xyxy[best])
    i += 1

np.savez(out_path, frames=np.array(frames), times=np.array(times),
         keypoints=np.array(keypoints), boxes=np.array(boxes),
         n_people=np.array(n_people), video_fps=video_fps)
print(f"{video_path}: saved {len(frames)} frames to {out_path}")
