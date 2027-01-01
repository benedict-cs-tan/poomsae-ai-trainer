# Draw the skeleton a given model finds on a range of frames, cropped around the athlete.
import sys, cv2, numpy as np
from ultralytics import YOLO
video, model_path, start, end, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
step = int(sys.argv[6]) if len(sys.argv) > 6 else 1
m = YOLO(model_path)
SK = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
cap = cv2.VideoCapture(video)
tiles = []
for fi in range(start, end, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, f = cap.read()
    r = m(f, verbose=False)[0]
    xy = r.boxes.xyxy.numpy()
    k = int(np.argmax((xy[:,2]-xy[:,0]) * (xy[:,3]-xy[:,1])))
    p = r.keypoints.xy.numpy()[k].astype(int)
    for a, b in SK: cv2.line(f, tuple(p[a]), tuple(p[b]), (80,255,80), 3)
    for j in (15, 16): cv2.circle(f, tuple(p[j]), 9, (0,0,255), -1)
    cv2.putText(f, str(fi), (10,40), 0, 1.2, (0,0,255), 3)
    x0, y0, x1, y1 = xy[k].astype(int); pad = 150
    crop = f[max(0,y0-pad):y1+40, max(0,x0-pad):x1+pad]
    tiles.append(cv2.resize(crop, (260, int(260*crop.shape[0]/crop.shape[1]))))
h = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, h-t.shape[0], 0, 0, 0) for t in tiles]
cv2.imwrite(out, np.hstack(tiles))
