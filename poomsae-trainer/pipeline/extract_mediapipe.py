# Run MediaPipe Pose Landmarker (video mode) and save every detected person's landmarks.
# Usage: python extract_mediapipe.py <video> <out.npz> [step] [max_people] [parts]
#   step: analyse every step-th frame. A 60 fps video at step 2 is analysed at 30 fps, which halves
#         the time. My Brown ECTC clips were 30 fps and still judged fine.
#   parts: split the video into this many pieces and run them at the same time, one process each, on
#          different CPU cores (MediaPipe's GPU mode does not run on Windows). The tracker starts fresh
#          at each piece, which the clean-up (clean.py) already copes with.
# The file stores fps as the rate the poses were found at (video fps / step), and video_fps as the
# video's own rate, so the replay can find the right video frame and line up the sound.
import sys
from multiprocessing import Pool
import cv2
import numpy as np


def extract(video, step=1, max_people=1, start=0, end=None):
    """Body points for frames start..end (every step-th frame). Returns (frames, people, world)."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/pose_landmarker_heavy.task"),
        running_mode=vision.RunningMode.VIDEO, num_poses=max_people)
    landmarker = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if end is None else end
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, people, world = [], [], []
    for i in range(start, end):
        if (i - start) % step:
            if not cap.grab():            # skip this frame without decoding it into an image
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
        arr = np.full((max_people, 33, 3), np.nan)  # x pixel, y pixel, visibility
        for p, lms in enumerate(res.pose_landmarks):
            arr[p] = [[l.x * w, l.y * h, l.visibility] for l in lms]
        # MediaPipe's 3D guess of the same points, in metres around the hips (z is depth)
        arr3d = np.full((max_people, 33, 3), np.nan)
        for p, lms in enumerate(res.pose_world_landmarks):
            arr3d[p] = [[l.x, l.y, l.z] for l in lms]
        frames.append(i)
        people.append(arr)
        world.append(arr3d)
    landmarker.close()   # close it here, otherwise newer mediapipe versions print an error on exit
    return frames, people, world


def pieces(n_frames, step, parts):
    """Split frames 0..n_frames into parts pieces that each start on a frame the step would analyse."""
    size = -(-n_frames // parts)
    size = -(-size // step) * step                    # round up to a whole number of steps
    return [(a, min(a + size, n_frames)) for a in range(0, n_frames, size)]


def extract_video(video, out, step=1, max_people=1, parts=1):
    from prep_video import check_video
    fps, w, h, n_frames = check_video(video)   # prints fps, size and length, and warns below 30 fps or above 1080p
    jobs = [(video, step, max_people, a, b) for a, b in pieces(n_frames, step, parts)]
    if len(jobs) > 1:
        with Pool(len(jobs)) as pool:
            results = pool.starmap(extract, jobs)
    else:
        results = [extract(*jobs[0])]
    frames = [f for r in results for f in r[0]]
    people = [p for r in results for p in r[1]]
    world = [p for r in results for p in r[2]]
    np.savez(out, frames=np.array(frames), times=np.array(frames) / fps, people=np.array(people),
             world=np.array(world), fps=fps / step, video_fps=fps)
    print(f"{video}: {len(frames)} frames -> {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    extract_video(args[0], args[1], *(int(a) for a in args[2:5]))
