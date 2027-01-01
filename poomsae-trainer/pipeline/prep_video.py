# Check a video before pose extraction, and make a 1080p copy if it is bigger.
# Usage: python pipeline/prep_video.py <video> [out.mp4]
import subprocess
import sys
import cv2
import imageio_ffmpeg   # comes with its own copy of ffmpeg

MIN_FPS = 29                       # phones record 29.97 fps, which is fine. 30 fps keeps phone videos small
MAX_SHORT, MAX_LONG = 1080, 1920   # 1080p, in portrait or landscape


def video_warnings(fps, width, height, frames):
    """Problems with a video, worked out from its numbers. An empty list means it is fine."""
    if frames == 0 or fps == 0:
        return ["no frames: the file is empty or not a video"]
    warnings = []
    if fps < MIN_FPS:
        warnings.append(f"{fps:.0f} fps is below 30: fast kicks may blur or be missed. Film at 30 fps or more.")
    if min(width, height) > MAX_SHORT or max(width, height) > MAX_LONG:
        warnings.append(f"{width}x{height} is bigger than 1080p: make a 1080p copy with prep_video.py first")
    return warnings


def target_size(width, height):
    """Size of the 1080p copy. Videos that are already small enough keep their size."""
    scale = min(1, MAX_SHORT / min(width, height), MAX_LONG / max(width, height))
    # video files need even widths and heights
    return int(width * scale) // 2 * 2, int(height * scale) // 2 * 2


def check_video(path):
    """Print the video's frame rate, size and length, plus any warnings. Stops if it has no frames."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    warnings = video_warnings(fps, w, h, frames)
    if frames == 0 or fps == 0:
        sys.exit(f"{path}: {warnings[0]}")
    print(f"{path}: {fps:.2f} fps, {w}x{h}, {frames / fps:.1f} s, {'OK' if not warnings else 'WARNING'}")
    for warning in warnings:
        print("  -", warning)
    return fps, w, h, frames


def downscale(path, out):
    """Write a 1080p copy of the video with its sound, keeping every frame. The original is not changed."""
    fps, w, h, frames = check_video(path)
    new_w, new_h = target_size(w, h)
    # ffmpeg instead of OpenCV, because OpenCV drops the sound
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path,
           "-map", "0:v:0", "-map", "0:a?",                  # the video, and the sound if there is any
           "-vf", f"scale={new_w}:{new_h}:flags=area",
           "-fps_mode", "passthrough",                       # same frames, so timestamps match the original
           "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", out]
    print(f"  making {new_w}x{new_h} copy...")
    subprocess.run(cmd, check=True)
    check_video(out)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        downscale(sys.argv[1], sys.argv[2])
    else:
        check_video(sys.argv[1])
