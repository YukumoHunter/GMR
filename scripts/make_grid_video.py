"""Tile several robot-motion videos into one grid video.

Each input takes up one cell (2x2 by default), optionally trimmed to the first
N seconds and labelled. Inputs shorter than the requested duration hold their
last frame so the cells stay in sync.

Example:
    python scripts/make_grid_video.py --video_path videos/lafan_grid.mp4 --duration 20 \
        --input videos/t2_walk.mp4:walk --input videos/t2_run.mp4:run
"""

import argparse
import os

import imageio
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_clip(path, max_frames, skip=0):
    frames = []
    for i, frame in enumerate(iio.imiter(path)):
        if i < skip:
            continue
        if len(frames) >= max_frames:
            break
        frames.append(frame)
    if not frames:
        raise ValueError(f"No frames read from {path}")
    return frames


def label(frame, text, scale):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    size = max(14, int(img.height * 0.06 * scale))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    pad = max(4, size // 3)
    box = draw.textbbox((pad, pad), text, font=font)
    draw.rectangle([box[0] - pad // 2, box[1] - pad // 2, box[2] + pad // 2, box[3] + pad // 2],
                   fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Repeatable, 'path.mp4' or 'path.mp4:Label'.",
    )
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--duration", type=float, default=20.0, help="Seconds per cell.")
    parser.add_argument(
        "--start_time",
        type=float,
        default=0.0,
        help="Seconds to skip at the start of each input (e.g. past a T-pose intro).",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--no_labels", action="store_true", default=False)
    parser.add_argument("--label_scale", type=float, default=1.0)
    args = parser.parse_args()

    paths, labels = [], []
    for item in args.input:
        # split on the last colon so windows-style paths still work
        if ":" in item and not item.rsplit(":", 1)[1].endswith(".mp4"):
            path, name = item.rsplit(":", 1)
        else:
            path, name = item, os.path.splitext(os.path.basename(item))[0]
        paths.append(path)
        labels.append(name)

    max_frames = int(round(args.duration * args.fps))
    skip = int(round(args.start_time * args.fps))
    clips = [read_clip(p, max_frames, skip=skip) for p in paths]
    for p, c in zip(paths, clips):
        if len(c) < max_frames:
            print(f"note: {os.path.basename(p)} has {len(c)} frames < {max_frames}, holding last frame")

    h, w = clips[0][0].shape[:2]
    cols = args.cols
    rows = (len(clips) + cols - 1) // cols
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    video_dir = os.path.dirname(args.video_path)
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)

    writer = imageio.get_writer(args.video_path, fps=args.fps)
    print(f"Writing {rows}x{cols} grid, {max_frames} frames at {args.fps} fps to {args.video_path}")

    for i in range(max_frames):
        cells = []
        for clip, name in zip(clips, labels):
            frame = clip[min(i, len(clip) - 1)]
            if frame.shape[:2] != (h, w):
                frame = np.asarray(Image.fromarray(frame).resize((w, h)))
            if not args.no_labels:
                frame = label(frame, name, args.label_scale)
            cells.append(frame)
        cells += [blank] * (rows * cols - len(cells))
        grid = np.vstack([np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)])
        writer.append_data(grid)

    writer.close()
    print(f"Video saved to {args.video_path}")
