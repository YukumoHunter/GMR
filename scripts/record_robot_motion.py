"""Render a saved robot motion to a video file without opening a window.

Unlike `vis_robot_motion.py` / the `--record_video` flag of the retargeting
scripts, this never creates a GLFW window, so it works over SSH and on machines
with no DISPLAY. It needs a working offscreen OpenGL backend; MUJOCO_GL is set
to "egl" below unless the caller already picked one.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco as mj
import numpy as np
from tqdm import tqdm

from general_motion_retargeting import load_robot_motion
from general_motion_retargeting.params import (
    ROBOT_BASE_DICT,
    ROBOT_XML_DICT,
    VIEWER_CAM_DISTANCE_DICT,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="unitree_g1")
    parser.add_argument("--robot_motion_path", type=str, required=True)
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--video_width", type=int, default=640)
    parser.add_argument("--video_height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=None, help="Defaults to the motion fps.")
    parser.add_argument("--azimuth", type=float, default=90.0)
    parser.add_argument("--elevation", type=float, default=-10.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(args.robot_motion_path):
        raise FileNotFoundError(f"Motion file {args.robot_motion_path} not found")

    (
        _,
        motion_fps,
        root_pos,
        root_rot,
        dof_pos,
        _,
        _,
    ) = load_robot_motion(args.robot_motion_path)

    end = len(root_pos) if args.end is None else min(args.end, len(root_pos))
    frames = range(args.start, end)

    model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT[args.robot]))
    data = mj.MjData(model)
    base_body_id = model.body(ROBOT_BASE_DICT[args.robot]).id

    cam = mj.MjvCamera()
    cam.distance = VIEWER_CAM_DISTANCE_DICT[args.robot]
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation

    renderer = mj.Renderer(model, height=args.video_height, width=args.video_width)

    video_dir = os.path.dirname(args.video_path)
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)

    fps = args.fps if args.fps is not None else motion_fps
    writer = imageio.get_writer(args.video_path, fps=fps)
    print(f"Recording {len(frames)} frames at {fps} fps to {args.video_path}")

    for i in tqdm(frames, desc="Rendering"):
        data.qpos[:3] = root_pos[i]
        data.qpos[3:7] = root_rot[i]
        data.qpos[7:] = dof_pos[i]
        mj.mj_forward(model, data)

        # follow the robot base, same as RobotMotionViewer's follow camera
        cam.lookat = data.xpos[base_body_id]
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())

    writer.close()
    print(f"Video saved to {args.video_path}")
