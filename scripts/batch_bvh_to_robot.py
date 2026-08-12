"""Retarget many BVH files in parallel.

Each worker owns its own retargeting system, so files are independent. The pool
defaults to 4 workers; raise it with --jobs if the machine is idle. Output layout matches the single-file
script: <tgt_folder>/<motion_name>.pkl, defaulting to output/<robot>/.

Examples:
    # everything in a folder
    python scripts/batch_bvh_to_robot.py --src_folder motions/lafan --robot booster_t2

    # only some categories (glob, case-insensitive)
    python scripts/batch_bvh_to_robot.py --src_folder motions/lafan --robot booster_t2 \
        --pattern "walk*" --pattern "run*"
"""

import argparse
import multiprocessing as mp
import os

# One BLAS/OpenMP thread per worker. The IK solve is small and dense, so the
# threaded backends fight each other once every core runs a worker: without
# this, 24 concurrent files run ~20x slower per file than one file alone.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
import pathlib
import pickle
import time

import numpy as np
from tqdm import tqdm


def retarget_one(job):
    """Retarget a single BVH file. Runs in a worker process."""
    bvh_file, robot, fmt, tgt_file, motion_fps = job

    # imported here so each worker sets up mujoco/mink independently
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    try:
        frames, actual_human_height = load_bvh_file(bvh_file, format=fmt)
        retargeter = GMR(
            src_human=f"bvh_{fmt}",
            tgt_robot=robot,
            actual_human_height=actual_human_height,
            verbose=False,
        )

        qpos_list = [retargeter.retarget(frame).copy() for frame in frames]
        qpos = np.array(qpos_list)

        motion_data = {
            "fps": motion_fps,
            "root_pos": qpos[:, :3],
            # saved xyzw, as the loader expects
            "root_rot": qpos[:, 3:7][:, [1, 2, 3, 0]],
            "dof_pos": qpos[:, 7:],
            "local_body_pos": None,
            "link_body_list": None,
        }
        os.makedirs(os.path.dirname(tgt_file), exist_ok=True)
        with open(tgt_file, "wb") as f:
            pickle.dump(motion_data, f)
        return (bvh_file, tgt_file, len(frames), None)
    except Exception as e:  # keep one bad file from killing the batch
        return (bvh_file, tgt_file, 0, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_folder", type=str, required=True)
    parser.add_argument("--robot", type=str, default="unitree_g1")
    parser.add_argument(
        "--tgt_folder",
        type=str,
        default=None,
        help="Defaults to output/<robot>.",
    )
    parser.add_argument("--format", choices=["lafan1", "nokov"], default="lafan1")
    parser.add_argument(
        "--pattern",
        action="append",
        default=None,
        help="Glob on the file name, repeatable. Default: all .bvh files.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Worker processes (default: 4).",
    )
    parser.add_argument("--motion_fps", type=int, default=30)
    parser.add_argument("--override", action="store_true", default=False)
    args = parser.parse_args()

    tgt_folder = args.tgt_folder or str(pathlib.Path("output") / args.robot)

    src = pathlib.Path(args.src_folder)
    files = sorted(p for p in src.rglob("*.bvh"))
    if args.pattern:
        import fnmatch

        files = [
            p
            for p in files
            if any(fnmatch.fnmatch(p.name.lower(), pat.lower()) for pat in args.pattern)
        ]

    jobs = []
    skipped = 0
    for p in files:
        tgt = str(pathlib.Path(tgt_folder) / f"{p.stem}.pkl")
        if os.path.exists(tgt) and not args.override:
            skipped += 1
            continue
        jobs.append((str(p), args.robot, args.format, tgt, args.motion_fps))

    print(f"{len(files)} file(s) matched, {skipped} already done, {len(jobs)} to retarget")
    print(f"Target: {tgt_folder}  |  workers: {min(args.jobs, max(len(jobs), 1))}")
    if not jobs:
        raise SystemExit(0)

    start = time.time()
    failures = []
    total_frames = 0
    # spawn keeps each worker's GL/mujoco state clean
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.jobs, len(jobs))) as pool:
        for bvh_file, tgt_file, n_frames, err in tqdm(
            pool.imap_unordered(retarget_one, jobs),
            total=len(jobs),
            desc="Retargeting",
        ):
            if err is None:
                total_frames += n_frames
                tqdm.write(f"  ok   {pathlib.Path(bvh_file).name} -> {tgt_file} ({n_frames} frames)")
            else:
                failures.append((bvh_file, err))
                tqdm.write(f"  FAIL {pathlib.Path(bvh_file).name}: {err}")

    elapsed = time.time() - start
    print(
        f"\nDone: {len(jobs) - len(failures)}/{len(jobs)} files, {total_frames} frames "
        f"in {elapsed:.1f}s ({total_frames / max(elapsed, 1e-6):.0f} frames/s)"
    )
    for bvh_file, err in failures:
        print(f"  FAILED {bvh_file}: {err}")
