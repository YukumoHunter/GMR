import argparse
import os
import multiprocessing as mp
import numpy as np
import pickle

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_):
        return iterable

try:
    from rich import print
except ImportError:
    pass


def process_file(bvh_file_path, tgt_file_path, robot, bvh_format, target_fps):
    try:
        import torch

        from general_motion_retargeting.utils.lafan1 import load_bvh_file
        from general_motion_retargeting.kinematics_model import KinematicsModel
        from general_motion_retargeting import GeneralMotionRetargeting as GMR

        # Load LAFAN1 trajectory
        lafan1_data_frames, actual_human_height = load_bvh_file(bvh_file_path, format=bvh_format)
        src_fps = target_fps
    except Exception as e:
        return False, bvh_file_path, f"Error preparing {bvh_file_path}: {e}"

    # Initialize the retargeting system
    retarget = GMR(
        src_human=f"bvh_{bvh_format}",
        tgt_robot=robot,
        actual_human_height=actual_human_height,
        verbose=False,
    )

    # retarget to get all qpos
    qpos_list = []
    for curr_frame in range(len(lafan1_data_frames)):
        smplx_data = lafan1_data_frames[curr_frame]

        # Retarget till convergence
        qpos = retarget.retarget(smplx_data)

        qpos_list.append(qpos.copy())

    qpos_list = np.array(qpos_list)

    # Initialize the forward kinematics
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    kinematics_model = KinematicsModel(retarget.xml_file, device=device)

    root_pos = qpos_list[:, :3]
    root_rot = qpos_list[:, 3:7]
    root_rot[:, [0, 1, 2, 3]] = root_rot[:, [1, 2, 3, 0]]
    dof_pos = qpos_list[:, 7:]
    num_frames = root_pos.shape[0]

    # obtain local body pos
    identity_root_pos = torch.zeros((num_frames, 3), device=device)
    identity_root_rot = torch.zeros((num_frames, 4), device=device)
    identity_root_rot[:, -1] = 1.0
    local_body_pos, _ = kinematics_model.forward_kinematics(
        identity_root_pos,
        identity_root_rot,
        torch.from_numpy(dof_pos).to(device=device, dtype=torch.float)
    )
    body_names = kinematics_model.body_names

    HEIGHT_ADJUST = False
    PERFRAME_ADJUST = False
    if HEIGHT_ADJUST:
        body_pos, _ = kinematics_model.forward_kinematics(
            torch.from_numpy(root_pos).to(device=device, dtype=torch.float),
            torch.from_numpy(root_rot).to(device=device, dtype=torch.float),
            torch.from_numpy(dof_pos).to(device=device, dtype=torch.float)
        )
        ground_offset = 0.00
        if not PERFRAME_ADJUST:
            lowest_height = torch.min(body_pos[..., 2]).item()
            root_pos[:, 2] = root_pos[:, 2] - lowest_height + ground_offset
        else:
            for i in range(root_pos.shape[0]):
                lowest_body_part = torch.min(body_pos[i, :, 2])
                root_pos[i, 2] = root_pos[i, 2] - lowest_body_part + ground_offset

    motion_data = {
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "local_body_pos": local_body_pos.detach().cpu().numpy(),
        "fps": src_fps,
        "link_body_list": body_names,
    }

    os.makedirs(os.path.dirname(tgt_file_path), exist_ok=True)
    with open(tgt_file_path, "wb") as f:
        pickle.dump(motion_data, f)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return True, bvh_file_path, f"Saved to {tgt_file_path}"


def process_file_from_args(arguments):
    return process_file(*arguments)


def collect_jobs(src_folder, tgt_folder, override):
    jobs = []
    skipped = 0
    for dirpath, _, filenames in os.walk(src_folder):
        for filename in sorted(filenames):
            if not filename.endswith(".bvh"):
                continue

            bvh_file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(bvh_file_path, src_folder)
            tgt_file_path = os.path.join(tgt_folder, os.path.splitext(rel_path)[0] + ".pkl")

            if os.path.exists(tgt_file_path) and not override:
                skipped += 1
                continue

            jobs.append((bvh_file_path, tgt_file_path))

    return jobs, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_folder",
        help="Folder containing BVH motion files to load.",
        required=True,
        type=str,
    )
    
    parser.add_argument(
        "--tgt_folder",
        help="Folder to save the retargeted motion files.",
        default="../../motion_data/LAFAN1_g1_gmr"
    )
    
    parser.add_argument(
        "--robot",
        choices=[
            "unitree_g1",
            "unitree_g1_with_hands",
            "booster_t1",
            "booster_k1",
            "stanford_toddy",
            "fourier_n1",
            "engineai_pm01",
            "pal_talos",
        ],
        default="unitree_g1",
    )

    parser.add_argument(
        "--format",
        choices=["lafan1", "nokov"],
        default="lafan1",
    )
    
    parser.add_argument(
        "--override",
        default=False,
        action="store_true",
    )
    
    parser.add_argument(
        "--target_fps",
        default=30,
        type=int,
    )

    parser.add_argument(
        "--num_workers",
        "--num_cpus",
        dest="num_workers",
        default=1,
        type=int,
        help="Number of BVH files to process in parallel.",
    )

    args = parser.parse_args()
    
    src_folder = os.path.normpath(args.src_folder)
    tgt_folder = args.tgt_folder

    jobs, skipped = collect_jobs(src_folder, tgt_folder, args.override)
    print(f"Found {len(jobs)} BVH files to process. Skipped {skipped} existing files.")

    worker_args = [
        (bvh_file_path, tgt_file_path, args.robot, args.format, args.target_fps)
        for bvh_file_path, tgt_file_path in jobs
    ]

    num_workers = max(1, args.num_workers)
    if num_workers == 1:
        results = [
            process_file(*arguments)
            for arguments in tqdm(worker_args, desc="Retargeting files")
        ]
    else:
        with mp.get_context("spawn").Pool(num_workers) as pool:
            results = list(tqdm(
                pool.imap_unordered(process_file_from_args, worker_args),
                total=len(worker_args),
                desc="Retargeting files",
            ))

    failed = 0
    for ok, _, message in results:
        if not ok:
            failed += 1
            print(message)

    print("Done. saved to ", tgt_folder)
    if failed:
        print(f"Failed files: {failed}")


if __name__ == "__main__":
    main()
