import glob
import os
import subprocess
from multiprocessing import Process, Queue
from pathlib import Path

import cv2
import evo.main_ape as main_ape
import numpy as np
import torch
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.plot_utils import plot_trajectory
from dpvo.research_logger import PatchTraceLogger
from dpvo.stream import image_stream
from dpvo.utils import Timer

#
import random
#

SKIP = 0

def show_image(image, t=0):
    image = image.permute(1, 2, 0).cpu().numpy()
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(t)

@torch.no_grad()
def run(
    cfg,
    network,
    imagedir,
    calib,
    stride=1,
    viz=False,
    show_img=False,
    patch_seed=0,
    trace_logger=None,
):
    slam = None

    queue = Queue(maxsize=8)
    reader = Process(target=image_stream, args=(queue, imagedir, calib, stride, 0))
    reader.start()

    while 1:
        (t, image, intrinsics) = queue.get()
        if t < 0: break

        image = torch.from_numpy(image).permute(2,0,1).cuda()
        intrinsics = torch.from_numpy(intrinsics).cuda()

        if show_img:
            show_image(image, 1)

        if slam is None:
            slam = DPVO(
                cfg,
                network,
                ht=image.shape[1],
                wd=image.shape[2],
                viz=viz,
                trace_logger=trace_logger,
            )

            if trace_logger is not None:
                trace_logger.update_metadata(
                    {
                        "image_height": int(image.shape[1]),
                        "image_width": int(image.shape[2]),
                        "feature_scale": int(slam.RES),
                        "feature_height": int(image.shape[1] // slam.RES),
                        "feature_width": int(image.shape[2] // slam.RES),
                    }
                )

            if cfg.CENTROID_SEL_STRAT == "FIXED_RANDOM":
                slam.network.patchify.set_fixed_patch_seed(patch_seed)
        
        with Timer("SLAM", enabled=False):
            slam(t, image, intrinsics)

    reader.join()

    return slam.terminate()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', type=str, default='dpvo.pth')
    parser.add_argument('--config', default="config/default.yaml")
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--viz', action="store_true")
    parser.add_argument('--show_img', action="store_true")
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--eurocdir', default="datasets/EUROC")
    parser.add_argument('--backend_thresh', type=float, default=64.0)
    parser.add_argument('--plot', action="store_true")
    parser.add_argument('--opts', nargs='+', default=[])
    parser.add_argument('--save_trajectory', action="store_true")
#    
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Explicit random seed for reproducibility'
    )
    parser.add_argument(
        '--patch_seed',
        type=int,
        default=0,
        help='Seed used only for FIXED_RANDOM patch sampling'
    )
    parser.add_argument(
        '--trace_dir',
        type=str,
        default=None,
        help='Root directory for optional per-frame patch traces'
    )
    parser.add_argument(
        '--run_id',
        type=str,
        default=None,
        help='Unique trace/run identifier; required with --trace_dir'
    )

#    
    args = parser.parse_args()

#
    if args.seed is not None and args.trials != 1:
        raise ValueError(
            "Seed experiment requires --trials 1. "
            "Run each seed in a separate Python process."
        )

    if args.trace_dir is not None and args.trials != 1:
        raise ValueError("Patch tracing requires --trials 1")

    if (args.trace_dir is None) != (args.run_id is None):
        raise ValueError("Use --trace_dir and --run_id together")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        print(f"Random seed: {args.seed}")
    else:
        print("Random seed: NOT FIXED")

    print(f"Patch seed: {args.patch_seed}")

#



    cfg.merge_from_file(args.config)
    cfg.BACKEND_THRESH = args.backend_thresh
    cfg.merge_from_list(args.opts)

    print("\nRunning with config...")
    print(cfg, "\n")

    #torch.manual_seed(1234)

    euroc_scenes = [
        "V2_03_difficult",
    ]

    results = {}
    for scene in euroc_scenes:
        imagedir = os.path.join(args.eurocdir, scene, "mav0/cam0/data")
        groundtruth = "datasets/euroc_groundtruth/{}.txt".format(scene) 

        trace_logger = None
        if args.trace_dir is not None:
            try:
                git_commit = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent,
                    text=True,
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                git_commit = None

            trace_logger = PatchTraceLogger(
                args.trace_dir,
                args.run_id,
                metadata={
                    "scene": scene,
                    "image_directory": str(Path(imagedir).resolve()),
                    "groundtruth_file": str(Path(groundtruth).resolve()),
                    "network": str(Path(args.network).resolve()),
                    "config_file": str(Path(args.config).resolve()),
                    "config_dump": str(cfg),
                    "git_commit": git_commit,
                    "global_seed": args.seed,
                    "patch_seed": args.patch_seed,
                    "stride": args.stride,
                    "backend_thresh": args.backend_thresh,
                    "centroid_selection_strategy": cfg.CENTROID_SEL_STRAT,
                    "mixed_precision": bool(cfg.MIXED_PRECISION),
                    "patches_per_frame": int(cfg.PATCHES_PER_FRAME),
                },
            )

        scene_results = []
        for i in range(args.trials):

            #torch.manual_seed(1234)
            #torch.cuda.manual_seed_all(1234)
            #np.random.seed(1234)
            
            
            traj_est, timestamps = run(
                cfg,
                args.network,
                imagedir,
                "calib/euroc.txt",
                args.stride,
                args.viz,
                args.show_img,
                args.patch_seed,
                trace_logger,
            )

            images_list = sorted(glob.glob(os.path.join(imagedir, "*.png")))[::args.stride]
            tstamps = [float(x.split('/')[-1][:-4]) for x in images_list]

            traj_est = PoseTrajectory3D(
                positions_xyz=traj_est[:,:3],
                orientations_quat_wxyz=traj_est[:, [6, 3, 4, 5]],
                timestamps=np.array(tstamps))

            traj_ref = file_interface.read_tum_trajectory_file(groundtruth)
            traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

            result = main_ape.ape(traj_ref, traj_est, est_name='traj', 
                pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
            ate_score = result.stats["rmse"]

            if trace_logger is not None:
                trace_logger.finalize(
                    {
                        "ate_rmse_m": float(ate_score),
                        "num_estimated_poses": int(traj_est.num_poses),
                    }
                )
                print(f"Patch trace saved to: {trace_logger.run_dir}")
#
            print(
                f"Trial {i+1}: "
                f"seed={args.seed}, "
                f"patch_seed={args.patch_seed}, "
                f"ATE={ate_score:.9f} m"
            )
#

            if args.plot:
                scene_name = '_'.join(scene.split('/')[1:]).title()
                Path("trajectory_plots").mkdir(exist_ok=True)
                plot_trajectory(traj_est, traj_ref, f"Euroc {scene} Trial #{i+1} (ATE: {ate_score:.03f})",
                                f"trajectory_plots/Euroc_{scene}_Trial{i+1:02d}.pdf", align=True, correct_scale=True)

            if args.save_trajectory:
                Path("saved_trajectories").mkdir(exist_ok=True)
                #file_interface.write_tum_trajectory_file(f"saved_trajectories/Euroc_{scene}_Trial{i+1:02d}.txt", traj_est)
#
                seed_tag = f"seed{args.seed}" if args.seed is not None else "noseed"
                patch_tag = f"patchseed{args.patch_seed}"
                run_tag = f"_{args.run_id}" if args.run_id is not None else ""

                file_interface.write_tum_trajectory_file(
                    f"saved_trajectories/Euroc_{scene}_{seed_tag}_{patch_tag}{run_tag}_Trial{i+1:02d}.txt",
                    traj_est
                )
#

            scene_results.append(ate_score)

        results[scene] = np.median(scene_results)
        print("Original order:", scene_results)
        print("Sorted:", sorted(scene_results))

    xs = []
    for scene in results:
        print(scene, results[scene])
        xs.append(results[scene])

    print("AVG: ", np.mean(xs))

    

    
