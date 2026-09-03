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


def parse_patch_seed_schedule(value):
    """Parse ``START:SEED`` entries into an immutable Patch schedule."""
    entries = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            raise ValueError(
                "Patch seed schedule contains an empty entry; expected "
                "START:SEED,START:SEED"
            )
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid Patch seed schedule entry {item!r}; expected START:SEED"
            )
        try:
            start_frame, seed = (int(part.strip()) for part in parts)
        except ValueError as error:
            raise ValueError(
                f"Invalid Patch seed schedule entry {item!r}; START and SEED "
                "must be integers"
            ) from error
        entries.append((start_frame, seed))

    if not entries:
        raise ValueError("Patch seed schedule must not be empty")
    if entries[0][0] != 0:
        raise ValueError("Patch seed schedule must start at input frame 0")
    starts = [start for start, _ in entries]
    if any(start < 0 for start in starts):
        raise ValueError("Patch seed schedule frames must be non-negative")
    if any(current >= following for current, following in zip(starts, starts[1:])):
        raise ValueError(
            "Patch seed schedule start frames must be strictly increasing"
        )
    return tuple(entries)


def format_patch_seed_schedule(schedule):
    return ",".join(f"{start}:{seed}" for start, seed in schedule)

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
    init_patch_seed=None,
    post_patch_seed=None,
    patch_switch_frame=65,
    patch_seed_schedule=None,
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
            elif cfg.CENTROID_SEL_STRAT == "HYBRID_FIXED_RANDOM":
                slam.network.patchify.set_hybrid_patch_seeds(
                    init_patch_seed,
                    post_patch_seed,
                    patch_switch_frame,
                )
            elif cfg.CENTROID_SEL_STRAT == "SCHEDULED_FIXED_RANDOM":
                slam.network.patchify.set_scheduled_patch_seeds(
                    patch_seed_schedule
                )
        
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
        '--init_patch_seed',
        type=int,
        default=None,
        help='Patch seed for input frames before --patch_switch_frame'
    )
    parser.add_argument(
        '--post_patch_seed',
        type=int,
        default=None,
        help='Patch seed for input frames at/after --patch_switch_frame'
    )
    parser.add_argument(
        '--patch_switch_frame',
        type=int,
        default=65,
        help='DPVO input-frame index where HYBRID_FIXED_RANDOM switches streams'
    )
    parser.add_argument(
        '--patch_seed_schedule',
        type=parse_patch_seed_schedule,
        default=None,
        metavar='START:SEED,...',
        help=(
            'Frame-indexed Patch seed schedule for SCHEDULED_FIXED_RANDOM; '
            'for example 0:17,65:16,69:17'
        )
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
    parser.add_argument(
        '--mechanism_trace_start',
        type=int,
        default=None,
        help='First input-frame index recorded by the mechanism trace (inclusive)'
    )
    parser.add_argument(
        '--mechanism_trace_end',
        type=int,
        default=None,
        help='Last input-frame index recorded by the mechanism trace (inclusive)'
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

    mechanism_window = (
        args.mechanism_trace_start,
        args.mechanism_trace_end,
    )
    if (mechanism_window[0] is None) != (mechanism_window[1] is None):
        raise ValueError(
            "Use --mechanism_trace_start and --mechanism_trace_end together"
        )
    if mechanism_window[0] is not None:
        if args.trace_dir is None:
            raise ValueError("Mechanism tracing requires --trace_dir and --run_id")
        if mechanism_window[0] < 0:
            raise ValueError("--mechanism_trace_start must be non-negative")
        if mechanism_window[1] < mechanism_window[0]:
            raise ValueError(
                "--mechanism_trace_end must be greater than or equal to "
                "--mechanism_trace_start"
            )

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        print(f"Random seed: {args.seed}")
    else:
        print("Random seed: NOT FIXED")

    cfg.merge_from_file(args.config)
    cfg.BACKEND_THRESH = args.backend_thresh
    cfg.merge_from_list(args.opts)

    is_hybrid_patch_run = cfg.CENTROID_SEL_STRAT == "HYBRID_FIXED_RANDOM"
    is_scheduled_patch_run = (
        cfg.CENTROID_SEL_STRAT == "SCHEDULED_FIXED_RANDOM"
    )
    hybrid_values = (args.init_patch_seed, args.post_patch_seed)
    if is_hybrid_patch_run:
        if args.patch_seed_schedule is not None:
            raise ValueError(
                "--patch_seed_schedule is only valid with "
                "CENTROID_SEL_STRAT SCHEDULED_FIXED_RANDOM"
            )
        if any(value is None for value in hybrid_values):
            raise ValueError(
                "HYBRID_FIXED_RANDOM requires --init_patch_seed and "
                "--post_patch_seed"
            )
        if args.patch_switch_frame < 0:
            raise ValueError("--patch_switch_frame must be non-negative")
        print(f"Initialization patch seed: {args.init_patch_seed}")
        print(f"Post-initialization patch seed: {args.post_patch_seed}")
        print(f"Patch switch frame: {args.patch_switch_frame}")
        patch_label = (
            f"init_patch_seed={args.init_patch_seed}, "
            f"post_patch_seed={args.post_patch_seed}, "
            f"switch_frame={args.patch_switch_frame}"
        )
        patch_tag = (
            f"initpatch{args.init_patch_seed}_"
            f"postpatch{args.post_patch_seed}_"
            f"switch{args.patch_switch_frame}"
        )
    elif is_scheduled_patch_run:
        if args.patch_seed_schedule is None:
            raise ValueError(
                "SCHEDULED_FIXED_RANDOM requires --patch_seed_schedule"
            )
        if any(value is not None for value in hybrid_values):
            raise ValueError(
                "--init_patch_seed/--post_patch_seed are only valid with "
                "CENTROID_SEL_STRAT HYBRID_FIXED_RANDOM"
            )
        schedule_text = format_patch_seed_schedule(args.patch_seed_schedule)
        print(f"Patch seed schedule: {schedule_text}")
        patch_label = f"patch_seed_schedule={schedule_text}"
        patch_tag = "patchschedule" + schedule_text.replace(":", "s").replace(",", "_")
    else:
        if any(value is not None for value in hybrid_values):
            raise ValueError(
                "--init_patch_seed/--post_patch_seed are only valid with "
                "CENTROID_SEL_STRAT HYBRID_FIXED_RANDOM"
            )
        if args.patch_seed_schedule is not None:
            raise ValueError(
                "--patch_seed_schedule is only valid with "
                "CENTROID_SEL_STRAT SCHEDULED_FIXED_RANDOM"
            )
        print(f"Patch seed: {args.patch_seed}")
        patch_label = f"patch_seed={args.patch_seed}"
        patch_tag = f"patchseed{args.patch_seed}"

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
            repository_root = Path(__file__).resolve().parent
            try:
                git_commit = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=repository_root,
                    text=True,
                ).strip()
                git_branch = subprocess.check_output(
                    ["git", "branch", "--show-current"],
                    cwd=repository_root,
                    text=True,
                ).strip()
                tracked_status = subprocess.check_output(
                    ["git", "status", "--porcelain", "--untracked-files=no"],
                    cwd=repository_root,
                    text=True,
                ).strip()
                git_tracked_files_dirty = bool(tracked_status)
            except (OSError, subprocess.CalledProcessError):
                git_commit = None
                git_branch = None
                git_tracked_files_dirty = None

            trace_logger = PatchTraceLogger(
                args.trace_dir,
                args.run_id,
                mechanism_trace_start=args.mechanism_trace_start,
                mechanism_trace_end=args.mechanism_trace_end,
                metadata={
                    "scene": scene,
                    "image_directory": str(Path(imagedir).resolve()),
                    "groundtruth_file": str(Path(groundtruth).resolve()),
                    "network": str(Path(args.network).resolve()),
                    "config_file": str(Path(args.config).resolve()),
                    "config_dump": str(cfg),
                    "git_commit": git_commit,
                    "git_branch": git_branch,
                    "git_tracked_files_dirty": git_tracked_files_dirty,
                    "global_seed": args.seed,
                    "patch_seed": (
                        args.patch_seed
                        if not (is_hybrid_patch_run or is_scheduled_patch_run)
                        else None
                    ),
                    "init_patch_seed": args.init_patch_seed,
                    "post_patch_seed": args.post_patch_seed,
                    "patch_switch_frame": (
                        args.patch_switch_frame if is_hybrid_patch_run else None
                    ),
                    "patch_seed_schedule": (
                        [
                            {"start_frame": start, "seed": seed}
                            for start, seed in args.patch_seed_schedule
                        ]
                        if is_scheduled_patch_run else None
                    ),
                    "stride": args.stride,
                    "backend_thresh": args.backend_thresh,
                    "centroid_selection_strategy": cfg.CENTROID_SEL_STRAT,
                    "mixed_precision": bool(cfg.MIXED_PRECISION),
                    "patches_per_frame": int(cfg.PATCHES_PER_FRAME),
                    "corr_weight_calibration": bool(
                        cfg.CORR_WEIGHT_CALIBRATION
                    ),
                    "corr_weight_calibration_strength": float(
                        cfg.CORR_WEIGHT_CALIBRATION_STRENGTH
                    ),
                    "corr_weight_calibration_eps": float(
                        cfg.CORR_WEIGHT_CALIBRATION_EPS
                    ),
                    "corr_weight_calibration_min_scale": float(
                        cfg.CORR_WEIGHT_CALIBRATION_MIN_SCALE
                    ),
                    "corr_weight_calibration_start_frame": int(
                        cfg.CORR_WEIGHT_CALIBRATION_START_FRAME
                    ),
                    "corr_weight_calibration_preserve_total": bool(
                        cfg.CORR_WEIGHT_CALIBRATION_PRESERVE_TOTAL
                    ),
                    "patch_cohort_gating": bool(cfg.PATCH_COHORT_GATING),
                    "patch_cohort_gating_mode": str(
                        cfg.PATCH_COHORT_GATING_MODE
                    ),
                    "patch_cohort_gating_warmup_updates": int(
                        cfg.PATCH_COHORT_GATING_WARMUP_UPDATES
                    ),
                    "patch_cohort_gating_initial_scale": float(
                        cfg.PATCH_COHORT_GATING_INITIAL_SCALE
                    ),
                    "patch_cohort_gating_start_frame": int(
                        cfg.PATCH_COHORT_GATING_START_FRAME
                    ),
                    "mechanism_trace_start": args.mechanism_trace_start,
                    "mechanism_trace_end": args.mechanism_trace_end,
                },
            )

        scene_results = []
        for i in range(args.trials):

            #torch.manual_seed(1234)
            #torch.cuda.manual_seed_all(1234)
            #np.random.seed(1234)
            
            
            traj_est, timestamps = run(
                cfg=cfg,
                network=args.network,
                imagedir=imagedir,
                calib="calib/euroc.txt",
                stride=args.stride,
                viz=args.viz,
                show_img=args.show_img,
                patch_seed=args.patch_seed,
                init_patch_seed=args.init_patch_seed,
                post_patch_seed=args.post_patch_seed,
                patch_switch_frame=args.patch_switch_frame,
                patch_seed_schedule=args.patch_seed_schedule,
                trace_logger=trace_logger,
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
                f"{patch_label}, "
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

    

    
