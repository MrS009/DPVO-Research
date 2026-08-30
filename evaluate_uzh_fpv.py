#!/usr/bin/env python3
"""Evaluate monocular DPVO on a UZH-FPV DAVIS image sequence.

This adapter keeps the DPVO implementation unchanged. It:
  * reads image order and camera timestamps from images.txt;
  * keeps only frames covered by groundtruth.txt;
  * rectifies the DAVIS equidistant/fisheye images;
  * passes relative, real-time timestamps to DPVO's motion model;
  * converts the published IMU ground-truth poses to camera poses using
    Kalibr's T_cam_imu;
  * reports Sim(3)-aligned ATE and one-frame RPE with evo;
  * saves trajectories, plots, per-trial JSON, and a summary JSON.

Expected UZH-FPV text format:
  images.txt      : # id timestamp image_name
  groundtruth.txt : # timestamp tx ty tz qx qy qz qw
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
import numpy as np
import torch
import yaml
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.core.units import Unit
from evo.tools import file_interface
from scipy.spatial.transform import Rotation

from dpvo.config import cfg


@dataclass(frozen=True)
class ImageRecord:
    frame_id: int
    timestamp: float
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and evaluate DPVO on UZH-FPV DAVIS frames."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/UZH_FPV/outdoor_forward_5_davis"),
        help="Directory containing images.txt, groundtruth.txt, and img/.",
    )
    parser.add_argument(
        "--calib",
        type=Path,
        default=Path(
            "datasets/UZH_FPV/calibration/outdoor_forward_calib_davis/"
            "camchain-imucam-..outdoor_forward_calib_davis_imu.yaml"
        ),
        help="Kalibr camchain-imucam YAML containing cam0.",
    )
    parser.add_argument("--network", default="models/dpvo.pth")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--balance",
        type=float,
        default=0.0,
        help="OpenCV fisheye rectification balance in [0,1]; 0 crops invalid borders.",
    )
    parser.add_argument(
        "--max-time-diff",
        type=float,
        default=0.01,
        help="Maximum timestamp difference (seconds) for evo association.",
    )
    parser.add_argument(
        "--ignore-calib-timeshift",
        action="store_true",
        help="Do not add Kalibr timeshift_cam_imu to camera timestamps.",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="Enable DPViewer. Leave disabled if DPViewer causes a segmentation fault.",
    )
    parser.add_argument("--show-img", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--name", default="UZH_FPV_outdoor_forward_5", help="Output filename prefix."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/uzh_fpv")
    )
    parser.add_argument("--opts", nargs="+", default=[])
    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if not 0.0 <= args.balance <= 1.0:
        parser.error("--balance must be in [0,1]")
    if args.max_time_diff <= 0:
        parser.error("--max-time-diff must be positive")
    return args


def read_image_records(images_file: Path, dataset_dir: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    with images_file.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f"Malformed {images_file}:{line_number}: {line}")
            records.append(
                ImageRecord(
                    frame_id=int(fields[0]),
                    timestamp=float(fields[1]),
                    path=dataset_dir / fields[2],
                )
            )

    if not records:
        raise ValueError(f"No image records found in {images_file}")
    timestamps = np.asarray([record.timestamp for record in records])
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Image timestamps are not strictly increasing: {images_file}")
    missing = [record.path for record in records if not record.path.is_file()]
    if missing:
        preview = "\n".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"Missing {len(missing)} images. First entries:\n{preview}")
    return records


def read_groundtruth(path: Path) -> np.ndarray:
    data = np.loadtxt(path, comments="#", dtype=np.float64)
    data = np.atleast_2d(data)
    if data.shape[1] != 8:
        raise ValueError(f"Expected 8 columns in {path}, got {data.shape[1]}")
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Ground-truth timestamps are not strictly increasing: {path}")
    return data


def load_calibration(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray, float]:
    with path.open("r", encoding="utf-8") as handle:
        calibration = yaml.safe_load(handle)
    if "cam0" not in calibration:
        raise KeyError(f"cam0 not found in {path}")

    cam = calibration["cam0"]
    if cam.get("camera_model") != "pinhole":
        raise ValueError(f"Unsupported camera model: {cam.get('camera_model')}")
    if cam.get("distortion_model") != "equidistant":
        raise ValueError(f"Expected equidistant distortion, got {cam.get('distortion_model')}")

    fx, fy, cx, cy = map(float, cam["intrinsics"])
    width, height = map(int, cam["resolution"])
    distortion = np.asarray(cam["distortion_coeffs"], dtype=np.float64).reshape(4, 1)
    camera_matrix = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    t_cam_imu = np.asarray(cam["T_cam_imu"], dtype=np.float64)
    if t_cam_imu.shape != (4, 4):
        raise ValueError(f"T_cam_imu must be 4x4, got {t_cam_imu.shape}")
    timeshift = float(cam.get("timeshift_cam_imu", 0.0))
    return camera_matrix, distortion, (width, height), t_cam_imu, timeshift


def make_rectification_maps(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    image_size: tuple[int, int],
    balance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    identity = np.eye(3, dtype=np.float64)
    new_camera_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        camera_matrix,
        distortion,
        image_size,
        identity,
        balance=balance,
        new_size=image_size,
        fov_scale=1.0,
    )
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        camera_matrix,
        distortion,
        identity,
        new_camera_matrix,
        image_size,
        cv2.CV_16SC2,
    )
    return map1, map2, new_camera_matrix


def gt_as_trajectory(gt: np.ndarray, t_cam_imu: np.ndarray | None) -> PoseTrajectory3D:
    positions = gt[:, 1:4]
    rotations_w_i = Rotation.from_quat(gt[:, 4:8]).as_matrix()

    poses_w_i = np.repeat(np.eye(4, dtype=np.float64)[None], len(gt), axis=0)
    poses_w_i[:, :3, :3] = rotations_w_i
    poses_w_i[:, :3, 3] = positions

    if t_cam_imu is None:
        poses = poses_w_i
    else:
        # Kalibr T_cam_imu maps IMU-frame points into the camera frame.
        # Dataset ground truth is T_world_imu, so T_world_cam is:
        # T_world_imu @ inverse(T_cam_imu).
        t_imu_cam = np.linalg.inv(t_cam_imu)
        poses = poses_w_i @ t_imu_cam

    quaternions_xyzw = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    quaternions_wxyz = quaternions_xyzw[:, [3, 0, 1, 2]]
    return PoseTrajectory3D(
        positions_xyz=poses[:, :3, 3],
        orientations_quat_wxyz=quaternions_wxyz,
        timestamps=gt[:, 0],
    )


def select_gt_covered_records(
    records: Iterable[ImageRecord],
    gt_start: float,
    gt_end: float,
    timestamp_shift: float,
    stride: int,
) -> list[ImageRecord]:
    covered = [
        record
        for record in records
        if gt_start <= record.timestamp + timestamp_shift <= gt_end
    ]
    selected = covered[::stride]
    if not selected:
        raise ValueError("No camera frames overlap the ground-truth timestamp range")
    return selected


@torch.no_grad()
def run_dpvo(
    config,
    network: str,
    records: list[ImageRecord],
    map1: np.ndarray,
    map2: np.ndarray,
    rectified_camera_matrix: np.ndarray,
    expected_size: tuple[int, int],
    viz: bool,
    show_img: bool,
) -> tuple[np.ndarray, float]:
    # DPVO creates CUDA tensors while importing dpvo.dpvo, so defer the import
    # until after command-line validation and the explicit CUDA availability check.
    from dpvo.dpvo import DPVO

    slam = None
    start_time = time.perf_counter()
    first_timestamp = records[0].timestamp

    fx = float(rectified_camera_matrix[0, 0])
    fy = float(rectified_camera_matrix[1, 1])
    cx = float(rectified_camera_matrix[0, 2])
    cy = float(rectified_camera_matrix[1, 2])

    try:
        for index, record in enumerate(records):
            image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"OpenCV could not read {record.path}")
            height, width = image.shape[:2]
            if (width, height) != expected_size:
                raise ValueError(
                    f"Unexpected image size {(width, height)} for {record.path}; "
                    f"calibration expects {expected_size}"
                )

            image = cv2.remap(
                image,
                map1,
                map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            # DPVO requires spatial dimensions divisible by 16. Cropping only the
            # bottom and right edges leaves cx and cy unchanged.
            height, width = image.shape[:2]
            image = image[: height - height % 16, : width - width % 16]
            intrinsics = np.asarray([fx, fy, cx, cy], dtype=np.float32)

            image_tensor = torch.from_numpy(image).permute(2, 0, 1).cuda()
            intrinsics_tensor = torch.from_numpy(intrinsics).cuda()

            if show_img:
                cv2.imshow("UZH-FPV rectified", image)
                cv2.waitKey(1)

            if slam is None:
                slam = DPVO(
                    config,
                    network,
                    ht=image_tensor.shape[1],
                    wd=image_tensor.shape[2],
                    viz=viz,
                )

            # Relative real timestamps avoid precision loss from Unix epoch values
            # while preserving the variable-rate motion-model ratio used by DPVO.
            relative_timestamp = record.timestamp - first_timestamp
            slam(relative_timestamp, image_tensor, intrinsics_tensor)

            if (index + 1) % 100 == 0 or index + 1 == len(records):
                print(f"  processed {index + 1}/{len(records)} frames", flush=True)

        if slam is None:
            raise RuntimeError("DPVO received no images")
        poses, _ = slam.terminate()
    finally:
        if show_img:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    if len(poses) != len(records):
        raise RuntimeError(
            f"DPVO returned {len(poses)} poses for {len(records)} input frames"
        )
    if not np.isfinite(poses).all():
        raise RuntimeError("DPVO trajectory contains NaN or Inf")
    return poses, elapsed


def evaluate_pair(
    reference: PoseTrajectory3D,
    estimate: PoseTrajectory3D,
    max_time_diff: float,
) -> dict[str, float | int]:
    reference_sync, estimate_sync = sync.associate_trajectories(
        reference, estimate, max_diff=max_time_diff
    )
    if reference_sync.num_poses < 10:
        raise RuntimeError(
            f"Only {reference_sync.num_poses} poses associated; check timestamps"
        )

    ape = main_ape.ape(
        copy.deepcopy(reference_sync),
        copy.deepcopy(estimate_sync),
        pose_relation=PoseRelation.translation_part,
        align=True,
        correct_scale=True,
        ref_name="gt",
        est_name="dpvo",
    )
    rpe_translation = main_rpe.rpe(
        copy.deepcopy(reference_sync),
        copy.deepcopy(estimate_sync),
        pose_relation=PoseRelation.translation_part,
        delta=1,
        delta_unit=Unit.frames,
        align=True,
        correct_scale=True,
        ref_name="gt",
        est_name="dpvo",
    )
    rpe_rotation = main_rpe.rpe(
        copy.deepcopy(reference_sync),
        copy.deepcopy(estimate_sync),
        pose_relation=PoseRelation.rotation_angle_deg,
        delta=1,
        delta_unit=Unit.frames,
        align=True,
        correct_scale=True,
        ref_name="gt",
        est_name="dpvo",
    )
    return {
        "associated_poses": int(reference_sync.num_poses),
        "ate_rmse_m": float(ape.stats["rmse"]),
        "ate_median_m": float(ape.stats["median"]),
        "ate_max_m": float(ape.stats["max"]),
        "rpe_translation_1frame_rmse_m": float(rpe_translation.stats["rmse"]),
        "rpe_rotation_1frame_rmse_deg": float(rpe_rotation.stats["rmse"]),
    }


def print_metrics(label: str, metrics: dict[str, float | int]) -> None:
    print(f"{label}:")
    print(f"  associated poses : {metrics['associated_poses']}")
    print(f"  ATE RMSE         : {metrics['ate_rmse_m']:.6f} m")
    print(f"  ATE median       : {metrics['ate_median_m']:.6f} m")
    print(f"  ATE max          : {metrics['ate_max_m']:.6f} m")
    print(
        "  RPE trans (1f)  : "
        f"{metrics['rpe_translation_1frame_rmse_m']:.6f} m"
    )
    print(
        "  RPE rot (1f)    : "
        f"{metrics['rpe_rotation_1frame_rmse_deg']:.6f} deg"
    )


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset.resolve()
    calibration_path = args.calib.resolve()
    images_file = dataset_dir / "images.txt"
    groundtruth_file = dataset_dir / "groundtruth.txt"

    for required in (dataset_dir, calibration_path, images_file, groundtruth_file):
        if not required.exists():
            raise FileNotFoundError(required)
    if not torch.cuda.is_available():
        raise RuntimeError("DPVO requires a CUDA-capable GPU")

    records = read_image_records(images_file, dataset_dir)
    gt = read_groundtruth(groundtruth_file)
    camera_matrix, distortion, image_size, t_cam_imu, calib_timeshift = load_calibration(
        calibration_path
    )
    timestamp_shift = 0.0 if args.ignore_calib_timeshift else calib_timeshift
    selected_records = select_gt_covered_records(
        records,
        gt_start=float(gt[0, 0]),
        gt_end=float(gt[-1, 0]),
        timestamp_shift=timestamp_shift,
        stride=args.stride,
    )
    map1, map2, new_camera_matrix = make_rectification_maps(
        camera_matrix, distortion, image_size, args.balance
    )

    corrected_timestamps = np.asarray(
        [record.timestamp + timestamp_shift for record in selected_records],
        dtype=np.float64,
    )
    reference_imu = gt_as_trajectory(gt, t_cam_imu=None)
    reference_camera = gt_as_trajectory(gt, t_cam_imu=t_cam_imu)

    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts)

    output_dir = args.output_dir.resolve()
    trajectory_dir = Path("saved_trajectories").resolve()
    plot_dir = Path("trajectory_plots").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plot:
        plot_dir.mkdir(parents=True, exist_ok=True)

    print("UZH-FPV evaluation setup")
    print(f"  dataset             : {dataset_dir}")
    print(f"  calibration         : {calibration_path}")
    print(f"  original frames     : {len(records)}")
    print(f"  selected frames     : {len(selected_records)}")
    print(
        f"  selected frame IDs  : {selected_records[0].frame_id}.."
        f"{selected_records[-1].frame_id}"
    )
    print(
        f"  selected duration   : "
        f"{corrected_timestamps[-1] - corrected_timestamps[0]:.6f} s"
    )
    print(f"  camera time shift   : {timestamp_shift:+.9f} s")
    print(f"  rectification       : equidistant, balance={args.balance}")
    print(f"  rectified K         :\n{new_camera_matrix}")
    print(f"  stride / trials     : {args.stride} / {args.trials}")
    print(f"  visualization       : {args.viz}")

    successful: list[dict] = []
    failures: list[dict] = []

    for trial in range(1, args.trials + 1):
        trial_seed = args.seed + trial - 1
        print(f"\nTrial {trial}/{args.trials}, seed={trial_seed}")
        torch.manual_seed(trial_seed)
        np.random.seed(trial_seed)

        try:
            poses, elapsed = run_dpvo(
                cfg,
                args.network,
                selected_records,
                map1,
                map2,
                new_camera_matrix,
                image_size,
                viz=args.viz,
                show_img=args.show_img,
            )
            estimate = PoseTrajectory3D(
                positions_xyz=poses[:, :3],
                orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],
                timestamps=corrected_timestamps,
            )

            metrics_camera = evaluate_pair(
                reference_camera, estimate, args.max_time_diff
            )
            metrics_imu_origin = evaluate_pair(
                reference_imu, estimate, args.max_time_diff
            )
            trial_result = {
                "trial": trial,
                "seed": trial_seed,
                "input_frames": len(selected_records),
                "output_poses": int(estimate.num_poses),
                "elapsed_seconds": elapsed,
                "fps": len(selected_records) / elapsed,
                "timestamp_shift_seconds": timestamp_shift,
                "gt_camera_frame": metrics_camera,
                "gt_imu_origin_diagnostic": metrics_imu_origin,
            }
            successful.append(trial_result)

            trajectory_path = trajectory_dir / f"{args.name}_Trial{trial:02d}.txt"
            file_interface.write_tum_trajectory_file(trajectory_path, estimate)
            metrics_path = output_dir / f"{args.name}_Trial{trial:02d}_metrics.json"
            metrics_path.write_text(
                json.dumps(trial_result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            print_metrics("GT transformed to DAVIS camera", metrics_camera)
            print_metrics("GT IMU-origin diagnostic", metrics_imu_origin)
            print(f"  runtime / throughput: {elapsed:.3f} s / {trial_result['fps']:.2f} FPS")
            print(f"  saved trajectory    : {trajectory_path}")
            print(f"  saved metrics       : {metrics_path}")

            if not args.no_plot:
                from dpvo.plot_utils import plot_trajectory

                plot_path = plot_dir / f"{args.name}_Trial{trial:02d}.pdf"
                plot_trajectory(
                    estimate,
                    reference_camera,
                    title=(
                        f"UZH-FPV {args.name} Trial {trial} "
                        f"(ATE {metrics_camera['ate_rmse_m']:.3f} m)"
                    ),
                    filename=str(plot_path),
                    align=True,
                    correct_scale=True,
                )
        except Exception as error:
            failure = {
                "trial": trial,
                "seed": trial_seed,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            print(f"TRIAL FAILED: {type(error).__name__}: {error}")
        finally:
            torch.cuda.empty_cache()

    summary = {
        "name": args.name,
        "dataset": str(dataset_dir),
        "calibration": str(calibration_path),
        "selected_frames": len(selected_records),
        "selected_first_frame_id": selected_records[0].frame_id,
        "selected_last_frame_id": selected_records[-1].frame_id,
        "stride": args.stride,
        "trials_requested": args.trials,
        "successful_trials": len(successful),
        "failed_trials": len(failures),
        "failures": failures,
        "trials": successful,
    }
    if successful:
        ate_values = [
            result["gt_camera_frame"]["ate_rmse_m"] for result in successful
        ]
        summary["ate_rmse_m_median"] = statistics.median(ate_values)
        summary["ate_rmse_m_mean"] = statistics.mean(ate_values)
        summary["ate_rmse_m_min"] = min(ate_values)
        summary["ate_rmse_m_max"] = max(ate_values)

    summary_path = output_dir / f"{args.name}_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nSummary")
    print(f"  successful / failed: {len(successful)} / {len(failures)}")
    if successful:
        print(f"  median ATE RMSE     : {summary['ate_rmse_m_median']:.6f} m")
        print(f"  min..max ATE RMSE   : {summary['ate_rmse_m_min']:.6f}..{summary['ate_rmse_m_max']:.6f} m")
    print(f"  summary JSON        : {summary_path}")

    if not successful:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
