#!/usr/bin/env python3
"""Compare DPVO per-frame patch traces and summarize spatial quality."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_trace(path_text: str):
    run_dir = Path(path_text).expanduser().resolve()
    frames_path = run_dir / "frames.npz"
    metadata_path = run_dir / "metadata.json"

    if not frames_path.is_file():
        raise FileNotFoundError(f"Missing trace data: {frames_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing trace metadata: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    return run_dir, metadata, np.load(frames_path)


def spatial_metrics(coords_feature, feature_width, feature_height, grid_size):
    scale = np.asarray(
        [max(float(feature_width - 1), 1.0), max(float(feature_height - 1), 1.0)],
        dtype=np.float32,
    )
    coords = np.clip(coords_feature.astype(np.float32) / scale, 0.0, 1.0)

    grid_xy = np.floor(coords * grid_size).astype(np.int64)
    grid_xy = np.clip(grid_xy, 0, grid_size - 1)
    grid_index = grid_xy[:, 1] * grid_size + grid_xy[:, 0]
    counts = np.bincount(grid_index, minlength=grid_size * grid_size)
    occupied = np.count_nonzero(counts)
    probabilities = counts[counts > 0] / counts.sum()
    entropy = -(probabilities * np.log(probabilities)).sum()
    normalized_entropy = entropy / np.log(grid_size * grid_size)

    differences = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(differences, axis=-1)
    upper = distances[np.triu_indices(len(coords), k=1)]
    nearest = distances.copy()
    np.fill_diagonal(nearest, np.inf)

    covariance = np.cov(coords.T)
    covariance_det = float(np.linalg.det(covariance))
    border_fraction = float(
        np.mean(
            (coords[:, 0] < 0.1)
            | (coords[:, 0] > 0.9)
            | (coords[:, 1] < 0.1)
            | (coords[:, 1] > 0.9)
        )
    )

    return {
        "grid_coverage": occupied / float(grid_size * grid_size),
        "spatial_entropy": float(normalized_entropy),
        "mean_pairwise_distance": float(upper.mean()),
        "mean_nearest_distance": float(nearest.min(axis=1).mean()),
        "covariance_det": covariance_det,
        "border_fraction": border_fraction,
    }


def trace_rows(metadata, frames, label, grid_size):
    feature_width = int(metadata["feature_width"])
    feature_height = int(metadata["feature_height"])
    rows = []

    for index, frame_id in enumerate(frames["frame_id"]):
        metrics = spatial_metrics(
            frames["coords_feature"][index],
            feature_width,
            feature_height,
            grid_size,
        )
        rows.append(
            {
                "label": label,
                "frame_id": int(frame_id),
                "timestamp": float(frames["timestamp"][index]),
                "accepted": int(frames["accepted"][index]),
                "motion_probe": float(frames["motion_probe"][index]),
                "graph_n_after": int(frames["graph_n_after"][index]),
                "active_edges_after": int(frames["active_edges_after"][index]),
                **metrics,
            }
        )

    return rows


def print_summary(label, metadata, frames, rows):
    accepted = frames["accepted"] == 1
    print(f"\n[{label}]")
    print(f"run_id: {metadata.get('run_id')}")
    print(f"patch_seed: {metadata.get('patch_seed')}")
    print(f"ATE: {metadata.get('ate_rmse_m')} m")
    print(f"input frames: {len(frames['frame_id'])}")
    print(f"accepted frames: {int(accepted.sum())} ({accepted.mean():.3f})")

    metric_names = [
        "grid_coverage",
        "spatial_entropy",
        "mean_pairwise_distance",
        "mean_nearest_distance",
        "covariance_det",
        "border_fraction",
    ]
    for name in metric_names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        print(f"{name}: mean={values.mean():.6f}, median={np.median(values):.6f}")


def first_mismatch(frame_ids, left_values, right_values):
    mismatches = np.flatnonzero(left_values != right_values)
    if len(mismatches) == 0:
        return None
    return int(frame_ids[mismatches[0]])


def compare_traces(frames_a, frames_b):
    common, index_a, index_b = np.intersect1d(
        frames_a["frame_id"],
        frames_b["frame_id"],
        assume_unique=True,
        return_indices=True,
    )
    if len(common) == 0:
        raise ValueError("The traces do not contain any common frame IDs")

    hash_a = frames_a["coord_hash"][index_a]
    hash_b = frames_b["coord_hash"][index_b]
    accepted_a = frames_a["accepted"][index_a]
    accepted_b = frames_b["accepted"][index_b]

    random_depth_delta = np.max(
        np.abs(
            frames_a["random_depth_draw"][index_a]
            - frames_b["random_depth_draw"][index_b]
        )
    )
    assigned_depth_delta = np.max(
        np.abs(
            frames_a["assigned_depth"][index_a]
            - frames_b["assigned_depth"][index_b]
        )
    )

    print("\n[trace comparison]")
    print(f"common frames: {len(common)}")
    print(f"matching patch hashes: {int(np.sum(hash_a == hash_b))}/{len(common)}")
    print(f"first patch-hash mismatch: {first_mismatch(common, hash_a, hash_b)}")
    print(
        "first accepted/rejected mismatch: "
        f"{first_mismatch(common, accepted_a, accepted_b)}"
    )
    print(f"max random-depth delta: {float(random_depth_delta):.9g}")
    print(f"max assigned-depth delta: {float(assigned_depth_delta):.9g}")


def write_csv(path_text, rows):
    path = Path(path_text).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-frame metrics saved to: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_a", help="First trace run directory")
    parser.add_argument("trace_b", help="Second trace run directory")
    parser.add_argument("--label_a", default="A")
    parser.add_argument("--label_b", default="B")
    parser.add_argument("--grid_size", type=int, default=4)
    parser.add_argument("--csv", default=None, help="Optional per-frame metrics CSV")
    args = parser.parse_args()

    if args.grid_size < 2:
        raise ValueError("--grid_size must be at least 2")

    _, metadata_a, frames_a = load_trace(args.trace_a)
    _, metadata_b, frames_b = load_trace(args.trace_b)
    rows_a = trace_rows(metadata_a, frames_a, args.label_a, args.grid_size)
    rows_b = trace_rows(metadata_b, frames_b, args.label_b, args.grid_size)

    print_summary(args.label_a, metadata_a, frames_a, rows_a)
    print_summary(args.label_b, metadata_b, frames_b, rows_b)
    compare_traces(frames_a, frames_b)

    if args.csv is not None:
        write_csv(args.csv, rows_a + rows_b)


if __name__ == "__main__":
    main()

