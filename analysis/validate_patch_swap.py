#!/usr/bin/env python3
"""Validate that a hybrid Patch trace is aligned with two pure traces."""

from __future__ import annotations

import argparse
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


def require_same_frame_ids(label, reference, hybrid):
    if not np.array_equal(reference["frame_id"], hybrid["frame_id"]):
        raise ValueError(f"{label} and hybrid traces have different frame IDs")


def first_bad_frame(frame_ids, matches):
    bad = np.flatnonzero(~matches)
    if len(bad) == 0:
        return None
    return int(frame_ids[bad[0]])


def exact_depth_matches(reference, hybrid):
    axes = tuple(range(1, reference["random_depth_draw"].ndim))
    return np.all(
        reference["random_depth_draw"] == hybrid["random_depth_draw"],
        axis=axes,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("init_reference", help="Pure trace for the initialization seed")
    parser.add_argument("post_reference", help="Pure trace for the post-init seed")
    parser.add_argument("hybrid_trace", help="Hybrid trace to validate")
    parser.add_argument("--switch_frame", type=int, required=True)
    args = parser.parse_args()

    if args.switch_frame < 0:
        raise ValueError("--switch_frame must be non-negative")

    init_dir, init_metadata, init_frames = load_trace(args.init_reference)
    post_dir, post_metadata, post_frames = load_trace(args.post_reference)
    hybrid_dir, hybrid_metadata, hybrid_frames = load_trace(args.hybrid_trace)

    require_same_frame_ids("Initialization reference", init_frames, hybrid_frames)
    require_same_frame_ids("Post-initialization reference", post_frames, hybrid_frames)

    frame_ids = hybrid_frames["frame_id"]
    before = frame_ids < args.switch_frame
    after = ~before
    if not np.any(before) or not np.any(after):
        raise ValueError(
            "--switch_frame must leave at least one frame on each side of the switch"
        )

    init_hash_match = hybrid_frames["coord_hash"] == init_frames["coord_hash"]
    post_hash_match = hybrid_frames["coord_hash"] == post_frames["coord_hash"]
    init_depth_match = exact_depth_matches(init_frames, hybrid_frames)
    post_depth_match = exact_depth_matches(post_frames, hybrid_frames)

    expected_init_seed = init_metadata.get("patch_seed")
    expected_post_seed = post_metadata.get("patch_seed")
    checks = {
        "hybrid strategy recorded": (
            hybrid_metadata.get("centroid_selection_strategy")
            == "HYBRID_FIXED_RANDOM"
        ),
        "initialization seed metadata matches reference": (
            hybrid_metadata.get("init_patch_seed") == expected_init_seed
        ),
        "post-initialization seed metadata matches reference": (
            hybrid_metadata.get("post_patch_seed") == expected_post_seed
        ),
        "switch-frame metadata matches command": (
            hybrid_metadata.get("patch_switch_frame") == args.switch_frame
        ),
        "pre-switch patch hashes match initialization reference": bool(
            np.all(init_hash_match[before])
        ),
        "post-switch patch hashes match post-init reference": bool(
            np.all(post_hash_match[after])
        ),
        "random-depth draws match initialization reference": bool(
            np.all(init_depth_match)
        ),
        "random-depth draws match post-init reference": bool(
            np.all(post_depth_match)
        ),
    }

    print(f"Initialization reference: {init_dir}")
    print(f"Post-initialization reference: {post_dir}")
    print(f"Hybrid trace: {hybrid_dir}")
    print(f"Switch frame: {args.switch_frame}")
    print(f"Pre-switch frames: {int(before.sum())}")
    print(f"Post-switch frames: {int(after.sum())}")
    print(
        "First pre-switch patch mismatch: "
        f"{first_bad_frame(frame_ids[before], init_hash_match[before])}"
    )
    print(
        "First post-switch patch mismatch: "
        f"{first_bad_frame(frame_ids[after], post_hash_match[after])}"
    )

    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {label}")

    if not all(checks.values()):
        raise SystemExit("Patch-swap validation failed")

    print("PASS: hybrid Patch sequence is correctly aligned")


if __name__ == "__main__":
    main()
