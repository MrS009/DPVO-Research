#!/usr/bin/env python3
"""Validate a scheduled Patch trace against pure FIXED_RANDOM references.

The check is intentionally independent of ATE. It verifies that every input
frame selected the coordinates from the requested seed at the same RNG offset
as a pure reference run, while global-RNG-dependent random depth draws remain
unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_trace(path_text):
    run_dir = Path(path_text).expanduser().resolve()
    metadata_path = run_dir / "metadata.json"
    frames_path = run_dir / "frames.npz"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing trace metadata: {metadata_path}")
    if not frames_path.is_file():
        raise FileNotFoundError(f"Missing trace data: {frames_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("status") != "complete":
        raise ValueError(f"Trace is not complete: {run_dir}")
    with np.load(frames_path, allow_pickle=False) as data:
        frames = {name: data[name] for name in data.files}
    return run_dir, metadata, frames


def normalize_schedule(value):
    if not isinstance(value, list) or not value:
        raise ValueError("Scheduled trace metadata has no Patch seed schedule")
    schedule = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError("Patch seed schedule metadata entries must be objects")
        if set(entry) != {"start_frame", "seed"}:
            raise ValueError(
                "Patch seed schedule entries must contain only start_frame and seed"
            )
        schedule.append((int(entry["start_frame"]), int(entry["seed"])))

    starts = [start for start, _ in schedule]
    if starts[0] != 0:
        raise ValueError("Patch seed schedule must start at frame 0")
    if any(current >= following for current, following in zip(starts, starts[1:])):
        raise ValueError("Patch seed schedule frames must be strictly increasing")
    return tuple(schedule)


def parse_expected_schedule(value):
    schedule = []
    for item in value.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"Invalid schedule entry {item!r}; expected START:SEED"
            )
        try:
            schedule.append(
                {"start_frame": int(parts[0]), "seed": int(parts[1])}
            )
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"Invalid schedule entry {item!r}; START and SEED must be integers"
            ) from error
    try:
        return normalize_schedule(schedule)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def selected_seed_by_frame(frame_ids, schedule):
    selected = np.empty(len(frame_ids), dtype=np.int64)
    for index, frame_id in enumerate(frame_ids):
        seed = schedule[0][1]
        for start_frame, candidate_seed in schedule[1:]:
            if int(frame_id) < start_frame:
                break
            seed = candidate_seed
        selected[index] = seed
    return selected


def exact_per_frame_matches(reference, scheduled, field):
    if reference[field].shape != scheduled[field].shape:
        raise ValueError(
            f"Field {field!r} shape differs: "
            f"{reference[field].shape} != {scheduled[field].shape}"
        )
    axes = tuple(range(1, reference[field].ndim))
    if not axes:
        return reference[field] == scheduled[field]
    return np.all(reference[field] == scheduled[field], axis=axes)


def first_bad_frame(frame_ids, matches):
    bad = np.flatnonzero(~matches)
    return None if not len(bad) else int(frame_ids[bad[0]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scheduled_trace")
    parser.add_argument(
        "--expect_schedule",
        type=parse_expected_schedule,
        required=True,
        metavar="START:SEED,...",
        help="Schedule supplied to the evaluation command",
    )
    parser.add_argument(
        "--reference",
        nargs=2,
        action="append",
        metavar=("SEED", "PURE_TRACE"),
        required=True,
        help="Pure FIXED_RANDOM trace for one schedule seed; repeat per seed",
    )
    args = parser.parse_args()

    scheduled_dir, scheduled_meta, scheduled_frames = load_trace(
        args.scheduled_trace
    )
    schedule = normalize_schedule(scheduled_meta.get("patch_seed_schedule"))
    schedule_seeds = {seed for _, seed in schedule}

    references = {}
    for seed_text, path_text in args.reference:
        try:
            seed = int(seed_text)
        except ValueError as error:
            raise ValueError(f"Reference seed must be an integer: {seed_text!r}") from error
        if seed in references:
            raise ValueError(f"Duplicate reference supplied for Patch seed {seed}")
        run_dir, metadata, frames = load_trace(path_text)
        if metadata.get("centroid_selection_strategy") != "FIXED_RANDOM":
            raise ValueError(f"Reference is not FIXED_RANDOM: {run_dir}")
        if metadata.get("patch_seed") != seed:
            raise ValueError(
                f"Reference seed metadata mismatch for {run_dir}: "
                f"expected {seed}, found {metadata.get('patch_seed')!r}"
            )
        references[seed] = (run_dir, metadata, frames)

    missing = sorted(schedule_seeds - set(references))
    extra = sorted(set(references) - schedule_seeds)
    if missing:
        raise ValueError(f"Missing pure references for Patch seeds: {missing}")
    if extra:
        raise ValueError(f"References supplied for seeds absent from schedule: {extra}")

    frame_ids = scheduled_frames["frame_id"]
    selected_seeds = selected_seed_by_frame(frame_ids, schedule)
    scheduled_hashes = scheduled_frames["coord_hash"]
    patch_matches = np.zeros(len(frame_ids), dtype=np.bool_)
    depth_matches = np.ones(len(frame_ids), dtype=np.bool_)
    reference_controls_match = True

    first_reference_frames = None
    first_reference_meta = None
    for seed, (run_dir, metadata, frames) in references.items():
        if not np.array_equal(frames["frame_id"], frame_ids):
            raise ValueError(
                f"Reference and scheduled traces have different frame IDs: {run_dir}"
            )
        selected = selected_seeds == seed
        patch_matches[selected] = (
            scheduled_hashes[selected] == frames["coord_hash"][selected]
        )
        depth_matches &= exact_per_frame_matches(
            frames, scheduled_frames, "random_depth_draw"
        )

        if first_reference_frames is None:
            first_reference_frames = frames
            first_reference_meta = metadata
        else:
            reference_controls_match &= bool(
                np.array_equal(
                    first_reference_frames["random_depth_draw"],
                    frames["random_depth_draw"],
                )
            )
            for key in ("scene", "global_seed", "stride", "patches_per_frame"):
                reference_controls_match &= (
                    first_reference_meta.get(key) == metadata.get(key)
                )

    checks = {
        "scheduled strategy recorded": (
            scheduled_meta.get("centroid_selection_strategy")
            == "SCHEDULED_FIXED_RANDOM"
        ),
        "scheduled metadata matches expected command": schedule == args.expect_schedule,
        "pure-reference controls and random depths agree": reference_controls_match,
        "scheduled controls match pure references": all(
            scheduled_meta.get(key) == first_reference_meta.get(key)
            for key in ("scene", "global_seed", "stride", "patches_per_frame")
        ),
        "scheduled random-depth draws match pure references": bool(
            np.all(depth_matches)
        ),
        "scheduled Patch hashes match the selected pure streams": bool(
            np.all(patch_matches)
        ),
    }

    print(f"Scheduled trace: {scheduled_dir}")
    print(
        "Schedule: "
        + ",".join(f"{start}:{seed}" for start, seed in schedule)
    )
    for seed, (run_dir, _, _) in sorted(references.items()):
        print(f"Pure reference seed {seed}: {run_dir}")

    for phase_index, (start_frame, seed) in enumerate(schedule):
        end_frame = (
            schedule[phase_index + 1][0] - 1
            if phase_index + 1 < len(schedule)
            else None
        )
        selected = frame_ids >= start_frame
        if end_frame is not None:
            selected &= frame_ids <= end_frame
        if not np.any(selected):
            raise ValueError(
                f"Schedule phase starting at frame {start_frame} has no trace frames"
            )
        print(
            f"Phase {phase_index + 1}: frames {start_frame}-"
            f"{end_frame if end_frame is not None else 'end'}, seed={seed}, "
            f"count={int(selected.sum())}, first mismatch="
            f"{first_bad_frame(frame_ids[selected], patch_matches[selected])}"
        )

    print(
        "First random-depth mismatch: "
        f"{first_bad_frame(frame_ids, depth_matches)}"
    )
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {label}")
    if not all(checks.values()):
        raise SystemExit("Scheduled Patch validation failed")
    print("PASS: scheduled Patch sequence is correctly aligned")


if __name__ == "__main__":
    main()
