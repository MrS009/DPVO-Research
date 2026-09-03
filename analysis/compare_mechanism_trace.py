#!/usr/bin/env python3
"""Compare two DPVO mechanism traces before their graph decisions diverge.

The script is intended for discovery experiments such as 17->17 versus 17->16.
It aligns update summaries by input frame, estimates the pre-switch observer/run
noise from the shared initialization interval, and ranks metrics that separate
persistently after the Patch stream switches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import numpy as np


NON_CANDIDATE_FIELDS = {
    "frame_id",
    "update_index",
    "edge_offset",
    "ba_mode",
}

_EDGE_ANALYSIS_EXCLUSIONS = {
    "update_index",
    "ii",
    "jj",
    "kk",
    "source_input_frame",
    "target_input_frame",
    "patch_index",
    "patch_x",
    "patch_y",
}


DEFAULT_CALIBRATION_EPSILON = 1e-3
DEFAULT_SENSITIVITY_EPSILONS = (1e-4, 1e-3, 1e-2)
PREREGISTERED_CANDIDATES = (
    {
        "metric": "post_patch_corr_concentration_median",
        "short_name": "correlation_concentration",
        "expected_direction": "lower",
        "role": "supporting",
        "formula": "median_post_patch(corr_abs_mean * (1 - corr_entropy))",
        "interpretation": "lower means weaker or flatter correlation evidence",
    },
    {
        "metric": "post_patch_confidence_over_corr_median",
        "short_name": "confidence_over_correlation",
        "expected_direction": "higher",
        "role": "supporting",
        "formula": "median_post_patch(weight_mean / (corr_abs_mean + epsilon))",
        "interpretation": "higher means confidence is large relative to correlation magnitude",
    },
    {
        "metric": "post_patch_overconfidence_risk_median",
        "short_name": "overconfidence_risk",
        "expected_direction": "higher",
        "role": "primary",
        "formula": "median_post_patch(weight_mean / (corr_concentration + epsilon))",
        "interpretation": "higher means confidence is large relative to concentrated evidence",
    },
)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_trace(path_text: str):
    run_dir = Path(path_text).expanduser().resolve()
    required = (
        run_dir / "metadata.json",
        run_dir / "frames.npz",
        run_dir / "mechanism_updates.npz",
        run_dir / "mechanism_edges.npz",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing mechanism-trace files: " + ", ".join(missing))

    metadata = load_json(run_dir / "metadata.json")
    if metadata.get("status") != "complete":
        raise ValueError(f"Trace is not complete: {run_dir}")

    with np.load(run_dir / "frames.npz", allow_pickle=False) as data:
        frames = {name: data[name] for name in data.files}
    with np.load(run_dir / "mechanism_updates.npz", allow_pickle=False) as data:
        updates = {name: data[name] for name in data.files}
    with np.load(run_dir / "mechanism_edges.npz", allow_pickle=False) as data:
        edges = {name: data[name] for name in data.files}

    if updates.get("frame_id", np.empty(0)).size == 0:
        raise ValueError(f"Mechanism trace contains no updates: {run_dir}")

    events = load_jsonl(run_dir / "events.jsonl")
    return run_dir, metadata, frames, updates, edges, events


def validate_metadata(reference, comparison):
    keys = (
        "scene",
        "global_seed",
        "init_patch_seed",
        "patch_switch_frame",
        "stride",
        "backend_thresh",
        "centroid_selection_strategy",
        "patches_per_frame",
        "corr_weight_calibration",
        "corr_weight_calibration_strength",
        "corr_weight_calibration_eps",
        "corr_weight_calibration_min_scale",
        "corr_weight_calibration_start_frame",
        "corr_weight_calibration_preserve_total",
        "mechanism_trace_start",
        "mechanism_trace_end",
        "git_branch",
    )
    mismatches = [
        (key, reference.get(key), comparison.get(key))
        for key in keys
        if reference.get(key) != comparison.get(key)
    ]
    if mismatches:
        detail = "; ".join(f"{key}: {a!r} != {b!r}" for key, a, b in mismatches)
        raise ValueError(f"Trace metadata mismatch: {detail}")
    dirty_runs = [
        label
        for label, metadata in (
            ("reference", reference),
            ("comparison", comparison),
        )
        if metadata.get("git_tracked_files_dirty") is not False
    ]
    if dirty_runs:
        raise ValueError(
            "Tracked source files were dirty or their state was unknown for: "
            + ", ".join(dirty_runs)
        )


def _normalized_patch_schedule(metadata, label):
    """Return validated ``(start_frame, seed)`` entries from trace metadata."""
    raw_schedule = metadata.get("patch_seed_schedule")
    if raw_schedule is None:
        return None
    if not isinstance(raw_schedule, list) or not raw_schedule:
        raise ValueError(f"{label} Patch seed schedule must be a non-empty list")

    schedule = []
    for index, entry in enumerate(raw_schedule):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{label} Patch seed schedule entry {index} must be an object"
            )
        try:
            start_frame = int(entry["start_frame"])
            seed = int(entry["seed"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid {label} Patch seed schedule entry {index}: {entry!r}"
            ) from error
        schedule.append((start_frame, seed))

    starts = [start for start, _ in schedule]
    if starts[0] != 0:
        raise ValueError(f"{label} Patch seed schedule must start at frame 0")
    if any(start < 0 for start in starts):
        raise ValueError(f"{label} Patch seed schedule frames must be non-negative")
    if any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError(
            f"{label} Patch seed schedule frames must be strictly increasing"
        )
    return schedule


def _schedule_seed_at(schedule, frame):
    seed = schedule[0][1]
    for start_frame, candidate_seed in schedule[1:]:
        if start_frame > frame:
            break
        seed = candidate_seed
    return seed


def resolve_switch_frame(reference, comparison, explicit_switch_frame=None):
    """Resolve the first frame at which the compared Patch streams differ.

    Older HYBRID_FIXED_RANDOM traces store one ``patch_switch_frame``. Newer
    SCHEDULED_FIXED_RANDOM traces store piecewise seed schedules instead. An
    explicit command-line value has priority and is useful for intentional
    comparisons that do not change Patch seeds.
    """
    if explicit_switch_frame is not None:
        if explicit_switch_frame < 0:
            raise ValueError("--switch_frame must be non-negative")
        return int(explicit_switch_frame), "command line"

    reference_switch = reference.get("patch_switch_frame")
    comparison_switch = comparison.get("patch_switch_frame")
    if reference_switch is not None or comparison_switch is not None:
        if reference_switch is None or comparison_switch is None:
            raise ValueError(
                "Only one trace defines patch_switch_frame; pass --switch_frame"
            )
        if int(reference_switch) != int(comparison_switch):
            raise ValueError(
                "Trace patch_switch_frame values differ; pass --switch_frame "
                "to select the intended comparison boundary"
            )
        return int(reference_switch), "hybrid metadata"

    reference_schedule = _normalized_patch_schedule(reference, "reference")
    comparison_schedule = _normalized_patch_schedule(comparison, "comparison")
    if reference_schedule is None or comparison_schedule is None:
        raise ValueError(
            "Unable to infer the Patch comparison boundary; pass --switch_frame"
        )

    change_points = sorted(
        {start for start, _ in reference_schedule}
        | {start for start, _ in comparison_schedule}
    )
    for frame in change_points:
        if _schedule_seed_at(reference_schedule, frame) != _schedule_seed_at(
            comparison_schedule, frame
        ):
            return frame, "scheduled Patch-stream divergence"

    raise ValueError(
        "Patch seed schedules never diverge; pass --switch_frame to select "
        "the intended comparison boundary"
    )


def collector_files_unchanged(reference_commit, comparison_commit):
    """Check whether the code that produced trace tensors changed."""
    if not reference_commit or not comparison_commit:
        return None
    if reference_commit == comparison_commit:
        return True
    repository_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            reference_commit,
            comparison_commit,
            "--",
            "dpvo/dpvo.py",
            "dpvo/confidence_calibration.py",
            "dpvo/research_logger.py",
            "my_evaluate_euroc.py",
        ],
        cwd=repository_root,
        check=False,
    )
    if completed.returncode == 0:
        return True
    if completed.returncode == 1:
        return False
    return None


def first_pre_switch_patch_mismatch(reference, comparison, switch_frame):
    ref_by_frame = {
        int(frame): value
        for frame, value in zip(reference["frame_id"], reference["coord_hash"])
    }
    cmp_by_frame = {
        int(frame): value
        for frame, value in zip(comparison["frame_id"], comparison["coord_hash"])
    }
    for frame in sorted(set(ref_by_frame) & set(cmp_by_frame)):
        if frame >= switch_frame:
            break
        if ref_by_frame[frame] != cmp_by_frame[frame]:
            return frame
    return None


def keyframe_decisions(events):
    return {
        int(event["input_frame_id"]): bool(event["removed"])
        for event in events
        if event.get("event") == "keyframe_decision"
    }


def first_keyframe_divergence(reference_events, comparison_events, start_frame):
    reference = keyframe_decisions(reference_events)
    comparison = keyframe_decisions(comparison_events)
    for frame in sorted(set(reference) & set(comparison)):
        if frame >= start_frame and reference[frame] != comparison[frame]:
            return frame
    return None


def scalar_numeric_fields(updates):
    row_count = len(updates["frame_id"])
    fields = []
    for name, values in updates.items():
        if name in NON_CANDIDATE_FIELDS or values.shape != (row_count,):
            continue
        if values.dtype.kind not in "biuf":
            continue
        if name.startswith("patch_x_") or name.startswith("patch_y_"):
            continue
        fields.append(name)
    return fields


def add_preregistered_edge_metrics(edges, epsilon=DEFAULT_CALIBRATION_EPSILON):
    """Derive direction-fixed correlation/calibration metrics for every edge.

    The entropy stored by the trace collector is normalized to approximately
    [0, 1].  Correlation concentration therefore combines response magnitude
    and sharpness.  The two ratios test whether DPVO confidence remains high
    when its correlation evidence is weak or diffuse.
    """
    if epsilon <= 0:
        raise ValueError("Calibration epsilon must be positive")
    required = ("corr_abs_mean", "corr_entropy", "weight_mean")
    missing = [name for name in required if name not in edges]
    if missing:
        raise ValueError(
            "Mechanism edge trace lacks preregistered metric inputs: "
            + ", ".join(missing)
        )

    corr = edges["corr_abs_mean"].astype(np.float64)
    entropy = np.clip(edges["corr_entropy"].astype(np.float64), 0.0, 1.0)
    confidence = edges["weight_mean"].astype(np.float64)
    concentration = corr * (1.0 - entropy)

    enriched = dict(edges)
    enriched["corr_concentration"] = concentration
    enriched["confidence_over_corr"] = confidence / (corr + epsilon)
    enriched["overconfidence_risk"] = confidence / (concentration + epsilon)
    return enriched


def add_edge_metric_summaries(updates, edges, field_names):
    """Attach all-edge per-update summaries for selected derived metrics."""
    enriched = dict(updates)
    offsets = updates.get("edge_offset")
    if offsets is None:
        raise ValueError("Mechanism trace lacks edge_offset")
    total_edges = len(edges["source_input_frame"])
    if int(offsets[-1]) != total_edges:
        raise ValueError("Mechanism update offsets do not match the edge table")

    update_count = len(updates["frame_id"])
    for name in field_names:
        values = edges.get(name)
        if values is None or values.shape != (total_edges,):
            raise ValueError(f"Invalid edge metric for update summaries: {name}")
        for statistic in ("mean", "median", "q10", "q90"):
            enriched[f"{name}_{statistic}"] = np.full(update_count, np.nan)
        for update_index in range(update_count):
            start = int(offsets[update_index])
            end = int(offsets[update_index + 1])
            current = values[start:end].astype(np.float64)
            current = current[np.isfinite(current)]
            if not current.size:
                continue
            enriched[f"{name}_mean"][update_index] = np.mean(current)
            enriched[f"{name}_median"][update_index] = np.median(current)
            enriched[f"{name}_q10"][update_index] = np.quantile(current, 0.10)
            enriched[f"{name}_q90"][update_index] = np.quantile(current, 0.90)
    return enriched


def add_post_switch_patch_summaries(
    updates,
    edges,
    switch_frame,
    field_names=None,
):
    """Add update summaries for edges sourced from post-switch Patches only."""
    enriched = dict(updates)
    offsets = updates.get("edge_offset")
    source_frames = edges.get("source_input_frame")
    if offsets is None or source_frames is None:
        raise ValueError(
            "Mechanism trace lacks edge_offset or source_input_frame required "
            "for post-switch Patch cohort analysis"
        )
    if int(offsets[-1]) != len(source_frames):
        raise ValueError("Mechanism update offsets do not match the edge table")

    update_count = len(updates["frame_id"])
    total_edges = len(source_frames)
    cohort_count = np.zeros(update_count, dtype=np.int64)
    cohort_fraction = np.zeros(update_count, dtype=np.float64)

    if field_names is None:
        edge_fields = []
        for name, values in edges.items():
            if name in _EDGE_ANALYSIS_EXCLUSIONS:
                continue
            if values.shape != (total_edges,) or values.dtype.kind not in "biuf":
                continue
            edge_fields.append(name)
    else:
        edge_fields = list(field_names)
        invalid = [
            name
            for name in edge_fields
            if name not in edges
            or edges[name].shape != (total_edges,)
            or edges[name].dtype.kind not in "biuf"
        ]
        if invalid:
            raise ValueError(
                "Invalid requested post-switch edge metrics: " + ", ".join(invalid)
            )

    summaries = {
        f"post_patch_{name}_{statistic}": np.full(update_count, np.nan)
        for name in edge_fields
        for statistic in ("mean", "median", "q10", "q90")
    }
    for update_index in range(update_count):
        start = int(offsets[update_index])
        end = int(offsets[update_index + 1])
        selected = source_frames[start:end] >= switch_frame
        cohort_count[update_index] = int(selected.sum())
        cohort_fraction[update_index] = float(selected.mean()) if selected.size else 0.0
        if not np.any(selected):
            continue
        for name in edge_fields:
            values = edges[name][start:end][selected].astype(np.float64)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            summaries[f"post_patch_{name}_mean"][update_index] = np.mean(values)
            summaries[f"post_patch_{name}_median"][update_index] = np.median(values)
            summaries[f"post_patch_{name}_q10"][update_index] = np.quantile(values, 0.10)
            summaries[f"post_patch_{name}_q90"][update_index] = np.quantile(values, 0.90)

    enriched["post_patch_edge_count"] = cohort_count
    enriched["post_patch_edge_fraction"] = cohort_fraction
    enriched.update(summaries)
    return enriched


def add_keyframe_metrics(updates, events):
    """Attach existing keyframe motion diagnostics to their update rows."""
    enriched = dict(updates)
    decisions = {
        int(event["input_frame_id"]): event
        for event in events
        if event.get("event") == "keyframe_decision"
    }
    motion = np.full(len(updates["frame_id"]), np.nan)
    threshold = np.full(len(updates["frame_id"]), np.nan)
    removed = np.full(len(updates["frame_id"]), np.nan)
    for index, frame in enumerate(updates["frame_id"]):
        event = decisions.get(int(frame))
        if event is None:
            continue
        motion[index] = float(event["motion"])
        threshold[index] = float(event["threshold"])
        removed[index] = float(bool(event["removed"]))
    enriched["keyframe_motion"] = motion
    enriched["keyframe_motion_margin"] = motion - threshold
    enriched["keyframe_removed"] = removed
    return enriched


def update_occurrences(frame_ids):
    """Number repeated optimization iterations within each input frame."""
    counts = {}
    occurrences = np.empty(len(frame_ids), dtype=np.int64)
    for index, frame in enumerate(frame_ids):
        frame = int(frame)
        occurrences[index] = counts.get(frame, 0)
        counts[frame] = int(occurrences[index]) + 1
    return occurrences


def align_updates(reference, comparison, fields, start_frame, end_frame):
    reference_frames = reference["frame_id"].astype(np.int64)
    comparison_frames = comparison["frame_id"].astype(np.int64)
    reference_occurrences = update_occurrences(reference_frames)
    comparison_occurrences = update_occurrences(comparison_frames)
    reference_index = {
        (int(frame), int(occurrence)): index
        for index, (frame, occurrence) in enumerate(
            zip(reference_frames, reference_occurrences)
        )
    }
    comparison_index = {
        (int(frame), int(occurrence)): index
        for index, (frame, occurrence) in enumerate(
            zip(comparison_frames, comparison_occurrences)
        )
    }
    common = [
        key
        for key in sorted(set(reference_index) & set(comparison_index))
        if start_frame <= key[0] <= end_frame
    ]
    if not common:
        raise ValueError(
            f"No aligned mechanism updates in inclusive range {start_frame}-{end_frame}"
        )

    aligned = {
        "frame_id": np.asarray([key[0] for key in common], dtype=np.int64),
        "update_in_frame": np.asarray([key[1] for key in common], dtype=np.int64),
    }
    for name in fields:
        aligned[f"{name}__reference"] = np.asarray(
            [reference[name][reference_index[key]] for key in common]
        )
        aligned[f"{name}__comparison"] = np.asarray(
            [comparison[name][comparison_index[key]] for key in common]
        )
    return aligned


def robust_scale(values, magnitude):
    finite = values[np.isfinite(values)]
    if finite.size:
        median = np.median(finite)
        mad = 1.4826 * np.median(np.abs(finite - median))
        standard_deviation = np.std(finite, ddof=1) if finite.size > 1 else 0.0
    else:
        mad = 0.0
        standard_deviation = 0.0
    floor = max(1e-8, 1e-6 * max(float(magnitude), 1.0))
    return max(float(mad), float(standard_deviation), floor)


def earliest_sustained(frames, values, threshold, direction, sustain):
    condition = np.isfinite(values) & (direction * values > threshold)
    for index in range(0, len(frames) - sustain + 1):
        current_frames = frames[index:index + sustain]
        if not np.all(np.diff(current_frames) == 1):
            continue
        if np.all(condition[index:index + sustain]):
            return int(current_frames[0])
    return None


def _paired_frame_values(aligned, metric, start_frame, end_frame):
    """Collapse aligned update occurrences to one median value per frame."""
    frames = aligned["frame_id"].astype(np.int64)
    reference = aligned[f"{metric}__reference"].astype(np.float64)
    comparison = aligned[f"{metric}__comparison"].astype(np.float64)
    selected_frames = np.unique(
        frames[(frames >= start_frame) & (frames <= end_frame)]
    )
    output_frames = []
    output_reference = []
    output_comparison = []
    for frame in selected_frames:
        selected = frames == frame
        ref_values = reference[selected & np.isfinite(reference)]
        cmp_values = comparison[selected & np.isfinite(comparison)]
        if not ref_values.size or not cmp_values.size:
            continue
        output_frames.append(int(frame))
        output_reference.append(float(np.median(ref_values)))
        output_comparison.append(float(np.median(cmp_values)))
    return (
        np.asarray(output_frames, dtype=np.int64),
        np.asarray(output_reference, dtype=np.float64),
        np.asarray(output_comparison, dtype=np.float64),
    )


def summarize_preregistered_metric(
    aligned,
    candidate,
    switch_frame,
    causal_end,
    sustain,
    branch_frame,
):
    metric = candidate["metric"]
    frames, reference, comparison = _paired_frame_values(
        aligned, metric, switch_frame, causal_end
    )
    if len(frames) < sustain:
        raise ValueError(
            f"Insufficient finite frames for preregistered candidate {metric}"
        )

    direction_sign = 1.0 if candidate["expected_direction"] == "higher" else -1.0
    difference = comparison - reference
    expected_effect = direction_sign * difference
    reference_median = float(np.median(reference))
    comparison_median = float(np.median(comparison))
    signed_relative_change = (
        comparison_median - reference_median
    ) / max(abs(reference_median), 1e-12)
    expected_relative_effect = direction_sign * signed_relative_change
    direction_fraction = float(np.mean(expected_effect > 0.0))
    onset = earliest_sustained(
        frames,
        difference,
        threshold=0.0,
        direction=direction_sign,
        sustain=sustain,
    )

    late_start = max(switch_frame, causal_end - 11)
    late = frames >= late_start
    late_reference = float(np.median(reference[late]))
    late_comparison = float(np.median(comparison[late]))
    late_signed_relative_change = (
        late_comparison - late_reference
    ) / max(abs(late_reference), 1e-12)
    return {
        **candidate,
        "num_frames": int(len(frames)),
        "reference_median": reference_median,
        "comparison_median": comparison_median,
        "signed_relative_change": signed_relative_change,
        "expected_relative_effect": expected_relative_effect,
        "expected_direction_fraction": direction_fraction,
        "first_sustained_direction_frame": onset,
        "lead_to_branch_frames": (
            None if onset is None or branch_frame is None else int(branch_frame - onset)
        ),
        "late_window_start": int(late_start),
        "late_reference_median": late_reference,
        "late_comparison_median": late_comparison,
        "late_signed_relative_change": late_signed_relative_change,
        "late_expected_relative_effect": direction_sign * late_signed_relative_change,
        "single_pair_direction_pass": bool(
            expected_relative_effect > 0.0
            and direction_fraction >= 0.75
            and onset is not None
        ),
    }


def preregistered_diagnostics(
    aligned,
    switch_frame,
    causal_end,
    sustain,
    branch_frame,
):
    rows = [
        summarize_preregistered_metric(
            aligned,
            candidate,
            switch_frame,
            causal_end,
            sustain,
            branch_frame,
        )
        for candidate in PREREGISTERED_CANDIDATES
    ]

    timeline = []
    series = {}
    for candidate in PREREGISTERED_CANDIDATES:
        metric = candidate["metric"]
        frames, reference, comparison = _paired_frame_values(
            aligned, metric, switch_frame, causal_end
        )
        series[metric] = {
            int(frame): (float(ref_value), float(cmp_value))
            for frame, ref_value, cmp_value in zip(frames, reference, comparison)
        }
    common_frames = sorted(
        set.intersection(*(set(values) for values in series.values()))
    )
    for frame in common_frames:
        row = {"frame_id": frame}
        for candidate in PREREGISTERED_CANDIDATES:
            metric = candidate["metric"]
            ref_value, cmp_value = series[metric][frame]
            row[f"{candidate['short_name']}__reference"] = ref_value
            row[f"{candidate['short_name']}__comparison"] = cmp_value
            row[f"{candidate['short_name']}__difference"] = cmp_value - ref_value
        timeline.append(row)
    return rows, timeline


def summarize_post_patch_edge_values(updates, edges, switch_frame, values):
    """Return one post-switch-cohort median per recorded optimizer update."""
    offsets = updates["edge_offset"]
    source_frames = edges["source_input_frame"]
    if values.shape != source_frames.shape or int(offsets[-1]) != len(values):
        raise ValueError("Edge values do not align with mechanism trace offsets")
    medians = np.full(len(updates["frame_id"]), np.nan)
    for update_index in range(len(medians)):
        start = int(offsets[update_index])
        end = int(offsets[update_index + 1])
        selected = source_frames[start:end] >= switch_frame
        current = values[start:end][selected]
        current = current[np.isfinite(current)]
        if current.size:
            medians[update_index] = np.median(current)
    return medians


def epsilon_sensitivity_diagnostics(
    reference_updates,
    reference_edges,
    comparison_updates,
    comparison_edges,
    switch_frame,
    analysis_start,
    causal_end,
    sustain,
    branch_frame,
    epsilons,
):
    """Evaluate both ratio metrics without selecting epsilon from the outcome."""
    rows = []
    for epsilon in epsilons:
        if epsilon <= 0:
            raise ValueError("All sensitivity epsilons must be positive")
        per_run = []
        for updates, edges in (
            (reference_updates, reference_edges),
            (comparison_updates, comparison_edges),
        ):
            corr = edges["corr_abs_mean"].astype(np.float64)
            entropy = np.clip(edges["corr_entropy"].astype(np.float64), 0.0, 1.0)
            confidence = edges["weight_mean"].astype(np.float64)
            concentration = corr * (1.0 - entropy)
            per_run.append(
                {
                    "post_patch_confidence_over_corr_median":
                        summarize_post_patch_edge_values(
                            updates, edges, switch_frame, confidence / (corr + epsilon)
                        ),
                    "post_patch_overconfidence_risk_median":
                        summarize_post_patch_edge_values(
                            updates,
                            edges,
                            switch_frame,
                            confidence / (concentration + epsilon),
                        ),
                }
            )

        for candidate in PREREGISTERED_CANDIDATES[1:]:
            metric = candidate["metric"]
            ref_temp = {
                "frame_id": reference_updates["frame_id"],
                metric: per_run[0][metric],
            }
            cmp_temp = {
                "frame_id": comparison_updates["frame_id"],
                metric: per_run[1][metric],
            }
            aligned = align_updates(
                ref_temp,
                cmp_temp,
                [metric],
                analysis_start,
                causal_end,
            )
            result = summarize_preregistered_metric(
                aligned,
                candidate,
                switch_frame,
                causal_end,
                sustain,
                branch_frame,
            )
            result["epsilon"] = float(epsilon)
            rows.append(result)
    return rows


def rank_metrics(aligned, fields, switch_frame, analysis_end, sustain):
    frames = aligned["frame_id"]
    baseline_mask = frames < switch_frame
    analysis_mask = (frames >= switch_frame) & (frames <= analysis_end)
    if baseline_mask.sum() < 2:
        raise ValueError("At least two aligned pre-switch updates are required")
    if analysis_mask.sum() < sustain:
        raise ValueError("Analysis window is shorter than the sustain requirement")

    ranking = []
    for name in fields:
        reference = aligned[f"{name}__reference"].astype(np.float64)
        comparison = aligned[f"{name}__comparison"].astype(np.float64)
        difference = comparison - reference
        finite_baseline = difference[baseline_mask & np.isfinite(difference)]
        finite_analysis = difference[analysis_mask & np.isfinite(difference)]
        finite_reference = reference[analysis_mask & np.isfinite(reference)]
        if finite_analysis.size < sustain:
            continue

        magnitude = np.median(np.abs(finite_reference)) if finite_reference.size else 1.0
        if finite_baseline.size >= 2:
            baseline_center = float(np.median(finite_baseline))
            scale = robust_scale(finite_baseline - baseline_center, magnitude)
            scale_source = "paired_pre_switch_difference"
        elif name.startswith("post_patch_") and finite_reference.size >= sustain:
            baseline_center = 0.0
            reference_center = float(np.median(finite_reference))
            scale = robust_scale(finite_reference - reference_center, magnitude)
            scale_source = "reference_post_switch_variation"
        else:
            continue
        adjusted = difference - baseline_center
        analysis_adjusted = adjusted[analysis_mask]
        separation = float(np.nanmedian(analysis_adjusted))
        direction = 1.0 if separation >= 0 else -1.0
        standardized = separation / scale
        persistence = float(
            np.mean(
                np.isfinite(analysis_adjusted)
                & (direction * analysis_adjusted > 3.0 * scale)
            )
        )
        relative = abs(separation) / max(float(magnitude), 1e-8)
        first_frame = earliest_sustained(
            frames[analysis_mask],
            analysis_adjusted,
            3.0 * scale,
            direction,
            sustain,
        )
        score = min(abs(standardized), 100.0) * persistence * math.log1p(relative)
        ranking.append(
            {
                "metric": name,
                "score": score,
                "median_separation": separation,
                "baseline_center": baseline_center,
                "baseline_scale": scale,
                "scale_source": scale_source,
                "standardized_separation": standardized,
                "relative_separation": relative,
                "persistence_fraction": persistence,
                "first_sustained_frame": first_frame,
            }
        )
    return sorted(ranking, key=lambda row: row["score"], reverse=True)


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_update_metrics(path, aligned, fields):
    columns = ["frame_id", "update_in_frame"]
    for name in fields:
        columns.extend(
            (f"{name}__reference", f"{name}__comparison", f"{name}__difference")
        )
    rows = []
    for index, frame in enumerate(aligned["frame_id"]):
        row = {
            "frame_id": int(frame),
            "update_in_frame": int(aligned["update_in_frame"][index]),
        }
        for name in fields:
            reference = float(aligned[f"{name}__reference"][index])
            comparison = float(aligned[f"{name}__comparison"][index])
            row[f"{name}__reference"] = reference
            row[f"{name}__comparison"] = comparison
            row[f"{name}__difference"] = comparison - reference
        rows.append(row)
    write_csv(path, rows, columns)


def plot_top_metrics(path, aligned, ranking, switch_frame, branch_frame):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    selected = ranking[:12]
    if not selected:
        return False
    columns = 3
    rows = math.ceil(len(selected) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(15, 3.5 * rows), squeeze=False)
    frames = aligned["frame_id"]
    for axis, record in zip(axes.flat, selected):
        name = record["metric"]
        axis.plot(frames, aligned[f"{name}__reference"], label="reference", linewidth=1.5)
        axis.plot(frames, aligned[f"{name}__comparison"], label="comparison", linewidth=1.5)
        axis.axvline(switch_frame, color="black", linestyle="--", linewidth=1)
        if branch_frame is not None:
            axis.axvline(branch_frame, color="red", linestyle=":", linewidth=1)
        axis.set_title(name, fontsize=9)
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(selected):]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return True


def plot_preregistered_candidates(
    path,
    aligned,
    switch_frame,
    causal_end,
    branch_frame,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    figure, axes = plt.subplots(
        len(PREREGISTERED_CANDIDATES),
        1,
        figsize=(12, 9),
        sharex=True,
        squeeze=False,
    )
    for axis, candidate in zip(axes.flat, PREREGISTERED_CANDIDATES):
        metric = candidate["metric"]
        frames, reference, comparison = _paired_frame_values(
            aligned, metric, switch_frame, causal_end
        )
        axis.plot(frames, reference, label="reference", linewidth=1.7)
        axis.plot(frames, comparison, label="comparison", linewidth=1.7)
        axis.axvline(switch_frame, color="black", linestyle="--", linewidth=1)
        if branch_frame is not None:
            axis.axvline(branch_frame, color="red", linestyle=":", linewidth=1)
        axis.set_ylabel(candidate["short_name"].replace("_", "\n"), fontsize=8)
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].set_xlabel("input frame")
    figure.suptitle("Preregistered post-switch Patch diagnostics")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_trace", help="Reference mechanism-trace directory")
    parser.add_argument("comparison_trace", help="Comparison mechanism-trace directory")
    parser.add_argument("--analysis_start", type=int, default=60)
    parser.add_argument("--analysis_end", type=int, default=108)
    parser.add_argument(
        "--switch_frame",
        type=int,
        default=None,
        help=(
            "Patch comparison boundary. If omitted, infer it from hybrid "
            "metadata or the first divergence between Patch seed schedules."
        ),
    )
    parser.add_argument("--sustain", type=int, default=3)
    parser.add_argument(
        "--calibration_epsilon",
        type=float,
        default=DEFAULT_CALIBRATION_EPSILON,
        help="Fixed epsilon for confidence/evidence ratios (default: 1e-3)",
    )
    parser.add_argument(
        "--sensitivity_epsilons",
        type=float,
        nargs="+",
        default=list(DEFAULT_SENSITIVITY_EPSILONS),
        help="Epsilons reported in the preregistered sensitivity table",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.analysis_start < 0 or args.analysis_end < args.analysis_start:
        raise ValueError("Invalid inclusive analysis frame range")
    if args.sustain < 1:
        raise ValueError("--sustain must be positive")
    if args.calibration_epsilon <= 0:
        raise ValueError("--calibration_epsilon must be positive")
    if not args.sensitivity_epsilons or any(
        epsilon <= 0 for epsilon in args.sensitivity_epsilons
    ):
        raise ValueError("--sensitivity_epsilons must all be positive")

    ref_dir, ref_meta, ref_frames, ref_updates, ref_edges, ref_events = load_trace(
        args.reference_trace
    )
    cmp_dir, cmp_meta, cmp_frames, cmp_updates, cmp_edges, cmp_events = load_trace(
        args.comparison_trace
    )
    validate_metadata(ref_meta, cmp_meta)
    collector_unchanged = collector_files_unchanged(
        ref_meta.get("git_commit"), cmp_meta.get("git_commit")
    )
    if collector_unchanged is False:
        raise ValueError(
            "DPVO mechanism data-collection files changed between trace commits"
        )
    if collector_unchanged is None:
        print(
            "WARNING: unable to verify collector files between trace commits."
        )
    elif ref_meta.get("git_commit") != cmp_meta.get("git_commit"):
        print(
            "PASS: trace commits differ, but DPVO data-collection files are identical."
        )

    switch_frame, switch_frame_source = resolve_switch_frame(
        ref_meta, cmp_meta, args.switch_frame
    )
    ref_edges_enriched = add_preregistered_edge_metrics(
        ref_edges, args.calibration_epsilon
    )
    cmp_edges_enriched = add_preregistered_edge_metrics(
        cmp_edges, args.calibration_epsilon
    )
    derived_edge_fields = (
        "corr_concentration",
        "confidence_over_corr",
        "overconfidence_risk",
    )
    ref_updates = add_edge_metric_summaries(
        ref_updates, ref_edges_enriched, derived_edge_fields
    )
    cmp_updates = add_edge_metric_summaries(
        cmp_updates, cmp_edges_enriched, derived_edge_fields
    )
    ref_updates = add_post_switch_patch_summaries(
        ref_updates, ref_edges_enriched, switch_frame
    )
    cmp_updates = add_post_switch_patch_summaries(
        cmp_updates, cmp_edges_enriched, switch_frame
    )
    ref_updates = add_keyframe_metrics(ref_updates, ref_events)
    cmp_updates = add_keyframe_metrics(cmp_updates, cmp_events)
    patch_mismatch = first_pre_switch_patch_mismatch(
        ref_frames, cmp_frames, switch_frame
    )
    if patch_mismatch is not None:
        raise ValueError(f"Pre-switch Patch mismatch at input frame {patch_mismatch}")

    branch_frame = first_keyframe_divergence(ref_events, cmp_events, switch_frame)
    causal_end = args.analysis_end
    if branch_frame is not None and branch_frame <= causal_end:
        causal_end = branch_frame - 1
        print(
            "WARNING: keyframe decisions diverge inside the requested window; "
            f"ranking is restricted to frames through {causal_end}."
        )
    if causal_end < switch_frame:
        raise ValueError("No post-switch frames remain before keyframe divergence")

    ref_fields = set(scalar_numeric_fields(ref_updates))
    cmp_fields = set(scalar_numeric_fields(cmp_updates))
    fields = sorted(ref_fields & cmp_fields)
    if not fields:
        raise ValueError("Traces have no shared scalar mechanism metrics")

    aligned = align_updates(
        ref_updates,
        cmp_updates,
        fields,
        args.analysis_start,
        args.analysis_end,
    )
    ranking = rank_metrics(
        aligned,
        fields,
        switch_frame,
        causal_end,
        args.sustain,
    )
    candidate_rows, candidate_timeline = preregistered_diagnostics(
        aligned,
        switch_frame,
        causal_end,
        args.sustain,
        branch_frame,
    )
    sensitivity_rows = epsilon_sensitivity_diagnostics(
        ref_updates,
        ref_edges,
        cmp_updates,
        cmp_edges,
        switch_frame,
        args.analysis_start,
        causal_end,
        args.sustain,
        branch_frame,
        args.sensitivity_epsilons,
    )

    default_output = cmp_dir / f"comparison_vs_{ref_dir.name}"
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else default_output
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory already contains files: {output_dir}. "
            "Use a new directory or pass --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    ranking_fields = (
        "metric",
        "score",
        "median_separation",
        "baseline_center",
        "baseline_scale",
        "scale_source",
        "standardized_separation",
        "relative_separation",
        "persistence_fraction",
        "first_sustained_frame",
    )
    write_csv(output_dir / "metric_ranking.csv", ranking, ranking_fields)
    write_update_metrics(output_dir / "update_metrics.csv", aligned, fields)
    candidate_fields = tuple(candidate_rows[0].keys())
    write_csv(
        output_dir / "preregistered_candidates.csv",
        candidate_rows,
        candidate_fields,
    )
    timeline_fields = tuple(candidate_timeline[0].keys())
    write_csv(
        output_dir / "candidate_timeline.csv",
        candidate_timeline,
        timeline_fields,
    )
    sensitivity_fields = tuple(sensitivity_rows[0].keys())
    write_csv(
        output_dir / "epsilon_sensitivity.csv",
        sensitivity_rows,
        sensitivity_fields,
    )
    plot_created = plot_top_metrics(
        output_dir / "top_metrics.png",
        aligned,
        ranking,
        switch_frame,
        branch_frame,
    )
    candidate_plot_created = plot_preregistered_candidates(
        output_dir / "preregistered_candidates.png",
        aligned,
        switch_frame,
        causal_end,
        branch_frame,
    )

    summary = {
        "reference_trace": str(ref_dir),
        "comparison_trace": str(cmp_dir),
        "reference_ate_rmse_m": ref_meta.get("ate_rmse_m"),
        "comparison_ate_rmse_m": cmp_meta.get("ate_rmse_m"),
        "reference_git_commit": ref_meta.get("git_commit"),
        "comparison_git_commit": cmp_meta.get("git_commit"),
        "collector_files_unchanged": collector_unchanged,
        "switch_frame": switch_frame,
        "switch_frame_source": switch_frame_source,
        "first_pre_switch_patch_mismatch": patch_mismatch,
        "first_keyframe_decision_divergence": branch_frame,
        "requested_analysis_start": args.analysis_start,
        "requested_analysis_end": args.analysis_end,
        "causal_ranking_end": causal_end,
        "sustain_frames": args.sustain,
        "calibration_epsilon": args.calibration_epsilon,
        "sensitivity_epsilons": args.sensitivity_epsilons,
        "num_aligned_updates": int(len(aligned["frame_id"])),
        "num_aligned_frames": int(len(np.unique(aligned["frame_id"]))),
        "num_candidate_metrics": len(ranking),
        "plot_created": plot_created,
        "candidate_plot_created": candidate_plot_created,
        "preregistered_candidates": candidate_rows,
        "epsilon_sensitivity": sensitivity_rows,
        "top_metrics": ranking[:20],
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Reference: {ref_dir}")
    print(f"Comparison: {cmp_dir}")
    print(f"Patch switch frame: {switch_frame} ({switch_frame_source})")
    print(f"First pre-switch Patch mismatch: {patch_mismatch}")
    print(f"First keyframe-decision divergence: {branch_frame}")
    print(f"Causal ranking window: {switch_frame}-{causal_end}")
    print(f"Aligned updates: {len(aligned['frame_id'])}")
    print(f"Aligned input frames: {len(np.unique(aligned['frame_id']))}")
    print(f"Candidate metrics: {len(ranking)}")
    print("\nPreregistered candidate diagnostics:")
    for record in candidate_rows:
        print(
            f"- {record['short_name']}: "
            f"change={record['signed_relative_change']:+.1%}, "
            f"expected-direction frames="
            f"{record['expected_direction_fraction']:.1%}, "
            f"first={record['first_sustained_direction_frame']}, "
            f"lead={record['lead_to_branch_frames']}, "
            f"direction-pass={record['single_pair_direction_pass']}"
        )
    print("\nTop candidate metrics:")
    for index, record in enumerate(ranking[:15], start=1):
        first = record["first_sustained_frame"]
        lead = None if first is None or branch_frame is None else branch_frame - first
        print(
            f"{index:2d}. {record['metric']}: "
            f"score={record['score']:.4g}, "
            f"z={record['standardized_separation']:.4g}, "
            f"persistence={record['persistence_fraction']:.1%}, "
            f"first={first}, lead={lead}"
        )
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
