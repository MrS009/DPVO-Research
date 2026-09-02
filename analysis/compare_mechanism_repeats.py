#!/usr/bin/env python3
"""Aggregate preregistered DPVO mechanism metrics across paired repeats.

Each ``--pair`` supplies a reference trace (for example 17->17) and its
matched comparison trace (17->16).  The script treats the run pair as the
statistical unit, checks the experimental controls, and applies a fixed gate
before recommending that the project move from mechanism discovery to an
algorithm prototype.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np

from compare_mechanism_trace import (
    DEFAULT_CALIBRATION_EPSILON,
    DEFAULT_SENSITIVITY_EPSILONS,
    PREREGISTERED_CANDIDATES,
    add_post_switch_patch_summaries,
    add_preregistered_edge_metrics,
    align_updates,
    collector_files_unchanged,
    epsilon_sensitivity_diagnostics,
    first_keyframe_divergence,
    first_pre_switch_patch_mismatch,
    load_trace,
    preregistered_diagnostics,
    validate_metadata,
    write_csv,
)


MINIMUM_REPEAT_PAIRS = 3
MINIMUM_MEDIAN_DIRECTION_FRACTION = 0.75


def validate_repeat_metadata(baseline, current, role):
    """Ensure every repeated pair represents the same experimental condition."""
    keys = (
        "scene",
        "global_seed",
        "init_patch_seed",
        "post_patch_seed",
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
        (key, baseline.get(key), current.get(key))
        for key in keys
        if baseline.get(key) != current.get(key)
    ]
    if mismatches:
        detail = "; ".join(f"{key}: {a!r} != {b!r}" for key, a, b in mismatches)
        raise ValueError(f"Repeated {role} trace metadata mismatch: {detail}")

    unchanged = collector_files_unchanged(
        baseline.get("git_commit"), current.get("git_commit")
    )
    if unchanged is False:
        raise ValueError(
            f"DPVO mechanism data-collection files changed between repeated {role} traces"
        )


def patch_signature(frames):
    return {
        int(frame): str(coord_hash)
        for frame, coord_hash in zip(frames["frame_id"], frames["coord_hash"])
    }


def validate_patch_signature(baseline, current, role):
    if baseline != current:
        differing = sorted(
            frame
            for frame in set(baseline) | set(current)
            if baseline.get(frame) != current.get(frame)
        )
        example = differing[0] if differing else None
        raise ValueError(
            f"Repeated {role} Patch stream differs; first mismatching frame: {example}"
        )


def analyze_pair(
    pair_index,
    reference_path,
    comparison_path,
    analysis_start,
    analysis_end,
    sustain,
    epsilon,
    sensitivity_epsilons,
):
    ref_dir, ref_meta, ref_frames, ref_updates, ref_edges, ref_events = load_trace(
        reference_path
    )
    cmp_dir, cmp_meta, cmp_frames, cmp_updates, cmp_edges, cmp_events = load_trace(
        comparison_path
    )
    validate_metadata(ref_meta, cmp_meta)
    unchanged = collector_files_unchanged(
        ref_meta.get("git_commit"), cmp_meta.get("git_commit")
    )
    if unchanged is False:
        raise ValueError(
            f"Pair {pair_index}: DPVO data-collection files differ between traces"
        )

    switch_frame = int(ref_meta["patch_switch_frame"])
    patch_mismatch = first_pre_switch_patch_mismatch(
        ref_frames, cmp_frames, switch_frame
    )
    if patch_mismatch is not None:
        raise ValueError(
            f"Pair {pair_index}: pre-switch Patch mismatch at frame {patch_mismatch}"
        )
    branch_frame = first_keyframe_divergence(
        ref_events, cmp_events, switch_frame
    )
    causal_end = analysis_end
    if branch_frame is not None and branch_frame <= causal_end:
        causal_end = branch_frame - 1
    if causal_end < switch_frame:
        raise ValueError(f"Pair {pair_index}: no causal post-switch window remains")

    derived_fields = (
        "corr_concentration",
        "confidence_over_corr",
        "overconfidence_risk",
    )
    ref_enriched_edges = add_preregistered_edge_metrics(ref_edges, epsilon)
    cmp_enriched_edges = add_preregistered_edge_metrics(cmp_edges, epsilon)
    ref_candidates = add_post_switch_patch_summaries(
        ref_updates,
        ref_enriched_edges,
        switch_frame,
        field_names=derived_fields,
    )
    cmp_candidates = add_post_switch_patch_summaries(
        cmp_updates,
        cmp_enriched_edges,
        switch_frame,
        field_names=derived_fields,
    )
    candidate_fields = [candidate["metric"] for candidate in PREREGISTERED_CANDIDATES]
    aligned = align_updates(
        ref_candidates,
        cmp_candidates,
        candidate_fields,
        analysis_start,
        causal_end,
    )
    candidate_rows, _ = preregistered_diagnostics(
        aligned,
        switch_frame,
        causal_end,
        sustain,
        branch_frame,
    )
    sensitivity_rows = epsilon_sensitivity_diagnostics(
        ref_updates,
        ref_edges,
        cmp_updates,
        cmp_edges,
        switch_frame,
        analysis_start,
        causal_end,
        sustain,
        branch_frame,
        sensitivity_epsilons,
    )

    common = {
        "pair_index": pair_index,
        "reference_trace": str(ref_dir),
        "comparison_trace": str(cmp_dir),
        "reference_ate_rmse_m": ref_meta.get("ate_rmse_m"),
        "comparison_ate_rmse_m": cmp_meta.get("ate_rmse_m"),
        "comparison_ate_worse": bool(
            float(cmp_meta.get("ate_rmse_m", math.nan))
            > float(ref_meta.get("ate_rmse_m", math.nan))
        ),
        "switch_frame": switch_frame,
        "first_keyframe_decision_divergence": branch_frame,
        "causal_end": causal_end,
        "collector_files_unchanged": unchanged,
    }
    long_rows = [{**common, **row} for row in candidate_rows]
    sensitivity_long_rows = [
        {
            "pair_index": pair_index,
            "reference_trace": str(ref_dir),
            "comparison_trace": str(cmp_dir),
            **row,
        }
        for row in sensitivity_rows
    ]
    control = {
        "reference_metadata": ref_meta,
        "comparison_metadata": cmp_meta,
        "reference_patch_signature": patch_signature(ref_frames),
        "comparison_patch_signature": patch_signature(cmp_frames),
    }

    del ref_enriched_edges, cmp_enriched_edges, ref_edges, cmp_edges
    gc.collect()
    return common, long_rows, sensitivity_long_rows, control


def aggregate_candidates(pair_rows):
    summaries = []
    for candidate in PREREGISTERED_CANDIDATES:
        rows = [
            row for row in pair_rows if row["metric"] == candidate["metric"]
        ]
        effects = np.asarray(
            [row["expected_relative_effect"] for row in rows], dtype=np.float64
        )
        fractions = np.asarray(
            [row["expected_direction_fraction"] for row in rows], dtype=np.float64
        )
        onsets_before_branch = [
            row["first_sustained_direction_frame"] is not None
            and (
                row["first_keyframe_decision_divergence"] is None
                or row["first_sustained_direction_frame"]
                < row["first_keyframe_decision_divergence"]
            )
            for row in rows
        ]
        enough_pairs = len(rows) >= MINIMUM_REPEAT_PAIRS
        all_expected_sign = bool(np.all(effects > 0.0))
        median_fraction = float(np.median(fractions))
        all_early = bool(all(onsets_before_branch))
        gate_pass = bool(
            enough_pairs
            and all_expected_sign
            and median_fraction >= MINIMUM_MEDIAN_DIRECTION_FRACTION
            and all_early
        )
        valid_onsets = [
            row["first_sustained_direction_frame"]
            for row in rows
            if row["first_sustained_direction_frame"] is not None
        ]
        valid_leads = [
            row["lead_to_branch_frames"]
            for row in rows
            if row["lead_to_branch_frames"] is not None
        ]
        summaries.append(
            {
                **candidate,
                "num_pairs": len(rows),
                "expected_sign_pairs": int(np.sum(effects > 0.0)),
                "all_pairs_expected_sign": all_expected_sign,
                "median_expected_relative_effect": float(np.median(effects)),
                "minimum_expected_relative_effect": float(np.min(effects)),
                "median_expected_direction_fraction": median_fraction,
                "minimum_expected_direction_fraction": float(np.min(fractions)),
                "median_first_sustained_direction_frame": (
                    None if not valid_onsets else float(np.median(valid_onsets))
                ),
                "median_lead_to_branch_frames": (
                    None if not valid_leads else float(np.median(valid_leads))
                ),
                "all_onsets_before_branch": all_early,
                "minimum_pairs_pass": enough_pairs,
                "candidate_gate_pass": gate_pass,
            }
        )
    return summaries


def plot_repeat_effects(path, pair_rows):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), squeeze=False)
    for axis, candidate in zip(axes.flat, PREREGISTERED_CANDIDATES):
        rows = [
            row for row in pair_rows if row["metric"] == candidate["metric"]
        ]
        pair_indices = [row["pair_index"] for row in rows]
        effects = [100.0 * row["expected_relative_effect"] for row in rows]
        axis.axhline(0.0, color="black", linewidth=1)
        axis.plot(pair_indices, effects, marker="o", linewidth=1.5)
        axis.set_title(candidate["short_name"].replace("_", " "), fontsize=10)
        axis.set_xlabel("paired repeat")
        axis.set_ylabel("expected-direction effect (%)")
        axis.set_xticks(pair_indices)
        axis.grid(alpha=0.25)
    figure.suptitle("Preregistered mechanism effects across paired repeats")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("REFERENCE_TRACE", "COMPARISON_TRACE"),
        required=True,
        help="Matched reference/comparison trace pair; repeat this option",
    )
    parser.add_argument("--analysis_start", type=int, default=60)
    parser.add_argument("--analysis_end", type=int, default=108)
    parser.add_argument("--sustain", type=int, default=3)
    parser.add_argument(
        "--calibration_epsilon", type=float, default=DEFAULT_CALIBRATION_EPSILON
    )
    parser.add_argument(
        "--sensitivity_epsilons",
        type=float,
        nargs="+",
        default=list(DEFAULT_SENSITIVITY_EPSILONS),
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.analysis_start < 0 or args.analysis_end < args.analysis_start:
        raise ValueError("Invalid inclusive analysis frame range")
    if args.sustain < 1:
        raise ValueError("--sustain must be positive")
    if args.calibration_epsilon <= 0:
        raise ValueError("--calibration_epsilon must be positive")
    if any(epsilon <= 0 for epsilon in args.sensitivity_epsilons):
        raise ValueError("--sensitivity_epsilons must all be positive")

    resolved_pairs = [
        (
            str(Path(reference).expanduser().resolve()),
            str(Path(comparison).expanduser().resolve()),
        )
        for reference, comparison in args.pair
    ]
    reference_paths = [reference for reference, _ in resolved_pairs]
    comparison_paths = [comparison for _, comparison in resolved_pairs]
    if len(set(reference_paths)) != len(reference_paths):
        raise ValueError(
            "Each paired repeat must use a distinct reference trace directory"
        )
    if len(set(comparison_paths)) != len(comparison_paths):
        raise ValueError(
            "Each paired repeat must use a distinct comparison trace directory"
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory already contains files: {output_dir}. "
            "Use a new directory or pass --overwrite."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    pair_common = []
    pair_rows = []
    sensitivity_rows = []
    baseline_control = None
    for pair_index, (reference_path, comparison_path) in enumerate(
        resolved_pairs, start=1
    ):
        common, current_rows, current_sensitivity, control = analyze_pair(
            pair_index,
            reference_path,
            comparison_path,
            args.analysis_start,
            args.analysis_end,
            args.sustain,
            args.calibration_epsilon,
            args.sensitivity_epsilons,
        )
        if baseline_control is None:
            baseline_control = control
        else:
            validate_repeat_metadata(
                baseline_control["reference_metadata"],
                control["reference_metadata"],
                "reference",
            )
            validate_repeat_metadata(
                baseline_control["comparison_metadata"],
                control["comparison_metadata"],
                "comparison",
            )
            validate_patch_signature(
                baseline_control["reference_patch_signature"],
                control["reference_patch_signature"],
                "reference",
            )
            validate_patch_signature(
                baseline_control["comparison_patch_signature"],
                control["comparison_patch_signature"],
                "comparison",
            )
        pair_common.append(common)
        pair_rows.extend(current_rows)
        sensitivity_rows.extend(current_sensitivity)

    aggregate_rows = aggregate_candidates(pair_rows)
    all_comparison_ate_worse = all(
        row["comparison_ate_worse"] for row in pair_common
    )
    primary_pass = any(
        row["role"] == "primary" and row["candidate_gate_pass"]
        for row in aggregate_rows
    )
    supporting_pass_count = sum(
        row["role"] == "supporting" and row["candidate_gate_pass"]
        for row in aggregate_rows
    )
    algorithm_stage_ready = bool(
        len(pair_common) >= MINIMUM_REPEAT_PAIRS
        and all_comparison_ate_worse
        and primary_pass
        and supporting_pass_count >= 1
    )

    write_csv(
        output_dir / "repeat_pair_candidates.csv",
        pair_rows,
        tuple(pair_rows[0].keys()),
    )
    write_csv(
        output_dir / "repeat_candidate_summary.csv",
        aggregate_rows,
        tuple(aggregate_rows[0].keys()),
    )
    write_csv(
        output_dir / "epsilon_sensitivity_by_pair.csv",
        sensitivity_rows,
        tuple(sensitivity_rows[0].keys()),
    )
    plot_created = plot_repeat_effects(
        output_dir / "repeat_candidate_effects.png", pair_rows
    )
    summary = {
        "num_pairs": len(pair_common),
        "minimum_required_pairs": MINIMUM_REPEAT_PAIRS,
        "analysis_start": args.analysis_start,
        "analysis_end": args.analysis_end,
        "sustain_frames": args.sustain,
        "calibration_epsilon": args.calibration_epsilon,
        "sensitivity_epsilons": args.sensitivity_epsilons,
        "all_comparison_ate_worse": all_comparison_ate_worse,
        "primary_candidate_pass": primary_pass,
        "supporting_candidates_pass_count": supporting_pass_count,
        "algorithm_stage_ready": algorithm_stage_ready,
        "gate_definition": {
            "outcome": "comparison ATE is worse in every matched pair",
            "candidate": (
                f"at least {MINIMUM_REPEAT_PAIRS} pairs; expected median direction "
                "in every pair; median framewise direction fraction at least "
                f"{MINIMUM_MEDIAN_DIRECTION_FRACTION:.0%}; all sustained onsets "
                "precede graph-decision divergence"
            ),
            "overall": "primary candidate plus at least one supporting candidate",
        },
        "pairs": pair_common,
        "candidate_summary": aggregate_rows,
        "plot_created": plot_created,
    }
    with (output_dir / "repeat_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Paired repeats: {len(pair_common)} / {MINIMUM_REPEAT_PAIRS} required")
    print(f"Comparison ATE worse in every pair: {all_comparison_ate_worse}")
    print("\nPreregistered repeat gate:")
    for row in aggregate_rows:
        print(
            f"- {row['short_name']}: sign={row['expected_sign_pairs']}/"
            f"{row['num_pairs']}, median-effect="
            f"{row['median_expected_relative_effect']:+.1%}, "
            f"median-frame-consistency="
            f"{row['median_expected_direction_fraction']:.1%}, "
            f"gate={row['candidate_gate_pass']}"
        )
    print(f"\nREADY FOR ALGORITHM PROTOTYPE: {algorithm_stage_ready}")
    if len(pair_common) < MINIMUM_REPEAT_PAIRS:
        print(
            f"Need {MINIMUM_REPEAT_PAIRS - len(pair_common)} more matched pair(s) "
            "before the repeat gate can pass."
        )
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
