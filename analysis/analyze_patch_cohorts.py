#!/usr/bin/env python3
"""Localize confidence/correlation disagreement by source-frame Patch cohort.

This is an exploratory follow-up to the preregistered mechanism comparison. It
uses already-recorded per-edge traces, treats each matched run pair as the
replication unit, and reports whether the same source-frame cohorts separate in
the same direction across repeats. It does not modify or reinterpret BA weights.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare_mechanism_repeats import (
    patch_signature,
    validate_patch_signature,
    validate_repeat_metadata,
)
from compare_mechanism_trace import (
    DEFAULT_CALIBRATION_EPSILON,
    add_preregistered_edge_metrics,
    collector_files_unchanged,
    first_keyframe_divergence,
    first_pre_switch_patch_mismatch,
    load_trace,
    validate_metadata,
    write_csv,
)


METRIC_DEFINITIONS = {
    "overconfidence_risk": (
        "weight_mean / (corr_abs_mean * (1 - corr_entropy) + epsilon)"
    ),
    "log_overconfidence_disagreement": (
        "log(weight_mean + weight_epsilon) - "
        "log(corr_abs_mean * (1 - corr_entropy) + epsilon)"
    ),
}


def enriched_edges(edges, epsilon, weight_epsilon):
    output = add_preregistered_edge_metrics(edges, epsilon)
    concentration = output["corr_concentration"].astype(np.float64)
    confidence = output["weight_mean"].astype(np.float64)
    output["log_overconfidence_disagreement"] = (
        np.log(confidence + weight_epsilon)
        - np.log(concentration + epsilon)
    )
    return output


def collect_patch_observations(
    updates,
    edges,
    metric,
    analysis_start,
    analysis_end,
    source_start,
    source_end,
):
    required = ("source_input_frame", "patch_index", metric)
    missing = [name for name in required if name not in edges]
    if missing:
        raise ValueError("Mechanism edge trace lacks: " + ", ".join(missing))
    offsets = updates.get("edge_offset")
    if offsets is None or int(offsets[-1]) != len(edges[metric]):
        raise ValueError("Mechanism edge offsets do not align with edge values")

    patch_values = defaultdict(list)
    patch_update_frames = defaultdict(list)
    timeline_values = defaultdict(list)
    for update_index, update_frame in enumerate(updates["frame_id"]):
        update_frame = int(update_frame)
        if update_frame < analysis_start or update_frame > analysis_end:
            continue
        start = int(offsets[update_index])
        end = int(offsets[update_index + 1])
        sources = edges["source_input_frame"][start:end].astype(np.int64)
        patches = edges["patch_index"][start:end].astype(np.int64)
        values = edges[metric][start:end].astype(np.float64)
        selected = (
            (sources >= source_start)
            & (sources <= source_end)
            & np.isfinite(values)
        )
        for source, patch, value in zip(
            sources[selected], patches[selected], values[selected]
        ):
            key = (int(source), int(patch))
            patch_values[key].append(float(value))
            patch_update_frames[key].append(update_frame)
            timeline_values[(int(source), update_frame)].append(float(value))

    return patch_values, patch_update_frames, timeline_values


def summarize_run(
    patch_values,
    patch_update_frames,
    timeline_values,
    min_update_frames_per_patch,
):
    patch_rows = []
    cohort_patch_values = defaultdict(list)
    for (source_frame, patch_index), values_list in sorted(patch_values.items()):
        values = np.asarray(values_list, dtype=np.float64)
        update_frames = patch_update_frames[(source_frame, patch_index)]
        distinct_update_frames = sorted(set(update_frames))
        if len(distinct_update_frames) < min_update_frames_per_patch:
            continue
        median = float(np.median(values))
        patch_rows.append(
            {
                "source_input_frame": source_frame,
                "patch_index": patch_index,
                "num_edge_observations": int(len(values)),
                "num_distinct_update_frames": int(len(distinct_update_frames)),
                "first_update_frame": int(distinct_update_frames[0]),
                "last_update_frame": int(distinct_update_frames[-1]),
                "risk_median": median,
                "risk_q90": float(np.quantile(values, 0.90)),
            }
        )
        cohort_patch_values[source_frame].append(median)

    cohort_rows = {}
    for source_frame, values_list in sorted(cohort_patch_values.items()):
        values = np.asarray(values_list, dtype=np.float64)
        cohort_rows[source_frame] = {
            "source_input_frame": source_frame,
            "num_eligible_patches": int(len(values)),
            "risk_mean": float(np.mean(values)),
            "risk_median": float(np.median(values)),
            "risk_q90": float(np.quantile(values, 0.90)),
            "risk_q95": float(np.quantile(values, 0.95)),
            "patch_risks": values,
        }

    timeline_rows = {}
    for (source_frame, update_frame), values_list in sorted(timeline_values.items()):
        values = np.asarray(values_list, dtype=np.float64)
        timeline_rows[(source_frame, update_frame)] = {
            "num_edge_observations": int(len(values)),
            "risk_median": float(np.median(values)),
            "risk_q90": float(np.quantile(values, 0.90)),
        }
    return patch_rows, cohort_rows, timeline_rows


def earliest_sustained_positive(frame_differences, sustain):
    frames = sorted(frame_differences)
    for index in range(len(frames) - sustain + 1):
        current = frames[index:index + sustain]
        if any(b - a != 1 for a, b in zip(current, current[1:])):
            continue
        if all(frame_differences[frame] > 0.0 for frame in current):
            return int(current[0])
    return None


def compare_pair_cohorts(
    pair_index,
    reference_cohorts,
    comparison_cohorts,
    reference_timeline,
    comparison_timeline,
    min_patches_per_cohort,
    sustain,
    branch_frame,
):
    rows = []
    timeline_rows = []
    common_sources = sorted(set(reference_cohorts) & set(comparison_cohorts))
    for source_frame in common_sources:
        reference = reference_cohorts[source_frame]
        comparison = comparison_cohorts[source_frame]
        if min(
            reference["num_eligible_patches"],
            comparison["num_eligible_patches"],
        ) < min_patches_per_cohort:
            continue

        reference_values = reference["patch_risks"]
        comparison_values = comparison["patch_risks"]
        reference_q90_threshold = float(np.quantile(reference_values, 0.90))
        reference_tail_fraction = float(
            np.mean(reference_values > reference_q90_threshold)
        )
        comparison_tail_fraction = float(
            np.mean(comparison_values > reference_q90_threshold)
        )

        common_update_frames = sorted(
            frame
            for source, frame in set(reference_timeline) & set(comparison_timeline)
            if source == source_frame
        )
        frame_differences = {}
        for update_frame in common_update_frames:
            reference_current = reference_timeline[(source_frame, update_frame)]
            comparison_current = comparison_timeline[(source_frame, update_frame)]
            difference = (
                comparison_current["risk_median"]
                - reference_current["risk_median"]
            )
            frame_differences[update_frame] = difference
            timeline_rows.append(
                {
                    "pair_index": pair_index,
                    "source_input_frame": source_frame,
                    "update_frame": update_frame,
                    "reference_edge_count": reference_current[
                        "num_edge_observations"
                    ],
                    "comparison_edge_count": comparison_current[
                        "num_edge_observations"
                    ],
                    "reference_risk_median": reference_current["risk_median"],
                    "comparison_risk_median": comparison_current["risk_median"],
                    "risk_median_difference": difference,
                }
            )
        onset = earliest_sustained_positive(frame_differences, sustain)

        reference_median = reference["risk_median"]
        comparison_median = comparison["risk_median"]
        relative_change = (
            comparison_median - reference_median
        ) / max(abs(reference_median), 1e-12)
        rows.append(
            {
                "pair_index": pair_index,
                "source_input_frame": source_frame,
                "reference_num_patches": reference["num_eligible_patches"],
                "comparison_num_patches": comparison["num_eligible_patches"],
                "reference_risk_median": reference_median,
                "comparison_risk_median": comparison_median,
                "risk_median_difference": comparison_median - reference_median,
                "risk_median_relative_change": relative_change,
                "reference_risk_q90": reference["risk_q90"],
                "comparison_risk_q90": comparison["risk_q90"],
                "reference_q90_threshold": reference_q90_threshold,
                "reference_tail_fraction": reference_tail_fraction,
                "comparison_tail_fraction": comparison_tail_fraction,
                "tail_fraction_excess": (
                    comparison_tail_fraction - reference_tail_fraction
                ),
                "first_sustained_higher_frame": onset,
                "lead_to_keyframe_divergence": (
                    None
                    if onset is None or branch_frame is None
                    else int(branch_frame - onset)
                ),
                "keyframe_divergence_frame": branch_frame,
            }
        )
    return rows, timeline_rows


def aggregate_repeats(pair_rows, num_pairs):
    by_source = defaultdict(list)
    for row in pair_rows:
        by_source[row["source_input_frame"]].append(row)

    summaries = []
    for source_frame, rows in sorted(by_source.items()):
        relative_changes = np.asarray(
            [row["risk_median_relative_change"] for row in rows],
            dtype=np.float64,
        )
        tail_excesses = np.asarray(
            [row["tail_fraction_excess"] for row in rows], dtype=np.float64
        )
        onsets = [
            row["first_sustained_higher_frame"]
            for row in rows
            if row["first_sustained_higher_frame"] is not None
        ]
        leads = [
            row["lead_to_keyframe_divergence"]
            for row in rows
            if row["lead_to_keyframe_divergence"] is not None
        ]
        positive_pairs = int(np.sum(relative_changes > 0.0))
        summaries.append(
            {
                "source_input_frame": source_frame,
                "num_pairs": len(rows),
                "present_in_all_pairs": len(rows) == num_pairs,
                "higher_risk_pairs": positive_pairs,
                "higher_risk_fraction": positive_pairs / len(rows),
                "consistent_higher_risk": (
                    len(rows) == num_pairs and positive_pairs == num_pairs
                ),
                "median_relative_change": float(np.median(relative_changes)),
                "minimum_relative_change": float(np.min(relative_changes)),
                "maximum_relative_change": float(np.max(relative_changes)),
                "median_tail_fraction_excess": float(np.median(tail_excesses)),
                "median_first_sustained_higher_frame": (
                    None if not onsets else float(np.median(onsets))
                ),
                "median_lead_to_keyframe_divergence": (
                    None if not leads else float(np.median(leads))
                ),
            }
        )
    return summaries


def plot_cohort_effects(path, aggregate_rows, pair_rows, maximum_sources=10):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    selected_sources = sorted(
        row["source_input_frame"] for row in aggregate_rows[:maximum_sources]
    )
    if not selected_sources:
        return False

    figure, axis = plt.subplots(figsize=(11, 5))
    for source_frame in selected_sources:
        rows = [
            row for row in pair_rows
            if row["source_input_frame"] == source_frame
        ]
        axis.scatter(
            [source_frame] * len(rows),
            [100.0 * row["risk_median_relative_change"] for row in rows],
            alpha=0.75,
        )
    medians = {
        row["source_input_frame"]: 100.0 * row["median_relative_change"]
        for row in aggregate_rows
        if row["source_input_frame"] in selected_sources
    }
    axis.plot(
        selected_sources,
        [medians[source] for source in selected_sources],
        color="black",
        marker="D",
        linewidth=1.2,
        label="repeat median",
    )
    axis.axhline(0.0, color="gray", linewidth=1)
    axis.set_xlabel("source input frame")
    axis.set_ylabel("comparison risk change (%)")
    axis.set_title("Source-frame Patch cohort disagreement across repeats")
    axis.grid(alpha=0.25)
    axis.legend()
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
        help="Matched healthy/bad trace pair; repeat for every replication",
    )
    parser.add_argument("--analysis_start", type=int, default=65)
    parser.add_argument("--analysis_end", type=int, default=108)
    parser.add_argument("--source_start", type=int, default=None)
    parser.add_argument("--source_end", type=int, default=None)
    parser.add_argument("--sustain", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_CALIBRATION_EPSILON)
    parser.add_argument("--weight_epsilon", type=float, default=1e-6)
    parser.add_argument(
        "--metric",
        choices=tuple(METRIC_DEFINITIONS),
        default="overconfidence_risk",
    )
    parser.add_argument("--min_update_frames_per_patch", type=int, default=3)
    parser.add_argument("--min_patches_per_cohort", type=int, default=24)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    if args.analysis_start < 0 or args.analysis_end < args.analysis_start:
        raise ValueError("Invalid inclusive analysis frame range")
    if args.sustain < 1:
        raise ValueError("--sustain must be positive")
    if args.epsilon <= 0 or args.weight_epsilon <= 0:
        raise ValueError("Risk epsilons must be positive")
    if args.min_update_frames_per_patch < 1:
        raise ValueError("--min_update_frames_per_patch must be positive")
    if args.min_patches_per_cohort < 1:
        raise ValueError("--min_patches_per_cohort must be positive")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {output_dir}. "
            "Use a new directory to preserve the earlier analysis."
        )

    resolved_pairs = [
        (
            str(Path(reference).expanduser().resolve()),
            str(Path(comparison).expanduser().resolve()),
        )
        for reference, comparison in args.pair
    ]
    if len({reference for reference, _ in resolved_pairs}) != len(resolved_pairs):
        raise ValueError("Each pair must use a distinct reference trace")
    if len({comparison for _, comparison in resolved_pairs}) != len(resolved_pairs):
        raise ValueError("Each pair must use a distinct comparison trace")

    all_patch_rows = []
    all_pair_rows = []
    all_timeline_rows = []
    pair_summaries = []
    baseline_control = None
    effective_source_start = args.source_start
    effective_source_end = (
        args.analysis_end if args.source_end is None else args.source_end
    )

    for pair_index, (reference_path, comparison_path) in enumerate(
        resolved_pairs, start=1
    ):
        (
            reference_dir,
            reference_meta,
            reference_frames,
            reference_updates,
            reference_edges,
            reference_events,
        ) = load_trace(reference_path)
        (
            comparison_dir,
            comparison_meta,
            comparison_frames,
            comparison_updates,
            comparison_edges,
            comparison_events,
        ) = load_trace(comparison_path)
        validate_metadata(reference_meta, comparison_meta)
        if reference_meta.get("corr_weight_calibration") or comparison_meta.get(
            "corr_weight_calibration"
        ):
            raise ValueError(
                "Cohort localization requires uncalibrated baseline traces"
            )
        unchanged = collector_files_unchanged(
            reference_meta.get("git_commit"), comparison_meta.get("git_commit")
        )
        if unchanged is False:
            raise ValueError(
                f"Pair {pair_index}: mechanism collector files differ"
            )
        switch_frame = int(reference_meta["patch_switch_frame"])
        if effective_source_start is None:
            effective_source_start = switch_frame
        if effective_source_start < switch_frame:
            raise ValueError("--source_start must not precede the Patch switch")
        if effective_source_end < effective_source_start:
            raise ValueError("--source_end must not precede --source_start")
        mismatch = first_pre_switch_patch_mismatch(
            reference_frames, comparison_frames, switch_frame
        )
        if mismatch is not None:
            raise ValueError(
                f"Pair {pair_index}: pre-switch Patch mismatch at frame {mismatch}"
            )
        branch_frame = first_keyframe_divergence(
            reference_events, comparison_events, switch_frame
        )
        causal_end = args.analysis_end
        if branch_frame is not None and branch_frame <= causal_end:
            causal_end = branch_frame - 1
        if causal_end < args.analysis_start:
            raise ValueError(f"Pair {pair_index}: no pre-divergence window remains")

        current_control = {
            "reference_metadata": reference_meta,
            "comparison_metadata": comparison_meta,
            "reference_patch_signature": patch_signature(reference_frames),
            "comparison_patch_signature": patch_signature(comparison_frames),
        }
        if baseline_control is None:
            baseline_control = current_control
        else:
            validate_repeat_metadata(
                baseline_control["reference_metadata"],
                current_control["reference_metadata"],
                "reference",
            )
            validate_repeat_metadata(
                baseline_control["comparison_metadata"],
                current_control["comparison_metadata"],
                "comparison",
            )
            validate_patch_signature(
                baseline_control["reference_patch_signature"],
                current_control["reference_patch_signature"],
                "reference",
            )
            validate_patch_signature(
                baseline_control["comparison_patch_signature"],
                current_control["comparison_patch_signature"],
                "comparison",
            )

        reference_enriched = enriched_edges(
            reference_edges, args.epsilon, args.weight_epsilon
        )
        comparison_enriched = enriched_edges(
            comparison_edges, args.epsilon, args.weight_epsilon
        )
        run_summaries = []
        for condition, updates, edges in (
            ("reference", reference_updates, reference_enriched),
            ("comparison", comparison_updates, comparison_enriched),
        ):
            observations = collect_patch_observations(
                updates,
                edges,
                args.metric,
                args.analysis_start,
                causal_end,
                effective_source_start,
                effective_source_end,
            )
            patch_rows, cohort_rows, timeline_rows = summarize_run(
                *observations,
                min_update_frames_per_patch=args.min_update_frames_per_patch,
            )
            for row in patch_rows:
                all_patch_rows.append(
                    {"pair_index": pair_index, "condition": condition, **row}
                )
            run_summaries.append((cohort_rows, timeline_rows))

        pair_rows, timeline_rows = compare_pair_cohorts(
            pair_index,
            run_summaries[0][0],
            run_summaries[1][0],
            run_summaries[0][1],
            run_summaries[1][1],
            args.min_patches_per_cohort,
            args.sustain,
            branch_frame,
        )
        if not pair_rows:
            raise ValueError(
                f"Pair {pair_index}: no source cohort passed the data thresholds"
            )
        all_pair_rows.extend(pair_rows)
        all_timeline_rows.extend(timeline_rows)
        pair_summaries.append(
            {
                "pair_index": pair_index,
                "reference_trace": str(reference_dir),
                "comparison_trace": str(comparison_dir),
                "reference_ate_rmse_m": reference_meta.get("ate_rmse_m"),
                "comparison_ate_rmse_m": comparison_meta.get("ate_rmse_m"),
                "switch_frame": switch_frame,
                "causal_end": causal_end,
                "keyframe_divergence_frame": branch_frame,
                "collector_files_unchanged": unchanged,
            }
        )

    aggregate_rows = aggregate_repeats(all_pair_rows, len(resolved_pairs))
    effect_ranking = sorted(
        aggregate_rows,
        key=lambda row: (
            row["consistent_higher_risk"],
            row["higher_risk_fraction"],
            row["median_relative_change"],
        ),
        reverse=True,
    )
    earliest_consistent = sorted(
        [row for row in aggregate_rows if row["consistent_higher_risk"]],
        key=lambda row: row["source_input_frame"],
    )
    tail_ranking = sorted(
        aggregate_rows,
        key=lambda row: row["median_tail_fraction_excess"],
        reverse=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "patch_risk_by_run.csv",
        all_patch_rows,
        tuple(all_patch_rows[0]),
    )
    write_csv(
        output_dir / "cohort_effect_by_pair.csv",
        all_pair_rows,
        tuple(all_pair_rows[0]),
    )
    write_csv(
        output_dir / "cohort_timeline_by_pair.csv",
        all_timeline_rows,
        tuple(all_timeline_rows[0]),
    )
    write_csv(
        output_dir / "cohort_repeat_summary.csv",
        aggregate_rows,
        tuple(aggregate_rows[0]),
    )
    plot_created = plot_cohort_effects(
        output_dir / "cohort_repeat_effects.png",
        effect_ranking,
        all_pair_rows,
    )
    summary = {
        "analysis_role": "exploratory source-frame Patch cohort localization",
        "warning": (
            "The risk score is an internal diagnostic, not a calibrated "
            "probability or a BA replacement weight. Later source cohorts may "
            "reflect accumulated state divergence, so effect magnitude alone "
            "does not establish that a cohort was the initial cause."
        ),
        "metric": args.metric,
        "metric_formula": METRIC_DEFINITIONS[args.metric],
        "epsilon": args.epsilon,
        "weight_epsilon": args.weight_epsilon,
        "num_pairs": len(resolved_pairs),
        "analysis_start": args.analysis_start,
        "analysis_end": args.analysis_end,
        "source_start": effective_source_start,
        "source_end": effective_source_end,
        "sustain_frames": args.sustain,
        "min_update_frames_per_patch": args.min_update_frames_per_patch,
        "min_patches_per_cohort": args.min_patches_per_cohort,
        "pairs": pair_summaries,
        "source_cohorts_by_frame": aggregate_rows,
        "source_cohorts_by_effect": effect_ranking,
        "earliest_consistent_source_cohorts": earliest_consistent,
        "source_cohorts_by_tail_excess": tail_ranking,
        "plot_created": plot_created,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Matched repeat pairs: {len(resolved_pairs)}")
    print(f"Metric: {args.metric}")
    print(
        f"Analysis frames: {args.analysis_start}-{args.analysis_end}; "
        f"source cohorts: {effective_source_start}-{effective_source_end}"
    )
    print("\nEarliest consistently higher-risk source cohorts:")
    for rank, row in enumerate(earliest_consistent[:10], start=1):
        print(
            f"{rank:2d}. source={row['source_input_frame']}, "
            f"higher={row['higher_risk_pairs']}/{row['num_pairs']}, "
            f"median-change={row['median_relative_change']:+.1%}, "
            f"tail-excess={row['median_tail_fraction_excess']:+.1%}, "
            f"first={row['median_first_sustained_higher_frame']}, "
            f"consistent={row['consistent_higher_risk']}"
        )
    print("\nLargest repeat-median tail-fraction excess:")
    for rank, row in enumerate(tail_ranking[:10], start=1):
        print(
            f"{rank:2d}. source={row['source_input_frame']}, "
            f"tail-excess={row['median_tail_fraction_excess']:+.1%}, "
            f"median-change={row['median_relative_change']:+.1%}, "
            f"higher={row['higher_risk_pairs']}/{row['num_pairs']}"
        )
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
