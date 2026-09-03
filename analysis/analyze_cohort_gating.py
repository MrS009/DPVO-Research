#!/usr/bin/env python3
"""Summarize how Patch-cohort maturity gating changes BA confidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


REQUIRED_EDGE_FIELDS = (
    "source_input_frame",
    "cohort_age",
    "cohort_gate_scale",
    "weight_mean",
    "pre_cohort_weight_mean",
    "effective_weight_mean",
)


def load_trace(trace_dir: str):
    path = Path(trace_dir).expanduser().resolve()
    metadata_path = path / "metadata.json"
    updates_path = path / "mechanism_updates.npz"
    edges_path = path / "mechanism_edges.npz"
    for required in (metadata_path, updates_path, edges_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing cohort-gating trace file: {required}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    with np.load(updates_path) as archive:
        updates = {name: archive[name] for name in archive.files}
    with np.load(edges_path) as archive:
        edges = {name: archive[name] for name in archive.files}
    missing = [name for name in REQUIRED_EDGE_FIELDS if name not in edges]
    if missing:
        raise ValueError(
            f"Trace {path} lacks cohort-gating edge fields: {', '.join(missing)}"
        )
    offsets = updates.get("edge_offset")
    if offsets is None or len(offsets) != len(updates["frame_id"]) + 1:
        raise ValueError(f"Invalid mechanism edge offsets in {path}")
    if int(offsets[-1]) != len(edges["weight_mean"]):
        raise ValueError(f"Mechanism update/edge rows are not aligned in {path}")
    return path, metadata, updates, edges


def finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def summarize_trace(path, metadata, updates, edges, analysis_start, analysis_end):
    timeline = defaultdict(lambda: defaultdict(list))
    selected_edges = 0
    selected_gate_values = []
    selected_pre_cohort_weights = []
    selected_effective_weights = []
    for update_index, frame_value in enumerate(updates["frame_id"]):
        frame_id = int(frame_value)
        if frame_id < analysis_start or frame_id > analysis_end:
            continue
        start = int(updates["edge_offset"][update_index])
        end = int(updates["edge_offset"][update_index + 1])
        selected_edges += end - start
        selected_gate_values.append(edges["cohort_gate_scale"][start:end])
        selected_pre_cohort_weights.append(
            edges["pre_cohort_weight_mean"][start:end]
        )
        selected_effective_weights.append(
            edges["effective_weight_mean"][start:end]
        )
        sources = edges["source_input_frame"][start:end].astype(np.int64)
        for local_index, source_frame in enumerate(sources):
            row = timeline[(frame_id, int(source_frame))]
            edge_index = start + local_index
            for name in REQUIRED_EDGE_FIELDS[1:]:
                row[name].append(edges[name][edge_index])

    timeline_rows = []
    for (frame_id, source_frame), values in sorted(timeline.items()):
        raw = np.asarray(values["weight_mean"], dtype=np.float64)
        pre = np.asarray(values["pre_cohort_weight_mean"], dtype=np.float64)
        effective = np.asarray(values["effective_weight_mean"], dtype=np.float64)
        pre_sum = float(np.nansum(pre))
        suppressed = float(np.nansum(np.maximum(pre - effective, 0.0)))
        timeline_rows.append(
            {
                "run_id": metadata.get("run_id", path.name),
                "update_frame": frame_id,
                "source_input_frame": source_frame,
                "num_edges": len(raw),
                "cohort_age_mean": finite_mean(values["cohort_age"]),
                "gate_scale_mean": finite_mean(values["cohort_gate_scale"]),
                "gate_scale_min": float(np.nanmin(values["cohort_gate_scale"])),
                "raw_weight_mean": finite_mean(raw),
                "pre_cohort_weight_mean": finite_mean(pre),
                "effective_weight_mean": finite_mean(effective),
                "suppressed_confidence_fraction": (
                    suppressed / pre_sum if pre_sum > 0.0 else 0.0
                ),
            }
        )

    if not timeline_rows:
        raise ValueError(
            f"Trace {path} has no mechanism updates in frame interval "
            f"{analysis_start}-{analysis_end}"
        )

    active_mask = np.asarray(
        updates.get("cohort_gating_active", np.zeros(len(updates["frame_id"])))
    ).astype(bool)
    frame_mask = (
        (updates["frame_id"].astype(np.int64) >= analysis_start)
        & (updates["frame_id"].astype(np.int64) <= analysis_end)
    )
    gate_values = np.concatenate(selected_gate_values).astype(np.float64)
    pre_cohort_weights = np.concatenate(selected_pre_cohort_weights).astype(
        np.float64
    )
    effective_weights = np.concatenate(selected_effective_weights).astype(
        np.float64
    )
    finite_weight_mask = np.isfinite(pre_cohort_weights) & np.isfinite(
        effective_weights
    )
    pre_cohort_total = float(np.sum(pre_cohort_weights[finite_weight_mask]))
    suppressed_total = float(
        np.sum(
            np.maximum(
                pre_cohort_weights[finite_weight_mask]
                - effective_weights[finite_weight_mask],
                0.0,
            )
        )
    )
    run_row = {
        "run_id": metadata.get("run_id", path.name),
        "trace_dir": str(path),
        "ate_rmse_m": metadata.get("ate_rmse_m"),
        "patch_cohort_gating": metadata.get("patch_cohort_gating"),
        "patch_cohort_gating_mode": metadata.get("patch_cohort_gating_mode"),
        "patch_cohort_gating_warmup_updates": metadata.get(
            "patch_cohort_gating_warmup_updates"
        ),
        "patch_cohort_gating_initial_scale": metadata.get(
            "patch_cohort_gating_initial_scale"
        ),
        "patch_cohort_gating_start_frame": metadata.get(
            "patch_cohort_gating_start_frame"
        ),
        "analysis_start": analysis_start,
        "analysis_end": analysis_end,
        "selected_updates": int(frame_mask.sum()),
        "gating_active_updates": int((frame_mask & active_mask).sum()),
        "selected_edges": int(selected_edges),
        "mean_gate_scale": finite_mean(gate_values),
        "suppressed_confidence_fraction": (
            suppressed_total / pre_cohort_total
            if pre_cohort_total > 0.0
            else 0.0
        ),
    }
    return run_row, timeline_rows


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "trace_dirs",
        nargs="+",
        help="One or more mechanism-trace directories produced by the new code",
    )
    parser.add_argument("--analysis_start", type=int, default=65)
    parser.add_argument("--analysis_end", type=int, default=108)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    if args.analysis_start < 0 or args.analysis_end < args.analysis_start:
        raise ValueError("Invalid analysis frame interval")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Analysis directory already contains data: {output_dir}. "
            "Use a new --output_dir to avoid overwriting an earlier analysis."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    run_rows = []
    timeline_rows = []
    for trace_dir in args.trace_dirs:
        loaded = load_trace(trace_dir)
        run_row, rows = summarize_trace(
            *loaded, args.analysis_start, args.analysis_end
        )
        run_rows.append(run_row)
        timeline_rows.extend(rows)

    write_csv(output_dir / "run_summary.csv", run_rows)
    write_csv(output_dir / "cohort_timeline.csv", timeline_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(run_rows, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")

    for row in run_rows:
        print(
            f"{row['run_id']}: ATE={row['ate_rmse_m']}, "
            f"active_updates={row['gating_active_updates']}, "
            f"mean_gate={row['mean_gate_scale']:.4f}, "
            "mean_suppressed_confidence="
            f"{100.0 * row['suppressed_confidence_fraction']:.2f}%"
        )
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
