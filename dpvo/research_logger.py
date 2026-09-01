"""Lightweight tracing utilities for DPVO research experiments.

The logger intentionally buffers records in memory and writes them once at the
end of a run. This avoids per-frame filesystem I/O in the tracking loop. It is
only constructed when tracing is explicitly enabled by an evaluation script.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


TRACE_SCHEMA_VERSION = 1


def _json_default(value: Any):
    """Convert common NumPy/PyTorch values to JSON-compatible objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class PatchTraceLogger:
    """Collect per-input-frame patch traces and graph events.

    Tensor values are copied to CPU memory when a record is created. This is
    deliberately simple and robust for the initial mechanism-analysis stage.
    It may introduce a CUDA synchronization point, so tracing must stay disabled
    for benchmark runs used to report final performance.
    """

    def __init__(
        self,
        trace_root: str,
        run_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        if not run_id or not run_id.strip():
            raise ValueError("run_id must be a non-empty string when tracing is enabled")

        self.run_id = run_id.strip()
        self.run_dir = Path(trace_root).expanduser().resolve() / self.run_id

        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise FileExistsError(
                f"Trace directory already contains data: {self.run_dir}. "
                "Use a new --run_id to avoid overwriting an earlier run."
            )

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.frames = []
        self.events = []
        self.metadata: Dict[str, Any] = {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "status": "running",
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }

        if torch.cuda.is_available():
            self.metadata["gpu_name"] = torch.cuda.get_device_name(torch.cuda.current_device())

        self.update_metadata(metadata or {})
        self._write_metadata()

    def update_metadata(self, values: Dict[str, Any]):
        self.metadata.update(values)

    def _write_metadata(self):
        path = self.run_dir / "metadata.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(
                self.metadata,
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=_json_default,
            )
            handle.write("\n")

    @staticmethod
    def _as_float_numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().float().cpu().contiguous().numpy()

    def record_patch_frame(
        self,
        *,
        frame_id: int,
        timestamp: float,
        graph_n_before: int,
        initialized_before: bool,
        coords_feature: torch.Tensor,
        random_depth_draw: torch.Tensor,
        assigned_depth: torch.Tensor,
        feature_scale: float,
    ) -> int:
        """Record all sampled patches before motion gating or keyframe removal."""
        coords_feature_np = self._as_float_numpy(coords_feature)
        random_depth_np = self._as_float_numpy(random_depth_draw)
        assigned_depth_np = self._as_float_numpy(assigned_depth)

        # Matches Patchifier's image sampling convention used for patch colors.
        coords_pixel_np = feature_scale * (coords_feature_np + 0.5)
        coord_hash = hashlib.sha256(coords_feature_np.tobytes()).hexdigest()

        self.frames.append(
            {
                "frame_id": int(frame_id),
                "timestamp": float(timestamp),
                "graph_n_before": int(graph_n_before),
                "initialized_before": bool(initialized_before),
                "coords_feature": coords_feature_np,
                "coords_pixel": coords_pixel_np,
                "random_depth_draw": random_depth_np,
                "assigned_depth": assigned_depth_np,
                "coord_hash": coord_hash,
                "accepted": None,
                "motion_probe": np.nan,
                "graph_n_after": -1,
                "graph_m_after": -1,
                "active_edges_after": -1,
                "latest_pose": np.full(7, np.nan, dtype=np.float32),
            }
        )
        return len(self.frames) - 1

    def mark_frame_result(
        self,
        record_index: int,
        *,
        accepted: bool,
        motion_probe: Optional[float],
        graph_n_after: int,
        graph_m_after: int,
        active_edges_after: int,
        latest_pose: Optional[torch.Tensor],
    ):
        record = self.frames[record_index]
        record["accepted"] = bool(accepted)
        record["motion_probe"] = (
            float(motion_probe) if motion_probe is not None else np.nan
        )
        record["graph_n_after"] = int(graph_n_after)
        record["graph_m_after"] = int(graph_m_after)
        record["active_edges_after"] = int(active_edges_after)

        if latest_pose is not None:
            pose = self._as_float_numpy(latest_pose).reshape(-1)
            if pose.shape != (7,):
                raise ValueError(f"Expected a 7D pose, got shape {pose.shape}")
            record["latest_pose"] = pose

    def record_keyframe_decision(self, **event: Any):
        payload = {"event": "keyframe_decision", **event}
        self.events.append(payload)

    def finalize(self, extra_metadata: Optional[Dict[str, Any]] = None):
        if extra_metadata:
            self.update_metadata(extra_metadata)

        if not self.frames:
            raise RuntimeError("Cannot finalize an empty patch trace")

        arrays = {
            "frame_id": np.asarray([x["frame_id"] for x in self.frames], dtype=np.int64),
            "timestamp": np.asarray([x["timestamp"] for x in self.frames], dtype=np.float64),
            "graph_n_before": np.asarray(
                [x["graph_n_before"] for x in self.frames], dtype=np.int64
            ),
            "initialized_before": np.asarray(
                [x["initialized_before"] for x in self.frames], dtype=np.bool_
            ),
            "coords_feature": np.stack([x["coords_feature"] for x in self.frames]),
            "coords_pixel": np.stack([x["coords_pixel"] for x in self.frames]),
            "random_depth_draw": np.stack(
                [x["random_depth_draw"] for x in self.frames]
            ),
            "assigned_depth": np.stack([x["assigned_depth"] for x in self.frames]),
            "coord_hash": np.asarray([x["coord_hash"] for x in self.frames], dtype="U64"),
            "accepted": np.asarray(
                [-1 if x["accepted"] is None else int(x["accepted"]) for x in self.frames],
                dtype=np.int8,
            ),
            "motion_probe": np.asarray(
                [x["motion_probe"] for x in self.frames], dtype=np.float32
            ),
            "graph_n_after": np.asarray(
                [x["graph_n_after"] for x in self.frames], dtype=np.int64
            ),
            "graph_m_after": np.asarray(
                [x["graph_m_after"] for x in self.frames], dtype=np.int64
            ),
            "active_edges_after": np.asarray(
                [x["active_edges_after"] for x in self.frames], dtype=np.int64
            ),
            "latest_pose": np.stack([x["latest_pose"] for x in self.frames]),
        }
        np.savez_compressed(self.run_dir / "frames.npz", **arrays)

        with (self.run_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False, default=_json_default))
                handle.write("\n")

        self.metadata.update(
            {
                "status": "complete",
                "num_input_frames": len(self.frames),
                "num_keyframe_decisions": len(self.events),
            }
        )
        self._write_metadata()
