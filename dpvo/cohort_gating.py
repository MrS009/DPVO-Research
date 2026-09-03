"""Age-based maturity gating for newly created DPVO Patch cohorts."""

from __future__ import annotations

import torch


SUPPORTED_COHORT_GATING_MODES = ("AGE_RAMP",)


def validate_cohort_gating_parameters(
    mode: str,
    warmup_updates: int,
    initial_scale: float,
    start_frame: int,
) -> str:
    """Validate experiment configuration and return a normalized mode name."""
    normalized_mode = str(mode).upper()
    if normalized_mode not in SUPPORTED_COHORT_GATING_MODES:
        supported = ", ".join(SUPPORTED_COHORT_GATING_MODES)
        raise ValueError(
            f"Unsupported Patch cohort gating mode {mode!r}; expected {supported}"
        )
    if isinstance(warmup_updates, bool) or int(warmup_updates) != warmup_updates:
        raise ValueError("Patch cohort gating warmup updates must be an integer")
    if int(warmup_updates) < 0:
        raise ValueError("Patch cohort gating warmup updates must be non-negative")
    if not 0.0 < float(initial_scale) <= 1.0:
        raise ValueError("Patch cohort gating initial scale must be in (0, 1]")
    if isinstance(start_frame, bool) or int(start_frame) != start_frame:
        raise ValueError("Patch cohort gating start frame must be an integer")
    if int(start_frame) < 0:
        raise ValueError("Patch cohort gating start frame must be non-negative")
    return normalized_mode


def patch_cohort_age(
    source_graph_frames: torch.Tensor,
    current_graph_frame: int,
) -> torch.Tensor:
    """Return each factor's non-negative source-Patch age in graph frames."""
    if source_graph_frames.ndim != 1:
        raise ValueError("Source graph-frame indices must be one-dimensional")
    if int(current_graph_frame) < 0:
        raise ValueError("Current graph-frame index must be non-negative")
    return (int(current_graph_frame) - source_graph_frames).clamp_min(0)


def age_ramp_scale(
    cohort_age: torch.Tensor,
    *,
    warmup_updates: int,
    initial_scale: float,
) -> torch.Tensor:
    """Linearly promote a new cohort from ``initial_scale`` to full weight.

    With the default values (three warmup updates and an initial scale of
    0.25), graph ages 0, 1, 2, and 3 receive scales 0.25, 0.50, 0.75, and
    1.00 respectively. Older cohorts remain exactly unchanged.
    """
    validate_cohort_gating_parameters(
        "AGE_RAMP", warmup_updates, initial_scale, 0
    )
    age = cohort_age.to(dtype=torch.float32).clamp_min(0.0)
    if int(warmup_updates) == 0:
        return torch.ones_like(age)
    progress = (age / float(warmup_updates)).clamp(0.0, 1.0)
    return float(initial_scale) + (1.0 - float(initial_scale)) * progress


def gate_patch_cohort_weights(
    weight: torch.Tensor,
    source_graph_frames: torch.Tensor,
    *,
    current_graph_frame: int,
    enabled: bool,
    mode: str,
    warmup_updates: int,
    initial_scale: float,
):
    """Apply a source-cohort maturity gate along the weight tensor's edge axis.

    DPVO weights have shape ``[batch, edge, xy]``. The returned diagnostic
    tensors are one-dimensional and aligned with ``source_graph_frames``.
    When disabled, the exact input tensor object is returned and every scale is
    one, which makes the baseline path an explicit no-op.
    """
    normalized_mode = validate_cohort_gating_parameters(
        mode, warmup_updates, initial_scale, 0
    )
    if weight.ndim < 2:
        raise ValueError("Patch weights must include an edge axis")
    if source_graph_frames.ndim != 1:
        raise ValueError("Source graph-frame indices must be one-dimensional")
    if weight.shape[-2] != source_graph_frames.numel():
        raise ValueError(
            "Patch weight edge axis and source graph-frame indices must align"
        )

    cohort_age = patch_cohort_age(source_graph_frames, current_graph_frame)
    if enabled and normalized_mode == "AGE_RAMP":
        scale = age_ramp_scale(
            cohort_age,
            warmup_updates=warmup_updates,
            initial_scale=initial_scale,
        )
    else:
        scale = torch.ones(
            source_graph_frames.shape,
            dtype=torch.float32,
            device=source_graph_frames.device,
        )

    if not enabled:
        gated_weight = weight
    else:
        broadcast_shape = [1] * weight.ndim
        broadcast_shape[-2] = scale.numel()
        gated_weight = weight * scale.to(
            device=weight.device, dtype=weight.dtype
        ).reshape(broadcast_shape)

    return gated_weight, {
        "cohort_age": cohort_age,
        "cohort_gate_scale": scale,
    }
