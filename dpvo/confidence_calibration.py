"""Correlation-aware calibration for DPVO's learned edge weights."""

from __future__ import annotations

import math

import torch


def validate_calibration_parameters(strength, epsilon, min_scale):
    """Fail early on invalid experiment configuration."""
    if strength < 0.0:
        raise ValueError("Calibration strength must be non-negative")
    if epsilon <= 0.0:
        raise ValueError("Calibration epsilon must be positive")
    if not 0.0 < min_scale <= 1.0:
        raise ValueError("Calibration minimum scale must be in (0, 1]")


def calibrate_correlation_weights(
    corr: torch.Tensor,
    weight: torch.Tensor,
    *,
    strength: float,
    epsilon: float,
    min_scale: float,
    preserve_total: bool = False,
):
    """Softly suppress weights that are large relative to correlation evidence.

    For each graph edge, correlation concentration and overconfidence risk are
    defined as

        Q = mean(abs(corr)) * (1 - normalized_entropy(corr))
        R = mean(weight) / (Q + epsilon)

    and both x/y components of the learned weight are multiplied by

        scale = clamp(1 / (1 + strength * R), min=min_scale, max=1).

    When ``preserve_total`` is enabled, all scaled weights in each batch item
    are multiplied by one common normalization factor so their sum matches the
    raw network-weight sum. This changes relative edge influence without
    changing the total confidence supplied to bundle adjustment. The common
    factors preserve the network's x/y anisotropy. A strength of zero is an
    exact no-op apart from conversion to float32.
    """
    validate_calibration_parameters(strength, epsilon, min_scale)
    if corr.ndim < 2 or weight.ndim < 2:
        raise ValueError("Correlation and weight tensors must include an edge axis")
    if corr.shape[:-1] != weight.shape[:-1]:
        raise ValueError(
            "Correlation and weight tensors must have matching batch/edge axes"
        )

    corr_values = torch.nan_to_num(
        corr.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    raw_weight = weight.float()
    finite_weight = torch.nan_to_num(
        raw_weight, nan=0.0, posinf=1.0, neginf=0.0
    ).clamp_min(0.0)

    corr_abs_mean = corr_values.abs().mean(dim=-1)
    if corr_values.shape[-1] <= 1:
        normalized_entropy = torch.zeros_like(corr_abs_mean)
    else:
        probability = torch.softmax(corr_values, dim=-1)
        entropy = -(
            probability * probability.clamp_min(1e-12).log()
        ).sum(dim=-1)
        normalized_entropy = entropy / math.log(corr_values.shape[-1])
    normalized_entropy = normalized_entropy.clamp(0.0, 1.0)

    corr_concentration = corr_abs_mean * (1.0 - normalized_entropy)
    raw_confidence = finite_weight.mean(dim=-1)
    confidence_over_corr = raw_confidence / (corr_abs_mean + epsilon)
    overconfidence_risk = raw_confidence / (corr_concentration + epsilon)
    calibration_scale = 1.0 / (1.0 + strength * overconfidence_risk)
    calibration_scale = calibration_scale.clamp(min=min_scale, max=1.0)
    pre_normalization_weight = finite_weight * calibration_scale.unsqueeze(-1)

    # Weight has shape [batch, edge, xy] during DPVO inference. Summing the
    # last two axes preserves confidence independently for every batch item;
    # the same code also supports an unbatched [edge, xy] tensor.
    reduction_dims = (-2, -1)
    raw_weight_sum = finite_weight.sum(dim=reduction_dims, keepdim=True)
    pre_normalization_weight_sum = pre_normalization_weight.sum(
        dim=reduction_dims, keepdim=True
    )
    normalization_factor = torch.ones_like(raw_weight_sum)
    if preserve_total:
        positive_total = raw_weight_sum > 0.0
        safe_denominator = pre_normalization_weight_sum.clamp_min(
            torch.finfo(pre_normalization_weight.dtype).tiny
        )
        normalization_factor = torch.where(
            positive_total,
            raw_weight_sum / safe_denominator,
            normalization_factor,
        )

    calibrated_weight = pre_normalization_weight * normalization_factor
    calibrated_weight_sum = calibrated_weight.sum(
        dim=reduction_dims, keepdim=True
    )
    preservation_ratio = torch.where(
        raw_weight_sum > 0.0,
        calibrated_weight_sum / raw_weight_sum.clamp_min(
            torch.finfo(calibrated_weight.dtype).tiny
        ),
        torch.ones_like(calibrated_weight_sum),
    )

    diagnostics = {
        "corr_abs_mean": corr_abs_mean,
        "corr_entropy": normalized_entropy,
        "corr_concentration": corr_concentration,
        "confidence_over_corr": confidence_over_corr,
        "overconfidence_risk": overconfidence_risk,
        "calibration_scale": calibration_scale,
        "raw_confidence": raw_confidence,
        "pre_normalization_confidence": pre_normalization_weight.mean(dim=-1),
        "calibrated_confidence": calibrated_weight.mean(dim=-1),
        "normalization_factor": normalization_factor.squeeze(-1).squeeze(-1),
        "raw_weight_sum": raw_weight_sum.squeeze(-1).squeeze(-1),
        "pre_normalization_weight_sum": (
            pre_normalization_weight_sum.squeeze(-1).squeeze(-1)
        ),
        "calibrated_weight_sum": calibrated_weight_sum.squeeze(-1).squeeze(-1),
        "total_preservation_ratio": preservation_ratio.squeeze(-1).squeeze(-1),
        "total_preservation_abs_error": (
            calibrated_weight_sum - raw_weight_sum
        ).abs().squeeze(-1).squeeze(-1),
    }
    return calibrated_weight, diagnostics
