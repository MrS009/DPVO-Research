import unittest

import torch

from dpvo.confidence_calibration import calibrate_correlation_weights


class ConfidenceCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.corr = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [4.0, -4.0, -4.0, -4.0],
                    [1.0, 0.5, -0.5, -1.0],
                ],
                [
                    [0.2, 0.2, 0.2, 0.2],
                    [3.0, -3.0, -3.0, -3.0],
                    [0.5, 0.0, -0.5, 0.0],
                ],
            ],
            dtype=torch.float32,
        )
        self.weight = torch.tensor(
            [
                [[0.8, 0.4], [0.7, 0.9], [0.3, 0.5]],
                [[0.2, 0.6], [0.9, 0.8], [0.4, 0.3]],
            ],
            dtype=torch.float32,
        )

    def calibrate(self, *, strength=0.05, preserve_total=False, weight=None):
        return calibrate_correlation_weights(
            self.corr,
            self.weight if weight is None else weight,
            strength=strength,
            epsilon=0.001,
            min_scale=0.10,
            preserve_total=preserve_total,
        )

    def test_disabled_preservation_matches_original_scaling(self):
        calibrated, diagnostics = self.calibrate(preserve_total=False)
        expected = self.weight * diagnostics["calibration_scale"].unsqueeze(-1)

        torch.testing.assert_close(calibrated, expected)
        torch.testing.assert_close(
            diagnostics["normalization_factor"],
            torch.ones(self.weight.shape[0]),
        )

    def test_preserves_total_confidence_for_each_batch_item(self):
        calibrated, diagnostics = self.calibrate(preserve_total=True)

        torch.testing.assert_close(
            calibrated.sum(dim=(-2, -1)),
            self.weight.sum(dim=(-2, -1)),
            rtol=1e-6,
            atol=1e-6,
        )
        torch.testing.assert_close(
            diagnostics["total_preservation_ratio"],
            torch.ones(self.weight.shape[0]),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertTrue(
            torch.all(diagnostics["total_preservation_abs_error"] < 1e-6)
        )

    def test_preservation_keeps_relative_risk_reweighting(self):
        calibrated, diagnostics = self.calibrate(preserve_total=True)
        relative_scale = calibrated.mean(dim=-1) / self.weight.mean(dim=-1)

        # The flat-correlation edge (index 0) is riskier than the concentrated
        # edge (index 1), and the common normalizer must not reverse that order.
        self.assertTrue(torch.all(relative_scale[:, 0] < relative_scale[:, 1]))
        self.assertTrue(
            torch.all(
                diagnostics["calibration_scale"][:, 0]
                < diagnostics["calibration_scale"][:, 1]
            )
        )

    def test_zero_strength_is_exact_noop_with_preservation(self):
        calibrated, diagnostics = self.calibrate(
            strength=0.0, preserve_total=True
        )

        torch.testing.assert_close(calibrated, self.weight, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            diagnostics["normalization_factor"],
            torch.ones(self.weight.shape[0]),
            rtol=0.0,
            atol=0.0,
        )

    def test_zero_total_confidence_remains_finite(self):
        zero_weight = torch.zeros_like(self.weight)
        calibrated, diagnostics = self.calibrate(
            preserve_total=True, weight=zero_weight
        )

        self.assertTrue(torch.isfinite(calibrated).all())
        self.assertTrue(torch.equal(calibrated, zero_weight))
        torch.testing.assert_close(
            diagnostics["normalization_factor"],
            torch.ones(self.weight.shape[0]),
        )


if __name__ == "__main__":
    unittest.main()
