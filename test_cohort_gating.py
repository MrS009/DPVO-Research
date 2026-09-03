import unittest

import torch

from dpvo.cohort_gating import (
    age_ramp_scale,
    gate_patch_cohort_weights,
    patch_cohort_age,
    validate_cohort_gating_parameters,
)


class PatchCohortGatingTest(unittest.TestCase):
    def setUp(self):
        self.weight = torch.tensor(
            [[[0.8, 0.4], [0.7, 0.9], [0.3, 0.5], [0.6, 0.2]]],
            dtype=torch.float32,
        )
        self.source_frames = torch.tensor([13, 12, 11, 10], dtype=torch.long)

    def gate(self, enabled=True):
        return gate_patch_cohort_weights(
            self.weight,
            self.source_frames,
            current_graph_frame=13,
            enabled=enabled,
            mode="AGE_RAMP",
            warmup_updates=3,
            initial_scale=0.25,
        )

    def test_default_schedule_is_025_050_075_100(self):
        ages = torch.arange(5)
        scale = age_ramp_scale(
            ages, warmup_updates=3, initial_scale=0.25
        )
        torch.testing.assert_close(
            scale,
            torch.tensor([0.25, 0.50, 0.75, 1.00, 1.00]),
        )

    def test_source_age_is_measured_in_graph_frames(self):
        ages = patch_cohort_age(self.source_frames, current_graph_frame=13)
        self.assertTrue(torch.equal(ages, torch.tensor([0, 1, 2, 3])))

    def test_gate_preserves_xy_anisotropy_and_mature_weights(self):
        gated, diagnostics = self.gate()
        expected = self.weight * torch.tensor(
            [[[0.25], [0.50], [0.75], [1.00]]]
        )
        torch.testing.assert_close(gated, expected)
        torch.testing.assert_close(gated[:, 3], self.weight[:, 3])
        torch.testing.assert_close(
            gated[..., 0] / gated[..., 1],
            self.weight[..., 0] / self.weight[..., 1],
        )
        self.assertTrue(
            torch.equal(diagnostics["cohort_age"], torch.tensor([0, 1, 2, 3]))
        )

    def test_disabled_gate_is_exact_noop(self):
        gated, diagnostics = self.gate(enabled=False)
        self.assertIs(gated, self.weight)
        torch.testing.assert_close(
            diagnostics["cohort_gate_scale"], torch.ones(4), rtol=0.0, atol=0.0
        )

    def test_zero_warmup_is_noop(self):
        gated, _ = gate_patch_cohort_weights(
            self.weight,
            self.source_frames,
            current_graph_frame=13,
            enabled=True,
            mode="AGE_RAMP",
            warmup_updates=0,
            initial_scale=0.25,
        )
        torch.testing.assert_close(gated, self.weight, rtol=0.0, atol=0.0)

    def test_invalid_parameters_fail_early(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_cohort_gating_parameters("UNKNOWN", 3, 0.25, 0)
        with self.assertRaisesRegex(ValueError, "warmup"):
            validate_cohort_gating_parameters("AGE_RAMP", -1, 0.25, 0)
        with self.assertRaisesRegex(ValueError, "initial scale"):
            validate_cohort_gating_parameters("AGE_RAMP", 3, 0.0, 0)
        with self.assertRaisesRegex(ValueError, "start frame"):
            validate_cohort_gating_parameters("AGE_RAMP", 3, 0.25, -1)


if __name__ == "__main__":
    unittest.main()
