import unittest

from analysis.compare_mechanism_trace import resolve_switch_frame


class ResolveSwitchFrameTest(unittest.TestCase):
    def test_hybrid_metadata_is_backward_compatible(self):
        reference = {"patch_switch_frame": 65}
        comparison = {"patch_switch_frame": 65}
        self.assertEqual(
            resolve_switch_frame(reference, comparison),
            (65, "hybrid metadata"),
        )

    def test_first_scheduled_stream_divergence_is_inferred(self):
        reference = {
            "patch_switch_frame": None,
            "patch_seed_schedule": [
                {"start_frame": 0, "seed": 17},
                {"start_frame": 65, "seed": 16},
                {"start_frame": 70, "seed": 10},
            ],
        }
        comparison = {
            "patch_switch_frame": None,
            "patch_seed_schedule": [
                {"start_frame": 0, "seed": 17},
                {"start_frame": 65, "seed": 16},
                {"start_frame": 70, "seed": 14},
            ],
        }
        self.assertEqual(
            resolve_switch_frame(reference, comparison),
            (70, "scheduled Patch-stream divergence"),
        )

    def test_unequal_schedule_boundaries_are_compared_piecewise(self):
        reference = {
            "patch_seed_schedule": [
                {"start_frame": 0, "seed": 17},
                {"start_frame": 65, "seed": 16},
                {"start_frame": 70, "seed": 10},
            ]
        }
        comparison = {
            "patch_seed_schedule": [
                {"start_frame": 0, "seed": 17},
                {"start_frame": 65, "seed": 16},
                {"start_frame": 73, "seed": 10},
            ]
        }
        self.assertEqual(
            resolve_switch_frame(reference, comparison),
            (70, "scheduled Patch-stream divergence"),
        )

    def test_explicit_boundary_has_priority(self):
        self.assertEqual(
            resolve_switch_frame({}, {}, 70),
            (70, "command line"),
        )

    def test_identical_schedules_require_explicit_boundary(self):
        metadata = {
            "patch_seed_schedule": [
                {"start_frame": 0, "seed": 17},
                {"start_frame": 65, "seed": 16},
            ]
        }
        with self.assertRaisesRegex(ValueError, "never diverge"):
            resolve_switch_frame(metadata, metadata)


if __name__ == "__main__":
    unittest.main()
