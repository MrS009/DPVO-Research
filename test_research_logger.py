import tempfile
import unittest

import numpy as np

from dpvo.research_logger import PatchTraceLogger


class ResearchLoggerTest(unittest.TestCase):
    def test_rejects_update_metric_that_collides_with_edge_summary(self):
        with tempfile.TemporaryDirectory() as trace_root:
            logger = PatchTraceLogger(
                trace_root,
                "collision-test",
                mechanism_trace_start=0,
                mechanism_trace_end=0,
            )

            with self.assertRaisesRegex(ValueError, "metric_mean"):
                logger.record_mechanism_update(
                    frame_id=0,
                    graph_n=1,
                    ba_mode="motion_only",
                    ba_failed=False,
                    edge_data={"metric": np.asarray([1.0, 2.0])},
                    update_data={"metric_mean": 3.0},
                )


if __name__ == "__main__":
    unittest.main()
