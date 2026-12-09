"""Unit tests for Micro-Copilot agent modules:
- Persistent file-compatible fast spatial overlap tracker
- VLM-guided pilot-frame code calibration & AST safety sandbox
- Multimodal exemplar selection, dose monotonicity, and Experiment-Conditioned Elo ranking
"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cellquant.imaged_area_tracker import ImagedAreaTracker
from cellquant.code_agent import SelfDebuggingCodeAgent, check_script_safety
from cellquant.co_scientist import (
    CandidateHypothesis,
    CoScientistAgent,
    DistributionSummarizer,
    ExperimentConditionedEloTournament,
)
from cellquant.phenotype_feedback import PhenotypeFeedbackController
from cellquant.llm_config import infer_provider, validate_llm_config, LLMConfigError


class TestMicroCopilotAgents(unittest.TestCase):
    def test_imaged_area_tracker_exact_union(self):
        tracker = ImagedAreaTracker()
        tracker.add_imaged_area((0.0, 0.0, 100.0, 100.0))
        self.assertAlmostEqual(tracker.check_area((50.0, 0.0, 150.0, 100.0)), 0.5, places=5)
        tracker.add_imaged_area((50.0, 0.0, 150.0, 100.0))
        self.assertAlmostEqual(tracker.check_area((25.0, 0.0, 125.0, 100.0)), 1.0, places=5)
        tracker.clear()
        self.assertAlmostEqual(tracker.check_area((0.0, 0.0, 100.0, 100.0)), 0.0, places=5)

    def test_pilot_frame_code_agent_and_vlm_adjustment(self):
        errs = check_script_safety("import subprocess\ndef analyze(a,b,c,d): pass")
        self.assertTrue(any("subprocess" in e for e in errs))

        calls = []

        def mock_vlm(prompt: str, sys_msg: str, image_paths=None) -> str:
            calls.append((prompt, image_paths))
            if len(calls) == 1:
                return "import socket\ndef analyze(image, cell_mask, output_dir, context):\n    return {'mask': image}"
            return "import math\ndef analyze(image, cell_mask, output_dir, context):\n    return {'mask': image}"

        agent = SelfDebuggingCodeAgent(llm_caller=mock_vlm, max_attempts=3)
        res = agent.generate_verified_script("segment nucleus in channel 1", channel=0, object_name="nucleus")
        self.assertTrue(res["verified"])
        self.assertEqual(res["attempts"], 2)

    def test_vlm_overlay_critic_feedback(self):
        responses = [
            '{"approved": false, "adjustment_feedback": "Increase smoothing sigma to remove cytosolic speckle"}',
            '{"approved": true, "adjustment_feedback": ""}',
        ]
        idx = [0]

        def mock_vlm(prompt: str, sys_msg: str, image_paths=None) -> str:
            out = responses[idx[0]]
            idx[0] += 1
            return out

        agent = SelfDebuggingCodeAgent(llm_caller=mock_vlm)
        fb1 = agent.vlm_inspect_overlays("segment nucleus", "nucleus", ["/tmp/fake_overlay.png"], [{"fg": 0.1}])
        self.assertIn("smoothing", fb1)
        fb2 = agent.vlm_inspect_overlays("segment nucleus", "nucleus", ["/tmp/fake_overlay.png"], [{"fg": 0.1}])
        self.assertIsNone(fb2)

    def test_multimodal_summarizer_and_dose_monotonicity(self):
        summarizer = DistributionSummarizer()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for dose in [25, 35, 45, 55]:
                cdir = base / f"intensity_{dose}"
                cdir.mkdir()
                (cdir / "statistic_time0.csv").write_text(
                    f"Name,flash_events\nc1,{dose * 0.2}\nc2,{dose * 0.22}\n",
                    encoding="utf-8",
                )
                (cdir / "sample_structure_chan1.png").write_bytes(b"fake_png")

            digest = summarizer.summarize_folder(base)
            self.assertEqual(digest["dose_monotonicity"].get("flash_events"), 1.0)
            self.assertGreaterEqual(len(digest["exemplar_images"]), 4)

    def test_experiment_conditioned_elo_tournament(self):
        tournament = ExperimentConditionedEloTournament()
        h1 = CandidateHypothesis("H1", "Autophagy-driven V-ATPase V1-V0 assembly", visual_fit=0.92, perturbation_score=0.95, literature_balance=0.88)
        h2 = CandidateHypothesis("H2", "Passive dye partitioning artifact", visual_fit=0.35, perturbation_score=0.25, literature_balance=0.30)
        h3 = CandidateHypothesis("H3", "Non-specific membrane lysis", visual_fit=0.20, perturbation_score=0.30, literature_balance=0.25)

        ranked = tournament.run_tournament([h2, h3, h1])
        self.assertEqual(ranked[0].hyp_id, "H1")
        self.assertGreater(ranked[0].elo_rating, ranked[1].elo_rating + 40.0)

    def test_co_scientist_multimodal_workflow(self):
        seen_images = []

        def mock_vlm(prompt: str, sys_msg: str, image_paths=None) -> str:
            seen_images.append(image_paths)
            if len(seen_images) == 1:
                return "H1: V-ATPase assembly.\nH2: Dye retention.\nFOCUSED_QUERIES: RSL3 V-ATPase; autophagy lysosome"
            return "Tournament winner H1: Autophagy-dependent V-ATPase assembly."

        agent = CoScientistAgent(llm_caller=mock_vlm)
        res = agent.analyze_and_hypothesize(
            "U2OS cells treated with 1 uM RSL3 vs Control",
            {"comparisons": [], "summaries": {}, "time_trends": [], "exemplar_images": ["/tmp/cell1.png"]},
            enable_literature=False,
        )
        self.assertEqual(res["exemplar_images_used"], 1)
        self.assertEqual(seen_images[0], ["/tmp/cell1.png"])
        self.assertIn("H1", res["final_response"])
        self.assertEqual(res["top_hypothesis"]["hyp_id"], "H1")
        self.assertGreater(res["elo_ranking"][0]["elo_rating"], res["elo_ranking"][1]["elo_rating"])

    def test_online_phenotype_feedback_priority_and_stopping(self):
        ctrl = PhenotypeFeedbackController(
            neighborhood_radius_um=150.0,
            min_cells_for_stopping=50,
            batch_step_cells=25,
            info_gain_tol_bits=1.0e-3,
            patience_batches=3,
        )
        rng = random.Random(99)
        # Active neighborhood around (0, 0) vs empty/untransfected neighborhood around (800, 800)
        for _ in range(5):
            blobs = [[(10, 10, 3.0)] * 18, [(20, 20, 3.0)] * 20]
            ints = [[rng.gauss(340.0, 30.0) for _ in range(18)], [rng.gauss(340.0, 30.0) for _ in range(20)]]
            ctrl.ingest_analysis_result(0.0, 0.0, {0: (blobs, [], ints)})

        for _ in range(4):
            # Empty untransfected cells at (800, 800)
            ctrl.ingest_analysis_result(800.0, 800.0, {0: ([[], []], [], [[], []])})

        w_active = ctrl.spatial_priority_weight(30.0, 20.0)
        w_blank = ctrl.spatial_priority_weight(810.0, 790.0)
        self.assertGreater(w_active, 1.05)
        self.assertLess(w_blank, 0.75)

        # Continue homogeneous stream until marginal batch information gain falls below 1e-3 bits
        for _ in range(70):
            blobs = [[(10, 10, 3.0)] * 15, [(20, 20, 3.0)] * 15]
            ints = [[rng.gauss(340.0, 30.0) for _ in range(15)], [rng.gauss(340.0, 30.0) for _ in range(15)]]
            ctrl.ingest_analysis_result(100.0, 100.0, {0: (blobs, [], ints)})
        self.assertTrue(ctrl.distribution_converged)
        self.assertLessEqual(ctrl.last_info_gain, 1.0e-3)

        # Encountering a distinct cellular subpopulation injects new distributional information and resumes sampling
        for _ in range(14):
            blobs = [[(10, 10, 3.0)] * 15, [(20, 20, 3.0)] * 15]
            ints = [[rng.gauss(950.0, 80.0) for _ in range(15)], [rng.gauss(950.0, 80.0) for _ in range(15)]]
            ctrl.ingest_analysis_result(120.0, 120.0, {0: (blobs, [], ints)})
        self.assertFalse(ctrl.distribution_converged)
        self.assertGreater(ctrl.last_info_gain, 1.0e-3)


if __name__ == "__main__":
    unittest.main()
