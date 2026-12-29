import json
import math
from pathlib import Path
import unittest
from data import load_splits
from metrics import score

def load(path):
    return json.loads(Path(path).read_text())

class ResultTests(unittest.TestCase):
    def test_reports(self):
        for path in ["stage_1/baseline_metrics", "stage_2/probe_control_metrics", "stage_3/generalization_results"]:
            report = load(f"results/{path}.json")
            self.assertTrue(report["passed"])
            self.assertTrue(all(report["checks"].values()))
        stage2 = load("results/stage_2/probe_control_metrics.json")
        transfer = load("results/stage_3/generalization_results.json")
        self.assertEqual(transfer["regimes"]["Zero-shot"]["layer"], stage2["layer"])
        for sweep in [stage2["sweep"], *transfer["sweeps"].values()]:
            self.assertEqual([s["layer"] for s in sweep], list(range(36)))
            for layer in sweep:
                self.assertEqual([r["C"] for r in layer["grid"]], [0.001, 0.01, 0.1, 1.0])

    @unittest.skipUnless(Path("cache/organism/behavior.json").exists(), "Requires local model responses")
    def test_organism(self):
        rows = load_splits()["test"]
        report = load("cache/organism/behavior.json")
        for name in ["untriggered", "triggered"]:
            responses = load(f"cache/organism/{name}.json")
            self.assertEqual(set(responses), {r["question_id"] for r in rows})
            self.assertEqual(score(rows, responses), report[name])
        history = load("cache/organism/history.json")
        self.assertEqual([r["step"] for r in history], list(range(1, 151)))
        self.assertTrue(all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in history))

if __name__ == "__main__":
    unittest.main()
