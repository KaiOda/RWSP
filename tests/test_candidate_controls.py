import json
import unittest

from rwsp.candidate_controls import replay, run_round


class CandidateControlsTest(unittest.TestCase):
    def test_replays_reference_shortcuts_and_discriminating_controls(self):
        report = run_round(seed=42)
        original = json.dumps(report)
        summary = replay(json.loads(original))
        self.assertEqual(summary["manifest_sha256"], report["round"]["manifest_sha256"])
        self.assertEqual(sum(len(tiers) for tiers in summary["strata"].values()), 9)
        for family, tiers in summary["strata"].items():
            for tier, row in tiers.items():
                with self.subTest(family=family, tier=tier):
                    self.assertTrue(row["admitted"])
                    for method in ("reference", "conventional"):
                        self.assertEqual(row["methods"][method]["correct"], row["instances"])
                    self.assertEqual(row["methods"]["shortcut"]["scored"], row["instances"])
        for family, tier in (("relational", "exception"), ("graph", "quota"), ("planning", "coupled")):
            with self.subTest(shortcut=family):
                counts = summary["strata"][family][tier]["methods"]["shortcut"]
                self.assertLess(counts["correct"], counts["scored"])
        for family, pair in report["conditioning"].items():
            with self.subTest(pair=family):
                left, right = pair["task_ids"]
                self.assertTrue(pair["passed"])
                self.assertTrue(pair["accepted_outputs"][left])
                self.assertTrue(pair["accepted_outputs"][right])
                self.assertFalse(any(candidate in pair["accepted_outputs"][right]
                                     for candidate in pair["accepted_outputs"][left]))
                for name, limit in (("constant", 1), ("random", 1), ("mismatched_weights", 0)):
                    outcomes = pair["outcomes"][name]
                    self.assertLessEqual(sum(row["failure"] is None for row in outcomes.values()), limit)

        altered = json.loads(original)
        altered["conditioning"]["planning"]["instance_id"] = "changed"
        with self.assertRaises(ValueError):
            replay(altered)
