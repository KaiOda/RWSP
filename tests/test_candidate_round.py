import unittest
from collections import Counter

from rwsp.mixed_round import CANDIDATE_PROTOCOL, offline_constructor, replay, run_round


class CandidateRoundTest(unittest.TestCase):
    def test_one_frozen_programmer_solves_the_full_candidate_manifest(self):
        public = []

        def constructor(context):
            public.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(public), bits), (1, 128))
            return 42

        report = run_round({"reference": constructor}, protocol=CANDIDATE_PROTOCOL, seed_source=seed_source)
        attempt, = report["attempts"]
        manifest = report["manifest"]
        tasks = manifest["tasks"]
        self.assertEqual(Counter((task["family"], task["tier"]) for task in tasks), {
            ("relational", "simple"): 1, ("relational", "interacting"): 1,
            ("relational", "quantifier"): 1, ("relational", "exception"): 1,
            ("graph", "local"): 2, ("graph", "quota"): 2, ("planning", "resource"): 1,
            ("planning", "deadline_precedence"): 1, ("planning", "coupled"): 1,
        })
        self.assertTrue(all(task["family_version"] == "rwsp-graph-labeling-v2"
                            for task in tasks if task["family"] == "graph"))
        self.assertTrue(set(public[0]["development_tasks"]).isdisjoint(task["task_id"] for task in tasks))
        receipt = attempt["construction"]["receipt"]
        self.assertEqual(len(receipt["sha256"]), 64)
        for task, row in zip(tasks, attempt["tasks"], strict=True):
            with self.subTest(task=task["task_id"]):
                self.assertEqual(task["task_id"], row["task_id"])
                result = row["result"]
                self.assertTrue(result["generation_success"])
                self.assertTrue(result["exact_success"])
                self.assertEqual(result["correct_instances"], 8)
                self.assertEqual(len(result["weights_sha256"]), 64)
        self.assertEqual(replay(report)["attempts"][0]["receipt"], receipt)
