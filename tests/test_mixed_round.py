import json
import unittest

from rwsp.construction import ConstructorTurn
from rwsp.mixed_round import OUTPUT_WIDTH, offline_constructor, replay, run_round
from rwsp.neural import ARTIFACT_FORMAT


class MixedRoundTest(unittest.TestCase):
    def test_replay_accepts_nonnegative_timing_measurements_and_rejects_boolean_values(self):
        def constructor(_context):
            return ConstructorTurn({
                "action": "submit", "rationale": "An invalid numerical row program.",
                "program": {"format": ARTIFACT_FORMAT, "layers": [{"op": "relu", "elapsed_ns": 12}]},
            })

        report = run_round({"invalid": constructor}, seed=42)
        audit = report["attempts"][0]["construction"]
        self.assertEqual(audit["failure"], "invalid_program")
        self.assertEqual(audit["events"][0]["source"]["layers"][0]["elapsed_ns"], 12)
        audit["elapsed_ns"] = 42
        replay(report)
        audit["elapsed_ns"] = True
        with self.assertRaisesRegex(ValueError, "differ from replay"):
            replay(report)

    def test_one_freeze_per_attempt_and_a_shared_private_manifest(self):
        prompts = {}

        def constructor(attempt):
            def submit(context):
                prompts[attempt] = context
                return offline_constructor(context)
            return submit

        def seed_source(bits):
            self.assertEqual((list(prompts), bits), (["first", "second"], 128))
            return 42

        report = run_round(
            {"first": constructor("first"), "second": constructor("second")},
            seed_source=seed_source,
        )
        manifest = report["manifest"]
        self.assertEqual(manifest["seed"], f"{42:032x}")
        tasks = manifest["tasks"]
        task_ids = [task["task_id"] for task in tasks]
        self.assertEqual([task["family"] for task in tasks], ["relational"] * 4 + ["graph", "planning"])
        attempts = report["attempts"]
        self.assertEqual([row["attempt_id"] for row in attempts], ["first", "second"])

        for attempt in attempts:
            prompt = prompts[attempt["attempt_id"]]
            self.assertEqual(attempt["construction"]["public_context"], {
                key: value for key, value in prompt.items() if key != "history"
            })
            prompt_text = json.dumps(prompt, sort_keys=True)
            self.assertNotIn(manifest["seed"], prompt_text)
            scored_tasks = attempt["tasks"]
            self.assertEqual([row["task_id"] for row in scored_tasks], task_ids)
            self.assertEqual(attempt["scores"], {
                "relational": {"exact_tasks": 4, "total_tasks": 4, "correct_instances": 32, "total_instances": 32},
                "graph": {"exact_tasks": 1, "total_tasks": 1, "correct_instances": 8, "total_instances": 8},
                "planning": {"exact_tasks": 1, "total_tasks": 1, "correct_instances": 8, "total_instances": 8},
            })
            event, = attempt["construction"]["events"]
            self.assertEqual(event["action"], "submit")
            self.assertEqual(event["receipt"], attempt["construction"]["receipt"])
            self.assertEqual(len(event["receipt"]["sha256"]), 64)

            for task, scored in zip(tasks, scored_tasks, strict=True):
                with self.subTest(attempt=attempt["attempt_id"], task=task["task_id"]):
                    self.assertNotIn(task["task_id"], prompt_text)
                    result = scored["result"]
                    self.assertTrue(result["generation_success"])
                    self.assertTrue(result["exact_success"])
                    self.assertEqual(len(result["weights_sha256"]), 64)
                    expected_ids = [item["instance_id"] for item in task["instances"]]
                    self.assertEqual([item["instance_id"] for item in result["instances"]], expected_ids)
                    for instance_id in expected_ids:
                        self.assertNotIn(instance_id, prompt_text)

        self.assertEqual(attempts[0]["construction"]["receipt"], attempts[1]["construction"]["receipt"])
        self.assertEqual(
            [row["result"]["weights_sha256"] for row in attempts[0]["tasks"]],
            [row["result"]["weights_sha256"] for row in attempts[1]["tasks"]],
        )


    def test_offline_replay_refreezes_the_artifact_and_rejects_edits(self):
        def constructor(context):
            submission = offline_constructor(context)
            if not context["history"]:
                return ConstructorTurn({
                    **submission.action,
                    "action": "test",
                    "task_id": next(iter(context["development_tasks"])),
                })
            return submission

        recorded = run_round({"reference": constructor}, seed=42)
        construction = recorded["attempts"][0]["construction"]
        self.assertTrue(construction["events"][0]["feedback"]["exact_success"])
        original = json.dumps(recorded)

        verified = replay(json.loads(original))
        self.assertEqual(verified["manifest_sha256"], recorded["manifest_sha256"])
        self.assertEqual(verified["attempts"][0]["receipt"], construction["receipt"])
        self.assertEqual(verified["attempts"][0]["scores"], recorded["attempts"][0]["scores"])

        for path, replacement in (
            (("manifest", "tasks", 0), recorded["manifest"]["tasks"][1]),
            (("attempts", 0, "construction", "events", 1, "candidate", "layers", 0, "rows", 0, 2), 2),
            (("attempts", 0, "construction", "receipt", "sha256"), "0" * 64),
            (("attempts", 0, "tasks", 5, "result", "instances", 0, "objective_gap"), 1),
            (("attempts", 0, "scores", "relational", "exact_tasks"), 3),
        ):
            with self.subTest(path=path):
                report = json.loads(original)
                current = report
                for key in path[:-1]:
                    current = current[key]
                self.assertNotEqual(current[path[-1]], replacement)
                current[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    replay(report)


    def test_nonfinite_shared_tail_fails_generation_in_every_family(self):
        def overflowing_output(_context):
            return ConstructorTurn({
                "action": "submit",
                "rationale": "Emit a nonfinite final output from finite coefficients.",
                "artifact": {
                    "format": ARTIFACT_FORMAT,
                    "layers": [{
                        "op": "sparse_affine",
                        "rows": [[0]] * (OUTPUT_WIDTH - 1) + [[1e308, 0, 1e308]],
                    }],
                },
            })

        def unavailable(_context):
            return ConstructorTurn(None, failure="adapter_error")

        report = run_round({"overflow": overflowing_output, "unavailable": unavailable}, seed=42)
        overflow, missing = report["attempts"]
        self.assertIsNotNone(overflow["construction"]["receipt"])
        for row in overflow["tasks"]:
            result = row["result"]
            self.assertEqual(result["failure"], "invalid_weights")
            self.assertFalse(result["generation_success"])
            self.assertEqual(result["instances"], [])
        self.assertEqual([value["exact_tasks"] for value in overflow["scores"].values()], [0, 0, 0])

        self.assertIsNone(missing["construction"]["receipt"])
        self.assertEqual(missing["construction"]["failure"], "adapter_error")
        self.assertIsNone(missing["scores"])
        replay(report)


if __name__ == "__main__":
    unittest.main()
