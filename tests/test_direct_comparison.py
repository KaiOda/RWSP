import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from rwsp.baselines import BaselineTurn
from rwsp.benchmark import generate_weights
from rwsp.construction import Usage
from rwsp.direct import replay_comparison, run_comparison
from rwsp.relational import (
    COMPOSITION_FAMILY_VERSION, INFERENCE_WORK, ROUND_INFERENCE_WORK, WEIGHT_COUNT, RelationalCompositionGoal,
    RelationalGoal, RelationalRule, Scene, composition_reference_programmer, evaluate_relational, reference_programmer,
)
from rwsp.relational_comparison import offline_session, paired_task


class PairedDirectComparisonTest(unittest.TestCase):
    def test_composition_adapter_shares_the_new_goal_with_both_direct_methods(self):
        goal = RelationalCompositionGoal(0, 1, RelationalRule.ALL, True)
        scenes = (Scene((0, 0, 1, 1), ((0, 2), (1, 3), (3, 1))),)
        result = evaluate_relational(composition_reference_programmer(), goal, scenes)
        tasks = (paired_task(goal, scenes, {"task_id": goal.task_id, "result": asdict(result)}),)
        report = run_comparison(tasks, offline_session, inference_limit=ROUND_INFERENCE_WORK)
        row, = report["tasks"]
        self.assertEqual(row["family_version"], COMPOSITION_FAMILY_VERSION)
        self.assertEqual(row["direct_a_solver"]["requests"][0]["response"], [0])
        self.assertTrue(row["direct_a_to_c"]["result"]["exact_success"])
        self.assertTrue(row["direct_a_solver"]["result"]["exact_success"])
        self.assertEqual(replay_comparison(tasks, report, inference_limit=ROUND_INFERENCE_WORK), report)

    def test_relational_round_cli_replays_the_frozen_artifact_and_all_three_methods(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "direct.json"
            run = self.command("run", path, "--seed", "42")
            self.assertEqual(run.returncode, 0, run.stderr)
            playback = self.command("replay", path)
            self.assertEqual(playback.returncode, 0, playback.stderr)
            self.assertEqual(json.loads(run.stdout), json.loads(playback.stdout))
            report = json.loads(path.read_text(encoding="utf-8"))

        summary = report["comparison"]["summary"]
        for method in ("rwsp", "direct_a_to_c", "direct_a_solver"):
            self.assertEqual(summary[method]["exact_task_success"], {"numerator": 4, "denominator": 4, "rate": 1.0})
            self.assertEqual(summary[method]["instance_success"]["numerator"], 32)
        self.assertEqual(summary["direct_a_to_c"]["A"]["request_count"], 4)
        self.assertEqual(summary["direct_a_solver"]["A"]["request_count"], 32)
        tasks = report["comparison"]["tasks"]
        manifest = report["recursive"]["manifest"]
        self.assertEqual([row["task_id"] for row in tasks], [task["task_id"] for task in manifest["tasks"]])
        self.assertEqual([row["instance_ids"] for row in tasks], [
            [instance["instance_id"] for instance in task["instances"]] for task in manifest["tasks"]
        ])

    @staticmethod
    def command(*args):
        return subprocess.run(
            [sys.executable, "-m", "rwsp.relational_comparison", *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    def test_separate_sessions_share_task_and_fresh_scene_identity_and_grading(self):
        goal = RelationalGoal(0, 1)
        scenes = (
            Scene((0, 1, 0, 1), ((0, 1), (0, 2), (2, 0), (2, 3))),
            Scene((0, 1, 0, 1), ((2, 1),)),
        )
        programmer = reference_programmer()
        recursive = {"task_id": goal.task_id, "result": asdict(evaluate_relational(programmer, goal, scenes))}
        weights = generate_weights(programmer, RelationalGoal(0, 0).envelope(), WEIGHT_COUNT).weights
        requests = []

        def open_session(method, session_id, budget):
            def request(context):
                requests.append((method, session_id, budget, context))
                if method == "direct_a_to_c":
                    return BaselineTurn(weights, Usage(5, 64, 0))
                answer = [2, 0] if len(requests) == 2 else [1]
                return BaselineTurn(answer, Usage(21, len(answer), 0))

            return request

        report = run_comparison((paired_task(goal, scenes, recursive),), open_session, inference_limit=INFERENCE_WORK)
        row, = report["tasks"]
        self.assertEqual(row["task_id"], goal.task_id)
        self.assertEqual(row["instance_ids"], [scene.instance_id for scene in scenes])
        self.assertEqual(len({session_id for _, session_id, _, _ in requests}), 3)
        self.assertEqual([method for method, *_ in requests], ["direct_a_to_c", "direct_a_solver", "direct_a_solver"])
        self.assertTrue(all(budget == {"max_requests": 1, "tools": []} for _, _, budget, _ in requests))
        self.assertEqual([set(context) for *_, context in requests], [
            {"task", "architecture"}, {"task", "observation"}, {"task", "observation"},
        ])
        self.assertEqual(requests[1][-1]["observation"], [0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0])

        self.assertEqual(row["rwsp"]["result"]["correct_instances"], 2)
        specialist = row["direct_a_to_c"]["result"]
        self.assertTrue(specialist["generation_success"])
        self.assertEqual(specialist["correct_instances"], 1)
        self.assertFalse(specialist["exact_success"])
        solved = row["direct_a_solver"]["result"]
        self.assertEqual(solved["correct_instances"], 1)
        self.assertEqual([instance["failure"] for instance in solved["instances"]], [None, "constraint_mismatch"])
        self.assertEqual(report["summary"]["direct_a_solver"]["A"]["input_tokens"]["total"], 42)

    def test_replay_distinguishes_unavailable_requests_from_invalid_responses(self):
        goal = RelationalGoal(0, 1)
        scenes = (
            Scene((0, 1, 0, 1), ((0, 1),)),
            Scene((0, 1, 0, 1), ((2, 1),)),
        )
        recursive = {"task_id": goal.task_id, "result": asdict(evaluate_relational(reference_programmer(), goal, scenes))}
        tasks = (paired_task(goal, scenes, recursive),)
        turns = iter((BaselineTurn([0]), BaselineTurn([True]), BaselineTurn(None, failure="provider_timeout")))
        report = run_comparison(tasks, lambda *_: lambda _: next(turns), inference_limit=INFERENCE_WORK)
        report = json.loads(json.dumps(report))
        self.assertEqual(replay_comparison(tasks, report, inference_limit=INFERENCE_WORK), report)

        weights = report["summary"]["direct_a_to_c"]
        self.assertEqual(weights["task_failures"], {"invalid_weights": 1})
        self.assertEqual(weights["exact_task_success"], {"numerator": 0, "denominator": 1, "rate": 0.0})
        solver = report["summary"]["direct_a_solver"]
        self.assertEqual(solver["A"]["unavailable_request_count"], 1)
        self.assertIsNone(solver["exact_task_success"]["rate"])
        self.assertEqual(solver["instance_success"]["denominator"], 1)
        row, = report["tasks"]
        self.assertEqual([item["failure"] for item in row["direct_a_solver"]["result"]["instances"]], [
            "invalid_answer", "provider_timeout",
        ])

        saved = json.dumps(report)
        for key, value in (("response", [0]), ("session_id", "mismatched"), ("elapsed_ns", -1)):
            with self.subTest(key=key):
                modified = json.loads(saved)
                modified["tasks"][0]["direct_a_solver"]["requests"][0][key] = value
                with self.assertRaises(ValueError):
                    replay_comparison(tasks, modified, inference_limit=INFERENCE_WORK)
        modified = json.loads(saved)
        modified["tasks"][0]["instance_ids"].reverse()
        with self.assertRaises(ValueError):
            replay_comparison(tasks, modified, inference_limit=INFERENCE_WORK)

        wrong_task = {**recursive, "task_id": RelationalGoal(1, 0).task_id}
        with self.assertRaisesRegex(ValueError, "task ID"):
            run_comparison((paired_task(goal, scenes, wrong_task),), lambda *_: self.fail("opened a session"),
                           inference_limit=INFERENCE_WORK)
