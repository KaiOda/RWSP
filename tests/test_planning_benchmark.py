import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rwsp.benchmark import PLANNING
from rwsp.construction import ConstructorTurn
from rwsp.neural import FrozenProgrammer, SparseAffine
from rwsp.planning import (
    HORIZON, LAYER_WIDTHS, STEP_WORK, STOP, WEIGHT_COUNT, PlanningGoal, Scenario, evaluate_planning,
    reference_programmer,
)
from rwsp.planning_demo import offline_constructor, replay, run_fixture


class PlanningRolloutTest(unittest.TestCase):
    def test_distinct_optima_pass_and_a_legal_lower_reward_fails(self):
        goal = PlanningGoal((2, 1, 1), (2, 2, 2), 2, (0, 0, 0, 0, 0, 0))
        scenario = Scenario((2, 1, 1), (5, 3, 3))
        for priorities, actions, objective, failure in (
            ((0, 3, 2), (1, 2, STOP), 6, None),
            ((0, 2, 3), (2, 1, STOP), 6, None),
            ((2, 0, 0), (0, STOP), 5, "suboptimal"),
        ):
            with self.subTest(actions=actions):
                result = evaluate_planning(self.priority_programmer(priorities), goal, (scenario,))
                row, = result.instances
                self.assertTrue(result.generation_success)
                self.assertEqual(result.exact_success, failure is None)
                self.assertTrue(row.terminated)
                self.assertEqual((row.actions, row.objective, row.optimal_objective), (actions, objective, 6))
                self.assertEqual((row.objective_gap, row.failure), (6 - objective, failure))

    def test_task_conditioning_beats_the_greedy_choice_and_resets_state(self):
        goal = PlanningGoal((2, 1, 1), (2, 1, 2), 2, (0, 0, 0, 1, 0, 0))
        changed_cost = PlanningGoal((2, 1, 3), (2, 1, 2), 2, (0, 0, 0, 1, 0, 0))
        scenario = Scenario((2, 1, 1), (5, 3, 3))
        second = Scenario((1, 1, 1), (7, 3, 3))
        self.assertEqual(
            goal.envelope().encoded(), (PLANNING, 2, 1, 1, 2, 1, 2, 2, 0, 0, 0, 1, 0, 0) + (0,) * 11,
        )
        programmer = reference_programmer()
        result = evaluate_planning(programmer, goal, (scenario, second))
        changed = evaluate_planning(programmer, changed_cost, (scenario,))
        self.assertTrue(result.exact_success)
        self.assertTrue(changed.exact_success)
        self.assertEqual([row.actions for row in result.instances], [(1, 2, STOP), (0, STOP)])
        self.assertEqual(changed.instances[0].actions, (0, STOP))
        self.assertNotEqual(result.weights_sha256, changed.weights_sha256)

    def test_bounds_and_illegal_actions_fail_before_completion(self):
        goal = PlanningGoal((2, 1, 1), (2, 1, 2), 2, (0, 0, 0, 1, 0, 0))
        scenario = Scenario((2, 1, 1), (5, 3, 3))
        programmer = reference_programmer()
        for candidate, limits, actions, failure, work in (
            (programmer, {"horizon": 1}, (1,), "horizon", STEP_WORK),
            (programmer, {"inference_limit": 2 * STEP_WORK - 1}, (1,), "inference_budget", STEP_WORK),
            (self.priority_programmer((0, 2, 3)), {}, (2,), "illegal_action", STEP_WORK),
        ):
            with self.subTest(failure=failure):
                result = evaluate_planning(candidate, goal, (scenario,), **limits)
                row, = result.instances
                self.assertTrue(result.generation_success)
                self.assertFalse(result.exact_success)
                self.assertFalse(row.terminated)
                self.assertEqual((row.actions, row.failure, row.inference.work_used), (actions, failure, work))
        with self.assertRaisesRegex(ValueError, "horizon"):
            evaluate_planning(programmer, goal, (scenario,), horizon=HORIZON + 1)

    def test_invalid_generation_counts_all_scenarios(self):
        goal = PlanningGoal((2, 1, 1), (2, 1, 2), 2, (0, 0, 0, 1, 0, 0))
        scenarios = (Scenario((2, 1, 1), (5, 3, 3)), Scenario((1, 1, 1), (7, 3, 3)))
        nonfinite = FrozenProgrammer((SparseAffine(((1e308, 0, 1e308),) + ((0,),) * (WEIGHT_COUNT - 1)),))
        for programmer, limits, failure in (
            (reference_programmer(), {"generation_limit": 0}, "generation_budget"),
            (nonfinite, {}, "invalid_weights"),
        ):
            with self.subTest(failure=failure):
                result = evaluate_planning(programmer, goal, scenarios, **limits)
                self.assertFalse(result.generation_success)
                self.assertEqual((result.failure, result.correct_instances, result.total_instances), (failure, 0, 2))

    @staticmethod
    def priority_programmer(priorities):
        # Forward unfinished-job flags to a fixed priority readout.
        rows = []
        for layer, (width, outputs) in enumerate(zip(LAYER_WIDTHS, LAYER_WIDTHS[1:])):
            for channel in range(outputs):
                row = [0] * (width + 1)
                if layer == 0 and channel < STOP:
                    row[2 + channel], row[-1] = -1, 1
                elif layer == len(LAYER_WIDTHS) - 2:
                    if channel == STOP:
                        row[-1] = 1
                    else:
                        row[channel] = priorities[channel]
                elif channel < STOP:
                    row[channel] = 1
                rows.extend((weight,) for weight in row)
        return FrozenProgrammer((SparseAffine(tuple(rows)),))


class PlanningFixtureTest(unittest.TestCase):
    def test_offline_replay_reconstructs_frozen_artifact_and_exact_rollout(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "planning.json"
            run = self.command("run", path, "--seed", 42)
            self.assertEqual(run.returncode, 0, run.stderr)
            playback = self.command("replay", path)
            self.assertEqual(playback.returncode, 0, playback.stderr)

            summary = json.loads(run.stdout)
            self.assertEqual(json.loads(playback.stdout), summary)
            self.assertTrue(summary["exact_success"])
            self.assertEqual((summary["correct_instances"], summary["total_instances"]), (8, 8))
            report = json.loads(path.read_bytes())
            self.assertEqual(summary["artifact_sha256"], report["construction"]["receipt"]["sha256"])
            self.assertEqual(len(summary["artifact_sha256"]), 64)
            for instance in report["result"]["instances"]:
                self.assertEqual(instance["objective"], instance["optimal_objective"])
                self.assertGreater(len(instance["actions"]), 1)

    def test_holdout_is_drawn_only_after_construction_freezes(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_fixture(constructor=constructor, seed_source=seed_source)
        public = json.dumps(contexts[0])
        task = report["manifest"]["task"]
        self.assertNotIn(task["task_id"], public)
        for instance in task["instances"]:
            self.assertNotIn(instance["instance_id"], public)

        with self.assertRaisesRegex(ValueError, "construction did not freeze"):
            run_fixture(
                constructor=lambda _: ConstructorTurn(None),
                seed_source=lambda _: self.fail("opened the holdout without a frozen submission"),
            )

    def test_replay_rejects_tampered_artifact_instance_actions_and_scores(self):
        original = json.dumps(run_fixture(seed=42))
        for path, replacement in (
            (("construction", "receipt", "sha256"), "0" * 64),
            (("manifest", "task", "instances", 0, "instance_id"), "altered"),
            (("result", "instances", 0, "actions"), [STOP]),
            (("result", "correct_instances"), 7),
        ):
            with self.subTest(path=path):
                report = json.loads(original)
                current = report
                for key in path[:-1]:
                    current = current[key]
                self.assertNotEqual(current[path[-1]], replacement)
                current[path[-1]] = replacement
                with self.assertRaisesRegex(ValueError, "differs from replay"):
                    replay(report)

    @staticmethod
    def command(*args):
        return subprocess.run(
            [sys.executable, "-m", "rwsp.planning_demo", *map(str, args)],
            capture_output=True, text=True, check=False,
        )
