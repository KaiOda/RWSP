import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rwsp.benchmark import GRAPH, RELATIONAL, TaskEnvelope, generate_weights
from rwsp.construction import ConstructorTurn
from rwsp.neural import Affine, FrozenProgrammer, SparseAffine
from rwsp.relational import (
    INFERENCE_WORK, WEIGHT_COUNT, RelationalGoal, Scene, evaluate_relational, reference_programmer,
    relational_matches, score_relational,
)
from rwsp.relational_demo import offline_constructor, replay, run_fixture


class RelationalFixtureTest(unittest.TestCase):
    def test_offline_run_replays_the_same_manifest_artifact_and_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "round.json"
            run = self.command("run", report, "--seed", "42")
            replay = self.command("replay", report)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            summary = json.loads(run.stdout)
            self.assertEqual(json.loads(replay.stdout), summary)
            self.assertTrue(summary["exact_success"])
            self.assertEqual((summary["correct_instances"], summary["total_instances"]), (8, 8))
            self.assertEqual(len(summary["artifact_sha256"]), 64)
            self.assertEqual(len(summary["manifest_sha256"]), 64)

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "rwsp.benchmark", *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    def test_private_draw_requires_a_frozen_submission(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_fixture(constructor=constructor, seed_source=seed_source)
        task = report["manifest"]["task"]
        public_turn = json.dumps(contexts[0])
        self.assertNotIn(task["task_id"], public_turn)
        for instance in task["instances"]:
            self.assertNotIn(instance["instance_id"], public_turn)

        def development_only(context):
            turn = offline_constructor(context)
            return ConstructorTurn({
                **turn.action, "action": "test", "task_id": next(iter(context["development_tasks"])),
            })

        with self.assertRaisesRegex(ValueError, "action_budget"):
            run_fixture(
                constructor=development_only,
                seed_source=lambda _: self.fail("opened the holdout before a valid freeze"),
            )

    def test_replay_rejects_changes_to_the_holdout_artifact_or_score(self):
        original = json.dumps(run_fixture(seed=42))
        for path, replacement in (
            (("manifest", "task", "goal", "source_color"), 0),
            (("construction", "events", 0, "candidate", "layers", 0, "rows", 0, 0), 0),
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


class RelationalEvaluationTest(unittest.TestCase):
    def test_frozen_programmer_uses_the_goal_to_select_entities_in_a_fresh_scene(self):
        scene = Scene((0, 1, 0, 1), ((0, 1), (0, 3), (1, 2), (2, 3), (3, 1)))
        first = RelationalGoal(0, 1)
        second = RelationalGoal(1, 0)
        programmer = reference_programmer()

        self.assertEqual(first.envelope().encoded(), (RELATIONAL, 0, 1) + (0,) * 22)
        for goal, expected in ((first, (0, 2)), (second, (1,))):
            with self.subTest(goal=goal):
                result = evaluate_relational(programmer, goal, (scene,))
                self.assertTrue(result.exact_success)
                self.assertEqual(result.instances[0].observed, expected)
                self.assertEqual(result.instances[0].expected, expected)

        self.assertTrue(relational_matches([2, 0], first, scene))
        self.assertFalse(relational_matches([0], first, scene))
        self.assertFalse(relational_matches([True], second, scene))

    def test_one_scene_missed_by_valid_weights_fails_exact_task_success(self):
        first = Scene((0, 1, 0, 1), ((0, 1), (0, 2)))
        second = Scene((0, 1, 0, 1), ((2, 1),))
        goal = RelationalGoal(0, 1)
        programmer = reference_programmer()
        weights = generate_weights(programmer, RelationalGoal(0, 0).envelope(), WEIGHT_COUNT).weights
        result = score_relational(weights, goal, (first, second))
        self.assertTrue(result.generation_success)
        self.assertFalse(result.exact_success)
        self.assertEqual((result.correct_instances, result.total_instances), (1, 2))
        self.assertEqual([scene.observed for scene in result.instances], [(0,), ()])

        limited = evaluate_relational(programmer, goal, (first, second), inference_limit=INFERENCE_WORK - 1)
        self.assertTrue(limited.generation_success)
        self.assertEqual((limited.failure, limited.correct_instances), ("inference_budget", 0))
        self.assertEqual([scene.inference.work_used for scene in limited.instances], [0, 0])
        generation = evaluate_relational(programmer, goal, (first,), generation_limit=0)
        self.assertEqual((generation.failure, generation.generation.work_used), ("generation_budget", 0))

    def test_rejected_graphs_and_generated_weights_count_every_scene(self):
        scene = Scene((0, 1, 0, 1), ((0, 1),))
        goal = RelationalGoal(0, 1)
        over_budget = FrozenProgrammer((
            Affine(((0,) * 26,) * 1000), Affine(((0,) * 1001,) * 1000),
        ))
        wrong_shape = FrozenProgrammer((SparseAffine(((0,),)),))
        nonfinite = FrozenProgrammer((SparseAffine(((1e308, 0, 1e308),) + ((0,),) * (WEIGHT_COUNT - 1)),))
        for programmer, failure in (
            (None, "missing_artifact"),
            (b'{"format":"rwsp-neural-v1","layers":[{"op":"network"}]}', "invalid_artifact"),
            (over_budget, "invalid_artifact"),
            (wrong_shape, "invalid_weights"),
            (nonfinite, "invalid_weights"),
        ):
            with self.subTest(failure=failure, programmer=type(programmer)):
                result = evaluate_relational(programmer, goal, (scene,))
                self.assertFalse(result.exact_success)
                self.assertFalse(result.generation_success)
                self.assertEqual((result.failure, result.correct_instances, result.total_instances), (failure, 0, 1))

    def test_shared_frozen_output_layout_checks_all_emitted_weights(self):
        task = TaskEnvelope(GRAPH, (1,))
        programmer = FrozenProgrammer((SparseAffine(((0, 0, 1), (0, 1, 2))),))
        result = generate_weights(programmer, task, 1, output_width=2)
        self.assertEqual(result.weights, (2.0,))
        self.assertEqual(generate_weights(programmer, task, 1).failure, "invalid_weights")

        nonfinite_padding = FrozenProgrammer((SparseAffine(((0, 0, 1), (0, 0, 1e308))),))
        invalid = generate_weights(nonfinite_padding, task, 1, output_width=2)
        self.assertIsNone(invalid.weights)
        self.assertEqual(invalid.failure, "invalid_weights")
