import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from rwsp.benchmark import GRAPH, RELATIONAL, TaskEnvelope, generate_weights
from rwsp.construction import ConstructorTurn
from rwsp.neural import Affine, FrozenProgrammer, SparseAffine, dump_programmer
from rwsp.relational import (
    INFERENCE_WORK, ROUND_INFERENCE_WORK, ROUND_WEIGHT_COUNT, WEIGHT_COUNT, RelationalCompositionGoal,
    RelationalGoal, RelationalRule, Scene, composition_reference_programmer, evaluate_relational,
    reference_programmer, relational_matches, round_reference_programmer, round_reference_rows, score_relational,
)
from rwsp.relational_demo import offline_constructor, replay, run_fixture


class RelationalFixtureTest(unittest.TestCase):
    def test_historical_split_fixtures_keep_their_evidence_at_seed_42(self):
        def without_timings(value):
            if type(value) is dict:
                return {key: 0 if key == "elapsed_ns" else without_timings(item) for key, item in value.items()}
            if type(value) in (list, tuple):
                return [without_timings(item) for item in value]
            return value

        for full_round, expected in (
            (False, "07319d30659dda0b51ca7c89e73c8eb52f9967a0791ed9baf007939b511a7e7c"),
            (True, "b0e182fd56c934e12941c49d7170b4566b31a2ddda5e5b8c5888ac9e3ae49485"),
        ):
            with self.subTest(full_round=full_round):
                report = run_fixture(seed=42, full_round=full_round)
                fixture = json.dumps(without_timings(report), sort_keys=True, separators=(",", ":")).encode("ascii")
                self.assertEqual(sha256(fixture).hexdigest(), expected)
                self.assertTrue(replay(json.loads(fixture))["exact_success"])

    def test_composition_round_freezes_before_drawing_unworked_rules(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_fixture(
            protocol="rwsp-relational-fixture-v3", constructor=constructor, seed_source=seed_source,
        )
        public = contexts[0]["development_tasks"]
        self.assertEqual({(row["goal"]["rule"], row["goal"]["exclude_reciprocal"]) for row in public.values()}, {
            ("color", False), ("any", False),
        })
        heldout = report["manifest"]["tasks"]
        self.assertEqual([(row["goal"]["rule"], row["goal"]["exclude_reciprocal"]) for row in heldout], [
            ("color", False), ("any", True), ("all", False), ("all", True),
        ])
        public_scenes = {scene["instance_id"] for row in public.values() for scene in row["instances"]}
        for task in heldout:
            self.assertEqual(task["family_version"], "rwsp-relational-selection-v3")
            self.assertNotIn(task["task_id"], public)
            self.assertTrue(public_scenes.isdisjoint(scene["instance_id"] for scene in task["instances"]))
        self.assertEqual(replay(json.loads(json.dumps(report)))["correct_instances"], 32)
        self.assertTrue(all(not swap["result"]["exact_success"] for swap in report["result"]["weight_swaps"]))

    def test_offline_round_replays_exact_and_instance_outcomes_for_every_tier(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "round.json"
            run = self.command("run", report, "--seed", "42", "--round")
            self.assertEqual(run.returncode, 0, run.stderr)
            playback = self.command("replay", report)
            self.assertEqual(playback.returncode, 0, playback.stderr)
            summary = json.loads(run.stdout)
            self.assertEqual(json.loads(playback.stdout), summary)
            self.assertEqual((summary["correct_tasks"], summary["total_tasks"]), (4, 4))
            self.assertEqual((summary["correct_instances"], summary["total_instances"]), (32, 32))
            self.assertEqual(set(summary["tiers"]), {"simple", "interacting", "quantifier", "exception"})
            for tier in summary["tiers"].values():
                self.assertEqual((tier["correct_tasks"], tier["total_tasks"]), (1, 1))
                self.assertEqual((tier["correct_instances"], tier["total_instances"]), (8, 8))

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

    def test_round_swaps_generated_weights_on_a_shared_conditioning_witness(self):
        report = run_fixture(seed=42, full_round=True)
        fixture = report["manifest"]
        pair = fixture["conditioning_pair"]
        witness = pair["instance_id"]
        first, second = pair["task_ids"]
        tasks = {task["task_id"]: task for task in fixture["tasks"]}
        self.assertEqual(tasks[first]["instances"], tasks[second]["instances"])
        self.assertEqual(tasks[first]["instances"][0]["instance_id"], witness)

        results = report["result"]["tasks"]
        self.assertNotEqual(results[first]["instances"][0]["expected"], results[second]["instances"][0]["expected"])
        directions = ((first, second), (second, first))
        for swap, (source, destination) in zip(report["result"]["weight_swaps"], directions, strict=True):
            self.assertEqual((swap["from_task_id"], swap["to_task_id"]), (source, destination))
            self.assertEqual(swap["result"]["weights_sha256"], results[source]["weights_sha256"])
            self.assertEqual(swap["result"]["instances"][0]["instance_id"], witness)
            self.assertTrue(results[destination]["exact_success"])
            self.assertFalse(swap["result"]["exact_success"])
            self.assertLess(swap["result"]["correct_instances"], results[destination]["correct_instances"])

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

    def test_round_excludes_development_goals_and_scenes_from_the_holdout(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_fixture(constructor=constructor, seed_source=seed_source, full_round=True)
        development = contexts[0]["development_tasks"]
        public_scenes = {
            instance["instance_id"] for task in development.values() for instance in task["instances"]
        }
        for task in report["manifest"]["tasks"]:
            self.assertNotIn(task["task_id"], development)
            heldout_scenes = {instance["instance_id"] for instance in task["instances"]}
            self.assertEqual(len(heldout_scenes), 8)
            self.assertTrue(heldout_scenes.isdisjoint(public_scenes))

        report["result"]["tiers"]["quantifier"]["correct_instances"] = 7
        with self.assertRaisesRegex(ValueError, "differs from replay"):
            replay(report)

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
    def test_composed_quantifier_and_exception_both_affect_specialist_behavior(self):
        mixed = Scene((0, 0, 1, 1), ((0, 2), (0, 1), (1, 2), (2, 1)))
        all_match = Scene((0, 0, 1, 1), ((0, 2), (1, 3), (3, 1)))
        programmer = composition_reference_programmer()
        for rule, exception, expected in (
            (RelationalRule.ANY, False, ((0, 1), (0, 1))),
            (RelationalRule.ALL, False, ((1,), (0, 1))),
            (RelationalRule.ANY, True, ((0,), (0,))),
            (RelationalRule.ALL, True, ((), (0,))),
        ):
            with self.subTest(rule=rule, exception=exception):
                goal = RelationalCompositionGoal(0, 1, rule, exception)
                result = evaluate_relational(programmer, goal, (mixed, all_match))
                self.assertTrue(result.exact_success)
                self.assertEqual(tuple(row.expected for row in result.instances), expected)
                self.assertEqual(tuple(row.observed for row in result.instances), expected)

    def test_generation_timing_includes_validation_when_work_budget_blocks_execution(self):
        artifact = dump_programmer(reference_programmer())
        with patch("rwsp.benchmark.perf_counter_ns", side_effect=(100, 130)):
            result = generate_weights(artifact, RelationalGoal(0, 1).envelope(), WEIGHT_COUNT, generation_limit=0)
        self.assertEqual(result.failure, "generation_budget")
        self.assertEqual((result.generation.work_used, result.generation.elapsed_ns), (0, 30))

    def test_one_frozen_programmer_generates_each_rule_on_the_same_scene(self):
        scene = Scene((0, 0, 0, 1), ((0, 1), (0, 3), (1, 0), (1, 3), (2, 1), (3, 1)))
        no_match = Scene((0, 1, 0, 1), ((0, 1),))
        programmer = round_reference_programmer()
        for rule, expected in (
            (RelationalRule.COLOR, ((0, 1, 2), (0, 2))),
            (RelationalRule.ANY, ((0, 1, 2), ())),
            (RelationalRule.ALL, ((2,), ())),
            (RelationalRule.UNLESS, ((0, 2), ())),
        ):
            with self.subTest(rule=rule):
                goal = RelationalGoal(0, 0, rule)
                result = evaluate_relational(programmer, goal, (scene, no_match))
                self.assertTrue(result.exact_success)
                self.assertEqual(tuple(row.expected for row in result.instances), expected)
                self.assertEqual(tuple(row.observed for row in result.instances), expected)

    def test_round_specialist_can_read_a_declared_prefix_of_a_shared_programmer(self):
        goal = RelationalGoal(0, 1, RelationalRule.UNLESS)
        scene = Scene((0, 0, 0, 1), ((0, 1), (1, 0), (0, 3), (2, 3)))
        programmer = FrozenProgrammer((SparseAffine(round_reference_rows() + ((42,),)),))
        self.assertEqual(goal.envelope().encoded(), (RELATIONAL, 0, 1, 0, 0, 0, 1) + (0,) * 18)
        self.assertEqual(evaluate_relational(programmer, goal, (scene,)).failure, "invalid_weights")

        result = evaluate_relational(programmer, goal, (scene,), output_width=ROUND_WEIGHT_COUNT + 1)
        self.assertTrue(result.exact_success)
        self.assertEqual(result.instances[0].observed, (2,))
        self.assertEqual(result.instances[0].inference.work_used, ROUND_INFERENCE_WORK)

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

        self.assertTrue(relational_matches([2, 0, 2], first, scene))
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
