import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rwsp.benchmark import GRAPH, generate_weights
from rwsp.construction import ConstructorTurn
from rwsp.graph import (
    INFERENCE_WORK, WEIGHT_COUNT, Graph, GraphGoal, evaluate_graph, graph_matches, graph_observation,
    reference_programmer, score_graph, solve_graph,
)
from rwsp.graph_demo import offline_constructor, replay, run_fixture
from rwsp.neural import FrozenProgrammer, SparseAffine


class GraphFixtureTest(unittest.TestCase):
    def test_offline_run_replays_frozen_artifact_manifest_and_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "graph-round.json"
            run = self.command("run", path, "--seed", "42")
            self.assertEqual(run.returncode, 0, run.stderr)
            replayed = self.command("replay", path)
            self.assertEqual(replayed.returncode, 0, replayed.stderr)
            summary = json.loads(run.stdout)
            self.assertEqual(json.loads(replayed.stdout), summary)
            self.assertTrue(summary["exact_success"])
            self.assertEqual((summary["correct_instances"], summary["total_instances"]), (8, 8))
            for field in ("artifact_sha256", "manifest_sha256", "weights_sha256"):
                self.assertEqual(len(summary[field]), 64)

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "rwsp.graph_demo", *map(str, args)],
            capture_output=True, text=True, check=False,
        )

    def test_holdout_draw_starts_after_submission_and_excludes_development_data(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_fixture(constructor=constructor, seed_source=seed_source)
        task = report["manifest"]["task"]
        public_context = json.dumps(contexts[0])
        self.assertNotIn(task["task_id"], public_context)
        instance_ids = [record["instance_id"] for record in task["instances"]]
        self.assertEqual(len(set(instance_ids)), 8)
        for instance_id in instance_ids:
            self.assertNotIn(instance_id, public_context)

        def no_submission(context):
            turn = offline_constructor(context)
            return ConstructorTurn({
                **turn.action, "action": "test", "task_id": next(iter(context["development_tasks"])),
            })

        with self.assertRaisesRegex(ValueError, "action_budget"):
            run_fixture(
                constructor=no_submission,
                seed_source=lambda _: self.fail("opened the holdout without a frozen submission"),
            )

    def test_replay_rejects_tampered_evidence(self):
        original = json.dumps(run_fixture(seed=42))
        for path, replacement in (
            (("construction", "events", 0, "candidate", "layers", 0, "rows", 0, 0), 1),
            (("manifest", "task", "instances", 0, "instance_id"), "substituted-instance"),
            (("result", "correct_instances"), 7),
            (("result", "generation", "elapsed_ns"), True),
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


class GraphScoringTest(unittest.TestCase):
    def test_compatible_alternate_labeling_is_accepted_alongside_the_witness(self):
        graph = Graph((0, 1, 1, 1), ((0, 1), (2, 3)))
        goal = GraphGoal(((1, 0), (1, 1)), (0, 1, 0))
        self.assertEqual(goal.envelope().encoded(), (GRAPH, 1, 0, 1, 1, 0, 1, 0) + (0,) * 17)
        self.assertEqual(graph_observation(graph), (0, 1, 1, 1, 1, 0, 0, 0, 0, 1))
        first, second = (0, 1, 0, 1), (0, 1, 1, 0)
        reference = evaluate_graph(reference_programmer(), goal, (graph,))
        self.assertTrue(reference.exact_success)
        self.assertEqual(reference.instances[0].observed, first)
        self.assertEqual(solve_graph(goal, graph), first)

        # The seventh candidate row is 0110. Favor it on every observation.
        weights = [0] * WEIGHT_COUNT
        weights[7 * 11 - 1] = 1
        alternative = score_graph(weights, goal, (graph,))
        self.assertTrue(alternative.exact_success)
        self.assertEqual(alternative.instances[0].observed, second)

        edge_failure = score_graph([0] * WEIGHT_COUNT, goal, (graph,))
        self.assertEqual((edge_failure.exact_success, edge_failure.instances[0].failure), (False, "edge_constraint"))

        for invalid in ((1, 0, 1, 0), (0, 0, 0, 1), (0, 1, 0), (0, 1, 0, False), (0, 1, 0, 2)):
            with self.subTest(invalid=invalid):
                self.assertFalse(graph_matches(invalid, goal, graph))

    def test_task_swap_can_miss_one_graph_and_fail_exact_task_success(self):
        first = Graph((0, 1, 1, 1), ((0, 1),))
        second = Graph((1, 0, 1, 1), ((0, 1),))
        goal = GraphGoal(((1, 0), (1, 1)), (0, 1, 0))
        swapped = GraphGoal(((1, 1), (1, 1)), (0, 1, 0))
        programmer = reference_programmer()
        self.assertTrue(evaluate_graph(programmer, goal, (first, second)).exact_success)
        weights = generate_weights(programmer, swapped.envelope(), WEIGHT_COUNT).weights
        result = score_graph(weights, goal, (first, second))
        self.assertTrue(result.generation_success)
        self.assertFalse(result.exact_success)
        self.assertEqual((result.correct_instances, result.total_instances), (1, 2))
        self.assertEqual([instance.failure for instance in result.instances], [None, "node_constraint"])

    def test_unsatisfiable_graph_is_rejected_before_scoring(self):
        goal = GraphGoal(((1, 1), (1, 1)), (0, 1, 0))
        triangle = Graph((0, 1, 1, 1), ((0, 1), (0, 2), (1, 2)))
        self.assertIsNone(solve_graph(goal, triangle))
        with self.assertRaisesRegex(ValueError, "satisfiability witness"):
            evaluate_graph(reference_programmer(), goal, (triangle,))

    def test_failed_generations_and_inference_are_counted(self):
        goal = GraphGoal(((1, 0), (1, 1)), (0, 1, 0))
        graphs = (Graph((0, 1, 1, 1), ((0, 1),)),)
        wrong_shape = FrozenProgrammer((SparseAffine(((0,),)),))
        nonfinite = FrozenProgrammer((SparseAffine(((0, 0, 1e308),) + ((0,),) * (WEIGHT_COUNT - 1)),))
        for programmer, failure in (
            (None, "missing_artifact"),
            (b'{"format":"rwsp-neural-v1","layers":[{"op":"network"}]}', "invalid_artifact"),
            (wrong_shape, "invalid_weights"),
            (nonfinite, "invalid_weights"),
        ):
            with self.subTest(failure=failure):
                result = evaluate_graph(programmer, goal, graphs)
                self.assertFalse(result.exact_success)
                self.assertFalse(result.generation_success)
                self.assertEqual((result.failure, result.correct_instances, result.total_instances), (failure, 0, 1))

        result = evaluate_graph(reference_programmer(), goal, graphs, generation_limit=0)
        self.assertEqual((result.failure, result.generation.work_used), ("generation_budget", 0))
        result = evaluate_graph(reference_programmer(), goal, graphs, inference_limit=INFERENCE_WORK - 1)
        self.assertEqual((result.failure, result.instances[0].inference.work_used), ("inference_budget", 0))
        result = score_graph((1e308,) * WEIGHT_COUNT, goal, graphs)
        self.assertTrue(result.generation_success)
        self.assertFalse(result.exact_success)
        self.assertEqual((result.failure, result.instances[0].observed), ("invalid_inference", None))
