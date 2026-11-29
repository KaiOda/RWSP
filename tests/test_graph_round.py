import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rwsp.construction import ConstructorTurn
from rwsp.graph import ASSIGNMENTS
from rwsp.graph_constraints import graph_matches, solve_graph
from rwsp.graph_round import draw_graph_round, graph_development_tasks, offline_constructor, run_round


class GraphRoundTest(unittest.TestCase):
    def test_draw_holds_out_distinct_compositions_and_admits_only_satisfiable_graphs(self):
        tasks = draw_graph_round(42)
        self.assertEqual(tasks, draw_graph_round(42))
        self.assertNotEqual(tasks, draw_graph_round(43))
        self.assertEqual(tuple(tier for tier, _, _ in tasks), ("local", "local", "quota", "quota"))

        development = graph_development_tasks()
        private_ids = set()
        witness_graphs = {graph for _, graphs in development for graph in graphs}
        development_ids = {graph.instance_id for _, graphs in development for graph in graphs}
        for _, goal, graphs in tasks:
            self.assertNotIn(goal, [development_goal for development_goal, _ in development])
            self.assertEqual(len(graphs), 8)
            self.assertEqual(len({graph.instance_id for graph in graphs}), 8)
            for graph in graphs:
                self.assertNotIn(graph.instance_id, development_ids)
                self.assertEqual(set(graph.attributes), {0, 1})
                self.assertTrue(graph.edges)
                self.assertTrue(graph_matches(solve_graph(goal, graph), goal, graph))
                private_ids.add(graph.instance_id)
                witness_graphs.add(graph)
        self.assertEqual(len(private_ids), 24)
        goals = tuple(goal for goal, _ in development) + tuple(goal for _, goal, _ in tasks)
        behaviors = {
            tuple(graph_matches(assignment, goal, graph) for graph in witness_graphs for assignment in ASSIGNMENTS)
            for goal in goals
        }
        self.assertEqual(len(behaviors), len(goals))

        _, lower, paired_graphs = tasks[2]
        _, higher, other_graphs = tasks[3]
        self.assertEqual(paired_graphs, other_graphs)
        self.assertEqual(lower.allowed_labels, higher.allowed_labels)
        self.assertEqual(lower.edge_compatibility, higher.edge_compatibility)
        lower_valid = {values for values in ASSIGNMENTS if graph_matches(values, lower, paired_graphs[0])}
        higher_valid = {values for values in ASSIGNMENTS if graph_matches(values, higher, paired_graphs[0])}
        self.assertTrue(lower_valid)
        self.assertTrue(higher_valid)
        self.assertFalse(lower_valid & higher_valid)

    def test_offline_round_reports_reference_and_local_only_results_and_replays(self):
        def command(*args):
            return subprocess.run(
                [sys.executable, "-m", "rwsp.graph_round", *map(str, args)], capture_output=True, text=True, check=False,
            )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph-round.json"
            run = command("run", path, "--seed", 42)
            self.assertEqual(run.returncode, 0, run.stderr)
            replay = command("replay", path)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            summary = json.loads(run.stdout)
            self.assertEqual(json.loads(replay.stdout), summary)
            self.assertEqual((summary["correct_tasks"], summary["total_tasks"]), (4, 4))
            self.assertEqual((summary["correct_instances"], summary["total_instances"]), (32, 32))
            quota = summary["tiers"]["quota"]
            self.assertEqual((quota["correct_tasks"], quota["correct_instances"], quota["instance_failures"]), (2, 16, {}))
            shortcut = summary["local_only"]["tiers"]
            self.assertEqual((shortcut["local"]["correct_tasks"], shortcut["local"]["correct_instances"]), (2, 16))
            self.assertEqual((shortcut["quota"]["correct_tasks"], shortcut["quota"]["correct_instances"]), (1, 8))
            self.assertEqual(shortcut["quota"]["task_failures"], {"quota_constraint": 1})
            self.assertEqual(shortcut["quota"]["instance_failures"], {"quota_constraint": 8})

            report = json.loads(path.read_bytes())
            self.assertEqual(report["manifest"]["version"], "rwsp-graph-round-manifest-v2")
            witness = report["manifest"]["conditioning_pair"]
            paired_ids = witness["task_ids"]
            first, second = (witness["accepted_assignments"][task_id] for task_id in paired_ids)
            self.assertTrue(first and second)
            self.assertFalse(set(map(tuple, first)) & set(map(tuple, second)))
            report["result"]["local_only"]["tiers"]["quota"]["instance_failures"] = {}
            path.write_text(json.dumps(report), encoding="utf-8")
            changed = command("replay", path)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("differs from replay", changed.stderr)

    def test_round_draw_begins_after_a_valid_submission_and_context_stays_public(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = run_round(constructor=constructor, seed_source=seed_source)
        context = json.dumps(contexts[0])
        for task in report["manifest"]["tasks"]:
            self.assertNotIn(task["task_id"], context)
            for instance in task["instances"]:
                self.assertNotIn(instance["instance_id"], context)

        def no_submission(context):
            turn = offline_constructor(context)
            return ConstructorTurn({
                **turn.action, "action": "test", "task_id": next(iter(context["development_tasks"])),
            })

        with self.assertRaisesRegex(ValueError, "action_budget"):
            run_round(constructor=no_submission, seed_source=lambda _: self.fail("drew before a valid submission"))
