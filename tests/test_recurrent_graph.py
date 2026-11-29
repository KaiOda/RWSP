import unittest
from dataclasses import replace
from itertools import combinations

from rwsp import recurrent_graph as graph


class RecurrentGraphTest(unittest.TestCase):
    def test_reward_swap_changes_the_unique_optimum_on_the_same_observation(self):
        goal = graph.WeightedGraphGoal(
            ((1, 1, 1), (1, 0, 1)), ((0, 1, 1, 1, 0, 1), (1, 0, 1, 1, 1, 0)), (1, 2), (1, 3),
        )
        left_edges = {(0, 1), (1, 4), (2, 5)}
        right_edges = {(0, 2), (1, 5), (3, 4)}
        case = graph.WeightedGraph(
            (0, 1, 1, 0, 0, 1), (2, 1, 4, 1, 1, 4),
            tuple((int(edge in left_edges), int(edge in right_edges)) for edge in combinations(range(6), 2)),
        )
        other = replace(goal, reward_multipliers=(3, 1))
        left, right = (1, 0, 2, 1, 1, 2), (2, 0, 0, 1, 1, 2)
        self.assertEqual(goal.envelope().encoded(), (
            2, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 2, 1, 3, 4, 0,
        ))
        self.assertEqual(graph.graph_observation(case), case.attributes + case.rewards + (
            1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0,
        ))
        self.assertEqual(graph.accepted_assignments(goal, case), (left,))
        self.assertEqual(graph.verify_assignments(other, case), (right,))
        self.assertEqual(graph.solve_graph(goal, case), left)
        self.assertTrue(graph.graph_matches(list(right), other, case))
        self.assertFalse(graph.graph_matches(right, goal, case))
        self.assertFalse(graph.graph_matches((True, *right[1:]), other, case))

    def test_frozen_specialist_scores_tied_optima_and_enforces_execution_bounds(self):
        goal = graph.WeightedGraphGoal(((1, 1, 1),) * 2, ((1,) * 6,) * 2, (0, 0), (1, 2))
        case = graph.WeightedGraph((0, 1, 0, 1, 0, 1), (4, 2, 3, 1, 2, 3), ((0, 0),) * 15)
        reference = graph.reference_programmer()
        result = graph.evaluate_graph(reference, goal, (case,))
        self.assertTrue(result.exact_success)
        self.assertEqual(result.instances[0].inference.work_used, 2_943_096)
        self.assertEqual(len(graph.verify_assignments(goal, case)), 64)
        self.assertEqual(graph.accepted_assignments(goal, case), graph.verify_assignments(goal, case))

        weights = [0] * graph.WEIGHT_COUNT
        weights[-7] = 1  # Favor label 1 at each vertex in the final affine readout.
        result = graph.score_graph(weights, goal, (case,))
        self.assertTrue(result.exact_success)
        self.assertEqual(result.instances[0].observed, (1,) * 6)
        self.assertEqual(result.instances[0].objective_gap, 0)
        suboptimal = graph.score_graph(weights, replace(goal, label_two_quota=(0, 6)), (case,)).instances[0]
        self.assertEqual((suboptimal.failure, suboptimal.objective_gap), ("suboptimal", 21))
        illegal = graph.score_graph(weights, replace(goal, label_two_quota=(1, 6)), (case,)).instances[0]
        self.assertEqual((illegal.failure, illegal.objective_gap), ("quota_constraint", None))
        self.assertEqual(graph.score_graph(weights, goal, (case,), inference_limit=2_943_095).failure, "inference_budget")
        self.assertEqual(graph.evaluate_graph(reference, goal, (case,), generation_limit=0).failure, "generation_budget")
        self.assertEqual(graph.score_graph(weights[:-1], goal, (case,)).failure, "invalid_weights")
        weights[3] = 1e308
        self.assertEqual(graph.score_graph(weights, goal, (case,)).failure, "invalid_inference")

    def test_both_edge_constraints_apply_and_infeasible_cases_are_rejected(self):
        goal = graph.WeightedGraphGoal(
            ((1, 0, 0), (0, 1, 0)), ((1,) * 6, (1, 0, 1, 1, 1, 1)), (0, 0), (1, 1),
        )
        case = graph.WeightedGraph((0, 1, 0, 1, 0, 1), (1,) * 6, ((1, 1),) + ((0, 0),) * 14)
        left_only = replace(case, edges=((1, 0),) + case.edges[1:])
        self.assertEqual(graph.solve_graph(goal, left_only), (0, 1, 0, 1, 0, 1))
        for observed in (case, replace(case, edges=((0, 1),) + case.edges[1:])):
            self.assertEqual(graph.accepted_assignments(goal, observed), ())
            self.assertEqual(graph.verify_assignments(goal, observed), ())
        with self.assertRaisesRegex(ValueError, "satisfiability witness"):
            graph.evaluate_graph(graph.reference_programmer(), goal, (case,))

    def test_holdout_recombines_known_edge_tables_and_distinguishes_shared_inputs(self):
        public = graph.development_tasks()
        tasks = graph.draw_round(42)
        self.assertEqual(tasks, graph.draw_round(42))
        self.assertEqual(tuple(tier for tier, _, _ in tasks), ("quota", "weighted", "weighted"))
        public_ids = {case.instance_id for _, _, cases in public for case in cases}
        public_pairs = {goal.edge_compatibility for _, goal, _ in public}
        self.assertTrue({goal.task_id for _, goal, _ in public}.isdisjoint(goal.task_id for _, goal, _ in tasks))
        self.assertTrue(public_ids.isdisjoint(case.instance_id for _, _, cases in tasks for case in cases))
        self.assertEqual(len({case for _, _, cases in tasks for case in cases}), 23)
        self.assertEqual(tasks[1][2][0], tasks[2][2][0])
        left, right = (graph.verify_assignments(goal, cases[0]) for _, goal, cases in tasks[1:])
        self.assertTrue(left and right and set(left).isdisjoint(right))

        reference = graph.reference_programmer()
        for _, goal, cases in tasks:
            with self.subTest(goal=goal):
                self.assertEqual(len(set(cases)), 8)
                self.assertNotIn(goal.edge_compatibility, public_pairs)
                for channel in range(2):
                    self.assertIn(goal.edge_compatibility[channel], {pair[channel] for pair in public_pairs})
                winners = [graph.verify_assignments(goal, case) for case in cases]
                self.assertTrue(all(winners))
                self.assertEqual(winners, [graph.accepted_assignments(goal, case) for case in cases])
                greedy = sum(graph.shortcut_assignment(goal, case) in accepted
                             for case, accepted in zip(cases, winners, strict=True))
                self.assertGreater(greedy, 0)
                self.assertLess(greedy, 8)
                first, second = goal.edge_compatibility
                variants = (
                    replace(goal, edge_compatibility=((1,) * 6, second)),
                    replace(goal, edge_compatibility=(first, (1,) * 6)),
                    replace(goal, label_two_quota=(0, 6)),
                )
                for variant in variants:
                    alternate = [graph.verify_assignments(variant, case) for case in cases]
                    self.assertTrue(any(other and set(actual).isdisjoint(other)
                                        for actual, other in zip(winners, alternate, strict=True)))
                self.assertTrue(graph.evaluate_graph(reference, goal, cases).exact_success)


if __name__ == "__main__":
    unittest.main()
