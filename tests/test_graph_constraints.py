import unittest

from rwsp.graph import ROW_WIDTH, WEIGHT_COUNT, Graph
from rwsp.graph_constraints import (
    GraphConstraintGoal, evaluate_graph, graph_matches, reference_programmer, score_graph, solve_graph,
)


class GraphConstraintScoringTest(unittest.TestCase):
    def test_generated_and_alternate_solutions_pass_but_a_local_only_assignment_fails(self):
        graph = Graph((0, 1, 1, 1), ((0, 1),))
        goal = GraphConstraintGoal(((1, 0), (1, 1)), (0, 1, 0), (2, 2))
        self.assertEqual(goal.envelope().encoded(), (2, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0) + (0,) * 11)

        result = evaluate_graph(reference_programmer(), goal, (graph,))
        self.assertTrue(result.exact_success)
        self.assertEqual(result.instances[0].observed, (0, 1, 0, 1))

        weights = [0] * WEIGHT_COUNT
        weights[7 * ROW_WIDTH - 1] = 1  # Favor 0110 instead of 0101.
        alternative = score_graph(weights, goal, (graph,))
        self.assertTrue(alternative.exact_success)
        self.assertEqual(alternative.instances[0].observed, (0, 1, 1, 0))

        weights[5 * ROW_WIDTH - 1] = 2  # Favor 0100, which passes the node and edge checks.
        local_only = score_graph(weights, goal, (graph,))
        self.assertEqual((local_only.exact_success, local_only.instances[0].failure), (False, "quota_constraint"))
        self.assertFalse(graph_matches((0, 1, 0, 0), goal, graph))

    def test_quota_can_make_a_locally_satisfiable_graph_ineligible(self):
        graph = Graph((0, 1, 0, 1), ((0, 1), (2, 3)))
        masks, compatibility = ((1, 1), (1, 1)), (0, 1, 0)
        self.assertIsNotNone(solve_graph(GraphConstraintGoal(masks, compatibility, (2, 3)), graph))
        for bounds in ((1, 1), (3, 4)):
            with self.subTest(bounds=bounds):
                goal = GraphConstraintGoal(masks, compatibility, bounds)
                self.assertIsNone(solve_graph(goal, graph))
                with self.assertRaisesRegex(ValueError, "satisfiability witness"):
                    evaluate_graph(None, goal, (graph,))

        for bounds in ((-1, 2), (3, 2), (0, 5), (False, 1)):
            with self.subTest(invalid_bounds=bounds), self.assertRaisesRegex(ValueError, "ones quota"):
                GraphConstraintGoal(masks, compatibility, bounds)
