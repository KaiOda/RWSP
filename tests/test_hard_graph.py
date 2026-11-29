import unittest
from dataclasses import replace

from rwsp import hard_graph
from rwsp.benchmark import GRAPH, generate_weights


class SignedGraphTest(unittest.TestCase):
    def test_selected_intermediate_changes_required_parity_and_keeps_quota(self):
        graph = hard_graph.SignedGraph(
            (0, 1, 1, 0, 0),
            (1, 0, 0, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 1, 0, 0, 0, 0, 0),
            (0, 0, 1, 0, 0, 1, 0, 0, 0, 0),
        )
        allowed = ((1, 0), (1, 1))
        through_zero = hard_graph.SignedGraphGoal(allowed, (1, 0), (1, 1))
        through_one = hard_graph.SignedGraphGoal(allowed, (0, 1), (1, 1))
        self.assertEqual(through_zero.envelope().encoded(), (GRAPH, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 3) + (0,) * 11)
        self.assertEqual(hard_graph.graph_observation(graph), graph.attributes + graph.edge_mask + graph.edge_sign + graph.hop_mask)
        self.assertEqual(hard_graph.accepted_assignments(through_zero, graph), ((0, 1, 0, 0, 0),))
        self.assertEqual(hard_graph.solve_graph(through_zero, graph), (0, 1, 0, 0, 0))
        self.assertEqual(hard_graph.accepted_assignments(through_one, graph), ((0, 0, 1, 0, 0),))
        self.assertIsNone(hard_graph.solve_graph(hard_graph.SignedGraphGoal(allowed, (1, 0), (2, 2)), graph))

    def test_frozen_reference_and_alternate_outputs_pass_exact_scoring(self):
        graph = hard_graph.SignedGraph((0, 1, 0, 0, 1), *((0,) * 10,) * 3)
        goal = hard_graph.SignedGraphGoal(((1, 1), (1, 1)), (1, 1), (2, 2))
        result = hard_graph.evaluate_graph(hard_graph.reference_programmer(), goal, (graph,))
        self.assertTrue(result.exact_success)
        self.assertEqual(result.instances[0].observed, (0, 0, 0, 1, 1))
        self.assertEqual(result.instances[0].inference.work_used, hard_graph.INFERENCE_WORK)

        weights = [0] * hard_graph.WEIGHT_COUNT
        self.assertEqual(hard_graph.score_graph(weights, goal, (graph,)).failure, "quota_constraint")
        weights[-1 - (31 - 0b10100) * 16] = 1  # Favor 10100 in the final affine rows.
        self.assertTrue(hard_graph.score_graph(weights, goal, (graph,)).exact_success)
        result = hard_graph.score_graph(weights, goal, (graph,), inference_limit=hard_graph.INFERENCE_WORK - 1)
        self.assertEqual(result.failure, "inference_budget")

    def test_draw_holds_out_compositions_and_rejects_signed_only_and_affine_shortcuts(self):
        public = hard_graph.graph_development_tasks()
        drawn = hard_graph.draw_graph_round(42)
        self.assertEqual(drawn, hard_graph.draw_graph_round(42))
        self.assertEqual([tier for tier, _, _ in drawn], ["signed", "two_hop", "two_hop"])
        self.assertTrue({goal.task_id for _, goal, _ in public}.isdisjoint(goal.task_id for _, goal, _ in drawn))
        self.assertTrue({case.instance_id for _, _, batch in public for case in batch}.isdisjoint(
            case.instance_id for _, _, batch in drawn for case in batch
        ))
        self.assertEqual(drawn[1][2], drawn[2][2])
        reference = hard_graph.reference_programmer()
        for _, goal, cases in drawn:
            self.assertEqual(len(set(cases)), 8)
            self.assertTrue(hard_graph.evaluate_graph(reference, goal, cases).exact_success)
        for _, goal, cases in drawn[1:]:
            signed_only = generate_weights(reference, replace(goal, lens=(0, 0)).envelope(), hard_graph.WEIGHT_COUNT)
            result = hard_graph.score_graph(signed_only.weights, goal, cases)
            self.assertGreater(result.correct_instances, 0)
            self.assertFalse(result.exact_success)

        # Both diagonals have the same sum of raw observations and different unique labels.
        # The difference of two affine scores cannot favor each label on its own diagonal.
        by_label = {}
        for case in drawn[1][2][:4]:
            accepted, = hard_graph.accepted_assignments(drawn[1][1], case)
            by_label.setdefault(accepted, []).append(hard_graph.graph_observation(case))
        self.assertEqual(sorted(map(len, by_label.values())), [2, 2])
        first, second = by_label.values()
        self.assertEqual(tuple(map(sum, zip(*first, strict=True))), tuple(map(sum, zip(*second, strict=True))))
