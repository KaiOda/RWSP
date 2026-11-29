import unittest
from dataclasses import replace

from rwsp import mixed_round
from rwsp import recurrent_planning as planning
from rwsp.benchmark import PLANNING, generate_weights
from rwsp.neural import dump_programmer, run


class RecurrentPlanningTest(unittest.TestCase):
    def test_frozen_programmer_conditions_the_legal_optimum_on_precedence(self):
        chain = {(0, 1), (1, 2), (2, 3)}
        join = {(0, 2), (1, 2), (2, 3)}
        goal = planning.PlanningGoal(
            (2, 1, 1, 2, 3), (11, 6, 8, 7, 4), 5,
            tuple(int(edge in chain) for edge in planning.PRECEDENCE_PAIRS),
        )
        other = replace(goal, precedence=tuple(int(edge in join) for edge in planning.PRECEDENCE_PAIRS))
        scenario = planning.Scenario((1, 1, 1, 2, 3), (1, 7, 4, 7, 7))
        self.assertEqual(planning.observation(scenario, time=1, spent=2, done={0}), (
            1, 2, 1, 0, 0, 0, 0, 1, 1, 1, 2, 3, 1, 7, 4, 7, 7,
        ))
        reference = planning.reference_programmer()
        self.assertEqual(planning.WEIGHT_COUNT, 823)
        self.assertEqual(planning.certify_planning(goal, scenario), (12, ((0, 1, 2, planning.STOP),)))
        self.assertEqual(planning.certify_planning(other, scenario), (14, ((1, 4, planning.STOP), (4, 1, planning.STOP))))
        left, right = (planning.evaluate_planning(reference, item, (scenario,)) for item in (goal, other))
        self.assertTrue(left.exact_success)
        self.assertTrue(right.exact_success)
        self.assertNotEqual(left.weights_sha256, right.weights_sha256)
        for item, result in ((goal, left), (other, right)):
            self.assertIsNone(planning.score_plan(item, scenario, result.instances[0].actions).failure)

    def test_development_and_rounds_use_distinct_compositions_and_shared_cases(self):
        public = planning.development_tasks()
        reference = planning.reference_programmer()

        def profile(goal):
            return tuple(sorted(zip(goal.costs, goal.deadlines, strict=True))), goal.resource_cap

        public_pairs = {(tier, profile(goal)) for tier, goal, _ in public}
        public_profiles = {value for _, value in public_pairs}
        public_cases = {case for _, _, cases in public for case in cases}
        self.assertEqual(len(public_pairs), len(public_profiles))
        held_out = planning.draw_round(42)
        self.assertEqual(held_out, planning.draw_round(42))
        self.assertTrue(public_cases.isdisjoint(case for _, _, cases in held_out for case in cases))
        self.assertEqual({profile(goal) for _, goal, _ in held_out}, public_profiles)
        self.assertTrue(public_pairs.isdisjoint((tier, profile(goal)) for tier, goal, _ in held_out))

        for tasks in (public, held_out):
            self.assertEqual(tuple(tier for tier, _, _ in tasks), ("chain", "fork", "join"))
            self.assertEqual(len({case for _, _, cases in tasks for case in cases}), 23)
            self.assertEqual(tasks[1][2][0], tasks[2][2][0])
            first, second = (planning.certify_planning(goal, cases[0])[1] for _, goal, cases in tasks[1:])
            self.assertGreaterEqual(min(map(len, first + second)), 3)
            self.assertTrue({plan[0] for plan in first}.isdisjoint(plan[0] for plan in second))
            for tier, goal, cases in tasks:
                with self.subTest(tier=tier, goal=goal):
                    self.assertEqual(len(set(cases)), 8)
                    results = planning.evaluate_planning(reference, goal, cases)
                    self.assertTrue(results.exact_success)
                    for case, result in zip(cases, results.instances, strict=True):
                        self.assertIsNone(planning.score_plan(goal, case, result.actions).failure)

    def test_execution_meters_stop_and_rejects_malformed_or_nonfinite_inputs(self):
        goal = planning.PlanningGoal((4,) * 5, (15,) * 5, 20, (0,) * 12)
        case = planning.Scenario((3,) * 5, (9,) * 5)
        artifact = dump_programmer(planning.reference_programmer())
        full = planning.evaluate_planning(artifact, goal, (case,)).instances[0]
        self.assertEqual(set(full.actions[:-1]), set(planning.JOBS))
        self.assertEqual(full.actions[-1], planning.STOP)
        self.assertEqual((full.objective, full.optimal_objective, full.terminated), (45, 45, True))
        self.assertEqual(full.inference.work_used, 567_290)

        limited = planning.evaluate_planning(artifact, goal, (case,), inference_limit=567_289).instances[0]
        self.assertEqual((limited.actions, limited.failure), (full.actions[:-1], "inference_budget"))
        self.assertEqual(limited.inference.work_used, 567_210)
        self.assertFalse(limited.terminated)
        unstarted = planning.evaluate_planning(artifact, goal, (case,), inference_limit=0).instances[0]
        self.assertEqual((unstarted.actions, unstarted.failure, unstarted.inference.work_used), ((), "inference_budget", 0))
        truncated = planning.evaluate_planning(artifact, goal, (case,), horizon=1).instances[0]
        self.assertEqual((truncated.actions, truncated.failure), (full.actions[:1], "horizon"))
        self.assertEqual(planning.evaluate_planning(artifact, goal, (case,), generation_limit=0).failure, "generation_budget")
        self.assertEqual(planning.evaluate_planning(b"{}", goal, (case,)).failure, "invalid_artifact")
        self.assertEqual(planning.evaluate_planning(None, goal, (case,)).failure, "missing_artifact")

        zeros = (0,) * planning.WEIGHT_COUNT
        for malformed in (zeros[:-1], (*zeros[:-1], True), (*zeros[:-1], float("nan")), (*zeros[:-1], float("inf"))):
            self.assertEqual(planning.score_planning(malformed, goal, (case,)).failure, "invalid_weights")
        illegal = planning.score_planning(zeros, goal, (case,)).instances[0]
        self.assertEqual((illegal.actions, illegal.failure, illegal.objective), ((0, 0), "illegal_action", 9))
        overflow = planning.score_planning((1.7e308,) * planning.WEIGHT_COUNT, goal, (case,)).instances[0]
        self.assertEqual((overflow.actions, overflow.failure), ((), "invalid_inference"))
        self.assertLessEqual(overflow.inference.work_used, overflow.inference.work_limit)
        with self.assertRaisesRegex(ValueError, "planning scenarios"):
            planning.evaluate_planning(artifact, goal, (object(),))

    def test_mixed_reference_preserves_other_family_weights_and_planning_padding(self):
        base = mixed_round.reference_programmer(protocol=mixed_round.RECURRENT_PROTOCOL)
        reference = planning.mixed_reference(base)
        artifact = dump_programmer(reference)
        for task in mixed_round.development_tasks(protocol=mixed_round.RECURRENT_PROTOCOL):
            if task.envelope.family != PLANNING:
                encoded = task.envelope.encoded()
                self.assertEqual(run(reference, encoded), run(base, encoded))
        _, goal, cases = planning.development_tasks()[0]
        values = run(reference, goal.envelope().encoded())
        self.assertEqual(len(values), mixed_round.OUTPUT_WIDTH)
        self.assertTrue(all(value == 0 for value in values[planning.WEIGHT_COUNT:]))
        expected = generate_weights(planning.reference_programmer(), goal.envelope(), planning.WEIGHT_COUNT)
        self.assertEqual(values[:planning.WEIGHT_COUNT], expected.weights)
        self.assertTrue(planning.evaluate_planning(artifact, goal, cases, output_width=mixed_round.OUTPUT_WIDTH).exact_success)
