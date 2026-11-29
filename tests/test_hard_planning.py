import json
import unittest
from dataclasses import replace
from itertools import groupby

from rwsp import hard_planning as planning
from rwsp.neural import ARTIFACT_FORMAT
from rwsp.row_program import compile_rows


class HardPlanningTest(unittest.TestCase):
    def test_cap_switches_the_unique_optimal_first_job_beyond_three_step_lookahead(self):
        chain = {(0, 1), (1, 2), (2, 3)}
        goal = planning.PlanningGoal(
            (1, 1, 1, 1, 3), (1, 2, 3, 4, 1), 3,
            tuple(int(edge in chain) for edge in planning.PRECEDENCE_PAIRS),
        )
        scenario = planning.Scenario((1, 1, 1, 1, 1), (1, 1, 1, 9, 7))
        high_cap = replace(goal, resource_cap=4)

        self.assertEqual(planning.certify_planning(goal, scenario), (7, ((4, planning.STOP),)))
        self.assertEqual(planning.certify_planning(high_cap, scenario), (12, ((0, 1, 2, 3, planning.STOP),)))
        for max_jobs in (1, 2, 3):
            self.assertEqual(
                planning.certify_planning(high_cap, scenario, max_jobs=max_jobs), (7, ((4, planning.STOP),)),
            )
        self.assertEqual(
            planning.score_plan(high_cap, scenario, (4, planning.STOP)).objective_gap, 5,
        )
        self.assertEqual(planning.greedy_plan(high_cap, scenario), (4, planning.STOP))

        programmer = planning.reference_programmer()
        low = planning.evaluate_planning(programmer, goal, (scenario,))
        high = planning.evaluate_planning(programmer, high_cap, (scenario,))
        self.assertTrue(low.exact_success)
        self.assertTrue(high.exact_success)
        self.assertNotEqual(low.weights_sha256, high.weights_sha256)
        self.assertEqual(low.instances[0].actions, (4, planning.STOP))
        self.assertEqual(high.instances[0].actions, (0, 1, 2, 3, planning.STOP))

    def test_draw_pairs_one_observation_and_keeps_the_other_cases_fresh(self):
        programmer = planning.reference_programmer()
        development = planning.round_development_tasks()
        public_goals = {goal for goal, _ in development}
        public_cases = {case for _, cases in development for case in cases}
        for seed in (0, 42, 2**128 - 1):
            with self.subTest(seed=seed):
                tasks = planning.draw_planning_round(seed)
                self.assertEqual(tasks, planning.draw_planning_round(seed))
                self.assertEqual(len(tasks), len(planning.PLANNING_TIERS))
                by_tier = dict(zip(planning.PLANNING_TIERS, tasks, strict=True))
                (first_goal, first_cases), (second_goal, second_cases) = (
                    by_tier[tier] for tier in planning.CONDITIONING_TIERS
                )
                shared = first_cases[0]
                self.assertEqual(shared, second_cases[0])
                self.assertNotIn(shared, public_cases)
                first_plans = planning.certify_planning(first_goal, shared)[1]
                second_plans = planning.certify_planning(second_goal, shared)[1]
                self.assertTrue(set(first_plans).isdisjoint(second_plans))
                self.assertNotEqual(first_plans[0][0], second_plans[0][0])
                seen = set(public_cases) | {shared}
                for goal, cases in tasks:
                    self.assertNotIn(goal, public_goals)
                    self.assertEqual(len(set(cases)), planning.SCENARIOS_PER_TASK)
                    fresh = set(cases) - {shared}
                    self.assertTrue(seen.isdisjoint(fresh))
                    seen.update(fresh)
                    self.assertTrue(any(
                        planning.optimal_reward(goal, case) > planning.certify_planning(goal, case, max_jobs=3)[0]
                        for case in cases
                    ))
                    self.assertTrue(planning.evaluate_planning(programmer, goal, cases).exact_success)

    def test_frozen_row_program_solves_every_job_and_spends_work_on_stop(self):
        rows = []
        for row, repeats in groupby(planning.reference_rows()):
            count = len(tuple(repeats))
            rows.append(list(row) if count == 1 else {"repeat": count, "rows": [list(row)]})
        artifact = json.dumps(compile_rows({
            "format": ARTIFACT_FORMAT, "layers": [{"op": "sparse_affine", "rows": rows}],
        })).encode("ascii")
        goal = planning.PlanningGoal((4,) * 5, (15,) * 5, 20, (0,) * 12)
        scenario = planning.Scenario((3,) * 5, (9,) * 5)
        optimum, plans = planning.certify_planning(goal, scenario)
        self.assertEqual((optimum, len(plans)), (45, 120))
        self.assertTrue(planning.score_plan(goal, scenario, (4, 3, 2, 1, 0, planning.STOP)).terminated)
        self.assertTrue(planning.score_plan(goal, scenario, (4, 3, 2, 1, 0, planning.STOP)).actions_legal)

        exact = planning.evaluate_planning(artifact, goal, (scenario,))
        self.assertTrue(exact.exact_success)
        self.assertEqual(exact.instances[0].actions, (0, 1, 2, 3, 4, planning.STOP))
        self.assertEqual(exact.instances[0].inference.work_used, planning.INFERENCE_WORK)

        truncated = planning.evaluate_planning(
            artifact, goal, (scenario,), inference_limit=planning.INFERENCE_WORK - 1,
        )
        self.assertEqual(truncated.failure, "inference_budget")
        self.assertEqual(truncated.instances[0].objective, 45)
        self.assertFalse(truncated.instances[0].terminated)

        overflow = planning.score_planning((1.7e308,) * planning.WEIGHT_COUNT, goal, (scenario,))
        self.assertEqual(overflow.failure, "invalid_inference")
