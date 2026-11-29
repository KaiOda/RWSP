import json
import unittest

from rwsp.construction import ConstructorTurn
from rwsp.planning import STOP, PlanningGoal, Scenario, certify_planning, greedy_plan, optimal_reward, score_plan
from rwsp.planning_demo import offline_constructor
from rwsp.planning_round import (
    PLANNING_TIERS, SCENARIOS_PER_TASK, draw_planning_round, replay, round_development_tasks, run_round,
)


class PlanningRoundTest(unittest.TestCase):
    def test_draw_balances_distinct_compositions_with_fresh_paired_scenarios(self):
        seed = 42
        tasks = draw_planning_round(seed)
        self.assertEqual(tasks, draw_planning_round(seed))
        self.assertNotEqual(tasks, draw_planning_round(43))
        self.assertEqual(len(tasks), len(PLANNING_TIERS))
        self.assertEqual(PLANNING_TIERS, ("resource", "deadline_precedence", "coupled"))
        resource, deadline, coupled = tasks
        self.assertEqual(deadline[1], coupled[1])
        self.assertTrue(set(resource[1]).isdisjoint(coupled[1]))

        development_tasks = round_development_tasks()
        development_goals = {goal for goal, _ in development_tasks}
        development_scenarios = {scenario for _, scenarios in development_tasks for scenario in scenarios}
        for goal, scenarios in tasks:
            self.assertNotIn(goal, development_goals)
            self.assertEqual(len(set(scenarios)), SCENARIOS_PER_TASK)
            self.assertTrue(development_scenarios.isdisjoint(scenarios))
            self.assertTrue(all(optimal_reward(goal, scenario) > 0 for scenario in scenarios))

        scenario = coupled[1][0]
        self.assertGreater(optimal_reward(deadline[0], scenario), optimal_reward(coupled[0], scenario))

    def test_legal_optima_greedy_and_illegal_plans_have_distinct_results(self):
        scenario = Scenario((2, 1, 1), (5, 3, 3))
        open_goal = PlanningGoal((2, 1, 1), (2, 2, 2), 2, (0,) * 6)
        ordered_goal = PlanningGoal((2, 1, 1), (2, 1, 2), 2, (0, 0, 0, 1, 0, 0))
        self.assertEqual(certify_planning(open_goal, scenario), (6, ((1, 2, STOP), (2, 1, STOP))))
        self.assertEqual(certify_planning(ordered_goal, scenario), (6, ((1, 2, STOP),)))
        self.assertEqual(greedy_plan(ordered_goal, scenario), (0, STOP))
        for goal, actions, expected in (
            (open_goal, (1, 2, STOP), (True, True, 6, 0, None)),
            (open_goal, (2, 1, STOP), (True, True, 6, 0, None)),
            (ordered_goal, (0, STOP), (True, True, 5, 1, "suboptimal")),
            (ordered_goal, (2, 1, STOP), (False, False, 0, 6, "illegal_action")),
            (ordered_goal, (1, 2), (True, False, 6, 0, "horizon")),
            (ordered_goal, (STOP, 1), (False, True, 0, 6, "actions_after_stop")),
        ):
            with self.subTest(actions=actions):
                score = score_plan(goal, scenario, actions)
                observed = (score.actions_legal, score.terminated, score.objective, score.objective_gap, score.failure)
                self.assertEqual(observed, expected)

    def test_offline_replay_checks_the_frozen_round_and_diagnostic_scores(self):
        contexts = []

        def constructor(context):
            contexts.append(context)
            return offline_constructor(context)

        def seed_source(bits):
            self.assertEqual((len(contexts), bits), (1, 128))
            return 42

        report = json.loads(json.dumps(run_round(constructor=constructor, seed_source=seed_source)))
        public = json.dumps(contexts[0])
        resource, deadline, coupled = report["manifest"]["tasks"]
        for task in (resource, deadline, coupled):
            self.assertNotIn(task["task_id"], public)
            self.assertTrue(all(instance["instance_id"] not in public for instance in task["instances"]))
        summary = replay(report)
        self.assertTrue(summary["exact_success"])
        self.assertEqual((summary["correct_tasks"], summary["correct_instances"]), (3, 24))
        self.assertEqual(resource["instances"][0]["optimal_plans"], [[0, 2, STOP], [2, 0, STOP]])
        for task, optimum, plans in (
            (deadline, 17, [[2, 0, 1, STOP]]),
            (coupled, 9, [[1, STOP]]),
        ):
            witness = task["instances"][0]
            self.assertEqual((witness["optimal_objective"], witness["optimal_plans"]), (optimum, plans))
        greedy = report["result"]["tasks"][coupled["task_id"]]["greedy"][1]
        self.assertEqual((greedy["actions"], greedy["objective"], greedy["objective_gap"]), ([1, STOP], 5, 3))
        self.assertTrue(greedy["actions_legal"])
        self.assertTrue(greedy["terminated"])

        with self.assertRaisesRegex(ValueError, "construction did not freeze"):
            run_round(
                constructor=lambda _: ConstructorTurn(None),
                seed_source=lambda _: self.fail("opened the holdout without a frozen submission"),
            )

        for path, replaced in (
            (("construction", "receipt", "sha256"), "0" * 64),
            (("manifest", "tasks", 2, "instances", 0, "instance_id"), "altered"),
            (("manifest", "tasks", 2, "instances", 0, "optimal_objective"), 8),
            (("result", "tasks", coupled["task_id"], "instances", 0, "actions_legal"), False),
            (("result", "tasks", coupled["task_id"], "greedy", 1, "objective_gap"), 2),
        ):
            with self.subTest(path=path):
                altered = json.loads(json.dumps(report))
                item = altered
                for key in path[:-1]:
                    item = item[key]
                self.assertNotEqual(item[path[-1]], replaced)
                item[path[-1]] = replaced
                with self.assertRaisesRegex(ValueError, "differs from replay"):
                    replay(altered)
