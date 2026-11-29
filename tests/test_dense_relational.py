import unittest
from dataclasses import replace
from itertools import combinations
from random import Random

from rwsp.dense_relational import (
    INFERENCE_WORK, LINKS, WEIGHT_COUNT, DenseRelationalGoal, Scene, development_tasks, draw_round,
    evaluate_relational, expected, observation, reference_programmer, reference_rows, score_relational,
    shortcut_selection, verify_selection,
)
from rwsp.neural import FrozenProgrammer, SparseAffine


class DenseRelationalTest(unittest.TestCase):
    def test_cyclic_walk_and_state_exception_select_different_entities_on_the_same_scene(self):
        scene = Scene((0, 0, 1), ((0, 1, 0), (1, 0, 1), (0, 2, 1)))
        transitions = (0, 1, 0, 0, 0, 0, 1, 1)
        programmer = reference_programmer()

        self.assertEqual(observation(scene), (0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0))
        self.assertEqual((WEIGHT_COUNT, INFERENCE_WORK), (1417, 19581))
        for forbidden, selection in (((0, 0), (0,)), ((1, 0), (0,)), ((0, 1), ())):
            with self.subTest(forbidden=forbidden):
                goal = DenseRelationalGoal(transitions, (0, 1), forbidden, 0, 1, 0)
                self.assertEqual(goal.envelope().encoded(),
                                 (1, *transitions, 0, 1, *forbidden, 0, 1, 0, 2, *(0,) * 8))
                self.assertEqual(expected(goal, scene), selection)
                result = evaluate_relational(programmer, goal, (scene,))
                self.assertTrue(result.exact_success)
                self.assertEqual(result.instances[0].observed, selection)
                self.assertEqual(result.instances[0].inference.work_used, INFERENCE_WORK)


    def test_independent_walk_certificate_and_reference_agree_on_random_goals_and_scenes(self):
        random = Random(9145)
        programmer = reference_programmer()
        for _ in range(80):
            scene = Scene(
                tuple(random.randrange(2) for _ in range(3)),
                tuple(link for link in LINKS if random.randrange(2)),
            )
            goal = DenseRelationalGoal(
                tuple(random.randrange(2) for _ in range(8)),
                random.choice(((0, 1), (1, 0), (1, 1))),
                tuple(random.randrange(2) for _ in range(2)),
                *(random.randrange(2) for _ in range(3)),
            )
            with self.subTest(goal=goal, scene=scene):
                answer = verify_selection(goal, scene)
                self.assertEqual(expected(goal, scene), answer)
                result = evaluate_relational(programmer, goal, (scene,))
                self.assertEqual(result.instances[0].observed, answer)
                self.assertTrue(result.exact_success)


    def test_holdout_compositions_need_all_five_steps_and_distinguish_both_exceptions(self):
        development = development_tasks()
        public_tables = {goal.transitions for _, goal, _ in development}
        public_ids = {scene.instance_id for _, _, scenes in development for scene in scenes}

        for seed in (0, 1, 2, 42, 4812, 501802, 2**128 - 1):
            with self.subTest(seed=seed):
                tasks = draw_round(seed)
                self.assertEqual(tasks, draw_round(seed))
                self.assertEqual(
                    tuple(tier for tier, _, _ in tasks), ("path", "state_exception", "competing_exception"),
                )

                path, _, competing = tasks
                witness = path[2][0]
                self.assertEqual(competing[2][0], witness)
                self.assertTrue(expected(path[1], witness))
                self.assertTrue(set(expected(path[1], witness)).isdisjoint(expected(competing[1], witness)))

                for tier, goal, scenes in tasks:
                    self.assertNotIn(goal.transitions, public_tables)
                    ids = {scene.instance_id for scene in scenes}
                    self.assertEqual((len(scenes), len(ids)), (8, 8))
                    self.assertTrue(ids.isdisjoint(public_ids))
                    answers = tuple(expected(goal, scene) for scene in scenes)
                    self.assertEqual(sum(map(bool, answers)), 4)
                    self.assertNotEqual(answers, tuple(shortcut_selection(goal, scene) for scene in scenes))
                    if tier != "path":
                        ignoring_exception = replace(goal, forbidden_states=(0, 0))
                        self.assertNotEqual(answers, tuple(expected(ignoring_exception, scene) for scene in scenes))

                test_scenes = tuple(scene for _, _, scenes in (*development, *tasks) for scene in scenes)
                signatures = {
                    tuple(expected(goal, scene) for scene in test_scenes) for _, goal, _ in (*development, *tasks)
                }
                self.assertEqual(len(signatures), len(development) + len(tasks))


    def test_goal_pool_has_distinct_behavior_on_enumerated_sparse_scenes(self):
        goals = {goal for seed in range(100) for _, goal, _ in draw_round(seed)}
        self.assertEqual(len(goals), 36)
        goals.update(goal for _, goal, _ in development_tasks())
        probes = tuple(
            Scene(colors, links)
            for colors in ((0, 0, 1), (0, 1, 1))
            for count in range(1, 4)
            for links in combinations(LINKS, count)
        )

        signatures = {tuple(expected(goal, scene) for scene in probes) for goal in goals}
        self.assertEqual(len(signatures), len(goals))

    def test_layout_budget_overflow_and_semantic_failures_are_reported_separately(self):
        _, goal, scenes = development_tasks()[0]
        programmer = FrozenProgrammer((SparseAffine(reference_rows() + ((0,),) * (1435 - WEIGHT_COUNT)),))
        result = evaluate_relational(programmer, goal, scenes, output_width=1435)
        self.assertTrue(result.exact_success)
        wrong_width = evaluate_relational(programmer, goal, scenes)
        self.assertEqual((wrong_width.generation_success, wrong_width.failure), (False, "invalid_weights"))

        blocked_generation = evaluate_relational(programmer, goal, scenes, generation_limit=0, output_width=1435)
        self.assertEqual(
            (blocked_generation.failure, blocked_generation.generation.work_used), ("generation_budget", 0),
        )
        blocked_inference = evaluate_relational(
            programmer, goal, scenes, inference_limit=INFERENCE_WORK - 1, output_width=1435,
        )
        self.assertTrue(blocked_inference.generation_success)
        self.assertEqual(blocked_inference.failure, "inference_budget")
        self.assertEqual(tuple(row.inference.work_used for row in blocked_inference.instances), (0, 0))

        weights = [0] * WEIGHT_COUNT
        constant = score_relational(weights, goal, scenes)
        self.assertTrue(constant.generation_success)
        self.assertFalse(constant.exact_success)
        self.assertEqual((constant.correct_instances, constant.total_instances, constant.failure), (1, 2, None))
        weights[0] = weights[18] = 1e308
        overflow = score_relational(weights, goal, scenes)
        self.assertTrue(overflow.generation_success)
        self.assertEqual((overflow.failure, overflow.correct_instances), ("invalid_inference", 0))
        weights[0] = float("inf")
        invalid_weights = score_relational(weights, goal, scenes)
        self.assertEqual((invalid_weights.generation_success, invalid_weights.failure), (False, "invalid_weights"))

    def test_goal_and_scene_require_legal_binary_fields_and_links(self):
        _, goal, _ = development_tasks()[0]
        for changed in ({"source_color": True}, {"positive_states": (0, 0)}, {"transitions": (0,) * 7}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                replace(goal, **changed)
        for links in (((0, 0, 0),), ((0, 1, True),), ((0, 1, 0), (0, 1, 0))):
            with self.subTest(links=links), self.assertRaises(ValueError):
                Scene((0, 1, 1), links)
