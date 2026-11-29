import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from rwsp.circuit import Circuit, Gate
from rwsp.fixtures import PUBLIC_CIRCUIT, human_engineered_programmer
from rwsp.manifest import (
    Manifest, ManifestTask, draw_evaluation_manifest, load_manifest, replay_manifest, save_manifest,
)


DEVELOPMENT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "development.json"


class ManifestTest(unittest.TestCase):
    def test_pinned_development_manifest_replays_task_identity_and_outcomes(self):
        manifest = load_manifest(DEVELOPMENT_PATH)
        programmer = human_engineered_programmer()

        first = replay_manifest(programmer, manifest)
        second = replay_manifest(programmer, load_manifest(DEVELOPMENT_PATH))

        self.assertEqual(manifest.split, "development")
        self.assertEqual([task.task_id for task in manifest.tasks], [row.task_id for row in first])
        self.assertEqual([row.task_id for row in first], [row.task_id for row in second])
        for before, after in zip(first, second, strict=True):
            self.assertTrue(before.result.exact_success)
            self.assertEqual(before.result.exact_success, after.result.exact_success)
            self.assertEqual(
                [(row.assignment, row.expected, row.observed) for row in before.result.assignments],
                [(row.assignment, row.expected, row.observed) for row in after.result.assignments],
            )
        self.assertEqual(
            [row.assignment for row in first[0].result.assignments if row.expected],
            [(1, 1, 1, 1)],
        )

    def test_draw_matches_public_difficulty_and_replays_new_behaviors(self):
        development = load_manifest(DEVELOPMENT_PATH)
        evaluation = draw_evaluation_manifest(development, seed=1)
        programmer = human_engineered_programmer()

        public_results = replay_manifest(programmer, development)
        held_out_results = replay_manifest(programmer, evaluation)

        self.assertEqual(evaluation.split, "evaluation")
        self.assertEqual(
            Counter(row.difficulty for row in held_out_results),
            {"size-3-depth-3": 3, "size-5-depth-4": 3, "size-8-depth-5": 3},
        )
        self.assertEqual(
            Counter(row.difficulty for row in public_results),
            Counter(row.difficulty for row in held_out_results),
        )
        public_tables = {tuple(row.expected for row in task.result.assignments) for task in public_results}
        held_out_tables = {tuple(row.expected for row in task.result.assignments) for task in held_out_results}
        self.assertTrue(held_out_tables.isdisjoint(public_tables))
        self.assertEqual(len(held_out_tables), len(held_out_results))
        self.assertTrue(all(row.result.exact_success for row in held_out_results))

    def test_replay_rejects_equivalent_rewrite_and_admits_distinct_composition(self):
        development = Manifest("development", 0, (ManifestTask(PUBLIC_CIRCUIT),))
        equivalent = Circuit(4, (Gate("AND", 1, 0), Gate("AND", 4, 2), Gate("AND", 5, 3)), 6)
        distinct = Circuit(4, (Gate("AND", 1, 0), Gate("AND", 4, 2), Gate("OR", 5, 3)), 6)
        programmer = human_engineered_programmer()

        with self.assertRaisesRegex(ValueError, "development truth table"):
            replay_manifest(
                programmer, Manifest("evaluation", 1, (ManifestTask(equivalent),)),
                development=development,
            )

        (result,) = replay_manifest(
            programmer, Manifest("evaluation", 1, (ManifestTask(distinct),)),
            development=development,
        )
        self.assertTrue(result.result.exact_success)
        self.assertEqual(result.difficulty, "size-3-depth-3")
        self.assertEqual(result.result.assignments[1].assignment, (0, 0, 0, 1))
        self.assertEqual(result.result.assignments[1].expected, 1)

    def test_private_draw_is_pinned_at_operator_path_for_later_replay(self):
        development = load_manifest(DEVELOPMENT_PATH)
        evaluation = draw_evaluation_manifest(development)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "round.json"
            save_manifest(evaluation, path)
            with self.assertRaises(FileExistsError):
                save_manifest(draw_evaluation_manifest(development), path)
            released = load_manifest(path)

        reproduced = draw_evaluation_manifest(development, seed=released.seed)
        self.assertEqual(released, evaluation)
        self.assertEqual(reproduced, evaluation)
        results = replay_manifest(human_engineered_programmer(), released, development=development)
        self.assertEqual([task.task_id for task in evaluation.tasks], [row.task_id for row in results])
        self.assertTrue(all(row.result.exact_success for row in results))
