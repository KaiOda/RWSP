import unittest

from rwsp.calibration import calibration_manifest, evaluate_controls
from rwsp.evaluator import DEFAULT_GENERATION_LIMIT, DEFAULT_INFERENCE_LIMIT
from rwsp.manifest import generate_development_manifest


class CalibrationTest(unittest.TestCase):
    def test_reference_controls_calibrate_development_and_unseen_circuits(self):
        development = generate_development_manifest()
        calibration = calibration_manifest(development)
        self.assertNotEqual(calibration.seed, development.seed)
        self.assertEqual(calibration, calibration_manifest(development))

        for manifest in (development, calibration):
            with self.subTest(split=manifest.split):
                report = evaluate_controls(development, manifest)
                results = report.controls
                self.assertEqual(set(results), {
                    "human_engineered", "conventional_compiler", "precomputed_lookup",
                    "constant_zero", "swapped_weights",
                })
                for run in results.values():
                    self.assertEqual(
                        [task.task_id for task in run.tasks],
                        [task.task_id for task in manifest.tasks],
                    )
                for name in ("human_engineered", "conventional_compiler"):
                    run = results[name]
                    self.assertEqual(len(run.tasks), 9)
                    self.assertEqual({task.difficulty for task in run.tasks}, {
                        "size-3-depth-3", "size-5-depth-4", "size-8-depth-5",
                    })
                    for task in run.tasks:
                        result = task.result
                        self.assertTrue(result.exact_success)
                        self.assertEqual(result.generation.work_limit, DEFAULT_GENERATION_LIMIT)
                        self.assertGreater(result.generation.work_used, 0)
                        self.assertGreaterEqual(result.generation.elapsed_ns, 0)
                        self.assertTrue(all(
                            row.inference.work_used == DEFAULT_INFERENCE_LIMIT
                            and row.inference.work_limit == DEFAULT_INFERENCE_LIMIT
                            for row in result.assignments
                        ))

                lookup = results["precomputed_lookup"]
                self.assertGreater(lookup.setup.artifact_bytes, 0)
                self.assertLessEqual(lookup.setup.artifact_bytes, lookup.setup.artifact_byte_limit)
                for task in lookup.tasks:
                    result = task.result
                    self.assertEqual(result.exact_success, manifest == development)
                    self.assertEqual(result.failure, None if manifest == development else "lookup_miss")
                    self.assertEqual(result.total_assignments, 16)
                    self.assertGreater(result.generation.work_used, 0)

                for task in results["swapped_weights"].tasks:
                    self.assertTrue(task.result.generation_success)
                    self.assertFalse(task.result.exact_success)
                    self.assertIsNotNone(task.result.first_mismatch)

                if manifest == development:
                    rare = results["constant_zero"].tasks[0].result
                    self.assertFalse(rare.exact_success)
                    self.assertEqual((rare.correct_assignments, rare.total_assignments), (15, 16))
                    self.assertEqual(rare.first_mismatch, (1, 1, 1, 1))
