import hashlib
import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from rwsp.calibration import calibration_manifest, compile_weights
from rwsp.circuit import encode
from rwsp.evaluator import DEFAULT_GENERATION_LIMIT, DEFAULT_INFERENCE_LIMIT, evaluate
from rwsp.hypernetwork import evaluate_hypernetwork, train_hypernetwork
from rwsp.manifest import generate_development_manifest, save_manifest
from rwsp.neural import MAX_ARTIFACT_BYTES, run, validate_programmer


class HypernetworkTest(unittest.TestCase):
    def test_fitting_freezes_a_reproducible_neural_weight_generator(self):
        development = generate_development_manifest()
        trained = train_hypernetwork(development)
        self.assertEqual(trained.artifact, train_hypernetwork(development).artifact)
        self.assertEqual(trained.training.development_task_ids, tuple(
            task.task_id for task in development.tasks
        ))
        self.assertEqual(trained.training.artifact_sha256, hashlib.sha256(trained.artifact).hexdigest())
        self.assertLessEqual(len(trained.artifact), MAX_ARTIFACT_BYTES)
        graph, work = validate_programmer(trained.artifact)
        self.assertLessEqual(work, DEFAULT_GENERATION_LIMIT)

        for task in development.tasks:
            with self.subTest(task_id=task.task_id):
                predicted = run(graph, encode(task.circuit))
                expected = compile_weights(task.circuit)
                self.assertEqual(len(predicted), len(expected))
                for weight, target in zip(predicted, expected, strict=True):
                    self.assertAlmostEqual(weight, target, places=3)

    def test_held_out_report_replays_the_frozen_graph_with_normal_stage_costs(self):
        development = generate_development_manifest()
        trained = train_hypernetwork(development)
        manifest = calibration_manifest(development)
        report = evaluate_hypernetwork(trained, manifest)

        self.assertEqual(report.baseline, "trained_hypernetwork")
        self.assertEqual(report.training, trained.training)
        self.assertEqual(report.split, "evaluation")
        self.assertEqual(report.seed, f"{manifest.seed:032x}")
        self.assertEqual([task.task_id for task in report.tasks], [task.task_id for task in manifest.tasks])
        truths = [task.truth_table for task in manifest.tasks]
        self.assertEqual(report.total_assignments, 16 * len(truths))
        correct = exact = 0
        for replay, task, truth in zip(report.tasks, manifest.tasks, truths, strict=True):
            result = replay.result
            direct = evaluate(trained.artifact, task.circuit)
            self.assertEqual(result.generation_success, direct.generation_success)
            self.assertEqual(result.failure, direct.failure)
            self.assertEqual(result.generation.work_used, direct.generation.work_used)
            self.assertEqual(result.generation.work_limit, DEFAULT_GENERATION_LIMIT)
            self.assertEqual(tuple(row.expected for row in result.assignments), truth)
            self.assertEqual(tuple(row.observed for row in result.assignments),
                             tuple(row.observed for row in direct.assignments))
            self.assertTrue(all(row.inference.work_limit == DEFAULT_INFERENCE_LIMIT for row in result.assignments))
            correct += result.correct_assignments
            exact += result.exact_success
        self.assertEqual(report.correct_assignments, correct)
        self.assertEqual(report.exact_tasks, exact)
        self.assertEqual(report.per_input_accuracy, correct / report.total_assignments)

    def test_rejects_evaluation_data_during_fitting_and_development_behaviors_during_replay(self):
        development = generate_development_manifest()
        manifest = calibration_manifest(development)
        with self.assertRaisesRegex(ValueError, "requires a development manifest"):
            train_hypernetwork(manifest)
        trained = train_hypernetwork(development)
        with self.assertRaisesRegex(ValueError, "matches a development truth table"):
            evaluate_hypernetwork(trained, replace(manifest, tasks=development.tasks))

    def test_cli_scores_a_supplied_round_and_writes_the_identified_artifact(self):
        development = generate_development_manifest()
        manifest = calibration_manifest(development)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            save_manifest(development, path / "development.json")
            save_manifest(manifest, path / "evaluation.json")
            artifact = path / "frozen.json"
            command = subprocess.run([
                sys.executable, "-m", "rwsp.hypernetwork", "--development", str(path / "development.json"),
                "--evaluation", str(path / "evaluation.json"), "--artifact", str(artifact),
            ], capture_output=True, text=True, check=True)
            report = json.loads(command.stdout)
            self.assertEqual(report["seed"], f"{manifest.seed:032x}")
            data = artifact.read_bytes()
            validate_programmer(data)
            self.assertEqual(report["training"]["artifact_sha256"], hashlib.sha256(data).hexdigest())
