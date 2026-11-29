import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from rwsp.evaluator import DEFAULT_GENERATION_LIMIT
from rwsp.mixed_hypernetwork import fit_mixed_hypernetwork, replay, run_round
from rwsp.mixed_round import OUTPUT_WIDTH, development_tasks, draw_mixed_manifest, evaluate_mixed_task
from rwsp.neural import run, validate_programmer


class MixedHypernetworkTest(unittest.TestCase):
    def test_fitting_freezes_a_reproducible_graph_from_the_public_development_split(self):
        fit = fit_mixed_hypernetwork(seed=42)
        repeated = fit_mixed_hypernetwork(seed=42)
        self.assertEqual(fit.artifact, repeated.artifact)
        self.assertNotEqual(fit.artifact, fit_mixed_hypernetwork(seed=43).artifact)

        development = development_tasks()
        documents = [task.document() for task in development]
        expected_digest = sha256(json.dumps(documents, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(fit.training["development"]["sha256"], expected_digest)
        self.assertEqual(fit.training["development"]["task_ids"], [task.task_id for task in development])
        self.assertEqual(fit.training["budget"]["training_examples"], 6)
        self.assertEqual(fit.training["fit_seed"], 42)
        self.assertLess(fit.training["fitted_mse"], fit.training["zero_readout_mse"] / 1000)
        self.assertEqual(fit.training["receipt"], {
            "sha256": sha256(fit.artifact).hexdigest(), "size_bytes": len(fit.artifact),
        })

        frozen, work = validate_programmer(fit.artifact)
        self.assertLessEqual(work, DEFAULT_GENERATION_LIMIT)
        for task in development:
            emitted = run(frozen, task.envelope.encoded())
            self.assertEqual(len(emitted), OUTPUT_WIDTH)
            self.assertTrue(evaluate_mixed_task(frozen, task).generation_success)

    def test_round_freezes_before_drawing_and_scores_the_same_tasks_as_the_strict_round(self):
        frozen = []

        def fit(*, seed):
            finished = fit_mixed_hypernetwork(seed=seed)
            frozen.append(finished)
            return finished

        def holdout_seed(bits):
            self.assertEqual(bits, 128)
            self.assertEqual(len(frozen), 1)
            return 42

        with patch("rwsp.mixed_hypernetwork.fit_mixed_hypernetwork", fit):
            report = run_round(seed_source=holdout_seed)

        manifest = draw_mixed_manifest(42)
        self.assertEqual(report["manifest"], manifest.document())
        self.assertEqual(report["manifest_sha256"], manifest.sha256)
        fitted = report["methods"]["fitted_hypernetwork"]
        standalone = report["methods"]["standalone_analytical"]
        training = json.dumps(fitted["training"])
        self.assertNotIn(report["manifest"]["seed"], training)
        self.assertEqual(fitted["artifact"].encode("ascii"), frozen[0].artifact)

        for task, predicted, direct in zip(manifest.tasks, fitted["tasks"], standalone["tasks"], strict=True):
            with self.subTest(task=task.task_id):
                self.assertNotIn(task.task_id, training)
                expected_ids = [instance.instance_id for instance in task.instances]
                self.assertTrue(all(instance_id not in training for instance_id in expected_ids))
                for row in (predicted, direct):
                    self.assertEqual(row["task_id"], task.task_id)
                    self.assertEqual([item["instance_id"] for item in row["result"]["instances"]], expected_ids)
                    self.assertEqual(len(row["weights"]), task.weight_count)
                    digest = sha256(json.dumps(row["weights"], separators=(",", ":")).encode()).hexdigest()
                    self.assertEqual(row["result"]["weights_sha256"], digest)
                self.assertTrue(direct["result"]["exact_success"])
        self.assertEqual(standalone["coverage"]["label"], "analytical_control_shares_teacher_templates")
        self.assertEqual({
            family: (score["exact_tasks"], score["correct_instances"], score["total_instances"])
            for family, score in fitted["scores"].items()
        }, {"graph": (0, 1, 8), "planning": (0, 0, 8), "relational": (0, 5, 32)})

    def test_replay_checks_the_manifest_receipt_bundles_and_scores(self):
        report = run_round(seed=42)
        recorded = json.dumps(report)
        verified = replay(json.loads(recorded))
        self.assertEqual(verified["manifest_sha256"], report["manifest_sha256"])
        self.assertEqual(verified["scores"], {name: method["scores"] for name, method in report["methods"].items()})
        self.assertEqual(verified["receipt"], report["methods"]["fitted_hypernetwork"]["training"]["receipt"])

        for path, replacement in (
            (("manifest", "seed"), "0000000000000000000000000000002b"),
            (("methods", "fitted_hypernetwork", "artifact"), "{}"),
            (("methods", "fitted_hypernetwork", "training", "receipt", "sha256"), "0" * 64),
            (("methods", "fitted_hypernetwork", "tasks", 0, "weights", 0), 123),
            (("methods", "fitted_hypernetwork", "scores", "graph", "correct_instances"), 8),
            (("methods", "standalone_analytical", "tasks", 5, "result", "exact_success"), False),
            (("methods", "standalone_analytical", "tasks", 5, "direct_construction", "elapsed_ns"), -1),
        ):
            with self.subTest(path=path):
                altered = json.loads(recorded)
                parent = altered
                for key in path[:-1]:
                    parent = parent[key]
                self.assertNotEqual(parent[path[-1]], replacement)
                parent[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    replay(altered)


if __name__ == "__main__":
    unittest.main()
