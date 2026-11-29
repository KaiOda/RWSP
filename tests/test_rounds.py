import json
import unittest
from dataclasses import replace
from pathlib import Path

from rwsp.construction import (
    ConstructionConfig, ConstructorTurn, Usage, offline_constructor, run_construction,
)
from rwsp.manifest import draw_evaluation_manifest, load_manifest
from rwsp.rounds import offline_round, replay_round, run_round


DEVELOPMENT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "development.json"


class RoundTest(unittest.TestCase):
    def test_round_checks_the_tasks_actually_exposed_to_every_constructor(self):
        development = load_manifest(DEVELOPMENT_PATH)
        manifest = draw_evaluation_manifest(development, seed=1)
        tasks = {task.task_id: task.circuit for task in development.tasks}
        config = ConstructionConfig("test", "context", 1)
        good = run_construction(lambda _: ConstructorTurn(None), tasks, config=config)
        tasks[development.tasks[0].task_id] = manifest.tasks[0].circuit
        exposed = run_construction(lambda _: ConstructorTurn(None), tasks, config=config)
        with self.assertRaisesRegex(ValueError, "development context"):
            run_round(manifest, {"good": good, "exposed": exposed}, development=development)

        relabeled = replace(development, split="evaluation", seed=1)
        with self.assertRaisesRegex(ValueError, "development truth table"):
            run_round(relabeled, {"good": good}, development=development)

    def test_independent_attempts_share_the_manifest_and_failures_keep_their_denominators(self):
        development = load_manifest(DEVELOPMENT_PATH)
        tasks = {task.task_id: task.circuit for task in development.tasks}
        config = ConstructionConfig("test", "fixture", 3)

        def measured_constructor(context):
            return ConstructorTurn(offline_constructor(context).action, Usage(2, 3, 0.25))

        attempts = {
            "submitted": run_construction(measured_constructor, tasks, config=config),
            "expired": run_construction(lambda _: ConstructorTurn(None), tasks, config=config),
        }
        manifest = draw_evaluation_manifest(development, seed=1)
        report = run_round(manifest, attempts, development=development)

        ids = [task.task_id for task in manifest.tasks]
        self.assertEqual(report["manifest"]["task_ids"], ids)
        self.assertEqual(
            [(row["attempt_id"], row["task_id"]) for row in report["tasks"]],
            [(attempt_id, task_id) for attempt_id in attempts for task_id in ids],
        )
        self.assertEqual(report["summary"]["construction_failures"], {"action_budget": 1})
        self.assertEqual(report["summary"]["task_failures"], {"missing_artifact": 9})
        scores = report["summary"]["scores"]
        self.assertEqual(scores["exact_task_success"], {"numerator": 9, "denominator": 18, "rate": 0.5})
        self.assertEqual(scores["generation_success"], {"numerator": 9, "denominator": 18, "rate": 0.5})
        self.assertEqual(scores["per_input_accuracy"], {"numerator": 144, "denominator": 288, "rate": 0.5})
        for difficulty in report["summary"]["by_difficulty"].values():
            self.assertEqual(difficulty["exact_task_success"], {"numerator": 3, "denominator": 6, "rate": 0.5})

        model, = report["summary"]["by_model"]
        uncertainty = model["attempt_uncertainty"]["exact_task_success"]
        self.assertEqual((uncertainty["n"], uncertainty["min"], uncertainty["max"]), (2, 0, 1))
        self.assertAlmostEqual(uncertainty["sample_sd"], 0.7071067811865476)
        costs = report["summary"]["stages"]
        self.assertEqual(costs["A"]["input_tokens"], {"total": 6, "measured": 1, "expected": 2})
        self.assertEqual(costs["A"]["api_spend_usd"], {"total": 0.75, "measured": 1, "expected": 2})
        self.assertEqual(costs["B"]["elapsed_ns"]["measured"], 9)
        self.assertEqual(costs["C"]["elapsed_ns"]["measured"], 144)
        self.assertIsNone(report["attempts"][1]["A"]["input_tokens"])
        self.assertEqual(report["attempts"][0]["B"]["artifact_sha256"], attempts["submitted"].receipt.sha256)

    def test_offline_round_replays_recorded_failures_and_rejects_an_unpaired_report(self):
        development = load_manifest(DEVELOPMENT_PATH)
        manifest, report = offline_round(development)
        recorded = json.loads(json.dumps(report))

        self.assertEqual(report["summary"]["attempt_count"], 3)
        self.assertEqual(report["summary"]["construction_failures"], {"action_budget": 1})
        self.assertEqual(report["summary"]["task_failures"], {"missing_artifact": 9, "invalid_weights": 9})
        self.assertEqual(
            report["summary"]["scores"]["per_input_accuracy"],
            {"numerator": 144, "denominator": 432, "rate": 1 / 3},
        )
        self.assertEqual(report["summary"]["stages"]["B"]["elapsed_ns"]["measured"], 18)
        self.assertEqual(report["summary"]["stages"]["C"]["elapsed_ns"]["measured"], 144)
        del recorded["summary"]
        self.assertEqual(replay_round(manifest, recorded), report)

        recorded["tasks"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one result"):
            replay_round(manifest, recorded)

    def test_round_records_behavior_mismatches_with_valid_specialists(self):
        development = load_manifest(DEVELOPMENT_PATH)
        cases = {task.task_id: task.circuit for task in development.tasks}

        def fixed_readout(context):
            turn = offline_constructor(context)
            return ConstructorTurn({
                "action": "submit", "rationale": "Use the first input wire for every circuit.",
                "artifact": turn.action["artifact"],
            })

        attempt = run_construction(fixed_readout, cases, config=ConstructionConfig("local", "readout", 1))
        manifest = draw_evaluation_manifest(development, seed=1)
        report = run_round(manifest, {"fixed-readout": attempt}, development=development)

        self.assertEqual(report["summary"]["task_failures"], {"behavior_mismatch": 9})
        self.assertEqual(report["summary"]["scores"]["generation_success"]["numerator"], 9)
