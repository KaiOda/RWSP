import unittest
from itertools import product
from pathlib import Path

from rwsp.baselines import BaselineTurn, run_comparison
from rwsp.calibration import compile_weights
from rwsp.construction import (
    ConstructionConfig, ConstructorTurn, Usage, offline_constructor, run_construction,
)
from rwsp.manifest import load_manifest
from rwsp.rounds import offline_round, run_round


DEVELOPMENT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "development.json"


class BaselinesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.round_report = offline_round(load_manifest(DEVELOPMENT_PATH))

    def test_direct_adapters_and_generic_evaluator_use_the_same_task_and_assignments(self):
        first, *_, last = self.manifest.tasks
        requested = {task.task_id: task for task in (first, last)}
        calls = []

        def weights(context):
            task = requested[context["task_id"]]
            self.assertEqual(set(context), {"mode", "task_id", "circuit"})
            self.assertEqual(context["mode"], "direct_a_to_c")
            self.assertEqual(context["circuit"]["input_count"], 4)
            self.assertEqual(context["circuit"]["output"], task.circuit.output)
            calls.append((context["mode"], task.task_id))
            if task == first:
                return BaselineTurn(list(compile_weights(task.circuit)), Usage(2, 3, 0.25))
            return BaselineTurn([], Usage(2, 3, 0.25))

        def solve(context):
            task = requested[context["task_id"]]
            self.assertEqual(set(context), {"mode", "task_id", "circuit", "assignments"})
            self.assertEqual(context["mode"], "direct_a_solver")
            self.assertEqual(context["assignments"], [list(bits) for bits in product((0, 1), repeat=4)])
            calls.append((context["mode"], task.task_id))
            answers = list(task.truth_table)
            answers[0] ^= 1
            return BaselineTurn(answers) if task == first else BaselineTurn([True] * 16)

        report = run_comparison(
            self.manifest, self.round_report, weights, solve, task_ids=[last.task_id, first.task_id],
        )
        self.assertEqual(calls, [
            (mode, task_id) for task_id in requested for mode in ("direct_a_to_c", "direct_a_solver")
        ])
        self.assertEqual(report["task_ids"], list(requested))
        first_row, last_row = report["tasks"]
        self.assertEqual(first_row["direct_a_to_c"]["result"]["correct_assignments"], 16)
        self.assertEqual(first_row["direct_a_solver"]["result"]["first_mismatch"], [0, 0, 0, 0])
        self.assertEqual(last_row["direct_a_to_c"]["result"]["failure"], "invalid_weights")
        self.assertEqual(last_row["direct_a_solver"]["result"]["failure"], "invalid_answers")
        summary = report["summary"]
        self.assertEqual(summary["direct_a_to_c"]["scores"]["exact_task_success"], {
            "numerator": 1, "denominator": 2, "rate": 0.5,
        })
        self.assertEqual(summary["direct_a_solver"]["scores"]["per_input_accuracy"], {
            "numerator": 15, "denominator": 32, "rate": 15 / 32,
        })
        self.assertEqual(summary["direct_a_to_c"]["stages"]["A"]["api_spend_usd"], {
            "total": 0.5, "measured": 2, "expected": 2,
        })
        self.assertEqual(summary["generic_circuit"]["stages"]["inference"]["gate_evaluations"], {
            "total": 176, "measured": 32, "expected": 32,
        })
        self.assertEqual(summary["rwsp"]["stages"]["C"]["elapsed_ns"]["expected"], 96)
        self.assertEqual(summary["direct_a_to_c"]["stages"]["C"]["elapsed_ns"]["measured"], 16)

    def test_amortization_charges_a_once_and_requires_both_methods_to_meet_target(self):
        development = load_manifest(DEVELOPMENT_PATH)
        attempt = run_construction(
            lambda context: ConstructorTurn(offline_constructor(context).action, Usage(2, 3, 2.0)),
            {task.task_id: task.circuit for task in development.tasks},
            config=ConstructionConfig("test", "measured", 3),
        )
        round_report = run_round(self.manifest, {"measured": attempt}, development=development)
        selected = {task.task_id: task for task in self.manifest.tasks[:3]}
        first, second, third = selected

        def weights(context):
            task_id = context["task_id"]
            data = [] if task_id == third else compile_weights(selected[task_id].circuit)
            return BaselineTurn(data, Usage(1, 1, 2))

        report = run_comparison(
            self.manifest, round_report, weights, lambda _: BaselineTurn(None),
            task_ids=[first, second, third], local_cost_per_second_usd=0,
        )
        one, two, three = report["amortized"]["by_attempt"]["measured"]
        self.assertEqual([point["task_count"] for point in (one, two, three)], [1, 2, 3])
        self.assertEqual(one["cost_usd"]["rwsp"], {"A": 6, "B": 0, "C": 0, "total": 6})
        self.assertEqual(two["cost_usd"]["rwsp"], {"A": 3, "B": 0, "C": 0, "total": 3})
        self.assertEqual(two["cost_usd"]["direct_a_to_c"], {"A": 2, "C": 0, "total": 2})
        self.assertEqual(two["cost_usd"]["status"], "available")
        self.assertEqual(two["elapsed_ns"]["rwsp"]["A"], attempt.elapsed_ns / 2)
        self.assertGreater(two["elapsed_ns"]["rwsp"]["B"], 0)
        self.assertGreater(two["elapsed_ns"]["rwsp"]["C"], 0)
        self.assertEqual(three["cost_usd"]["status"], "target_accuracy_not_met")
        self.assertEqual(three["exact_task_success"]["direct_a_to_c"]["numerator"], 2)
        self.assertEqual(three["cost_usd"]["direct_a_to_c"]["total"], 2)

        report = run_comparison(
            self.manifest, round_report, weights, lambda _: BaselineTurn(None), task_ids=[first],
        )
        one, = report["amortized"]["by_attempt"]["measured"]
        self.assertEqual(one["cost_usd"]["status"], "cost_unavailable")
        self.assertIsNone(one["cost_usd"]["rwsp"]["total"])
        self.assertEqual(one["elapsed_ns"]["status"], "available")

    def test_provider_failures_and_unreported_spend_are_distinguishable(self):
        first, second, *_ = self.manifest.tasks
        requested = {task.task_id: task for task in (first, second)}

        def weights(context):
            if context["task_id"] == first.task_id:
                return BaselineTurn(None, Usage(8, 3, 2), failure="provider_timeout")
            return BaselineTurn(compile_weights(requested[context["task_id"]].circuit))

        def solve(_context):
            raise RuntimeError("provider unavailable")

        report = run_comparison(
            self.manifest, self.round_report, weights, solve,
            task_ids=list(requested), target_accuracy=0.5, local_cost_per_second_usd=0,
        )
        summaries = report["summary"]
        self.assertEqual(summaries["direct_a_to_c"]["task_failures"], {"provider_timeout": 1})
        self.assertEqual(summaries["direct_a_solver"]["task_failures"], {"adapter_error": 2})
        self.assertEqual(summaries["direct_a_to_c"]["scores"]["exact_task_success"]["denominator"], 1)
        self.assertIsNone(summaries["direct_a_solver"]["scores"])
        self.assertEqual(summaries["direct_a_to_c"]["stages"]["A"]["api_spend_usd"], {
            "total": 2, "measured": 1, "expected": 2,
        })
        self.assertEqual(report["amortized"]["task_ids"], [second.task_id])
        point, = report["amortized"]["by_attempt"]["offline-success"]
        self.assertEqual(point["cost_usd"]["status"], "cost_unavailable")
        self.assertIsNone(point["cost_usd"]["direct_a_to_c"]["A"])

    def test_direct_scores_remain_available_when_construction_is_unavailable(self):
        development = load_manifest(DEVELOPMENT_PATH)
        attempt = run_construction(
            lambda _: ConstructorTurn(None, failure="budget_preflight"),
            {task.task_id: task.circuit for task in development.tasks},
            config=ConstructionConfig("test", "limited", 1),
        )
        round_report = run_round(self.manifest, {"limited": attempt}, development=development)
        task = self.manifest.tasks[0]
        report = run_comparison(
            self.manifest, round_report, lambda _: BaselineTurn(compile_weights(task.circuit)),
            lambda _: BaselineTurn(task.truth_table), task_ids=[task.task_id],
        )
        self.assertIsNone(report["summary"]["rwsp"]["scores"])
        self.assertEqual(report["amortized"]["status"], "unavailable")
        self.assertEqual(report["amortized"]["by_attempt"], {})
        for method in ("direct_a_to_c", "direct_a_solver", "generic_circuit"):
            self.assertEqual(report["summary"][method]["scores"]["exact_task_success"]["rate"], 1)


if __name__ == "__main__":
    unittest.main()
