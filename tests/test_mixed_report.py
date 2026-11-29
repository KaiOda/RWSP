import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from rwsp.baselines import BaselineTurn
from rwsp.construction import ConstructorTurn, Usage
from rwsp.direct import SOLVER, WEIGHTS, run_comparison
from rwsp.mixed_report import build_report, replay, run_direct_comparison
from rwsp.mixed_round import CONFIG, OUTPUT_WIDTH, draw_mixed_manifest, offline_constructor, run_round
from rwsp.neural import FrozenProgrammer, SparseAffine, programmer_document
from rwsp.relational_comparison import offline_session, paired_task


class MixedReportTest(unittest.TestCase):
    def test_a_second_budget_profile_cannot_relabel_one_execution_as_another(self):
        recursive = run_round(seed=42)
        standard = {"budget_profile": "standard", "recursive": recursive}
        copied = json.loads(json.dumps(recursive))
        copied["attempts"][0]["attempt_id"] = "relabelled"
        with self.assertRaisesRegex(ValueError, "duplicate execution"):
            build_report([standard, {"budget_profile": "generous", "recursive": copied}])

        independent = run_round(seed=42)
        summary = build_report([standard, {"budget_profile": "same-limits", "recursive": independent}])["summary"]
        self.assertEqual(len(summary["profiles"]), 2)
        self.assertEqual(summary["matched_cost"], [])

    def test_invalid_and_unavailable_constructions_have_different_denominators(self):
        recursive = run_round({
            "reference": offline_constructor,
            "invalid": lambda _: ConstructorTurn(None),
            "unavailable": lambda _: ConstructorTurn(None, failure="provider_timeout"),
        }, seed=42)
        report = build_report([{"budget_profile": "standard", "recursive": recursive}])
        profile, = report["summary"]["profiles"]
        method = profile["methods"]["rwsp"]
        self.assertEqual(method["attempt_coverage"], {"scheduled": 3, "observed": 2, "unavailable": 1})
        self.assertEqual(method["valid_constructions"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        overall = method["overall"]
        self.assertEqual(overall["task_coverage"], {
            "planned": 18, "scheduled": 18, "observed": 12, "unavailable": 6,
        })
        self.assertEqual(overall["exact_tasks"], {"numerator": 6, "denominator": 12, "rate": 0.5})
        self.assertEqual(overall["valid_generations"], {"numerator": 6, "denominator": 6, "rate": 1.0})
        self.assertEqual(overall["generation_coverage"], {
            "planned": 18, "scheduled": 6, "observed": 6, "unavailable": 0,
        })
        tier = method["by_family"]["relational"]["by_tier"]["simple"]
        self.assertEqual(tier["correct_instances"], {"numerator": 8, "denominator": 16, "rate": 0.5})
        self.assertEqual(method["stages"]["A"]["input_tokens"], {"total": None, "measured": 0, "expected": 4})
        self.assertEqual(method["stages"]["A"]["statuses"], {"ok": 1, "invalid_action": 2, "provider_timeout": 1})
        self.assertEqual(method["stages"]["B"]["artifact_bytes"]["measured"], 1)
        self.assertEqual(method["stages"]["B"]["work_used"]["measured"], 6)
        self.assertEqual(method["stages"]["B"]["work_used"]["expected"], 6)
        self.assertEqual(method["stages"]["C"]["work_used"]["measured"], 48)
        self.assertEqual(profile["methods"]["direct_a_to_c"]["overall"]["task_coverage"], {
            "planned": 18, "scheduled": 0, "observed": 0, "unavailable": 0,
        })

    def test_frozen_attempts_that_exhaust_the_generation_budget_are_observed_at_b(self):
        recursive = run_round(seed=42, config=replace(CONFIG, generation_limit=0))
        report = build_report([{"budget_profile": "limited", "recursive": recursive}])
        method = report["summary"]["profiles"][0]["methods"]["rwsp"]
        self.assertEqual(method["overall"]["valid_generations"], {"numerator": 0, "denominator": 6, "rate": 0.0})
        self.assertEqual(method["stages"]["B"]["statuses"], {"generation_budget": 6})

    def test_stage_c_status_counts_semantic_selection_failures_from_valid_weights(self):
        def constant(context):
            turn = offline_constructor(context)
            artifact = programmer_document(FrozenProgrammer((SparseAffine(((0,),) * OUTPUT_WIDTH),)))
            return ConstructorTurn({**turn.action, "artifact": artifact})

        recursive = run_round({"constant": constant}, seed=42)
        report = build_report([{"budget_profile": "standard", "recursive": recursive}])
        method = report["summary"]["profiles"][0]["methods"]["rwsp"]
        score = method["by_family"]["relational"]["correct_instances"]
        misses = score["denominator"] - score["numerator"]
        self.assertGreater(misses, 0)
        self.assertEqual(method["stages"]["C"]["statuses"]["selection_mismatch"], misses)

    def test_direct_rows_regrade_on_the_manifest_and_retain_partial_availability(self):
        recursive = run_round(seed=42)
        first, second = recursive["manifest"]["tasks"][:2]
        unavailable_id = second["instances"][0]["instance_id"]

        def open_session(method, session_id, profile):
            if session_id == f"direct_a_solver:{second['task_id']}:{unavailable_id}":
                return lambda context: BaselineTurn(None, failure="provider_timeout")
            return offline_session(method, session_id, profile)

        direct = run_direct_comparison(
            recursive, "reference", open_session, task_ids=(first["task_id"], second["task_id"]),
        )
        report = build_report([{
            "budget_profile": "standard", "recursive": recursive, "comparisons": {"reference": direct},
        }])
        profile, = report["summary"]["profiles"]
        solver = profile["methods"]["direct_a_solver"]
        self.assertEqual(solver["overall"]["task_coverage"], {"planned": 6, "scheduled": 2, "observed": 1, "unavailable": 1})
        self.assertEqual(solver["overall"]["correct_instances"], {"numerator": 15, "denominator": 15, "rate": 1.0})
        self.assertEqual(solver["by_family"]["graph"]["exact_tasks"], {"numerator": 0, "denominator": 0, "rate": None})
        self.assertEqual(solver["stages"]["A"]["statuses"], {"ok": 15, "provider_timeout": 1})
        self.assertEqual(replay(json.loads(json.dumps(report))), report)

        forged = json.loads(json.dumps(report))
        stored = forged["rounds"][0]["comparisons"]["reference"][first["task_id"]]
        stored["tasks"][0]["instance_ids"].reverse()
        with self.assertRaises(ValueError):
            replay(forged)

        forged = json.loads(json.dumps(report))
        forged["summary"]["profiles"][0]["methods"]["rwsp"]["overall"]["exact_tasks"]["rate"] = 0.5
        with self.assertRaises(ValueError):
            replay(forged)

    def test_nested_direct_comparison_preserves_the_construction_unavailability(self):
        recursive = run_round({"missing": lambda _: ConstructorTurn(None, failure="provider_timeout")}, seed=42)
        task_id = recursive["manifest"]["tasks"][0]["task_id"]
        direct = run_direct_comparison(recursive, "missing", offline_session, task_ids=(task_id,))
        summary = direct[task_id]["summary"]["rwsp"]
        self.assertEqual(summary["exact_task_success"], {"numerator": 0, "denominator": 0, "rate": None})
        self.assertEqual(summary["task_failures"], {"provider_timeout": 1})
        self.assertEqual(direct[task_id]["summary"][WEIGHTS]["available_task_count"], 1)

        source = {"budget_profile": "standard", "recursive": recursive, "comparisons": {"missing": direct}}
        report = build_report([source])
        self.assertEqual(replay(report), report)
        direct[task_id]["recursive_unavailability"] = "provider_rate_limit"
        with self.assertRaisesRegex(ValueError, "differs from replay"):
            build_report([source])

        task = draw_mixed_manifest(42).tasks[0]
        scored = recursive["attempts"][0]["tasks"][0]
        legacy = run_comparison(
            (paired_task(task.goal, task.instances, scored),), offline_session, inference_limit=task.inference_limit,
        )
        self.assertEqual(legacy["summary"]["rwsp"]["exact_task_success"]["rate"], 0.0)
        source["comparisons"]["missing"][task_id] = legacy
        archive = build_report([source])
        self.assertEqual(replay(archive), archive)
        self.assertIsNone(archive["summary"]["profiles"][0]["methods"]["rwsp"]["overall"]["exact_tasks"]["rate"])

    def test_uncertainty_uses_independent_attempts_and_equal_weight_round_means(self):
        sources = [
            {"budget_profile": "standard", "recursive": run_round({
                "reference": offline_constructor, "invalid": lambda _: ConstructorTurn(None),
                "unavailable": lambda _: ConstructorTurn(None, failure="provider_timeout"),
            }, seed=42)},
            {"budget_profile": "standard", "recursive": run_round(seed=43)},
        ]
        profile, = build_report(sources)["summary"]["profiles"]
        first, second = profile["rounds"]
        exact = first["attempt_uncertainty"]["rwsp"]["exact_tasks"]
        self.assertEqual((exact["n"], exact["mean"], exact["min"], exact["max"]), (2, 0.5, 0, 1))
        self.assertAlmostEqual(exact["sample_sd"], 0.7071067811865476)
        self.assertIsNone(second["attempt_uncertainty"]["rwsp"]["exact_tasks"]["sample_sd"])
        exact = profile["round_uncertainty"]["rwsp"]["exact_tasks"]
        self.assertEqual((exact["n"], exact["mean"], exact["min"], exact["max"]), (2, 0.75, 0.5, 1))
        self.assertEqual(profile["round_uncertainty"]["direct_a_solver"]["exact_tasks"]["n"], 0)

    def test_cost_points_charge_setup_once_on_shared_observed_task_prefixes(self):
        def construct(context):
            return replace(offline_constructor(context), usage=Usage(10, 20, 6))

        def open_session(method, session_id, profile):
            def run(context):
                if method == SOLVER:
                    return BaselineTurn(None, failure="provider_timeout")
                return replace(offline_session(method, session_id, profile)(context), usage=Usage(3, 4, 2))
            return run

        recursive = run_round({"paid": construct}, seed=42)
        direct = run_direct_comparison(recursive, "paid", open_session)
        sources = [{"budget_profile": "standard", "recursive": recursive, "comparisons": {"paid": direct}}]
        report = build_report(sources, local_cost_per_second_usd=0)
        weights, solver = report["summary"]["amortized"]
        self.assertEqual(weights["method"], WEIGHTS)
        self.assertEqual(solver["observed_prefix_task_count"], 0)
        self.assertEqual(solver["points"], [])
        first, second, *_ = weights["points"]
        self.assertEqual(first["estimated_usd_per_task"]["rwsp"]["total"], 6)
        self.assertEqual(second["estimated_usd_per_task"]["rwsp"]["total"], 3)
        self.assertEqual(second["estimated_usd_per_task"][WEIGHTS]["total"], 2)
        self.assertEqual(second["task_ids"], [task["task_id"] for task in recursive["manifest"]["tasks"][:2]])
        matched, = [row for row in report["summary"]["matched_cost"]
                    if row["metric"] == "estimated_usd" and row["task_ids"] == second["task_ids"]]
        self.assertEqual(matched["budget"], 6)
        self.assertEqual({row["method"]: row["cost"] for row in matched["operating_points"]}, {"rwsp": 6, WEIGHTS: 4})
        self.assertEqual(replay(report), report)

        unpriced = build_report(sources)["summary"]
        self.assertIsNone(unpriced["amortized"][0]["points"][0]["estimated_usd_per_task"])
        self.assertTrue(all(point["metric"] == "elapsed_ns" for point in unpriced["matched_cost"]))

        generous = run_round({"paid": construct}, seed=42, config=replace(CONFIG, max_actions=4))
        profiles = build_report([*sources, {"budget_profile": "generous", "recursive": generous}],
                                local_cost_per_second_usd=0)["summary"]
        all_tasks = [task["task_id"] for task in recursive["manifest"]["tasks"]]
        point, = [row for row in profiles["matched_cost"] if row["metric"] == "estimated_usd" and row["task_ids"] == all_tasks]
        self.assertEqual({row["budget_profile"] for row in point["operating_points"]}, {"standard", "generous"})
        limits = {row["budget_profile"]: row["resource_profile"] for row in point["operating_points"]}
        self.assertEqual(limits["standard"]["A"]["max_actions"], CONFIG.max_actions)
        self.assertEqual(limits["generous"]["A"]["max_actions"], 4)
        self.assertEqual(limits["standard"]["B"]["generation_work_limit"], CONFIG.generation_limit)
        self.assertEqual(limits["standard"]["C"]["inference_work_limits"], [
            task["inference_limit"] for task in recursive["manifest"]["tasks"]
        ])

    def test_amortized_points_require_both_methods_to_meet_the_exact_accuracy_target(self):
        recursive = run_round(seed=42)
        first, second = [task["task_id"] for task in recursive["manifest"]["tasks"][:2]]

        def open_session(method, session_id, profile):
            if session_id == f"{WEIGHTS}:{first}":
                return lambda context: BaselineTurn([0])
            return offline_session(method, session_id, profile)

        direct = run_direct_comparison(recursive, "reference", open_session, task_ids=(first, second))
        sources = [{"budget_profile": "standard", "recursive": recursive, "comparisons": {"reference": direct}}]
        weights, _ = build_report(sources)["summary"]["amortized"]
        self.assertEqual(weights["observed_prefix_task_count"], 2)
        self.assertEqual(weights["points"], [])
        weights, _ = build_report(sources, target_accuracy=0.5)["summary"]["amortized"]
        point, = weights["points"]
        self.assertEqual((point["task_count"], point["exact_tasks"][WEIGHTS]["rate"]), (2, 0.5))

    def test_cli_writes_and_replays_a_provider_free_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mixed-report.json"
            result = self.command("run", path, "--seed", 42)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(path.read_text(encoding="utf-8"))
            playback = self.command("replay", path)
            self.assertEqual(playback.returncode, 0, playback.stderr)
            self.assertEqual(json.loads(playback.stdout), json.loads(result.stdout))
            self.assertEqual(report["protocol"], "rwsp-mixed-report-v2")
            profile, = report["summary"]["profiles"]
            self.assertEqual(profile["methods"]["rwsp"]["stages"]["A"]["api_spend_usd"]["total"], 0)
            self.assertEqual(profile["methods"][WEIGHTS]["overall"]["task_coverage"]["scheduled"], 4)
            self.assertNotEqual(self.command("run", path, "--seed", 42).returncode, 0)
            inputs = Path(temporary) / "rounds.json"
            inputs.write_text(json.dumps(report["rounds"]), encoding="utf-8")
            rebuilt = Path(temporary) / "rebuilt.json"
            result = self.command("build", inputs, rebuilt)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(rebuilt.read_text(encoding="utf-8")), report)

    @staticmethod
    def command(*args):
        return subprocess.run(
            [sys.executable, "-m", "rwsp.mixed_report", *map(str, args)],
            capture_output=True, text=True, check=False,
        )
