import json
import tempfile
import unittest
from pathlib import Path

from rwsp.calibration import calibration_manifest
from rwsp.fixtures import GATE_TEMPLATES
from rwsp.manifest import load_manifest
from rwsp.pilot import run_pilot


def analytical_program():
    def repeat(count, *rows):
        return {"repeat": count, "rows": list(rows)}

    def affine_row(base, coefficients):
        return [0, *(value for col, weight in enumerate(coefficients) if weight
                     for value in (["+", base, col], weight))]

    gate_offset = ["*", 42, "i0"]
    selector = (1, -2, 1)
    gates = [repeat(12, affine_row(["+", ["+", gate_offset, base], "i1"], selector)) for base in (14, 28)]
    for weights in zip(*GATE_TEMPLATES.values(), strict=True):
        coefficients = [0] * 7
        for gate_id, weight in enumerate(weights, 1):
            coefficients[gate_id] += weight
            coefficients[gate_id + 1] -= 2 * weight
            coefficients[gate_id + 2] += weight
        gates.append(affine_row(gate_offset, coefficients))
    return {"format": "rwsp-neural-v1", "layers": [
        {"op": "sparse_affine", "rows": [repeat(25, repeat(14, [["-", 1, "i1"], "i0", 1]))]},
        {"op": "relu"},
        {"op": "sparse_affine", "rows": [repeat(8, *gates), repeat(12, affine_row(["+", 336, "i0"], selector))]},
    ]}


class FrontierPilotTests(unittest.TestCase):
    def test_single_model_uses_two_attempts_and_its_own_pricing(self):
        calls = []

        def fixture_send(request):
            calls.append(request["model"])
            context = json.loads(request["input"])
            if "development_tasks" in context:
                data = {"action": "submit", "rationale": "Use ReLU selectors.", "program": analytical_program()}
            else:
                data = [0] * (268 if context["mode"] == "direct_a_to_c" else 16)
            return 200, {
                "status": "completed",
                "usage": {"total_input_tokens": 100, "total_output_tokens": 20, "total_thought_tokens": 30},
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": json.dumps(data)}]}],
            }

        cases = [
            ("gemini-4-hydrogen", {"hydrogen": True}, [1.5, 7.5], 525),
            ("gemini-3.5-flash-lite", {"model": "gemini-3.5-flash-lite"}, [0.30, 2.50], 155),
        ]
        for model, selection, rates, per_call in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temp:
                calls.clear()
                output = Path(temp) / "release"
                run_pilot(output, fixture_send, **selection)
                self.assertEqual(calls, [model] * 8)
                protocol = json.loads((output / "protocol.json").read_text())
                self.assertEqual(protocol["models"], [model])
                self.assertEqual(protocol["guard_rates_usd_per_million"], rates)
                spend = json.loads((output / "spend.json").read_text())
                self.assertEqual(spend["known_estimated_microusd"], 8 * per_call)
                report = json.loads((output / "strict-round.json").read_text())
                self.assertEqual(len(report["attempts"]), 2)
                self.assertEqual(len(report["tasks"]), 18)
                self.assertEqual([path.name for path in output.glob("direct-*.json")], [f"direct-{model}.json"])

    def test_independent_construction_and_direct_baselines_share_the_private_round(self):
        calls = []

        def fixture_send(request):
            context = json.loads(request["input"])
            calls.append(context)
            self.assertFalse(request["store"])
            if len(calls) == 1:
                return 403, {}
            usage = {"total_input_tokens": 100, "total_output_tokens": 200, "total_thought_tokens": 50}
            if "development_tasks" in context:
                self.assertIn("numerical row program", context["request"])
                self.assertIn('"repeat": N', context["instructions"])
                if len(calls) == 2:
                    output = json.dumps({
                        "action": "submit", "rationale": "Construct selectors from adjacent ReLU hinges.",
                        "program": analytical_program(),
                    })
                elif len(calls) == 3:
                    output = ('{"action":"submit","rationale":"Duplicate test",'
                              '"artifact":{"format":"rwsp-neural-v1","layers":[{"op":"affine","op":"relu"}]}}')
                else:
                    output = "invalid JSON"
            else:
                count = 268 if context["mode"] == "direct_a_to_c" else 16
                output = json.dumps([0] * count)
            return 200, {
                "status": "completed", "model": request["model"], "usage": usage,
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": output}]}],
            }

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "release"
            run_pilot(output, fixture_send)
            manifest = load_manifest(output / "manifest.json")
            development = load_manifest("fixtures/development.json")
            calibration = calibration_manifest(development)
            public = {task.truth_table for suite in (development, calibration) for task in suite.tasks}
            self.assertFalse(public.intersection(task.truth_table for task in manifest.tasks))
            self.assertEqual(len(manifest.tasks), 9)
            self.assertEqual([len(call["history"]) for call in calls[:6]], [0, 0, 0, 1, 0, 1])
            self.assertTrue(all("mode" in call for call in calls[6:]))
            self.assertTrue(all("truth_table" not in call for call in calls[6:]))

            report = json.loads((output / "strict-round.json").read_text())
            self.assertEqual(
                [attempt["failure"] for attempt in report["attempts"]],
                ["provider_http_403", None, "action_budget", "action_budget"],
            )
            self.assertEqual(len(report["tasks"]), 36)
            self.assertEqual(report["attempts"][1]["A"]["output_tokens"], 250)
            self.assertEqual(report["attempts"][1]["audit"]["events"][0]["source"], analytical_program())
            self.assertEqual(report["summary"]["by_attempt"]["gemini-4-carbon-2"]["exact_task_success"]["numerator"], 9)
            self.assertEqual(report["attempts"][2]["audit"]["events"][0]["failure"], "invalid_action")
            self.assertIn(report["attempts"][1]["A"]["api_spend_usd"], (0.0027, 0.0054))
            baseline_ids = [manifest.tasks[index].task_id for index in (0, 3, 6)]
            expected = {
                "gemini-4-carbon": (["gemini-4-carbon-2"], {"provider_http_403": 1}, 1),
                "gemini-4-argon": (["gemini-4-argon-1", "gemini-4-argon-2"], {"action_budget": 2}, 0),
            }
            for model, (attempts, failures, success_rate) in expected.items():
                comparison = json.loads((output / f"direct-{model}.json").read_text())
                self.assertEqual(comparison["task_ids"], baseline_ids)
                self.assertEqual(list(comparison["amortized"]["by_attempt"]), attempts)
                strict = comparison["summary"]["rwsp"]
                self.assertEqual(strict["attempt_count"], 2)
                self.assertEqual(strict["unavailable_attempt_count"], 2 - len(attempts))
                self.assertEqual(strict["construction_failures"], failures)
                self.assertEqual(strict["scores"]["exact_task_success"]["rate"], success_rate)
            spend = json.loads((output / "spend.json").read_text())
            known = [
                row["usage"]["api_spend_usd"]
                for row in map(json.loads, (output / "requests.jsonl").read_text().splitlines())
                if row["event"] == "returned" and row["http_status"] == 200
            ]
            self.assertEqual(len(known), len(calls) - 1)
            self.assertEqual(spend["known_estimated_microusd"], sum(round(cost * 1_000_000) for cost in known))
            self.assertGreater(spend["unknown_reserved_microusd"], 0)
            self.assertLessEqual(spend["guarded_microusd"], 2_000_000)

    def test_unknown_usage_keeps_reservations_and_blocks_requests_over_the_shared_cap(self):
        calls = []

        def fixture_send(request):
            context = json.loads(request["input"])
            calls.append(context)
            output = "x" * 60_000 if "development_tasks" in context else "[]"
            return 200, {
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": output}]}],
            }

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "release"
            run_pilot(output, fixture_send)
            rows = list(map(json.loads, (output / "requests.jsonl").read_text().splitlines()))
            reservations = [row for row in rows if row["event"] == "reserved"]
            self.assertEqual(len(reservations), len(calls))
            self.assertTrue(any(row["event"] == "skipped" and row["failure"] == "budget_preflight" for row in rows))
            spend = json.loads((output / "spend.json").read_text())
            self.assertEqual(spend["known_estimated_microusd"], 0)
            self.assertEqual(spend["unknown_reserved_microusd"], sum(row["reserved_microusd"] for row in reservations))
            self.assertLessEqual(spend["unknown_reserved_microusd"], 2_000_000)

    def test_provider_wide_failure_preserves_unavailable_slots_without_more_requests(self):
        for status in (401, 402):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                calls = []

                def fixture_send(request):
                    calls.append(request)
                    return status, {}

                output = Path(temp) / "release"
                run_pilot(output, fixture_send)
                self.assertEqual(len(calls), 1)
                rows = list(map(json.loads, (output / "requests.jsonl").read_text().splitlines()))
                self.assertTrue(any(row["event"] == "skipped" for row in rows))
                self.assertEqual(
                    {row["failure"] for row in rows if row["event"] == "skipped"},
                    {f"provider_unavailable_after_http_{status}"},
                )
                strict = json.loads((output / "strict-round.json").read_text())
                self.assertEqual(len(strict["tasks"]), 36)
                self.assertEqual(strict["summary"]["scores"], None)
                self.assertEqual(strict["summary"]["unavailable_attempt_count"], 4)
                for model in ("gemini-4-carbon", "gemini-4-argon"):
                    comparison = json.loads((output / f"direct-{model}.json").read_text())
                    self.assertEqual(comparison["amortized"]["status"], "unavailable")
                    summaries = comparison["summary"]
                    self.assertIsNone(summaries["rwsp"]["scores"])
                    self.assertIsNone(summaries["direct_a_to_c"]["scores"])
                    self.assertEqual(summaries["direct_a_to_c"]["unavailable_task_count"], 3)
                    self.assertEqual(summaries["generic_circuit"]["scores"]["exact_task_success"]["numerator"], 3)
