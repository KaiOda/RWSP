import json
import tempfile
import unittest
from pathlib import Path

from rwsp.calibration import calibration_manifest
from rwsp.manifest import load_manifest
from rwsp.pilot import run_pilot


class FrontierPilotTests(unittest.TestCase):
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
                if len(calls) == 2:
                    output = json.dumps({
                        "action": "submit", "rationale": "Use an all-zero readout.",
                        "artifact": {"format": "rwsp-neural-v1", "layers": [
                            {"op": "sparse_affine", "rows": [[0]] * 268},
                        ]},
                    })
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
            self.assertIn(report["attempts"][1]["A"]["api_spend_usd"], (0.0027, 0.0054))
            baseline_ids = [manifest.tasks[index].task_id for index in (0, 3, 6)]
            for model in ("gemini-4-carbon", "gemini-4-argon"):
                comparison = json.loads((output / f"direct-{model}.json").read_text())
                self.assertEqual(comparison["task_ids"], baseline_ids)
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
                self.assertEqual(strict["available_attempts"]["summary"], None)
                self.assertEqual(len(strict["available_attempts"]["excluded_attempt_ids"]), 4)
