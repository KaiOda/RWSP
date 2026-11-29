import json
import unittest
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rwsp import mixed_release, mixed_round
from rwsp.calibration_audit import audit_release
from rwsp.mixed_release import assess_round, preview, replay, run_release
from rwsp.neural import programmer_document


@contextmanager
def scratch_release(output_name, *, allow_diagnostic_draws=False):
    repo = Path(__file__).resolve().parents[1]
    registration = json.loads((repo / "docs" / "release-v7-protocol.json").read_bytes())
    registration["exposed_manifest_digests"] = []
    if allow_diagnostic_draws:
        # Keep all eligible fixture seeds within the range excluded from live release draws.
        registration["draw"]["diagnostic_seeds_excluded"] = [160, 2**128 - 1]
    journal_prefix = {"size_bytes": 0, "records": 0, "sha256": sha256(b"").hexdigest()}
    with (
        TemporaryDirectory() as folder,
        patch.object(mixed_release, "_inputs", return_value=(registration, ())),
        patch.object(mixed_release, "JOURNAL_PREFIX", journal_prefix),
    ):
        root = Path(folder)
        journal = root / "requests.jsonl"
        journal.touch()
        yield root / output_name, journal, root / "registration.json", root / "calibration.json"


class MixedReleaseTest(unittest.TestCase):
    def test_preview_rejects_changed_registration_before_creating_evidence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            registration = root / "registration.json"
            registration.write_text("{}", encoding="ascii")
            output = root / "fresh-release"
            with self.assertRaisesRegex(ValueError, "registration.*digest"):
                preview(output, root / "requests.jsonl", registration, root / "calibration.json")
            self.assertFalse(output.exists())
            self.assertFalse((root / "requests.jsonl").exists())

    def test_round_requires_exact_model_admitted_controls_and_both_behavioral_attempts(self):
        tasks = list(range(9))
        exemplar = {
            "available": True, "frozen": True, "valid_specialist_tasks": tasks,
            "exact_tasks": tasks[:6], "behavioral_misses": tasks[6:],
        }
        attempts = [dict(exemplar, attempt_id=name) for name in ("first", "second")]
        assessment = {"attempts": attempts, "finding": "partial_success_with_recurring_misses"}
        gate = {
            "returned_model": "gpt-6.2-astra", "minimum_valid_attempts_per_round": 2, "tasks_per_attempt": 9,
            "minimum_exact_tasks_per_valid_attempt": 6, "minimum_behavioral_misses_per_valid_attempt": 3,
        }
        completed = {"provider_status": "completed", "output_tokens": 100, "returned_model": gate["returned_model"]}
        requests = {"first": [completed], "second": [completed]}
        self.assertTrue(assess_round(assessment, {"admitted": True}, requests, gate)["passed"])
        self.assertFalse(assess_round(assessment, {"admitted": False}, requests, gate)["passed"])
        wrong_model = dict(completed, returned_model="gpt-6.2-astra-other")
        drift = assess_round(assessment, {"admitted": True}, {**requests, "second": [wrong_model]}, gate)
        self.assertFalse(drift["passed"])
        self.assertEqual(drift["gate_qualifying_attempts"], 1)
        self.assertEqual(drift["attempts"][1]["gate_failures"], ["unconfirmed_or_different_returned_model"])
        attempts[1].update(exact_tasks=tasks, behavioral_misses=[])
        saturated = assess_round(assessment, {"admitted": True}, requests, gate)
        self.assertFalse(saturated["passed"])
        self.assertEqual(saturated["attempts"][1]["gate_failures"], ["behavioral_miss_count_below_gate"])

    def test_release_closes_both_attempts_before_drawing_and_preserves_interruption(self):
        calls = []

        def send(provider, request):
            calls.append((provider, request["model"]))
            return 429, {}

        with scratch_release("release-fixture") as paths:
            output, journal, registration, calibration = paths
            schedule = preview(*paths)["plan"]["schedule"]
            self.assertEqual([entry["direct_requests"] for entry in schedule], [27, 27])
            rounds = output / "round-1"

            def diagnostic_draw(width):
                self.assertEqual(width, 128)
                self.assertTrue((output / "plan.json").is_file())
                self.assertTrue((rounds / "closed.json").is_file())
                self.assertTrue(all((rounds / f"{attempt_id}.json").is_file() for attempt_id in schedule[0]["attempt_ids"]))
                return 159

            with self.assertRaisesRegex(ValueError, "preregistered draw limit"):
                run_release(*paths, send, seed_source=diagnostic_draw, notify=lambda _: None)
            self.assertEqual(calls, [("openai", "gpt-6.2-astra")])
            self.assertEqual(len((rounds / "draws.jsonl").read_bytes().splitlines()), 256)
            self.assertFalse((rounds / "manifest.json").exists())
            self.assertFalse((output / "round-2").exists())
            self.assertTrue((output / "interrupted.json").is_file())

            outcome = replay(*paths)
            self.assertEqual(outcome["status"], "interrupted")
            self.assertFalse(outcome["qualified_for_release"])
            self.assertTrue(outcome["partial_round"]["construction_closed"])
            self.assertIsNone(outcome["partial_round"]["recorded_draw_sha256"])
            release_rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
            self.assertEqual([(row["phase"], row["event"], row.get("failure")) for row in release_rows], [
                ("release", "reserved", None),
                ("release", "returned", "provider_http_429"),
                ("release", "skipped", "provider_unavailable_after_http_429"),
            ])
            with self.assertRaisesRegex(ValueError, "already has activity"):
                run_release(output.with_name("another-attempt"), journal, registration, calibration, send)
            self.assertEqual(calls, [("openai", "gpt-6.2-astra")])

    def test_synthetic_two_round_release_is_replayable_and_binds_direct_requests(self):
        reference = programmer_document(mixed_round.reference_programmer(protocol=mixed_round.RECURRENT_PLANNING_PROTOCOL))
        seeds = iter(range(160))
        calls = []

        def send(provider, request):
            context = json.loads(request["input"])
            construction = "development_tasks" in context
            calls.append(construction)
            if len(calls) == 1:
                return 200, {"model": "provider-alias", "status": "incomplete",
                             "usage": {"input_tokens": 10, "output_tokens": 20}, "output": []}
            answer = {"action": "submit", "rationale": "Diagnostic analytical reference", "artifact": reference} if construction else []
            return 200, {
                "model": "gpt-6.2-astra", "status": "completed",
                "usage": {"input_tokens": 10, "output_tokens": 20},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}],
            }

        with scratch_release("synthetic-release", allow_diagnostic_draws=True) as paths:
            _, journal, _, _ = paths
            evidence = run_release(*paths, send, seed_source=lambda _: next(seeds), notify=lambda _: None)
            self.assertEqual(evidence["status"], "complete")
            self.assertEqual(len(evidence["rounds"]), 2)
            self.assertNotEqual(evidence["rounds"][0]["manifest_sha256"], evidence["rounds"][1]["manifest_sha256"])
            self.assertEqual(evidence["headroom_uncertainty_counts"]["exact_tasks"]["round_means"]["n"], 2)
            self.assertEqual(evidence["headroom_uncertainty_counts"]["exact_tasks"]["independent_fully_valid_attempts"]["mean"], 9)
            self.assertFalse(evidence["qualified_for_release"])
            self.assertEqual(calls, [True] * 3 + [False] * 27 + [True] * 2 + [False] * 27)
            audited = audit_release(*paths)
            self.assertEqual(audited["official"], evidence)
            supplemental = audited["supplemental"]
            counts = supplemental["headroom_uncertainty_counts_named_model"]["exact_tasks"]
            self.assertEqual(counts["independent_fully_valid_attempts"]["n"], 3)
            self.assertEqual(counts["round_means"]["n"], 2)
            for round_ in supplemental["rounds"]:
                self.assertEqual(len(round_["direct_requests"]), 27)
                gaps = round_["direct_objective_gaps"]
                self.assertEqual({family: gap["scheduled"] for family, gap in gaps.items()}, {"graph": 8, "planning": 8})

            rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
            target = next(row["sequence"] for row in rows if row["mode"] == "direct_a_to_c")
            for row in rows:
                if row["sequence"] == target:
                    row["request_input_sha256"] = "0" * 64
            journal.write_bytes(b"".join(json.dumps(row).encode("ascii") + b"\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "release requests or their order"):
                replay(*paths)
