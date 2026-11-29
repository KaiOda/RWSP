import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rwsp import mixed_release, mixed_round
from rwsp.mixed_release import assess_round, preview, replay, run_release
from rwsp.neural import programmer_document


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

    def test_private_fixture_closes_both_attempts_before_drawing_and_preserves_interruption(self):
        paid = next(
            (parent / ".rwsp-private" / "rwsp11-paid" for parent in Path(__file__).resolve().parents
             if (parent / ".rwsp-private" / "rwsp11-paid" / "release-registration-v7.json").is_file()),
            None,
        )
        if paid is None:
            self.skipTest("pinned private calibration evidence is not available")
        registration = paid / "release-registration-v7.json"
        calibration = paid / "calibration-v7-20261129T211817Z" / "calibration.json"
        calls = []

        def send(provider, request):
            calls.append((provider, request["model"]))
            return 429, {}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            journal = root / "requests.jsonl"
            with (paid / "requests.jsonl").open("rb") as stream:
                journal.write_bytes(b"".join(stream.readline() for _ in range(368)))
            output = root / "release-fixture"
            schedule = preview(output, journal, registration, calibration)["plan"]["schedule"]
            self.assertEqual([entry["direct_requests"] for entry in schedule], [27, 27])
            rounds = output / "round-1"

            def diagnostic_draw(width):
                self.assertEqual(width, 128)
                self.assertTrue((output / "plan.json").is_file())
                self.assertTrue((rounds / "closed.json").is_file())
                self.assertTrue(all((rounds / f"{attempt_id}.json").is_file() for attempt_id in schedule[0]["attempt_ids"]))
                return 159

            with self.assertRaisesRegex(ValueError, "preregistered draw limit"):
                run_release(output, journal, registration, calibration, send, seed_source=diagnostic_draw, notify=lambda _: None)
            self.assertEqual(calls, [("openai", "gpt-6.2-astra")])
            self.assertEqual(len((rounds / "draws.jsonl").read_bytes().splitlines()), 256)
            self.assertFalse((rounds / "manifest.json").exists())
            self.assertFalse((output / "round-2").exists())

            outcome = replay(output, journal, registration, calibration)
            self.assertEqual(outcome["status"], "interrupted")
            self.assertFalse(outcome["qualified_for_release"])
            self.assertTrue(outcome["partial_round"]["construction_closed"])
            release_rows = [json.loads(line) for line in journal.read_bytes().splitlines()[368:]]
            self.assertEqual([(row["phase"], row["event"], row.get("failure")) for row in release_rows], [
                ("release", "reserved", None),
                ("release", "returned", "provider_http_429"),
                ("release", "skipped", "provider_unavailable_after_http_429"),
            ])
            with self.assertRaisesRegex(ValueError, "already has activity"):
                run_release(root / "another-attempt", journal, registration, calibration, send)

    def test_synthetic_two_round_release_is_replayable_and_binds_direct_requests(self):
        root = Path(__file__).resolve().parents[1]
        registration = json.loads((root / "docs" / "release-v7-protocol.json").read_bytes())
        # Keep the entire fixture within seeds already reserved for diagnostics.
        registration["draw"] = {**registration["draw"], "diagnostic_seeds_excluded": [160, 2**128 - 1]}
        registration["exposed_manifest_digests"] = []
        journal_prefix = {"size_bytes": 0, "records": 0, "sha256": sha256(b"").hexdigest()}
        reference = programmer_document(mixed_round.reference_programmer(protocol=registration["benchmark"]))
        seeds = iter(range(160))
        calls = []

        def send(provider, request):
            context = json.loads(request["input"])
            construction = "development_tasks" in context
            calls.append(construction)
            answer = {"action": "submit", "rationale": "Diagnostic analytical reference", "artifact": reference} if construction else []
            return 200, {
                "model": "gpt-6.2-astra", "status": "completed",
                "usage": {"input_tokens": 10, "output_tokens": 20},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}],
            }

        with TemporaryDirectory() as folder, patch.object(mixed_release, "_inputs", return_value=(registration, ())), \
                patch.object(mixed_release, "JOURNAL_PREFIX", journal_prefix):
            directory = Path(folder)
            journal = directory / "requests.jsonl"
            journal.touch()
            output = directory / "synthetic-release"
            paths = output, journal, directory / "registration.json", directory / "calibration.json"
            evidence = run_release(*paths, send, seed_source=lambda _: next(seeds), notify=lambda _: None)
            self.assertEqual(evidence["status"], "complete")
            self.assertEqual(len(evidence["rounds"]), 2)
            self.assertNotEqual(evidence["rounds"][0]["manifest_sha256"], evidence["rounds"][1]["manifest_sha256"])
            self.assertEqual(evidence["headroom_uncertainty_counts"]["exact_tasks"]["round_means"]["n"], 2)
            self.assertEqual(evidence["headroom_uncertainty_counts"]["exact_tasks"]["independent_fully_valid_attempts"]["mean"], 9)
            self.assertFalse(evidence["qualified_for_release"])
            self.assertEqual(calls, ([True] * 2 + [False] * 27) * 2)
            self.assertEqual(replay(*paths), evidence)

            rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
            target = next(row["sequence"] for row in rows if row["mode"] == "direct_a_to_c")
            for row in rows:
                if row["sequence"] == target:
                    row["request_input_sha256"] = "0" * 64
            journal.write_bytes(b"".join(json.dumps(row).encode("ascii") + b"\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "release requests or their order"):
                replay(*paths)
