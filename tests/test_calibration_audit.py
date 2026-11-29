import json
import subprocess
import sys
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rwsp import hard_planning, mixed_release, mixed_round, recurrent_graph
from rwsp.calibration_audit import _release_requests, audit, audit_release
from rwsp.calibration_requests import GuardedRequests, SpendLedger
from rwsp.direct import SOLVER
from rwsp.mixed_calibration import ASTRA, CARBON, GENEROUS, run_calibration


class CalibrationAuditTest(unittest.TestCase):
    def test_audit_verifies_source_draw_history_and_raw_objective_evidence(self):
        protocol = mixed_round.RECURRENT_PLANNING_PROTOCOL
        drawn = mixed_round.draw_mixed_manifest(42, protocol=protocol)
        graph = next(task for task in drawn.tasks if task.family == "graph")
        planning = next(task for task in drawn.tasks if task.family == "planning")
        answers = {
            recurrent_graph.FAMILY_VERSION: {
                recurrent_graph.graph_observation(instance): recurrent_graph.solve_graph(graph.goal, instance)
                for instance in graph.instances
            },
            planning.family_version: {
                hard_planning.observation(instance): hard_planning.certify_planning(planning.goal, instance)[1][0]
                for instance in planning.instances
            },
        }
        graph_answers = answers[graph.family_version]
        graph_answers[recurrent_graph.graph_observation(graph.instances[0])] = [2]
        graph_answers[recurrent_graph.graph_observation(graph.instances[-1])] = [0, 1, 2, 1, 0, 0]
        answers[planning.family_version][hard_planning.observation(planning.instances[0])] = [hard_planning.STOP]

        def send(provider, request):
            if provider == CARBON.provider:
                return 429, {}
            prompt = json.loads(request["input"])
            response = "{}"
            if "observation" in prompt:
                family = prompt["task"]["family_version"]
                if family in answers:
                    response = json.dumps(answers[family][tuple(prompt["observation"])])
                else:
                    response = "NaN"
            return 200, {"status": "incomplete", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": response}]},
            ], "usage": {"input_tokens": 99, "output_tokens": 72}}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            journal, output = root / "journal.jsonl", root / "fixture"
            exposed = tuple(mixed_round.draw_mixed_manifest(42, protocol=earlier) for earlier in (
                mixed_round.BALANCED_PROTOCOL, mixed_round.HARD_PROTOCOL,
            ))
            with SpendLedger(journal) as ledger:
                for phase, manifest in zip(("calibration", "release"), exposed, strict=True):
                    if phase == "release":
                        run, original = "prior-release-round-1", root / "prior-release" / "round-1"
                    else:
                        run, original = "prior-calibration", root / "prior-calibration"
                    original.mkdir(parents=True)
                    (original / "manifest.json").write_text(json.dumps(manifest.document()), encoding="utf-8")
                    ledger.skip({"run": run, "phase": phase}, "budget_preflight")
            saved = run_calibration(output, journal, send, models=(ASTRA, CARBON), budgets=(GENEROUS,),
                                    seed_source=lambda _: 42, exposed=exposed, notify=lambda _: None,
                                    benchmark=protocol)
            # Simulate a source pin captured before the offline tool was added.
            for tool in ("calibration_audit.py", "mixed_release.py"):
                saved["harness"].pop(tool, None)
            report_path = output / "calibration.json"
            report_path.write_text(json.dumps(saved), encoding="utf-8")
            prefix = journal.read_bytes()
            with SpendLedger(journal) as ledger:
                ledger.skip({"run": "future", "phase": "calibration"}, "budget_preflight")

            checkout = Path(__file__).resolve().parents[1]
            expected = [manifest.sha256 for manifest in exposed]
            pins_path = root / "expected.json"
            pins_path.write_text(json.dumps(expected), encoding="utf-8")
            command = subprocess.run([
                sys.executable, "-m", "rwsp.calibration_audit", str(report_path),
                "--ledger", str(journal), "--run-root", str(root), "--source-dir", str(checkout),
                "--expected-exposed", str(pins_path),
            ], cwd=checkout, capture_output=True, text=True)
            self.assertEqual(command.returncode, 0, command.stderr)
            audited = json.loads(command.stdout)
            self.assertEqual(audited["exposure"]["verification"], "journal-and-original-runs")
            self.assertEqual([entry["phase"] for entry in audited["exposure"]["draws"]],
                             ["calibration", "release", "calibration"])
            self.assertEqual(audited["ledger"]["prefix_sha256"], sha256(prefix).hexdigest())
            self.assertEqual(audited["source"]["verification"], "matched-source-directory")
            self.assertEqual(audited["direct_objective_gaps"]["gpt-6.2-astra:generous"], {
                "graph": {"family_version": "rwsp-weighted-graph-labeling-v6", "unit": "weighted_reward",
                          "scheduled": 8, "available": 8, "measured": 7, "total": 2, "mean": 2 / 7},
                "planning": {"family_version": "rwsp-resource-planning-v7", "unit": "completed_reward",
                             "scheduled": 8, "available": 8, "measured": 8, "total": 20, "mean": 2.5},
            })
            carbon = audited["direct_objective_gaps"]["gemini-4-carbon:generous"]
            self.assertEqual([(group["available"], group["measured"], group["mean"]) for group in carbon.values()],
                             [(0, 0, None), (0, 0, None)])
            with self.assertRaisesRegex(ValueError, "independent expected sequence"):
                audit(report_path, expected_exposed=list(reversed(expected)))
            with self.assertRaisesRegex(ValueError, "supplied source directory"):
                audit(report_path, source_dir=output)

            changed = output / "changed.json"
            malformed = deepcopy(saved)
            malformed["harness"]["mixed_calibration.py"] = "0" * 63
            changed.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid recorded calibration harness snapshot"):
                audit(changed)
            weak_pin = deepcopy(saved)
            del weak_pin["harness"]["direct.py"]
            changed.write_text(json.dumps(weak_pin), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "supplied source directory"):
                audit(changed, source_dir=checkout)

            changed.write_text(json.dumps({**saved, "exposed": saved["exposed"][:1]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "omits or reorders journal draw prior-release-round-1"):
                audit(changed, ledger_path=journal, run_root=root)

            tampered_response = deepcopy(saved)
            comparison, = tampered_response["comparisons"]["gpt-6.2-astra:generous"].values()
            comparison[graph.task_id]["tasks"][0][SOLVER]["requests"][0]["response"] = []
            changed.write_text(json.dumps(tampered_response), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from the raw shared journal"):
                audit(changed, ledger_path=journal, run_root=root)

            ambiguous = root / "prior-release-round-1"
            ambiguous.mkdir()
            (ambiguous / "manifest.json").write_text(json.dumps(exposed[-1].document()), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ambiguous original manifests"):
                audit(report_path, ledger_path=journal, run_root=root)

    def test_release_requests_audit_incomplete_model_and_token_usage(self):
        model = ASTRA.model
        responses = iter((
            (200, {"model": "provider-alias", "status": "incomplete", "usage": {"input_tokens": 12, "output_tokens": 6}}),
            (200, {"model": model, "status": "completed"}),
            (200, {"status": "incomplete", "usage": {"input_tokens": 12, "output_tokens": 11}}),
        ))
        with TemporaryDirectory() as folder:
            with SpendLedger(Path(folder) / "requests.jsonl") as ledger:
                guarded = GuardedRequests(ledger, lambda *_: next(responses), run_id="fixture", phase="release",
                                          notify=lambda _: None)
                for _ in range(3):
                    guarded.request(ASTRA, "attempt", "construction", {}, output_bound=10)
                evidence = _release_requests(ledger.rows, 30, model)

                self.assertEqual([row["journal_record"] for row in evidence], [32, 34, 36])
                self.assertEqual([row["reservation_record"] for row in evidence], [31, 33, 35])
                self.assertEqual([row["exact_returned_model"] for row in evidence], [False, True, False])
                self.assertEqual([row["provider_status"] for row in evidence], ["incomplete", "completed", "incomplete"])
                self.assertEqual([row["input_token_reservation_exceeded"] for row in evidence], [False, None, False])
                self.assertEqual([row["output_token_reservation_exceeded"] for row in evidence], [False, None, True])
                self.assertEqual([row["token_reservation_exceeded"] for row in evidence], [False, False, True])
                self.assertEqual([(row["billed_microusd"], row["guarded_microusd"]) for row in evidence],
                                 [(336, 336), (None, None), (536, 536)])
                rows = deepcopy(ledger.rows)
                rows[-1]["token_reservation_exceeded"] = False
                with self.assertRaisesRegex(ValueError, "flag differs from measured usage"):
                    _release_requests(rows, 30, model)

    def test_release_audit_replays_interrupted_slots_and_rejects_orphan_receipts(self):
        calibration = mixed_release.calibration
        registration_path = Path(__file__).resolve().parents[1] / "docs" / "release-v7-protocol.json"
        registration = json.loads(registration_path.read_bytes())
        prefix = {"size_bytes": 0, "records": 0, "sha256": sha256(b"").hexdigest()}
        with (
            TemporaryDirectory() as folder,
            patch.object(mixed_release, "_inputs", return_value=(registration, ())),
            patch.object(mixed_release, "JOURNAL_PREFIX", prefix),
        ):
            root = Path(folder)
            journal, output = root / "requests.jsonl", root / "synthetic-release"
            paths = (output, journal, registration_path, root / "calibration.json")
            plan = mixed_release._plan(output, registration)
            slot = plan["schedule"][0]
            first, second = slot["attempt_ids"]
            directory = output / "round-1"
            directory.mkdir(parents=True)
            mixed_release._write(output / "plan.json", plan)

            replies = iter(((500, {}), KeyboardInterrupt()))

            def send(*_):
                reply = next(replies)
                if isinstance(reply, KeyboardInterrupt):
                    raise reply
                return reply

            with SpendLedger(journal, calibration_cap=plan["cohorts"]["calibration_cap_microusd"]) as ledger:
                requests = GuardedRequests(ledger, send, run_id=slot["run_id"], phase="release", notify=lambda _: None)
                config = calibration._config(ASTRA, GENEROUS, mixed_release.BENCHMARK)
                attempt = mixed_round.close_attempt(calibration._constructor(requests, ASTRA, GENEROUS, first),
                                                    config, mixed_release.BENCHMARK)
                mixed_release._write(directory / f"{first}.json", attempt.audit_document())
                with self.assertRaises(KeyboardInterrupt):
                    mixed_round.close_attempt(calibration._constructor(requests, ASTRA, GENEROUS, second),
                                              config, mixed_release.BENCHMARK)
                interrupted = {"error_type": "KeyboardInterrupt", "completed_rounds": [],
                               "journal_records": len(ledger.rows), "spend": ledger.summary()}
                mixed_release._write(output / "interrupted.json", interrupted)

            evidence = audit_release(*paths)
            self.assertEqual(evidence["official"], mixed_release.replay(*paths))
            supplemental = evidence["supplemental"]
            self.assertEqual(supplemental["journal"], {
                "size_bytes": journal.stat().st_size, "sha256": sha256(journal.read_bytes()).hexdigest(),
                "records": 3, "preregistered_prefix": prefix,
            })
            self.assertEqual(supplemental["interruption_receipt"]["error_type"], "KeyboardInterrupt")
            round_, later = supplemental["rounds"]
            self.assertEqual((round_["status"], later["status"]), ("interrupted", "not_started"))
            self.assertEqual([slot["status"] for slot in round_["attempts"]], ["audit_recorded", "outstanding_reservation"])
            self.assertEqual(round_["attempts"][0]["construction_failure"], "provider_http_500")
            request, = round_["attempts"][1]["requests"]
            self.assertEqual((request["journal_record"], request["sequence"]), (3, 2))
            self.assertEqual(supplemental["headroom_uncertainty_counts_named_model"]["exact_tasks"]["round_means"]["n"], 0)

            for name in ("manifest.json", "draws.jsonl"):
                orphan = directory / name
                with self.subTest(receipt=name):
                    orphan.write_text("{}", encoding="ascii")
                    with self.assertRaisesRegex(ValueError, "orphan release draw or manifest"):
                        audit_release(*paths)
                    orphan.unlink()
            closure = directory / "closed.json"
            mixed_release._write(closure, {"journal_records": 0, "attempt_audits_sha256": {}})
            with self.assertRaisesRegex(ValueError, "closure is out of order"):
                audit_release(*paths)
