import json
import subprocess
import sys
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from rwsp import hard_planning, mixed_round, recurrent_graph
from rwsp.calibration_audit import audit
from rwsp.calibration_requests import SpendLedger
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
