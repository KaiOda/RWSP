import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from rwsp import dense_relational, graph, hard_graph, hard_planning, mixed_round, planning, recurrent_graph, relational
from rwsp.benchmark import generate_weights
from rwsp.calibration_requests import EXTENDED_CALIBRATION_CAP, SpendLedger
from rwsp.circuit import ENCODED_SIZE
from rwsp.direct import RWSP, SOLVER, WEIGHTS
from rwsp.mixed_calibration import ASTRA, CARBON, GENEROUS, register_release, replay, run_calibration, verify_ledger
from rwsp.neural import SparseAffine, programmer_document


class MixedCalibrationTest(unittest.TestCase):
    def test_balanced_draw_is_replayable_and_excludes_exposed_goals(self):
        manifest = mixed_round.draw_mixed_manifest(42, protocol="rwsp-mixed-round-v3")
        self.assertEqual([task.tier for task in manifest.tasks], [
            "interacting", "quantifier", "exception", "local", "quota", "quota",
            "resource", "deadline_precedence", "coupled",
        ])
        self.assertEqual(manifest.tasks[4].instances, manifest.tasks[5].instances)
        self.assertEqual(manifest.tasks[7].instances, manifest.tasks[8].instances)
        seeds = iter([42, *range(100)])
        redrawn = mixed_round.draw_disjoint_manifest((manifest,), seed_source=lambda _: next(seeds))
        first = {task.envelope.encoded() for task in manifest.tasks}
        self.assertTrue(first.isdisjoint(task.envelope.encoded() for task in redrawn.tasks))
        round_ = mixed_round.run_round(seed=redrawn.seed, protocol=redrawn.protocol)
        self.assertEqual(mixed_round.replay(round_)["manifest_sha256"], redrawn.sha256)
        with self.assertRaisesRegex(ValueError, "eligible"):
            mixed_round.draw_disjoint_manifest((manifest,), seed_source=lambda _: 42)

    def test_shared_spend_guard_preserves_unknown_reservations_across_runs(self):
        with TemporaryDirectory() as folder:
            journal = Path(folder) / "requests.jsonl"
            with SpendLedger(journal) as first:
                first.reserve({"phase": "calibration", "reserved_microusd": 8_000_000})
            with SpendLedger(journal) as second:
                self.assertIsNone(second.reserve({"phase": "calibration", "reserved_microusd": 2_000_000}))
                self.assertIsNone(second.reserve({"phase": "release", "reserved_microusd": 18_000_000}))
                approved = second.reserve({"phase": "release", "reserved_microusd": 15_000_000})
                second.close_request(approved, {"event": "returned"}, billed_microusd=1000, guarded_microusd=2000)
            with SpendLedger(journal) as reopened:
                self.assertEqual(reopened.summary()["guarded_microusd"], 8_002_000)
                self.assertEqual(reopened.summary()["unknown_reserved_microusd"], 8_000_000)

    def test_harder_protocol_supports_three_separated_rounds_after_v3(self):
        protocol = mixed_round.HARD_PROTOCOL
        old = mixed_round.draw_mixed_manifest(42, protocol=mixed_round.BALANCED_PROTOCOL)
        candidates = iter(range(256, 4096))
        exposed = (old,)
        for _ in range(3):
            manifest = mixed_round.draw_disjoint_manifest(
                exposed, protocol=protocol, seed_source=lambda _: next(candidates),
            )
            mixed_round.validate_disjoint_manifest(manifest, exposed)
            self.assertEqual([task.tier for task in manifest.tasks], [
                "interacting", "quantifier", "exception", "signed", "two_hop", "two_hop",
                "chain", "diamond", "join",
            ])
            self.assertEqual(sum(len(task.instances) for task in manifest.tasks), 72)
            exposed += (manifest,)
        self.assertTrue(mixed_round.check_two_round_pool(exposed[:2], protocol=protocol))

    def test_expanded_calibration_replays_prior_guard_policy(self):
        with TemporaryDirectory() as folder:
            journal = Path(folder) / "requests.jsonl"
            with SpendLedger(journal) as previous:
                previous.reserve({"run": "old", "phase": "calibration", "reserved_microusd": 8_000_000})
                old_summary = previous.summary()
            with SpendLedger(journal, calibration_cap=EXTENDED_CALIBRATION_CAP) as expanded:
                record = {"run": "new", "phase": "calibration", "calibration_cap_microusd": EXTENDED_CALIBRATION_CAP}
                self.assertIsNotNone(expanded.reserve({**record, "reserved_microusd": 4_000_000}))
                self.assertIsNone(expanded.reserve({**record, "reserved_microusd": 2_000_000}))
                self.assertIsNone(expanded.reserve({**record, "phase": "release", "reserved_microusd": 14_000_000}))
                self.assertEqual(expanded.summary()["guarded_microusd"], 12_000_000)
            with SpendLedger(journal) as previous:
                self.assertEqual(previous.summary(through_run="old"), old_summary)

    def test_dense_protocol_separates_rounds_after_both_prior_calibrations(self):
        protocol = mixed_round.DENSE_PROTOCOL
        exposed = tuple(mixed_round.draw_mixed_manifest(42, protocol=old)
                        for old in (mixed_round.BALANCED_PROTOCOL, mixed_round.HARD_PROTOCOL))
        candidates = iter(range(256, 4096))
        for _ in range(3):
            manifest = mixed_round.draw_disjoint_manifest(
                exposed, protocol=protocol, seed_source=lambda _: next(candidates),
            )
            mixed_round.validate_disjoint_manifest(manifest, exposed)
            self.assertEqual([task.family_version for task in manifest.tasks], [
                *([dense_relational.FAMILY_VERSION] * 3), *([hard_graph.FAMILY_VERSION] * 3),
                *([hard_planning.FAMILY_VERSION] * 3),
            ])
            exposed += (manifest,)
        self.assertTrue(mixed_round.check_two_round_pool(exposed[:3], protocol=protocol))

    def test_completed_calibration_replays_valid_misses_separately_from_unavailability(self):
        self._check_completed_calibration(mixed_round.BALANCED_PROTOCOL)

    def test_harder_calibration_scores_and_replays_the_three_new_family_versions(self):
        self._check_completed_calibration(mixed_round.HARD_PROTOCOL)

    def test_dense_calibration_replays_strict_and_direct_results(self):
        self._check_completed_calibration(mixed_round.DENSE_PROTOCOL)

    def test_recurrent_graph_calibration_replays_strict_and_direct_results(self):
        self._check_completed_calibration(mixed_round.RECURRENT_PROTOCOL)

    def test_recurrent_planning_calibration_replays_strict_and_direct_results(self):
        self._check_completed_calibration(mixed_round.RECURRENT_PLANNING_PROTOCOL)

    def _check_completed_calibration(self, protocol):
        reference = mixed_round.reference_programmer(protocol=protocol)
        graph_family = hard_graph if protocol in mixed_round.HARD_PROTOCOLS else graph
        if protocol in mixed_round.RECURRENT_GRAPH_PROTOCOLS:
            graph_family = recurrent_graph
        planning_family = hard_planning if protocol in mixed_round.HARD_PROTOCOLS else planning
        relational_observation = (
            dense_relational.observation if protocol in mixed_round.DENSE_RELATIONAL_PROTOCOLS
            else relational.relational_observation
        )
        relational_expected = (
            dense_relational.expected if protocol in mixed_round.DENSE_RELATIONAL_PROTOCOLS
            else relational.relational_expected
        )
        readout = reference.layers[-1]
        planning_bank = 2 * (ENCODED_SIZE + 1)
        rows = tuple((row[0], *(part for column, value in zip(row[1::2], row[2::2], strict=True)
                                if column < planning_bank for part in (column, value))) for row in readout.rows)
        partial = replace(reference, layers=(*reference.layers[:-1], SparseAffine(rows)))
        submissions = 0
        direct_tasks = {}

        def send(provider, request):
            nonlocal submissions
            if provider == CARBON.provider:
                return 429, {}
            prompt = json.loads(request["input"])
            if "development_tasks" in prompt:
                answer = {"action": "submit", "rationale": "Fixture with a fixed planning output.",
                          "artifact": programmer_document(partial)}
                if not prompt["history"]:
                    answer.update(action="test", task_id=next(iter(prompt["development_tasks"])))
                else:
                    submissions += 1
            else:
                self.assertNotIn("development_tasks", prompt)
                task = direct_tasks[json.dumps(prompt["task"]["goal"], sort_keys=True)]
                if "architecture" in prompt:
                    self.assertNotIn("observation", prompt)
                    answer = generate_weights(reference, task.envelope, task.weight_count,
                                              output_width=mixed_round.OUTPUT_WIDTH).weights
                else:
                    observation = tuple(prompt["observation"])
                    if task.family == "graph":
                        item = next(item for item in task.instances if graph_family.graph_observation(item) == observation)
                        answer = graph_family.solve_graph(task.goal, item)
                    elif task.family == "relational":
                        item = next(item for item in task.instances if relational_observation(item) == observation)
                        answer = relational_expected(task.goal, item)
                    else:
                        job_count = len(planning_family.JOBS)
                        start = 2 + job_count
                        item = planning_family.Scenario(observation[start:start + job_count], observation[start + job_count:])
                        answer = planning_family.certify_planning(task.goal, item)[1][0]
            return 200, {"model": "offline-fixture", "status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]},
            ], "usage": {"input_tokens": 99, "output_tokens": 72}}

        def draw(_):
            self.assertEqual(submissions, 2)
            manifest = mixed_round.draw_mixed_manifest(42, protocol=protocol)
            direct_tasks.update((json.dumps(task.document()["goal"], sort_keys=True), task) for task in manifest.tasks)
            return 42

        with TemporaryDirectory() as work:
            output, journal = Path(work) / "fixture", Path(work) / "requests.jsonl"
            report = run_calibration(output, journal, send, models=(ASTRA, CARBON), budgets=(GENEROUS,),
                                     seed_source=draw, notify=lambda _: None, benchmark=protocol)
            saved = json.loads((output / "calibration.json").read_bytes())
            evidence = replay(saved)
            self.assertEqual(evidence["manifest_sha256"], report["manifest_sha256"])
            self.assertTrue(evidence["admission"]["admitted"])
            astra, carbon = evidence["assessment"]["gpt-6.2-astra:generous"], evidence["assessment"]["gemini-4-carbon:generous"]
            self.assertEqual(astra["finding"], "partial_success_with_recurring_misses")
            self.assertEqual(carbon["finding"], "provider_or_budget_unavailable")
            self.assertEqual(len(astra["recurring_behavioral_misses"]), 3)
            self.assertEqual([len(attempt["exact_tasks"]) for attempt in astra["attempts"]], [6, 6])
            methods = evidence["summary"]["profiles"][0]["methods"]
            self.assertEqual(methods[WEIGHTS]["overall"]["exact_tasks"]["numerator"], 3)
            self.assertEqual(methods[SOLVER]["overall"]["exact_tasks"]["numerator"], 3)
            if protocol in mixed_round.RECURRENT_GRAPH_PROTOCOLS:
                scores = methods[RWSP]["overall"]
                self.assertEqual(scores["graph_objective_gap"], {
                    "total": 0, "measured": 48, "expected": 48, "mean": 0,
                })
                self.assertEqual(scores["objective_gap"]["expected"], 48)
            self.assertEqual(verify_ledger(saved, journal, output.name)["request_statuses"]["completed"], 31)
            if protocol == mixed_round.BALANCED_PROTOCOL:
                with self.assertRaisesRegex(ValueError, "blocked"):
                    register_release(saved, journal, output.name)
