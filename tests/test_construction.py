import hashlib
import json
import unittest

from rwsp.circuit import Circuit, Gate
from rwsp.construction import (
    ConstructionConfig, ConstructorTurn, Usage, offline_constructor, run_construction,
)
from rwsp.evaluator import evaluate
from rwsp.fixtures import PUBLIC_CIRCUIT


class ConstructionTest(unittest.TestCase):
    def test_adapter_failure_is_logged_once_with_its_usage(self):
        turns = iter((
            ConstructorTurn(None, Usage(2, 3, 0.25)),
            ConstructorTurn(None, Usage(5, 7, 0.50), failure="provider_http_402"),
        ))
        result = run_construction(
            lambda _: next(turns), {"public-and": PUBLIC_CIRCUIT},
            config=ConstructionConfig("test", "failure", 3),
        )
        self.assertEqual(result.failure, "provider_http_402")
        self.assertEqual(result.usage, Usage(7, 10, 0.75))
        self.assertEqual([(x.failure, x.usage) for x in result.events], [
            ("invalid_action", Usage(2, 3, 0.25)), ("provider_http_402", Usage(5, 7, 0.50)),
        ])

    def test_compacts_repeated_weights_before_freezing_and_records_the_source(self):
        program = {"format": "rwsp-neural-v1", "layers": [{
            "op": "sparse_affine", "rows": [
                {"repeat": 256, "rows": [[0]]},
                {"repeat": 2, "rows": [{"repeat": 6, "rows": [[0, ["+", ["*", 6, "i0"], "i1"], 1]]}]},
            ],
        }]}
        result = run_construction(
            lambda context: ConstructorTurn({
                "action": "submit", "rationale": "Compute readout edges by index.", "program": program,
            }),
            {"public-and": PUBLIC_CIRCUIT}, config=ConstructionConfig("test", "row-template", 1),
        )
        event, = result.audit_document()["events"]
        self.assertIsNone(result.failure)
        self.assertEqual(event["source"], program)
        self.assertEqual(event["candidate"]["layers"][0]["rows"][-12:], [[0, i, 1] for i in range(12)])
        self.assertEqual(result.receipt.sha256, hashlib.sha256(result.artifact).hexdigest())

    def test_rejects_out_of_scope_indexes_and_oversized_expansions(self):
        for rows in ([["i0"]], [{"repeat": 4097, "rows": [[0]]}], [[["call", 1, 2]]]):
            with self.subTest(rows=rows):
                program = {"format": "rwsp-neural-v1", "layers": [{"op": "sparse_affine", "rows": rows}]}
                result = run_construction(
                    lambda context: ConstructorTurn({"action": "submit", "rationale": "Test bounds.", "program": program}),
                    {"public-and": PUBLIC_CIRCUIT}, config=ConstructionConfig("test", "row-template", 1),
                )
                self.assertEqual(result.failure, "invalid_program")
                self.assertEqual(result.audit_document()["events"][0]["source"], program)
                self.assertIsNone(result.artifact)

    def test_offline_constructor_revises_from_public_feedback_and_freezes(self):
        result = run_construction(
            offline_constructor, {"public-and": PUBLIC_CIRCUIT},
            config=ConstructionConfig("local", "offline-fixture", 3),
        )

        self.assertIsNone(result.failure)
        self.assertEqual([event.action for event in result.events], ["test", "test", "submit"])
        self.assertEqual(result.events[0].feedback.first_mismatch, (1, 0, 0, 0))
        self.assertTrue(result.events[1].feedback.exact_success)
        self.assertEqual(result.receipt.sha256, hashlib.sha256(result.artifact).hexdigest())
        self.assertEqual(result.receipt.size_bytes, len(result.artifact))
        audited = result.audit_document()["events"][-1]["candidate"]
        self.assertEqual(json.dumps(audited, sort_keys=True, separators=(",", ":")).encode(), result.artifact)

        held_out = Circuit(2, (Gate("XOR", 0, 1),), 2)
        evaluated = evaluate(result.artifact, held_out)
        self.assertTrue(evaluated.exact_success)
        self.assertEqual([row.observed for row in evaluated.assignments], [0, 1, 1, 0])

    def test_public_tool_feedback_is_json_data_and_budget_exhaustion_retains_attempt(self):
        def constructor(context):
            tasks = context["development_tasks"]
            self.assertEqual(set(tasks), {"public-and"})
            action = offline_constructor(context).action
            if context["history"]:
                mismatch = context["history"][-1]["feedback"]["first_mismatch"]
                self.assertEqual(mismatch, [1, 0, 0, 0])
            tasks.clear()
            return ConstructorTurn(action, Usage(12, 8, 0.25))

        result = run_construction(
            constructor, {"public-and": PUBLIC_CIRCUIT},
            config=ConstructionConfig("fixture", "bounded", 2),
        )

        self.assertEqual(result.failure, "action_budget")
        self.assertIsNone(result.artifact)
        self.assertIsNone(result.receipt)
        self.assertEqual(result.usage, Usage(24, 16, 0.50))
        self.assertEqual(len(result.events), 2)
        audit = result.audit_document()
        self.assertEqual(audit["public_context"]["config"]["max_actions"], 2)
        self.assertEqual(audit["events"][0]["candidate"]["format"], "rwsp-neural-v1")

    def test_tool_rejects_other_actions_and_tasks_and_uses_the_configured_evaluator(self):
        valid = {"format": "rwsp-neural-v1", "layers": [{"op": "relu"}]}
        turns = iter((
            {"action": "exec", "command": "run a program"},
            {"action": "test", "task_id": "private", "rationale": "try private", "artifact": valid},
            {"action": "test", "task_id": "public-and", "rationale": "check graph", "artifact": valid},
            {"action": "submit", "rationale": "invalid", "artifact": {
                "format": "rwsp-neural-v1", "layers": [{"op": "network"}],
            }},
        ))
        result = run_construction(
            lambda _: ConstructorTurn(next(turns)), {"public-and": PUBLIC_CIRCUIT},
            config=ConstructionConfig("fixture", "rejections", 6, generation_limit=0),
        )

        rejected, private, public, submitted = result.events
        self.assertEqual(rejected.failure, "invalid_action")
        self.assertEqual(private.failure, "unknown_task")
        self.assertIsNone(private.feedback)
        self.assertEqual(public.feedback.failure, "generation_budget")
        self.assertEqual(public.feedback.generation.work_limit, 0)
        self.assertEqual(submitted.failure, "invalid_artifact")
        self.assertEqual(result.failure, "invalid_artifact")
        self.assertIsNone(result.artifact)
        self.assertEqual(result.usage, Usage())
