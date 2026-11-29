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
