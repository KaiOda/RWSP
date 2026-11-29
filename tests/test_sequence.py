import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from rwsp.neural import FrozenProgrammer, SparseAffine, programmer_document
from rwsp.pilot import OPENAI_SOL
from rwsp.sequence import EXAMPLE, INFERENCE_WORK, TIERS, draw, evaluate_sequence, reference_programmer
from rwsp.sequence_pilot import development_rules, replay, run_pilot


class SequenceTests(unittest.TestCase):
    def test_example_counts_overlaps_and_checks_the_last_bit(self):
        def outputs(bits):
            return EXAMPLE.truth_table()[int(bits, 2)]

        self.assertEqual(outputs("11100000"), 1)
        self.assertEqual(outputs("11000000"), 0)
        self.assertEqual(outputs("11110000"), 0)
        self.assertEqual(outputs("11100001"), 0)

    def test_split_and_exhaustive_controls(self):
        public = development_rules()
        heldout = draw(73, per_tier=3, exclude=public)
        self.assertEqual(Counter(rule.tier for rule in heldout), dict.fromkeys(TIERS, 3))
        self.assertTrue({r.composition for r in public}.isdisjoint(r.composition for r in heldout))
        self.assertTrue({r.truth_table() for r in public}.isdisjoint(r.truth_table() for r in heldout))
        graph = reference_programmer()
        for rule in (*public, *heldout):
            result = evaluate_sequence(graph, rule)
            self.assertEqual((result.correct_assignments, result.total_assignments), (256, 256))
        self.assertEqual(evaluate_sequence(graph, EXAMPLE, inference_limit=INFERENCE_WORK - 1).failure,
                         "inference_budget")
        self.assertEqual(evaluate_sequence(graph, EXAMPLE, generation_limit=0).failure, "generation_budget")
        invalid = FrozenProgrammer((SparseAffine(((0,),)),))
        self.assertEqual(evaluate_sequence(invalid, EXAMPLE).failure, "invalid_weights")
        self.assertFalse(evaluate_sequence(graph, heldout[0], weight_rule=heldout[1]).exact_success)

    def test_shared_holdout_waits_for_every_attempt_and_replays(self):
        graph = programmer_document(reference_programmer())
        requests = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"

            def send(request):
                self.assertFalse((output / "holdout.json").exists())
                prompt = json.loads(request["input"])
                first_turn = not prompt["history"]
                requests.append((request["model"], first_turn))
                action = {"action": "test" if first_turn else "submit", "artifact": graph,
                          "rationale": "Analytical test graph."}
                if first_turn:
                    action["task_id"] = next(iter(prompt["development_tasks"]))
                content = json.dumps(action)
                if request["model"] == OPENAI_SOL:
                    self.assertEqual(request["reasoning"]["effort"], "high")
                    return 200, {"status": "completed", "usage": {"input_tokens": 100, "output_tokens": 100},
                                 "output": [{"type": "message", "content": [{"type": "output_text", "text": content}]}]}
                self.assertEqual(request["generation_config"]["thinking_level"], "high")
                return 200, {"status": "completed",
                             "usage": {"total_input_tokens": 100, "total_output_tokens": 100},
                             "steps": [{"type": "model_output", "content": [{"type": "text", "text": content}]}]}

            def seed(bits):
                self.assertEqual((bits, len(requests)), (128, 8))
                return 73

            with patch("rwsp.sequence_pilot.randbits", side_effect=seed):
                summary = run_pilot(output, send, lambda _: None)
            self.assertEqual(summary, replay(output))
            for model in summary.values():
                self.assertEqual((model["valid_programmers"], model["exact_tasks"], model["scored_tasks"]), (2, 18, 18))


if __name__ == "__main__":
    unittest.main()
