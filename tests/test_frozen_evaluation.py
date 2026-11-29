import json
import unittest

from rwsp.circuit import ENCODED_SIZE, Circuit
from rwsp.evaluator import DEFAULT_INFERENCE_LIMIT, evaluate, score_specialist
from rwsp.fixtures import PUBLIC_CIRCUIT, human_engineered_programmer
from rwsp.neural import (
    MAX_ARTIFACT_BYTES, Affine, FrozenProgrammer, ReLU, SparseAffine, dump_programmer, load_programmer,
)
from rwsp.specialist import SPECIALIST_WEIGHT_COUNT


def artifact(*layers):
    return json.dumps({"format": "rwsp-neural-v1", "layers": layers}).encode()


class ProgrammerSerializationTest(unittest.TestCase):
    def test_sparse_affine_survives_freezing(self):
        programmer = FrozenProgrammer((SparseAffine(((0, 1, 2), (1, 0, 4))), ReLU()))
        self.assertEqual(load_programmer(dump_programmer(programmer)), programmer)


class FrozenEvaluationTest(unittest.TestCase):
    def test_artifact_receives_the_encoded_specification_on_each_task(self):
        # The last encoded field selects the output wire. Its only possible
        # values in these tasks are 0 and 1, so (1 - wire, wire) selects it.
        readout = [[1, ENCODED_SIZE - 1, -1], [0, ENCODED_SIZE - 1, 1]] + [[0]] * 10
        rows = [[0]] * (SPECIALIST_WEIGHT_COUNT - len(readout)) + readout
        data = artifact({"op": "sparse_affine", "rows": rows})
        programmer = load_programmer(data)
        tasks = (Circuit(2, (), 0), Circuit(2, (), 1))

        forward = [evaluate(programmer, circuit) for circuit in tasks]
        reverse = [evaluate(programmer, circuit) for circuit in reversed(tasks)]

        for result, repeated in zip(forward, reversed(reverse), strict=True):
            self.assertTrue(result.exact_success)
            self.assertTrue(result.generation_success)
            self.assertEqual(
                [row.observed for row in result.assignments],
                [row.observed for row in repeated.assignments],
            )
        self.assertEqual([row.observed for row in forward[0].assignments], [0, 0, 1, 1])
        self.assertEqual([row.observed for row in forward[1].assignments], [0, 1, 0, 1])
        self.assertTrue(evaluate(data, tasks[0]).exact_success)

    def test_missing_and_invalid_artifacts_keep_the_full_denominator(self):
        for name, programmer, failure in (
            ("absent", None, "missing_artifact"),
            ("not JSON", b"not a graph", "invalid_artifact"),
            ("duplicate fields", b'{"format":"rwsp-neural-v1","layers":[],"layers":[{"op":"relu"}]}',
             "invalid_artifact"),
            ("too many bytes", b" " * (MAX_ARTIFACT_BYTES + 1), "invalid_artifact"),
            ("too many layers", artifact(*[{"op": "relu"}] * 33), "invalid_artifact"),
            ("too wide", artifact({"op": "sparse_affine", "rows": [[0]] * 4097}),
             "invalid_artifact"),
            ("invalid shape", artifact({"op": "affine", "rows": [[0]]}), "invalid_artifact"),
            ("input out of range", artifact({"op": "sparse_affine", "rows": [[0, 25, 1]]}),
             "invalid_artifact"),
            ("duplicate inputs", artifact({"op": "sparse_affine", "rows": [[0, 0, 1, 0, 2]]}),
             "invalid_artifact"),
            ("nonfinite", artifact({"op": "sparse_affine", "rows": [[float("inf")]]}),
             "invalid_artifact"),
            ("network", artifact({"op": "network"}), "invalid_artifact"),
            ("file", artifact({"op": "file"}), "invalid_artifact"),
            ("external model", artifact({"op": "external_model"}), "invalid_artifact"),
            ("callback", FrozenProgrammer((lambda *_: self.fail("callback executed"),)),
             "invalid_artifact"),
        ):
            with self.subTest(name=name):
                result = evaluate(programmer, PUBLIC_CIRCUIT)
                self.assertEqual(result.failure, failure)
                self.assertFalse(result.generation_success)
                self.assertFalse(result.exact_success)
                self.assertEqual((result.correct_assignments, result.total_assignments), (0, 16))
                self.assertEqual(result.assignments, ())

    def test_missing_or_nonfinite_emitted_weights_fail_after_generation(self):
        for rows in ([[0]], [[0, 24, 1e308]] + [[0]] * (SPECIALIST_WEIGHT_COUNT - 1)):
            with self.subTest(width=len(rows)):
                result = evaluate(artifact({"op": "sparse_affine", "rows": rows}), PUBLIC_CIRCUIT)
                self.assertEqual(result.failure, "invalid_weights")
                self.assertGreater(result.generation.work_used, 0)
                self.assertFalse(result.generation_success)
                self.assertEqual((result.correct_assignments, result.total_assignments), (0, 16))

    def test_generation_and_inference_apply_independent_work_limits(self):
        programmer = human_engineered_programmer()
        passed = evaluate(programmer, PUBLIC_CIRCUIT)
        generation_work = passed.generation.work_used
        self.assertGreaterEqual(passed.generation.elapsed_ns, 0)
        self.assertEqual(len(passed.assignments), 16)
        for row in passed.assignments:
            self.assertEqual(row.inference.work_used, DEFAULT_INFERENCE_LIMIT)
            self.assertEqual(row.inference.work_limit, DEFAULT_INFERENCE_LIMIT)
            self.assertGreaterEqual(row.inference.elapsed_ns, 0)

        no_generation = evaluate(programmer, PUBLIC_CIRCUIT, generation_limit=generation_work - 1)
        self.assertEqual(no_generation.failure, "generation_budget")
        self.assertFalse(no_generation.generation_success)
        self.assertFalse(no_generation.exact_success)
        self.assertEqual(no_generation.generation.work_used, 0)
        self.assertEqual(no_generation.generation.work_limit, generation_work - 1)
        self.assertEqual(no_generation.total_assignments, 16)
        self.assertEqual(no_generation.assignments, ())

        no_inference = evaluate(
            programmer, PUBLIC_CIRCUIT,
            generation_limit=generation_work, inference_limit=DEFAULT_INFERENCE_LIMIT - 1,
        )
        self.assertEqual(no_inference.failure, "inference_budget")
        self.assertTrue(no_inference.generation_success)
        self.assertFalse(no_inference.exact_success)
        self.assertEqual(no_inference.generation.work_used, generation_work)
        self.assertEqual((no_inference.correct_assignments, no_inference.total_assignments), (0, 16))
        self.assertEqual(len(no_inference.assignments), 16)
        for row in no_inference.assignments:
            self.assertIsNone(row.observed)
            self.assertEqual(row.inference.work_used, 0)
            self.assertEqual(row.inference.work_limit, DEFAULT_INFERENCE_LIMIT - 1)

    def test_oversized_graph_fails_even_with_a_larger_generation_limit(self):
        programmer = FrozenProgrammer((
            Affine(((0,) * (ENCODED_SIZE + 1),) * 1_000),
            Affine(((0,) * 1_001,) * 1_000),
        ))

        result = evaluate(programmer, PUBLIC_CIRCUIT, generation_limit=2_000_000)

        self.assertEqual(result.failure, "invalid_artifact")
        self.assertIsNone(result.generation)
        self.assertEqual((result.correct_assignments, result.total_assignments), (0, 16))

    def test_nonfinite_inference_cannot_remove_an_assignment_from_scoring(self):
        readout = (1e308, 1e308) + (0,) * 10
        weights = (0,) * (SPECIALIST_WEIGHT_COUNT - len(readout)) + readout
        result = score_specialist(weights, Circuit(2, (), 0))

        self.assertEqual(result.failure, "invalid_inference")
        self.assertTrue(result.generation_success)
        self.assertFalse(result.exact_success)
        self.assertEqual((result.correct_assignments, result.total_assignments), (2, 4))
        self.assertEqual([row.observed for row in result.assignments], [0, 1, 1, None])
