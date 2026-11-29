import unittest

from rwsp.circuit import ENCODED_SIZE
from rwsp.evaluator import evaluate
from rwsp.fixtures import PUBLIC_CIRCUIT, human_engineered_programmer
from rwsp.neural import Affine, FrozenProgrammer
from rwsp.specialist import SPECIALIST_WEIGHT_COUNT


class EvaluatorTest(unittest.TestCase):
    def test_human_engineered_programmer_solves_public_circuit(self):
        result = evaluate(human_engineered_programmer(), PUBLIC_CIRCUIT)

        self.assertTrue(result.exact_success)
        self.assertEqual(
            (result.correct_assignments, result.total_assignments), (16, 16),
        )
        self.assertIsNone(result.first_mismatch)
        self.assertEqual(
            [row.assignment for row in result.assignments if row.observed],
            [(1, 1, 1, 1)],
        )

    def test_single_wrong_rare_positive_fails_exact_scoring(self):
        row = (0,) * (ENCODED_SIZE + 1)
        constant_zero = FrozenProgrammer((Affine((row,) * SPECIALIST_WEIGHT_COUNT),))

        result = evaluate(constant_zero, PUBLIC_CIRCUIT)

        self.assertFalse(result.exact_success)
        self.assertEqual(
            (result.correct_assignments, result.total_assignments), (15, 16),
        )
        self.assertEqual(result.first_mismatch, (1, 1, 1, 1))
        self.assertEqual(
            [(row.assignment, row.expected, row.observed) for row in result.assignments
             if row.expected != row.observed],
            [((1, 1, 1, 1), 1, 0)],
        )
