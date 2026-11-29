"""Run a frozen neural programmer and score its specialist exhaustively."""

from dataclasses import dataclass
from itertools import product

from .circuit import Circuit, encode, oracle
from .neural import FrozenProgrammer, Vector, run
from .specialist import pack, predict


@dataclass(frozen=True)
class AssignmentResult:
    assignment: tuple[int, ...]
    expected: int
    observed: int


@dataclass(frozen=True)
class TaskResult:
    exact_success: bool
    correct_assignments: int
    total_assignments: int
    first_mismatch: tuple[int, ...] | None
    assignments: tuple[AssignmentResult, ...]


def evaluate(programmer: FrozenProgrammer, circuit: Circuit) -> TaskResult:
    return score_specialist(run(programmer, encode(circuit)), circuit)


def score_specialist(values: Vector, circuit: Circuit) -> TaskResult:
    weights = pack(values)
    correct = 0
    first_mismatch = None
    assignments = []
    total = 1 << circuit.input_count
    for assignment in product((0, 1), repeat=circuit.input_count):
        expected = oracle(circuit, assignment)
        observed = predict(weights, assignment)
        assignments.append(AssignmentResult(assignment, expected, observed))
        if observed == expected:
            correct += 1
        elif first_mismatch is None:
            first_mismatch = assignment
    return TaskResult(correct == total, correct, total, first_mismatch, tuple(assignments))
