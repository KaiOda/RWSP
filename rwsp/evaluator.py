"""Run a frozen neural programmer and score its specialist exhaustively."""

from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter_ns

from .circuit import Circuit, encode, oracle
from .neural import FrozenProgrammer, InvalidProgrammer, Vector, run, validate_programmer
from .specialist import SPECIALIST_INFERENCE_WORK, pack, predict

DEFAULT_GENERATION_LIMIT = 250_000
DEFAULT_INFERENCE_LIMIT = SPECIALIST_INFERENCE_WORK


@dataclass(frozen=True)
class StageMeasurement:
    work_used: int
    work_limit: int
    elapsed_ns: int


@dataclass(frozen=True)
class AssignmentResult:
    assignment: tuple[int, ...]
    expected: int
    observed: int | None
    inference: StageMeasurement | None = None


@dataclass(frozen=True)
class TaskResult:
    exact_success: bool
    correct_assignments: int
    total_assignments: int
    first_mismatch: tuple[int, ...] | None
    assignments: tuple[AssignmentResult, ...]
    generation_success: bool = False
    failure: str | None = None
    generation: StageMeasurement | None = None


def _failed_task(circuit: Circuit, failure: str) -> TaskResult:
    return TaskResult(False, 0, 1 << circuit.input_count, None, (), failure=failure)


def _check_limit(limit: int) -> None:
    if type(limit) is not int or limit < 0:
        raise ValueError("work limits must be nonnegative integers")


def evaluate(
    programmer: FrozenProgrammer | bytes | None,
    circuit: Circuit,
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = DEFAULT_INFERENCE_LIMIT,
) -> TaskResult:
    _check_limit(generation_limit)
    _check_limit(inference_limit)
    if programmer is None:
        return _failed_task(circuit, "missing_artifact")
    try:
        frozen, work = validate_programmer(programmer)
    except (InvalidProgrammer, AttributeError):
        return _failed_task(circuit, "invalid_artifact")

    if work > generation_limit:
        result = _failed_task(circuit, "generation_budget")
        return replace(result, generation=StageMeasurement(0, generation_limit, 0))

    encoded = encode(circuit)
    started = perf_counter_ns()
    values = run(frozen, encoded)
    generation = StageMeasurement(work, generation_limit, perf_counter_ns() - started)
    return replace(
        score_specialist(values, circuit, inference_limit=inference_limit),
        generation=generation,
    )


def score_specialist(
    values: Vector,
    circuit: Circuit,
    *,
    inference_limit: int = DEFAULT_INFERENCE_LIMIT,
) -> TaskResult:
    _check_limit(inference_limit)
    try:
        weights = pack(values)
    except ValueError:
        return _failed_task(circuit, "invalid_weights")

    correct = 0
    first_mismatch = None
    assignments = []
    total = 1 << circuit.input_count
    failure = None
    for assignment in product((0, 1), repeat=circuit.input_count):
        observed = None
        if SPECIALIST_INFERENCE_WORK > inference_limit:
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            started = perf_counter_ns()
            try:
                observed = predict(weights, assignment)
            except ValueError:
                failure = "invalid_inference"
            inference = StageMeasurement(
                SPECIALIST_INFERENCE_WORK, inference_limit, perf_counter_ns() - started,
            )
        expected = oracle(circuit, assignment)
        assignments.append(AssignmentResult(assignment, expected, observed, inference))
        if observed == expected:
            correct += 1
        elif observed is not None and first_mismatch is None:
            first_mismatch = assignment
    return TaskResult(
        correct == total, correct, total, first_mismatch, tuple(assignments),
        generation_success=True, failure=failure,
    )
