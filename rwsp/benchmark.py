"""The versioned task envelope and frozen weight generation boundary."""

from dataclasses import dataclass
from time import perf_counter_ns

from .circuit import ENCODED_SIZE
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import (
    MAX_LAYER_WIDTH, FrozenProgrammer, InvalidProgrammer, Vector, is_finite_number,
    run, validate_programmer,
)

ENVELOPE_VERSION = "rwsp-task-envelope-v1"
RELATIONAL = 1
GRAPH = 2
PLANNING = 3


@dataclass(frozen=True)
class TaskEnvelope:
    family: int
    goal: tuple[int, ...]

    def __post_init__(self):
        if type(self.family) is not int or self.family not in (RELATIONAL, GRAPH, PLANNING):
            raise ValueError("unknown task family")
        if (
            type(self.goal) is not tuple or not 1 <= len(self.goal) < ENCODED_SIZE
            or any(type(value) is not int or not is_finite_number(value) for value in self.goal)
        ):
            raise ValueError("goal must contain one to 24 integer fields")

    def encoded(self) -> tuple[int, ...]:
        fields = (self.family, *self.goal)
        return fields + (0,) * (ENCODED_SIZE - len(fields))


@dataclass(frozen=True)
class WeightGeneration:
    weights: Vector | None = None
    failure: str | None = None
    generation: StageMeasurement | None = None


def validate_weights(values: object, weight_count: int) -> Vector:
    if (
        type(values) not in (tuple, list) or len(values) != weight_count
        or not all(map(is_finite_number, values))
    ):
        raise ValueError(f"specialist requires {weight_count} finite weights")
    return tuple(map(float, values))


def generate_weights(
    programmer: FrozenProgrammer | bytes | None,
    envelope: TaskEnvelope,
    weight_count: int,
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    output_width: int | None = None,
) -> WeightGeneration:
    """Run B afresh and copy the specialist's prefix from the declared output layout."""
    width = weight_count if output_width is None else output_width
    if type(weight_count) is not int or type(width) is not int or not 1 <= weight_count <= width <= MAX_LAYER_WIDTH:
        raise ValueError("invalid specialist weight layout")
    if type(generation_limit) is not int or generation_limit < 0:
        raise ValueError("generation limit must be a nonnegative integer")
    if programmer is None:
        return WeightGeneration(failure="missing_artifact")
    started = perf_counter_ns()
    try:
        frozen, work = validate_programmer(programmer)
    except InvalidProgrammer:
        return WeightGeneration(failure="invalid_artifact")
    if work > generation_limit:
        return WeightGeneration(
            failure="generation_budget", generation=StageMeasurement(0, generation_limit, perf_counter_ns() - started),
        )

    values = run(frozen, envelope.encoded())
    generation = StageMeasurement(work, generation_limit, perf_counter_ns() - started)
    try:
        weights = validate_weights(values, width)
    except ValueError:
        return WeightGeneration(failure="invalid_weights", generation=generation)
    return WeightGeneration(weights[:weight_count], generation=generation)


if __name__ == "__main__":
    from .relational_demo import main

    raise SystemExit(main())
