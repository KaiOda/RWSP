"""Bounded resource planning with a fixed neural policy and a trusted simulator."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, permutations
from math import isfinite
from time import perf_counter_ns

from .benchmark import PLANNING, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import FrozenProgrammer, Matrix, SparseAffine, Vector, affine, relu

FAMILY_VERSION = "rwsp-resource-planning-v1"
JOBS = (0, 1, 2)
STOP = len(JOBS)
PRECEDENCE_PAIRS = tuple(permutations(JOBS, 2))
MAX_DURATION = 3
MAX_REWARD = 9
MAX_COST = 4
HORIZON = len(JOBS) + 1
LAYER_WIDTHS = (11, 31, 16, 16, 10, 7, 4)
WEIGHT_COUNT = sum((inputs + 1) * outputs for inputs, outputs in zip(LAYER_WIDTHS, LAYER_WIDTHS[1:]))
STEP_WORK = WEIGHT_COUNT + sum(LAYER_WIDTHS[1:])
INFERENCE_WORK = HORIZON * STEP_WORK
OBSERVATION_WIDTH, CONSTRAINT_WIDTH = LAYER_WIDTHS[:2]


def _bounded_tuple(values: object, count: int, lower: int, upper: int) -> bool:
    return type(values) is tuple and len(values) == count and all(
        type(value) is int and lower <= value <= upper for value in values
    )


@dataclass(frozen=True)
class PlanningGoal:
    costs: tuple[int, ...]
    deadlines: tuple[int, ...]
    resource_cap: int
    precedence: tuple[int, ...]

    def __post_init__(self):
        if not _bounded_tuple(self.costs, len(JOBS), 1, MAX_COST):
            raise ValueError("planning goal requires three bounded positive job costs")
        if not _bounded_tuple(self.deadlines, len(JOBS), 1, len(JOBS) * MAX_DURATION):
            raise ValueError("planning goal requires three bounded positive deadlines")
        if type(self.resource_cap) is not int or not 0 <= self.resource_cap <= len(JOBS) * MAX_COST:
            raise ValueError("planning goal has an invalid resource cap")
        if not _bounded_tuple(self.precedence, len(PRECEDENCE_PAIRS), 0, 1):
            raise ValueError("planning goal requires six binary precedence fields")

    def envelope(self) -> TaskEnvelope:
        return TaskEnvelope(PLANNING, (*self.costs, *self.deadlines, self.resource_cap, *self.precedence))

    @property
    def task_id(self) -> str:
        return "planning-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class Scenario:
    durations: tuple[int, ...]
    rewards: tuple[int, ...]

    def __post_init__(self):
        if not _bounded_tuple(self.durations, len(JOBS), 1, MAX_DURATION):
            raise ValueError("planning scenario requires three bounded positive durations")
        if not _bounded_tuple(self.rewards, len(JOBS), 1, MAX_REWARD):
            raise ValueError("planning scenario requires three bounded positive rewards")

    @property
    def instance_id(self) -> str:
        return "scenario-" + sha256(bytes(self.durations + self.rewards)).hexdigest()


def optimal_reward(goal: PlanningGoal, scenario: Scenario) -> int:
    """Certify the optimum by enumerating complete candidate schedules."""
    best = 0
    for size in range(1, len(JOBS) + 1):
        for order in permutations(JOBS, size):
            if sum(goal.costs[job] for job in order) > goal.resource_cap:
                continue
            position = {job: index for index, job in enumerate(order)}
            if any(
                required and after in position and position.get(before, len(JOBS)) >= position[after]
                for (before, after), required in zip(PRECEDENCE_PAIRS, goal.precedence, strict=True)
            ):
                continue
            if all(
                sum(scenario.durations[part] for part in order[:index + 1]) <= goal.deadlines[job]
                for index, job in enumerate(order)
            ):
                best = max(best, sum(scenario.rewards[job] for job in order))
    return best


def _pack(weights: Vector) -> tuple[Matrix, ...]:
    layers = []
    offset = 0
    for inputs, outputs in zip(LAYER_WIDTHS, LAYER_WIDTHS[1:]):
        width = inputs + 1
        end = offset + width * outputs
        layers.append(tuple(weights[start:start + width] for start in range(offset, end, width)))
        offset = end
    return tuple(layers)


def _predict(layers: tuple[Matrix, ...], observation: tuple[int, ...]) -> int:
    values = observation
    for index, layer in enumerate(layers):
        values = affine(layer, values)
        if not all(map(isfinite, values)):
            raise ValueError("non-finite planning specialist activation")
        if index < len(layers) - 1:
            values = relu(values)
    return max(range(len(values)), key=values.__getitem__)


@dataclass(frozen=True)
class PlanningInstanceResult:
    instance_id: str
    actions: tuple[int, ...]
    objective: int
    optimal_objective: int
    objective_gap: int
    terminated: bool
    inference: StageMeasurement
    failure: str | None = None


@dataclass(frozen=True)
class PlanningResult:
    exact_success: bool
    correct_instances: int
    total_instances: int
    instances: tuple[PlanningInstanceResult, ...] = ()
    generation_success: bool = False
    failure: str | None = None
    generation: StageMeasurement | None = None
    weights_sha256: str | None = None


def _rollout(
    layers: tuple[Matrix, ...], goal: PlanningGoal, scenario: Scenario, limit: int, horizon: int,
) -> PlanningInstanceResult:
    optimum = optimal_reward(goal, scenario)
    time = spent = objective = work = elapsed = 0
    done = set()
    actions = []
    terminated = False
    failure = "horizon"
    for _ in range(horizon):
        if work + STEP_WORK > limit:
            failure = "inference_budget"
            break

        observation = (time, spent, *(int(job in done) for job in JOBS), *scenario.durations, *scenario.rewards)
        started = perf_counter_ns()
        try:
            action = _predict(layers, observation)
        except ValueError:
            failure = "invalid_inference"
            break
        finally:
            work += STEP_WORK
            elapsed += perf_counter_ns() - started

        actions.append(action)
        if action == STOP:
            terminated = True
            failure = None if objective == optimum else "suboptimal"
            break
        completion = time + scenario.durations[action]
        cost = spent + goal.costs[action]
        if (
            action in done or completion > goal.deadlines[action] or cost > goal.resource_cap
            or any(
                required and after == action and before not in done
                for (before, after), required in zip(PRECEDENCE_PAIRS, goal.precedence, strict=True)
            )
        ):
            failure = "illegal_action"
            break
        time, spent = completion, cost
        done.add(action)
        objective += scenario.rewards[action]

    return PlanningInstanceResult(
        scenario.instance_id, tuple(actions), objective, optimum, optimum - objective, terminated,
        StageMeasurement(work, limit, elapsed), failure,
    )


def _check_rollout(scenarios: tuple[Scenario, ...], inference_limit: int, horizon: int) -> None:
    if not scenarios:
        raise ValueError("planning scoring requires fresh scenarios")
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    if type(horizon) is not int or not 1 <= horizon <= HORIZON:
        raise ValueError(f"planning horizon must be between 1 and {HORIZON}")


def score_planning(
    values: object,
    goal: PlanningGoal,
    scenarios: tuple[Scenario, ...],
    *,
    inference_limit: int = INFERENCE_WORK,
    horizon: int = HORIZON,
) -> PlanningResult:
    _check_rollout(scenarios, inference_limit, horizon)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return PlanningResult(False, 0, len(scenarios), failure="invalid_weights")
    layers = _pack(weights)
    results = tuple(_rollout(layers, goal, scenario, inference_limit, horizon) for scenario in scenarios)
    correct = sum(result.failure is None for result in results)
    return PlanningResult(
        correct == len(scenarios), correct, len(scenarios), results, generation_success=True,
        failure=next((result.failure for result in results if result.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def evaluate_planning(
    programmer: FrozenProgrammer | bytes | None,
    goal: PlanningGoal,
    scenarios: tuple[Scenario, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = INFERENCE_WORK,
    horizon: int = HORIZON,
    output_width: int | None = None,
) -> PlanningResult:
    _check_rollout(scenarios, inference_limit, horizon)
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return PlanningResult(False, 0, len(scenarios), failure=generated.failure, generation=generated.generation)
    result = score_planning(generated.weights, goal, scenarios, inference_limit=inference_limit, horizon=horizon)
    return replace(result, generation=generated.generation)


type SparseRow = tuple[int, ...]
type Subset = tuple[int, ...]


def _weight_rows(width: int, terms: dict[int, int], bias: SparseRow = (0,)) -> list[SparseRow]:
    rows = [(terms.get(column, 0),) for column in range(width)]
    rows.append(bias)
    return rows


def _constraint_rows() -> tuple[list[SparseRow], dict[tuple[Subset, int], int], dict[Subset, int]]:
    rows = []
    stride = OBSERVATION_WIDTH + 1
    subsets = tuple(subset for size in range(1, len(JOBS) + 1) for subset in combinations(JOBS, size))
    deadlines = {}
    for subset in subsets:
        for job in subset:
            deadlines[subset, job] = len(rows) // stride
            duration_terms = {0: 1, **{5 + part: 1 for part in subset}}
            rows.extend(_weight_rows(OBSERVATION_WIDTH, duration_terms, (0, 4 + job, -1)))
    resources = {}
    for subset in subsets:
        resources[subset] = len(rows) // stride
        cap = (0, *(term for job in subset for term in (1 + job, 1)), 7, -1)
        rows.extend(_weight_rows(OBSERVATION_WIDTH, {1: 1}, cap))
    for index, (before, _) in enumerate(PRECEDENCE_PAIRS):
        rows.extend(_weight_rows(OBSERVATION_WIDTH, {2 + before: -1}, (0, 8 + index, 1)))
    for column in (*range(2, 5), *range(8, 11)):
        rows.extend(_weight_rows(OBSERVATION_WIDTH, {column: 1}))
    return rows, deadlines, resources


def _candidate_rows(deadlines: dict[tuple[Subset, int], int], resources: dict[Subset, int]) -> list[SparseRow]:
    rows = []
    # A single violation outweighs the maximum possible reward.
    penalty = -(2 + len(JOBS) * MAX_REWARD)
    precedence_start = len(deadlines) + len(resources)
    completed_start = precedence_start + len(PRECEDENCE_PAIRS)
    reward_start = completed_start + len(JOBS)
    for first in JOBS:
        others = tuple(job for job in JOBS if job != first)
        for size in range(len(others) + 1):
            for suffix in permutations(others, size):
                order = (first, *suffix)
                terms = {resources[tuple(sorted(order))]: penalty}
                for index, job in enumerate(order):
                    prefix = order[:index]
                    terms[deadlines[tuple(sorted((*prefix, job))), job]] = penalty
                    terms[completed_start + job] = penalty
                    terms[reward_start + job] = 1
                    for edge, (before, after) in enumerate(PRECEDENCE_PAIRS):
                        if after == job and before not in prefix:
                            terms[precedence_start + edge] = penalty
                rows.extend(_weight_rows(CONSTRAINT_WIDTH, terms, (1,)))
    return rows + _weight_rows(CONSTRAINT_WIDTH, {}, (1,))


def _maximum_rows():
    # Keep each difference and its comparator in separate ReLU channels until the next layer.
    for width, group_width, group in (
        (16, 5, ({0: 1, 1: -1}, {1: 1}, {2: 1, 3: -1}, {3: 1}, {4: 1})),
        (16, 5, ({0: 1, 1: 1, 2: -1, 3: -1}, {2: 1, 3: 1}, {4: 1})),
        (10, 3, ({0: 1, 1: 1, 2: -1}, {2: 1})),
        (7, 2, ({0: 1, 1: 1},)),
    ):
        for job in JOBS:
            for terms in group:
                yield from _weight_rows(width, {job * group_width + index: value for index, value in terms.items()})
        yield from _weight_rows(width, {width - 1: 1})


def reference_programmer() -> FrozenProgrammer:
    """Emit an action-value network whose candidate scores mask infeasible schedules."""
    rows, deadlines, resources = _constraint_rows()
    rows.extend(_candidate_rows(deadlines, resources))
    rows.extend(_maximum_rows())
    return FrozenProgrammer((SparseAffine(tuple(rows)),))
