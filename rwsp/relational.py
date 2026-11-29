"""A bounded relational selection goal, specialist, and independent evaluator."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from time import perf_counter_ns

from .benchmark import RELATIONAL, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import FrozenProgrammer, SparseAffine, Vector, dot, relu

FAMILY_VERSION = "rwsp-relational-selection-v1"
ENTITY_COUNT = 4
LINKS = tuple((i, j) for i in range(ENTITY_COUNT) for j in range(ENTITY_COUNT) if i != j)
HIDDEN_WEIGHT_COUNT = 4 * len(LINKS)
WEIGHT_COUNT = HIDDEN_WEIGHT_COUNT + ENTITY_COUNT**2
INFERENCE_WORK = WEIGHT_COUNT + len(LINKS) + ENTITY_COUNT


@dataclass(frozen=True)
class RelationalGoal:
    source_color: int
    target_color: int

    def __post_init__(self):
        if any(type(color) is not int or color not in (0, 1) for color in (self.source_color, self.target_color)):
            raise ValueError("relational goal colors must be 0 or 1")

    def envelope(self) -> TaskEnvelope:
        return TaskEnvelope(RELATIONAL, (self.source_color, self.target_color))

    @property
    def task_id(self) -> str:
        return "relational-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class Scene:
    colors: tuple[int, ...]
    links: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if (
            type(self.colors) is not tuple or len(self.colors) != ENTITY_COUNT
            or any(type(color) is not int or color not in (0, 1) for color in self.colors)
        ):
            raise ValueError("scene must contain four binary entity colors")
        if (
            type(self.links) is not tuple or len(self.links) > len(LINKS)
            or any(
                type(link) is not tuple or len(link) != 2 or any(type(i) is not int for i in link)
                or link not in LINKS for link in self.links
            )
            or len(set(self.links)) != len(self.links)
        ):
            raise ValueError("scene links must be distinct directed pairs of different entities")

    @property
    def instance_id(self) -> str:
        return "scene-" + sha256(bytes(relational_observation(self))).hexdigest()


def relational_observation(scene: Scene) -> tuple[int, ...]:
    return scene.colors + tuple(int(link in scene.links) for link in LINKS)


def relational_expected(goal: RelationalGoal, scene: Scene) -> tuple[int, ...]:
    """Interpret the goal directly over the attributed entities and observed links."""
    return tuple(sorted({
        source for source, target in scene.links
        if scene.colors[source] == goal.source_color and scene.colors[target] == goal.target_color
    }))


def relational_matches(values: object, goal: RelationalGoal, scene: Scene) -> bool:
    return _matches(values, relational_expected(goal, scene))


def _matches(values: object, expected: tuple[int, ...]) -> bool:
    if type(values) not in (tuple, list) or any(type(value) is not int for value in values):
        return False
    return set(values) == set(expected)


def _predict(weights: Vector, observation: tuple[int, ...]) -> tuple[int, ...]:
    activations = []
    for index, (source, target) in enumerate(LINKS):
        start = 4 * index
        fields = (observation[source], observation[target], observation[ENTITY_COUNT + index])
        activations.append(dot(weights[start:start + 3], fields) + weights[start + 3])
    if not all(map(isfinite, activations)):
        raise ValueError("non-finite specialist activation")
    hidden = relu(tuple(activations))
    selected = []
    for entity in range(ENTITY_COUNT):
        start = HIDDEN_WEIGHT_COUNT + ENTITY_COUNT * entity
        first = entity * (ENTITY_COUNT - 1)
        fields = hidden[first:first + ENTITY_COUNT - 1]
        value = dot(weights[start:start + ENTITY_COUNT - 1], fields) + weights[start + ENTITY_COUNT - 1]
        if not isfinite(value):
            raise ValueError("non-finite specialist output")
        if value >= 0.5:
            selected.append(entity)
    return tuple(selected)


@dataclass(frozen=True)
class RelationalInstanceResult:
    instance_id: str
    expected: tuple[int, ...]
    observed: tuple[int, ...] | None
    inference: StageMeasurement
    failure: str | None = None


@dataclass(frozen=True)
class RelationalResult:
    exact_success: bool
    correct_instances: int
    total_instances: int
    instances: tuple[RelationalInstanceResult, ...] = ()
    generation_success: bool = False
    failure: str | None = None
    generation: StageMeasurement | None = None
    weights_sha256: str | None = None


def score_relational(
    values: object,
    goal: RelationalGoal,
    scenes: tuple[Scene, ...],
    *,
    inference_limit: int = INFERENCE_WORK,
) -> RelationalResult:
    if not scenes:
        raise ValueError("relational scoring requires fresh scenes")
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return RelationalResult(False, 0, len(scenes), failure="invalid_weights")

    results = []
    for scene in scenes:
        observed = None
        failure = None
        if INFERENCE_WORK > inference_limit:
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            observation = relational_observation(scene)
            started = perf_counter_ns()
            try:
                observed = _predict(weights, observation)
            except ValueError:
                failure = "invalid_inference"
            inference = StageMeasurement(INFERENCE_WORK, inference_limit, perf_counter_ns() - started)
        results.append(RelationalInstanceResult(
            scene.instance_id, relational_expected(goal, scene), observed, inference, failure,
        ))
    correct = sum(_matches(row.observed, row.expected) for row in results)
    return RelationalResult(
        correct == len(scenes), correct, len(scenes), tuple(results), generation_success=True,
        failure=next((row.failure for row in results if row.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def evaluate_relational(
    programmer: FrozenProgrammer | bytes | None,
    goal: RelationalGoal,
    scenes: tuple[Scene, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = INFERENCE_WORK,
    output_width: int | None = None,
) -> RelationalResult:
    if not scenes:
        raise ValueError("relational scoring requires fresh scenes")
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return RelationalResult(False, 0, len(scenes), failure=generated.failure, generation=generated.generation)
    result = score_relational(generated.weights, goal, scenes, inference_limit=inference_limit)
    return replace(result, generation=generated.generation)


def reference_programmer() -> FrozenProgrammer:
    """Generate pairwise conjunctions and an existential readout from goal fields 1 and 2."""
    # For binary x and goal g, equality is (1 - g) + (2g - 1)x.
    pair = ((-1, 1, 2), (-1, 2, 2), (1,), (0, 1, -1, 2, -1))
    readout = ((1,),) * (ENTITY_COUNT - 1) + ((0,),)
    return FrozenProgrammer((SparseAffine(pair * len(LINKS) + readout * ENTITY_COUNT),))
