"""Color-constrained reachability specialists over directed labeled scenes."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from math import isfinite
from random import Random
from time import perf_counter_ns

from .benchmark import RELATIONAL, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import FrozenProgrammer, Matrix, SparseAffine, Vector, affine, relu
from .relational import RelationalInstanceResult, RelationalResult

FAMILY_VERSION = "rwsp-relational-selection-v5"
FAMILY_INSTRUCTIONS = """Relational v5 selects source entity IDs by reachability in a labeled directed scene.
B receives [1, T[0,0,0], T[0,0,1], T[0,1,0], T[0,1,1], T[1,0,0], T[1,0,1],
T[1,1,0], T[1,1,1], p[0], p[1], f[0], f[1], source_color, positive_color,
forbidden_color, 2, then eight zeros]. All fields except the family and version
markers are binary and p has at least one enabled state. T[label,q,r] lets a
walk in automaton state q traverse that label and enter state r. Start at
state 0. Walks may repeat vertices and edges.
Select a source with source_color if there is a walk to a distinct vertex of
positive_color in a state enabled by p, and no walk to a distinct vertex of
forbidden_color in a state enabled by f. Walks of length 1 through 5 suffice.

C sees 3 binary entity colors in ID order and 12 edge bits E indexed by
(source,target,label) in lexicographic order for distinct source and target
in {0,1,2} and label in {0,1}. For each candidate source, run the same weights
with one-hot s for that source. Initialize h=(s[0],s[1],s[2],0,0,0); perform
5 ticks of h = h + Affine_6(ReLU(Affine_48(concat(h,E)))). Then select the
source if Affine_1(ReLU(Affine_15(concat(h,colors,s)))) >= 0.5.
The first 1417 B outputs are the trainable rows of Affine_48, Affine_6,
Affine_15, and Affine_1 in that order. Each affine takes its stated input
order and stores each output row's coefficients followed by its bias. The
four matrix shapes, including biases, are (48,19), (6,49), (15,13), (1,16).
There are 19581 fixed inference work units per scene, including all three
sources. The evaluator supplies no task-specific computation to C beyond
the weights emitted by B."""

ENTITIES = range(3)
STATES = range(2)
MAX_WALK_LENGTH = len(ENTITIES) * len(STATES) - 1
LINKS = tuple((u, v, label) for u, v, label in product(ENTITIES, ENTITIES, range(2)) if u != v)
_LAYOUT = ((48, 19), (6, 49), (15, 13), (1, 16))
WEIGHT_COUNT = sum(rows * width for rows, width in _LAYOUT)
INFERENCE_WORK = len(ENTITIES) * (
    MAX_WALK_LENGTH * (48 * 19 + 6 * 49 + 48 + 6) + 15 * 13 + 16 + 15 + 1
)


def _bits(values, count: int) -> bool:
    return type(values) is tuple and len(values) == count and all(
        type(bit) is int and bit in (0, 1) for bit in values
    )


@dataclass(frozen=True)
class DenseRelationalGoal:
    transitions: tuple[int, ...]
    positive_states: tuple[int, int]
    forbidden_states: tuple[int, int]
    source_color: int
    positive_color: int
    forbidden_color: int

    def __post_init__(self):
        if not (
            _bits(self.transitions, 8)
            and _bits(self.positive_states, 2) and any(self.positive_states)
            and _bits(self.forbidden_states, 2)
            and _bits((self.source_color, self.positive_color, self.forbidden_color), 3)
        ):
            raise ValueError("relational reachability goal requires binary transitions, masks and colors")

    def envelope(self) -> TaskEnvelope:
        return TaskEnvelope(RELATIONAL, (
            *self.transitions, *self.positive_states, *self.forbidden_states,
            self.source_color, self.positive_color, self.forbidden_color, 2,
        ))

    @property
    def task_id(self) -> str:
        return "relational-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class Scene:
    colors: tuple[int, int, int]
    links: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if not _bits(self.colors, len(ENTITIES)):
            raise ValueError("relational scene requires three binary entity colors")
        if (
            type(self.links) is not tuple or len(self.links) > len(LINKS)
            or any(
                type(link) is not tuple or len(link) != 3
                or any(type(field) is not int for field in link)
                or link not in LINKS for link in self.links
            )
            or len(set(self.links)) != len(self.links)
        ):
            raise ValueError("scene links must be distinct labeled directed pairs of different entities")

    @property
    def instance_id(self) -> str:
        return "scene-" + sha256(bytes(observation(self))).hexdigest()


def observation(scene: Scene) -> tuple[int, ...]:
    return scene.colors + tuple(int(link in scene.links) for link in LINKS)


def expected(goal: DenseRelationalGoal, scene: Scene) -> tuple[int, ...]:
    """Score by closure of the directed product graph of vertices and states."""
    outgoing = {(node, state): set() for node, state in product(ENTITIES, STATES)}
    for origin, target, label in scene.links:
        for state, next_state in product(STATES, repeat=2):
            if goal.transitions[4 * label + 2 * state + next_state]:
                outgoing[origin, state].add((target, next_state))

    selected = []
    for source, color in enumerate(scene.colors):
        if color != goal.source_color:
            continue
        matching = set()
        pending = [(source, 0)]
        seen = set(pending)
        while pending:
            node, state = pending.pop()
            if node != source:
                matching.add((scene.colors[node], state))
            unseen = outgoing[node, state] - seen
            seen.update(unseen)
            pending.extend(unseen)
        if (
            any((goal.positive_color, state) in matching for state in STATES if goal.positive_states[state])
            and not any(
                (goal.forbidden_color, state) in matching for state in STATES if goal.forbidden_states[state]
            )
        ):
            selected.append(source)
    return tuple(selected)


def _matrices(weights: Vector) -> tuple[Matrix, ...]:
    matrices = []
    start = 0
    for count, width in _LAYOUT:
        end = start + count * width
        matrices.append(tuple(weights[offset:offset + width] for offset in range(start, end, width)))
        start = end
    return tuple(matrices)


def _finite(values: Vector) -> Vector:
    if not all(map(isfinite, values)):
        raise ValueError("non-finite specialist activation")
    return values


def _predict(matrices: tuple[Matrix, ...], fields: tuple[int, ...]) -> tuple[int, ...]:
    input_rows, update_rows, readout_rows, output_rows = matrices
    colors, edges = fields[:len(ENTITIES)], fields[len(ENTITIES):]
    selected = []
    for source in ENTITIES:
        one_hot = tuple(int(entity == source) for entity in ENTITIES)
        hidden = (*one_hot, 0, 0, 0)
        for _ in range(MAX_WALK_LENGTH):
            gates = relu(_finite(affine(input_rows, hidden + edges)))
            update = _finite(affine(update_rows, gates))
            hidden = _finite(tuple(old + delta for old, delta in zip(hidden, update, strict=True)))
        features = relu(_finite(affine(readout_rows, hidden + colors + one_hot)))
        if _finite(affine(output_rows, features))[0] >= 0.5:
            selected.append(source)
    return tuple(selected)


def score_relational(
    values: object,
    goal: DenseRelationalGoal,
    scenes: tuple[Scene, ...],
    *,
    inference_limit: int | None = None,
) -> RelationalResult:
    if not scenes:
        raise ValueError("relational scoring requires fresh scenes")
    if inference_limit is None:
        inference_limit = INFERENCE_WORK
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return RelationalResult(False, 0, len(scenes), failure="invalid_weights")

    matrices = _matrices(weights)
    results = []
    for scene in scenes:
        observed = None
        failure = None
        if INFERENCE_WORK > inference_limit:
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            fields = observation(scene)
            started = perf_counter_ns()
            try:
                observed = _predict(matrices, fields)
            except ValueError:
                failure = "invalid_inference"
            inference = StageMeasurement(INFERENCE_WORK, inference_limit, perf_counter_ns() - started)
        results.append(RelationalInstanceResult(
            scene.instance_id, expected(goal, scene), observed, inference, failure,
        ))
    correct = sum(row.observed == row.expected for row in results)
    return RelationalResult(
        correct == len(scenes), correct, len(scenes), tuple(results), generation_success=True,
        failure=next((row.failure for row in results if row.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def evaluate_relational(
    programmer: FrozenProgrammer | bytes | None,
    goal: DenseRelationalGoal,
    scenes: tuple[Scene, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int | None = None,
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


def reference_rows() -> Matrix:
    """Generate a walk-counting specialist and a color- and state-sensitive readout."""
    # The residual count sum grows by at most a factor of nine per tick.
    gate = 9**MAX_WALK_LENGTH + 1
    blocking = 6 * (gate - 1) + 1
    rows = []
    gate_targets = []
    for index, (u, v, label) in enumerate(LINKS):
        for q, r in product(STATES, repeat=2):
            coefficients = [(0,)] * 19
            coefficients[3 * q + u] = (1,)
            coefficients[6 + index] = (gate,)
            coefficients[-1] = (-2 * gate, 1 + 4 * label + 2 * q + r, gate)
            rows.extend(coefficients)
            gate_targets.append((r, v))

    for state, vertex in product(STATES, ENTITIES):
        rows.extend((int(target == (state, vertex)),) for target in gate_targets)
        rows.append((0,))

    for mask, color in ((9, 14), (11, 15)):
        for state, vertex in product(STATES, ENTITIES):
            coefficients = [(0,)] * 13
            coefficients[3 * state + vertex] = (1,)
            coefficients[6 + vertex] = (-gate, color, 2 * gate)
            coefficients[9 + vertex] = (-gate,)
            coefficients[-1] = (-gate, mask + state, gate, color, -gate)
            rows.extend(coefficients)

    for vertex in ENTITIES:
        coefficients = [(0,)] * 13
        coefficients[6 + vertex] = (1, 13, -2)
        coefficients[9 + vertex] = (1,)
        coefficients[-1] = (-1, 13, 1)
        rows.extend(coefficients)

    rows.extend(((1,),) * 6 + ((-blocking,),) * 9 + ((0,),))
    return tuple(rows)


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))



def _walk_selection(goal: DenseRelationalGoal, scene: Scene, length: int) -> tuple[int, ...]:
    """Enumerate typed walks by length, keeping alternative state histories."""
    selected = []
    for source, source_color in enumerate(scene.colors):
        if source_color != goal.source_color:
            continue
        walks = [(source, 0)]
        positive = forbidden = False
        for _ in range(length):
            walks = [
                (target, next_state)
                for node, state in walks
                for origin, target, label in scene.links
                if origin == node
                for next_state, enabled in enumerate(
                    goal.transitions[4 * label + 2 * state:4 * label + 2 * state + 2]
                )
                if enabled
            ]
            for target, state in walks:
                if target != source:
                    color = scene.colors[target]
                    positive |= color == goal.positive_color and bool(goal.positive_states[state])
                    forbidden |= color == goal.forbidden_color and bool(goal.forbidden_states[state])
            if forbidden or not walks:
                break
        if positive and not forbidden:
            selected.append(source)
    return tuple(selected)


def verify_selection(goal: DenseRelationalGoal, scene: Scene) -> tuple[int, ...]:
    """Independently certify the selected set by enumerating walks through length five."""
    return _walk_selection(goal, scene, MAX_WALK_LENGTH)


def shortcut_selection(goal: DenseRelationalGoal, scene: Scene) -> tuple[int, ...]:
    """Apply both clauses with walks truncated one step before the exact bound."""
    return _walk_selection(goal, scene, MAX_WALK_LENGTH - 1)



def development_tasks() -> tuple[tuple[str, DenseRelationalGoal, tuple[Scene, ...]], ...]:
    """Expose a one-edge predicate and a same-label chain with an exception."""
    direct = DenseRelationalGoal((0, 1, 0, 0, 0, 0, 0, 0), (0, 1), (0, 0), 0, 1, 0)
    chain = DenseRelationalGoal((0, 1, 0, 1, 0, 0, 0, 0), (0, 1), (0, 1), 0, 1, 0)
    return (
        ("direct", direct, (Scene((0, 1, 1), ((0, 1, 0),)), Scene((0, 1, 1), ((0, 1, 1),)))),
        ("chain_exception", chain, (
            Scene((0, 1, 1), ((0, 1, 0), (1, 2, 0))),
            Scene((0, 0, 1), ((0, 1, 0), (1, 2, 0))),
        )),
    )


# Each table is paired with cycle labels for the shared and state-0 witnesses,
# then the fork label that distinguishes the two exception predicates.
_HOLDOUT_COMPOSITIONS = (
    ((1, 1, 0, 1, 0, 1, 1, 0), (1, 1, 1), (0, 1, 0), 1),
    ((0, 1, 1, 0, 1, 0, 0, 1), (0, 0, 0), (1, 0, 1), 0),
    ((0, 1, 1, 1, 1, 0, 0, 1), (1, 1, 0), (0, 0, 1), 0),
)
CONDITIONING_TIERS = ("path", "competing_exception")


def draw_round(seed: int) -> tuple[tuple[str, DenseRelationalGoal, tuple[Scene, ...]], ...]:
    """Draw three goals and eight fresh scenes per goal from a private round seed."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("relational round seed must be a 128-bit unsigned integer")
    random = Random(seed)
    transitions, shared_labels, state_zero_labels, fork_label = random.choice(_HOLDOUT_COMPOSITIONS)
    label_flip, source_color = random.randrange(2), random.randrange(2)
    if label_flip:
        transitions = transitions[4:] + transitions[:4]
    target_color = 1 - source_color
    tiers = ("path", "state_exception", "competing_exception")
    goals = tuple(
        DenseRelationalGoal(transitions, (0, 1), mask, source_color, target_color, source_color)
        for mask in ((0, 0), (1, 0), (0, 1))
    )

    def witness(links: tuple[tuple[int, int, int], ...]) -> Scene:
        a, b, c = random.sample(ENTITIES, len(ENTITIES))
        vertices = (a, b, c)
        colors = tuple(target_color if i == c else source_color for i in ENTITIES)
        return Scene(colors, tuple(sorted((vertices[u], vertices[v], label ^ label_flip) for u, v, label in links)))

    def cycle(labels: tuple[int, ...]) -> Scene:
        return witness(tuple((u, (u + 1) % len(ENTITIES), label) for u, label in enumerate(labels)))

    shared = cycle(shared_labels)
    state_zero = cycle(state_zero_labels)
    state_one = cycle((0, 1, 1))
    fork = witness(((0, 1, fork_label), (0, 2, fork_label)))
    taken = {scene.instance_id for scene in (shared, state_zero, state_one, fork)}
    taken.update(scene.instance_id for _, _, scenes in development_tasks() for scene in scenes)

    tasks = []
    witnesses = ((shared,), (state_zero, fork), (shared, state_one))
    for tier, goal, required in zip(tiers, goals, witnesses, strict=True):
        scenes = list(required)
        nonempty = sum(bool(expected(goal, scene)) for scene in required)
        counts = [len(required) - nonempty, nonempty]
        for _ in range(1024):
            if len(scenes) == 8:
                break
            colors = random.randrange(1, 2**len(ENTITIES) - 1)
            scene = Scene(
                tuple((colors >> index) & 1 for index in ENTITIES),
                tuple(sorted(random.sample(LINKS, random.randrange(2, 10)))),
            )
            instance_id = scene.instance_id
            if instance_id in taken:
                continue
            result = bool(expected(goal, scene))
            if counts[result] < 4:
                counts[result] += 1
                taken.add(instance_id)
                scenes.append(scene)
        if len(scenes) != 8:
            raise ValueError("could not draw a balanced relational scene batch")
        tasks.append((tier, goal, tuple(scenes)))
    return tuple(tasks)
