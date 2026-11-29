"""Weighted graph labeling with exact optimization and a fixed recurrent specialist."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
from math import isfinite
from random import Random
from time import perf_counter_ns

from .benchmark import GRAPH, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .graph import Assignment, GraphInstanceResult, GraphResult
from .neural import FrozenProgrammer, Matrix, SparseAffine, Vector, relu


FAMILY_VERSION = "rwsp-weighted-graph-labeling-v6"
NODE_COUNT = 6
NODES = range(NODE_COUNT)
LABELS = range(3)
TYPES = range(2)
EDGES = tuple(combinations(NODES, 2))
LABEL_PAIRS = tuple(combinations_with_replacement(LABELS, 2))
_EDGE_INDEX = {edge: index for index, edge in enumerate(EDGES)}
_PAIR_INDEX = {pair: index for index, pair in enumerate(LABEL_PAIRS)}
_ASSIGNMENTS = tuple(product(LABELS, repeat=NODE_COUNT))
_TICKS = 768
_LAYOUT = (
    (9, 5), (3, 10), (18, 7), (1, 19), (6, 6), (3, 7), (2, 4),
    (18, 15), (12, 19), (4, 7), (2, 5), (3, 6),
)
WEIGHT_COUNT = sum(rows * width for rows, width in _LAYOUT)
_POOL_ADDITIONS = 3 * (NODE_COUNT - 1) + len(EDGES) - 1
INFERENCE_WORK = _TICKS * (
    NODE_COUNT * (9 * 5 + 3 * 10 + 9)
    + len(EDGES) * (18 * 7 + 19 + 18)
    + _POOL_ADDITIONS + (6 * 6 + 3 * 7 + 2 * 4 + 6 + 3)
    + (18 * 15 + 12 * 19 + 18 + 12) + NODE_COUNT * (4 * 7 + 2 * 5 + 4)
) + NODE_COUNT * (3 * 6 + 2)

DIRECT_CRITERIA = """Assign each of the six vertices a label in {0,1,2} permitted for its vertex type.
Apply the compatibility table of each active edge type to the unordered endpoint labels.
Both tables apply when both edge bits are 1. Enforce the inclusive quota for the number
of label-2 vertices. Maximize the sum of reward times vertex-type multiplier over
vertices assigned label 2. Return six labels in vertex ID order. All legal maximizers pass."""
DIRECT_OBSERVATION = """The 42 observation scalars are six binary vertex types in ID order, six integer
vertex rewards in ID order (1 through 4), then two binary edge indicators per
unordered pair of distinct vertices in lexicographic pair order. Edge type 0 comes
first inside each pair. Vertex IDs are 0 through 5."""
FAMILY_INSTRUCTIONS = f"""The 25-scalar task envelope is family ID {GRAPH}, six vertex-label permission bits
(type, then label order), 12 edge permission bits (edge type, then unordered label
pair order 00,01,02,11,12,22), inclusive label-2 quota minimum and maximum,
two reward multipliers (type order, each 1 through 3), version marker 4, and one zero.
Permission bit 1 allows the label or pair.

{DIRECT_CRITERIA}

{DIRECT_OBSERVATION}

C starts with two-scalar x_i and two-scalar y_i per vertex, and global scalar m,
all zero. For each of {_TICKS} ticks, it runs these dense affine blocks, applying ReLU
after each hidden affine and keeping each block's last affine output linear:
V (4 -> 9 -> 3) is shared across vertices on concat(x_i, vertex type, reward).
E (6 -> 18 -> 1) is shared across vertex pairs i<j on concat(x_i,x_j,edge bit 0,edge bit 1).
G (5 -> 6 -> 3 -> 2) takes concat(m, elementwise sum of V over vertices, sum of E
over pairs). G's first output replaces m.
F (14 -> 18 -> 12) takes concat(all old x_i in ID order, G); add its 12 outputs
to the flattened old x_i in ID order.
U (6 -> 4 -> 2) is shared across vertices on concat(old x_i, old y_i, G);
its output replaces y_i.
After the last tick, shared affine R (5 -> 3) takes concat(x_i,y_i,m) to emit
one logit per label. Per vertex, select the highest logit, breaking ties by lowest ID.

B emits {WEIGHT_COUNT} values for the affine blocks V,E,G,F,U,R in that order.
Each block's affine layers are in execution order. Each row is the input
coefficients in the stated order followed by its bias, with rows in output order.
The matrix shapes including biases are {_LAYOUT}. Nonfinite activations fail
inference. Each graph costs {INFERENCE_WORK} fixed inference work units."""


def _integer_tuple(values: object, size: int, minimum: int, maximum: int) -> bool:
    return (
        type(values) is tuple and len(values) == size
        and all(type(value) is int and minimum <= value <= maximum for value in values)
    )


@dataclass(frozen=True)
class WeightedGraphGoal:
    allowed_labels: tuple[tuple[int, ...], tuple[int, ...]]
    edge_compatibility: tuple[tuple[int, ...], tuple[int, ...]]
    label_two_quota: tuple[int, int]
    reward_multipliers: tuple[int, int]

    def __post_init__(self):
        if (
            type(self.allowed_labels) is not tuple or len(self.allowed_labels) != len(TYPES)
            or any(not _integer_tuple(row, len(LABELS), 0, 1) or not any(row) for row in self.allowed_labels)
        ):
            raise ValueError("each vertex type requires a nonempty three-label permission mask")
        if (
            type(self.edge_compatibility) is not tuple or len(self.edge_compatibility) != len(TYPES)
            or any(not _integer_tuple(row, len(LABEL_PAIRS), 0, 1) for row in self.edge_compatibility)
        ):
            raise ValueError("each edge type requires six symmetric label-pair permissions")
        if (
            not _integer_tuple(self.label_two_quota, 2, 0, NODE_COUNT)
            or self.label_two_quota[0] > self.label_two_quota[1]
        ):
            raise ValueError("label-2 quota requires inclusive, ordered bounds from zero to six")
        if not _integer_tuple(self.reward_multipliers, len(TYPES), 1, 3):
            raise ValueError("reward multipliers must be integers from one through three")

    def envelope(self) -> TaskEnvelope:
        return TaskEnvelope(GRAPH, (
            *self.allowed_labels[0], *self.allowed_labels[1], *self.edge_compatibility[0],
            *self.edge_compatibility[1], *self.label_two_quota, *self.reward_multipliers, 4,
        ))

    @property
    def task_id(self) -> str:
        return "graph-weighted-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class WeightedGraph:
    attributes: tuple[int, ...]
    rewards: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not _integer_tuple(self.attributes, NODE_COUNT, 0, 1):
            raise ValueError("graph requires six binary vertex types")
        if not _integer_tuple(self.rewards, NODE_COUNT, 1, 4):
            raise ValueError("graph requires six vertex rewards from one through four")
        if (
            type(self.edges) is not tuple or len(self.edges) != len(EDGES)
            or any(not _integer_tuple(edge, len(TYPES), 0, 1) for edge in self.edges)
        ):
            raise ValueError("graph requires two edge indicators for each vertex pair")

    @property
    def instance_id(self) -> str:
        return "graph-weighted-instance-" + sha256(bytes(graph_observation(self))).hexdigest()


def graph_observation(graph: WeightedGraph) -> tuple[int, ...]:
    return graph.attributes + graph.rewards + tuple(bit for edge in graph.edges for bit in edge)


@dataclass(frozen=True)
class WeightedGraphInstanceResult(GraphInstanceResult):
    objective_gap: int | None = None


def _objective(values: Assignment, goal: WeightedGraphGoal, graph: WeightedGraph) -> int:
    return sum(reward * goal.reward_multipliers[attr] for label, attr, reward
               in zip(values, graph.attributes, graph.rewards, strict=True) if label == 2)


def _direct_permissions(goal: WeightedGraphGoal, graph: WeightedGraph):
    tables = tuple(frozenset(pair for pair, allowed in zip(LABEL_PAIRS, table, strict=True) if allowed)
                   for table in goal.edge_compatibility)
    return tuple((u, v, allowed) for (u, v), indicators in zip(EDGES, graph.edges, strict=True)
                 for active, allowed in zip(indicators, tables, strict=True) if active)


def _assignment_failure(values: object, goal: WeightedGraphGoal, graph: WeightedGraph, constraints) -> str | None:
    if type(values) not in (list, tuple) or not _integer_tuple(tuple(values), NODE_COUNT, 0, 2):
        return "invalid_assignment"
    if not goal.label_two_quota[0] <= values.count(2) <= goal.label_two_quota[1]:
        return "quota_constraint"
    if any(not goal.allowed_labels[attr][label] for attr, label in zip(graph.attributes, values, strict=True)):
        return "node_constraint"
    if any(tuple(sorted((values[u], values[v]))) not in allowed for u, v, allowed in constraints):
        return "edge_constraint"
    return None


def verify_assignments(goal: WeightedGraphGoal, graph: WeightedGraph) -> tuple[Assignment, ...]:
    """Verify the optimum set by checking constraints on every complete assignment."""
    constraints = _direct_permissions(goal, graph)
    graded = tuple((_objective(values, goal, graph), values) for values in _ASSIGNMENTS
                   if _assignment_failure(values, goal, graph, constraints) is None)
    optimum = max((score for score, _ in graded), default=-1)
    return tuple(values for score, values in graded if score == optimum)


def _can_assign(goal: WeightedGraphGoal, graph: WeightedGraph, node: int, label: int, placed: dict[int, int]) -> bool:
    for peer, peer_label in placed.items():
        pair = _PAIR_INDEX[min(label, peer_label), max(label, peer_label)]
        edge = graph.edges[_EDGE_INDEX[min(node, peer), max(node, peer)]]
        if any(active and not goal.edge_compatibility[channel][pair] for channel, active in enumerate(edge)):
            return False
    return True


def accepted_assignments(goal: WeightedGraphGoal, graph: WeightedGraph) -> tuple[Assignment, ...]:
    """Certify all optimal assignments by branch and bound over partial labelings."""
    domains = tuple(tuple(label for label in LABELS if goal.allowed_labels[attr][label])
                    for attr in graph.attributes)
    rewards = tuple(reward * goal.reward_multipliers[attr]
                    for attr, reward in zip(graph.attributes, graph.rewards, strict=True))
    order = sorted(NODES, key=lambda node: (len(domains[node]), -rewards[node], node))
    remaining_rewards = [0] * (NODE_COUNT + 1)
    for depth in reversed(NODES):
        node = order[depth]
        remaining_rewards[depth] = remaining_rewards[depth + 1] + (rewards[node] if 2 in domains[node] else 0)
    minimum, maximum = goal.label_two_quota
    placed = {}
    winners = []
    best = -1

    def extend(depth: int, twos: int, score: int):
        nonlocal best
        if twos > maximum or twos + NODE_COUNT - depth < minimum or score + remaining_rewards[depth] < best:
            return
        if depth == NODE_COUNT:
            if score > best:
                best = score
                winners.clear()
            winners.append(tuple(placed[node] for node in NODES))
            return
        node = order[depth]
        for label in domains[node]:
            if _can_assign(goal, graph, node, label, placed):
                placed[node] = label
                extend(depth + 1, twos + (label == 2), score + (rewards[node] if label == 2 else 0))
                del placed[node]

    extend(0, 0, 0)
    return tuple(sorted(winners))


def solve_graph(goal: WeightedGraphGoal, graph: WeightedGraph) -> Assignment | None:
    """Return the first canonical optimum, if a legal labeling exists."""
    return next(iter(accepted_assignments(goal, graph)), None)


def graph_matches(values: object, goal: WeightedGraphGoal, graph: WeightedGraph) -> bool:
    """Accept every legal labeling that attains the optimum."""
    return (
        _assignment_failure(values, goal, graph, _direct_permissions(goal, graph)) is None
        and tuple(values) in accepted_assignments(goal, graph)
    )


def _reference_values(fields: tuple[int, ...]) -> tuple[int, ...]:
    def row(width, bias=0, *terms):
        coefficients = [0] * width
        for index, coefficient in terms:
            coefficients[index] += coefficient
        return (*coefficients, bias)

    # With x=(label>=1, label>=2), these affine rows are label indicators.
    indicators = ((1, -1, 0), (0, 1, -1), (0, 0, 1))
    vertex_hidden = []
    for attr in TYPES:
        for bias, low, high in indicators:
            vertex_hidden.append(row(4, bias - attr, (0, low), (1, high), (2, 2 * attr - 1)))
    vertex_hidden.extend((
        row(4, -4, (1, 4), (2, -4), (3, 1)), row(4, -8, (1, 4), (2, 4), (3, 1)), row(4, 0, (1, 1)),
    ))
    vertex_output = (
        row(9, 0, (6, fields[20]), (7, fields[21])),
        row(9, 0, *((i, 1 - fields[i]) for i in range(6))),
        row(9, 0, (8, 1)),
    )
    edge_hidden, edge_errors = [], []
    for channel, left, right in product(TYPES, LABELS, LABELS):
        lb, ll, lh = indicators[left]
        rb, rl, rh = indicators[right]
        edge_hidden.append(row(6, lb + rb - 2, (0, ll), (1, lh), (2, rl), (3, rh), (4 + channel, 1)))
        pair = _PAIR_INDEX[min(left, right), max(left, right)]
        edge_errors.append(1 - fields[6 + 6 * channel + pair])

    # Legal candidates score at least one, above all candidates with a constraint violation.
    penalty = 12 * NODE_COUNT + 1
    global_first = (
        row(5, 0, (0, 1)), row(5, 0, (1, 1)), row(5, 0, (2, 1)),
        row(5, 0, (4, 1)), row(5, fields[18], (3, -1)), row(5, -fields[19], (3, 1)),
    )
    delta = ((0, -1), (1, 1), (2, -penalty), (3, -penalty), (4, -penalty), (5, -penalty))
    global_second = (row(6, 0, (0, 1)), row(6, 1, *delta), row(6, 0, *delta))
    global_output = (row(3, 0, (0, 1), (1, 1)), row(3, 0, (1, 1), (2, -1)))

    # A carry reaches vertex i exactly when all lower ternary digits are at label two.
    context_hidden, context_output = [], []
    for i in NODES:
        low, high = 2 * i, 2 * i + 1
        prefix = tuple((2 * j + 1, 1) for j in range(i))
        context_hidden.extend((
            row(14, 1 - i, *prefix, (low, -1)),
            row(14, -i, *prefix, (low, 1), (high, -1)),
            row(14, -i, *prefix, (high, 1)),
        ))
        first, second, third = 3 * i, 3 * i + 1, 3 * i + 2
        context_output.extend((row(18, 0, (first, 1), (third, -1)), row(18, 0, (second, 1), (third, -1))))

    update_hidden = tuple(r for j in range(2) for r in (
        row(6, 0, (2 + j, 1), (5, -1)), row(6, -1, (j, 1), (5, 1)),
    ))
    update_output = (row(4, 0, (0, 1), (1, 1)), row(4, 0, (2, 1), (3, 1)))
    readout = tuple(row(5, bias, (2, low), (3, high)) for bias, low, high in indicators)
    matrices = (
        vertex_hidden, vertex_output, edge_hidden, ((*edge_errors, 0),),
        global_first, global_second, global_output, context_hidden, context_output, update_hidden, update_output, readout,
    )
    return tuple(weight for matrix in matrices for row_values in matrix for weight in row_values)


def reference_rows() -> Matrix:
    """Express the reference specialist's affine dependence on the goal as B rows."""
    field_count = 22
    base = _reference_values((0,) * field_count)
    columns = tuple(_reference_values(tuple(int(column == index) for column in range(field_count)))
                    for index in range(field_count))
    return tuple(
        (constant, *(term for column, unit in enumerate(units, 1) if unit != constant
                     for term in (column, unit - constant)))
        for constant, units in zip(base, zip(*columns, strict=True), strict=True)
    )


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))


type AffineRows = tuple[tuple[tuple[tuple[int, float], ...], float], ...]


def _pack(weights: Vector) -> tuple[AffineRows, ...]:
    stream = iter(weights)
    matrices = []
    for rows, width in _LAYOUT:
        matrix = []
        for _ in range(rows):
            coefficients = tuple((column, value) for column in range(width - 1) if (value := next(stream)) != 0)
            matrix.append((coefficients, next(stream)))
        matrices.append(tuple(matrix))
    return tuple(matrices)


def _finite(values: Vector) -> Vector:
    if not all(map(isfinite, values)):
        raise ValueError("nonfinite specialist activation")
    return values


def _affine(matrix: AffineRows, values: Vector) -> Vector:
    # Inputs have been checked finite, so exact zero coefficients can be skipped.
    return _finite(tuple(sum(coefficient * values[column] for column, coefficient in terms) + bias
                         for terms, bias in matrix))


def _predict(matrices: tuple[AffineRows, ...], fields: tuple[int, ...]) -> Assignment:
    va, vb, ea, eb, ga, gb, gc, fa, fb, ua, ub, readout = matrices
    vertices = tuple(zip(fields[:NODE_COUNT], fields[NODE_COUNT:2 * NODE_COUNT], strict=True))
    edges = tuple(zip(EDGES, fields[2 * NODE_COUNT::2], fields[2 * NODE_COUNT + 1::2], strict=True))
    x = (0.0,) * (2 * NODE_COUNT)
    y = ((0.0, 0.0),) * NODE_COUNT
    m = 0.0
    for _ in range(_TICKS):
        old_x = tuple(zip(x[::2], x[1::2], strict=True))
        vertex_outputs = tuple(_affine(vb, relu(_affine(va, (*xi, attr, reward))))
                               for xi, (attr, reward) in zip(old_x, vertices, strict=True))
        edge_sum = sum(_affine(eb, relu(_affine(ea, (*old_x[i], *old_x[j], left, right))))[0]
                       for (i, j), left, right in edges)
        pooled = _finite((m, *map(sum, zip(*vertex_outputs, strict=True)), edge_sum))
        globals_ = _affine(gc, relu(_affine(gb, relu(_affine(ga, pooled)))))
        m = globals_[0]
        delta = _affine(fb, relu(_affine(fa, (*x, *globals_))))
        x = _finite(tuple(old + update for old, update in zip(x, delta, strict=True)))
        y = tuple(_affine(ub, relu(_affine(ua, (*xi, *yi, *globals_))))
                  for xi, yi in zip(old_x, y, strict=True))
    return tuple(max(LABELS, key=_affine(readout, (*x[2 * i:2 * i + 2], *yi, m)).__getitem__)
                 for i, yi in enumerate(y))


def _admit(
    goal: WeightedGraphGoal, graphs: tuple[WeightedGraph, ...], inference_limit: int,
) -> tuple[tuple[Assignment, ...], ...]:
    if not graphs:
        raise ValueError("graph scoring requires fresh graphs")
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    winners = tuple(accepted_assignments(goal, graph) for graph in graphs)
    for graph, accepted in zip(graphs, winners, strict=True):
        if not accepted:
            raise ValueError(f"graph lacks a satisfiability witness: {graph.instance_id}")
    return winners


def _score(
    weights: Vector, goal: WeightedGraphGoal, graphs: tuple[WeightedGraph, ...],
    winners: tuple[tuple[Assignment, ...], ...], inference_limit: int,
) -> GraphResult:
    matrices = _pack(weights)
    results = []
    for graph, accepted in zip(graphs, winners, strict=True):
        observed = None
        gap = None
        if INFERENCE_WORK > inference_limit:
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            observation = graph_observation(graph)
            started = perf_counter_ns()
            try:
                observed = _predict(matrices, observation)
            except ValueError:
                failure = "invalid_inference"
            inference = StageMeasurement(INFERENCE_WORK, inference_limit, perf_counter_ns() - started)
            if observed is not None:
                failure = _assignment_failure(observed, goal, graph, _direct_permissions(goal, graph))
                if failure is None:
                    gap = _objective(accepted[0], goal, graph) - _objective(observed, goal, graph)
                    if gap:
                        failure = "suboptimal"
        results.append(WeightedGraphInstanceResult(graph.instance_id, accepted[0], observed, inference, failure, gap))
    correct = sum(result.failure is None for result in results)
    return GraphResult(
        correct == len(graphs), correct, len(graphs), tuple(results), generation_success=True,
        failure=next((result.failure for result in results if result.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def score_graph(
    values: object, goal: WeightedGraphGoal, graphs: tuple[WeightedGraph, ...], *, inference_limit: int = INFERENCE_WORK,
) -> GraphResult:
    winners = _admit(goal, graphs, inference_limit)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return GraphResult(False, 0, len(graphs), failure="invalid_weights")
    return _score(weights, goal, graphs, winners, inference_limit)


def evaluate_graph(
    programmer: FrozenProgrammer | bytes | None,
    goal: WeightedGraphGoal,
    graphs: tuple[WeightedGraph, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = INFERENCE_WORK,
    output_width: int | None = None,
) -> GraphResult:
    winners = _admit(goal, graphs, inference_limit)
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return GraphResult(False, 0, len(graphs), failure=generated.failure, generation=generated.generation)
    result = _score(generated.weights, goal, graphs, winners, inference_limit)
    return replace(result, generation=generated.generation)


def shortcut_assignment(goal: WeightedGraphGoal, graph: WeightedGraph) -> Assignment | None:
    """Favor immediate reward and check edges only as their endpoints are labeled."""
    order = sorted(NODES, key=lambda node: (-graph.rewards[node] * goal.reward_multipliers[graph.attributes[node]], node))
    placed = {}
    twos = 0
    for node in order:
        allowed = goal.allowed_labels[graph.attributes[node]]
        for label in (2, 0, 1):
            if allowed[label] and (label != 2 or twos < goal.label_two_quota[1]) and _can_assign(
                goal, graph, node, label, placed,
            ):
                placed[node] = label
                twos += label == 2
                break
        else:
            return None
    return tuple(placed[node] for node in NODES)


type GraphTask = tuple[str, WeightedGraphGoal, tuple[WeightedGraph, ...]]
_FIRST_MOTIFS = (((0, 0), (1, 2)), ((0, 2), (1, 1)), ((0, 1), (2, 2)), ((1, 1), (2, 2)))
_SECOND_MOTIFS = (((0, 0), (0, 2)), ((0, 1), (2, 2)), ((0, 2), (1, 2)), ((0, 0), (1, 1)))
_DIAGONAL = tuple((i, i) for i in range(len(_FIRST_MOTIFS)))
_OFF_DIAGONAL = tuple((i, j) for i, j in product(range(len(_FIRST_MOTIFS)), repeat=2) if i != j)
_ALL_EDGES = (1,) * len(LABEL_PAIRS)
_BATCH_SIZE = 8
_DRAW_LIMIT = 384


def _goal(motifs: tuple[int, int], quota: tuple[int, int], multipliers: tuple[int, int]) -> WeightedGraphGoal:
    first, second = motifs
    tables = tuple(tuple(int(pair not in motif) for pair in LABEL_PAIRS)
                   for motif in (_FIRST_MOTIFS[first], _SECOND_MOTIFS[second]))
    return WeightedGraphGoal(((1, 1, 1), (1, 0, 1)), tables, quota, multipliers)


def _random_graph(rng: Random) -> WeightedGraph:
    pattern = rng.randrange(1, 2**NODE_COUNT - 1)
    return WeightedGraph(
        tuple((pattern >> node) & 1 for node in NODES),
        tuple(rng.randrange(1, 5) for _ in NODES),
        tuple((int(rng.random() < 1 / 3), int(rng.random() < 1 / 3)) for _ in EDGES),
    )


def development_tasks() -> tuple[GraphTask, ...]:
    """Expose each edge motif in one diagonal combination."""
    rng = Random(f"{FAMILY_VERSION}:development")
    tasks = []
    for index, motifs in enumerate(_DIAGONAL):
        multipliers = ((1, 1), (1, 3), (3, 1), (2, 3))[index]
        goal = _goal(motifs, (1, 2), multipliers)
        for _ in range(_DRAW_LIMIT):
            case = _random_graph(rng)
            if verify_assignments(goal, case):
                tasks.append(("quota" if index == 0 else "weighted", goal, (case,)))
                break
        else:
            raise ValueError("could not draw a legal development graph")
    return tuple(tasks)


def _shared_witness(
    left: WeightedGraphGoal, right: WeightedGraphGoal, rng: Random, seen: set[WeightedGraph],
) -> WeightedGraph | None:
    for _ in range(_DRAW_LIMIT):
        case = _random_graph(rng)
        if case in seen:
            continue
        first, second = accepted_assignments(left, case), accepted_assignments(right, case)
        if first and second and set(first).isdisjoint(second):
            return case
    return None


def _draw_cases(
    goal: WeightedGraphGoal, rng: Random, seen: set[WeightedGraph], first: WeightedGraph | None = None,
) -> tuple[WeightedGraph, ...]:
    public_tables = tuple(_goal(motifs, goal.label_two_quota, goal.reward_multipliers) for motifs in _DIAGONAL)
    edge_left, edge_right = goal.edge_compatibility
    ablations = (
        replace(goal, edge_compatibility=(_ALL_EDGES, edge_right)),
        replace(goal, edge_compatibility=(edge_left, _ALL_EDGES)),
        replace(goal, label_two_quota=(0, NODE_COUNT)),
    )
    variants = public_tables + ablations
    remaining = set(range(len(variants) + 2))
    cases = []
    for index in range(_DRAW_LIMIT):
        witness = index == 0 and first is not None
        case = first if witness else _random_graph(rng)
        if (not witness and case in seen) or not (accepted := accepted_assignments(goal, case)):
            continue
        flags = {len(variants) + (shortcut_assignment(goal, case) in accepted)}
        for flag, variant in enumerate(variants):
            if flag not in remaining or not (other := accepted_assignments(variant, case)):
                continue
            if (accepted != other if flag < len(public_tables) else set(accepted).isdisjoint(other)):
                flags.add(flag)
        if witness or not remaining or flags & remaining:
            if accepted != verify_assignments(goal, case):
                raise ValueError(f"graph optimum verifiers disagree: {case.instance_id}")
            cases.append(case)
            seen.add(case)
            remaining.difference_update(flags)
            if len(cases) == _BATCH_SIZE:
                return tuple(cases) if not remaining else ()
    return ()


def draw_round(seed: int) -> tuple[GraphTask, ...]:
    """Draw novel edge-table combinations and a reward-conditioning pair."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("graph round seed must be a 128-bit unsigned integer")
    rng = Random(f"{FAMILY_VERSION}:holdout:{seed}")
    public_cases = {case for _, _, cases in development_tasks() for case in cases}
    for _ in range(32):
        easy_motifs, weighted_motifs = rng.sample(_OFF_DIAGONAL, 2)
        easy = _goal(easy_motifs, rng.choice(((0, 1), (1, 1), (1, 2))), (1, 1))
        multipliers = rng.choice(((1, 2), (1, 3), (2, 3)))
        left = _goal(weighted_motifs, rng.choice(((0, 2), (1, 2), (1, 3))), multipliers)
        right = replace(left, reward_multipliers=multipliers[::-1])
        shared = _shared_witness(left, right, rng, public_cases)
        if shared is None:
            continue
        seen = {*public_cases, shared}
        easier_cases = _draw_cases(easy, rng, seen)
        if not easier_cases:
            continue
        left_cases = _draw_cases(left, rng, seen, shared)
        if not left_cases:
            continue
        right_cases = _draw_cases(right, rng, seen, shared)
        if right_cases:
            return ("quota", easy, easier_cases), ("weighted", left, left_cases), ("weighted", right, right_cases)
    raise ValueError("could not draw verified held-out graph cases")
