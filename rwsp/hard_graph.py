"""Signed graph labeling with type-filtered two-hop parity and global quotas."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product
from math import isfinite
from random import Random
from time import perf_counter_ns

from .benchmark import GRAPH, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .graph import Assignment, GraphInstanceResult, GraphResult
from .neural import FrozenProgrammer, Matrix, SparseAffine, Vector, dot, relu

FAMILY_VERSION = "rwsp-signed-graph-labeling-v3"
NODE_COUNT = 5
LABELS = (0, 1)
NODES = tuple(range(NODE_COUNT))
EDGES = tuple(combinations(NODES, 2))
ASSIGNMENTS = tuple(product(LABELS, repeat=NODE_COUNT))
EDGE_INDEX = {edge: index for index, edge in enumerate(EDGES)}
INTERMEDIATES = tuple(
    tuple((w, EDGE_INDEX[tuple(sorted((u, w)))], EDGE_INDEX[tuple(sorted((w, v)))])
          for w in NODES if w != u and w != v)
    for u, v in EDGES
)
EDGE_COUNT = len(EDGES)


def _bits(values: object, size: int) -> bool:
    return (
        type(values) in (tuple, list) and len(values) == size
        and all(type(value) is int and value in LABELS for value in values)
    )


@dataclass(frozen=True)
class SignedGraphGoal:
    allowed_labels: tuple[tuple[int, int], tuple[int, int]]
    lens: tuple[int, int]
    ones_quota: tuple[int, int]

    def __post_init__(self):
        if (
            type(self.allowed_labels) is not tuple or len(self.allowed_labels) != 2
            or any(type(row) is not tuple or not _bits(row, 2) or not any(row) for row in self.allowed_labels)
        ):
            raise ValueError("each node attribute requires a nonempty binary label mask")
        if type(self.lens) is not tuple or not _bits(self.lens, 2):
            raise ValueError("the two-hop lens requires one bit per intermediate-node attribute")
        if (
            type(self.ones_quota) is not tuple or len(self.ones_quota) != 2
            or any(type(bound) is not int for bound in self.ones_quota)
            or not 0 <= self.ones_quota[0] <= self.ones_quota[1] <= NODE_COUNT
        ):
            raise ValueError(f"ones quota requires inclusive bounds from 0 to {NODE_COUNT}")

    def envelope(self) -> TaskEnvelope:
        zero, one = self.allowed_labels
        minimum, maximum = self.ones_quota
        quota_bits = tuple(int(minimum <= count <= maximum) for count in range(NODE_COUNT + 1))
        return TaskEnvelope(GRAPH, (*zero, *one, *self.lens, *quota_bits, 3))

    @property
    def task_id(self) -> str:
        return "graph-signed-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class SignedGraph:
    attributes: tuple[int, ...]
    edge_mask: tuple[int, ...]
    edge_sign: tuple[int, ...]
    hop_mask: tuple[int, ...]

    def __post_init__(self):
        if type(self.attributes) is not tuple or not _bits(self.attributes, NODE_COUNT):
            raise ValueError(f"graph requires {NODE_COUNT} binary node attributes")
        if any(type(row) is not tuple or not _bits(row, EDGE_COUNT)
               for row in (self.edge_mask, self.edge_sign, self.hop_mask)):
            raise ValueError("each graph matrix requires ten upper-triangle bits in edge order")

    @property
    def instance_id(self) -> str:
        return "graph-signed-instance-" + sha256(bytes(graph_observation(self))).hexdigest()


def graph_observation(graph: SignedGraph) -> tuple[int, ...]:
    return graph.attributes + graph.edge_mask + graph.edge_sign + graph.hop_mask


def _active_parities(goal: SignedGraphGoal, graph: SignedGraph) -> tuple[tuple[int, int, int], ...]:
    neighbors = [set() for _ in NODES]
    for (u, v), linked in zip(EDGES, graph.hop_mask, strict=True):
        if linked:
            neighbors[u].add(v)
            neighbors[v].add(u)
    selected = {node for node, attr in enumerate(graph.attributes) if goal.lens[attr]}
    return tuple(
        (u, v, graph.edge_sign[index] ^ bool(neighbors[u] & neighbors[v] & selected))
        for index, (u, v) in enumerate(EDGES) if graph.edge_mask[index]
    )


def _assignment_failure(
    values: object, goal: SignedGraphGoal, graph: SignedGraph, parities: tuple[tuple[int, int, int], ...],
) -> str | None:
    if not _bits(values, NODE_COUNT):
        return "invalid_assignment"
    if any(not goal.allowed_labels[attr][label] for attr, label in zip(graph.attributes, values, strict=True)):
        return "node_constraint"
    if any(values[u] ^ values[v] != parity for u, v, parity in parities):
        return "edge_constraint"
    minimum, maximum = goal.ones_quota
    if not minimum <= sum(values) <= maximum:
        return "quota_constraint"
    return None


def graph_matches(values: object, goal: SignedGraphGoal, graph: SignedGraph) -> bool:
    """Check a proposed labeling against the raw graph and goal."""
    return _assignment_failure(values, goal, graph, _active_parities(goal, graph)) is None


def accepted_assignments(goal: SignedGraphGoal, graph: SignedGraph) -> tuple[Assignment, ...]:
    """Enumerate accepted outputs for overlap and conditioning checks."""
    parities = _active_parities(goal, graph)
    return tuple(labels for labels in ASSIGNMENTS if _assignment_failure(labels, goal, graph, parities) is None)


def solve_graph(goal: SignedGraphGoal, graph: SignedGraph) -> Assignment | None:
    """Find a satisfiability witness by extending allowed prefixes."""
    domains = tuple(tuple(label for label in LABELS if goal.allowed_labels[attr][label]) for attr in graph.attributes)
    parities = _active_parities(goal, graph)
    incoming = tuple(tuple((u, parity) for u, v, parity in parities if v == node) for node in NODES)
    minimum, maximum = goal.ones_quota

    def extend(prefix: Assignment, ones: int) -> Assignment | None:
        node = len(prefix)
        if ones > maximum or ones + NODE_COUNT - node < minimum:
            return None
        if node == NODE_COUNT:
            return prefix
        for label in domains[node]:
            if all(prefix[u] ^ label == parity for u, parity in incoming[node]):
                result = extend((*prefix, label), ones + label)
                if result is not None:
                    return result
        return None

    return extend((), 0)


_MASK_START = NODE_COUNT
_SIGN_START = _MASK_START + EDGE_COUNT
_HOP_START = _SIGN_START + EDGE_COUNT
_PATH_COLUMNS = tuple(
    tuple(_HOP_START + edge * (NODE_COUNT - 2) + offset for offset in range(NODE_COUNT - 2))
    for edge in range(EDGE_COUNT)
)
_CLIP_START = _HOP_START + EDGE_COUNT * (NODE_COUNT - 2)

# Each row lists the previous layer columns whose coefficients B must emit.
_COLUMNS = (
    tuple((i,) for i in range(_HOP_START)) + tuple(
        (w, _HOP_START + left, _HOP_START + right)
        for intermediates in INTERMEDIATES for w, left, right in intermediates
    ),
    tuple((i,) for i in range(_CLIP_START)) + _PATH_COLUMNS,
    tuple((i,) for i in range(_SIGN_START)) + tuple(
        (_SIGN_START + edge, *columns, _CLIP_START + edge)
        for edge, columns in enumerate(_PATH_COLUMNS) for _ in LABELS
    ),
    tuple((i,) for i in NODES) + tuple(
        (_MASK_START + edge, _SIGN_START + 2 * edge, _SIGN_START + 2 * edge + 1)
        for edge in range(EDGE_COUNT) for _ in LABELS
    ),
    tuple(NODES + tuple(NODE_COUNT + 2 * edge + (labels[u] ^ labels[v])
                        for edge, (u, v) in enumerate(EDGES))
          for labels in ASSIGNMENTS),
)
WEIGHT_COUNT = sum(len(columns) + 1 for layer in _COLUMNS for columns in layer)
INFERENCE_WORK = WEIGHT_COUNT + sum(map(len, _COLUMNS[:-1])) + len(ASSIGNMENTS) - 1

FAMILY_INSTRUCTIONS = f"""The 25-scalar task envelope is family ID {GRAPH}, four allowed-label bits
(attribute then label order), two lens bits g0,g1 (intermediate-node attribute order), six
allowed-count bits (total ones 0 through 5), literal version 3, then 11 zeros.

C receives 35 raw bits: attributes A in node ID order, then the upper triangles of three
symmetric, zero-diagonal matrices M (active edges), D (base parity), and H (hop links).
Each triangle uses pair order 01,02,03,04,12,13,14,23,24,34. A five-label assignment x
must meet the attribute permissions and allowed total count. For every pair u,v with
M_uv=1 require x_u XOR x_v = D_uv XOR (exists w distinct from u,v with H_uw=H_wv=1
and g[A_w]=1). Other pairs have no constraint.

C uses four sparse affine/ReLU layers and a sparse affine readout. B emits {WEIGHT_COUNT}
values in layer and row order. Each row contains the coefficients of its listed inputs
followed by its bias. A copy row has one input, whose coefficient and bias also come from B.
Layer outputs have the following rows in order:
1. Copy A,M,D. For each pair u,v, then each w distinct from u,v in ID order, one path
   row with inputs A_w,H_uw,H_wv.
2. Copy layer 1 in order. For each pair, one clip row with its three path outputs.
3. Copy A,M. For each pair, two sign rows, each with inputs D_uv, its three path
   outputs, then its clip output.
4. Copy A. For each pair, two mismatch rows (target parity 0 then 1), each with inputs
   M_uv and its first and second sign outputs.
5. For each candidate labeling 00000 through 11111 in lexicographic order, one row with
   inputs A followed by one mismatch output per pair, selected by the candidate's parity.
   Emit the labeling with the highest score, breaking ties by the lowest row index.
Non-finite affine values fail inference. Each graph costs {INFERENCE_WORK} inference work units.
"""


def reference_rows() -> Matrix:
    """Emit all C weights by affine functions of the task envelope."""
    identity = ((1,), (0,))
    rows = list(identity * _HOP_START)
    for intermediates in INTERMEDIATES:
        for _ in intermediates:
            rows.extend(((0, 5, -1, 6, 1), (1,), (1,), (-2, 5, 1)))
    rows.extend(identity * _CLIP_START)
    rows.extend(((1,), (1,), (1,), (-1,)) * EDGE_COUNT)
    rows.extend(identity * _SIGN_START)
    # The path count minus its clip is the existence bit. The signed differences encode XOR.
    rows.extend(((1,), (-1,), (-1,), (-1,), (1,), (0,),
                 (-1,), (1,), (1,), (1,), (-1,), (0,)) * EDGE_COUNT)
    rows.extend(identity * NODE_COUNT)
    rows.extend(((1,), (1,), (1,), (-1,), (1,), (-1,), (-1,), (0,)) * EDGE_COUNT)
    for labels in ASSIGNMENTS:
        ones = sum(labels)
        rows.extend((0, 1 + label, -1, 3 + label, 1) for label in labels)
        rows.extend(((-1,),) * EDGE_COUNT)
        rows.append((-NODE_COUNT - 1, 1, NODE_COUNT - ones, 2, ones, 7 + ones, 1))
    return tuple(rows)


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))


def _admit(goal: SignedGraphGoal, graphs: tuple[SignedGraph, ...], inference_limit: int) -> tuple[Assignment, ...]:
    if not graphs:
        raise ValueError("graph scoring requires fresh graphs")
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    witnesses = []
    for graph in graphs:
        witness = solve_graph(goal, graph)
        if witness is None or not graph_matches(witness, goal, graph):
            raise ValueError(f"graph lacks a satisfiability witness: {graph.instance_id}")
        witnesses.append(witness)
    return tuple(witnesses)


def _predict(layers, values: Vector) -> Assignment | None:
    for index, layer in enumerate(layers):
        values = tuple(dot(row[:-1], tuple(values[column] for column in columns)) + row[-1]
                       for columns, row in layer)
        if not all(map(isfinite, values)):
            return None
        if index < len(layers) - 1:
            values = relu(values)
    return ASSIGNMENTS[max(range(len(values)), key=values.__getitem__)]


def _score(
    weights: Vector, goal: SignedGraphGoal, graphs: tuple[SignedGraph, ...],
    witnesses: tuple[Assignment, ...], inference_limit: int,
) -> GraphResult:
    parameters = iter(weights)
    layers = tuple(tuple((columns, tuple(next(parameters) for _ in range(len(columns) + 1)))
                         for columns in layer) for layer in _COLUMNS)
    results = []
    for graph, witness in zip(graphs, witnesses, strict=True):
        if INFERENCE_WORK > inference_limit:
            observed = None
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            observation = graph_observation(graph)
            started = perf_counter_ns()
            observed = _predict(layers, observation)
            inference = StageMeasurement(INFERENCE_WORK, inference_limit, perf_counter_ns() - started)
            failure = (
                "invalid_inference" if observed is None
                else _assignment_failure(observed, goal, graph, _active_parities(goal, graph))
            )
        results.append(GraphInstanceResult(graph.instance_id, witness, observed, inference, failure))
    correct = sum(result.failure is None for result in results)
    return GraphResult(
        correct == len(graphs), correct, len(graphs), tuple(results), generation_success=True,
        failure=next((row.failure for row in results if row.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def score_graph(
    values: object, goal: SignedGraphGoal, graphs: tuple[SignedGraph, ...], *, inference_limit: int = INFERENCE_WORK,
) -> GraphResult:
    witnesses = _admit(goal, graphs, inference_limit)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return GraphResult(False, 0, len(graphs), failure="invalid_weights")
    return _score(weights, goal, graphs, witnesses, inference_limit)


def evaluate_graph(
    programmer: FrozenProgrammer | bytes | None,
    goal: SignedGraphGoal,
    graphs: tuple[SignedGraph, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = INFERENCE_WORK,
    output_width: int | None = None,
) -> GraphResult:
    witnesses = _admit(goal, graphs, inference_limit)
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return GraphResult(False, 0, len(graphs), failure=generated.failure, generation=generated.generation)
    return replace(_score(generated.weights, goal, graphs, witnesses, inference_limit), generation=generated.generation)


type GraphTask = tuple[str, SignedGraphGoal, tuple[SignedGraph, ...]]
_PERMISSIVE = (1, 1)
_UNBOUNDED = (0, NODE_COUNT)
_QUOTAS = tuple((low, high) for low in range(1, NODE_COUNT) for high in range(low, NODE_COUNT))
_CASES_PER_TASK = 8


def graph_development_tasks() -> tuple[GraphTask, ...]:
    graph = SignedGraph(
        (0, 1, 1, 0, 0),
        (1, 0, 0, 0, 1, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 1, 0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 1, 0, 0, 0, 0),
    )
    return (
        ("signed", SignedGraphGoal(((1, 0), _PERMISSIVE), (0, 0), (1, 1)), (graph,)),
        ("two_hop", SignedGraphGoal((_PERMISSIVE, _PERMISSIVE), (1, 0), _UNBOUNDED), (graph,)),
        ("two_hop", SignedGraphGoal((_PERMISSIVE, _PERMISSIVE), (0, 1), _UNBOUNDED), (graph,)),
    )


def _random_bits(rng: Random, size: int, density: float = 0.5) -> tuple[int, ...]:
    return tuple(int(rng.random() < density) for _ in range(size))


def _planted_graph(goal: SignedGraphGoal, rng: Random) -> SignedGraph | None:
    attributes = _random_bits(rng, NODE_COUNT)
    low, high = goal.ones_quota
    candidates = tuple(labels for labels in ASSIGNMENTS if low <= sum(labels) <= high and all(
        goal.allowed_labels[attr][label] for attr, label in zip(attributes, labels, strict=True)
    ))
    if not candidates:
        return None
    labels = candidates[int(rng.random() * len(candidates))]
    graph = SignedGraph(attributes, _random_bits(rng, EDGE_COUNT, 0.4),
                        _random_bits(rng, EDGE_COUNT), _random_bits(rng, EDGE_COUNT))
    signs = list(graph.edge_sign)
    for u, v, parity in _active_parities(goal, graph):
        signs[EDGE_INDEX[u, v]] ^= parity ^ labels[u] ^ labels[v]
    return replace(graph, edge_sign=tuple(signs))


def _fill_cases(
    goals: tuple[SignedGraphGoal, ...], initial: tuple[SignedGraph, ...], seen: set[SignedGraph], rng: Random,
) -> tuple[SignedGraph, ...]:
    graphs = list(initial)
    seen.update(initial)
    for _ in range(512):
        graph = _planted_graph(goals[0], rng)
        if graph is not None and graph not in seen and all(solve_graph(goal, graph) is not None for goal in goals):
            graphs.append(graph)
            seen.add(graph)
            if len(graphs) == _CASES_PER_TASK:
                return tuple(graphs)
    return ()


def _conditioning_graphs(anchor_attr: int, rng: Random) -> tuple[SignedGraph, ...]:
    u, v, r, w, s = sorted(NODES, key=lambda _: rng.random())
    uv = EDGE_INDEX[tuple(sorted((u, v)))]
    vr = EDGE_INDEX[tuple(sorted((v, r)))]
    attrs = tuple(1 - anchor_attr if node in (v, r) else anchor_attr for node in NODES)
    mask = tuple(int(i in (uv, vr)) for i in range(EDGE_COUNT))
    noise = _random_bits(rng, EDGE_COUNT)

    def case(a: int, b: int, intermediates: tuple[int, ...]) -> SignedGraph:
        signs = list(noise)
        signs[uv], signs[vr] = a, 1
        hops = [0] * EDGE_COUNT
        for mid in intermediates:
            hops[EDGE_INDEX[tuple(sorted((u, mid)))]] = 1
            hops[EDGE_INDEX[tuple(sorted((mid, v)))]] = b
        return SignedGraph(attrs, mask, tuple(signs), tuple(hops))

    # First a full XOR rectangle through an anchor. Then exercise the other lens and a two-path OR.
    corners = tuple(case(a, b, (w,)) for a, b in ((0, 1), (1, 0), (0, 0), (1, 1)))
    return corners + (case(0, 1, (r,)), case(0, 1, (w, s)))


def draw_graph_round(seed: int) -> tuple[GraphTask, ...]:
    """Draw a signed quota task and a two-hop conditioning pair with shared observations."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("graph round seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    public = graph_development_tasks()
    public_graphs = tuple(dict.fromkeys(graph for _, _, graphs in public for graph in graphs))
    public_goals = tuple(goal for _, goal, _ in public)
    for _ in range(32):
        anchor_attr, anchor_label = _random_bits(rng, 2)
        signed = SignedGraphGoal((_PERMISSIVE, _PERMISSIVE), (0, 0), _QUOTAS[int(rng.random() * len(_QUOTAS))])
        permissions = tuple((1 - anchor_label, anchor_label) if attr == anchor_attr else _PERMISSIVE for attr in LABELS)
        slack = int(rng.random() * 3)
        quota = (4 - slack, 4) if anchor_label else (1, 1 + slack)
        lenses = ((1 - anchor_attr, anchor_attr), (anchor_attr, 1 - anchor_attr))
        paired = tuple(SignedGraphGoal(permissions, lens, quota) for lens in lenses)

        # An equality edge admits all-zero labels without a quota and admits every scored quota.
        edge = int(rng.random() * EDGE_COUNT)
        quota_case = SignedGraph(
            _random_bits(rng, NODE_COUNT), tuple(int(i == edge) for i in range(EDGE_COUNT)),
            tuple(bit if i != edge else 0 for i, bit in enumerate(_random_bits(rng, EDGE_COUNT))),
            _random_bits(rng, EDGE_COUNT),
        )
        witnesses = _conditioning_graphs(anchor_attr, rng)
        seen = set(public_graphs)
        if quota_case in seen or set(witnesses).intersection(seen | {quota_case}):
            continue
        seen.add(quota_case)
        paired_graphs = _fill_cases(paired, witnesses, seen, rng)
        signed_graphs = _fill_cases((signed,), (quota_case,), seen, rng)
        if not signed_graphs or not paired_graphs:
            continue
        goals = (*public_goals, signed, *paired)
        graphs = (*public_graphs, *signed_graphs, *paired_graphs)
        signatures = {tuple(accepted_assignments(goal, graph) for graph in graphs) for goal in goals}
        if len(signatures) == len(goals):
            return (("signed", signed, signed_graphs), *(("two_hop", goal, paired_graphs) for goal in paired))
    raise ValueError("could not draw distinct signed graph tasks")
