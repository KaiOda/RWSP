"""Bounded graph labeling with a fixed affine specialist and a separate solver."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product
from math import isfinite
from time import perf_counter_ns

from .benchmark import GRAPH, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import FrozenProgrammer, Matrix, SparseAffine, Vector, affine

FAMILY_VERSION = "rwsp-graph-labeling-v1"
NODE_COUNT = 4
LABELS = (0, 1)
EDGES = tuple(combinations(range(NODE_COUNT), 2))
ASSIGNMENTS = tuple(product(LABELS, repeat=NODE_COUNT))
ROW_WIDTH = NODE_COUNT + len(EDGES) + 1
WEIGHT_COUNT = len(ASSIGNMENTS) * ROW_WIDTH
INFERENCE_WORK = WEIGHT_COUNT + len(ASSIGNMENTS) - 1

type Assignment = tuple[int, ...]


def _bits(values: object, size: int) -> bool:
    return (
        type(values) in (list, tuple) and len(values) == size
        and all(type(value) is int and value in LABELS for value in values)
    )


@dataclass(frozen=True)
class GraphGoal:
    allowed_labels: tuple[tuple[int, int], tuple[int, int]]
    edge_compatibility: tuple[int, int, int]

    def __post_init__(self):
        if (
            type(self.allowed_labels) is not tuple or len(self.allowed_labels) != 2
            or any(type(row) is not tuple or not _bits(row, 2) or not any(row) for row in self.allowed_labels)
        ):
            raise ValueError("each node attribute requires a nonempty binary label mask")
        if type(self.edge_compatibility) is not tuple or not _bits(self.edge_compatibility, 3):
            raise ValueError("edge compatibility requires three bits for label pairs 00, 01, and 11")

    def envelope(self) -> TaskEnvelope:
        zero, one = self.allowed_labels
        return TaskEnvelope(GRAPH, (*zero, *one, *self.edge_compatibility))

    @property
    def ones_bounds(self) -> tuple[int, int]:
        return 0, NODE_COUNT

    @property
    def task_id(self) -> str:
        return "graph-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class Graph:
    attributes: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if type(self.attributes) is not tuple or not _bits(self.attributes, NODE_COUNT):
            raise ValueError("graph requires four binary node attributes")
        if (
            type(self.edges) is not tuple or len(self.edges) > len(EDGES)
            or any(
                type(edge) is not tuple or len(edge) != 2 or any(type(node) is not int for node in edge)
                or edge not in EDGES for edge in self.edges
            )
            or len(set(self.edges)) != len(self.edges)
        ):
            raise ValueError("edges must be distinct pairs with increasing node IDs")

    @property
    def instance_id(self) -> str:
        return "graph-instance-" + sha256(bytes(graph_observation(self))).hexdigest()


def graph_observation(graph: Graph) -> tuple[int, ...]:
    return graph.attributes + tuple(int(edge in graph.edges) for edge in EDGES)


def _assignment_failure(values: object, goal: GraphGoal, graph: Graph) -> str | None:
    if not _bits(values, NODE_COUNT):
        return "invalid_assignment"
    if any(not goal.allowed_labels[attribute][label] for attribute, label in zip(graph.attributes, values, strict=True)):
        return "node_constraint"
    if any(not goal.edge_compatibility[values[u] + values[v]] for u, v in graph.edges):
        return "edge_constraint"
    minimum, maximum = goal.ones_bounds
    if not minimum <= values.count(1) <= maximum:
        return "quota_constraint"
    return None


def graph_matches(values: object, goal: GraphGoal, graph: Graph) -> bool:
    """Check the assignment's constraints directly, accepting every valid labeling."""
    return _assignment_failure(values, goal, graph) is None


def solve_graph(goal: GraphGoal, graph: Graph) -> Assignment | None:
    """Find a satisfiability witness by backtracking through allowed node domains."""
    domains = tuple(tuple(label for label in LABELS if goal.allowed_labels[attr][label]) for attr in graph.attributes)
    earlier_neighbors = tuple(tuple(u for u, v in graph.edges if v == node) for node in range(NODE_COUNT))
    minimum, maximum = goal.ones_bounds

    def extend(prefix: Assignment, ones: int) -> Assignment | None:
        node = len(prefix)
        if ones > maximum or ones + NODE_COUNT - node < minimum:
            return None
        if node == NODE_COUNT:
            return prefix
        for label in domains[node]:
            if all(goal.edge_compatibility[prefix[neighbor] + label] for neighbor in earlier_neighbors[node]):
                result = extend((*prefix, label), ones + label)
                if result is not None:
                    return result
        return None

    return extend((), 0)


@dataclass(frozen=True)
class GraphInstanceResult:
    instance_id: str
    witness: Assignment
    observed: Assignment | None
    inference: StageMeasurement
    failure: str | None = None


@dataclass(frozen=True)
class GraphResult:
    exact_success: bool
    correct_instances: int
    total_instances: int
    instances: tuple[GraphInstanceResult, ...] = ()
    generation_success: bool = False
    failure: str | None = None
    generation: StageMeasurement | None = None
    weights_sha256: str | None = None


def _admit(goal: GraphGoal, graphs: tuple[Graph, ...], inference_limit: int) -> tuple[Assignment, ...]:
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


def _predict(rows: Matrix, observation: tuple[int, ...]) -> Assignment | None:
    scores = affine(rows, observation)
    if not all(map(isfinite, scores)):
        return None
    return ASSIGNMENTS[max(range(len(scores)), key=scores.__getitem__)]


def _score(
    weights: Vector,
    goal: GraphGoal,
    graphs: tuple[Graph, ...],
    witnesses: tuple[Assignment, ...],
    inference_limit: int,
) -> GraphResult:
    rows = tuple(weights[index:index + ROW_WIDTH] for index in range(0, WEIGHT_COUNT, ROW_WIDTH))
    results = []
    for graph, witness in zip(graphs, witnesses, strict=True):
        observed = None
        if INFERENCE_WORK > inference_limit:
            failure = "inference_budget"
            inference = StageMeasurement(0, inference_limit, 0)
        else:
            observation = graph_observation(graph)
            started = perf_counter_ns()
            observed = _predict(rows, observation)
            inference = StageMeasurement(INFERENCE_WORK, inference_limit, perf_counter_ns() - started)
            failure = "invalid_inference" if observed is None else _assignment_failure(observed, goal, graph)
        results.append(GraphInstanceResult(graph.instance_id, witness, observed, inference, failure))
    correct = sum(result.failure is None for result in results)
    return GraphResult(
        correct == len(graphs), correct, len(graphs), tuple(results), generation_success=True,
        failure=next((row.failure for row in results if row.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def score_graph(
    values: object, goal: GraphGoal, graphs: tuple[Graph, ...], *, inference_limit: int = INFERENCE_WORK,
) -> GraphResult:
    witnesses = _admit(goal, graphs, inference_limit)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return GraphResult(False, 0, len(graphs), failure="invalid_weights")
    return _score(weights, goal, graphs, witnesses, inference_limit)


def evaluate_graph(
    programmer: FrozenProgrammer | bytes | None,
    goal: GraphGoal,
    graphs: tuple[Graph, ...],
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
    result = _score(generated.weights, goal, graphs, witnesses, inference_limit)
    return replace(result, generation=generated.generation)


def reference_rows() -> Matrix:
    """Generate a specialist that scores each candidate by its negated local violation count."""
    rows = []
    for assignment in ASSIGNMENTS:
        for label in assignment:
            # Score the change in node validity when its attribute bit changes from 0 to 1.
            rows.append((0, 1 + label, -1, 3 + label, 1))
        for u, v in EDGES:
            rows.append((-1, 5 + assignment[u] + assignment[v], 1))
        zeros = assignment.count(0)
        ones = assignment.count(1)
        rows.append((-NODE_COUNT, 1, zeros, 2, ones))
    return tuple(rows)


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))
