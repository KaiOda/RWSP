"""Graph labeling with global quotas in the v2 task contract."""

from dataclasses import dataclass

from .benchmark import GRAPH, TaskEnvelope
from .graph import (
    ASSIGNMENTS, INFERENCE_WORK, NODE_COUNT, ROW_WIDTH, WEIGHT_COUNT, Graph, GraphGoal, evaluate_graph, graph_matches,
    reference_rows as local_reference_rows, score_graph, solve_graph,
)
from .neural import FrozenProgrammer, Matrix, SparseAffine

FAMILY_VERSION = "rwsp-graph-labeling-v2"

__all__ = (
    "FAMILY_VERSION", "INFERENCE_WORK", "WEIGHT_COUNT", "Graph", "GraphConstraintGoal", "evaluate_graph",
    "graph_matches", "reference_programmer", "reference_rows", "score_graph", "solve_graph",
)


@dataclass(frozen=True)
class GraphConstraintGoal(GraphGoal):
    ones_quota: tuple[int, int]

    def __post_init__(self):
        super().__post_init__()
        if (
            type(self.ones_quota) is not tuple or len(self.ones_quota) != 2
            or any(type(bound) is not int for bound in self.ones_quota)
            or not 0 <= self.ones_quota[0] <= self.ones_quota[1] <= NODE_COUNT
        ):
            raise ValueError(f"ones quota requires inclusive bounds from 0 to {NODE_COUNT}")

    @property
    def ones_bounds(self) -> tuple[int, int]:
        return self.ones_quota

    def envelope(self) -> TaskEnvelope:
        minimum, maximum = self.ones_quota
        allowed_counts = tuple(int(minimum <= count <= maximum) for count in range(NODE_COUNT + 1))
        return TaskEnvelope(GRAPH, (*super().envelope().goal, 1, *allowed_counts))


def reference_rows() -> Matrix:
    """Emit the graph specialist weights as sparse affine rows over the shared envelope."""
    rows = list(local_reference_rows())
    for index, assignment in enumerate(ASSIGNMENTS, 1):
        bias = index * ROW_WIDTH - 1
        rows[bias] = (*rows[bias], 8, -1, 9 + sum(assignment), 1)
    return tuple(rows)


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))
