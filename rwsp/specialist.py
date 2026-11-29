"""Fixed specialist architecture and generated parameter layout."""

from dataclasses import dataclass
from math import isfinite

from .circuit import MAX_GATES, MAX_INPUTS, MAX_WIRES
from .neural import Matrix, Vector, affine, dot, is_finite_number, relu

GATE_WEIGHT_COUNT = 2 * MAX_WIRES + 6 + 2
SPECIALIST_WEIGHT_COUNT = MAX_GATES * GATE_WEIGHT_COUNT + MAX_WIRES
SPECIALIST_INFERENCE_WORK = SPECIALIST_WEIGHT_COUNT + 2 * MAX_GATES + 1


@dataclass(frozen=True)
class GateWeights:
    routing: Matrix
    hidden: Matrix
    combine: Vector


@dataclass(frozen=True)
class SpecialistWeights:
    gates: tuple[GateWeights, ...]
    readout: Vector


def pack(values: Vector) -> SpecialistWeights:
    if (
        (type(values) is not tuple and type(values) is not list)
        or len(values) != SPECIALIST_WEIGHT_COUNT
        or not all(map(is_finite_number, values))
    ):
        raise ValueError(f"specialist requires {SPECIALIST_WEIGHT_COUNT} finite weights")
    values = tuple(map(float, values))
    gates = []
    for gate_index in range(MAX_GATES):
        start = gate_index * GATE_WEIGHT_COUNT
        left_end = start + MAX_WIRES
        right_end = left_end + MAX_WIRES
        hidden_end = right_end + 6
        gates.append(GateWeights(
            routing=(values[start:left_end], values[left_end:right_end]),
            hidden=(values[right_end:right_end + 3], values[right_end + 3:hidden_end]),
            combine=values[hidden_end:start + GATE_WEIGHT_COUNT],
        ))
    return SpecialistWeights(tuple(gates), values[-MAX_WIRES:])


def predict(weights: SpecialistWeights, assignment: tuple[int, ...]) -> int:
    signals = list(assignment) + [0] * (MAX_WIRES - len(assignment))
    for wire, gate in enumerate(weights.gates, MAX_INPUTS):
        operands = tuple(dot(route, signals) for route in gate.routing)
        hidden = relu(affine(gate.hidden, operands))
        signals[wire] = dot(gate.combine, hidden)
    output = dot(weights.readout, signals)
    if not isfinite(output):
        raise ValueError("specialist output must be finite")
    return int(output >= 0.5)
