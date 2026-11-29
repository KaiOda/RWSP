"""Development circuit and an analytically constructed neural programmer."""

from .circuit import ENCODED_SIZE, GATE_NAMES, MAX_GATES, MAX_WIRES, Circuit, Gate
from .neural import Affine, FrozenProgrammer, ReLU, Vector

PUBLIC_CIRCUIT = Circuit(
    input_count=4,
    gates=(Gate("AND", 0, 1), Gate("AND", 4, 2), Gate("AND", 5, 3)),
    output=6,
)

# Each template is two affine ReLU rows followed by two output coefficients.
GATE_TEMPLATES = {
    "AND": (1, 1, -1, 0, 0, 0, 1, 0),
    "OR": (1, 1, 0, 1, 1, -1, 1, -1),
    "XOR": (1, 1, 0, 1, 1, -1, 1, -2),
    "NOT": (-1, 0, 1, 0, 0, 0, 1, 0),
}


def human_engineered_programmer() -> FrozenProgrammer:
    projection = []
    for field in range(ENCODED_SIZE):
        for knot in range(-1, MAX_WIRES + 1):
            row = [0] * ENCODED_SIZE
            row[field] = 1
            projection.append((*row, -knot))

    hinges = MAX_WIRES + 2
    hidden_width = ENCODED_SIZE * hinges
    output = []

    def emit(field: int, coefficients: Vector):
        row = [0] * (hidden_width + 1)
        offset = field * hinges
        # Three adjacent hinges form an indicator at each possible integer input.
        for index, value in enumerate(coefficients):
            row[offset + index] += value
            row[offset + index + 1] -= 2 * value
            row[offset + index + 2] += value
        output.append(tuple(row))

    def emit_selector(field: int):
        for wire in range(MAX_WIRES):
            emit(field, tuple(int(candidate == wire) for candidate in range(MAX_WIRES)))

    templates = tuple(GATE_TEMPLATES[name] for name in GATE_NAMES)
    for gate in range(MAX_GATES):
        field = 3 * gate
        emit_selector(field + 1)
        emit_selector(field + 2)
        for coefficients in zip(*templates, strict=True):
            emit(field, (0, *coefficients))
    emit_selector(ENCODED_SIZE - 1)

    return FrozenProgrammer((Affine(tuple(projection)), ReLU(), Affine(tuple(output))))
