"""Public circuit grammar, specification encoding, and Boolean oracle."""

from dataclasses import dataclass

MAX_INPUTS = 4
MAX_GATES = 8
MAX_WIRES = MAX_INPUTS + MAX_GATES
GATE_NAMES = ("AND", "OR", "XOR", "NOT")
ENCODED_SIZE = 3 * MAX_GATES + 1


@dataclass(frozen=True)
class Gate:
    operation: str
    left: int
    right: int | None = None


@dataclass(frozen=True)
class Circuit:
    input_count: int
    gates: tuple[Gate, ...]
    output: int

    def __post_init__(self):
        if type(self.input_count) is not int or not 1 <= self.input_count <= MAX_INPUTS:
            raise ValueError(f"input count must be an integer in 1..{MAX_INPUTS}")
        if type(self.gates) is not tuple or len(self.gates) > MAX_GATES:
            raise ValueError(f"gates must be a tuple with at most {MAX_GATES} entries")
        for wire, gate in enumerate(self.gates, self.input_count):
            if type(gate) is not Gate or gate.operation not in GATE_NAMES:
                raise ValueError(f"invalid gate on wire {wire}")
            if gate.operation == "NOT":
                if gate.right is not None:
                    raise ValueError(f"NOT on wire {wire} takes one operand")
                operands = (gate.left,)
            else:
                operands = (gate.left, gate.right)
            if any(type(source) is not int or not 0 <= source < wire for source in operands):
                raise ValueError(f"operands on wire {wire} must reference earlier wires")
        if type(self.output) is not int or not 0 <= self.output < self.input_count + len(self.gates):
            raise ValueError("output must reference an input or gate wire")


def encode(circuit: Circuit) -> tuple[int, ...]:
    def fixed_wire(wire: int) -> int:
        return wire if wire < circuit.input_count else wire + MAX_INPUTS - circuit.input_count

    encoded = []
    for gate in circuit.gates:
        encoded.extend((
            GATE_NAMES.index(gate.operation) + 1,
            fixed_wire(gate.left),
            0 if gate.right is None else fixed_wire(gate.right),
        ))
    encoded.extend((0, 0, 0) * (MAX_GATES - len(circuit.gates)))
    encoded.append(fixed_wire(circuit.output))
    return tuple(encoded)


def oracle(circuit: Circuit, assignment: tuple[int, ...]) -> int:
    wires = list(assignment)
    for gate in circuit.gates:
        left = wires[gate.left]
        match gate.operation:
            case "AND":
                value = left & wires[gate.right]
            case "OR":
                value = left | wires[gate.right]
            case "XOR":
                value = left ^ wires[gate.right]
            case "NOT":
                value = 1 - left
        wires.append(value)
    return wires[circuit.output]
