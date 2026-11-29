"""Expand bounded numeric row templates during strict construction."""

import json
from operator import add, mul, sub

from .neural import ARTIFACT_FORMAT, MAX_ARTIFACT_BYTES, MAX_LAYER_WIDTH, MAX_LAYERS, is_finite_number

MAX_COMPILE_STEPS = 1_000_000
MAX_EXPRESSION_DEPTH = 16
INDEX_NAMES = ("i0", "i1", "i2", "i3")
OPERATORS = {"+": add, "-": sub, "*": mul}


def compile_rows(program: dict) -> dict:
    """Expand source into a literal artifact, using only fixed arithmetic and repetition."""
    steps = MAX_COMPILE_STEPS
    row_bytes = 0

    def step():
        nonlocal steps
        steps -= 1
        if steps < 0:
            raise ValueError("row program exceeds the compilation work limit")

    def number(expr, indices, depth=0):
        step()
        if depth > MAX_EXPRESSION_DEPTH:
            raise ValueError("row expression exceeds the depth limit")
        if is_finite_number(expr):
            return expr
        if type(expr) is str and expr in INDEX_NAMES[:len(indices)]:
            return indices[INDEX_NAMES.index(expr)]
        if type(expr) is list and len(expr) == 3 and type(expr[0]) is str and expr[0] in OPERATORS:
            op, left, right = expr
            value = OPERATORS[op](number(left, indices, depth + 1), number(right, indices, depth + 1))
            if is_finite_number(value):
                return value
        raise ValueError("invalid numeric row expression")

    def expand(entries, rows, indices=()):
        nonlocal row_bytes
        if type(entries) is not list or not entries:
            raise ValueError("expected a nonempty row list")
        for entry in entries:
            step()
            if type(entry) is list and len(entry) <= 2 * MAX_LAYER_WIDTH + 1 and len(rows) < MAX_LAYER_WIDTH:
                row = [number(expr, indices) for expr in entry]
                row_bytes += len(json.dumps(row, separators=(",", ":"))) + 1
                if row_bytes > MAX_ARTIFACT_BYTES:
                    raise ValueError("expanded rows exceed the artifact byte limit")
                rows.append(row)
            elif type(entry) is dict and entry.keys() == {"repeat", "rows"}:
                count = entry["repeat"]
                if len(indices) >= len(INDEX_NAMES) or type(count) is not int or not 1 <= count <= MAX_LAYER_WIDTH:
                    raise ValueError("invalid row repetition")
                for index in range(count):
                    expand(entry["rows"], rows, (*indices, index))
            else:
                raise ValueError("invalid row or too many expanded rows")

    if program.keys() != {"format", "layers"} or program["format"] != ARTIFACT_FORMAT:
        raise ValueError("expected an artifact-shaped row program")
    if type(program["layers"]) is not list or not 1 <= len(program["layers"]) <= MAX_LAYERS:
        raise ValueError("invalid layer list")
    layers = []
    for layer in program["layers"]:
        if type(layer) is not dict:
            raise ValueError("invalid layer")
        if layer == {"op": "relu"}:
            layers.append(layer)
            continue
        if layer.keys() != {"op", "rows"} or layer["op"] not in ("affine", "sparse_affine"):
            raise ValueError("invalid layer")
        rows = []
        expand(layer["rows"], rows)
        layers.append({"op": layer["op"], "rows": rows})
    return {"format": ARTIFACT_FORMAT, "layers": layers}
