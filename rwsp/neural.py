"""Feed-forward tensor operations for frozen neural programmers."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from .circuit import ENCODED_SIZE

type Vector = tuple[float, ...]
type Matrix = tuple[Vector, ...]

ARTIFACT_FORMAT = "rwsp-neural-v1"
MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
MAX_LAYERS = 32
MAX_LAYER_WIDTH = 4096
MAX_GRAPH_WORK = 1_000_000


class InvalidProgrammer(ValueError):
    """The submission is outside the supported artifact format."""


def is_finite_number(value: object) -> bool:
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def dot(weights: Vector, values: Sequence[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, values, strict=True))


def affine(rows: Matrix, values: Vector) -> Vector:
    return tuple(dot(row[:-1], values) + row[-1] for row in rows)


def relu(values: Vector) -> Vector:
    return tuple(max(value, 0.0) for value in values)


@dataclass(frozen=True, slots=True)
class Affine:
    rows: Matrix


@dataclass(frozen=True, slots=True)
class SparseAffine:
    rows: Matrix


@dataclass(frozen=True, slots=True)
class ReLU:
    pass


@dataclass(frozen=True, slots=True)
class FrozenProgrammer:
    layers: tuple[Affine | SparseAffine | ReLU, ...]


def programmer_document(programmer: FrozenProgrammer) -> dict:
    """Represent a native graph with the same layer names and rows as the artifact."""
    layers = []
    for layer in programmer.layers:
        match layer:
            case Affine(rows):
                layers.append({"op": "affine", "rows": rows})
            case SparseAffine(rows):
                layers.append({"op": "sparse_affine", "rows": rows})
            case ReLU():
                layers.append({"op": "relu"})
            case _:
                raise InvalidProgrammer("unsupported neural layer")
    return {"format": ARTIFACT_FORMAT, "layers": layers}


def dump_programmer(programmer: FrozenProgrammer) -> bytes:
    """Serialize a native graph to a loadable frozen artifact."""
    validate_programmer(programmer)
    data = json.dumps(programmer_document(programmer), separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(data) > MAX_ARTIFACT_BYTES:
        raise InvalidProgrammer("artifact exceeds the byte limit")
    return data


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode JSON objects without silently overwriting duplicate names."""
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise InvalidProgrammer("artifact fields must be unique")
        fields[key] = value
    return fields


def _parse_integer(token: str) -> int:
    if len(token) > 310:
        raise InvalidProgrammer("integer exceeds the finite weight range")
    return int(token)


def _parse_programmer(data: bytes) -> tuple[FrozenProgrammer, int]:
    if len(data) > MAX_ARTIFACT_BYTES:
        raise InvalidProgrammer("artifact exceeds the byte limit")
    try:
        document = json.loads(
            data.decode("utf-8"), object_pairs_hook=unique_fields, parse_int=_parse_integer,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise InvalidProgrammer("expected a UTF-8 JSON artifact") from error
    if (
        type(document) is not dict
        or document.keys() != {"format", "layers"}
        or document["format"] != ARTIFACT_FORMAT
        or type(document["layers"]) is not list
        or not 1 <= len(document["layers"]) <= MAX_LAYERS
    ):
        raise InvalidProgrammer("expected a supported format and a bounded layer list")

    layers = []
    width = ENCODED_SIZE
    work = 0
    for layer in document["layers"]:
        if type(layer) is not dict:
            raise InvalidProgrammer("expected a neural layer object")
        op = layer.get("op")
        if op == "relu" and layer.keys() == {"op"}:
            work += width
            layers.append(ReLU())
        elif (op == "affine" or op == "sparse_affine") and layer.keys() == {"op", "rows"}:
            rows = layer["rows"]
            sparse = op == "sparse_affine"
            work = _affine_work(rows, width, work, sparse=sparse, container=list)
            layer_type = SparseAffine if sparse else Affine
            layers.append(layer_type(tuple(map(tuple, rows))))
            width = len(rows)
        else:
            raise InvalidProgrammer("unsupported neural layer or fields")
        if work > MAX_GRAPH_WORK:
            raise InvalidProgrammer("graph exceeds the work bound")
    return FrozenProgrammer(tuple(layers)), work


def load_programmer(data: bytes) -> FrozenProgrammer:
    """Freeze an approved graph from UTF-8 JSON bytes."""
    if type(data) is not bytes:
        raise InvalidProgrammer("expected artifact bytes")
    return validate_programmer(data)[0]


def validate_programmer(programmer: FrozenProgrammer | bytes) -> tuple[FrozenProgrammer, int]:
    """Validate the graph and determine its scalar work before execution."""
    if type(programmer) is bytes:
        return _parse_programmer(programmer)
    if (
        type(programmer) is not FrozenProgrammer
        or type(programmer.layers) is not tuple
        or not 1 <= len(programmer.layers) <= MAX_LAYERS
    ):
        raise InvalidProgrammer("expected a frozen programmer with a bounded layer list")

    width = ENCODED_SIZE
    work = 0
    for layer in programmer.layers:
        layer_type = type(layer)
        if layer_type is ReLU:
            work += width
        elif layer_type is Affine or layer_type is SparseAffine:
            work = _affine_work(
                layer.rows, width, work, sparse=layer_type is SparseAffine, container=tuple,
            )
            width = len(layer.rows)
        else:
            raise InvalidProgrammer("unsupported neural layer")
        if work > MAX_GRAPH_WORK:
            raise InvalidProgrammer("graph exceeds the work bound")
    return programmer, work


def _affine_work(
    rows: Sequence[Sequence[float]],
    width: int,
    work: int,
    *,
    sparse: bool,
    container: type,
) -> int:
    if type(rows) is not container or not 1 <= len(rows) <= MAX_LAYER_WIDTH:
        raise InvalidProgrammer("invalid affine shape")
    for row in rows:
        if type(row) is not container:
            raise InvalidProgrammer("invalid affine row")
        work += _row_work(row, width, sparse=sparse)
        if work > MAX_GRAPH_WORK:
            raise InvalidProgrammer("graph exceeds the work bound")
    return work


def _row_work(row: Sequence[float], width: int, *, sparse: bool) -> int:
    if not sparse:
        if len(row) != width + 1 or not all(map(is_finite_number, row)):
            raise InvalidProgrammer("invalid dense affine row")
        return len(row)

    if not 1 <= len(row) <= 2 * width + 1 or len(row) % 2 == 0:
        raise InvalidProgrammer("invalid sparse affine row shape")
    if not is_finite_number(row[0]):
        raise InvalidProgrammer("invalid sparse affine bias")
    previous = -1
    for index, coefficient in zip(row[1::2], row[2::2], strict=True):
        if (
            type(index) is not int
            or not previous < index < width
            or not is_finite_number(coefficient)
        ):
            raise InvalidProgrammer("invalid sparse affine coefficient or column")
        previous = index
    return (len(row) + 1) // 2


def run(programmer: FrozenProgrammer, encoded: Vector) -> Vector:
    """Execute a validated programmer on one encoded task specification."""
    values = tuple(map(float, encoded))
    for layer in programmer.layers:
        match layer:
            case Affine(rows):
                values = affine(rows, values)
            case SparseAffine(rows):
                values = tuple(
                    sum((
                        coefficient * values[index]
                        for index, coefficient in zip(row[1::2], row[2::2], strict=True)
                    ), 0.0) + row[0]
                    for row in rows
                )
            case ReLU():
                values = relu(values)
            case _:
                raise ValueError("unsupported neural layer")
    return values
