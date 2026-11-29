"""Feed-forward tensor operations for frozen neural programmers."""

from collections.abc import Sequence
from dataclasses import dataclass

type Vector = tuple[float, ...]
type Matrix = tuple[Vector, ...]


def dot(weights: Vector, values: Sequence[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, values, strict=True))


def affine(rows: Matrix, values: Vector) -> Vector:
    return tuple(dot(row[:-1], values) + row[-1] for row in rows)


def relu(values: Vector) -> Vector:
    return tuple(max(value, 0) for value in values)


@dataclass(frozen=True)
class Affine:
    rows: Matrix


@dataclass(frozen=True)
class ReLU:
    pass


@dataclass(frozen=True)
class FrozenProgrammer:
    layers: tuple[Affine | ReLU, ...]


def run(programmer: FrozenProgrammer, encoded: Vector) -> Vector:
    values = encoded
    for layer in programmer.layers:
        match layer:
            case Affine(rows):
                values = affine(rows, values)
            case ReLU():
                values = relu(values)
            case _:
                raise ValueError("unsupported neural layer")
    return values
