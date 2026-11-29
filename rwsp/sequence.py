"""Sequence rules, the fixed specialist, and an analytical positive control."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from random import Random
from time import perf_counter_ns

from .circuit import ENCODED_SIZE
from .evaluator import AssignmentResult, StageMeasurement, TaskResult
from .neural import (
    FrozenProgrammer, InvalidProgrammer, ReLU, SparseAffine, affine, is_finite_number,
    relu, run, validate_programmer,
)

BITS = tuple(product((0, 1), repeat=8))
CLAUSE_BITS = tuple(product((0, 1), repeat=3))
WIDTHS = (8, 15, 7, 8, 1)
LAYER_SIZES = tuple((left + 1) * right for left, right in zip(WIDTHS, WIDTHS[1:]))
WEIGHT_COUNT = sum(LAYER_SIZES)
INFERENCE_WORK = WEIGHT_COUNT + sum(WIDTHS[1:-1]) + 1
GENERATION_WORK = 250_000
CONNECTIVES = ((0,), (1, 2, 3), (4,))
TIERS = ("one-count", "two-counts", "conditional")


@dataclass(frozen=True)
class Count:
    pattern: tuple[int, ...]
    comparison: int
    amount: int

    def matches(self, bits):
        size = len(self.pattern)
        hits = sum(bits[i:i + size] == self.pattern for i in range(9 - size))
        return (hits == self.amount, hits >= self.amount, hits <= self.amount)[self.comparison]


@dataclass(frozen=True)
class Rule:
    first: Count
    second: Count
    anchor_side: int
    anchor_bit: int
    connective: int

    def encoded(self):
        fields = []
        for clause in (self.first, self.second):
            fields.extend((len(clause.pattern), *clause.pattern, *([0] * (3 - len(clause.pattern))),
                           clause.comparison, clause.amount))
        fields.extend((self.anchor_side, self.anchor_bit, self.connective))
        return tuple(fields + [0] * (ENCODED_SIZE - len(fields)))

    @property
    def task_id(self):
        return "sequence-" + sha256(bytes(self.encoded())).hexdigest()

    @property
    def composition(self):
        first = (len(self.first.pattern), self.first.comparison)
        second = (len(self.second.pattern), self.second.comparison) if self.connective else None
        return self.connective, first, second, self.anchor_side

    @property
    def tier(self):
        return next(name for name, ops in zip(TIERS, CONNECTIVES, strict=True) if self.connective in ops)

    def predicates(self, bits):
        return self.first.matches(bits), self.second.matches(bits), bits[7 * self.anchor_side] == self.anchor_bit

    def truth_table(self):
        return tuple(combine(self.connective, *self.predicates(bits)) for bits in BITS)


def combine(operator, a, b, anchor):
    return int((a and anchor, a and b and anchor, (a or b) and anchor,
                (a != b) and anchor, a if anchor else b)[operator])


EXAMPLE = Rule(Count((1, 1), 0, 2), Count((0, 0), 1, 1), 1, 0, 0)


def draw(seed, *, per_tier, exclude=(), include=()):
    """Draw behavior- and composition-distinct rules with each active predicate observable."""
    rng = Random(seed)
    selected = list(include)
    seen_outputs = {rule.truth_table() for rule in (*exclude, *include)}
    seen_compositions = {rule.composition for rule in (*exclude, *include)}

    def count():
        size = rng.choice((2, 3))
        return Count(tuple(rng.randrange(2) for _ in range(size)), rng.randrange(3), rng.randint(1, 3))

    for tier, ops in zip(TIERS, CONNECTIVES, strict=True):
        remaining = per_tier - sum(rule.tier == tier for rule in selected)
        for _ in range(10_000):
            if remaining == 0:
                break
            rule = Rule(count(), count(), rng.randrange(2), rng.randrange(2), rng.choice(ops))
            if rule.composition in seen_compositions:
                continue
            predicates = tuple(map(rule.predicates, BITS))
            table = tuple(combine(rule.connective, *values) for values in predicates)
            if table in seen_outputs or not 8 <= sum(table) <= len(BITS) - 8:
                continue
            observed = set(predicates)
            active = (0, 1, 2) if rule.connective else (0, 2)
            for index in active:
                if not any(combine(rule.connective, *values) != combine(rule.connective, *other)
                           and other in observed
                           for values in observed
                           for other in (values[:index] + (not values[index],) + values[index + 1:],)):
                    break
            else:
                selected.append(rule)
                seen_outputs.add(table)
                seen_compositions.add(rule.composition)
                remaining -= 1
        if remaining:
            raise ValueError(f"could not draw enough {tier} rules")
    return tuple(selected)


def evaluate_sequence(programmer, rule, *, generation_limit=GENERATION_WORK,
                      inference_limit=INFERENCE_WORK, weight_rule=None):
    def failed(reason, generation=None):
        return TaskResult(False, 0, len(BITS), None, (), failure=reason, generation=generation)

    if programmer is None:
        return failed("missing_artifact")
    try:
        frozen, work = validate_programmer(programmer)
    except InvalidProgrammer:
        return failed("invalid_artifact")
    if work > generation_limit:
        return failed("generation_budget")
    started = perf_counter_ns()
    weights = run(frozen, (weight_rule or rule).encoded())
    generation = StageMeasurement(work, generation_limit, perf_counter_ns() - started)
    if len(weights) != WEIGHT_COUNT or not all(map(is_finite_number, weights)):
        return failed("invalid_weights", generation)
    if INFERENCE_WORK > inference_limit:
        return failed("inference_budget", generation)

    layers = []
    offset = 0
    for width, size in zip(WIDTHS[:-1], LAYER_SIZES, strict=True):
        row_width = width + 1
        layers.append(tuple(weights[i:i + row_width] for i in range(offset, offset + size, row_width)))
        offset += size

    assignments = []
    for bits, expected in zip(BITS, rule.truth_table(), strict=True):
        started = perf_counter_ns()
        values = bits
        observed = None
        for index, rows in enumerate(layers):
            values = affine(rows, values)
            if not all(map(is_finite_number, values)):
                break
            if index < len(layers) - 1:
                values = relu(values)
        else:
            observed = int(values[0] >= 0.5)
        elapsed = perf_counter_ns() - started
        assignments.append(AssignmentResult(bits, expected, observed,
                                            StageMeasurement(INFERENCE_WORK, inference_limit, elapsed)))
    mismatches = [row.assignment for row in assignments if row.expected != row.observed]
    return TaskResult(not mismatches, len(BITS) - len(mismatches), len(BITS),
                      mismatches[0] if mismatches else None, tuple(assignments), True,
                      "behavior_mismatch" if mismatches else None, generation)


def reference_programmer():
    """Compile pattern detectors, count comparisons, and Boolean readout inside B."""
    basis = [(0, col, 1) for col in range(15)]
    hinge_columns = {}
    for col, maximum in ((4, 2), (10, 2), (14, 4)):
        for point in range(-1, maximum + 2):
            hinge_columns[col, point] = len(basis)
            basis.append((-point, col, 1))
    product_column = len(basis)
    basis.append((-1, 12, 1, 13, 1))
    rows = []

    def emit(bias=0, *terms):
        coefficients = {}
        for col, value in terms:
            coefficients[col] = coefficients.get(col, 0) + value
        rows.append((bias, *(term for col in sorted(coefficients) if coefficients[col]
                             for term in (col, coefficients[col]))))

    def selector(col, integer, coefficient=1):
        return tuple((hinge_columns[col, integer + delta], coefficient * value)
                     for delta, value in ((-1, 1), (0, -2), (1, 1)))

    # C layer 1. One window match per row. A length-three window past the end is disabled.
    for base in (0, 6):
        for start in range(7):
            for wire in range(8):
                if wire == start:
                    emit(-1, (base + 1, 2))
                elif wire == start + 1:
                    emit(-1, (base + 2, 2))
                elif wire == start + 2:
                    emit(2, (base, -1), (base + 3, 2))
                else:
                    emit()
            bias = [(base + bit, -1) for bit in (1, 2, 3)]
            if start == 6:
                bias.append((base, -1))
            emit(3 if start == 6 else 1, *bias)
    emit(-1, (13, 2), (12, 1), (product_column, -2))
    for _ in range(6):
        emit()
    emit(0, (12, -1), (product_column, 2))
    emit(1, (13, -1))

    # C layer 2. Three hinges around each count threshold and the anchor bit.
    for start, threshold in ((0, 5), (7, 11)):
        for shift in (1, 0, -1):
            for col in range(15):
                emit(int(start <= col < start + 7))
            emit(shift, (threshold, -1))
    for col in range(15):
        emit(int(col == 14))
    emit()

    # C layer 3. Convert the hinge triplets into comparator bits and form Boolean minterms.
    for a, b, anchor in CLAUSE_BITS:
        for flag, mode in ((a, 4), (b, 10)):
            sign = 2 * flag - 1
            for weights in ((1, 1, 0), (-2, -1, -1), (1, 0, 1)):
                emit(0, *(term for op, weight in enumerate(weights) for term in selector(mode, op, sign * weight)))
        emit(2 * anchor - 1)
        emit(1 - a - b - anchor, *selector(4, 2, 2 * a - 1), *selector(10, 2, 2 * b - 1))

    # C layer 4. Select the connective's truth function of the three computed predicates.
    for a, b, anchor in CLAUSE_BITS:
        emit(0, *(term for op in range(5) if combine(op, a, b, anchor) for term in selector(14, op)))
    emit()
    assert len(rows) == WEIGHT_COUNT
    return FrozenProgrammer((SparseAffine(tuple(basis)), ReLU(), SparseAffine(tuple(rows))))


def zero_programmer():
    return FrozenProgrammer((SparseAffine(((0,),) * WEIGHT_COUNT),))
