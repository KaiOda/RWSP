"""Five-job resource planning with a fixed recurrent specialist."""

import json
from dataclasses import replace
from functools import cache
from hashlib import sha256
from itertools import permutations, product
from math import isfinite
from random import Random
from time import perf_counter_ns

from .benchmark import PLANNING, generate_weights, validate_weights
from .circuit import ENCODED_SIZE
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .hard_planning import (
    FAMILY_MARKER, HORIZON, JOBS, MAX_COST, MAX_DURATION, MAX_REWARD, OBSERVATION_WIDTH, PENALTY,
    PRECEDENCE_PAIRS, STOP, PlanningGoal, Scenario, _State, _check_rollout, certify_planning,
    greedy_plan, observation, optimal_reward, score_plan,
)
from .neural import FrozenProgrammer, Matrix, ReLU, SparseAffine, Vector, affine, relu
from .planning import PlanningInstanceResult, PlanningResult


FAMILY_VERSION = "rwsp-resource-planning-v7"
_TICKS = 192
_SHAPES = {
    "embedding": (0, 10), "L": (7, 3), "M0": (5, 5), "M1": (5, 5), "M2": (5, 5),
    "X": (12, 7), "K": (7, 1), "M3": (5, 5), "Y": (26, 2),
    "G0": (14, 2), "G1": (16, 3), "G2": (19, 4), "U0": (34, 8), "U1": (12, 4),
    "readout": (12, 1), "stop": (9, 1),
}
_STARTS = {}
WEIGHT_COUNT = 0
for _name, (_inputs, _outputs) in _SHAPES.items():
    _STARTS[_name] = WEIGHT_COUNT
    WEIGHT_COUNT += (_inputs + 1) * _outputs

_SHARED = {"L", "X", "K", "Y", "U0", "U1"}
_ACTIVATED = {"X", "Y", "G0", "G1", "U0"}
_TICK_WORK = sum(
    (inputs + 1 + (name in _ACTIVATED)) * outputs * (STOP if name in _SHARED else 1)
    for name, (inputs, outputs) in _SHAPES.items() if name not in ("embedding", "readout", "stop")
) + (STOP - 1) * (7 + 2)
_INITIALIZATION_WORK = 2 * STOP + _TICKS * _TICK_WORK + 4 * (STOP - 1)
_DECISION_WORK = STOP * 13 + 10 + STOP
INFERENCE_WORK = _INITIALIZATION_WORK + HORIZON * _DECISION_WORK

FAMILY_INSTRUCTIONS = f"""The {ENCODED_SIZE}-scalar envelope contains family ID {PLANNING}, five costs (1 through
{MAX_COST}), five deadlines (1 through {STOP * MAX_DURATION}), total resource cap (0 through {STOP * MAX_COST}),
twelve binary precedence bits, and marker {FAMILY_MARKER}. The bits represent required
predecessor/successor pairs in this order: {PRECEDENCE_PAIRS}.

C observes {OBSERVATION_WIDTH} scalars: time, spending, five completed bits, five durations (1 through
{MAX_DURATION}), and five rewards (1 through {MAX_REWARD}). Jobs are in ascending ID order. Dispatch
requires an unfinished job, all required predecessors complete, the job's completion
time at or before its deadline, and cumulative spending within the cap. Dispatch
completes a job atomically and updates the observation. C chooses the greatest logit,
breaking ties by smallest action ID. Outputs 0 through 4 dispatch that job and output
{STOP} stops. Maximize total reward and stop by decision {HORIZON}, including stop. All
legal maximizers pass.

Each instance starts with four zero local state channels x per job and three zero
global state channels z. The embedding block provides two scalars e_i per job in job
order. Each of {_TICKS} ticks uses the initial observation. Let o_i concatenate that
job's completed bit, duration and reward, and let g be (time, spending). All input
lists below concatenate their components in the stated order. Each affine block
is linear unless followed by ReLU. Job blocks share their weights across jobs.

1. Let a_i = concat(x_i, o_i). Apply L to each a_i, then apply M0, M1 and M2 to
   the first, second and third channels of L across all jobs in job order, respectively.
   Let b_i = concat(a_i, M0[i], M1[i], M2[i], e_i).
2. X followed by ReLU takes b_i. K takes X_i. M3 takes the K scalars in job order.
   Y followed by ReLU takes concat(a_i, e_i, X_i, M3[i], sum_X, g), where sum_X
   sums X across jobs by channel. Sum Y across jobs by channel to get sum_Y.
3. Let c = concat(z, g, sum_X, sum_Y). G0 followed by ReLU takes c. G1 followed
   by ReLU takes concat(c, G0). G2 takes concat(c, G0, G1). Its first three
   outputs replace z after the tick.
4. U0 followed by ReLU takes concat(b_i, X_i, Y_i, sum_Y, old z, G0, G2, g).
   U1 takes concat(old x_i, U0_i) and replaces x_i.

After the last tick, C retains x and z for all decisions and sums x across jobs by
channel. For each decision, o_i and g come from the current observation. Readout
takes concat(x_i, o_i, z, g) to produce the dispatch logit for job i. Stop takes
concat(sum_x, z, g) to produce the stop logit.

B emits {WEIGHT_COUNT} weights in this block order and with these (input, output)
dimensions: {tuple(_SHAPES.items())}. Each affine block consists of rows in output
order, with the input coefficients in their stated order followed by the bias.
The embedding rows each contain only a bias. Nonfinite activations fail inference.
Initialization costs {_INITIALIZATION_WORK} work units and each decision costs
{_DECISION_WORK}, with an upper bound of {INFERENCE_WORK} per instance.
"""


def _pack(weights: Vector) -> dict[str, Matrix]:
    packed = {}
    for name, (columns, rows) in _SHAPES.items():
        width = columns + 1
        start = _STARTS[name]
        packed[name] = tuple(weights[index:index + width] for index in range(start, start + width * rows, width))
    return packed


def _finite(values: Vector) -> Vector:
    if not all(map(isfinite, values)):
        raise ValueError("nonfinite planning specialist activation")
    return values


def _step(weights: dict[str, Matrix], name: str, values: Vector) -> Vector:
    result = _finite(affine(weights[name], values))
    return relu(result) if name in _ACTIVATED else result


def _pool(rows: Matrix) -> Vector:
    return _finite(tuple(map(sum, zip(*rows, strict=True))))


def _local_observations(observed: Vector) -> Matrix:
    return tuple(zip(observed[2:2 + STOP], observed[2 + STOP:2 + 2 * STOP], observed[2 + 2 * STOP:], strict=True))


def _initialize(weights: dict[str, Matrix], observed: Vector) -> tuple[Matrix, Vector, Vector]:
    environment = observed[:2]
    observations = _local_observations(observed)
    embeddings = tuple(weights["embedding"][2 * i] + weights["embedding"][2 * i + 1] for i in JOBS)
    x, z = ((0, 0, 0, 0),) * STOP, (0, 0, 0)
    for _ in range(_TICKS):
        local = tuple(state + obs for state, obs in zip(x, observations, strict=True))
        projected = tuple(_step(weights, "L", row) for row in local)
        mixed = tuple(_step(weights, name, column) for name, column in
                      zip(("M0", "M1", "M2"), zip(*projected, strict=True), strict=True))
        base = tuple(a + b + c for a, b, c in zip(local, zip(*mixed, strict=True), embeddings, strict=True))
        hidden = tuple(_step(weights, "X", row) for row in base)
        gathered = _pool(hidden)
        cross_jobs = _step(weights, "M3", tuple(_step(weights, "K", row)[0] for row in hidden))
        choices = tuple(_step(weights, "Y", a + b + c + (d,) + gathered + environment)
                        for a, b, c, d in zip(local, embeddings, hidden, cross_jobs, strict=True))
        chosen = _pool(choices)
        context = z + environment + gathered + chosen
        g0 = _step(weights, "G0", context)
        g1 = _step(weights, "G1", context + g0)
        g2 = _step(weights, "G2", context + g0 + g1)
        updates = tuple(_step(weights, "U0", a + b + c + chosen + z + g0 + g2 + environment)
                        for a, b, c in zip(base, hidden, choices, strict=True))
        x = tuple(_step(weights, "U1", state + update) for state, update in zip(x, updates, strict=True))
        z = g2[:3]
    return x, z, _pool(x)


def _decision(weights: dict[str, Matrix], x: Matrix, z: Vector, sum_x: Vector, observed: Vector) -> int:
    environment = observed[:2]
    logits = tuple(_step(weights, "readout", state + obs + z + environment)[0]
                   for state, obs in zip(x, _local_observations(observed), strict=True))
    stop = _step(weights, "stop", sum_x + z + environment)[0]
    return max(range(HORIZON), key=(*logits, stop).__getitem__)


def _rollout(
    weights: dict[str, Matrix], goal: PlanningGoal, scenario: Scenario, limit: int, horizon: int,
) -> PlanningInstanceResult:
    optimum = optimal_reward(goal, scenario)
    state = _State(goal, scenario)
    actions = []
    work = elapsed = 0
    terminated = False
    failure = "inference_budget"
    if _INITIALIZATION_WORK <= limit:
        work = _INITIALIZATION_WORK
        started = perf_counter_ns()
        try:
            x, z, sum_x = _initialize(weights, observation(scenario))
        except ValueError:
            failure = "invalid_inference"
        else:
            failure = "horizon"
        elapsed = perf_counter_ns() - started

    if failure == "horizon":
        for _ in range(horizon):
            if work + _DECISION_WORK > limit:
                failure = "inference_budget"
                break
            observed = observation(scenario, time=state.time, spent=state.spent, done=state.done)
            started = perf_counter_ns()
            try:
                action = _decision(weights, x, z, sum_x, observed)
            except ValueError:
                failure = "invalid_inference"
                break
            finally:
                work += _DECISION_WORK
                elapsed += perf_counter_ns() - started
            actions.append(action)
            if action == STOP:
                terminated = True
                failure = None if state.objective == optimum else "suboptimal"
                break
            if not state.can_dispatch(action):
                failure = "illegal_action"
                break
            state.dispatch(action)

    return PlanningInstanceResult(
        scenario.instance_id, tuple(actions), state.objective, optimum, optimum - state.objective, terminated,
        StageMeasurement(work, limit, elapsed), failure,
    )


def _check_inputs(goal: PlanningGoal, scenarios: tuple[Scenario, ...], inference_limit: int, horizon: int) -> None:
    if not isinstance(goal, PlanningGoal):
        raise ValueError("planning requires a planning goal")
    if type(scenarios) not in (tuple, list) or not all(isinstance(case, Scenario) for case in scenarios):
        raise ValueError("planning scenarios must contain valid scenario objects")
    _check_rollout(scenarios, inference_limit, horizon)


def score_planning(
    values: object,
    goal: PlanningGoal,
    scenarios: tuple[Scenario, ...],
    *,
    inference_limit: int = INFERENCE_WORK,
    horizon: int = HORIZON,
) -> PlanningResult:
    _check_inputs(goal, scenarios, inference_limit, horizon)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return PlanningResult(False, 0, len(scenarios), failure="invalid_weights")
    packed = _pack(weights)
    results = tuple(_rollout(packed, goal, scenario, inference_limit, horizon) for scenario in scenarios)
    correct = sum(result.failure is None for result in results)
    return PlanningResult(
        correct == len(scenarios), correct, len(scenarios), results, generation_success=True,
        failure=next((result.failure for result in results if result.failure is not None), None),
        weights_sha256=sha256(json.dumps(weights, separators=(",", ":")).encode("ascii")).hexdigest(),
    )


def evaluate_planning(
    programmer: FrozenProgrammer | bytes | None,
    goal: PlanningGoal,
    scenarios: tuple[Scenario, ...],
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int = INFERENCE_WORK,
    horizon: int = HORIZON,
    output_width: int | None = None,
) -> PlanningResult:
    _check_inputs(goal, scenarios, inference_limit, horizon)
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return PlanningResult(False, 0, len(scenarios), failure=generated.failure, generation=generated.generation)
    result = score_planning(generated.weights, goal, scenarios, inference_limit=inference_limit, horizon=horizon)
    return replace(result, generation=generated.generation)


def _weight_index(name: str, row: int, column: int) -> int:
    return _STARTS[name] + row * (_SHAPES[name][0] + 1) + column


def _reference_weights() -> list[float]:
    """Generate the constant part of B's exact subset and backward scheduling recurrence."""
    weights = [0] * WEIGHT_COUNT

    def row(name, index, bias, *terms):
        weights[_weight_index(name, index, _SHAPES[name][0])] = bias
        for column, value in terms:
            weights[_weight_index(name, index, column)] += value

    # Local state holds the subset counter, remaining membership, removal rank, and best rank.
    row("L", 0, 0, (1, 1))
    row("L", 1, 1, (0, -1), (4, -1))
    row("L", 2, 0, (0, 1))
    for job in JOBS:
        row("M2", job, -job, *((previous, 1) for previous in range(job)))
    row("X", 0, -MAX_DURATION, (5, 1), (1, MAX_DURATION))
    row("X", 1, -MAX_COST, (10, 1), (0, MAX_COST))
    row("X", 2, -MAX_REWARD, (6, 1), (0, MAX_REWARD))
    row("X", 3, 0, (1, 1), (7, -1))
    row("X", 4, -1, (0, 1), (4, 1))
    row("X", 5, -STOP, (8, 1), (0, STOP))
    row("X", 6, 0, (1, 1))
    row("K", 0, 0, (3, 1))

    # Moving the latest-deadline sink to the end of a feasible order only advances other jobs.
    row("Y", 0, 0, (12, 1), (16, -1))
    max_finish = 2 * STOP * MAX_DURATION
    row("Y", 1, -max_finish, (8, -1), (12, max_finish), (16, -max_finish), (17, 1), (24, 1))
    row("G0", 0, 1 - STOP, (0, 1))
    row("G0", 1, 0, (4, 1), (6, 1))
    row("G1", 0, 0, (1, 1), (13, 1), (14, -STOP * max_finish))
    delta = ((2, -1), (7, 1), *((i, -PENALTY) for i in (1, 9, 10, 11, 13, 15)), (14, PENALTY))
    row("G1", 1, -PENALTY, *delta)
    row("G1", 2, -PENALTY - 1, *delta)
    row("G2", 0, 1, (0, 1), (14, -STOP - 1))
    row("G2", 1, 0, (16, 1))
    row("G2", 2, 0, (2, 1), (17, 1))
    row("G2", 3, 0, (17, 1), (18, -1))

    # G2's final channel copies the ranks only when this feasible subset improves the objective.
    row("U0", 0, 0, (9, 1), (0, -1), (26, 1))
    row("U0", 1, -1, (9, 1), (0, 1), (26, 1))
    row("U0", 2, 0, (1, 1), (19, -1), (26, -1))
    row("U0", 3, -1, (0, 1), (26, 1))
    row("U0", 4, 0, (2, 1), (26, -STOP))
    row("U0", 5, -STOP, (23, 1), (19, STOP + 1))
    row("U0", 6, 0, (3, 1), (31, -STOP))
    row("U0", 7, -STOP, (2, 1), (31, STOP))
    row("U1", 0, 0, (0, 1), (4, 1), (5, -1))
    row("U1", 1, 0, (4, 1), (5, -1), (6, 1), (7, 1))
    row("U1", 2, 0, (8, 1), (9, 1))
    row("U1", 3, 0, (10, 1), (11, 1))
    row("readout", 0, 0, (3, 1), (4, -STOP))
    row("stop", 0, 0.5)
    return weights


def _comparison_pairs() -> tuple[tuple[int, int], ...]:
    return tuple((job, other) for job, other in product(JOBS, repeat=2) if job != other)


def _comparators() -> Matrix:
    rows = []
    for job, other in _comparison_pairs():
        # ReLU(delta + 1) - ReLU(delta) compares integer deadlines with a strict tie order.
        terms = sorted(((1 + STOP + other, 1), (1 + STOP + job, -1)))
        for bias in (1, 0):
            rows.append((bias - int(other > job) - 1024 * PLANNING, 0, 1024,
                         *(value for term in terms for value in term)))
    return tuple(rows)


def _reference_readout(bank: int, comparator_start: int) -> Matrix:
    terms = [[(bank, weight)] if weight else [] for weight in _reference_weights()]
    for job in JOBS:
        terms[_weight_index("embedding", 2 * job, 0)].append((bank + 2 + job, 1))
        terms[_weight_index("embedding", 2 * job + 1, 0)].append((bank + 2 + STOP + job, 1))
    terms[_weight_index("G0", 1, 14)].append((bank + 2 + 2 * STOP, -1))
    for index, (before, after) in enumerate(PRECEDENCE_PAIRS):
        source = bank + 3 + 2 * STOP + index
        terms[_weight_index("M0", before, after)].append((source, 1))
        terms[_weight_index("M1", after, before)].append((source, 1))
    for index, (job, other) in enumerate(_comparison_pairs()):
        source = comparator_start + 2 * index
        terms[_weight_index("M3", job, other)].extend(((source, 1), (source + 1, -1)))
    return tuple((0, *(value for term in row for value in term)) for row in terms)


def reference_programmer() -> FrozenProgrammer:
    """Return the analytical B for standalone planning envelopes."""
    identity = ((1,), *((0, column, 1) for column in range(ENCODED_SIZE)))
    return FrozenProgrammer((
        SparseAffine(identity + _comparators()), ReLU(), SparseAffine(_reference_readout(0, len(identity))),
    ))


def mixed_reference(base: FrozenProgrammer) -> FrozenProgrammer:
    """Replace the v6 planning bank, keeping the nonplanning rows and output width."""
    first, activate, gate, activate_again, final = base.layers
    bank = 2 * (ENCODED_SIZE + 1)
    comparators = _comparators()
    passthrough = tuple((0, len(first.rows) + i, 1) for i in range(len(comparators)))
    planning_rows = _reference_readout(bank, len(gate.rows))
    rows = tuple(
        (row[0], *(value for col, coeff in zip(row[1::2], row[2::2], strict=True)
                   if col < bank for value in (col, coeff)), *new_row[1:])
        for row, new_row in zip(final.rows, planning_rows + ((0,),) * (len(final.rows) - WEIGHT_COUNT), strict=True)
    )
    return FrozenProgrammer((
        SparseAffine(first.rows + comparators), activate, SparseAffine(gate.rows + passthrough),
        activate_again, SparseAffine(rows),
    ))


PLANNING_TIERS = ("chain", "fork", "join")
CONDITIONING_TIERS = PLANNING_TIERS[1:]
SCENARIOS_PER_TASK = 8
_MOTIFS = (
    ((0, 1), (1, 2), (2, 3)), ((0, 1), (0, 2), (1, 3)), ((0, 2), (1, 2), (2, 3)),
)
_PROFILES = (
    ((2, 1, 1, 2, 3), (11, 6, 8, 7, 4), 5),
    ((1, 2, 3, 1, 2), (4, 10, 5, 11, 2), 6),
    ((2, 1, 2, 1, 3), (8, 5, 10, 4, 6), 7),
)
_ROLES = tuple(tuple(roles for roles in permutations(JOBS)
                     if all((roles[i], roles[j]) in PRECEDENCE_PAIRS for i, j in motif)) for motif in _MOTIFS)
_DRAW_LIMIT = 512

type PlanningTask = tuple[str, PlanningGoal, tuple[Scenario, ...]]


def _goal(motif: int, profile: int, roles: tuple[int, ...]) -> PlanningGoal:
    costs, deadlines, cap = _PROFILES[profile]
    edges = {(roles[i], roles[j]) for i, j in _MOTIFS[motif]}
    return PlanningGoal(
        tuple(costs[roles.index(job)] for job in JOBS), tuple(deadlines[roles.index(job)] for job in JOBS),
        cap, tuple(int(edge in edges) for edge in PRECEDENCE_PAIRS),
    )


def _random_scenario(rng: Random) -> Scenario:
    return Scenario(tuple(rng.randint(1, MAX_DURATION) for _ in JOBS), tuple(rng.randint(1, MAX_REWARD) for _ in JOBS))


def _shared_witness(left: PlanningGoal, right: PlanningGoal, rng: Random, seen: set[Scenario]) -> Scenario | None:
    for _ in range(_DRAW_LIMIT):
        case = _random_scenario(rng)
        if case in seen:
            continue
        first, second = (certify_planning(goal, case)[1] for goal in (left, right))
        if min(map(len, first + second)) >= 3 and {plan[0] for plan in first}.isdisjoint(plan[0] for plan in second):
            return case
    return None


def _draw_cases(
    goal: PlanningGoal, rng: Random, seen: set[Scenario], shared: Scenario | None,
) -> tuple[Scenario, ...]:
    ablations = {
        "precedence": replace(goal, precedence=(0,) * len(PRECEDENCE_PAIRS)),
        "deadlines": replace(goal, deadlines=(STOP * MAX_DURATION,) * STOP),
        "capacity": replace(goal, resource_cap=STOP * MAX_COST),
    }
    missing = set(ablations) | {"greedy_passes", "greedy_misses", "three_jobs"}
    cases = []
    for index in range(_DRAW_LIMIT):
        is_shared = index == 0 and shared is not None
        case = shared if is_shared else _random_scenario(rng)
        if not is_shared and case in seen:
            continue
        _, accepted = certify_planning(goal, case)
        if min(map(len, accepted)) < 3:
            continue
        flags = {"greedy_passes" if greedy_plan(goal, case) in accepted else "greedy_misses"}
        if min(map(len, accepted)) >= 4:
            flags.add("three_jobs")
        flags.update(name for name, variant in ablations.items()
                     if name in missing and set(accepted).isdisjoint(certify_planning(variant, case)[1]))
        if is_shared or not missing or flags & missing:
            cases.append(case)
            seen.add(case)
            missing.difference_update(flags)
            if len(cases) == SCENARIOS_PER_TASK:
                return tuple(cases) if not missing else ()
    return ()


def _draw_tasks(
    goals: tuple[PlanningGoal, ...], rng: Random, excluded: set[Scenario],
) -> tuple[PlanningTask, ...]:
    shared = _shared_witness(goals[1], goals[2], rng, excluded)
    if shared is None:
        return ()
    seen = {*excluded, shared}
    tasks = []
    for tier, goal, witness in zip(PLANNING_TIERS, goals, (None, shared, shared), strict=True):
        cases = _draw_cases(goal, rng, seen, witness)
        if not cases:
            return ()
        tasks.append((tier, goal, cases))
    return tuple(tasks)


@cache
def development_tasks() -> tuple[PlanningTask, ...]:
    """Expose each precedence motif and resource profile in one diagonal composition."""
    goals = tuple(_goal(index, index, JOBS) for index in range(len(_MOTIFS)))
    tasks = _draw_tasks(goals, Random(f"{FAMILY_VERSION}:development"), set())
    if not tasks:
        raise ValueError("could not draw certified development planning cases")
    return tasks


def draw_round(seed: int) -> tuple[PlanningTask, ...]:
    """Recombine motifs and profiles off the public diagonal with fresh job roles and cases."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("round seed must be a 128-bit unsigned integer")
    rng = Random(f"{FAMILY_VERSION}:holdout:{seed}")
    offset = rng.randrange(1, len(_PROFILES))
    excluded = {case for _, _, cases in development_tasks() for case in cases}
    for _ in range(32):
        goals = tuple(_goal(i, (i + offset) % len(_PROFILES), rng.choice(roles)) for i, roles in enumerate(_ROLES))
        tasks = _draw_tasks(goals, rng, excluded)
        if tasks:
            return tasks
    raise ValueError("could not draw certified held-out planning cases")
