"""Five-job resource planning with a fixed sparse specialist for calibration."""

import json
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import accumulate, permutations
from math import isfinite
from random import Random
from time import perf_counter_ns

from .benchmark import PLANNING, TaskEnvelope, generate_weights, validate_weights
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement
from .neural import FrozenProgrammer, SparseAffine, Vector
from .planning import (
    MAX_COST, MAX_DURATION, MAX_REWARD, PlanningInstanceResult, PlanningPlanScore, PlanningResult, _bounded_tuple,
)

FAMILY_VERSION = "rwsp-resource-planning-v2"
FAMILY_MARKER = 1
JOBS = tuple(range(5))
STOP = len(JOBS)
HORIZON = STOP + 1
PRECEDENCE_PAIRS = tuple(sorted(
    {(job, (job + distance) % STOP) for job in JOBS for distance in (1, 2)}
    | {(0, 3), (2, 0)}
))
OBSERVATION_WIDTH = 2 + 3 * STOP
PENALTY = 1 + STOP * MAX_REWARD


@dataclass(frozen=True)
class PlanningGoal:
    costs: tuple[int, ...]
    deadlines: tuple[int, ...]
    resource_cap: int
    precedence: tuple[int, ...]

    def __post_init__(self):
        if not _bounded_tuple(self.costs, STOP, 1, MAX_COST):
            raise ValueError("five-job planning requires five bounded positive costs")
        if not _bounded_tuple(self.deadlines, STOP, 1, STOP * MAX_DURATION):
            raise ValueError("five-job planning requires five bounded positive deadlines")
        if type(self.resource_cap) is not int or not 0 <= self.resource_cap <= STOP * MAX_COST:
            raise ValueError("five-job planning goal has an invalid resource cap")
        if not _bounded_tuple(self.precedence, len(PRECEDENCE_PAIRS), 0, 1):
            raise ValueError("five-job planning requires twelve binary precedence fields")

    def envelope(self) -> TaskEnvelope:
        return TaskEnvelope(
            PLANNING, (*self.costs, *self.deadlines, self.resource_cap, *self.precedence, FAMILY_MARKER),
        )

    @property
    def task_id(self) -> str:
        return "planning-" + sha256(bytes(self.envelope().encoded())).hexdigest()


@dataclass(frozen=True)
class Scenario:
    durations: tuple[int, ...]
    rewards: tuple[int, ...]

    def __post_init__(self):
        if not _bounded_tuple(self.durations, STOP, 1, MAX_DURATION):
            raise ValueError("five-job planning requires five bounded positive durations")
        if not _bounded_tuple(self.rewards, STOP, 1, MAX_REWARD):
            raise ValueError("five-job planning requires five bounded positive rewards")

    @property
    def instance_id(self) -> str:
        return "scenario-" + sha256(bytes(self.durations + self.rewards)).hexdigest()


def certify_planning(
    goal: PlanningGoal, scenario: Scenario, *, max_jobs: int = STOP,
) -> tuple[int, tuple[tuple[int, ...], ...]]:
    """Independently enumerate ordered plans, including every tie at the optimum."""
    if type(max_jobs) is not int or not 0 <= max_jobs <= STOP:
        raise ValueError("plan length must be between zero and five jobs")
    required = tuple(edge for edge, bit in zip(PRECEDENCE_PAIRS, goal.precedence, strict=True) if bit)
    best, plans = 0, [(STOP,)]
    for size in range(1, max_jobs + 1):
        for order in permutations(JOBS, size):
            if sum(goal.costs[job] for job in order) > goal.resource_cap:
                continue
            if any(after in order and before not in order[:order.index(after)] for before, after in required):
                continue
            elapsed = 0
            for job in order:
                elapsed += scenario.durations[job]
                if elapsed > goal.deadlines[job]:
                    break
            else:
                reward = sum(scenario.rewards[job] for job in order)
                if reward > best:
                    best = reward
                    plans.clear()
                if reward == best:
                    plans.append((*order, STOP))
    return best, tuple(plans)


def optimal_reward(goal: PlanningGoal, scenario: Scenario) -> int:
    return certify_planning(goal, scenario)[0]


def observation(
    scenario: Scenario, *, time: int = 0, spent: int = 0, done: Collection[int] = (),
) -> tuple[int, ...]:
    """Expose only the current execution state and instance parameters to C."""
    return (time, spent, *(int(job in done) for job in JOBS), *scenario.durations, *scenario.rewards)


@dataclass
class _State:
    goal: PlanningGoal
    scenario: Scenario
    time: int = 0
    spent: int = 0
    objective: int = 0
    done: set[int] = field(default_factory=set)

    def can_dispatch(self, job: int) -> bool:
        return (
            job not in self.done
            and self.time + self.scenario.durations[job] <= self.goal.deadlines[job]
            and self.spent + self.goal.costs[job] <= self.goal.resource_cap
            and all(
                not required or after != job or before in self.done
                for (before, after), required in zip(PRECEDENCE_PAIRS, self.goal.precedence, strict=True)
            )
        )

    def dispatch(self, job: int) -> None:
        self.time += self.scenario.durations[job]
        self.spent += self.goal.costs[job]
        self.objective += self.scenario.rewards[job]
        self.done.add(job)


def score_plan(goal: PlanningGoal, scenario: Scenario, actions: object) -> PlanningPlanScore:
    """Replay supplied actions and grade legality, stopping, and total reward."""
    optimum = optimal_reward(goal, scenario)
    state = _State(goal, scenario)
    if type(actions) not in (tuple, list):
        return PlanningPlanScore(False, False, 0, optimum, optimum, "invalid_actions")
    terminated = False
    failure = "horizon"
    for index, action in enumerate(actions[:HORIZON]):
        if type(action) is not int or not 0 <= action <= STOP:
            failure = "invalid_actions"
            break
        if action == STOP:
            terminated = True
            if index + 1 < len(actions):
                failure = "actions_after_stop"
            else:
                failure = None if state.objective == optimum else "suboptimal"
            break
        if not state.can_dispatch(action):
            failure = "illegal_action"
            break
        state.dispatch(action)
    return PlanningPlanScore(
        failure in (None, "suboptimal", "horizon"), terminated, state.objective,
        optimum, optimum - state.objective, failure,
    )


def greedy_plan(goal: PlanningGoal, scenario: Scenario) -> tuple[int, ...]:
    """Prefer the greatest immediately legal reward, breaking ties by job ID."""
    state = _State(goal, scenario)
    actions = []
    for _ in JOBS:
        action = max(
            (job for job in JOBS if state.can_dispatch(job)), key=scenario.rewards.__getitem__, default=STOP,
        )
        if action == STOP:
            break
        state.dispatch(action)
        actions.append(action)
    return (*actions, STOP)


type _SparseRow = tuple[int | float, ...]
type _Term = tuple[int, int]
type _NodeSpec = tuple[int, _SparseRow, tuple[_Term, ...], bool]
type _Node = tuple[int, tuple[int, ...], bool]
type _PackedNode = tuple[tuple[int, ...], Vector, bool]


def _architecture() -> tuple[tuple[_Node, ...], tuple[_SparseRow, ...], tuple[int, ...]]:
    """Declare the fixed topology in evaluation order and B's rows in weight order."""
    groups: dict[str, list[_NodeSpec]] = {
        name: [] for name in ("deadline", "resource", "prerequisite", "candidate", "maximum", "stop")
    }
    schedule: list[_NodeSpec] = []

    def emit(group: str, bias: _SparseRow, terms: tuple[_Term, ...], *, activate: bool = True) -> int:
        index = OBSERVATION_WIDTH + len(schedule)
        spec = (index, bias, terms, activate)
        groups[group].append(spec)
        schedule.append(spec)
        return index

    full = (1 << STOP) - 1
    members = tuple(tuple(job for job in JOBS if mask & (1 << job)) for mask in range(full + 1))
    duration_start = 2 + STOP
    reward_start = duration_start + STOP
    deadlines = {}
    for mask, jobs in enumerate(members[1:], 1):
        for job in jobs:
            durations = tuple((duration_start + part, 1) for part in jobs)
            deadlines[mask, job] = emit("deadline", (0, 1 + STOP + job, -1), ((0, 1), *durations))

    resources = {}
    for mask, jobs in enumerate(members[1:], 1):
        costs = tuple(term for job in jobs for term in (1 + job, 1))
        resources[mask] = emit("resource", (0, *costs, 1 + 2 * STOP, -1), ((1, 1),))

    prerequisites = {
        (before, after): emit("prerequisite", (0, 2 + 2 * STOP + edge, 1), ((2 + before, -1),))
        for edge, (before, after) in enumerate(PRECEDENCE_PAIRS)
    }
    continuations = {}
    for mask in range(full - 1, -1, -1):
        candidates = []
        for job in JOBS:
            if job in members[mask]:
                continue
            next_mask = mask | (1 << job)
            terms = [
                (reward_start + job, 1),
                (deadlines[next_mask, job], -PENALTY),
                (resources[next_mask], -PENALTY),
                (2 + job, -PENALTY),
            ]
            if next_mask != full:
                terms.append((continuations[next_mask], 1))
            terms.extend(
                (node, -PENALTY) for (before, after), node in prerequisites.items()
                if after == job and before not in members[mask]
            )
            candidates.append(emit("candidate", (0,), tuple(terms)))

        if not mask:
            break
        best = candidates[0]
        for candidate in candidates[1:]:
            difference = emit("maximum", (0,), ((best, 1), (candidate, -1)))
            best = emit("maximum", (0,), ((difference, 1), (candidate, 1)))
        continuations[mask] = best

    stop = emit("stop", (0.5,), (), activate=False)
    offsets = {}
    rows = []
    for specs in groups.values():
        for index, bias, terms, _ in specs:
            offsets[index] = len(rows)
            rows.append(bias)
            rows.extend((coefficient,) for _, coefficient in terms)
    nodes = tuple(
        (offsets[index], tuple(source for source, _ in terms), activate)
        for index, _, terms, activate in schedule
    )
    return nodes, tuple(rows), (*candidates, stop)


_NODES, _REFERENCE_ROWS, _OUTPUTS = _architecture()
WEIGHT_COUNT = len(_REFERENCE_ROWS)
STEP_WORK = WEIGHT_COUNT + sum(activate for _, _, activate in _NODES)
INFERENCE_WORK = HORIZON * STEP_WORK


def reference_rows() -> tuple[_SparseRow, ...]:
    """Return one composable sparse affine readout from the task envelope to all C weights."""
    return _REFERENCE_ROWS


def reference_programmer() -> FrozenProgrammer:
    return FrozenProgrammer((SparseAffine(reference_rows()),))


def _pack(weights: Vector) -> tuple[_PackedNode, ...]:
    return tuple(
        (sources, weights[start:start + len(sources) + 1], activate)
        for start, sources, activate in _NODES
    )


def _predict(nodes: tuple[_PackedNode, ...], observed: tuple[int, ...]) -> int:
    values = list(observed)
    for sources, weights, activate in nodes:
        value = sum(
            (values[source] * coefficient for source, coefficient in zip(sources, weights[1:], strict=True)),
            weights[0],
        )
        if not isfinite(value):
            raise ValueError("non-finite planning specialist activation")
        values.append(max(0.0, value) if activate else value)
    return max(range(HORIZON), key=lambda action: values[_OUTPUTS[action]])


def _rollout(
    nodes: tuple[_PackedNode, ...], goal: PlanningGoal, scenario: Scenario, limit: int, horizon: int,
) -> PlanningInstanceResult:
    optimum = optimal_reward(goal, scenario)
    state = _State(goal, scenario)
    work = elapsed = 0
    actions = []
    terminated = False
    failure = "horizon"
    for _ in range(horizon):
        if work + STEP_WORK > limit:
            failure = "inference_budget"
            break
        observed = observation(scenario, time=state.time, spent=state.spent, done=state.done)
        started = perf_counter_ns()
        try:
            action = _predict(nodes, observed)
        except ValueError:
            failure = "invalid_inference"
            break
        finally:
            work += STEP_WORK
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


def _check_rollout(scenarios: tuple[Scenario, ...], inference_limit: int, horizon: int) -> None:
    if not scenarios:
        raise ValueError("planning scoring requires fresh scenarios")
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    if type(horizon) is not int or not 1 <= horizon <= HORIZON:
        raise ValueError(f"planning horizon must be between 1 and {HORIZON}")


def score_planning(
    values: object,
    goal: PlanningGoal,
    scenarios: tuple[Scenario, ...],
    *,
    inference_limit: int = INFERENCE_WORK,
    horizon: int = HORIZON,
) -> PlanningResult:
    _check_rollout(scenarios, inference_limit, horizon)
    try:
        weights = validate_weights(values, WEIGHT_COUNT)
    except ValueError:
        return PlanningResult(False, 0, len(scenarios), failure="invalid_weights")
    nodes = _pack(weights)
    results = tuple(_rollout(nodes, goal, scenario, inference_limit, horizon) for scenario in scenarios)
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
    _check_rollout(scenarios, inference_limit, horizon)
    generated = generate_weights(
        programmer, goal.envelope(), WEIGHT_COUNT, generation_limit=generation_limit, output_width=output_width,
    )
    if generated.weights is None:
        return PlanningResult(False, 0, len(scenarios), failure=generated.failure, generation=generated.generation)
    result = score_planning(generated.weights, goal, scenarios, inference_limit=inference_limit, horizon=horizon)
    return replace(result, generation=generated.generation)


PLANNING_TIERS = ("chain", "diamond", "join")
CONDITIONING_TIERS = ("chain", "diamond")
DEVELOPMENT_TIERS = ("chain", "chain")
SCENARIOS_PER_TASK = 8
DEVELOPMENT_SCENARIO = Scenario((1, 1, 1, 1, 1), (1, 1, 1, 9, 7))
_PROJECT_EDGES = {
    "chain": ((0, 1), (1, 2), (2, 3)),
    "diamond": ((0, 1), (0, 2), (1, 3), (2, 3)),
    "join": ((0, 2), (1, 2), (2, 3)),
}
_ROLES = {
    tier: tuple(
        roles for roles in permutations(JOBS)
        if all((roles[before], roles[after]) in PRECEDENCE_PAIRS for before, after in edges)
    )
    for tier, edges in _PROJECT_EDGES.items()
}

type PlanningTask = tuple[PlanningGoal, tuple[Scenario, ...]]


def _precedence(tier: str, roles: tuple[int, ...]) -> tuple[int, ...]:
    edges = {(roles[before], roles[after]) for before, after in _PROJECT_EDGES[tier]}
    return tuple(int(edge in edges) for edge in PRECEDENCE_PAIRS)


def round_development_tasks() -> tuple[PlanningTask, ...]:
    """Publish a cap switch with a fixed observation and a four-job payoff."""
    return tuple(
        (PlanningGoal((1, 1, 1, 1, 3), (1, 2, 3, 4, 1), cap, _precedence("chain", JOBS)),
         (DEVELOPMENT_SCENARIO,))
        for cap in (3, 4)
    )


def _project_scenario(
    rng: Random, roles: tuple[int, ...], used: set[Scenario], durations: tuple[int, ...] | None = None,
) -> Scenario:
    for _ in range(1024):
        project_rewards = (*(rng.randint(1, 2) for _ in range(3)), rng.randint(8, 9), rng.randint(6, 7))
        scenario = Scenario(
            durations if durations is not None else tuple(rng.randint(1, MAX_DURATION) for _ in JOBS),
            tuple(project_rewards[roles.index(job)] for job in JOBS),
        )
        if scenario not in used:
            used.add(scenario)
            return scenario
    raise ValueError("could not draw a fresh planning witness")


def _project_goal(rng: Random, tier: str, roles: tuple[int, ...], scenario: Scenario) -> PlanningGoal:
    costs = tuple(rng.randint(2 if job == roles[0] else 1, MAX_COST) for job in JOBS)
    durations = tuple(scenario.durations[job] for job in roles)
    milestones = (*accumulate(durations[:-1]), durations[-1])
    return PlanningGoal(
        costs, tuple(milestones[roles.index(job)] for job in JOBS),
        sum(costs[job] for job in roles[:-1]), _precedence(tier, roles),
    )


def _fresh_cases(
    rng: Random, goal: PlanningGoal, used: set[Scenario], witnesses: tuple[Scenario, ...],
) -> tuple[Scenario, ...]:
    cases = list(witnesses)
    for _ in range(1024):
        case = Scenario(
            tuple(rng.randint(1, MAX_DURATION) for _ in JOBS),
            tuple(rng.randint(1, MAX_REWARD) for _ in JOBS),
        )
        if case not in used and optimal_reward(goal, case) > 0:
            used.add(case)
            cases.append(case)
            if len(cases) == SCENARIOS_PER_TASK:
                return tuple(cases)
    raise ValueError("could not draw distinct planning scenarios")


def draw_planning_round(seed: int) -> tuple[PlanningTask, ...]:
    """Draw three precedence compositions with a shared task-conditioning witness."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("round seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    used = {DEVELOPMENT_SCENARIO}
    chain = rng.choice(_ROLES["chain"])
    diamond = rng.choice(tuple(
        roles for roles in _ROLES["diamond"]
        if roles[0] != chain[0] and roles[3] != chain[3] and roles[-1] in chain[:3]
    ))
    join = rng.choice(_ROLES["join"])
    shared = _project_scenario(rng, chain, used)
    diamond_witness = _project_scenario(rng, diamond, used, shared.durations)
    join_witness = _project_scenario(rng, join, used)
    witnesses = ((shared,), (shared, diamond_witness), (join_witness,))
    goals = tuple(
        _project_goal(rng, tier, roles, cases[-1])
        for tier, roles, cases in zip(PLANNING_TIERS, (chain, diamond, join), witnesses, strict=True)
    )
    first_jobs = tuple({plan[0] for plan in certify_planning(goal, shared)[1]} for goal in goals[:2])
    if first_jobs != ({chain[0]}, {diamond[0]}):
        raise ValueError("shared planning case does not distinguish the two task goals")
    return tuple(
        (goal, _fresh_cases(rng, goal, used, cases))
        for goal, cases in zip(goals, witnesses, strict=True)
    )


FAMILY_INSTRUCTIONS = f"""The 25-scalar envelope for five-job planning contains family ID
{PLANNING}, five costs (1 to {MAX_COST}), five deadlines (1 to {STOP * MAX_DURATION}), a total
resource cap (0 to {STOP * MAX_COST}), twelve required precedence bits, and a final marker
{FAMILY_MARKER}. Precedence bits follow this predecessor/successor order: {PRECEDENCE_PAIRS}.

C observes time, spending, five completed bits, five durations (1 to {MAX_DURATION}), and five
rewards (1 to {MAX_REWARD}), in that order. Job IDs are 0 to 4. A dispatch requires the job
to be unfinished, all required predecessors done, its completion time at or before its
deadline, and cumulative spending within the cap. Dispatch completes a job atomically and
updates the observation. C picks the greatest output, breaking ties by smallest action ID.
Outputs 0 to 4 dispatch their job and output {STOP} stops. Maximize total reward and stop by
decision {HORIZON}, including stop. Each decision costs {STEP_WORK} inference work units.

C is a fixed sparse affine DAG. B emits all {WEIGHT_COUNT} weights, in the six groups
below. Every node takes its bias first, then one weight per listed input. ReLU follows
each node except STOP. No task fields enter C except through B's emitted weights.
A subset is a bit mask with bit j for job j. Within a mask, jobs are in ascending ID order.

1. Deadline D[U,j]. For U=1 through 31, one node per j in U. Inputs are time and all
   durations of jobs in U in ascending job order.
2. Resource R[U]. For U=1 through 31, one node taking spending.
3. Prerequisite P[i,j]. In the envelope's edge order, one node taking completed[i].
4. Candidate Q[S,j]. For S=30 down to 0, one node per j outside S. With U=S union {{j}},
   inputs are reward[j], D[U,j], R[U], completed[j], V[U] if U is not 31, then P[i,j]
   for each allowed edge i->j with i outside S, in the envelope's edge order.
5. Continuation V[S]. For S=30 down to 1, start with Q[S,j] of the first available j
   as the running value a. For each remaining j outside S in ascending order, set
   b=Q[S,j]. Emit two nodes, first with inputs (a,b), then with inputs (first node,b).
   The second node becomes the running value a. V[S] is the final running value.
   If a mask has only one candidate, use that activation directly with no new nodes.
6. STOP. One bias-only affine output.

The job outputs are Q[0,j]. The empty mask has no continuation node, and the
continuation after all five jobs is an implicit zero. B may generate any weights.
"""
INSTRUCTIONS = FAMILY_INSTRUCTIONS
