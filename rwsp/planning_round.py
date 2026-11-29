"""Run and replay a tiered resource planning round without an API provider."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from random import Random
from secrets import randbits

from .benchmark import ENVELOPE_VERSION
from .construction import ConstructionConfig, ConstructorTurn, Usage, run_construction
from .neural import unique_fields
from .planning import (
    HORIZON, INFERENCE_WORK, JOBS, MAX_DURATION, MAX_REWARD, PRECEDENCE_PAIRS, STEP_WORK,
    PlanningGoal, Scenario, certify_planning, evaluate_planning, greedy_plan, optimal_reward, score_plan,
)
from .planning_demo import (
    DEVELOPMENT_GOAL, DEVELOPMENT_SCENARIO, INSTRUCTIONS, _json_bytes, _task_record, offline_constructor,
)

ROUND_PROTOCOL = "rwsp-planning-round-v1"
ROUND_CONFIG = ConstructionConfig("local", "planning-round", 1, inference_limit=INFERENCE_WORK)
PLANNING_TIERS = ("resource", "deadline_precedence", "coupled")
SCENARIOS_PER_TASK = 8
JOB_ORDERS = tuple(permutations(JOBS))

type PlanningTask = tuple[PlanningGoal, tuple[Scenario, ...]]


def round_development_tasks() -> tuple[PlanningTask, ...]:
    """Publish separate examples of spending, deadline and precedence constraints."""
    return (
        (DEVELOPMENT_GOAL, (DEVELOPMENT_SCENARIO,)),
        (PlanningGoal((1, 1, 1), (2, 3, 4), 3, (0,) * 6), (Scenario((2, 1, 3), (4, 2, 5)),)),
        (PlanningGoal((1, 1, 1), (9, 9, 9), 3, (0, 1, 0, 0, 0, 0)), (Scenario((3, 2, 2), (2, 5, 4)),)),
    )


def _draw_number(rng: Random, lower: int, upper: int) -> int:
    return lower + int(rng.random() * (upper - lower + 1))


def _job_order(roles: tuple[int, ...], values: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(values[roles.index(job)] for job in JOBS)


def _draw_scenarios(rng: Random, used: set[Scenario], witnesses: tuple[Scenario, ...]) -> tuple[Scenario, ...]:
    if not used.isdisjoint(witnesses) or len(set(witnesses)) != len(witnesses):
        raise ValueError("planning round requires fresh, distinct witnesses")
    scenarios = list(witnesses)
    used.update(witnesses)
    for _ in range(1024):
        scenario = Scenario(
            tuple(_draw_number(rng, 1, MAX_DURATION) for _ in JOBS),
            tuple(_draw_number(rng, 1, MAX_REWARD) for _ in JOBS),
        )
        if scenario in used:
            continue
        used.add(scenario)
        scenarios.append(scenario)
        if len(scenarios) == SCENARIOS_PER_TASK:
            return tuple(scenarios)
    raise ValueError("could not draw distinct planning scenarios")


def draw_planning_round(seed: int) -> tuple[PlanningTask, ...]:
    """Draw one task per tier. The deadline and coupled tasks share observations."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("round seed must be a 128-bit unsigned integer")

    rng = Random(seed)
    roles = JOB_ORDERS[_draw_number(rng, 0, len(JOB_ORDERS) - 1)]
    _, prerequisite, dependent = roles
    prerequisite_cost = _draw_number(rng, 1, 2)
    dependent_cost = _draw_number(rng, 1, 2)
    cap = prerequisite_cost + dependent_cost
    window = _draw_number(rng, 1, 2)
    costs = _job_order(roles, (cap, prerequisite_cost, dependent_cost))
    deadlines = _job_order(roles, (window + 2, window, window + 1))
    precedence = tuple(int(edge == (prerequisite, dependent)) for edge in PRECEDENCE_PAIRS)
    resource = PlanningGoal(costs, (9,) * 3, cap, (0,) * 6)
    deadline = PlanningGoal(costs, deadlines, 2 * cap, precedence)
    coupled = PlanningGoal(costs, deadlines, cap, precedence)

    prerequisite_reward = _draw_number(rng, 3, 4)
    dependent_reward = _draw_number(rng, 3, 4)
    durations = _job_order(roles, (1, window, 1))
    conditioning = Scenario(durations, _job_order(roles, (
        prerequisite_reward + dependent_reward + 1, prerequisite_reward, dependent_reward,
    )))
    greedy_rewards = _job_order(roles, (
        max(prerequisite_reward, dependent_reward) + 1, prerequisite_reward, dependent_reward,
    ))
    greedy = Scenario(durations, greedy_rewards)
    alternatives = Scenario(_job_order(roles, (2, window, 1)), greedy_rewards)
    precedence_witness = Scenario(
        _job_order(roles, (1, window + 1, 1)), _job_order(roles, (2, 3, 6)),
    )

    development = round_development_tasks()
    public_scenarios = {scenario for _, scenarios in development for scenario in scenarios}
    goals = tuple(goal for goal, _ in development) + (resource, deadline, coupled)
    paired_witnesses = (conditioning, greedy, precedence_witness)
    for _ in range(8):
        independent = _draw_scenarios(rng, public_scenarios | set(paired_witnesses), (alternatives,))
        paired = _draw_scenarios(rng, public_scenarios | set(independent), paired_witnesses)
        tasks = ((resource, independent), (deadline, paired), (coupled, paired))
        signatures = {
            tuple(certify_planning(goal, scenario)[1] for scenario in paired + independent)
            for goal in goals
        }
        if len(signatures) == len(goals):
            return tasks
    raise ValueError("could not distinguish planning task behaviors on sampled scenarios")


def _certified_record(goal: PlanningGoal, scenarios: tuple[Scenario, ...]) -> dict:
    record = _task_record(goal, scenarios)
    for scenario, instance in zip(scenarios, record["instances"], strict=True):
        objective, plans = certify_planning(goal, scenario)
        if objective == 0:
            raise ValueError("planning round contains a scenario with no feasible dispatch")
        instance.update(optimal_objective=objective, optimal_plans=plans)
    return record


def _construct(constructor):
    development = round_development_tasks()
    return run_construction(
        constructor, {goal.task_id: (goal, scenarios) for goal, scenarios in development}, config=ROUND_CONFIG,
        public_context=_json_bytes({
            "protocol": ROUND_PROTOCOL,
            "instructions": INSTRUCTIONS,
            "config": asdict(ROUND_CONFIG),
            "development_tasks": {
                goal.task_id: _certified_record(goal, scenarios) for goal, scenarios in development
            },
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_planning(artifact, *task, **limits),
    )


def _report(attempt, seed: int) -> dict:
    tasks = draw_planning_round(seed)
    resource, deadline, coupled = tasks
    manifest = {
        "version": ROUND_PROTOCOL,
        "envelope_version": ENVELOPE_VERSION,
        "seed": f"{seed:032x}",
        "horizon": HORIZON,
        "step_work": STEP_WORK,
        "generation_limit": ROUND_CONFIG.generation_limit,
        "inference_limit": ROUND_CONFIG.inference_limit,
        "tasks": [
            {**_certified_record(goal, scenarios), "tier": tier}
            for tier, (goal, scenarios) in zip(PLANNING_TIERS, tasks, strict=True)
        ],
        "witnesses": {
            "conditioning_pair": {
                "task_ids": (deadline[0].task_id, coupled[0].task_id), "instance_id": coupled[1][0].instance_id,
            },
            "equivalent_plans": {"task_id": resource[0].task_id, "instance_id": resource[1][0].instance_id},
            "greedy_counterexample": {"task_id": coupled[0].task_id, "instance_id": coupled[1][1].instance_id},
            "blocked_prerequisite": {"task_id": coupled[0].task_id, "instance_id": coupled[1][2].instance_id},
        },
    }
    scores = {}
    tiers = {}
    for tier, (goal, scenarios) in zip(PLANNING_TIERS, tasks, strict=True):
        result = evaluate_planning(
            attempt.artifact, goal, scenarios, generation_limit=ROUND_CONFIG.generation_limit,
            inference_limit=ROUND_CONFIG.inference_limit,
        )
        record = asdict(result)
        for rollout, instance in zip(result.instances, record["instances"], strict=True):
            instance["actions_legal"] = rollout.actions_legal
        greedy = []
        for scenario in scenarios:
            actions = greedy_plan(goal, scenario)
            greedy.append({
                "instance_id": scenario.instance_id, "actions": actions,
                **asdict(score_plan(goal, scenario, actions)),
            })
        scores[goal.task_id] = {**record, "greedy": greedy}
        tiers[tier] = {
            "correct_tasks": int(result.exact_success),
            "total_tasks": 1,
            "correct_instances": result.correct_instances,
            "total_instances": result.total_instances,
            "legal_terminations": sum(rollout.actions_legal and rollout.terminated for rollout in result.instances),
            "greedy_correct_instances": sum(instance["failure"] is None for instance in greedy),
        }
    totals = {field: sum(tier[field] for tier in tiers.values()) for field in tiers[PLANNING_TIERS[0]]}
    return {
        "protocol": ROUND_PROTOCOL,
        "construction": attempt.audit_document(),
        "manifest": manifest,
        "result": {
            "exact_success": totals["correct_tasks"] == totals["total_tasks"],
            **totals, "tasks": scores, "tiers": tiers,
        },
    }


def run_round(*, seed: int | None = None, constructor=offline_constructor, seed_source=randbits) -> dict:
    """Freeze the construction submission before drawing or certifying the holdout."""
    attempt = _construct(constructor)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    return _report(attempt, seed_source(128) if seed is None else seed)


def _without_elapsed(value: object) -> object:
    if type(value) is dict:
        return {
            key: 0 if key == "elapsed_ns" and type(item) is int and item >= 0 else _without_elapsed(item)
            for key, item in value.items()
        }
    if type(value) in (tuple, list):
        return [_without_elapsed(item) for item in value]
    return value


def _summary(report: dict) -> dict:
    return {
        "artifact_sha256": report["construction"]["receipt"]["sha256"],
        "manifest_sha256": sha256(_json_bytes(report["manifest"])).hexdigest(),
        **{key: value for key, value in report["result"].items() if key != "tasks"},
    }


def replay(report: dict) -> dict:
    """Refreeze the recorded B and recompute the task, instance and objective outcomes."""
    try:
        if report["protocol"] != ROUND_PROTOCOL:
            raise ValueError("unknown planning round protocol")
        event, = report["construction"]["events"]
        field, payload = ("program", event["source"]) if "source" in event else ("artifact", event["candidate"])
        turn = ConstructorTurn({
            "action": event["action"], "rationale": event["rationale"], field: payload,
        }, Usage(**event["usage"]))
        attempt = _construct(lambda _: turn)
        if attempt.artifact is None:
            raise ValueError("recorded construction did not freeze an artifact")
        expected = _report(attempt, int(report["manifest"]["seed"], 16))
        if _json_bytes(_without_elapsed(expected)) != _json_bytes(_without_elapsed(report)):
            raise ValueError("recorded artifact, manifest, or outcome differs from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid planning round report") from error
    return _summary(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze a reference B and record the scored holdout")
    run.add_argument("report", type=Path, help="write the audit, manifest and scores to a new file")
    run.add_argument("--seed", type=int, help="set the holdout seed for local reproduction")
    playback = commands.add_parser("replay", help="verify a recorded round offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_round(seed=args.seed)
            with args.report.open("xb") as stream:
                stream.write(_json_bytes(report) + b"\n")
            summary = _summary(report)
        else:
            summary = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return int(not summary["exact_success"])


if __name__ == "__main__":
    raise SystemExit(main())
