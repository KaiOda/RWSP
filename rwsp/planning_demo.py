"""Run and replay a strict resource planning fixture without an API provider."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits

from .benchmark import ENVELOPE_VERSION, PLANNING
from .construction import ARTIFACT_INSTRUCTIONS, ConstructionConfig, ConstructorTurn, Usage, run_construction
from .neural import programmer_document, unique_fields
from .planning import (
    FAMILY_VERSION, HORIZON, INFERENCE_WORK, LAYER_WIDTHS, MAX_COST, MAX_DURATION, MAX_REWARD,
    PRECEDENCE_PAIRS, STEP_WORK, STOP, WEIGHT_COUNT, PlanningGoal, Scenario, evaluate_planning,
    optimal_reward, reference_programmer,
)

PROTOCOL = "rwsp-planning-fixture-v1"
CONFIG = ConstructionConfig("local", "planning-fixture", 1, inference_limit=INFERENCE_WORK)
HOLDOUT_SIZE = 8
DEVELOPMENT_GOAL = PlanningGoal((1, 1, 1), (4, 4, 4), 2, (0, 0, 0, 0, 0, 0))
DEVELOPMENT_SCENARIO = Scenario((1, 2, 1), (2, 3, 4))
ACTION_INSTRUCTIONS = """Construct B analytically and submit one JSON action with action "submit",
a rationale, and either an artifact or a numerical row program. """
FAMILY_INSTRUCTIONS = f"""The 25-scalar envelope given
to B contains planning family ID {PLANNING}, three costs (1 to {MAX_COST}), three deadlines
(1 to {3 * MAX_DURATION}), total resource cap (0 to {3 * MAX_COST}), and six precedence bits
in predecessor/successor order {PRECEDENCE_PAIRS}, then 11 zeros.

C observes time, resources spent, three completed bits, three durations (1 to {MAX_DURATION}),
and three rewards (1 to {MAX_REWARD}) in that order. Task fields enter through weights. B emits
all {WEIGHT_COUNT} weights of a dense network of widths {LAYER_WIDTHS}. Concatenate
affine layers in forward order, with weights in row-major order and each bias last.
C applies ReLU after each hidden layer, then picks the greatest output with ties broken by
lowest action ID. Actions 0 through 2 dispatch the matching job, and action {STOP} stops.

Each job can run once with all required predecessors complete. Its completion time must
be within its deadline and cumulative spending within the cap. Dispatch is atomic.
Maximize total completed reward, then stop within {HORIZON} decisions, including stop.
Each decision uses {STEP_WORK} work units. Time, spending and completed bits reset on
each fresh scenario.

"""
INSTRUCTIONS = ACTION_INSTRUCTIONS + FAMILY_INSTRUCTIONS + ARTIFACT_INSTRUCTIONS


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _task_record(goal: PlanningGoal, scenarios: tuple[Scenario, ...]) -> dict:
    return {
        "task_id": goal.task_id,
        "family_version": FAMILY_VERSION,
        "goal": asdict(goal),
        "encoded": goal.envelope().encoded(),
        "instances": [{"instance_id": scenario.instance_id, "scenario": asdict(scenario)} for scenario in scenarios],
    }


def _construct(constructor):
    task_id = DEVELOPMENT_GOAL.task_id
    public_task = _task_record(DEVELOPMENT_GOAL, (DEVELOPMENT_SCENARIO,))
    public_task["instances"][0]["optimal_objective"] = optimal_reward(DEVELOPMENT_GOAL, DEVELOPMENT_SCENARIO)
    return run_construction(
        constructor, {task_id: (DEVELOPMENT_GOAL, (DEVELOPMENT_SCENARIO,))}, config=CONFIG,
        public_context=_json_bytes({
            "protocol": PROTOCOL,
            "instructions": INSTRUCTIONS,
            "config": asdict(CONFIG),
            "development_tasks": {task_id: public_task},
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_planning(artifact, *task, **limits),
    )


def offline_constructor(_context: dict) -> ConstructorTurn:
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Use ReLU constraint violations to mask infeasible suffixes and maximize each first action's reward.",
        "artifact": programmer_document(reference_programmer()),
    })


def draw_planning_holdout(seed: int) -> tuple[PlanningGoal, tuple[Scenario, ...]]:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("fixture seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    goals = (
        PlanningGoal((2, 1, 1), (2, 2, 5), 2, (0, 0, 0, 1, 0, 0)),
        PlanningGoal((1, 2, 1), (3, 5, 6), 3, (0, 1, 0, 0, 0, 0)),
        PlanningGoal((1, 1, 2), (5, 3, 6), 3, (0, 0, 0, 0, 0, 1)),
    )
    goal = goals[int(rng.random() * len(goals))]
    scenarios = []
    seen = {DEVELOPMENT_SCENARIO}
    for _ in range(1024):
        scenario = Scenario(
            tuple(1 + int(rng.random() * MAX_DURATION) for _ in range(3)),
            tuple(1 + int(rng.random() * MAX_REWARD) for _ in range(3)),
        )
        if scenario in seen or optimal_reward(goal, scenario) == 0:
            continue
        seen.add(scenario)
        scenarios.append(scenario)
        if len(scenarios) == HOLDOUT_SIZE:
            return goal, tuple(scenarios)
    raise ValueError("could not draw eight distinct planning scenarios")


def _report(attempt, seed: int) -> dict:
    goal, scenarios = draw_planning_holdout(seed)
    return {
        "protocol": PROTOCOL,
        "construction": attempt.audit_document(),
        "manifest": {
            "envelope_version": ENVELOPE_VERSION,
            "seed": f"{seed:032x}",
            "horizon": HORIZON,
            "task": _task_record(goal, scenarios),
        },
        "result": asdict(evaluate_planning(
            attempt.artifact, goal, scenarios, inference_limit=CONFIG.inference_limit,
            generation_limit=CONFIG.generation_limit,
        )),
    }


def run_fixture(*, seed: int | None = None, constructor=offline_constructor, seed_source=randbits) -> dict:
    """Close the audited construction attempt before drawing held-out scenarios."""
    attempt = _construct(constructor)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    return _report(attempt, seed_source(128) if seed is None else seed)


def _same_recording(expected: dict, recorded: dict) -> bool:
    stages = [(expected["construction"], recorded["construction"])]
    if expected["result"]["generation"] is not None:
        stages.append((expected["result"]["generation"], recorded["result"]["generation"]))
    fresh_instances = expected["result"]["instances"]
    observed_instances = recorded["result"]["instances"]
    if len(fresh_instances) != len(observed_instances):
        return False
    stages.extend(
        (fresh["inference"], observed["inference"])
        for fresh, observed in zip(fresh_instances, observed_instances, strict=True)
    )
    for fresh, observed in stages:
        elapsed = observed["elapsed_ns"]
        if type(elapsed) is not int or elapsed < 0:
            return False
        fresh["elapsed_ns"] = elapsed
    return _json_bytes(expected) == _json_bytes(recorded)


def replay(report: dict) -> dict:
    """Refreeze the recorded submission and verify the holdout, actions and scores offline."""
    try:
        event, = report["construction"]["events"]
        if "source" in event:
            submission = {"program": event["source"]}
        else:
            submission = {"artifact": event["candidate"]}
        turn = ConstructorTurn({
            "action": event["action"], "rationale": event["rationale"], **submission,
        }, Usage(**event["usage"]))
        attempt = _construct(lambda _: turn)
        if attempt.artifact is None:
            raise ValueError("recorded construction did not freeze an artifact")
        expected = _report(attempt, int(report["manifest"]["seed"], 16))
        if not _same_recording(expected, report):
            raise ValueError("recorded artifact, manifest, or outcome differs from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid planning fixture report") from error
    return _summary(expected)


def _summary(report: dict) -> dict:
    result = report["result"]
    return {
        "artifact_sha256": report["construction"]["receipt"]["sha256"],
        "manifest_sha256": sha256(_json_bytes(report["manifest"])).hexdigest(),
        "weights_sha256": result["weights_sha256"],
        "task_id": report["manifest"]["task"]["task_id"],
        "exact_success": result["exact_success"],
        "correct_instances": result["correct_instances"],
        "total_instances": result["total_instances"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze a reference B and record the scored holdout")
    run.add_argument("report", type=Path, help="write the audit, manifest and scores to a new file")
    run.add_argument("--seed", type=int, help="set the holdout seed for local reproduction")
    playback = commands.add_parser("replay", help="verify a recorded fixture offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_fixture(seed=args.seed)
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
