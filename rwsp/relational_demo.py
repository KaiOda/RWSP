"""Run and replay one strict relational fixture without an API provider."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits

from .benchmark import ENVELOPE_VERSION
from .construction import (
    ARTIFACT_INSTRUCTIONS, ConstructionConfig, ConstructorTurn, Usage, run_construction,
)
from .neural import programmer_document, unique_fields
from .relational import (
    ENTITY_COUNT, FAMILY_VERSION, INFERENCE_WORK, LINKS, WEIGHT_COUNT, RelationalGoal, Scene, evaluate_relational,
    reference_programmer, relational_expected,
)

PROTOCOL = "rwsp-relational-fixture-v1"
HOLDOUT_SIZE = 8
CONFIG = ConstructionConfig("local", "relational-fixture", 1, inference_limit=INFERENCE_WORK)
DEVELOPMENT_GOAL = RelationalGoal(0, 0)
DEVELOPMENT_SCENE = Scene((0, 0, 1, 1), ((0, 1), (1, 2), (3, 2)))
INSTRUCTIONS = f"""Construct B's weights analytically and submit one JSON action with action "submit",
a rationale, and either an artifact or a numerical row program. The 25-scalar task envelope
given to B contains relational family ID 1, binary source color, binary target color, then 22 zeros.
The goal selects each source of the specified color with an outgoing link to at least one target
of the specified target color. C sees four binary entity colors, then 12 directed link bits in
source-major, target-minor order, excluding self links. C emits the set of selected entity IDs.

B emits {WEIGHT_COUNT} weights. For each link in observation order emit one affine row
(source color weight, target color weight, link bit weight, bias). C applies ReLU. In entity ID
order emit one readout row (weights for its three outgoing activations in target ID order, bias).
C emits that entity ID when its readout is at least 0.5. The inference limit covers {INFERENCE_WORK}
work units per scene. C receives no task fields.

""" + ARTIFACT_INSTRUCTIONS


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _scene_record(scene: Scene) -> dict:
    return {"instance_id": scene.instance_id, "scene": asdict(scene)}


def _task_record(goal: RelationalGoal, scenes: tuple[Scene, ...]) -> dict:
    return {
        "task_id": goal.task_id,
        "family_version": FAMILY_VERSION,
        "goal": asdict(goal),
        "encoded": goal.envelope().encoded(),
        "instances": [_scene_record(scene) for scene in scenes],
    }


def _construct(constructor):
    public_task = _task_record(DEVELOPMENT_GOAL, (DEVELOPMENT_SCENE,))
    public_task["instances"][0]["expected"] = relational_expected(DEVELOPMENT_GOAL, DEVELOPMENT_SCENE)
    return run_construction(
        constructor, {DEVELOPMENT_GOAL.task_id: (DEVELOPMENT_GOAL, (DEVELOPMENT_SCENE,))}, config=CONFIG,
        public_context=_json_bytes({
            "protocol": PROTOCOL,
            "instructions": INSTRUCTIONS,
            "config": asdict(CONFIG),
            "development_tasks": {DEVELOPMENT_GOAL.task_id: public_task},
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_relational(artifact, *task, **limits),
    )


def offline_constructor(_context: dict) -> ConstructorTurn:
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Use binary color equality in each ReLU conjunction and sum matching outgoing links.",
        "artifact": programmer_document(reference_programmer()),
    })


def _draw(seed: int) -> tuple[RelationalGoal, tuple[Scene, ...]]:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("fixture seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    goals = (RelationalGoal(0, 1), RelationalGoal(1, 0), RelationalGoal(1, 1))
    goal = goals[int(rng.random() * len(goals))]
    scenes = []
    seen = {DEVELOPMENT_SCENE.instance_id}
    for _ in range(1024):
        colors = tuple(int(rng.random() >= 0.5) for _ in range(ENTITY_COUNT))
        links = tuple(link for link in LINKS if rng.random() >= 0.5)
        scene = Scene(colors, links)
        if scene.instance_id in seen or not 0 < len(relational_expected(goal, scene)) < ENTITY_COUNT:
            continue
        seen.add(scene.instance_id)
        scenes.append(scene)
        if len(scenes) == HOLDOUT_SIZE:
            return goal, tuple(scenes)
    raise ValueError("could not draw eight distinct relational scenes")


def _report(attempt, seed: int) -> dict:
    goal, scenes = _draw(seed)
    return {
        "protocol": PROTOCOL,
        "construction": attempt.audit_document(),
        "manifest": {
            "envelope_version": ENVELOPE_VERSION,
            "seed": f"{seed:032x}",
            "task": _task_record(goal, scenes),
        },
        "result": asdict(evaluate_relational(
            attempt.artifact, goal, scenes, generation_limit=CONFIG.generation_limit,
            inference_limit=CONFIG.inference_limit,
        )),
    }


def run_fixture(*, seed: int | None = None, constructor=offline_constructor, seed_source=randbits) -> dict:
    """Close the audited construction attempt before sampling any held-out inputs."""
    attempt = _construct(constructor)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    return _report(attempt, seed_source(128) if seed is None else seed)


def _same_recording(expected: object, recorded: object) -> bool:
    if type(expected) is dict:
        return type(recorded) is dict and expected.keys() == recorded.keys() and all(
            type(recorded[key]) is int and recorded[key] >= 0 if key == "elapsed_ns"
            else _same_recording(value, recorded[key])
            for key, value in expected.items()
        )
    if type(expected) in (tuple, list):
        return type(recorded) in (tuple, list) and len(expected) == len(recorded) and all(
            _same_recording(a, b) for a, b in zip(expected, recorded, strict=True)
        )
    return type(expected) is type(recorded) and expected == recorded


def replay(report: dict) -> dict:
    """Replay the recorded submission, draw, generated weights, and exact outcomes."""
    try:
        event, = report["construction"]["events"]
        field = "program" if "source" in event else "artifact"
        payload = event["source"] if field == "program" else event["candidate"]
        turn = ConstructorTurn({
            "action": event["action"], "rationale": event["rationale"], field: payload,
        }, Usage(**event["usage"]))
        attempt = _construct(lambda _: turn)
        if attempt.artifact is None:
            raise ValueError("recorded construction did not freeze an artifact")
        expected = _report(attempt, int(report["manifest"]["seed"], 16))
        if not _same_recording(expected, report):
            raise ValueError("recorded artifact, manifest, or outcome differs from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid relational fixture report") from error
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
