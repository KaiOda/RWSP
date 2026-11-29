"""Run and replay one strict relational fixture without an API provider."""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits

from .benchmark import ENVELOPE_VERSION, generate_weights
from .construction import (
    ARTIFACT_INSTRUCTIONS, ConstructionConfig, ConstructorTurn, Usage, run_construction,
)
from .neural import programmer_document, unique_fields
from .relational import (
    COMPOSITION_FAMILY_VERSION, ENTITY_COUNT, FAMILY_VERSION, INFERENCE_WORK, LINKS, ROUND_FAMILY_VERSION,
    ROUND_INFERENCE_WORK, ROUND_WEIGHT_COUNT, WEIGHT_COUNT, RelationalCompositionGoal, RelationalGoal,
    RelationalRule, Scene, composition_reference_programmer, evaluate_relational, reference_programmer,
    relational_expected, round_reference_programmer, score_relational,
)

PROTOCOL = "rwsp-relational-fixture-v1"
ROUND_PROTOCOL = "rwsp-relational-fixture-v2"
COMPOSITION_PROTOCOL = "rwsp-relational-fixture-v3"
HOLDOUT_SIZE = 8
CONFIG = ConstructionConfig("local", "relational-fixture", 1, inference_limit=INFERENCE_WORK)
ROUND_CONFIG = ConstructionConfig("local", "relational-round", 1, inference_limit=ROUND_INFERENCE_WORK)
COMPOSITION_CONFIG = ConstructionConfig("local", "relational-composition", 1, inference_limit=ROUND_INFERENCE_WORK)
DEVELOPMENT_GOAL = RelationalGoal(0, 0)
DEVELOPMENT_SCENE = Scene((0, 0, 1, 1), ((0, 1), (1, 2), (3, 2)))
ROUND_DEVELOPMENT_SCENES = (
    DEVELOPMENT_SCENE,
    Scene((0, 0, 0, 1), ((0, 1), (0, 3), (1, 0), (1, 3), (2, 1), (3, 1))),
)
TIERS = {
    RelationalRule.COLOR: "simple", RelationalRule.ANY: "interacting",
    RelationalRule.ALL: "quantifier", RelationalRule.UNLESS: "exception",
}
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
ROUND_ACTION_INSTRUCTIONS = """Construct B's weights analytically and submit one JSON action with action "submit",
a rationale, and either an artifact or a numerical row program. """
ROUND_FAMILY_INSTRUCTIONS = """B receives 25 integers. The first
is relational family ID 1, then binary source color and target color, then one-hot rule bits in
color, any, all, unless order, then 18 zeros. Each rule selects entities of the source color.
Color uses only that predicate and encodes target color as 0. Any requires an outgoing link
to a target of the target color. All requires at least one outgoing link and all outgoing
targets to have the target color. Unless starts with Any and excludes sources that have a
reciprocal link with an entity of the other target color.

"""
ROUND_ARCHITECTURE_INSTRUCTIONS = f"""C sees four binary entity colors and 12 directed link bits in source-major, target-minor
order, excluding self links. B emits {ROUND_WEIGHT_COUNT} weights. For each directed pair
in observation order, emit three affine rows with inputs (target color, outgoing link,
reverse link) and one bias per row. C applies ReLU. Then in entity ID order emit a row
for the entity's color and its nine outgoing activations in pair and row order, then its bias.
C emits that entity ID when its readout is at least 0.5. The per-scene inference limit is
{ROUND_INFERENCE_WORK} work units. C receives no task fields.

"""
ROUND_FAMILY_INSTRUCTIONS += ROUND_ARCHITECTURE_INSTRUCTIONS
ROUND_INSTRUCTIONS = ROUND_ACTION_INSTRUCTIONS + ROUND_FAMILY_INSTRUCTIONS + ARTIFACT_INSTRUCTIONS
COMPOSITION_FAMILY_INSTRUCTIONS = """B receives 25 integers. The first is relational family
ID 1, then binary source and target colors, then one-hot rule bits in color, any, all order,
then a binary reciprocal exception bit, a version marker 1, and 17 zeros. Every rule selects
entities of the source color. Color uses only that predicate and encodes target color and
exception as 0. Any requires an outgoing link to a target of the target color. All requires
at least one outgoing link and every outgoing target to have the target color. When the
exception bit is set, exclude the source if any outgoing target of the target color links
back to it.

""" + ROUND_ARCHITECTURE_INSTRUCTIONS


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _scene_record(scene: Scene) -> dict:
    return {"instance_id": scene.instance_id, "scene": asdict(scene)}


def _task_record(goal: RelationalGoal, scenes: tuple[Scene, ...]) -> dict:
    fields = {"source_color": goal.source_color, "target_color": goal.target_color}
    version = FAMILY_VERSION
    if goal.rule is not None:
        version = ROUND_FAMILY_VERSION
        fields["rule"] = goal.rule.value
    if isinstance(goal, RelationalCompositionGoal):
        version = COMPOSITION_FAMILY_VERSION
        fields["exclude_reciprocal"] = goal.exclude_reciprocal
    return {
        "task_id": goal.task_id,
        "family_version": version,
        "goal": fields,
        "encoded": goal.envelope().encoded(),
        "instances": [_scene_record(scene) for scene in scenes],
    }


def round_development_tasks() -> tuple[tuple[RelationalGoal, tuple[Scene, ...]], ...]:
    return tuple((RelationalGoal(0, 0, rule), ROUND_DEVELOPMENT_SCENES) for rule in RelationalRule)


def composition_development_tasks() -> tuple[tuple[RelationalCompositionGoal, tuple[Scene, ...]], ...]:
    """Publish only the color filter and existential rule without an exception."""
    return tuple(
        (RelationalCompositionGoal(0, 0, rule), ROUND_DEVELOPMENT_SCENES)
        for rule in (RelationalRule.COLOR, RelationalRule.ANY)
    )


def composition_tier(goal: RelationalCompositionGoal) -> str:
    return "exception" if goal.rule is RelationalRule.ALL and goal.exclude_reciprocal else TIERS[goal.rule]


def _construct(constructor, protocol: str):
    if protocol == COMPOSITION_PROTOCOL:
        tasks = composition_development_tasks()
        config = COMPOSITION_CONFIG
        instructions = ROUND_ACTION_INSTRUCTIONS + COMPOSITION_FAMILY_INSTRUCTIONS + ARTIFACT_INSTRUCTIONS
    elif protocol == ROUND_PROTOCOL:
        tasks = round_development_tasks()
        config, instructions = ROUND_CONFIG, ROUND_INSTRUCTIONS
    elif protocol == PROTOCOL:
        tasks = ((DEVELOPMENT_GOAL, (DEVELOPMENT_SCENE,)),)
        config, instructions = CONFIG, INSTRUCTIONS
    else:
        raise ValueError("unknown relational fixture protocol")
    records = {}
    for goal, scenes in tasks:
        record = _task_record(goal, scenes)
        for scene, instance in zip(scenes, record["instances"], strict=True):
            instance["expected"] = relational_expected(goal, scene)
        records[goal.task_id] = record
    return run_construction(
        constructor, {goal.task_id: (goal, scenes) for goal, scenes in tasks}, config=config,
        public_context=_json_bytes({
            "protocol": protocol,
            "instructions": instructions,
            "config": asdict(config),
            "development_tasks": records,
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_relational(artifact, *task, **limits),
    )


def offline_constructor(context: dict) -> ConstructorTurn:
    if context.get("protocol") == COMPOSITION_PROTOCOL:
        return ConstructorTurn({
            "action": "submit",
            "rationale": "Compose matching-neighbor, universal, and reciprocal-exception readout coefficients.",
            "artifact": programmer_document(composition_reference_programmer()),
        })
    if context.get("protocol") == ROUND_PROTOCOL:
        return ConstructorTurn({
            "action": "submit",
            "rationale": "Detect matching and nonmatching neighbors with ReLU and gate the readout by the rule bits.",
            "artifact": programmer_document(round_reference_programmer()),
        })
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Use binary color equality in each ReLU conjunction and sum matching outgoing links.",
        "artifact": programmer_document(reference_programmer()),
    })


def _seeded(seed: int) -> Random:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("fixture seed must be a 128-bit unsigned integer")
    return Random(seed)


def _random_scene(rng: Random) -> Scene:
    colors = tuple(int(rng.random() >= 0.5) for _ in range(ENTITY_COUNT))
    links = tuple(link for link in LINKS if rng.random() >= 0.5)
    return Scene(colors, links)


def _draw(seed: int) -> tuple[RelationalGoal, tuple[Scene, ...]]:
    rng = _seeded(seed)
    goals = (RelationalGoal(0, 1), RelationalGoal(1, 0), RelationalGoal(1, 1))
    goal = goals[int(rng.random() * len(goals))]
    scenes = []
    seen = {DEVELOPMENT_SCENE.instance_id}
    for _ in range(1024):
        scene = _random_scene(rng)
        if scene.instance_id in seen or not 0 < len(relational_expected(goal, scene)) < ENTITY_COUNT:
            continue
        seen.add(scene.instance_id)
        scenes.append(scene)
        if len(scenes) == HOLDOUT_SIZE:
            return goal, tuple(scenes)
    raise ValueError("could not draw eight distinct relational scenes")


def _draw_scenes(rng: Random, seen: set[str], witness: Callable[[Scene], bool]) -> tuple[Scene, ...]:
    scenes = []
    for _ in range(1024):
        scene = _random_scene(rng)
        if scene.instance_id in seen or (not scenes and not witness(scene)):
            continue
        seen.add(scene.instance_id)
        scenes.append(scene)
        if len(scenes) == HOLDOUT_SIZE:
            return tuple(scenes)
    raise ValueError("could not draw relational scenes with a distinguishing witness")


def draw_relational_round(seed: int) -> tuple[tuple[RelationalGoal, tuple[Scene, ...]], ...]:
    """Draw the ordered v2 holdout, with a shared scene batch for Any and Unless."""
    rng = _seeded(seed)
    color_pairs = ((0, 1), (1, 0), (1, 1))
    source, target = color_pairs[int(rng.random() * len(color_pairs))]
    simple = RelationalGoal(1, 0, RelationalRule.COLOR)
    any_goal = RelationalGoal(source, target, RelationalRule.ANY)
    all_goal = RelationalGoal(source, target, RelationalRule.ALL)
    unless_goal = RelationalGoal(source, target, RelationalRule.UNLESS)
    development = tuple(goal for goal, _ in round_development_tasks())
    for _ in range(32):
        seen = {scene.instance_id for scene in ROUND_DEVELOPMENT_SCENES}
        simple_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(simple, scene)) < ENTITY_COUNT
        ))
        all_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(all_goal, scene)) < len(relational_expected(any_goal, scene))
        ))
        paired_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(unless_goal, scene)) < len(relational_expected(any_goal, scene))
        ))
        tasks = ((simple, simple_scenes), (any_goal, paired_scenes), (all_goal, all_scenes), (unless_goal, paired_scenes))
        witnesses = simple_scenes + all_scenes + paired_scenes
        goals = development + tuple(goal for goal, _ in tasks)
        signatures = {tuple(relational_expected(goal, scene) for scene in witnesses) for goal in goals}
        if len(signatures) == len(goals):
            return tasks
    raise ValueError("could not distinguish relational task behaviors on sampled scenes")


def draw_relational_composition_round(seed: int) -> tuple[tuple[RelationalCompositionGoal, tuple[Scene, ...]], ...]:
    """Draw v3 goals with witnesses for the quantifier and exception on the same colors."""
    rng = _seeded(seed)
    source, target = (int(rng.random() >= 0.5) for _ in range(2))
    simple = RelationalCompositionGoal(1, 0, RelationalRule.COLOR)
    any_goal = RelationalCompositionGoal(source, target, RelationalRule.ANY, True)
    all_goal = RelationalCompositionGoal(source, target, RelationalRule.ALL)
    all_except = RelationalCompositionGoal(source, target, RelationalRule.ALL, True)
    development = tuple(goal for goal, _ in composition_development_tasks())
    for _ in range(32):
        seen = {scene.instance_id for scene in ROUND_DEVELOPMENT_SCENES}
        simple_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(simple, scene)) < ENTITY_COUNT
        ))
        all_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(all_except, scene)) < len(relational_expected(all_goal, scene))
        ))
        paired_scenes = _draw_scenes(rng, seen, lambda scene: (
            0 < len(relational_expected(all_except, scene)) < len(relational_expected(any_goal, scene))
        ))
        tasks = ((simple, simple_scenes), (any_goal, paired_scenes), (all_goal, all_scenes), (all_except, paired_scenes))
        witnesses = ROUND_DEVELOPMENT_SCENES + simple_scenes + all_scenes + paired_scenes
        goals = development + tuple(goal for goal, _ in tasks)
        signatures = {tuple(relational_expected(goal, scene) for scene in witnesses) for goal in goals}
        if len(signatures) == len(goals):
            return tasks
    raise ValueError("could not distinguish relational composition behaviors on sampled scenes")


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


def _report_round(attempt, seed: int, protocol: str) -> dict:
    composition = protocol == COMPOSITION_PROTOCOL
    draw = draw_relational_composition_round if composition else draw_relational_round
    config = COMPOSITION_CONFIG if composition else ROUND_CONFIG
    tasks = draw(seed)
    records = []
    results = {}
    tiers = {}
    for goal, scenes in tasks:
        tier = composition_tier(goal) if composition else TIERS[goal.rule]
        records.append({**_task_record(goal, scenes), "tier": tier})
        result = evaluate_relational(
            attempt.artifact, goal, scenes, generation_limit=config.generation_limit,
            inference_limit=config.inference_limit,
        )
        results[goal.task_id] = asdict(result)
        tiers[tier] = {
            "correct_tasks": int(result.exact_success), "total_tasks": 1,
            "correct_instances": result.correct_instances, "total_instances": result.total_instances,
        }
    totals = {
        "correct_tasks": sum(tier["correct_tasks"] for tier in tiers.values()), "total_tasks": len(tasks),
        "correct_instances": sum(tier["correct_instances"] for tier in tiers.values()),
        "total_instances": sum(tier["total_instances"] for tier in tiers.values()),
    }
    _, (any_goal, paired_scenes), _, (exception_goal, _) = tasks
    swaps = []
    for source, destination in ((any_goal, exception_goal), (exception_goal, any_goal)):
        generation = generate_weights(
            attempt.artifact, source.envelope(), ROUND_WEIGHT_COUNT, generation_limit=config.generation_limit,
        )
        result = score_relational(
            generation.weights, destination, paired_scenes, inference_limit=config.inference_limit,
        )
        swaps.append({"from_task_id": source.task_id, "to_task_id": destination.task_id, "result": asdict(result)})
    return {
        "protocol": protocol,
        "construction": attempt.audit_document(),
        "manifest": {
            "envelope_version": ENVELOPE_VERSION, "seed": f"{seed:032x}", "tasks": records,
            "conditioning_pair": {
                "task_ids": (any_goal.task_id, exception_goal.task_id), "instance_id": paired_scenes[0].instance_id,
            },
        },
        "result": {
            "exact_success": totals["correct_tasks"] == totals["total_tasks"],
            **totals, "tiers": tiers, "tasks": results, "weight_swaps": swaps,
        },
    }


def run_fixture(
    *, seed: int | None = None, constructor=offline_constructor, seed_source=randbits,
    full_round: bool = False, protocol: str | None = None,
) -> dict:
    """Close the audited construction attempt before sampling any held-out inputs."""
    if protocol is None:
        protocol = ROUND_PROTOCOL if full_round else PROTOCOL
    elif full_round and protocol != ROUND_PROTOCOL:
        raise ValueError("full_round selects the v2 fixture protocol")
    attempt = _construct(constructor, protocol)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    seed = seed_source(128) if seed is None else seed
    return _report(attempt, seed) if protocol == PROTOCOL else _report_round(attempt, seed, protocol)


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
        protocol = report["protocol"]
        if protocol not in (PROTOCOL, ROUND_PROTOCOL, COMPOSITION_PROTOCOL):
            raise ValueError("unknown relational fixture protocol")
        event, = report["construction"]["events"]
        field = "program" if "source" in event else "artifact"
        payload = event["source"] if field == "program" else event["candidate"]
        turn = ConstructorTurn({
            "action": event["action"], "rationale": event["rationale"], field: payload,
        }, Usage(**event["usage"]))
        attempt = _construct(lambda _: turn, protocol)
        if attempt.artifact is None:
            raise ValueError("recorded construction did not freeze an artifact")
        seed = int(report["manifest"]["seed"], 16)
        expected = _report(attempt, seed) if protocol == PROTOCOL else _report_round(attempt, seed, protocol)
        if not _same_recording(expected, report):
            raise ValueError("recorded artifact, manifest, or outcome differs from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid relational fixture report") from error
    return _summary(expected)


def _summary(report: dict) -> dict:
    result = report["result"]
    summary = {
        "artifact_sha256": report["construction"]["receipt"]["sha256"],
        "manifest_sha256": sha256(_json_bytes(report["manifest"])).hexdigest(),
        "exact_success": result["exact_success"],
        "correct_instances": result["correct_instances"],
        "total_instances": result["total_instances"],
    }
    if report["protocol"] in (ROUND_PROTOCOL, COMPOSITION_PROTOCOL):
        return {
            **summary, "correct_tasks": result["correct_tasks"], "total_tasks": result["total_tasks"], "tiers": result["tiers"],
            "weight_swaps": [
                {
                    "from_task_id": swap["from_task_id"], "to_task_id": swap["to_task_id"],
                    "exact_success": swap["result"]["exact_success"],
                    "correct_instances": swap["result"]["correct_instances"],
                    "total_instances": swap["result"]["total_instances"],
                }
                for swap in result["weight_swaps"]
            ],
        }
    return {**summary, "weights_sha256": result["weights_sha256"], "task_id": report["manifest"]["task"]["task_id"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze a reference B and record the scored holdout")
    run.add_argument("report", type=Path, help="write the audit, manifest and scores to a new file")
    run.add_argument("--seed", type=int, help="set the holdout seed for local reproduction")
    split = run.add_mutually_exclusive_group()
    split.add_argument("--round", dest="protocol", action="store_const", const=ROUND_PROTOCOL, help="run the v2 split")
    split.add_argument("--composition-round", dest="protocol", action="store_const", const=COMPOSITION_PROTOCOL,
                       help="run the v3 composition split")
    playback = commands.add_parser("replay", help="verify a recorded fixture offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_fixture(seed=args.seed, protocol=args.protocol)
            with args.report.open("xb") as stream:
                stream.write(_json_bytes(report) + b"\n")
            summary = _summary(report)
        else:
            summary = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return int(not summary["exact_success"])
