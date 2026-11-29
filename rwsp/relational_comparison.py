"""Run and replay a paired relational round without an API provider."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .baselines import BaselineTurn
from .benchmark import generate_weights
from .construction import Usage
from .direct import WEIGHTS, PairedInstance, PairedTask, SessionFactory, replay_comparison, run_comparison
from .neural import unique_fields
from .relational import (
    COMPOSITION_FAMILY_VERSION, ENTITY_COUNT, FAMILY_VERSION, LINKS, ROUND_FAMILY_VERSION, ROUND_WEIGHT_COUNT,
    WEIGHT_COUNT, RelationalCompositionGoal, RelationalGoal, RelationalRule, Scene, composition_reference_programmer,
    relational_expected, relational_matches, relational_observation, score_relational,
)
from .relational_demo import ROUND_CONFIG, ROUND_PROTOCOL, draw_relational_round
from .relational_demo import replay as replay_relational
from .relational_demo import run_fixture as run_relational

OBSERVATION = (
    "Four entity color bits in entity ID order, followed by twelve directed link bits in source-major "
    "and target-minor order, excluding self-links. Return the selected entity IDs."
)
GOAL = "Select sources of source_color with an outgoing link to a target of target_color."
ARCHITECTURE = (
    f"Return {WEIGHT_COUNT} finite scalars. For each directed pair in observation order emit one affine row "
    "(source color weight, target color weight, link bit weight, bias) followed by ReLU. In entity ID "
    "order emit a readout row (three outgoing activation weights in target ID order, bias). Select an "
    "entity when its readout is at least 0.5."
)
ROUND_GOAL = (
    "Select entities of source_color. Under color, that is the only condition. Under any, require an "
    "outgoing link to a target of target_color. Under all, require at least one outgoing link and all "
    "outgoing targets to have target_color. Under unless, require the any condition and exclude an "
    "entity if it has a reciprocal link with an entity of the other target color."
)
COMPOSITION_GOAL = (
    "Select entities of source_color. Under color, that is the only condition. Under any, require an "
    "outgoing target of target_color. Under all, require at least one outgoing target and require every "
    "outgoing target to have target_color. When exclude_reciprocal is true, exclude a source if any "
    "outgoing target of target_color has a link back to it."
)
ROUND_ARCHITECTURE = (
    f"Return {ROUND_WEIGHT_COUNT} finite scalars. For each directed pair in observation order emit three "
    "affine rows, each with target color, outgoing link, reverse link and bias coefficients. Apply ReLU. "
    "Then for each entity in ID order emit one affine row with coefficients for its color, nine outgoing "
    "activations in pair and row order, and bias. Select an entity when its readout is at least 0.5."
)


def _answer_failure(answer: object, goal: RelationalGoal, scene: Scene) -> str | None:
    if type(answer) not in (list, tuple) or any(type(entity) is not int for entity in answer):
        return "invalid_answer"
    return None if relational_matches(answer, goal, scene) else "constraint_mismatch"


def paired_task(goal: RelationalGoal, scenes: tuple[Scene, ...], recursive_result: dict) -> PairedTask:
    """Pair the live relational result with the same goal and ordered scenes."""
    fields = asdict(goal)
    if isinstance(goal, RelationalCompositionGoal):
        version, criteria, architecture = COMPOSITION_FAMILY_VERSION, COMPOSITION_GOAL, ROUND_ARCHITECTURE
    elif goal.rule is None:
        del fields["rule"]
        version, criteria, architecture = FAMILY_VERSION, GOAL, ARCHITECTURE
    else:
        version, criteria, architecture = ROUND_FAMILY_VERSION, ROUND_GOAL, ROUND_ARCHITECTURE
    return PairedTask(
        goal.task_id, version, {"goal": fields, "criteria": criteria, "observation_schema": OBSERVATION},
        architecture,
        tuple(PairedInstance(
            scene.instance_id, relational_observation(scene),
            lambda answer, scene=scene: _answer_failure(answer, goal, scene),
        ) for scene in scenes),
        recursive_result, lambda values, limit: asdict(score_relational(values, goal, scenes, inference_limit=limit)),
    )


def _round_weights(goal: RelationalGoal) -> tuple[int, ...]:
    target = goal.target_color
    # Emit the coefficients for matching, nonmatching, and reciprocal nonmatching neighbors.
    pair = (
        2 * target - 1, 1, 0, -target,
        1 - 2 * target, 1, 0, target - 1,
        1 - 2 * target, 1, 1, target - 2,
    )
    neighbor = {
        RelationalRule.COLOR: (0, 0, 0), RelationalRule.ANY: (1, 0, 0),
        RelationalRule.ALL: (1, -3, 0), RelationalRule.UNLESS: (1, 0, -3),
    }[goal.rule]
    readout = (
        8 * goal.source_color - 4, *neighbor * (ENTITY_COUNT - 1),
        int(goal.rule is RelationalRule.COLOR) - 4 * goal.source_color,
    )
    return pair * len(LINKS) + readout * ENTITY_COUNT


def offline_session(method: str, _session_id: str, _profile: dict):
    """Create a local fixture session that uses only its supplied public context."""
    def request(context):
        fields = context["task"]["goal"]
        colors = (fields["source_color"], fields["target_color"])
        rule = RelationalRule(fields["rule"])
        if context["task"]["family_version"] == COMPOSITION_FAMILY_VERSION:
            goal = RelationalCompositionGoal(*colors, rule, fields["exclude_reciprocal"])
        else:
            goal = RelationalGoal(*colors, rule)
        if method == WEIGHTS:
            if isinstance(goal, RelationalCompositionGoal):
                weights = generate_weights(composition_reference_programmer(), goal.envelope(), ROUND_WEIGHT_COUNT).weights
                return BaselineTurn(weights, Usage(0, 0, 0))
            return BaselineTurn(_round_weights(goal), Usage(0, 0, 0))
        bits = context["observation"]
        scene = Scene(
            tuple(bits[:ENTITY_COUNT]),
            tuple(link for link, present in zip(LINKS, bits[ENTITY_COUNT:], strict=True) if present),
        )
        return BaselineTurn(relational_expected(goal, scene), Usage(0, 0, 0))

    return request


def _paired_round(recursive: dict) -> tuple[PairedTask, ...]:
    if recursive["protocol"] != ROUND_PROTOCOL:
        raise ValueError("comparison requires the tiered relational round")
    seed = int(recursive["manifest"]["seed"], 16)
    results = recursive["result"]["tasks"]
    return tuple(
        paired_task(goal, scenes, {"task_id": goal.task_id, "result": results[goal.task_id]})
        for goal, scenes in draw_relational_round(seed)
    )


def run_fixture(*, seed: int | None = None, open_session: SessionFactory = offline_session) -> dict:
    recursive = run_relational(seed=seed, full_round=True)
    return {
        "recursive": recursive,
        "comparison": run_comparison(_paired_round(recursive), open_session, inference_limit=ROUND_CONFIG.inference_limit),
    }


def replay(report: dict) -> dict:
    if type(report) is not dict or report.keys() != {"recursive", "comparison"}:
        raise ValueError("invalid relational comparison recording")
    recursive = report["recursive"]
    replay_relational(recursive)
    return replay_comparison(_paired_round(recursive), report["comparison"], inference_limit=ROUND_CONFIG.inference_limit)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze the reference B and record paired direct sessions")
    run.add_argument("report", type=Path, help="write benchmark and comparison evidence to a new file")
    run.add_argument("--seed", type=int, help="set the holdout seed for local reproduction")
    playback = commands.add_parser("replay", help="verify a recorded comparison offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_fixture(seed=args.seed)
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, separators=(",", ":"), allow_nan=False)
                stream.write("\n")
            comparison = report["comparison"]
        else:
            comparison = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(comparison["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
