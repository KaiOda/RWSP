"""Run and replay one strict graph labeling fixture without an API provider."""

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
from .graph import (
    EDGES, FAMILY_VERSION, INFERENCE_WORK, NODE_COUNT, WEIGHT_COUNT, Graph, GraphGoal, evaluate_graph,
    reference_programmer, solve_graph,
)
from .neural import programmer_document, unique_fields

PROTOCOL = "rwsp-graph-fixture-v1"
HOLDOUT_SIZE = 8
CONFIG = ConstructionConfig("local", "graph-fixture", 1, inference_limit=INFERENCE_WORK)
DEVELOPMENT_GOAL = GraphGoal(((1, 1), (1, 1)), (0, 1, 0))
DEVELOPMENT_GRAPH = Graph((0, 1, 0, 1), ((0, 1), (1, 2)))
HOLDOUT_GOALS = (
    GraphGoal(((1, 0), (1, 1)), (0, 1, 0)),
    GraphGoal(((0, 1), (1, 1)), (0, 1, 0)),
    GraphGoal(((1, 1), (1, 0)), (0, 1, 0)),
    GraphGoal(((1, 1), (0, 1)), (0, 1, 0)),
)
ACTION_INSTRUCTIONS = """Construct B's weights analytically and submit one JSON action with action "submit",
a rationale, and either an artifact or a numerical row program. """
FAMILY_INSTRUCTIONS = f"""B receives a 25-scalar
task envelope: graph family ID 2, four allowed-label bits in node attribute then label
order, three compatibility bits for unordered label pairs 00, 01, 11, then 17 zeros.

C observes four binary node attributes in node ID order and then six undirected
edge bits for pairs 01, 02, 03, 12, 13, 23. B emits {WEIGHT_COUNT} weights in 16 affine rows,
one per assignment in lexicographic order from 0000 to 1111. Each row has its ten
observation weights and a bias. C emits the assignment of the highest score and
breaks ties by the lowest row index. Any non-finite score fails inference. A labeling
passes when each node has an allowed label and every present edge has a compatible
label pair. C receives no task fields. Each graph uses {INFERENCE_WORK} inference work units.

"""
INSTRUCTIONS = ACTION_INSTRUCTIONS + FAMILY_INSTRUCTIONS + ARTIFACT_INSTRUCTIONS


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _task_record(goal: GraphGoal, graphs: tuple[Graph, ...], *, family_version: str = FAMILY_VERSION) -> dict:
    return {
        "task_id": goal.task_id,
        "family_version": family_version,
        "goal": asdict(goal),
        "encoded": goal.envelope().encoded(),
        "instances": [{"instance_id": graph.instance_id, "graph": asdict(graph)} for graph in graphs],
    }


def _construct(constructor):
    development_task = _task_record(DEVELOPMENT_GOAL, (DEVELOPMENT_GRAPH,))
    development_task["instances"][0]["witness"] = solve_graph(DEVELOPMENT_GOAL, DEVELOPMENT_GRAPH)
    return run_construction(
        constructor, {DEVELOPMENT_GOAL.task_id: (DEVELOPMENT_GOAL, (DEVELOPMENT_GRAPH,))}, config=CONFIG,
        public_context=_json_bytes({
            "protocol": PROTOCOL,
            "instructions": INSTRUCTIONS,
            "config": asdict(CONFIG),
            "development_tasks": {DEVELOPMENT_GOAL.task_id: development_task},
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_graph(artifact, *task, **limits),
    )


def offline_constructor(_context: dict) -> ConstructorTurn:
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Generate all affine parameters that score candidate assignments by negated violation count.",
        "artifact": programmer_document(reference_programmer()),
    })


def draw_graph_holdout(seed: int) -> tuple[GraphGoal, tuple[Graph, ...]]:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("fixture seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    goal = HOLDOUT_GOALS[int(rng.random() * len(HOLDOUT_GOALS))]
    graphs = []
    seen = {DEVELOPMENT_GRAPH.instance_id}
    for _ in range(1024):
        attributes = tuple(int(rng.random() >= 0.5) for _ in range(NODE_COUNT))
        edges = tuple(edge for edge in EDGES if rng.random() >= 0.5)
        graph = Graph(attributes, edges)
        if len(set(attributes)) < 2 or not edges or graph.instance_id in seen or solve_graph(goal, graph) is None:
            continue
        seen.add(graph.instance_id)
        graphs.append(graph)
        if len(graphs) == HOLDOUT_SIZE:
            return goal, tuple(graphs)
    raise ValueError("could not draw eight distinct satisfiable graphs")


def _report(attempt, seed: int) -> dict:
    goal, graphs = draw_graph_holdout(seed)
    return {
        "protocol": PROTOCOL,
        "construction": attempt.audit_document(),
        "manifest": {
            "envelope_version": ENVELOPE_VERSION,
            "seed": f"{seed:032x}",
            "task": _task_record(goal, graphs),
        },
        "result": asdict(evaluate_graph(
            attempt.artifact, goal, graphs, generation_limit=CONFIG.generation_limit,
            inference_limit=CONFIG.inference_limit,
        )),
    }


def run_fixture(*, seed: int | None = None, constructor=offline_constructor, seed_source=randbits) -> dict:
    """Freeze B before drawing the held-out goal and graphs."""
    attempt = _construct(constructor)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    return _report(attempt, seed_source(128) if seed is None else seed)


def _without_elapsed(value: object) -> object:
    if type(value) is dict:
        return {
            key: 0 if key == "elapsed_ns" and type(field) is int and field >= 0 else _without_elapsed(field)
            for key, field in value.items()
        }
    if type(value) in (list, tuple):
        return [_without_elapsed(item) for item in value]
    return value


def _replay(report: dict, construct, report_for_seed) -> dict:
    try:
        event, = report["construction"]["events"]
        if "source" in event:
            field, payload = "program", event["source"]
        else:
            field, payload = "artifact", event["candidate"]
        turn = ConstructorTurn({
            "action": event["action"], "rationale": event["rationale"], field: payload,
        }, Usage(**event["usage"]))
        attempt = construct(lambda _: turn)
        if attempt.artifact is None:
            raise ValueError("recorded construction did not freeze an artifact")
        expected = report_for_seed(attempt, int(report["manifest"]["seed"], 16))
        if _json_bytes(_without_elapsed(expected)) != _json_bytes(_without_elapsed(report)):
            raise ValueError("recorded artifact, manifest, or outcome differs from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid graph fixture report") from error
    return expected


def replay(report: dict) -> dict:
    """Recreate the construction attempt, private draw, and score from the recording."""
    return _summary(_replay(report, _construct, _report))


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
