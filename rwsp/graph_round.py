"""Run and replay a tiered graph constraints benchmark without an API provider."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from secrets import randbits

from .benchmark import ENVELOPE_VERSION, GRAPH
from .construction import ARTIFACT_INSTRUCTIONS, ConstructionConfig, ConstructorTurn, run_construction
from .graph import ASSIGNMENTS, EDGES, LABELS, NODE_COUNT, Assignment, Graph, GraphResult
from .graph import reference_programmer as local_reference_programmer
from .graph_constraints import (
    FAMILY_VERSION, INFERENCE_WORK, WEIGHT_COUNT, GraphConstraintGoal, evaluate_graph, graph_matches,
    reference_programmer, solve_graph,
)
from .graph_demo import DEVELOPMENT_GRAPH, _json_bytes, _replay, _task_record
from .neural import FrozenProgrammer, programmer_document, unique_fields

PROTOCOL = "rwsp-graph-constraints-round-v2"
MANIFEST_VERSION = "rwsp-graph-round-manifest-v2"
CONFIG = ConstructionConfig("local", "graph-constraints-round", 1, inference_limit=INFERENCE_WORK)
HOLDOUT_SIZE = 8
UNRESTRICTED = (1, 1)
UNBOUNDED = (0, NODE_COUNT)
COMPATIBILITY_RULES = ((0, 1, 0), (1, 1, 0), (0, 1, 1))

FAMILY_INSTRUCTIONS = f"""The 25-scalar task envelope
starts with graph family ID {GRAPH}, four allowed-label bits in node attribute then label order,
three compatibility bits for unordered label pairs 00, 01, 11, and version bit 1. The next five
bits allow counts of label 1 from 0 through {NODE_COUNT}, inclusive, followed by 11 zeros. An
assignment satisfies the goal if the node labels, edge label pairs and total count are allowed.

C observes four binary node attributes in node ID order and six undirected edge bits for pairs
01, 02, 03, 12, 13, 23. B emits {WEIGHT_COUNT} weights in 16 affine rows, one per assignment in
lexicographic order from 0000 to 1111. Each row has its ten observation weights and then its bias.
C emits the assignment of the highest score and breaks ties by the lowest row index. Any non-finite
score fails inference. C receives no task fields. Each graph costs {INFERENCE_WORK} inference work units.

"""
INSTRUCTIONS = """Construct B's weights analytically and submit one JSON action with action "submit",
a rationale, and either an artifact or a numerical row program. """ + FAMILY_INSTRUCTIONS + ARTIFACT_INSTRUCTIONS

type GraphTask = tuple[GraphConstraintGoal, tuple[Graph, ...]]
type TieredGraphTask = tuple[str, GraphConstraintGoal, tuple[Graph, ...]]


def graph_development_tasks() -> tuple[GraphTask, ...]:
    goals = (
        GraphConstraintGoal((UNRESTRICTED, UNRESTRICTED), (0, 1, 0), UNBOUNDED),
        GraphConstraintGoal(((1, 0), UNRESTRICTED), (1, 1, 0), (1, 1)),
        GraphConstraintGoal(((0, 1), UNRESTRICTED), (0, 1, 1), (3, 3)),
        GraphConstraintGoal((UNRESTRICTED, (1, 0)), (1, 1, 0), (2, 2)),
        GraphConstraintGoal((UNRESTRICTED, (0, 1)), (0, 1, 1), (2, 2)),
    )
    return tuple((goal, (DEVELOPMENT_GRAPH,)) for goal in goals)


def _accepted_assignments(goal: GraphConstraintGoal, graph: Graph) -> tuple[Assignment, ...]:
    return tuple(assignment for assignment in ASSIGNMENTS if graph_matches(assignment, goal, graph))


def _eligible(goal: GraphConstraintGoal, graph: Graph) -> bool:
    witness = solve_graph(goal, graph)
    return witness is not None and graph_matches(witness, goal, graph)


def _draw_graphs(candidates: list[Graph], goals: tuple[GraphConstraintGoal, ...], seen: set[Graph]) -> tuple[Graph, ...]:
    graphs = []
    for graph in candidates:
        if graph not in seen and all(_eligible(goal, graph) for goal in goals):
            graphs.append(graph)
            seen.add(graph)
            if len(graphs) == HOLDOUT_SIZE:
                return tuple(graphs)
    raise ValueError("could not draw eight distinct satisfiable graphs")


def draw_graph_round(seed: int) -> tuple[TieredGraphTask, ...]:
    """Draw two local tasks and a quota-only conditioning pair with shared inputs."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("graph round seed must be a 128-bit unsigned integer")
    rng = Random(seed)
    attribute = int(rng.random() * len(LABELS))
    label = int(rng.random() * len(LABELS))
    allowed_labels = tuple((1 - label, label) if value == attribute else UNRESTRICTED for value in LABELS)
    # The development quota tasks pair each fixed label with the rule allowing that label's same-label edge.
    quota_rules = tuple(rule for rule in COMPATIBILITY_RULES if not rule[2 * label])
    quota_rule = quota_rules[int(rng.random() * len(quota_rules))]
    local = tuple(GraphConstraintGoal(allowed_labels, rule, UNBOUNDED) for rule in COMPATIBILITY_RULES if rule != quota_rule)
    quota = tuple(GraphConstraintGoal(allowed_labels, quota_rule, (count, count)) for count in (1 + label, 2 + label))

    development = graph_development_tasks()
    public_graphs = tuple(dict.fromkeys(graph for _, graphs in development for graph in graphs))
    graph_pool = tuple(
        Graph(attributes, tuple(edge for edge, present in zip(EDGES, edge_bits, strict=True) if present))
        for attributes in ASSIGNMENTS if set(attributes) == {0, 1}
        for edge_bits in product(LABELS, repeat=len(EDGES)) if any(edge_bits)
    )
    goals = tuple(goal for goal, _ in development) + local + quota
    for _ in range(32):
        # Use Random.random's stable sequence so the ordering and replay do not depend on shuffle internals.
        candidates = sorted(graph_pool, key=lambda _: rng.random())
        seen = set(public_graphs)
        paired_graphs = _draw_graphs(candidates, quota, seen)
        local_tasks = tuple(("local", goal, _draw_graphs(candidates, (goal,), seen)) for goal in local)
        graphs = paired_graphs + public_graphs + tuple(graph for _, _, batch in local_tasks for graph in batch)
        signatures = {tuple(_accepted_assignments(goal, graph) for graph in graphs) for goal in goals}
        if len(signatures) == len(goals):
            return local_tasks + tuple(("quota", goal, paired_graphs) for goal in quota)
    raise ValueError("could not distinguish graph task behaviors on sampled graphs")


def _construct(constructor):
    tasks = graph_development_tasks()
    records = {}
    for goal, graphs in tasks:
        record = _task_record(goal, graphs, family_version=FAMILY_VERSION)
        for graph, instance in zip(graphs, record["instances"], strict=True):
            instance["witness"] = solve_graph(goal, graph)
        records[goal.task_id] = record
    return run_construction(
        constructor, {goal.task_id: (goal, graphs) for goal, graphs in tasks}, config=CONFIG,
        public_context=_json_bytes({
            "protocol": PROTOCOL, "instructions": INSTRUCTIONS, "config": asdict(CONFIG), "development_tasks": records,
        }),
        evaluate_task=lambda artifact, task, **limits: evaluate_graph(artifact, *task, **limits),
    )


def offline_constructor(_context: dict) -> ConstructorTurn:
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Generate affine candidate scores that penalize each node, edge, and quota violation.",
        "artifact": programmer_document(reference_programmer()),
    })


def _breakdown(results: tuple[GraphResult, ...]) -> dict:
    return {
        "correct_tasks": sum(result.exact_success for result in results),
        "total_tasks": len(results),
        "correct_instances": sum(result.correct_instances for result in results),
        "total_instances": sum(result.total_instances for result in results),
        "task_failures": dict(Counter(result.failure for result in results if result.failure is not None)),
        "instance_failures": dict(Counter(
            instance.failure for result in results for instance in result.instances if instance.failure is not None
        )),
        "unscored_instances": sum(result.total_instances - len(result.instances) for result in results),
    }


def _evaluate(artifact: FrozenProgrammer | bytes, tasks: tuple[TieredGraphTask, ...]) -> dict:
    results = {
        goal.task_id: evaluate_graph(
            artifact, goal, graphs, generation_limit=CONFIG.generation_limit, inference_limit=CONFIG.inference_limit,
        )
        for _, goal, graphs in tasks
    }
    return {
        "exact_success": all(result.exact_success for result in results.values()),
        **_breakdown(tuple(results.values())),
        "tiers": {
            tier: _breakdown(tuple(results[goal.task_id] for kind, goal, _ in tasks if kind == tier))
            for tier in ("local", "quota")
        },
        "tasks": {task_id: asdict(result) for task_id, result in results.items()},
    }


def _report(attempt, seed: int) -> dict:
    tasks = draw_graph_round(seed)
    _, lower, graphs = tasks[2]
    _, higher, _ = tasks[3]
    return {
        "protocol": PROTOCOL,
        "construction": attempt.audit_document(),
        "manifest": {
            "version": MANIFEST_VERSION,
            "envelope_version": ENVELOPE_VERSION,
            "seed": f"{seed:032x}",
            "tasks": [
                {**_task_record(goal, instances, family_version=FAMILY_VERSION), "tier": tier}
                for tier, goal, instances in tasks
            ],
            "conditioning_pair": {
                "task_ids": (lower.task_id, higher.task_id),
                "instance_id": graphs[0].instance_id,
                "accepted_assignments": {goal.task_id: _accepted_assignments(goal, graphs[0]) for goal in (lower, higher)},
            },
        },
        "result": {**_evaluate(attempt.artifact, tasks), "local_only": _evaluate(local_reference_programmer(), tasks)},
    }


def run_round(*, seed: int | None = None, constructor=offline_constructor, seed_source=randbits) -> dict:
    """Close construction and freeze the submitted B before drawing private tasks."""
    attempt = _construct(constructor)
    if attempt.artifact is None:
        raise ValueError(f"construction did not freeze an artifact ({attempt.failure})")
    return _report(attempt, seed_source(128) if seed is None else seed)


def _summary(report: dict) -> dict:
    result = report["result"]
    return {
        "artifact_sha256": report["construction"]["receipt"]["sha256"],
        "manifest_sha256": sha256(_json_bytes(report["manifest"])).hexdigest(),
        **{key: value for key, value in result.items() if key not in ("tasks", "local_only")},
        "local_only": {key: value for key, value in result["local_only"].items() if key != "tasks"},
    }


def replay(report: dict) -> dict:
    """Recompute the frozen B, private manifest, exact scores, and failure breakdown."""
    return _summary(_replay(report, _construct, _report))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze a reference B and record the scored holdout")
    run.add_argument("report", type=Path, help="write the audit, manifest and scores to a new file")
    run.add_argument("--seed", type=int, help="set the holdout seed for local reproduction")
    playback = commands.add_parser("replay", help="verify a recorded graph round offline")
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
