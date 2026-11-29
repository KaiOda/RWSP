"""Run and replay offline admission controls for the full mixed candidate round."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random
from secrets import randbits

from . import graph, mixed_round, planning, relational
from .benchmark import generate_weights
from .mixed_round import (
    CALIBRATION_PROTOCOLS, CANDIDATE_PROTOCOL, DENSE_PROTOCOL, DENSE_RELATIONAL_PROTOCOLS, HARD_PROTOCOL,
    HARD_PROTOCOLS, OUTPUT_WIDTH, RECURRENT_GRAPH_PROTOCOLS, RECURRENT_PLANNING_PROTOCOL, RECURRENT_PROTOCOL,
    MixedManifest, MixedTask,
)
from .neural import FrozenProgrammer, SparseAffine, dump_programmer, unique_fields

PROTOCOL = "rwsp-candidate-controls-v1"
RANDOM_SEED = 48120
# These strata share the whole batch. The family draws put a discriminating input first.
CONDITIONING_TIERS = {
    "relational": ("interacting", "exception"),
    "graph": ("quota", "quota"),
    "planning": ("deadline_precedence", "coupled"),
}
METHODS = {
    "relational": {
        "conventional": "Relational interpreter",
        "shortcut": "Nearest outgoing neighbor, ties by entity ID",
        "shortcut_scope": "Tests the color and one neighbor; scene links have no geometric distance.",
    },
    "graph": {
        "conventional": "Backtracking with node, edge and quota constraints",
        "shortcut": "Local-only labeling",
        "shortcut_scope": "Solves node and edge constraints with the quota removed.",
    },
    "planning": {
        "conventional": "Enumerate feasible orders and return an optimal plan",
        "shortcut": "Greedy immediate reward",
        "shortcut_scope": "Selects the highest reward among currently legal jobs, ties by job ID.",
    },
}
_SCORERS = {
    "relational": relational.score_relational,
    "graph": graph.score_graph,
    "planning": planning.score_planning,
}


def _relational_set(goal: relational.RelationalGoal, scene: relational.Scene) -> tuple[int, ...]:
    sources = {index for index, color in enumerate(scene.colors) if color == goal.source_color}
    if goal.rule == relational.RelationalRule.COLOR:
        return tuple(sorted(sources))
    targets = {index for index, color in enumerate(scene.colors) if color == goal.target_color}
    links = set(scene.links)
    has_match = {source for source, target in links if target in targets}
    has_other = {source for source, target in links if target not in targets}
    has_reciprocal_other = {
        source for source, target in links if target not in targets and (target, source) in links
    }
    excluded = {
        relational.RelationalRule.ANY: set(),
        relational.RelationalRule.ALL: has_other,
        relational.RelationalRule.UNLESS: has_reciprocal_other,
    }
    exceptions = excluded[goal.rule]
    if isinstance(goal, relational.RelationalCompositionGoal) and goal.exclude_reciprocal:
        exceptions = exceptions | {source for source, target in links if target in targets and (target, source) in links}
    return tuple(sorted((sources & has_match) - exceptions))


def _nearest(goal: relational.RelationalGoal, scene: relational.Scene) -> tuple[int, ...]:
    nearest = {}
    for source, target in sorted(scene.links):
        nearest.setdefault(source, target)
    return tuple(
        source for source, color in enumerate(scene.colors)
        if color == goal.source_color and (
            goal.rule == relational.RelationalRule.COLOR
            or (source in nearest and scene.colors[nearest[source]] == goal.target_color)
        )
    )


def _labelings(goal: graph.GraphGoal, instance: graph.Graph) -> tuple[graph.Assignment, ...]:
    # Enumerate the whole state space without the production solver's incremental pruning.
    low, high = goal.ones_bounds
    compatible = {
        pair for pair, admitted in zip(((0, 0), (0, 1), (1, 1)), goal.edge_compatibility, strict=True) if admitted
    }
    return tuple(
        labels for labels in product((0, 1), repeat=len(instance.attributes))
        if low <= sum(labels) <= high
        and all(goal.allowed_labels[attr][labels[node]] for node, attr in enumerate(instance.attributes))
        and all(tuple(sorted((labels[u], labels[v]))) in compatible for u, v in instance.edges)
    )


def _feasible_plans(goal, scenario, *, family=planning) -> dict[tuple[int, ...], int]:
    """Build feasible orders by subset, with time, spending and reward determined by its jobs."""
    required = [0 for _ in family.JOBS]
    for (before, after), enabled in zip(family.PRECEDENCE_PAIRS, goal.precedence, strict=True):
        if enabled:
            required[after] |= 1 << before
    prefixes = {0: [()]}
    feasible = {}
    for mask in range(1 << len(family.JOBS)):
        if mask not in prefixes:
            continue
        done = tuple(job for job in family.JOBS if mask & (1 << job))
        time = sum(scenario.durations[job] for job in done)
        spent = sum(goal.costs[job] for job in done)
        reward = sum(scenario.rewards[job] for job in done)
        feasible.update({(*order, family.STOP): reward for order in prefixes[mask]})
        for job in family.JOBS:
            if (
                job not in done and required[job] & mask == required[job]
                and time + scenario.durations[job] <= goal.deadlines[job]
                and spent + goal.costs[job] <= goal.resource_cap
            ):
                prefixes.setdefault(mask | (1 << job), []).extend((*order, job) for order in prefixes[mask])
    return feasible


def _planning_agreement(goal, scenario, feasible, optimum, accepted) -> bool:
    for size in range(len(planning.JOBS) + 1):
        for order in permutations(planning.JOBS, size):
            actions = (*order, planning.STOP)
            score = planning.score_plan(goal, scenario, actions)
            expected_reward = feasible.get(actions)
            if (
                (score.failure is None) != (actions in accepted)
                or score.actions_legal != (expected_reward is not None)
                or score.optimal_objective != optimum
                or (
                    expected_reward is not None and (
                        not score.terminated or score.objective != expected_reward
                        or score.objective_gap != optimum - expected_reward
                    )
                )
            ):
                return False
    return True


def _case(task: MixedTask, instance) -> dict:
    if task.protocol in RECURRENT_GRAPH_PROTOCOLS and task.family == "graph":
        from . import recurrent_graph

        accepted = recurrent_graph.verify_assignments(task.goal, instance)
        conventional = recurrent_graph.solve_graph(task.goal, instance)
        shortcut = recurrent_graph.shortcut_assignment(task.goal, instance)
        return {
            "instance_id": instance.instance_id, "accepted_outputs": accepted,
            "independent_agreement": accepted == recurrent_graph.accepted_assignments(task.goal, instance)
            and conventional in accepted,
            "conventional": {
                "output": conventional, "failure": None if conventional in accepted else "independent_disagreement",
            },
            "shortcut": {"output": shortcut, "failure": None if shortcut in accepted else "suboptimal_or_infeasible"},
        }
    if task.protocol in HARD_PROTOCOLS and task.family in ("graph", "planning"):
        return _hard_case(task, instance)
    if task.protocol in DENSE_RELATIONAL_PROTOCOLS:
        from . import dense_relational

        independent = dense_relational.verify_selection(task.goal, instance)
        conventional = dense_relational.expected(task.goal, instance)
        shortcut = dense_relational.shortcut_selection(task.goal, instance)
        return {
            "instance_id": instance.instance_id, "accepted_outputs": (independent,),
            "independent_agreement": conventional == independent,
            "conventional": {
                "output": conventional, "failure": None if conventional == independent else "independent_disagreement",
            },
            "shortcut": {"output": shortcut, "failure": None if shortcut == independent else "truncated_walk"},
        }
    goal = task.goal
    match goal:
        case relational.RelationalGoal():
            accepted = (_relational_set(goal, instance),)
            conventional = relational.relational_expected(goal, instance)
            agrees = conventional in accepted
            shortcut = _nearest(goal, instance)
            shortcut_failure = None if relational.relational_matches(shortcut, goal, instance) else "selection_mismatch"
        case graph.GraphGoal():
            accepted = _labelings(goal, instance)
            conventional = graph.solve_graph(goal, instance)
            agrees = conventional in accepted and set(accepted) == {
                labels for labels in graph.ASSIGNMENTS if graph.graph_matches(labels, goal, instance)
            }
            local = graph.GraphGoal(goal.allowed_labels, goal.edge_compatibility)
            shortcut = graph.solve_graph(local, instance)
            shortcut_failure = None if graph.graph_matches(shortcut, goal, instance) else "quota_ignored"
        case planning.PlanningGoal():
            feasible = _feasible_plans(goal, instance)
            optimum = max(feasible.values())
            accepted = tuple(sorted(actions for actions, reward in feasible.items() if reward == optimum))
            oracle_reward, oracle_plans = planning.certify_planning(goal, instance)
            conventional = oracle_plans[0]
            agrees = (
                optimum > 0 and oracle_reward == optimum and set(oracle_plans) == set(accepted)
                and _planning_agreement(goal, instance, feasible, optimum, accepted)
            )
            shortcut = planning.greedy_plan(goal, instance)
            shortcut_failure = planning.score_plan(goal, instance, shortcut).failure
    return {
        "instance_id": instance.instance_id, "accepted_outputs": accepted, "independent_agreement": agrees,
        "conventional": {
            "output": conventional, "failure": None if conventional in accepted else "independent_disagreement",
        },
        "shortcut": {"output": shortcut, "failure": shortcut_failure},
    }


def _hard_case(task: MixedTask, instance) -> dict:
    from . import hard_graph, hard_planning

    goal = task.goal
    if task.family == "graph":
        hops = {frozenset(edge) for edge, linked in zip(hard_graph.EDGES, instance.hop_mask, strict=True) if linked}
        constraints = []
        for (left, right), active, sign in zip(hard_graph.EDGES, instance.edge_mask, instance.edge_sign, strict=True):
            if active:
                witness = any(goal.lens[attr] and frozenset((left, node)) in hops
                              and frozenset((node, right)) in hops for node, attr in enumerate(instance.attributes))
                constraints.append((left, right, int(bool(sign) != witness)))
        low, high = goal.ones_quota
        accepted = tuple(labels for labels in product((0, 1), repeat=len(instance.attributes))
                         if low <= sum(labels) <= high
                         and all(goal.allowed_labels[attr][value] for attr, value in zip(instance.attributes, labels, strict=True))
                         and all((labels[left] != labels[right]) == bool(parity) for left, right, parity in constraints))
        conventional = hard_graph.solve_graph(goal, instance)
        agrees = accepted == hard_graph.accepted_assignments(goal, instance) and conventional in accepted
        simplified = replace(goal, ones_quota=(0, hard_graph.NODE_COUNT)) if task.tier == "signed" else replace(goal, lens=(0, 0))
        shortcut = hard_graph.solve_graph(simplified, instance)
        ignored = "quota_ignored" if task.tier == "signed" else "two_hop_ignored"
        shortcut_failure = None if shortcut in accepted else ignored
    else:
        feasible = _feasible_plans(goal, instance, family=hard_planning)
        optimum = max(feasible.values())
        accepted = tuple(sorted(actions for actions, reward in feasible.items() if reward == optimum))
        oracle_reward, oracle_plans = hard_planning.certify_planning(goal, instance)
        conventional = oracle_plans[0]
        agrees = oracle_reward == optimum and set(oracle_plans) == set(accepted) and optimum > 0
        shortcut = hard_planning.greedy_plan(goal, instance)
        shortcut_failure = hard_planning.score_plan(goal, instance, shortcut).failure
    return {
        "instance_id": instance.instance_id, "accepted_outputs": accepted, "independent_agreement": agrees,
        "conventional": {"output": conventional, "failure": None if conventional in accepted else "independent_disagreement"},
        "shortcut": {"output": shortcut, "failure": shortcut_failure},
    }


def _outcomes(result) -> dict:
    outcomes = {}
    for row in result.instances:
        if hasattr(row, "actions"):
            outcome = {"output": row.actions, "failure": row.failure, "objective_gap": row.objective_gap}
        else:
            failure = row.failure
            if isinstance(row, relational.RelationalInstanceResult):
                failure = relational.selection_failure(row.observed, row.expected, failure)
            outcome = {"output": row.observed, "failure": failure}
        outcomes[row.instance_id] = outcome
    return outcomes


def _reference_outcome(row: dict, task: MixedTask) -> dict:
    field = "actions" if task.family == "planning" else "observed"
    output = row[field]
    failure = row["failure"]
    if task.family == "relational":
        failure = relational.selection_failure(output, row["expected"], failure)
    return {"output": tuple(output) if output is not None else None, "failure": failure}


def _paired_tasks(manifest: MixedManifest, family: str) -> tuple[MixedTask, MixedTask]:
    tasks = tuple(task for task in manifest.tasks if task.family == family)
    tiers = CONDITIONING_TIERS[family]
    if manifest.protocol in HARD_PROTOCOLS:
        if family == "relational":
            left, right = (tasks[index] for index in (0, 2))
        elif family == "graph" or manifest.protocol == RECURRENT_PLANNING_PROTOCOL:
            left, right = tasks[1:]
        else:
            from .hard_planning import CONDITIONING_TIERS as planning_pair

            left, right = (next(task for task in tasks if task.tier == tier) for tier in planning_pair)
        if left.instances[0] != right.instances[0]:
            raise ValueError(f"{family} conditioning tasks do not share their first observation")
        return left, right
    if tiers[0] == tiers[1]:
        left, right = (task for task in tasks if task.tier == tiers[0])
    else:
        left, right = (next(task for task in tasks if task.tier == tier) for tier in tiers)
    if left.instances != right.instances:
        raise ValueError(f"{family} conditioning tasks do not share observations")
    return left, right


def _weight_swaps(manifest: MixedManifest, reference: FrozenProgrammer) -> dict:
    results = {}
    config = mixed_round.config_for_protocol(manifest.protocol)
    for family in CONDITIONING_TIERS:
        left, right = _paired_tasks(manifest, family)
        scorer = _SCORERS[family]
        if manifest.protocol == RECURRENT_PLANNING_PROTOCOL and family == "planning":
            from .recurrent_planning import score_planning

            scorer = score_planning
        elif manifest.protocol in RECURRENT_GRAPH_PROTOCOLS and family == "graph":
            from .recurrent_graph import score_graph

            scorer = score_graph
        elif manifest.protocol in HARD_PROTOCOLS and family in ("graph", "planning"):
            from . import hard_graph, hard_planning

            scorer = hard_graph.score_graph if family == "graph" else hard_planning.score_planning
        elif manifest.protocol in DENSE_RELATIONAL_PROTOCOLS:
            from .dense_relational import score_relational

            scorer = score_relational
        for source, target in ((left, right), (right, left)):
            generated = generate_weights(
                reference, source.envelope, source.weight_count, output_width=OUTPUT_WIDTH,
                generation_limit=config.generation_limit,
            )
            result = scorer(
                generated.weights, target.goal, target.instances,
                inference_limit=min(config.inference_limit, target.inference_limit),
            )
            results[target.task_id] = {"from_task_id": source.task_id, "instances": _outcomes(result)}
    return results


def _conditioning(manifest: MixedManifest, records: dict) -> dict:
    conditioning = {}
    for family in CONDITIONING_TIERS:
        left, right = _paired_tasks(manifest, family)
        instance_id = left.instances[0].instance_id
        tasks = left.task_id, right.task_id
        cases = {task: records[task]["instances"][0] for task in tasks}
        accepted = {task: row["accepted_outputs"] for task, row in cases.items()}
        outcomes = {
            name: {task: cases[task][name] for task in tasks}
            for name in ("reference", "constant", "random", "mismatched_weights")
        }
        distinct = all(accepted.values()) and set(accepted[tasks[0]]).isdisjoint(accepted[tasks[1]])
        expected = {"reference": (2, 2), "constant": (0, 1), "random": (0, 1), "mismatched_weights": (0, 0)}
        checks = {}
        for name, (minimum, maximum) in expected.items():
            outputs = outcomes[name].values()
            passed = sum(row is not None and row["failure"] is None for row in outputs)
            checks[name] = all(row is not None for row in outputs) and minimum <= passed <= maximum
        conditioning[family] = {
            "task_ids": tasks, "instance_id": instance_id, "accepted_outputs": accepted,
            "expected_pass_counts": expected, "outcomes": outcomes, "disjoint_accepted_outputs": distinct,
            "checks": checks, "passed": distinct and all(checks.values()),
        }
    return conditioning


def _stratum(tasks: list[dict], conditioning_pass: bool) -> dict:
    cases = [row for task in tasks for row in task["instances"]]
    methods = {}
    for name in ("reference", "conventional", "shortcut", "constant", "random", "mismatched_weights"):
        observed = [row[name] for row in cases if row[name] is not None]
        failures = Counter(row["failure"] for row in observed if row["failure"] is not None)
        methods[name] = {
            "scored": len(observed), "correct": len(observed) - failures.total(),
            "failures": dict(failures), "unscored": len(cases) - len(observed),
        }
    exact = sum(task["reference_exact"] for task in tasks)
    checks = {
        "reference_all_tasks_exact": exact == len(tasks),
        "reference_and_independent_solvers_agree": all(
            row["independent_agreement"] and row["reference"] is not None
            and row["reference"]["failure"] is None and row["reference"]["output"] in row["accepted_outputs"]
            for row in cases
        ),
        "conventional_all_instances_exact": methods["conventional"]["correct"] == len(cases),
        "shortcut_all_instances_scored": methods["shortcut"]["scored"] == len(cases),
        "family_conditioning_passed": conditioning_pass,
    }
    return {
        "admitted": all(checks.values()), "checks": checks, "methods": methods,
        "tasks": len(tasks), "reference_exact_tasks": exact, "instances": len(cases),
    }


def _evidence(round_report: dict) -> dict:
    protocol = round_report["protocol"]
    config = mixed_round.config_for_protocol(protocol)
    reference = mixed_round.reference_programmer(protocol=protocol)
    attempt, = round_report["attempts"]
    audit = attempt["construction"]
    receipt = audit["receipt"]
    if (
        protocol not in (CANDIDATE_PROTOCOL, *CALIBRATION_PROTOCOLS) or attempt["attempt_id"] != "reference"
        or receipt is None or receipt["sha256"] != sha256(dump_programmer(reference)).hexdigest()
        or audit["public_context"]["config"] != asdict(config)
    ):
        raise ValueError("candidate controls require the pinned reference and limits")
    seed = int(round_report["manifest"]["seed"], 16)
    manifest = mixed_round.draw_mixed_manifest(seed, protocol=protocol)
    rng = Random(RANDOM_SEED)
    random_rows = tuple((2 * int(rng.random() * 2) - 1,) for _ in range(OUTPUT_WIDTH))
    fixed = {
        "constant": FrozenProgrammer((SparseAffine(((0,),) * OUTPUT_WIDTH),)),
        "random": FrozenProgrammer((SparseAffine(random_rows),)),
    }
    limits = {
        "generation_limit": config.generation_limit, "inference_limit": config.inference_limit,
    }
    swaps = _weight_swaps(manifest, reference)
    records = {}
    tiers = {}
    for task, scored in zip(manifest.tasks, attempt["tasks"], strict=True):
        reference_outputs = {
            row["instance_id"]: _reference_outcome(row, task) for row in scored["result"]["instances"]
        }
        fixed_outputs = {
            name: _outcomes(mixed_round.evaluate_mixed_task(programmer, task, **limits))
            for name, programmer in fixed.items()
        }
        swap = swaps.get(task.task_id)
        cases = []
        for instance in task.instances:
            case = _case(task, instance)
            instance_id = instance.instance_id
            for name, outcomes in fixed_outputs.items():
                case[name] = outcomes.get(instance_id)
            case["reference"] = reference_outputs.get(instance_id)
            case["mismatched_weights"] = swap["instances"].get(instance_id) if swap is not None else None
            cases.append(case)
        record = {
            "family": task.family, "tier": task.tier, "reference_exact": scored["result"]["exact_success"],
            "instances": cases, "mismatched_from_task_id": swap["from_task_id"] if swap is not None else None,
        }
        records[task.task_id] = record
        tiers.setdefault(task.family, {}).setdefault(task.tier, []).append(record)
    conditioning = _conditioning(manifest, records)
    methods = METHODS
    if protocol in HARD_PROTOCOLS:
        methods = {**METHODS, "graph": {
            "conventional": "Signed constraint verifier and complete assignment search",
            "shortcut": "Drop the quota on signed tasks and the two-hop lens on composed tasks",
        }}
    if protocol in DENSE_RELATIONAL_PROTOCOLS:
        methods["relational"] = {
            "conventional": "Reachability in the product of the scene and the automaton",
            "shortcut": "Exact evaluation limited to four edge traversals",
        }
    if protocol in RECURRENT_GRAPH_PROTOCOLS:
        methods["graph"] = {
            "conventional": "Exact search for maximal reward over all feasible labels",
            "shortcut": "Greedy feasible immediate-reward labeling",
        }
    return {
        "protocol": PROTOCOL, "round": round_report,
        "methods": methods, "random_seed": RANDOM_SEED, "constant_weight": 0,
        "tasks": records, "conditioning": conditioning,
        "strata": {
            family: {tier: _stratum(records, conditioning[family]["passed"]) for tier, records in kinds.items()}
            for family, kinds in tiers.items()
        },
    }


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def run_round(*, seed: int | None = None, seed_source: Callable[[int], int] = randbits,
              protocol: str = CANDIDATE_PROTOCOL) -> dict:
    """Score one frozen reference B with independent and shortcut controls."""
    round_report = mixed_round.run_round(protocol=protocol, seed=seed, seed_source=seed_source)
    return json.loads(_json_bytes(_evidence(round_report)))


def _summary(report: dict) -> dict:
    return {
        "manifest_sha256": report["round"]["manifest_sha256"],
        "strata": report["strata"],
        "admitted": all(row["admitted"] for tiers in report["strata"].values() for row in tiers.values()),
    }


def replay(report: dict) -> dict:
    """Verify the recorded freeze, manifest, controls and calibration admissions offline."""
    try:
        mixed_round.replay(report["round"])
        expected = _evidence(report["round"])
        if _json_bytes(expected) != _json_bytes(report):
            raise ValueError("recorded candidate controls differ from replay")
    except (AttributeError, KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid candidate controls report") from error
    return _summary(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the candidate round and save a new report")
    run.add_argument("report", type=Path)
    run.add_argument("--seed", type=int)
    variants = run.add_mutually_exclusive_group()
    variants.add_argument("--hard", action="store_const", const=HARD_PROTOCOL, dest="protocol")
    variants.add_argument("--dense", action="store_const", const=DENSE_PROTOCOL, dest="protocol")
    variants.add_argument("--recurrent", action="store_const", const=RECURRENT_PROTOCOL, dest="protocol")
    variants.add_argument("--schedule", action="store_const", const=RECURRENT_PLANNING_PROTOCOL, dest="protocol")
    playback = commands.add_parser("replay", help="verify a recorded candidate report offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_round(seed=args.seed, protocol=args.protocol or CANDIDATE_PROTOCOL)
            with args.report.open("xb") as stream:
                stream.write(_json_bytes(report) + b"\n")
            summary = _summary(report)
        else:
            summary = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return int(not summary["admitted"])


if __name__ == "__main__":
    raise SystemExit(main())
