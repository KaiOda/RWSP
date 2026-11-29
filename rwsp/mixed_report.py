"""Build a versioned report from replayable mixed round evidence."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from . import graph, graph_round, mixed_round, planning, planning_demo, relational
from .baselines import _per_task, _price_local
from .construction import Usage, is_unavailable
from .direct import PairedInstance, PairedTask, RWSP, SOLVER, WEIGHTS, SessionFactory, replay_comparison, run_comparison
from .neural import is_finite_number, unique_fields
from .relational_comparison import offline_session, paired_task as relational_pair
from .rounds import _totals, _uncertainty

HISTORICAL_PROTOCOL = "rwsp-mixed-report-v1"
PROTOCOL = "rwsp-mixed-report-v2"
METHODS = (RWSP, WEIGHTS, SOLVER)
UNCERTAINTY_METRICS = ("exact_tasks", "correct_instances")
type Pairing = Callable[[mixed_round.MixedTask, dict], PairedTask]


def _relational_pair(task: mixed_round.MixedTask, scored: dict) -> PairedTask:
    if task.protocol in mixed_round.DENSE_RELATIONAL_PROTOCOLS:
        from . import dense_relational

        return PairedTask(
            task.task_id, task.family_version,
            {"goal": asdict(task.goal), "criteria": (
                "Return the selected entity IDs. Select sources of source_color with a walk to a different "
                "entity of positive_color ending in a state in positive_states, and no such walk ending "
                "at an entity of forbidden_color in forbidden_states. Walks can repeat vertices. "
                "Start in state 0 and follow a transition T[label,from,to] for each edge label. "
                "Test up to five edges. Empty masks match no states."
            ), "observation_schema": (
                "Three entity color bits followed by twelve link bits in source, target, label order "
                "with no self-links and labels 0 then 1."
            )},
            dense_relational.FAMILY_INSTRUCTIONS,
            tuple(PairedInstance(
                scene.instance_id, dense_relational.observation(scene),
                lambda answer, scene=scene: relational.selection_failure(
                    answer, dense_relational.expected(task.goal, scene), None,
                ),
            ) for scene in task.instances),
            scored, lambda weights, limit: asdict(dense_relational.score_relational(
                weights, task.goal, task.instances, inference_limit=limit,
            )),
        )
    return relational_pair(task.goal, task.instances, scored)


def _graph_pair(task: mixed_round.MixedTask, scored: dict) -> PairedTask:
    if task.protocol in mixed_round.RECURRENT_GRAPH_PROTOCOLS:
        from . import recurrent_graph

        return PairedTask(
            task.task_id, task.family_version,
            {"goal": asdict(task.goal), "criteria": recurrent_graph.DIRECT_CRITERIA,
             "observation_schema": recurrent_graph.DIRECT_OBSERVATION},
            recurrent_graph.FAMILY_INSTRUCTIONS,
            tuple(PairedInstance(
                item.instance_id, recurrent_graph.graph_observation(item),
                lambda answer, item=item: (
                    None if recurrent_graph.graph_matches(answer, task.goal, item) else "constraint_or_reward_mismatch"
                ),
            ) for item in task.instances),
            scored, lambda weights, limit: asdict(recurrent_graph.score_graph(
                weights, task.goal, task.instances, inference_limit=limit,
            )),
        )
    if task.protocol in mixed_round.HARD_PROTOCOLS:
        from . import hard_graph

        return PairedTask(
            task.task_id, task.family_version,
            {"goal": asdict(task.goal), "criteria": (
                "Return five binary labels in node order. Respect allowed labels and the ones quota. For active edges, "
                "label XOR equals the direct sign XOR the existence of a two-hop path through an intermediate "
                "whose attribute the lens permits."
            ), "observation_schema": f"Five attributes, active edge bits, direct signs, then hop bits in {hard_graph.EDGES} order."},
            hard_graph.FAMILY_INSTRUCTIONS,
            tuple(PairedInstance(
                item.instance_id, hard_graph.graph_observation(item),
                lambda answer, item=item: None if hard_graph.graph_matches(answer, task.goal, item) else "constraint_mismatch",
            ) for item in task.instances),
            scored, lambda weights, limit: asdict(hard_graph.score_graph(weights, task.goal, task.instances, inference_limit=limit)),
        )
    return PairedTask(
        task.task_id, task.family_version,
        {"goal": asdict(task.goal), "criteria": (
            "Return four node labels in ID order. Respect each attribute's two allowed-label bits, "
            "the edge compatibility bits for 00, 01, 11, and the inclusive ones quota if supplied."
        ), "observation_schema": f"Four node attributes, then edge bits for {graph.EDGES}."},
        f"Return a JSON array of all {graph.WEIGHT_COUNT} finite scalars. " + graph_round.FAMILY_INSTRUCTIONS,
        tuple(PairedInstance(
            item.instance_id, graph.graph_observation(item),
            lambda answer, item=item: None if graph.graph_matches(answer, task.goal, item) else "constraint_mismatch",
        ) for item in task.instances),
        scored, lambda weights, limit: asdict(graph.score_graph(weights, task.goal, task.instances, inference_limit=limit)),
    )


def _planning_pair(task: mixed_round.MixedTask, scored: dict) -> PairedTask:
    if task.protocol in mixed_round.HARD_PROTOCOLS:
        from . import hard_planning

        specialist = hard_planning
        if task.protocol == mixed_round.RECURRENT_PLANNING_PROTOCOL:
            from . import recurrent_planning

            specialist = recurrent_planning
        return PairedTask(
            task.task_id, task.family_version,
            {"goal": asdict(task.goal), "criteria": (
                f"Return a JSON array of job IDs followed by stop action {hard_planning.STOP}. Complete each "
                "dispatched job within its deadline, after all predecessors, and within the resource cap. "
                f"Maximize total reward. Precedence bits correspond to {hard_planning.PRECEDENCE_PAIRS}."
            ), "observation_schema": "Initial time and cost spent, five completed bits, then five durations and five rewards."},
            specialist.FAMILY_INSTRUCTIONS,
            tuple(PairedInstance(
                item.instance_id, hard_planning.observation(item),
                lambda answer, item=item: hard_planning.score_plan(task.goal, item, answer).failure,
            ) for item in task.instances),
            scored, lambda weights, limit: asdict(specialist.score_planning(
                weights, task.goal, task.instances, inference_limit=limit,
            )),
        )
    return PairedTask(
        task.task_id, task.family_version,
        {"goal": asdict(task.goal), "criteria": (
            "Return a JSON array of job IDs followed by stop action 3. Each job can be dispatched at most "
            "once, after all predecessors complete, with its completion by its deadline and total cost "
            f"within the cap. Maximize completed reward. Precedence bits refer to {planning.PRECEDENCE_PAIRS}."
        ), "observation_schema": "The initial C observation contains time, cost spent, three completed bits, "
            "then three durations and three rewards, all indexed by job ID."},
        f"Return a JSON array of all {planning.WEIGHT_COUNT} finite scalars. " + planning_demo.FAMILY_INSTRUCTIONS,
        tuple(PairedInstance(
            item.instance_id, (0, 0, 0, 0, 0, *item.durations, *item.rewards),
            lambda answer, item=item: planning.score_plan(task.goal, item, answer).failure,
        ) for item in task.instances),
        scored, lambda weights, limit: asdict(planning.score_planning(weights, task.goal, task.instances,
                                                                     inference_limit=limit)),
    )


CANDIDATE_DIRECT_PAIRINGS = {"relational": _relational_pair, "graph": _graph_pair, "planning": _planning_pair}


def _pairings(families: Mapping[str, Pairing] | None) -> dict[str, Pairing]:
    return {"relational": _relational_pair, **(families or {})}


def _paired_task(task, scored: dict, families: Mapping[str, Pairing]) -> PairedTask:
    if task.family not in families:
        raise ValueError(f"provide a direct comparison adapter for {task.family}")
    paired = families[task.family](task, scored)
    if (
        paired.task_id != task.task_id or paired.family_version != task.family_version or paired.recursive_result != scored
        or tuple(instance.instance_id for instance in paired.instances)
        != tuple(instance.instance_id for instance in task.instances)
    ):
        raise ValueError("direct comparison must use the recorded task and fresh instance identities")
    return paired


def _redraw(recursive: dict) -> tuple[mixed_round.MixedTask, ...]:
    seed = int(recursive["manifest"]["seed"], 16)
    if recursive["protocol"] == mixed_round.PROTOCOL:
        return mixed_round.draw_mixed_manifest(seed).tasks
    return mixed_round.draw_mixed_manifest(seed, protocol=recursive["protocol"]).tasks


def run_direct_comparison(
    recursive: dict, attempt_id: str, open_session: SessionFactory, *,
    task_ids: Sequence[str] | None = None, paired_families: Mapping[str, Pairing] | None = None,
) -> dict:
    """Run paired sessions for selected tasks in a previously recorded mixed round."""
    mixed_round.replay(recursive)
    attempt = next((row for row in recursive["attempts"] if row["attempt_id"] == attempt_id), None)
    if attempt is None:
        raise ValueError("select a recorded construction attempt")
    families = _pairings(paired_families)
    tasks = _redraw(recursive)
    selected = {task.task_id for task in tasks if task.family in families} if task_ids is None else set(task_ids)
    if not selected or not selected.issubset(task.task_id for task in tasks) or (
        task_ids is not None and len(selected) != len(task_ids)
    ):
        raise ValueError("select distinct task IDs from the recorded manifest")
    audit = attempt["construction"]
    limit = audit["public_context"]["config"]["inference_limit"]
    unavailable = audit["failure"] if is_unavailable(audit["failure"]) else None
    pairs = [(task, _paired_task(task, scored, families))
             for task, scored in zip(tasks, attempt["tasks"], strict=True) if task.task_id in selected]
    return {task.task_id: run_comparison(
        (paired,), open_session, inference_limit=min(limit, task.inference_limit), recursive_unavailability=unavailable,
    ) for task, paired in pairs}


def _rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _outcome(
    task: dict, result: dict | None = None, requests=(), *,
    unavailable: str | None = None, direct_budget: dict | None = None, generation_scheduled: bool = False,
) -> dict:
    if result is not None and is_unavailable(result["failure"]):
        unavailable = result["failure"]
    return {
        "task": task, "result": result, "requests": requests,
        "observed": result is not None and unavailable is None, "unavailability": unavailable,
        "direct_budget": direct_budget, "generation_scheduled": generation_scheduled,
    }


def _coverage(planned: int, scheduled: int, observed: int) -> dict:
    return {"planned": planned, "scheduled": scheduled, "observed": observed, "unavailable": scheduled - observed}


def _scores(rows: list[dict], method: str, *, legacy: bool) -> dict:
    scheduled = [row for row in rows if row["result"] is not None]
    observed = [row["result"] for row in scheduled if row["observed"]]
    if method == SOLVER:
        instances = sum(row["result"]["available_instances"] for row in scheduled)
        correct = sum(row["result"]["correct_instances"] for row in scheduled)
    else:
        instances = sum(result["total_instances"] for result in observed)
        correct = sum(result["correct_instances"] for result in observed)
    generations = observed
    coverage = {}
    if method == RWSP and not legacy:
        eligible = [row for row in scheduled if row["generation_scheduled"]]
        generations = [row["result"] for row in eligible if row["observed"]]
        coverage["generation_coverage"] = _coverage(len(rows), len(eligible), len(generations))
    score = {
        "task_coverage": _coverage(len(rows), len(scheduled), len(observed)),
        "instance_coverage": _coverage(
            sum(len(row["task"]["instances"]) for row in rows),
            sum(row["result"]["total_instances"] for row in scheduled), instances,
        ),
        "exact_tasks": _rate(sum(result["exact_success"] for result in observed), len(observed)),
        "correct_instances": _rate(correct, instances),
        "valid_generations": None if method == SOLVER else _rate(
            sum(result["generation_success"] for result in generations), len(generations),
        ),
        **coverage,
        "task_failures": dict(Counter(
            (row["result"]["failure"] or "behavior_mismatch")
            for row in scheduled if row["observed"] and not row["result"]["exact_success"]
        )),
        "task_unavailability": dict(Counter(row["unavailability"] for row in scheduled if row["unavailability"])),
    }
    if any(row["task"]["family"] == "planning" for row in rows):
        gaps = [item["objective_gap"] for row in scheduled if row["observed"] and row["task"]["family"] == "planning"
                for item in row["result"]["instances"] if "objective_gap" in item]
        score["objective_gap"] = _totals(gaps, sum(
            len(row["task"]["instances"]) for row in scheduled if row["task"]["family"] == "planning"
        ))
        score["objective_gap"]["mean"] = sum(gaps) / len(gaps) if gaps else None
    graph_rows = [row for row in scheduled if row["task"]["family"] == "graph"]
    graph_cases = [item for row in graph_rows if row["observed"] for item in row["result"]["instances"]]
    if any("objective_gap" in item for item in graph_cases):
        gaps = [item["objective_gap"] for item in graph_cases if item.get("objective_gap") is not None]
        score["graph_objective_gap"] = _totals(gaps, sum(len(row["task"]["instances"]) for row in graph_rows))
        score["graph_objective_gap"]["mean"] = sum(gaps) / len(gaps) if gaps else None
    return score


def _statuses(failures) -> dict:
    return dict(Counter(failure or "ok" for failure in failures))


def _stages(constructions: list[dict], rows: list[dict], method: str, *, legacy: bool) -> dict:
    scheduled = [row for row in rows if row["result"] is not None]
    results = [row["result"] for row in scheduled]
    if method == RWSP:
        requests = [event for audit in constructions for event in audit["events"]]
        timed = constructions
    else:
        requests = [request for row in scheduled for request in row["requests"]]
        timed = requests
    a = {
        "actions": len(requests), "statuses": _statuses(request["failure"] for request in requests),
        "request_count": None if method == RWSP else len(requests),
        "unavailable_actions": sum(is_unavailable(request["failure"]) for request in requests),
        "elapsed_ns": _totals((record["elapsed_ns"] for record in timed), len(timed)),
        **{
            field: _totals((request["usage"][field] for request in requests), len(requests))
            for field in Usage.__dataclass_fields__
        },
    }
    local_usage = {field: 0 for field in Usage.__dataclass_fields__}
    b = c = None
    if method == RWSP:
        attempted = results if legacy else [row["result"] for row in scheduled if row["generation_scheduled"]]
        generations = [result for result in attempted if result["generation"] is not None]
        b = {
            **local_usage,
            "statuses": _statuses(
                None if result["generation_success"] else result["failure"]
                for result in (generations if legacy else attempted)
            ),
            "artifact_bytes": _totals(
                (audit["receipt"]["size_bytes"] for audit in constructions if audit["receipt"]), len(constructions),
            ),
            **{
                field: _totals((result["generation"][field] for result in generations), len(attempted))
                for field in ("work_used", "elapsed_ns")
            },
        }
    if method != SOLVER:
        inferences = [
            (row["task"]["family"], instance) for row in scheduled for instance in row["result"]["instances"]
        ]
        c = {
            **local_usage,
            "statuses": _statuses(
                instance["failure"] if legacy or family != "relational" else relational.selection_failure(
                    instance["observed"], instance["expected"], instance["failure"],
                )
                for family, instance in inferences
            ),
            "artifact_bytes": _totals((), len(results)),
            **{
                field: _totals((instance["inference"][field] for _, instance in inferences),
                               sum(result["total_instances"] for result in results))
                for field in ("work_used", "elapsed_ns")
            },
        }
    return {"A": a, "B": b, "C": c}


def _method_summary(attempts: list[dict], method: str, *, legacy: bool) -> dict:
    rows = [row for attempt in attempts for row in attempt["methods"][method]]
    constructions = [attempt["construction"] for attempt in attempts] if method == RWSP else []
    families = defaultdict(list)
    for row in rows:
        families[row["task"]["family"]].append(row)
    by_family = {}
    for family, family_rows in families.items():
        tiers = defaultdict(list)
        for row in family_rows:
            tiers[row["task"]["tier"]].append(row)
        by_family[family] = {
            **_scores(family_rows, method, legacy=legacy),
            "by_tier": {tier: _scores(tier_rows, method, legacy=legacy) for tier, tier_rows in tiers.items()},
        }
    observed = [audit for audit in constructions if not is_unavailable(audit["failure"])]
    return {
        "attempt_coverage": {
            "scheduled": len(constructions), "observed": len(observed), "unavailable": len(constructions) - len(observed),
        } if method == RWSP else None,
        "valid_constructions": _rate(sum(audit["receipt"] is not None for audit in observed), len(observed))
        if method == RWSP else None,
        "construction_failures": dict(Counter(audit["failure"] for audit in constructions if audit["failure"])),
        "overall": _scores(rows, method, legacy=legacy),
        "by_family": by_family,
        "stages": _stages(constructions, rows, method, legacy=legacy),
    }


def _prepare_round(source: dict, families: Mapping[str, Pairing]) -> dict:
    required = {"budget_profile", "recursive"}
    if type(source) is not dict or not required <= source.keys() <= required | {"comparisons"}:
        raise ValueError("provide a budget profile, recursive round and optional direct comparisons")
    profile = source["budget_profile"]
    if type(profile) is not str or not profile.strip():
        raise ValueError("use a nonempty budget profile name")
    recursive = source["recursive"]
    mixed_round.replay(recursive)
    manifest = recursive["manifest"]
    comparisons = source.get("comparisons", {})
    if type(comparisons) is not dict or comparisons.keys() - {row["attempt_id"] for row in recursive["attempts"]}:
        raise ValueError("pair direct comparisons with recorded construction attempt IDs")
    pinned = {task.task_id: task for task in _redraw(recursive)} if comparisons else {}
    attempts = []
    for attempt in recursive["attempts"]:
        audit = attempt["construction"]
        unavailable = audit["failure"] if is_unavailable(audit["failure"]) else None
        by_task = comparisons.get(attempt["attempt_id"], {})
        if type(by_task) is not dict or by_task.keys() - pinned.keys():
            raise ValueError("pair direct comparisons with recorded manifest task IDs")
        limit = audit["public_context"]["config"]["inference_limit"]
        tasks = zip(manifest["tasks"], attempt["tasks"], strict=True)
        methods = {method: [] for method in METHODS}
        for task, scored in tasks:
            methods[RWSP].append(_outcome(
                task, scored["result"], unavailable=unavailable, generation_scheduled=audit["receipt"] is not None,
            ))
            direct = None
            budget = None
            if task["task_id"] in by_task:
                spec = pinned[task["task_id"]]
                paired = _paired_task(spec, scored, families)
                verified = replay_comparison(
                    (paired,), by_task[task["task_id"]], inference_limit=min(limit, spec.inference_limit),
                    recursive_unavailability=unavailable,
                )
                direct, = verified["tasks"]
                budget = verified["budget_profile"]
            for method in (WEIGHTS, SOLVER):
                evidence = direct[method] if direct is not None else {}
                methods[method].append(_outcome(
                    task, evidence.get("result"), evidence.get("requests", ()), direct_budget=budget,
                ))
        attempts.append({"attempt_id": attempt["attempt_id"], "construction": audit, "methods": methods})
    return {
        "budget_profile": profile, "manifest_sha256": recursive["manifest_sha256"], "attempts": attempts,
        "benchmark_protocol": recursive["protocol"],
        "configuration": attempts[0]["construction"]["public_context"]["config"],
    }


def _reject_duplicate_executions(rounds: list[dict]) -> None:
    owners = {}
    for round_ in rounds:
        profile = round_["budget_profile"]
        manifest = round_["manifest_sha256"]
        for attempt in round_["attempts"]:
            methods = attempt["methods"]
            evidence = [(RWSP, attempt["construction"], [row["result"] for row in methods[RWSP]])]
            evidence.extend(
                (method, row["task"]["task_id"], row["requests"])
                for method in (WEIGHTS, SOLVER) for row in methods[method] if row["result"] is not None
            )
            for record in evidence:
                digest = sha256(_json((manifest, record)).encode("ascii")).digest()
                if owners.setdefault(digest, profile) != profile:
                    raise ValueError("duplicate execution evidence across budget profiles")


def _distribution(values) -> dict:
    observed = [value for value in values if value is not None]
    return _uncertainty(observed) if observed else {
        "n": 0, "mean": None, "min": None, "max": None, "sample_sd": None,
    }


def _round_summary(round_: dict, *, legacy: bool) -> dict:
    attempts = [{
        "attempt_id": attempt["attempt_id"],
        "construction_failure": attempt["construction"]["failure"],
        "methods": {method: _scores(attempt["methods"][method], method, legacy=legacy) for method in METHODS},
    } for attempt in round_["attempts"]]
    return {
        "manifest_sha256": round_["manifest_sha256"], "attempts": attempts,
        "attempt_uncertainty": {method: {
            metric: _distribution(attempt["methods"][method][metric]["rate"] for attempt in attempts)
            for metric in UNCERTAINTY_METRICS
        } for method in METHODS},
    }


def _complete_sum(values) -> float | None:
    values = tuple(values)
    return None if None in values else sum(values)


def _cost(rows: list[dict], method: str, audit: dict, local_rate: float | None) -> dict:
    results = [row["result"] for row in rows]
    if method == RWSP:
        elapsed = {"A": audit["elapsed_ns"], "B": _complete_sum(
            result["generation"]["elapsed_ns"] if result["generation"] is not None
            else (0 if audit["receipt"] is None else None) for result in results
        )}
        usd = audit["usage"]["api_spend_usd"]
    else:
        requests = [request for row in rows for request in row["requests"]]
        elapsed = {"A": sum(request["elapsed_ns"] for request in requests)}
        usd = _complete_sum(request["usage"]["api_spend_usd"] for request in requests)
    if method != SOLVER:
        elapsed["C"] = sum(instance["inference"]["elapsed_ns"] for result in results for instance in result["instances"])
    return {
        "exact_tasks": _rate(sum(result["exact_success"] for result in results), len(rows)),
        "elapsed_ns": elapsed,
        "estimated_usd": {"A": usd, **{
            stage: _price_local(duration, local_rate) for stage, duration in elapsed.items() if stage != "A"
        }},
    }


def _resource_profile(configuration: dict, rows: list[dict], method: str) -> dict:
    if method == RWSP:
        return {
            "A": {field: configuration[field] for field in ("provider", "model", "max_actions")},
            "B": {"generation_work_limit": configuration["generation_limit"]},
            "C": {"inference_work_limits": [
                min(configuration["inference_limit"], row["task"]["inference_limit"]) for row in rows
            ]},
        }
    profile = {"A": rows[0]["direct_budget"]["A"]}
    if method == WEIGHTS:
        profile["C"] = {"inference_work_limits": [
            row["direct_budget"]["C"]["inference_work_limit"] for row in rows
        ]}
    return profile


def _cost_curves(
    rounds: list[dict], target: float, local_rate: float | None, *, legacy: bool,
) -> tuple[list[dict], list[dict]]:
    catalog = defaultdict(dict)
    amortized = []
    for round_ in rounds:
        identity = {key: round_[key] for key in ("manifest_sha256", "budget_profile")}
        for attempt in round_["attempts"]:
            group = {**identity, "attempt_id": attempt["attempt_id"]}

            def prefixes(rows: list[dict], method: str) -> list[dict]:
                points = []
                for count, row in enumerate(rows, 1):
                    if not row["observed"]:
                        break
                    task_ids = tuple(item["task"]["task_id"] for item in rows[:count])
                    point = _cost(rows[:count], method, attempt["construction"], local_rate)
                    points.append(point)
                    catalog[identity["manifest_sha256"], task_ids][
                        identity["budget_profile"], attempt["attempt_id"], method
                    ] = {
                        **group, "method": method, "exact_tasks": point["exact_tasks"],
                        "resource_profile": _resource_profile(round_["configuration"], rows[:count], method),
                        **{metric: _complete_sum(point[metric].values()) for metric in ("elapsed_ns", "estimated_usd")},
                    }
                return points

            methods = attempt["methods"]
            prefixes(methods[RWSP], RWSP)
            for method in (WEIGHTS, SOLVER):
                selected = [(rwsp, direct) for rwsp, direct in zip(methods[RWSP], methods[method], strict=True)
                            if direct["result"] is not None]
                if not selected:
                    continue
                recursive, direct = map(list, zip(*selected))
                task_ids = [row["task"]["task_id"] for row in direct]
                rwsp_costs, direct_costs = prefixes(recursive, RWSP), prefixes(direct, method)
                points = []
                for count, paired in enumerate(zip(rwsp_costs, direct_costs), 1):
                    comparison = dict(zip((RWSP, method), paired, strict=True))
                    scores = {name: point["exact_tasks"] for name, point in comparison.items()}
                    if min(score["rate"] for score in scores.values()) < target:
                        continue
                    per_task = {metric: {name: _per_task(point[metric], count) for name, point in comparison.items()}
                                for metric in ("elapsed_ns", "estimated_usd")}
                    points.append({
                        "task_count": count, "task_ids": task_ids[:count], "exact_tasks": scores,
                        **{f"{metric}_per_task": costs if all(cost["total"] is not None for cost in costs.values()) else None
                           for metric, costs in per_task.items()},
                    })
                amortized.append({
                    **group, "method": method, "scheduled_task_ids": task_ids,
                    "observed_prefix_task_count": min(len(rwsp_costs), len(direct_costs)), "points": points,
                })

    matched = []
    fields = ("budget_profile", "attempt_id", "method", "exact_tasks")
    if not legacy:
        fields += ("resource_profile",)
    for (manifest, task_ids), group in catalog.items():
        for metric in ("elapsed_ns", "estimated_usd"):
            costs = [{key: row[key] for key in fields}
                     | {"cost": row[metric]} for row in group.values() if row[metric] is not None]
            for budget in sorted({row["cost"] for row in costs}):
                affordable = [row for row in costs if row["cost"] <= budget]
                profile = "budget_profile" if legacy else "resource_profile"
                if len({(_json(row[profile]), row["method"]) for row in affordable}) >= 2:
                    matched.append({
                        "manifest_sha256": manifest, "task_ids": list(task_ids), "metric": metric,
                        "budget": budget, "operating_points": affordable,
                    })
    return amortized, matched


def _build_report(
    rounds: Sequence[dict], *, target_accuracy: float, local_cost_per_second_usd: float | None,
    paired_families: Mapping[str, Pairing] | None, protocol: str,
) -> dict:
    legacy = protocol == HISTORICAL_PROTOCOL
    if not is_finite_number(target_accuracy) or not 0 <= target_accuracy <= 1:
        raise ValueError("target accuracy must be between zero and one")
    if local_cost_per_second_usd is not None and (
        not is_finite_number(local_cost_per_second_usd) or local_cost_per_second_usd < 0
    ):
        raise ValueError("local price must be finite and nonnegative")
    sources = list(rounds)
    if not sources:
        raise ValueError("provide at least one recorded mixed round")
    by_profile = defaultdict(list)
    families = _pairings(paired_families)
    prepared = [_prepare_round(source, families) for source in sources]
    if not legacy:
        _reject_duplicate_executions(prepared)
    for round_ in prepared:
        by_profile[round_["budget_profile"]].append(round_)
    profiles = []
    for name, group in by_profile.items():
        config = group[0]["configuration"]
        benchmark_protocol = group[0]["benchmark_protocol"]
        if any(round_["configuration"] != config or round_["benchmark_protocol"] != benchmark_protocol for round_ in group):
            raise ValueError("a budget profile must pin one construction configuration and benchmark protocol")
        if len({round_["manifest_sha256"] for round_ in group}) != len(group):
            raise ValueError("include each manifest once per budget profile")
        attempts = [attempt for round_ in group for attempt in round_["attempts"]]
        round_summaries = [_round_summary(round_, legacy=legacy) for round_ in group]
        profiles.append({
            "budget_profile": name, "configuration": config, "benchmark_protocol": benchmark_protocol,
            "methods": {method: _method_summary(attempts, method, legacy=legacy) for method in METHODS},
            "rounds": round_summaries,
            "round_uncertainty": {method: {
                metric: _distribution(round_["attempt_uncertainty"][method][metric]["mean"] for round_ in round_summaries)
                for metric in UNCERTAINTY_METRICS
            } for method in METHODS},
        })
    amortized, matched = _cost_curves(prepared, target_accuracy, local_cost_per_second_usd, legacy=legacy)
    return {
        "protocol": protocol, "rounds": sources,
        "options": {"target_accuracy": target_accuracy, "local_cost_per_second_usd": local_cost_per_second_usd},
        "summary": {"profiles": profiles, "amortized": amortized, "matched_cost": matched},
    }


def build_report(
    rounds: Sequence[dict], *, target_accuracy: float = 1.0, local_cost_per_second_usd: float | None = None,
    paired_families: Mapping[str, Pairing] | None = None,
) -> dict:
    """Verify the recorded rounds and summarize all scheduled outcomes and measurements."""
    return _build_report(
        rounds, target_accuracy=target_accuracy, local_cost_per_second_usd=local_cost_per_second_usd,
        paired_families=paired_families, protocol=PROTOCOL,
    )


def _json(document: object) -> str:
    return json.dumps(document, allow_nan=False, sort_keys=True, separators=(",", ":"))


def replay(report: dict, *, paired_families: Mapping[str, Pairing] | None = None) -> dict:
    """Regrade saved outcomes and reject changes to the derived report."""
    try:
        protocol = report["protocol"]
        if protocol not in (HISTORICAL_PROTOCOL, PROTOCOL):
            raise ValueError("unsupported mixed report protocol")
        expected = _build_report(report["rounds"], paired_families=paired_families, protocol=protocol, **report["options"])
        if _json(report) != _json(expected):
            raise ValueError("mixed report summary differs from replay")
    except (AttributeError, KeyError, RecursionError, TypeError) as error:
        raise ValueError("invalid mixed report") from error
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="write a provider-free mixed round and paired relational results")
    run.add_argument("--seed", type=int, help="set the fixture holdout seed")
    build = commands.add_parser("build", help="combine saved evidence into a report")
    build.add_argument("source", type=Path, help="JSON array of round inputs")
    for command in (run, build):
        command.add_argument("report", type=Path, help="output path for a new report")
        command.add_argument("--target-accuracy", type=float, default=1.0)
        command.add_argument("--local-cost-per-second-usd", type=float)
    playback = commands.add_parser("replay", help="verify a recorded report offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "replay":
            report = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
        else:
            if args.command == "run":
                def construct(context):
                    return replace(mixed_round.offline_constructor(context), usage=Usage(0, 0, 0))

                recursive = mixed_round.run_round({"reference": construct}, seed=args.seed)
                direct = run_direct_comparison(recursive, "reference", offline_session)
                sources = [{
                    "budget_profile": "offline", "recursive": recursive, "comparisons": {"reference": direct},
                }]
            else:
                sources = json.loads(args.source.read_bytes(), object_pairs_hook=unique_fields)
            report = build_report(sources, target_accuracy=args.target_accuracy,
                                  local_cost_per_second_usd=args.local_cost_per_second_usd)
            serialized = _json(report)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(serialized + "\n")
    except (OSError, ValueError, RecursionError, TypeError) as error:
        parser.error(str(error))
    print(_json(report["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
