"""Compare direct constructor baselines with a paired evaluation round."""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter_ns

from .calibration import compile_weights
from .circuit import oracle
from .construction import (
    ConstructionConfig, ConstructorTurn, Usage, is_unavailable, offline_constructor, run_construction,
)
from .evaluator import AssignmentResult, TaskResult, score_specialist
from .manifest import Manifest, ManifestTask, draw_evaluation_manifest, load_manifest, save_manifest
from .neural import is_finite_number
from .rounds import _attempt_counts, _measurements, _rate, _scores, _totals, replay_round, run_round


@dataclass(frozen=True, slots=True)
class BaselineTurn:
    data: object
    usage: Usage = Usage()
    failure: str | None = None


Adapter = Callable[[dict], BaselineTurn]


def _call(adapter: Adapter, mode: str, task: ManifestTask, assignments=None) -> tuple[BaselineTurn, dict]:
    circuit = asdict(task.circuit)
    circuit["gates"] = list(circuit["gates"])
    context = {"mode": mode, "task_id": task.task_id, "circuit": circuit}
    if assignments is not None:
        context["assignments"] = [list(assignment) for assignment in assignments]
    started = perf_counter_ns()
    try:
        turn = adapter(context)
    except Exception:
        turn = BaselineTurn(None, failure="adapter_error")
    elapsed_ns = perf_counter_ns() - started
    if type(turn) is not BaselineTurn or type(turn.usage) is not Usage or (
        turn.failure is not None and (type(turn.failure) is not str or not turn.failure.strip())
    ):
        turn = BaselineTurn(None, failure="invalid_adapter_response")
    return turn, {"elapsed_ns": elapsed_ns, **asdict(turn.usage)}


def _failed(failure: str, total: int) -> TaskResult:
    return TaskResult(False, 0, total, None, (), failure=failure)


def _score_answers(answers: object, reference: list[dict]) -> TaskResult:
    total = len(reference)
    if type(answers) not in (list, tuple) or len(answers) != total or any(
        type(bit) is not int or bit not in (0, 1) for bit in answers
    ):
        return _failed("invalid_answers", total)

    results = tuple(
        AssignmentResult(row["assignment"], row["output"], bit)
        for row, bit in zip(reference, answers, strict=True)
    )
    correct = sum(row.observed == row.expected for row in results)
    mismatch = next((row.assignment for row in results if row.observed != row.expected), None)
    return TaskResult(correct == total, correct, total, mismatch, results)


def _compare_task(task: ManifestTask, direct_weights: Adapter, direct_solver: Adapter, limit: int) -> dict:
    circuit = task.circuit
    assignments = tuple(product((0, 1), repeat=circuit.input_count))
    weights, construction = _call(direct_weights, "direct_a_to_c", task)
    if weights.failure is None:
        specialist = score_specialist(weights.data, circuit, inference_limit=limit)
    else:
        specialist = _failed(weights.failure, len(assignments))

    answers, solving = _call(direct_solver, "direct_a_solver", task, assignments)
    reference = []
    for assignment in assignments:
        started = perf_counter_ns()
        output = oracle(circuit, assignment)
        elapsed_ns = perf_counter_ns() - started
        reference.append({
            "assignment": assignment, "output": output,
            "inference": {"elapsed_ns": elapsed_ns, "gate_evaluations": task.size},
        })
    solved = (
        _score_answers(answers.data, reference) if answers.failure is None
        else _failed(answers.failure, len(assignments))
    )

    return {
        "task_id": task.task_id, "difficulty": task.difficulty,
        "direct_a_to_c": {
            "A": construction, "result": asdict(specialist),
            "weights": weights.data if specialist.generation_success else None,
        },
        "direct_a_solver": {"A": solving, "result": asdict(solved)},
        "generic_circuit": {"assignments": reference},
    }


def _summarize_direct(rows: Sequence[dict], *, emits_weights: bool) -> dict:
    results = [row["result"] for row in rows]
    observed = [row for row in results if not is_unavailable(row["failure"])]
    scores = _scores(observed)
    stages = {"A": {
        field: _totals((row["A"][field] for row in rows), len(rows))
        for field in ("elapsed_ns", "input_tokens", "output_tokens", "api_spend_usd")
    }}
    if emits_weights:
        stages["C"] = _measurements((), observed)["C"]
    elif scores is not None:
        del scores["generation_success"]
    return {
        "scores": scores, "stages": stages,
        "task_count": len(rows), "available_task_count": len(observed),
        "unavailable_task_count": len(rows) - len(observed),
        "task_failures": dict(Counter(
            row["failure"] or "behavior_mismatch" for row in results if not row["exact_success"]
        )),
    }


def _inference_elapsed(result: dict) -> int | None:
    if not result["generation_success"]:
        return 0
    measurements = [row["inference"] for row in result["assignments"]]
    if len(measurements) != result["total_assignments"] or None in measurements:
        return None
    return sum(row["elapsed_ns"] for row in measurements)


def _add_cost(total, increment):
    return None if total is None or increment is None else total + increment


def _per_task(stages: dict, count: int) -> dict:
    total = None if None in stages.values() else sum(stages.values()) / count
    return {
        **{stage: None if value is None else value / count for stage, value in stages.items()},
        "total": total,
    }


def _price_local(elapsed_ns: int | None, rate: float | None) -> float | None:
    if elapsed_ns == 0:
        return 0
    return None if elapsed_ns is None or rate is None else elapsed_ns / 1_000_000_000 * rate


def _cost_prefixes(rows: Sequence[dict], rate: float | None, *, setup: dict | None = None):
    elapsed = {"A": 0, "C": 0} if setup is None else {"A": setup["elapsed_ns"], "B": 0, "C": 0}
    api_spend = 0 if setup is None else setup["api_spend_usd"]
    correct = 0
    for count, row in enumerate(rows, 1):
        result = row["result"]
        correct += result["exact_success"]
        if setup is None:
            elapsed["A"] += row["A"]["elapsed_ns"]
            api_spend = _add_cost(api_spend, row["A"]["api_spend_usd"])
        else:
            generation = result["generation"]
            if generation is not None:
                elapsed["B"] = _add_cost(elapsed["B"], generation["elapsed_ns"])
            elif result["failure"] not in ("missing_artifact", "invalid_artifact"):
                elapsed["B"] = None
        elapsed["C"] = _add_cost(elapsed["C"], _inference_elapsed(result))
        cost = {stage: _price_local(value, rate) for stage, value in elapsed.items() if stage != "A"}
        yield {
            "exact_task_success": _rate(correct, count),
            "elapsed_ns": _per_task(elapsed, count),
            "cost_usd": _per_task({"A": api_spend, **cost}, count),
        }


def _amortized_costs(
    attempts: Sequence[dict], rwsp_tasks: Sequence[dict], tasks: Sequence[dict],
    target: float, local_rate: float | None,
) -> dict:
    tasks = [row for row in tasks if not is_unavailable(row["direct_a_to_c"]["result"]["failure"])]
    weights = [row["direct_a_to_c"] for row in tasks]
    direct_costs = list(_cost_prefixes(weights, local_rate))
    by_task_attempt = {(row["task_id"], row["attempt_id"]): row for row in rwsp_tasks}
    curves = {}
    for attempt in attempts if tasks else ():
        attempt_id = attempt["attempt_id"]
        rwsp = [by_task_attempt[row["task_id"], attempt_id] for row in tasks]
        points = []
        pairs = zip(_cost_prefixes(rwsp, local_rate, setup=attempt["A"]), direct_costs, strict=True)
        for count, (reused, direct) in enumerate(pairs, 1):
            methods = {"rwsp": reused, "direct_a_to_c": direct}
            accuracy = {name: point["exact_task_success"] for name, point in methods.items()}
            matches_target = all(score["rate"] >= target for score in accuracy.values())
            comparison = {"task_count": count, "exact_task_success": accuracy}
            for metric in ("elapsed_ns", "cost_usd"):
                stages = {name: point[metric] for name, point in methods.items()}
                status = "available"
                if not matches_target:
                    status = "target_accuracy_not_met"
                elif any(cost["total"] is None for cost in stages.values()):
                    status = "cost_unavailable"
                comparison[metric] = {**stages, "status": status}
            points.append(comparison)
        curves[attempt_id] = points
    return {
        "status": "available" if curves else "unavailable",
        "target_exact_accuracy": target, "local_cost_per_second_usd": local_rate,
        "task_ids": [row["task_id"] for row in tasks], "by_attempt": curves,
    }


def run_comparison(
    manifest: Manifest,
    round_report: Mapping,
    direct_weights: Adapter,
    direct_solver: Adapter,
    *,
    constructor: tuple[str, str] | None = None,
    task_ids: Sequence[str] | None = None,
    target_accuracy: float = 1.0,
    local_cost_per_second_usd: float | None = None,
) -> dict:
    """Score direct methods and the generic reference on the same pinned round tasks."""
    if not is_finite_number(target_accuracy) or not 0 <= target_accuracy <= 1:
        raise ValueError("target_accuracy must be between zero and one")
    if local_cost_per_second_usd is not None and (
        not is_finite_number(local_cost_per_second_usd) or local_cost_per_second_usd < 0
    ):
        raise ValueError("local_cost_per_second_usd must be finite and nonnegative")
    report = replay_round(manifest, round_report)
    models = {(row["provider"], row["model"]) for row in report["attempts"]}
    if constructor is None and len(models) == 1:
        constructor, = models
    if constructor not in models:
        raise ValueError("select the direct adapters' constructor by (provider, model)")
    scheduled = [row for row in report["attempts"] if (row["provider"], row["model"]) == constructor]
    observed = [row for row in scheduled if not is_unavailable(row["failure"])]
    available_ids = {row["attempt_id"] for row in observed}
    pinned = report["manifest"]["task_ids"]
    requested = set(pinned if task_ids is None else task_ids)
    if not requested or not requested.issubset(pinned) or (
        task_ids is not None and len(requested) != len(task_ids)
    ):
        raise ValueError("task_ids must select distinct tasks from the evaluation manifest")
    selected = [task for task in manifest.tasks if task.task_id in requested]
    limit = report["budget_profile"]["C"]["inference_work_limit"]
    tasks = [_compare_task(task, direct_weights, direct_solver, limit) for task in selected]
    rwsp_tasks = [row for row in report["tasks"]
                  if row["attempt_id"] in available_ids and row["task_id"] in requested]
    rwsp_results = [row["result"] for row in rwsp_tasks]
    weights = [row["direct_a_to_c"] for row in tasks]
    solver = [row["direct_a_solver"] for row in tasks]
    reference = [item["inference"] for row in tasks for item in row["generic_circuit"]["assignments"]]
    comparison = {
        "version": 1,
        "manifest": report["manifest"],
        "constructor": {"provider": constructor[0], "model": constructor[1]},
        "task_ids": [row["task_id"] for row in tasks],
        "C_inference_work_limit": limit,
        "tasks": tasks,
        "amortized": _amortized_costs(observed, rwsp_tasks, tasks, target_accuracy, local_cost_per_second_usd),
        "summary": {
            "rwsp": {
                **_attempt_counts(scheduled, len(observed)),
                "scores": _scores(rwsp_results), "stages": _measurements(scheduled, rwsp_results),
            },
            "direct_a_to_c": _summarize_direct(weights, emits_weights=True),
            "direct_a_solver": _summarize_direct(solver, emits_weights=False),
            "generic_circuit": {
                "scores": {"exact_task_success": _rate(len(tasks), len(tasks)),
                           "per_input_accuracy": _rate(len(reference), len(reference))},
                "stages": {"inference": {
                    field: _totals((row[field] for row in reference), len(reference))
                    for field in ("elapsed_ns", "gate_evaluations")
                }},
            },
        },
    }
    return json.loads(json.dumps(comparison, allow_nan=False))


def offline_comparison(development: Manifest) -> tuple[Manifest, dict]:
    """Exercise the comparison with deterministic local outputs and synthetic API spend."""
    def constructor(context):
        return ConstructorTurn(offline_constructor(context).action, Usage(0, 0, 2))

    attempt = run_construction(
        constructor, {task.task_id: task.circuit for task in development.tasks},
        config=ConstructionConfig("local", "offline-comparison", 3),
    )
    manifest = draw_evaluation_manifest(development, seed=1)
    report = run_round(manifest, {"offline-comparison": attempt}, development=development)
    circuits = {task.task_id: task.circuit for task in manifest.tasks}

    def weights(context):
        return BaselineTurn(compile_weights(circuits[context["task_id"]]), Usage(0, 0, 2))

    def solve(context):
        circuit = circuits[context["task_id"]]
        return BaselineTurn([oracle(circuit, bits) for bits in context["assignments"]], Usage(0, 0, 1))

    return manifest, run_comparison(manifest, report, weights, solve, local_cost_per_second_usd=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="write the fixture's pinned manifest to a new file")
    parser.add_argument("--output", type=Path, help="write the fixture report to a new file instead of stdout")
    args = parser.parse_args()
    try:
        manifest, report = offline_comparison(load_manifest(Path("fixtures/development.json")))
        if args.manifest is not None:
            save_manifest(manifest, args.manifest)
        contents = json.dumps(report, separators=(",", ":"), allow_nan=False)
        if args.output is None:
            print(contents)
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(contents + "\n")
        return 0
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
