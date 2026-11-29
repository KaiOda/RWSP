"""Pair direct model sessions with already scored tasks from a frozen round."""

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from time import perf_counter_ns

from .baselines import Adapter, BaselineTurn
from .construction import Usage, is_unavailable
from .rounds import _totals

PROTOCOL = "rwsp-paired-direct-v1"
UNAVAILABILITY_PROTOCOL = "rwsp-paired-direct-v2"
RWSP = "rwsp"
WEIGHTS = "direct_a_to_c"
SOLVER = "direct_a_solver"
SessionFactory = Callable[[str, str, dict], Adapter]


@dataclass(frozen=True)
class PairedInstance:
    instance_id: str
    observation: object
    answer_failure: Callable[[object], str | None]


@dataclass(frozen=True)
class PairedTask:
    task_id: str
    family_version: str
    specification: dict
    architecture: str
    instances: tuple[PairedInstance, ...]
    recursive_result: dict
    score_weights: Callable[[object, int], dict]


def _json_value(value: object):
    return json.loads(json.dumps(value, allow_nan=False))


def _session_profile() -> dict:
    return {"max_requests": 1, "tools": []}


def _request(open_session: SessionFactory, method: str, session_id: str, context: dict) -> dict:
    started = perf_counter_ns()
    try:
        turn = open_session(method, session_id, _session_profile())(_json_value(context))
    except Exception:
        turn = BaselineTurn(None, failure="adapter_error")
    elapsed = perf_counter_ns() - started
    if type(turn) is not BaselineTurn or type(turn.usage) is not Usage or (
        turn.failure is not None and (type(turn.failure) is not str or not turn.failure.strip())
    ):
        turn = BaselineTurn(None, failure="invalid_adapter_response")
    try:
        response = _json_value(turn.data)
    except (ValueError, TypeError, RecursionError):
        turn = BaselineTurn(None, turn.usage, turn.failure or "invalid_output")
        response = None
    return {
        "session_id": session_id, "response": response, "failure": turn.failure,
        "usage": asdict(turn.usage), "elapsed_ns": elapsed,
    }


def _check_pairing(result: dict, instance_ids: tuple[str, ...], limit: int) -> None:
    instances = result["instances"]
    if result["total_instances"] != len(instance_ids) or (
        (instances or result["generation_success"])
        and tuple(row["instance_id"] for row in instances) != instance_ids
    ):
        raise ValueError("scored result does not match the paired fresh instance IDs")
    if any(row["inference"]["work_limit"] != limit for row in instances):
        raise ValueError("scored specialist used a different inference limit")


def _score_answers(instances: tuple[PairedInstance, ...], records: list[dict]) -> dict:
    results = []
    for instance, record in zip(instances, records, strict=True):
        failure = record["failure"]
        if failure is None:
            failure = instance.answer_failure(record["response"])
        results.append({"instance_id": instance.instance_id, "failure": failure})
    correct = sum(row["failure"] is None for row in results)
    available = sum(not is_unavailable(row["failure"]) for row in results)
    return {
        "exact_success": correct == len(instances), "correct_instances": correct,
        "total_instances": len(instances), "available_instances": available, "instances": results,
        "failure": next((row["failure"] for row in results if is_unavailable(row["failure"])), None)
        or next((row["failure"] for row in results if row["failure"] is not None), None),
    }


def _compare(task: PairedTask, request, inference_limit: int) -> dict:
    ids = tuple(instance.instance_id for instance in task.instances)
    public_task = {"family_version": task.family_version, **task.specification}
    weight_record = request(WEIGHTS, f"{WEIGHTS}:{task.task_id}", {
        "task": public_task, "architecture": task.architecture,
    })
    if weight_record["failure"] is None:
        specialist = task.score_weights(weight_record["response"], inference_limit)
        _check_pairing(specialist, ids, inference_limit)
    else:
        specialist = {
            "exact_success": False, "correct_instances": 0, "total_instances": len(ids),
            "generation_success": False, "failure": weight_record["failure"], "instances": [],
        }
    answer_records = [
        request(SOLVER, f"{SOLVER}:{task.task_id}:{instance.instance_id}", {
            "task": public_task, "observation": instance.observation,
        })
        for instance in task.instances
    ]
    return {
        "task_id": task.task_id, "family_version": task.family_version, "instance_ids": ids,
        RWSP: task.recursive_result,
        WEIGHTS: {"requests": [weight_record], "result": specialist},
        SOLVER: {"requests": answer_records, "result": _score_answers(task.instances, answer_records)},
    }


def _rate(correct: int, available: int) -> dict:
    return {"numerator": correct, "denominator": available, "rate": correct / available if available else None}


def _summary(rows: list[dict], method: str, recursive_unavailability: str | None) -> dict:
    results = [row[method]["result"] for row in rows]
    if method == RWSP and recursive_unavailability is not None:
        results = [{**result, "failure": recursive_unavailability} for result in results]
    available = [result for result in results if not is_unavailable(result["failure"])]
    available_instances = (
        sum(result["available_instances"] for result in results) if method == SOLVER
        else sum(result["total_instances"] for result in available)
    )
    scored_instances = results if method == SOLVER else available
    summary = {
        "task_count": len(results), "available_task_count": len(available),
        "instance_count": sum(result["total_instances"] for result in results),
        "exact_task_success": _rate(sum(result["exact_success"] for result in available), len(available)),
        "instance_success": _rate(sum(result["correct_instances"] for result in scored_instances), available_instances),
        "task_failures": dict(Counter(
            result["failure"] or "constraint_mismatch" for result in results if not result["exact_success"]
        )),
    }
    if method != SOLVER:
        summary["generation_success"] = _rate(sum(result["generation_success"] for result in available), len(available))
    if method != RWSP:
        requests = [request for row in rows for request in row[method]["requests"]]
        summary["A"] = {
            "request_count": len(requests),
            "unavailable_request_count": sum(is_unavailable(request["failure"]) for request in requests),
            "elapsed_ns": _totals((request["elapsed_ns"] for request in requests), len(requests)),
            **{
                field: _totals((request["usage"][field] for request in requests), len(requests))
                for field in Usage.__dataclass_fields__
            },
        }
    return summary


def _comparison(
    tasks: Sequence[PairedTask], request, inference_limit: int, recursive_unavailability: str | None,
) -> dict:
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    if not tasks or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("provide distinct paired tasks")
    if recursive_unavailability is not None and (
        type(recursive_unavailability) is not str or not is_unavailable(recursive_unavailability)
        or any(task.recursive_result["result"]["failure"] != "missing_artifact" for task in tasks)
    ):
        raise ValueError("recursive unavailability requires an unavailable construction")
    for task in tasks:
        ids = tuple(instance.instance_id for instance in task.instances)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("paired task requires distinct fresh instance IDs")
        if task.recursive_result["task_id"] != task.task_id:
            raise ValueError("recursive result does not match the paired task ID")
        _check_pairing(task.recursive_result["result"], ids, inference_limit)
    rows = [_compare(task, request, inference_limit) for task in tasks]
    availability = (
        {"protocol": PROTOCOL} if recursive_unavailability is None
        else {"protocol": UNAVAILABILITY_PROTOCOL, "recursive_unavailability": recursive_unavailability}
    )
    return _json_value({
        **availability,
        "budget_profile": {"A": _session_profile(), "C": {"inference_work_limit": inference_limit}},
        "tasks": rows,
        "summary": {method: _summary(rows, method, recursive_unavailability) for method in (RWSP, WEIGHTS, SOLVER)},
    })


def run_comparison(
    tasks: Sequence[PairedTask], open_session: SessionFactory, *,
    inference_limit: int, recursive_unavailability: str | None = None,
) -> dict:
    """Open a fresh isolated session per task for weights and per instance for answers."""
    return _comparison(tasks, lambda *args: _request(open_session, *args), inference_limit, recursive_unavailability)


def replay_comparison(
    tasks: Sequence[PairedTask], report: dict, *, inference_limit: int, recursive_unavailability: str | None = None,
) -> dict:
    """Regrade recorded responses with the caller's pinned family tasks and verified recursive results."""
    try:
        if report["protocol"] == PROTOCOL:
            recursive_unavailability = None
        elif report["protocol"] != UNAVAILABILITY_PROTOCOL:
            raise ValueError("unsupported paired direct protocol")
        recorded = iter(
            request for row in report["tasks"] for method in (WEIGHTS, SOLVER) for request in row[method]["requests"]
        )

        def request(_method, session_id, _context):
            row = next(recorded)
            if row.keys() != {"session_id", "response", "failure", "usage", "elapsed_ns"} or (
                row["session_id"] != session_id or type(row["elapsed_ns"]) is not int or row["elapsed_ns"] < 0
                or (row["failure"] is not None and (type(row["failure"]) is not str or not row["failure"].strip()))
                or row["usage"].keys() != Usage.__dataclass_fields__.keys()
            ):
                raise ValueError("invalid recorded direct request")
            Usage(**row["usage"])
            return row

        expected = _comparison(tasks, request, inference_limit, recursive_unavailability)
        for replayed, saved in zip(expected["tasks"], report["tasks"], strict=True):
            replayed_instances = replayed[WEIGHTS]["result"]["instances"]
            saved_instances = saved[WEIGHTS]["result"]["instances"]
            for instance, saved_instance in zip(replayed_instances, saved_instances, strict=True):
                elapsed = saved_instance["inference"]["elapsed_ns"]
                if type(elapsed) is not int or elapsed < 0:
                    raise ValueError("invalid recorded specialist time")
                instance["inference"]["elapsed_ns"] = elapsed
        if json.dumps(expected, sort_keys=True, allow_nan=False) != json.dumps(report, sort_keys=True, allow_nan=False):
            raise ValueError("paired task, request, or outcome differs from replay")
    except (AttributeError, KeyError, StopIteration, TypeError, RecursionError) as error:
        raise ValueError("invalid paired comparison report") from error
    return report
