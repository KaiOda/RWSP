"""Score independent frozen construction attempts on one held-out manifest."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from .construction import (
    PROTOCOL, ArtifactReceipt, ConstructionConfig, ConstructionResult, ConstructorTurn,
    construction_context, is_unavailable, offline_constructor, run_construction,
)
from .evaluator import evaluate
from .manifest import (
    Manifest, draw_evaluation_manifest, load_manifest, save_manifest, validate_manifest, validate_split,
)
from .neural import ARTIFACT_FORMAT, MAX_ARTIFACT_BYTES
from .specialist import SPECIALIST_WEIGHT_COUNT

REPORT_VERSION = 1


def _manifest_identity(manifest: Manifest) -> dict:
    validate_manifest(manifest)
    if manifest.split != "evaluation":
        raise ValueError("a paired round requires an evaluation manifest")
    return {
        "split": manifest.split,
        "seed": f"{manifest.seed:032x}",
        "task_ids": [task.task_id for task in manifest.tasks],
    }


def _attempt_row(attempt_id: str, attempt: ConstructionResult) -> tuple[dict, bytes | None]:
    artifact = attempt.artifact if attempt.failure is None else None
    failure = attempt.failure
    receipt = None
    if artifact is not None:
        if type(artifact) is not bytes:
            failure = "invalid_artifact"
        else:
            receipt = ArtifactReceipt(hashlib.sha256(artifact).hexdigest(), len(artifact))
            if receipt != attempt.receipt:
                failure = "artifact_receipt_mismatch"
    elif failure is None:
        failure = "missing_artifact"
    if failure is not None:
        artifact = receipt = None
    return {
        "attempt_id": attempt_id,
        "provider": attempt.config.provider,
        "model": attempt.config.model,
        "failure": failure,
        "A": {"actions": len(attempt.events), "elapsed_ns": attempt.elapsed_ns, **asdict(attempt.usage)},
        "B": {
            "artifact_bytes": None if receipt is None else receipt.size_bytes,
            "artifact_sha256": None if receipt is None else receipt.sha256,
        },
        "audit": attempt.audit_document(),
    }, artifact


def run_round(
    manifest: Manifest,
    attempts: Mapping[str, ConstructionResult],
    *,
    development: Manifest,
) -> dict:
    """Score completed independent attempts with stable caller-supplied IDs and shared limits."""
    identity = _manifest_identity(manifest)
    validate_split(development, manifest)
    if not attempts or any(type(key) is not str or not key.strip() for key in attempts):
        raise ValueError("provide at least one construction attempt with a nonempty ID")
    public_tasks = {task.task_id: task.circuit for task in development.tasks}
    for attempt_id, attempt in attempts.items():
        if attempt.public_context != construction_context(public_tasks, attempt.config):
            raise ValueError(f"construction attempt {attempt_id!r} used a different development context")

    budgets = {
        (attempt.config.max_actions, attempt.config.generation_limit, attempt.config.inference_limit)
        for attempt in attempts.values()
    }
    if len(budgets) != 1:
        raise ValueError("all construction attempts must share one budget profile")
    (max_actions, generation_limit, inference_limit), = budgets

    attempt_rows = []
    task_rows = []
    for attempt_id, attempt in attempts.items():
        row, artifact = _attempt_row(attempt_id, attempt)
        attempt_rows.append(row)
        for task, task_id in zip(manifest.tasks, identity["task_ids"], strict=True):
            result = evaluate(
                artifact, task.circuit, generation_limit=generation_limit, inference_limit=inference_limit,
            )
            task_rows.append({
                "attempt_id": attempt_id, "task_id": task_id,
                "difficulty": task.difficulty, "result": asdict(result),
            })

    document = {
        "version": REPORT_VERSION,
        "protocol": PROTOCOL,
        "manifest": identity,
        "budget_profile": {
            "A": {"max_actions": max_actions},
            "B": {"generation_work_limit": generation_limit, "artifact_byte_limit": MAX_ARTIFACT_BYTES},
            "C": {"inference_work_limit": inference_limit},
        },
        "attempts": attempt_rows,
        "tasks": task_rows,
        "summary": aggregate_round(manifest, attempt_rows, task_rows),
    }
    return json.loads(json.dumps(document, allow_nan=False))


def _rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}


def _scores(rows: Sequence[dict]) -> dict | None:
    if not rows:
        return None
    return {
        "exact_task_success": _rate(sum(row["exact_success"] for row in rows), len(rows)),
        "generation_success": _rate(sum(row["generation_success"] for row in rows), len(rows)),
        "per_input_accuracy": _rate(
            sum(row["correct_assignments"] for row in rows),
            sum(row["total_assignments"] for row in rows),
        ),
    }


def _uncertainty(values: list[float]) -> dict:
    return {
        "n": len(values), "mean": mean(values), "min": min(values), "max": max(values),
        "sample_sd": stdev(values) if len(values) > 1 else None,
    }


def _totals(values, expected: int) -> dict:
    measured = [value for value in values if value is not None]
    return {
        "total": sum(measured) if measured else None, "measured": len(measured), "expected": expected,
    }


def _measurements(attempts: Sequence[dict], results: Sequence[dict]) -> dict:
    generations = [row["generation"] for row in results if row["generation"] is not None]
    inferences = [
        row["inference"] for result in results for row in result["assignments"]
        if row["inference"] is not None
    ]
    total_assignments = sum(row["total_assignments"] for row in results)
    local_usage = {"input_tokens": 0, "output_tokens": 0, "api_spend_usd": 0}
    return {
        "A": {
            field: _totals((row["A"][field] for row in attempts), len(attempts))
            for field in ("actions", "elapsed_ns", "input_tokens", "output_tokens", "api_spend_usd")
        },
        "B": {
            **local_usage,
            "artifact_bytes": _totals((row["B"]["artifact_bytes"] for row in attempts), len(attempts)),
            "work_used": _totals((row["work_used"] for row in generations), len(results)),
            "elapsed_ns": _totals((row["elapsed_ns"] for row in generations), len(results)),
        },
        "C": {
            **local_usage,
            "specialist_weight_count": SPECIALIST_WEIGHT_COUNT,
            "artifact_bytes": None,
            "work_used": _totals((row["work_used"] for row in inferences), total_assignments),
            "elapsed_ns": _totals((row["elapsed_ns"] for row in inferences), total_assignments),
        },
    }


def _attempt_counts(attempts: Sequence[dict], available_count: int) -> dict:
    return {
        "attempt_count": len(attempts),
        "available_attempt_count": available_count,
        "unavailable_attempt_count": len(attempts) - available_count,
        "construction_failures": dict(Counter(row["failure"] for row in attempts if row["failure"] is not None)),
    }


def aggregate_round(manifest: Manifest, attempts: Sequence[dict], tasks: Sequence[dict]) -> dict:
    """Summarize recorded attempt and task rows without executing any benchmarks."""
    task_ids = _manifest_identity(manifest)["task_ids"]
    attempt_ids = [row["attempt_id"] for row in attempts]
    if not attempt_ids or len(set(attempt_ids)) != len(attempt_ids) or any(
        type(key) is not str or not key.strip() for key in attempt_ids
    ):
        raise ValueError("recorded attempts must have unique nonempty IDs")

    expected = set(product(attempt_ids, task_ids))
    actual = {(row["attempt_id"], row["task_id"]) for row in tasks}
    if expected != actual or len(actual) != len(tasks):
        raise ValueError("report must contain exactly one result per attempt and manifest task")
    pinned = dict(zip(task_ids, manifest.tasks, strict=True))
    available_ids = {row["attempt_id"] for row in attempts if not is_unavailable(row["failure"])}

    by_attempt = defaultdict(list)
    by_difficulty = defaultdict(list)
    for row in tasks:
        task = pinned[row["task_id"]]
        result = row["result"]
        if row["difficulty"] != task.difficulty or result["total_assignments"] != 1 << task.circuit.input_count:
            raise ValueError("task result metadata does not match the pinned manifest")
        if row["attempt_id"] in available_ids:
            by_attempt[row["attempt_id"]].append(result)
            by_difficulty[task.difficulty].append(result)

    attempt_scores = {attempt_id: _scores(by_attempt[attempt_id]) for attempt_id in attempt_ids
                      if attempt_id in available_ids}
    models = defaultdict(list)
    for row in attempts:
        models[row["provider"], row["model"]].append(row["attempt_id"])
    by_model = []
    for (provider, model), ids in sorted(models.items()):
        observed = [attempt_id for attempt_id in ids if attempt_id in available_ids]
        rows = [result for attempt_id in observed for result in by_attempt[attempt_id]]
        scores = _scores(rows)
        by_model.append({
            "provider": provider, "model": model, "attempt_ids": ids,
            "available_attempt_ids": observed, "scores": scores,
            "attempt_uncertainty": None if scores is None else {
                metric: _uncertainty([attempt_scores[attempt_id][metric]["rate"] for attempt_id in observed])
                for metric in scores
            },
        })

    results = [row["result"] for row in tasks if row["attempt_id"] in available_ids]
    return {
        **_attempt_counts(attempts, len(available_ids)),
        "task_failures": dict(Counter(
            row["failure"] or "behavior_mismatch" for row in results if not row["exact_success"]
        )),
        "scores": _scores(results),
        "by_attempt": attempt_scores,
        "by_difficulty": {name: _scores(rows) for name, rows in sorted(by_difficulty.items())},
        "by_model": by_model,
        "stages": _measurements(attempts, results),
    }


def replay_round(manifest: Manifest, report: Mapping) -> dict:
    """Regenerate the summary from the recorded rows and check their manifest identity."""
    if report.get("version") != REPORT_VERSION or report.get("protocol") != PROTOCOL:
        raise ValueError("unsupported round report version or construction protocol")
    if report.get("manifest") != _manifest_identity(manifest):
        raise ValueError("report does not match the pinned manifest")
    return {**report, "summary": aggregate_round(manifest, report["attempts"], report["tasks"])}


def offline_round(development: Manifest) -> tuple[Manifest, dict]:
    """Exercise exact success, construction exhaustion, and invalid generated weights."""
    if development.split != "development":
        raise ValueError("the offline round requires the development manifest")
    tasks = {task.task_id: task.circuit for task in development.tasks}
    config = ConstructionConfig("local", "offline-fixture", 3)

    def invalid_weights(_context):
        return ConstructorTurn({
            "action": "submit",
            "rationale": "Finite graph coefficients overflow when evaluating any gate ID.",
            "artifact": {
                "format": ARTIFACT_FORMAT,
                "layers": [{
                    "op": "sparse_affine",
                    "rows": [[1e308, 0, 1e308]] + [[0]] * (SPECIALIST_WEIGHT_COUNT - 1),
                }],
            },
        })

    attempts = {
        attempt_id: run_construction(adapter, tasks, config=config)
        for attempt_id, adapter in (
            ("offline-success", offline_constructor),
            ("offline-exhausted", lambda _: ConstructorTurn(None)),
            ("offline-invalid-weights", invalid_weights),
        )
    }
    manifest = draw_evaluation_manifest(development, seed=1)
    return manifest, run_round(manifest, attempts, development=development)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="score the local fixture, including its expected failures")
    demo.add_argument("--manifest", type=Path, help="write the fixture's pinned manifest to a new file")
    replay = commands.add_parser("replay", help="recompute aggregation from a saved report")
    replay.add_argument("manifest", type=Path)
    replay.add_argument("report", type=Path)
    for command in (demo, replay):
        command.add_argument("--output", type=Path, help="write the report to a new file instead of stdout")
    args = parser.parse_args()

    try:
        if args.command == "demo":
            manifest, report = offline_round(load_manifest(Path("fixtures/development.json")))
            if args.manifest is not None:
                save_manifest(manifest, args.manifest)
        else:
            manifest = load_manifest(args.manifest)
            report = replay_round(manifest, json.loads(args.report.read_text(encoding="utf-8")))
        contents = json.dumps(report, separators=(",", ":"), allow_nan=False)
        if args.output is None:
            print(contents)
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(contents + "\n")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
