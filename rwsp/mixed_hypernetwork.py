"""Fit, score, and replay a teacher-weight hypernetwork on the mixed round."""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import randbits
from time import perf_counter_ns

from . import graph, graph_constraints, planning, relational
from .benchmark import GRAPH, PLANNING, RELATIONAL, WeightGeneration, generate_weights
from .circuit import ENCODED_SIZE
from .evaluator import DEFAULT_GENERATION_LIMIT
from .hypernetwork import FitConfig, fit_ridge_readout
from .mixed_round import (
    DENSE_RELATIONAL_PROTOCOLS, HARD_PROTOCOLS, OUTPUT_WIDTH, PROTOCOL as MIXED_PROTOCOL, RECURRENT_GRAPH_PROTOCOLS,
    RECURRENT_PLANNING_PROTOCOL, MixedTask, Result, development_tasks, draw_mixed_manifest, evaluate_mixed_task,
)
from .neural import (
    MAX_ARTIFACT_BYTES, Affine, FrozenProgrammer, ReLU, affine, dump_programmer, load_programmer, relu, run,
    unique_fields,
)
from .replay import normalize_elapsed

PROTOCOL = "rwsp-mixed-hypernetwork-v1"
_STANDALONE = {
    RELATIONAL: (relational.round_reference_programmer, relational.score_relational),
    GRAPH: (graph.reference_programmer, graph.score_graph),
    PLANNING: (planning.reference_programmer, planning.score_planning),
}
FIT_SEED = FitConfig.seed


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


@dataclass(frozen=True)
class FittedMixedHypernetwork:
    artifact: bytes
    training: dict


def _standalone(task: MixedTask):
    template, score = _STANDALONE[task.envelope.family]
    if isinstance(task.goal, graph_constraints.GraphConstraintGoal):
        template = graph_constraints.reference_programmer
    if task.protocol in DENSE_RELATIONAL_PROTOCOLS and task.envelope.family == RELATIONAL:
        from . import dense_relational

        return dense_relational.reference_programmer, dense_relational.score_relational
    if task.protocol in RECURRENT_GRAPH_PROTOCOLS and task.envelope.family == GRAPH:
        from . import recurrent_graph

        return recurrent_graph.reference_programmer, recurrent_graph.score_graph
    if task.protocol == RECURRENT_PLANNING_PROTOCOL and task.envelope.family == PLANNING:
        from . import recurrent_planning

        return recurrent_planning.reference_programmer, recurrent_planning.score_planning
    if task.protocol in HARD_PROTOCOLS:
        from . import hard_graph, hard_planning

        return {
            RELATIONAL: (relational.composition_reference_programmer, relational.score_relational),
            GRAPH: (hard_graph.reference_programmer, hard_graph.score_graph),
            PLANNING: (hard_planning.reference_programmer, hard_planning.score_planning),
        }[task.envelope.family]
    return template, score


def _analytical_bundle(task: MixedTask) -> WeightGeneration:
    template, _ = _standalone(task)
    bundle = generate_weights(template(), task.envelope, task.weight_count)
    if bundle.weights is None:
        raise ValueError(f"invalid public analytical bundle: {bundle.failure}")
    return bundle


def fit_mixed_hypernetwork(*, seed: int = FIT_SEED, protocol: str = MIXED_PROTOCOL) -> FittedMixedHypernetwork:
    """Freeze a fitted B. Training can only read the benchmark's public development tasks."""
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("fit seed must be a 128-bit unsigned integer")

    started = perf_counter_ns()
    development = development_tasks(protocol=protocol)
    encoded = tuple(task.envelope.encoded() for task in development)
    config = FitConfig(seed=seed, input_scale=1 / max(abs(field) for values in encoded for field in values))
    rng = Random(config.seed)
    hidden = tuple(
        tuple((2 * rng.random() - 1) * config.input_scale for _ in range(ENCODED_SIZE))
        + (2 * rng.random() - 1,)
        for _ in range(config.hidden_width)
    )

    targets = []
    teacher_work = 0
    for task in development:
        bundle = _analytical_bundle(task)
        teacher_work += bundle.generation.work_used
        targets.append(bundle.weights + (0.0,) * (OUTPUT_WIDTH - task.weight_count))

    features = tuple((*relu(affine(hidden, values)), 1.0) for values in encoded)
    readout = fit_ridge_readout(features, tuple(targets), config.ridge)
    frozen = FrozenProgrammer((Affine(hidden), ReLU(), Affine(readout)))
    artifact = dump_programmer(frozen)

    target_count = len(development) * OUTPUT_WIDTH
    zero_mse = sum(weight**2 for target in targets for weight in target) / target_count
    fitted_mse = sum(
        (observed - expected)**2
        for values, target in zip(encoded, targets, strict=True)
        for observed, expected in zip(run(frozen, values), target, strict=True)
    ) / target_count
    return FittedMixedHypernetwork(artifact, {
        "method": config.method,
        "fit_seed": config.seed,
        "development": {
            "protocol": protocol,
            "split": "development",
            "seed": None,
            "task_ids": [task.task_id for task in development],
            "instance_ids_by_task": [[instance.instance_id for instance in task.instances] for task in development],
            "sha256": sha256(_json_bytes([task.document() for task in development])).hexdigest(),
            "teacher": "public_analytical_family_templates",
            "teacher_targets_sha256": sha256(_json_bytes(targets)).hexdigest(),
        },
        "budget": {
            "training_examples": len(development),
            "target_scalars": target_count,
            "hidden_width": config.hidden_width,
            "readout_solves": 1,
            "ridge": config.ridge,
            "input_scale": config.input_scale,
            "teacher_generation_work_limit_per_task": DEFAULT_GENERATION_LIMIT,
            "artifact_byte_limit": MAX_ARTIFACT_BYTES,
            "api_requests": 0,
            "api_spend_usd": 0,
        },
        "teacher_generation_work": teacher_work,
        "zero_readout_mse": zero_mse,
        "fitted_mse": fitted_mse,
        "elapsed_ns": perf_counter_ns() - started,
        "receipt": {"sha256": sha256(artifact).hexdigest(), "size_bytes": len(artifact)},
    })


def _task_record(task: MixedTask, result: Result, bundle: WeightGeneration) -> dict:
    digest = None if bundle.weights is None else sha256(_json_bytes(bundle.weights)).hexdigest()
    if result.weights_sha256 != digest:
        raise ValueError(f"recorded bundle differs from specialist weights for {task.task_id}")
    return {
        "task_id": task.task_id,
        "family": task.family,
        "weights": bundle.weights,
        "result": asdict(result),
    }


def _scores(task_records: list[dict]) -> dict:
    scores = {}
    for row in task_records:
        result = row["result"]
        count = scores.setdefault(row["family"], {
            "exact_tasks": 0, "total_tasks": 0, "valid_bundles": 0,
            "correct_instances": 0, "total_instances": 0,
            "weight_preparation_work": 0, "specialist_inference_work": 0,
        })
        count["exact_tasks"] += result["exact_success"]
        count["total_tasks"] += 1
        count["valid_bundles"] += result["generation_success"]
        count["correct_instances"] += result["correct_instances"]
        count["total_instances"] += result["total_instances"]
        preparation = result["generation"] or row.get("direct_construction")
        count["weight_preparation_work"] += preparation["work_used"] if preparation else 0
        count["specialist_inference_work"] += sum(
            instance["inference"]["work_used"] for instance in result["instances"]
        )
    return scores


def run_round(
    *, seed: int | None = None, fit_seed: int = FIT_SEED, seed_source: Callable[[int], int] = randbits,
    protocol: str = MIXED_PROTOCOL,
) -> dict:
    """Freeze B before drawing the common holdout and score both methods offline."""
    options = {} if protocol == MIXED_PROTOCOL else {"protocol": protocol}
    fit = fit_mixed_hypernetwork(seed=fit_seed, **options)
    manifest = draw_mixed_manifest(seed_source(128) if seed is None else seed, protocol=protocol)
    return score_fit(fit, manifest)


def score_fit(fit: FittedMixedHypernetwork, manifest) -> dict:
    """Score a development-only freeze and its teacher on the same recorded manifest."""
    if fit.training["development"]["protocol"] != manifest.protocol:
        raise ValueError("the fitted hypernetwork and manifest use different mixed protocols")
    frozen = load_programmer(fit.artifact)
    fitted_tasks = []
    standalone_tasks = []
    for task in manifest.tasks:
        result = evaluate_mixed_task(frozen, task)
        # The evaluator exposes a digest; a second metered pass captures the actual C bundle for audit.
        captured = generate_weights(frozen, task.envelope, task.weight_count, output_width=OUTPUT_WIDTH)
        fitted_tasks.append({
            **_task_record(task, result, captured), "audit_bundle_capture": asdict(captured.generation),
        })

        started = perf_counter_ns()
        standalone = _analytical_bundle(task)
        preparation = {**asdict(standalone.generation), "elapsed_ns": perf_counter_ns() - started}
        _, score = _standalone(task)
        direct_result = score(standalone.weights, task.goal, task.instances, inference_limit=task.inference_limit)
        standalone_tasks.append({
            **_task_record(task, direct_result, standalone), "direct_construction": preparation,
        })

    return json.loads(_json_bytes({
        "protocol": PROTOCOL,
        "manifest": manifest.document(),
        "manifest_sha256": manifest.sha256,
        "methods": {
            "fitted_hypernetwork": {
                "training": fit.training,
                "artifact": fit.artifact.decode("ascii"),
                "tasks": fitted_tasks,
                "scores": _scores(fitted_tasks),
            },
            "standalone_analytical": {
                "coverage": {
                    "label": "analytical_control_shares_teacher_templates",
                    "families": ["relational", "graph", "planning"],
                    "construction_input": "held_out_encoded_goal_and_fixed_specialist_weight_layout",
                    "construction_instance_access": False,
                    "construction_work_limit_per_task": DEFAULT_GENERATION_LIMIT,
                    "api_requests": 0,
                    "api_spend_usd": 0,
                },
                "tasks": standalone_tasks,
                "scores": _scores(standalone_tasks),
            },
        },
    }))


def _summary(report: dict) -> dict:
    return {
        "manifest_sha256": report["manifest_sha256"],
        "receipt": report["methods"]["fitted_hypernetwork"]["training"]["receipt"],
        "scores": {method: record["scores"] for method, record in report["methods"].items()},
    }


def replay(report: dict) -> dict:
    """Refit B from public data, then verify its bytes, the paired manifest and all scores."""
    try:
        expected = run_round(
            seed=int(report["manifest"]["seed"], 16),
            fit_seed=report["methods"]["fitted_hypernetwork"]["training"]["fit_seed"],
            protocol=report["manifest"]["protocol"],
        )
        if _json_bytes(normalize_elapsed(report)) != _json_bytes(normalize_elapsed(expected)):
            raise ValueError("recorded training, manifest, weights, or scores differ from replay")
    except (KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid mixed hypernetwork report") from error
    return _summary(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="fit and score the comparison, then save a new report")
    run_command.add_argument("report", type=Path)
    run_command.add_argument("--seed", type=int, help="use the same holdout seed as a strict round")
    run_command.add_argument("--fit-seed", type=int, default=FIT_SEED, help="seed the random ReLU features")
    replay_command = commands.add_parser("replay", help="verify an existing report offline")
    replay_command.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_round(seed=args.seed, fit_seed=args.fit_seed)
            with args.report.open("xb") as stream:
                stream.write(_json_bytes(report) + b"\n")
            summary = _summary(report)
        else:
            summary = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
