"""Fit the pilot's trained hypernetwork comparison on public development tasks."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from time import perf_counter_ns

from .calibration import calibration_manifest, compile_weights
from .circuit import ENCODED_SIZE, MAX_WIRES, encode
from .manifest import Manifest, TaskReplay, load_manifest, replay_manifest, validate_manifest
from .neural import ARTIFACT_FORMAT, MAX_ARTIFACT_BYTES, Matrix, affine, dot, relu, run, validate_programmer


@dataclass(frozen=True)
class FitConfig:
    method: str = "random_relu_features_ridge_readout"
    seed: int = 0x52575350  # RWSP
    hidden_width: int = 32
    ridge: float = 1e-6
    input_scale: float = 1 / MAX_WIRES


@dataclass(frozen=True)
class TrainingReport:
    config: FitConfig
    development_seed: str
    development_task_ids: tuple[str, ...]
    zero_readout_mse: float
    fitted_mse: float
    elapsed_ns: int
    artifact_bytes: int
    artifact_byte_limit: int
    artifact_sha256: str


@dataclass(frozen=True)
class TrainedHypernetwork:
    development: Manifest
    artifact: bytes
    training: TrainingReport


@dataclass(frozen=True)
class HypernetworkReport:
    baseline: str
    split: str
    seed: str
    training: TrainingReport
    tasks: tuple[TaskReplay, ...]
    exact_tasks: int
    total_tasks: int
    correct_assignments: int
    total_assignments: int
    per_input_accuracy: float
    generation_failures: int


def _fit_readout(features: Matrix, targets: Matrix, ridge: float) -> Matrix:
    columns = tuple(zip(*features, strict=True))
    outputs = tuple(zip(*targets, strict=True))
    width = len(columns)
    # Solve (H^T H + ridge I) W = H^T Y for all output rows together.
    system = [
        [dot(column, other) + (ridge if i == j else 0.0) for j, other in enumerate(columns)]
        + [dot(column, output) for output in outputs]
        for i, column in enumerate(columns)
    ]
    for col in range(width):
        pivot = max(range(col, width), key=lambda row: abs(system[row][col]))
        system[col], system[pivot] = system[pivot], system[col]
        divisor = system[col][col]
        normalized = [value / divisor for value in system[col]]
        system[col] = normalized
        for i, row in enumerate(system):
            if i != col:
                factor = row[col]
                system[i] = [value - factor * coefficient for value, coefficient in zip(row, normalized, strict=True)]
    return tuple(zip(*(row[width:] for row in system), strict=True))


def train_hypernetwork(development: Manifest) -> TrainedHypernetwork:
    """Fit a readout on frozen random ReLU features of complete development specifications."""
    if development.split != "development":
        raise ValueError("hypernetwork fitting requires a development manifest")
    started = perf_counter_ns()
    validate_manifest(development)

    config = FitConfig()
    rng = Random(config.seed)
    hidden = tuple(
        tuple((2 * rng.random() - 1) * config.input_scale for _ in range(ENCODED_SIZE))
        + (2 * rng.random() - 1,)
        for _ in range(config.hidden_width)
    )
    encoded = tuple(encode(task.circuit) for task in development.tasks)
    targets = tuple(compile_weights(task.circuit) for task in development.tasks)
    features = tuple((*relu(affine(hidden, values)), 1.0) for values in encoded)
    readout = _fit_readout(features, targets, config.ridge)
    artifact = json.dumps({"format": ARTIFACT_FORMAT, "layers": [
        {"op": "affine", "rows": hidden}, {"op": "relu"}, {"op": "affine", "rows": readout},
    ]}, separators=(",", ":"), allow_nan=False).encode("ascii")
    programmer, _ = validate_programmer(artifact)

    target_count = len(targets) * len(targets[0])
    zero_mse = sum(weight**2 for target in targets for weight in target) / target_count
    fitted_mse = sum(
        (observed - expected)**2
        for values, target in zip(encoded, targets, strict=True)
        for observed, expected in zip(run(programmer, values), target, strict=True)
    ) / target_count
    digest = hashlib.sha256(artifact).hexdigest()
    report = TrainingReport(
        config, f"{development.seed:032x}", tuple(task.task_id for task in development.tasks),
        zero_mse, fitted_mse, perf_counter_ns() - started, len(artifact), MAX_ARTIFACT_BYTES, digest,
    )
    return TrainedHypernetwork(development, artifact, report)


def evaluate_hypernetwork(trained: TrainedHypernetwork, manifest: Manifest) -> HypernetworkReport:
    """Replay a frozen comparison on a validated evaluation split."""
    tasks = replay_manifest(trained.artifact, manifest, development=trained.development)
    correct = sum(task.result.correct_assignments for task in tasks)
    assignments = sum(task.result.total_assignments for task in tasks)
    return HypernetworkReport(
        baseline="trained_hypernetwork",
        split=manifest.split,
        seed=f"{manifest.seed:032x}",
        training=trained.training,
        tasks=tasks,
        exact_tasks=sum(task.result.exact_success for task in tasks),
        total_tasks=len(tasks),
        correct_assignments=correct,
        total_assignments=assignments,
        per_input_accuracy=correct / assignments,
        generation_failures=sum(not task.result.generation_success for task in tasks),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("fixtures/development.json"))
    parser.add_argument("--evaluation", type=Path, help="score a pinned evaluation manifest")
    parser.add_argument("--artifact", type=Path, help="write the frozen graph to a new file")
    args = parser.parse_args()
    try:
        development = load_manifest(args.development)
        trained = train_hypernetwork(development)
        if args.artifact is not None:
            with args.artifact.open("xb") as stream:
                stream.write(trained.artifact)
        if args.evaluation is None:
            manifest = calibration_manifest(development)
            manifest_source = "public_calibration"
        else:
            manifest = load_manifest(args.evaluation)
            manifest_source = "supplied_evaluation"
        report = evaluate_hypernetwork(trained, manifest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"version": 1, "manifest_source": manifest_source, **asdict(report)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
