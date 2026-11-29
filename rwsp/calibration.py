"""Calibrate the public pilot with reference controls."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns

from .circuit import ENCODED_SIZE, GATE_NAMES, MAX_WIRES, Circuit, encode
from .evaluator import DEFAULT_GENERATION_LIMIT, StageMeasurement, TaskResult, evaluate, score_specialist
from .fixtures import GATE_TEMPLATES, PUBLIC_CIRCUIT, human_engineered_programmer
from .manifest import (
    Manifest, ManifestTask, TaskReplay, draw_evaluation_manifest, load_manifest, validate_split,
)
from .neural import (
    ARTIFACT_FORMAT, MAX_ARTIFACT_BYTES, Affine, FrozenProgrammer, ReLU, SparseAffine, Vector,
)
from .specialist import SPECIALIST_WEIGHT_COUNT

CALIBRATION_SEED = 0x525753502D43414C4942524154494F4E  # RWSP-CALIBRATION
COMPILER_WORK = ENCODED_SIZE + SPECIALIST_WEIGHT_COUNT
LOOKUP_WORK = ENCODED_SIZE + SPECIALIST_WEIGHT_COUNT
LOOKUP_ARTIFACT_LIMIT = MAX_ARTIFACT_BYTES
_SELECTORS = tuple(
    tuple(int(wire == source) for wire in range(MAX_WIRES)) for source in range(MAX_WIRES)
)
_TEMPLATES = ((0,) * len(GATE_TEMPLATES["AND"]), *(GATE_TEMPLATES[name] for name in GATE_NAMES))


@dataclass(frozen=True)
class SetupMeasurement:
    elapsed_ns: int
    artifact_bytes: int
    artifact_byte_limit: int
    sha256: str


@dataclass(frozen=True)
class ControlRun:
    tasks: tuple[TaskReplay, ...]
    setup: SetupMeasurement | None = None


@dataclass(frozen=True)
class ControlReport:
    split: str
    seed: str
    controls: dict[str, ControlRun]


def calibration_manifest(development: Manifest) -> Manifest:
    """Draw the public, behavior-distinct calibration suite at matched difficulty."""
    return draw_evaluation_manifest(development, seed=CALIBRATION_SEED)


def compile_weights(circuit: Circuit) -> Vector:
    """Compile a circuit to canonical specialist weights using host code."""
    encoded = encode(circuit)
    values = []
    for index in range(0, ENCODED_SIZE - 1, 3):
        operation, left, right = encoded[index:index + 3]
        values.extend(_SELECTORS[left])
        values.extend(_SELECTORS[right])
        values.extend(_TEMPLATES[operation])
    values.extend(_SELECTORS[encoded[-1]])
    return tuple(values)


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii")


def _measurement(data: bytes | bytearray, limit: int, started: int) -> SetupMeasurement:
    return SetupMeasurement(perf_counter_ns() - started, len(data), limit, hashlib.sha256(data).hexdigest())


def _freeze(build: Callable[[], FrozenProgrammer]) -> tuple[bytes, SetupMeasurement]:
    started = perf_counter_ns()
    layers = []
    for layer in build().layers:
        match layer:
            case Affine(rows):
                layers.append({"op": "affine", "rows": rows})
            case SparseAffine(rows):
                layers.append({"op": "sparse_affine", "rows": rows})
            case ReLU():
                layers.append({"op": "relu"})
    data = _json_bytes({"format": ARTIFACT_FORMAT, "layers": layers})
    return data, _measurement(data, MAX_ARTIFACT_BYTES, started)


def _lookup(development: Manifest) -> tuple[dict[tuple[int, ...], Vector], SetupMeasurement]:
    started = perf_counter_ns()
    table = {}
    data = bytearray(b"[")
    for task in development.tasks:
        key = encode(task.circuit)
        weights = compile_weights(task.circuit)
        row = _json_bytes((key, weights))
        if len(data) + bool(table) + len(row) + 1 > LOOKUP_ARTIFACT_LIMIT:
            raise ValueError("development lookup exceeds its precomputed artifact byte limit")
        if table:
            data.extend(b",")
        data.extend(row)
        table[key] = weights
    data.extend(b"]")
    return table, _measurement(data, LOOKUP_ARTIFACT_LIMIT, started)


def _external_result(
    circuit: Circuit,
    work: int,
    generate: Callable[[], Vector | None],
) -> TaskResult:
    # Trusted comparators can supply weights directly. Submitted B runs through evaluate().
    if work > DEFAULT_GENERATION_LIMIT:
        return TaskResult(
            False, 0, 1 << circuit.input_count, None, (), failure="generation_budget",
            generation=StageMeasurement(0, DEFAULT_GENERATION_LIMIT, 0),
        )
    started = perf_counter_ns()
    values = generate()
    used = ENCODED_SIZE if values is None else work
    generation = StageMeasurement(used, DEFAULT_GENERATION_LIMIT, perf_counter_ns() - started)
    if values is None:
        return TaskResult(
            False, 0, 1 << circuit.input_count, None, (), failure="lookup_miss", generation=generation,
        )
    return replace(score_specialist(values, circuit), generation=generation)


def evaluate_controls(development: Manifest, manifest: Manifest) -> ControlReport:
    """Run trusted reference controls on the given manifest in its pinned order."""
    if development.split != "development":
        raise ValueError("controls require a development manifest for precomputation")
    if len(development.tasks) < 2:
        raise ValueError("swapped weights require at least two tasks per suite")
    if manifest != development:
        validate_split(development, manifest)
    elif len({task.truth_table for task in development.tasks}) != len(development.tasks):
        raise ValueError("controls require behavior-distinct development tasks")
    human, human_setup = _freeze(human_engineered_programmer)
    zero, zero_setup = _freeze(lambda: FrozenProgrammer((SparseAffine(((0,),) * SPECIALIST_WEIGHT_COUNT),)))
    lookup, lookup_setup = _lookup(development)

    def replay(run: Callable[[Circuit], TaskResult]) -> tuple[TaskReplay, ...]:
        return tuple(TaskReplay(task.task_id, task.difficulty, run(task.circuit)) for task in manifest.tasks)

    compiled = []

    def compile_task(circuit: Circuit) -> TaskResult:
        def generate() -> Vector:
            values = compile_weights(circuit)
            compiled.append(values)
            return values

        return _external_result(circuit, COMPILER_WORK, generate)

    compiler = replay(compile_task)
    swapped = tuple(
        TaskReplay(
            task.task_id, task.difficulty,
            _external_result(task.circuit, SPECIALIST_WEIGHT_COUNT, lambda: values),
        )
        for task, values in zip(manifest.tasks, compiled[1:] + compiled[:1], strict=True)
    )
    return ControlReport(manifest.split, f"{manifest.seed:032x}", {
        "human_engineered": ControlRun(replay(lambda circuit: evaluate(human, circuit)), human_setup),
        "conventional_compiler": ControlRun(compiler),
        "precomputed_lookup": ControlRun(replay(lambda circuit: _external_result(
            circuit, LOOKUP_WORK, lambda: lookup.get(encode(circuit)),
        )), lookup_setup),
        "constant_zero": ControlRun(replay(lambda circuit: evaluate(zero, circuit)), zero_setup),
        "swapped_weights": ControlRun(swapped),
    })


def controls_pass(report: ControlReport, *, lookup_hit: bool) -> bool:
    controls = report.controls
    positive = (controls["human_engineered"], controls["conventional_compiler"])
    if not all(task.result.exact_success for run in positive for task in run.tasks):
        return False
    if not all(
        task.result.exact_success if lookup_hit else task.result.failure == "lookup_miss"
        for task in controls["precomputed_lookup"].tasks
    ):
        return False
    if not all(
        task.result.generation_success and task.result.first_mismatch is not None
        for task in controls["swapped_weights"].tasks
    ):
        return False
    if not lookup_hit:
        return True
    rare_id = ManifestTask(PUBLIC_CIRCUIT).task_id
    return any(
        task.task_id == rare_id and task.result.generation_success
        and task.result.correct_assignments == 15 and task.result.total_assignments == 16
        and task.result.first_mismatch == (1, 1, 1, 1)
        for task in controls["constant_zero"].tasks
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path, nargs="?", default=Path("fixtures/development.json"))
    args = parser.parse_args()
    try:
        development = load_manifest(args.development)
        public = evaluate_controls(development, development)
        unseen = evaluate_controls(development, calibration_manifest(development))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    passed = controls_pass(public, lookup_hit=True) and controls_pass(unseen, lookup_hit=False)
    print(json.dumps({
        "version": 1, "passed": passed, "development": asdict(public), "calibration": asdict(unseen),
    }))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
