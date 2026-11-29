"""Pin and replay Boolean circuit rounds."""

import argparse
import hashlib
import json
import random
import secrets
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import cycle, islice, product
from pathlib import Path

from .circuit import GATE_NAMES, MAX_GATES, MAX_INPUTS, Circuit, Gate, oracle
from .evaluator import TaskResult, evaluate
from .fixtures import PUBLIC_CIRCUIT, human_engineered_programmer
from .neural import FrozenProgrammer

DIFFICULTIES = ((3, 3), (5, 4), (MAX_GATES, 5))
ASSIGNMENTS = tuple(product((0, 1), repeat=MAX_INPUTS))
BINARY_GATES = tuple(gate for gate in GATE_NAMES if gate != "NOT")
DEVELOPMENT_SEED = 0
GRAMMAR = {
    "gates": {name: 1 if name == "NOT" else 2 for name in GATE_NAMES},
    "min_inputs": 1,
    "max_inputs": MAX_INPUTS,
    "max_gates": MAX_GATES,
    "wires": "Inputs start at zero, followed by one wire per gate in topological order.",
    "operands": "Every operand refers to an earlier wire.",
    "output": "One input or gate wire.",
}
GENERATION = {
    "input_count": MAX_INPUTS,
    "size_depth_pairs": [list(tier) for tier in DIFFICULTIES],
    "candidate": "Sample gates along a spine, with one input-only branch at selected layers.",
    "difficulty": "Size is the gate count. Depth is the longest input-to-output gate path.",
    "development": "Start with the public conjunction and fill to three tasks per tier.",
    "draw": "Use an independent 128-bit seed and Python Random.random for each evaluation round.",
}
SPLIT_RULES = {
    "domain": "All input assignments in lexicographic order, using 0 before 1.",
    "held_out": "Reject full truth tables found in development or already drawn for evaluation.",
    "matched_difficulty": "Match the development count at each size and depth.",
}


@dataclass(frozen=True)
class ManifestTask:
    circuit: Circuit

    @property
    def task_id(self) -> str:
        canonical = json.dumps(asdict(self.circuit), sort_keys=True, separators=(",", ":"))
        return "circuit-" + hashlib.sha256(canonical.encode("ascii")).hexdigest()

    @property
    def size(self) -> int:
        return len(self.circuit.gates)

    @property
    def depth(self) -> int:
        depth = [0] * self.circuit.input_count
        for gate in self.circuit.gates:
            right_depth = 0 if gate.right is None else depth[gate.right]
            depth.append(1 + max(depth[gate.left], right_depth))
        return depth[self.circuit.output]

    @property
    def difficulty(self) -> str:
        return f"size-{self.size}-depth-{self.depth}"

    @property
    def truth_table(self) -> tuple[int, ...]:
        return tuple(oracle(self.circuit, assignment) for assignment in ASSIGNMENTS)


@dataclass(frozen=True)
class Manifest:
    split: str
    seed: int
    tasks: tuple[ManifestTask, ...]


@dataclass(frozen=True)
class TaskReplay:
    task_id: str
    difficulty: str
    result: TaskResult


def _pick(rng, choices):
    return choices[int(rng.random() * len(choices))]


def _candidate(rng: random.Random, size: int, depth: int) -> ManifestTask:
    gates = []
    inputs = range(MAX_INPUTS)

    def append_gate(operation, left, right=None):
        gates.append(Gate(operation, left, right))
        return MAX_INPUTS + len(gates) - 1

    def input_gate():
        operation = _pick(rng, GATE_NAMES)
        left = _pick(rng, inputs)
        right = None if operation == "NOT" else _pick(rng, [wire for wire in inputs if wire != left])
        return append_gate(operation, left, right)

    layers = list(range(2, depth + 1))
    branches = set()
    for _ in range(size - depth):
        layer = _pick(rng, layers)
        layers.remove(layer)
        branches.add(layer)

    spine = input_gate()
    for layer in range(2, depth + 1):
        if layer in branches:
            right = input_gate()
            operation = _pick(rng, BINARY_GATES)
        else:
            operation = _pick(rng, GATE_NAMES)
            right = None if operation == "NOT" else _pick(rng, inputs)
        spine = append_gate(operation, spine, right)
    return ManifestTask(Circuit(MAX_INPUTS, tuple(gates), spine))


def _draw(seed: int, counts: dict, excluded: tuple[ManifestTask, ...]) -> tuple[ManifestTask, ...]:
    rng = random.Random(seed)
    seen = {task.truth_table for task in excluded}
    tasks = []
    for (size, depth), count in sorted(counts.items()):
        for _ in range(count):
            for _ in range(10_000):
                task = _candidate(rng, size, depth)
                behavior = task.truth_table
                if behavior not in seen:
                    seen.add(behavior)
                    tasks.append(task)
                    break
            else:
                raise ValueError(f"could not draw a distinct task at size {size}, depth {depth}")
    return tuple(tasks)


def sample_circuits(seed: int, count: int) -> Iterator[ManifestTask]:
    """Sample from the public circuit generator, cycling through the difficulty tiers."""
    _validate_seed(seed)
    rng = random.Random(seed)
    for size, depth in islice(cycle(DIFFICULTIES), count):
        yield _candidate(rng, size, depth)


def generate_development_manifest() -> Manifest:
    public = (ManifestTask(PUBLIC_CIRCUIT),)
    counts = {tier: 3 for tier in DIFFICULTIES}
    counts[(public[0].size, public[0].depth)] -= 1
    tasks = public + _draw(DEVELOPMENT_SEED, counts, public)
    return Manifest("development", DEVELOPMENT_SEED, tasks)


def draw_evaluation_manifest(development: Manifest, *, seed: int | None = None) -> Manifest:
    validate_manifest(development)
    if development.split != "development":
        raise ValueError("evaluation draws require a development manifest")
    if seed is None:
        seed = secrets.randbits(128)
    _validate_seed(seed)
    if seed == development.seed:
        raise ValueError("evaluation draws require a different seed from development")
    return Manifest("evaluation", seed, _draw(seed, _difficulty_counts(development), development.tasks))


def _document(manifest: Manifest) -> dict:
    return {
        "version": 1,
        "split": manifest.split,
        "seed": f"{manifest.seed:032x}",
        "grammar": GRAMMAR,
        "generation": GENERATION,
        "split_rules": SPLIT_RULES,
        "tasks": [
            {
                "task_id": task.task_id,
                "size": task.size,
                "depth": task.depth,
                "difficulty": task.difficulty,
                "circuit": asdict(task.circuit),
                "truth_table": list(task.truth_table),
            }
            for task in manifest.tasks
        ],
    }


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("manifest seed must be a 128-bit unsigned integer")


def validate_manifest(manifest: Manifest) -> None:
    """Check the domain, difficulty tiers, seed, and distinct task behaviors."""
    if manifest.split not in ("development", "evaluation"):
        raise ValueError("invalid manifest split")
    _validate_seed(manifest.seed)
    if not manifest.tasks or any(
        task.circuit.input_count != MAX_INPUTS or (task.size, task.depth) not in DIFFICULTIES
        for task in manifest.tasks
    ):
        raise ValueError("manifest tasks must use the public domain and difficulty tiers")
    if len({task.truth_table for task in manifest.tasks}) != len(manifest.tasks):
        raise ValueError("manifest contains duplicate truth tables")


def _difficulty_counts(manifest: Manifest) -> Counter:
    return Counter((task.size, task.depth) for task in manifest.tasks)


def validate_split(development: Manifest, evaluation: Manifest) -> None:
    validate_manifest(development)
    validate_manifest(evaluation)
    if (development.split, evaluation.split) != ("development", "evaluation"):
        raise ValueError("split validation requires development and evaluation manifests")
    if evaluation.seed == development.seed:
        raise ValueError("evaluation draws require a different seed from development")
    if _difficulty_counts(development) != _difficulty_counts(evaluation):
        raise ValueError("evaluation difficulty counts do not match development")
    public_tables = {task.truth_table for task in development.tasks}
    if any(task.truth_table in public_tables for task in evaluation.tasks):
        raise ValueError("evaluation circuit matches a development truth table")


def load_manifest(path: str | Path) -> Manifest:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        tasks = []
        for row in document["tasks"]:
            spec = row["circuit"]
            circuit = Circuit(
                spec["input_count"], tuple(Gate(**gate) for gate in spec["gates"]), spec["output"],
            )
            tasks.append(ManifestTask(circuit))
        manifest = Manifest(document["split"], int(document["seed"], 16), tuple(tasks))
    except (KeyError, TypeError) as error:
        raise ValueError("invalid manifest structure") from error
    validate_manifest(manifest)
    if json.dumps(_document(manifest), sort_keys=True) != json.dumps(document, sort_keys=True):
        raise ValueError("manifest metadata does not match the pinned circuits or protocol")
    return manifest


def save_manifest(manifest: Manifest, path: str | Path) -> None:
    validate_manifest(manifest)
    contents = json.dumps(_document(manifest), indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(contents)


def replay_manifest(
    programmer: FrozenProgrammer | bytes, manifest: Manifest, *, development: Manifest | None = None,
) -> tuple[TaskReplay, ...]:
    if development is None:
        validate_manifest(manifest)
    else:
        validate_split(development, manifest)
    return tuple(
        TaskReplay(task.task_id, task.difficulty, evaluate(programmer, task.circuit))
        for task in manifest.tasks
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate-development", help="write the public suite")
    generate.add_argument("output", type=Path)
    draw = commands.add_parser("draw-evaluation", help="pin a private round at an operator-owned path")
    draw.add_argument("development", type=Path)
    draw.add_argument("output", type=Path)
    draw.add_argument("--seed", type=lambda value: int(value, 16), help="hex seed from a released round")
    replay = commands.add_parser("replay", help="score a pinned suite with the human-engineered programmer")
    replay.add_argument("manifest", type=Path)
    replay.add_argument("--development", type=Path, help="validate an evaluation split against this suite")
    args = parser.parse_args()

    try:
        if args.command == "generate-development":
            save_manifest(generate_development_manifest(), args.output)
            return 0
        if args.command == "draw-evaluation":
            development = load_manifest(args.development)
            save_manifest(draw_evaluation_manifest(development, seed=args.seed), args.output)
            return 0
        development = None if args.development is None else load_manifest(args.development)
        manifest = load_manifest(args.manifest)
        results = replay_manifest(human_engineered_programmer(), manifest, development=development)
        print(json.dumps([asdict(task) for task in results]))
        return int(any(not task.result.exact_success for task in results))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
