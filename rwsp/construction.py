"""Run a strict construction attempt and retain its public audit evidence."""

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from time import perf_counter_ns

from .circuit import (
    ENCODED_SIZE, GATE_NAMES, MAX_GATES, MAX_INPUTS, MAX_WIRES, Circuit, encode, oracle,
)
from .evaluator import DEFAULT_GENERATION_LIMIT, DEFAULT_INFERENCE_LIMIT, TaskResult, evaluate
from .fixtures import PUBLIC_CIRCUIT, human_engineered_programmer
from .manifest import draw_evaluation_manifest, load_manifest
from .neural import (
    ARTIFACT_FORMAT, MAX_ARTIFACT_BYTES, MAX_GRAPH_WORK, MAX_LAYER_WIDTH, MAX_LAYERS,
    InvalidProgrammer, is_finite_number, load_programmer, programmer_document,
)
from .row_program import MAX_COMPILE_STEPS, MAX_EXPRESSION_DEPTH, compile_rows
from .specialist import SPECIALIST_WEIGHT_COUNT

PROTOCOL = "rwsp-strict-construction-v1"
MAX_RATIONALE_LENGTH = 4096
ARTIFACT_INSTRUCTIONS = f"""The artifact has "format": "{ARTIFACT_FORMAT}" and "layers": a list of objects
in execution order. Approved layers are {{"op":"relu"}}, {{"op":"affine",
"rows":[[w0,...,bias],...]}}, and {{"op":"sparse_affine",
"rows":[[bias,column,weight,...],...]}}. Sparse columns are zero-based and
strictly increasing. Each row has one output. Limits are {MAX_ARTIFACT_BYTES}
artifact bytes, {MAX_LAYERS} layers, {MAX_LAYER_WIDTH} outputs per layer, and
{MAX_GRAPH_WORK} scalar work units. One unit covers a weight term including
bias, ReLU activation, or the specialist's readout threshold. The configured
construction action, generation, and inference limits are in config.

A numerical row program has the same format and layer fields as an artifact.
In any affine rows list, replace consecutive rows with
{{"repeat": N, "rows": [row or group, ...]}}. The compiler emits the group's rows
for each iteration, in order, starting with index 0. Groups can nest four deep
and bind "i0", "i1", "i2", and "i3" in outer-to-inner order. N is a literal
integer from 1 to {MAX_LAYER_WIDTH}. Each row term is a finite number, a bound
index string, or ["+", left, right], ["-", left, right], or ["*", left, right].
For example, {{"repeat":3,"rows":[[0,["+",5,"i0"],1]]}} expands to the sparse
rows [[0,5,1],[0,6,1],[0,7,1]]. Computing rows has no task input and runs before
testing or freezing. Source and compiled artifact are audited. Limits are
{MAX_ARTIFACT_BYTES} source bytes, {MAX_EXPRESSION_DEPTH} expression depth, and
{MAX_COMPILE_STEPS} compilation steps (one per row, group visit, or term).
"""
INSTRUCTIONS = f"""Build a reusable neural programmer B for Boolean circuits.
Analytically calculate B's weights from a circuit-independent design. Inspect
public development feedback to revise the design. Fitting weights to examples or
performance is prohibited, including choosing weight values with a score sweep.
Describe how you derived the weights and any design changes in your rationale.

Return one JSON object per action. Use "action": "test", "task_id": an ID in
development_tasks, and "rationale": your design explanation to test on one public
task. Use "action": "submit" and "rationale": your final design explanation to
freeze and end construction. Supply either "artifact" with literal B weights or
"program" with a numerical row program. The rationale has a
{MAX_RATIONALE_LENGTH}-character limit.

Circuits have 1–{MAX_INPUTS} Boolean inputs and up to {MAX_GATES} ordered gates.
Inputs are numbered from zero. Each gate creates the next wire and takes one
earlier wire for NOT or two for a binary gate. The circuit output is one wire.
B receives {ENCODED_SIZE} scalar fields. Each gate slot encodes gate ID, left
wire, right wire. Gate IDs 1–{len(GATE_NAMES)} correspond to {", ".join(GATE_NAMES)}.
NOT has right wire 0, padding slots are (0, 0, 0), gate wires start at
{MAX_INPUTS}, and the last field selects the encoded output wire.

B emits {SPECIALIST_WEIGHT_COUNT} finite weights in row-major order. For each
of {MAX_GATES} specialist gate slots, emit 2×{MAX_WIRES} routing weights, 2×3
hidden affine weights with bias last, and 2 output combination weights. The
specialist starts with the input bits and pads to {MAX_WIRES} signals with zeros.
Each slot routes two dot products of the current signals, applies the hidden
affine rows and ReLU, and stores the combination dot product in that gate wire.
Finally emit {MAX_WIRES} readout weights for a dot product against the final
signals, thresholded at 0.5 inclusive.

""" + ARTIFACT_INSTRUCTIONS


@dataclass(frozen=True, slots=True)
class ConstructionConfig:
    provider: str
    model: str
    max_actions: int
    generation_limit: int = DEFAULT_GENERATION_LIMIT
    inference_limit: int = DEFAULT_INFERENCE_LIMIT

    def __post_init__(self):
        if any(type(value) is not str or not value.strip() for value in (self.provider, self.model)):
            raise ValueError("provider and model must be nonempty strings")
        if type(self.max_actions) is not int or self.max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if any(type(limit) is not int or limit < 0 for limit in (
            self.generation_limit, self.inference_limit,
        )):
            raise ValueError("work limits must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    api_spend_usd: float | None = None

    def __post_init__(self):
        for count in (self.input_tokens, self.output_tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("token counts must be nonnegative integers")
        spend = self.api_spend_usd
        if spend is not None and (not is_finite_number(spend) or spend < 0):
            raise ValueError("API spend must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class ConstructorTurn:
    action: object
    usage: Usage = Usage()
    failure: str | None = None


def is_unavailable(failure: str | None) -> bool:
    """Identify harness or provider failures that leave a scheduled outcome unobserved."""
    return failure is not None and (
        failure.startswith("provider_")
        or failure in ("budget_preflight", "adapter_error", "invalid_adapter_response")
    )


@dataclass(frozen=True, slots=True)
class ArtifactReceipt:
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ConstructionEvent:
    action: str | None
    rationale: str | None = None
    task_id: str | None = None
    usage: Usage = Usage()
    candidate: bytes | None = None
    receipt: ArtifactReceipt | None = None
    feedback: TaskResult | None = None
    failure: str | None = None
    source: bytes | None = None

    def _document(self) -> dict:
        document = asdict(self)
        del document["candidate"]
        del document["source"]
        return json.loads(_json_bytes(document))


@dataclass(frozen=True, slots=True)
class ConstructionResult:
    config: ConstructionConfig
    public_context: bytes
    events: tuple[ConstructionEvent, ...]
    elapsed_ns: int
    usage: Usage
    artifact: bytes | None = None
    receipt: ArtifactReceipt | None = None
    failure: str | None = None

    def audit_document(self) -> dict:
        """Return JSON-compatible audit evidence, including every retained candidate."""
        events = []
        for event in self.events:
            row = event._document()
            row["candidate"] = None if event.candidate is None else json.loads(event.candidate)
            if event.source is not None:
                row["source"] = json.loads(event.source)
            events.append(row)
        return {
            "public_context": json.loads(self.public_context),
            "events": events,
            "elapsed_ns": self.elapsed_ns,
            "usage": asdict(self.usage),
            "receipt": None if self.receipt is None else asdict(self.receipt),
            "failure": self.failure,
        }


def _json_bytes(data: object) -> bytes:
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _handle_action(turn: ConstructorTurn, tasks, config: ConstructionConfig, evaluate_task) -> ConstructionEvent:
    action = turn.action
    if type(action) is not dict:
        return ConstructionEvent(None, usage=turn.usage, failure="invalid_action")
    name = action.get("action")
    rationale = action.get("rationale")
    task_id = action.get("task_id")
    artifact_field = "program" if "program" in action else "artifact"
    fields = {"action", "rationale", artifact_field}
    if name == "test":
        fields.add("task_id")
    event = ConstructionEvent(
        name if type(name) is str and len(name) <= 32 else None,
        rationale if type(rationale) is str and 0 < len(rationale) <= MAX_RATIONALE_LENGTH else None,
        task_id if type(task_id) is str and len(task_id) <= 256 else None,
        turn.usage,
    )
    if (
        event.action not in ("test", "submit") or action.keys() != fields
        or event.rationale is None or not event.rationale.strip()
        or (event.action == "test" and event.task_id is None)
    ):
        return replace(event, failure="invalid_action")
    if event.action == "test" and event.task_id not in tasks:
        return replace(event, failure="unknown_task")
    invalid = "invalid_program" if artifact_field == "program" else "invalid_artifact"
    try:
        source = action[artifact_field]
        if type(source) is not dict:
            raise ValueError("candidate must be a JSON object")
        candidate = _json_bytes(source)
        if len(candidate) > MAX_ARTIFACT_BYTES:
            raise ValueError("candidate exceeds the byte limit")
        if artifact_field == "program":
            event = replace(event, source=candidate)
            candidate = _json_bytes(compile_rows(source))
            load_programmer(candidate)
    except (TypeError, ValueError, RecursionError):
        return replace(event, failure=invalid)
    receipt = ArtifactReceipt(hashlib.sha256(candidate).hexdigest(), len(candidate))
    event = replace(event, candidate=candidate, receipt=receipt)
    if event.action == "test":
        feedback = evaluate_task(
            candidate, tasks[event.task_id], generation_limit=config.generation_limit,
            inference_limit=config.inference_limit,
        )
        return replace(event, feedback=feedback)
    if artifact_field == "artifact":
        try:
            load_programmer(candidate)
        except InvalidProgrammer:
            return replace(event, failure="invalid_artifact")
    return event


def construction_context(tasks: Mapping[str, Circuit], config: ConstructionConfig) -> bytes:
    """Serialize the exact public context recorded and supplied to the constructor."""
    return _json_bytes({
        "protocol": PROTOCOL,
        "instructions": INSTRUCTIONS,
        "config": asdict(config),
        "development_tasks": {
            task_id: {
                "circuit": asdict(circuit),
                "encoded": encode(circuit),
                "truth_table": [
                    oracle(circuit, assignment)
                    for assignment in product((0, 1), repeat=circuit.input_count)
                ],
            }
            for task_id, circuit in tasks.items()
        },
    })


def run_construction(
    adapter: Callable[[dict], ConstructorTurn],
    development_tasks: Mapping[str, object],
    *,
    config: ConstructionConfig,
    public_context: bytes | None = None,
    evaluate_task=evaluate,
) -> ConstructionResult:
    """Give a trusted adapter only public JSON data and accept declarative actions."""
    tasks = dict(development_tasks)
    if not tasks or any(
        type(task_id) is not str or not 0 < len(task_id) <= 256
        or (public_context is None and type(task) is not Circuit)
        for task_id, task in tasks.items()
    ):
        raise ValueError("provide public development circuits with nonempty task IDs")
    if public_context is None:
        public_context = construction_context(tasks, config)
    events = []
    submission = None
    failure = "action_budget"
    started = perf_counter_ns()
    for _ in range(config.max_actions):
        context = json.loads(public_context)
        context["history"] = [event._document() for event in events]
        try:
            turn = adapter(context)
            if type(turn) is not ConstructorTurn or type(turn.usage) is not Usage or (
                turn.failure is not None and (type(turn.failure) is not str or not turn.failure.strip())
            ):
                raise TypeError("expected ConstructorTurn with Usage")
        except Exception:
            failure = "adapter_error"
            events.append(ConstructionEvent(None, failure=failure))
            break
        if turn.failure is not None:
            failure = turn.failure
            events.append(ConstructionEvent(None, usage=turn.usage, failure=failure))
            break
        event = _handle_action(turn, tasks, config, evaluate_task)
        events.append(event)
        if event.action == "submit" and event.failure != "invalid_action":
            failure = event.failure
            if failure is None:
                submission = event
            break
    elapsed_ns = perf_counter_ns() - started
    totals = {}
    for field in Usage.__dataclass_fields__:
        values = [getattr(event.usage, field) for event in events]
        totals[field] = None if None in values else sum(values)
    return ConstructionResult(
        config, public_context, tuple(events), elapsed_ns, Usage(**totals),
        None if submission is None else submission.candidate,
        None if submission is None else submission.receipt,
        failure,
    )


def offline_constructor(context: dict) -> ConstructorTurn:
    """Exercise an analytical revision using the public conjunction."""
    target = list(encode(PUBLIC_CIRCUIT))
    task_id = next(
        task_id for task_id, task in context["development_tasks"].items()
        if task["encoded"] == target
    )
    history = context["history"]
    if not history:
        rows = [[0] for _ in range(SPECIALIST_WEIGHT_COUNT)]
        rows[-MAX_WIRES] = [1]
        return ConstructorTurn({
            "action": "test",
            "task_id": task_id,
            "rationale": "Use the first input wire as the readout and omit all gate computation.",
            "artifact": {"format": ARTIFACT_FORMAT, "layers": [{"op": "sparse_affine", "rows": rows}]},
        })
    if len(history) == 1:
        first = history[0]["feedback"]
        mismatch = first["first_mismatch"]
        rationale = (
            f"The fixed readout disagreed at {mismatch}. Replace it with a decoded output-wire "
            "selector and use integer ReLU hinges to select gate templates and operand routing. "
            "Compute the weights from the gate and selector formulas."
        )
    else:
        rationale = "Freeze the gate-template design checked on the public conjunction."
    action = "test" if len(history) == 1 else "submit"
    data = {"action": action, "rationale": rationale, "artifact": programmer_document(human_engineered_programmer())}
    if action == "test":
        data["task_id"] = task_id
    return ConstructorTurn(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, help="save the frozen artifact to a new path")
    parser.add_argument("--audit", type=Path, help="save the construction audit to a new path")
    args = parser.parse_args()
    development = load_manifest(Path("fixtures/development.json"))
    if development.split != "development":
        parser.error("the fixture must contain only development tasks")
    result = run_construction(
        offline_constructor, {task.task_id: task.circuit for task in development.tasks},
        config=ConstructionConfig("local", "offline-fixture", 3),
    )
    if args.audit is not None:
        with args.audit.open("x", encoding="utf-8") as stream:
            json.dump(result.audit_document(), stream, separators=(",", ":"))
            stream.write("\n")
    if result.artifact is not None and args.artifact is not None:
        with args.artifact.open("xb") as stream:
            stream.write(result.artifact)
    held_out = draw_evaluation_manifest(development, seed=1).tasks[0]
    scored = evaluate(result.artifact, held_out.circuit)
    print(json.dumps({
        "construction_failure": result.failure,
        "receipt": None if result.receipt is None else asdict(result.receipt),
        "actions": [event.action for event in result.events],
        "evaluation_task_id": held_out.task_id,
        "evaluation": asdict(scored),
    }))
    return int(result.failure is not None or not scored.exact_success)


if __name__ == "__main__":
    raise SystemExit(main())
