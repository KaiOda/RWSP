"""Run or replay the strict sequence-rule pilot with a shared fresh holdout."""

import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from secrets import randbits

from .construction import ARTIFACT_INSTRUCTIONS, ConstructionConfig, is_unavailable
from .neural import dump_programmer
from .pilot import (
    ACTIONS_PER_ATTEMPT, ATTEMPTS_PER_MODEL, ENDPOINT, FLASH_LITE, GUARD_RATES, HOST, OPENAI_ENDPOINT,
    OPENAI_HOST, OPENAI_SOL, OUTPUT_TOKENS, SPEND_CAP, _Meter, _construct, _send, _write,
)
from .sequence import (
    BITS, EXAMPLE, GENERATION_WORK, INFERENCE_WORK, TIERS, WEIGHT_COUNT, WIDTHS,
    draw, evaluate_sequence, reference_programmer, zero_programmer,
)

PROTOCOL = "rwsp-sequence-rules-v1"
DEVELOPMENT_SEED = 2026112901
DEVELOPMENT_PER_TIER = 2
HOLDOUT_PER_TIER = 3
MODELS = (("openai", OPENAI_SOL), ("google-gemini", FLASH_LITE))
TASK_INSTRUCTIONS = f"""Build a reusable neural programmer B for Boolean sequence rules.
Derive B's weights analytically. Weight fitting, score sweeps, external tools and calls are outside the track.
Return one JSON object. Use "action":"test", a public "task_id", and "rationale" to test on one development
rule, or "action":"submit" and "rationale" to submit. Supply either literal "artifact" or numerical "program".
The rationale must explain the design and fit within 4096 characters. On the final action, submit.

Each test rule describes a Boolean function on exactly eight input bits x0 through x7. A counted clause
compares the number of contiguous occurrences of a length-two or length-three binary pattern against a
threshold. Occurrences overlap. For example 111 contains two occurrences of 11. An anchor checks either
the first bit or the last bit against a target bit. There are two counted clauses a and b and one anchor e.

B receives 25 scalar fields. The first and second six fields describe clauses a and b respectively in order
(pattern length, first pattern bit, second pattern bit, third pattern bit or zero for length two,
comparison, threshold). Comparison IDs are 0 = exactly, 1 = at least, 2 = at most. Thresholds are 1 to 3.
Fields 12, 13, and 14 (zero-based) are anchor side (0 = x0, 1 = x7), anchor target bit, and connective ID.
The connective IDs are 0 = a AND e (ignore b), 1 = a AND b AND e, 2 = (a OR b) AND e,
3 = (a XOR b) AND e, 4 = a if e is true, b otherwise. Fields 15 to 24 are zero.
The development truth tables are strings in lexicographic input-bit order from 00000000 to 11111111.

B emits exactly {WEIGHT_COUNT} finite scalar weights. C is a fixed fully connected MLP with widths
{' -> '.join(map(str, WIDTHS))}, ReLU after each hidden affine layer, and output threshold >= 0.5.
Emit all rows consecutively layer by layer in forward order. Each row holds one scalar per input to
that layer, then the bias. The first layer sees only the eight input bits. No task descriptor reaches C.
B has to emit all weights from the task description. The evaluator scores all 256 inputs for every rule.

""" + ARTIFACT_INSTRUCTIONS


def development_rules():
    return draw(DEVELOPMENT_SEED, per_tier=DEVELOPMENT_PER_TIER, include=(EXAMPLE,))


def rule_document(rule):
    return {"task_id": rule.task_id, "tier": rule.tier, "rule": asdict(rule), "encoded": rule.encoded(),
            "truth_table": "".join(map(str, rule.truth_table()))}


def _controls(reference, rules):
    zero = zero_programmer()
    checks = []
    for index, rule in enumerate(rules):
        next_rule = rules[(index + 1) % len(rules)]
        zero_result = evaluate_sequence(zero, rule)
        swap_result = evaluate_sequence(reference, rule, weight_rule=next_rule)
        checks.append({"task_id": rule.task_id, "reference_exact": evaluate_sequence(reference, rule).exact_success,
                       "zero_fails": zero_result.generation_success and not zero_result.exact_success,
                       "swap_fails": swap_result.generation_success and not swap_result.exact_success})
    passed = all(row["reference_exact"] and row["zero_fails"] and row["swap_fails"] for row in checks)
    return {"passed": passed, "tasks": checks}


def _summary(attempts, scores):
    result = {}
    for _, model in MODELS:
        scheduled = [row for row in attempts if row["model"] == model]
        observed = {row["attempt_id"]: row for row in scheduled if not is_unavailable(row["failure"])}
        rows = [row for row in scores if row["attempt_id"] in observed]
        result[model] = {
            "scheduled_attempts": len(scheduled), "available_attempts": len(observed),
            "valid_programmers": sum(row["sha256"] is not None for row in observed.values()),
            "exact_tasks": sum(row["result"]["exact_success"] for row in rows) if rows else None,
            "valid_generations": sum(row["result"]["generation_success"] for row in rows) if rows else None,
            "scored_tasks": len(rows),
            "correct_assignments": sum(row["result"]["correct_assignments"] for row in rows) if rows else None,
            "scored_assignments": len(rows) * len(BITS),
            "by_tier": {tier: {
                "exact_tasks": sum(row["result"]["exact_success"] for row in rows if row["tier"] == tier) if rows else None,
                "scored_tasks": sum(row["tier"] == tier for row in rows),
            } for tier in TIERS},
        }
    return result


def _score(output, rules, attempts):
    scores = []
    for attempt in attempts:
        label = attempt["attempt_id"]
        artifact = None
        if attempt["sha256"] is not None:
            artifact = (output / f"frozen-{label}.json").read_bytes()
            if sha256(artifact).hexdigest() != attempt["sha256"]:
                raise ValueError(f"frozen artifact changed: {label}")
        for rule in rules:
            scores.append({"attempt_id": label, "task_id": rule.task_id, "tier": rule.tier,
                           "result": asdict(evaluate_sequence(artifact, rule))})
    return scores


def run_pilot(output, send, notify=print):
    output.mkdir()
    _write(output / "protocol.json", {
        "protocol": PROTOCOL, "models": MODELS, "thinking_level": "high",
        "attempts_per_model": ATTEMPTS_PER_MODEL, "actions_per_attempt": ACTIONS_PER_ATTEMPT,
        "max_output_tokens": OUTPUT_TOKENS["construction"], "spend_cap_microusd": SPEND_CAP,
        "generation_work": GENERATION_WORK, "inference_work": INFERENCE_WORK,
        "specialist_widths": WIDTHS, "weights": WEIGHT_COUNT, "development_seed": DEVELOPMENT_SEED,
        "development_per_tier": DEVELOPMENT_PER_TIER, "holdout_per_tier": HOLDOUT_PER_TIER,
    })
    public = development_rules()
    tasks = {rule.task_id: rule for rule in public}
    development = {rule.task_id: rule_document(rule) for rule in public}
    _write(output / "development.json", {"tasks": development})
    reference = dump_programmer(reference_programmer())
    (output / "frozen-reference.json").write_bytes(reference)
    preflight = _controls(reference, public)
    _write(output / "preflight.json", preflight)
    if not preflight["passed"]:
        raise ValueError("development controls failed")

    meter = _Meter(send, output / "requests.jsonl", notify, GUARD_RATES, thinking_level="high")
    attempts = []
    for replicate in range(1, ATTEMPTS_PER_MODEL + 1):
        for provider, model in MODELS:
            config = ConstructionConfig(provider, model, ACTIONS_PER_ATTEMPT, GENERATION_WORK, INFERENCE_WORK)
            context = {"protocol": PROTOCOL, "instructions": TASK_INSTRUCTIONS, "config": asdict(config),
                       "development_tasks": development}
            label = f"{model}-{replicate}"
            result = _construct(meter, config, label, tasks,
                                public_context=json.dumps(context, sort_keys=True, allow_nan=False).encode(),
                                evaluate_task=evaluate_sequence)
            digest = None
            if result.artifact is not None:
                (output / f"frozen-{label}.json").write_bytes(result.artifact)
                digest = result.receipt.sha256
            attempts.append({"model": model, "attempt_id": label, "sha256": digest,
                             "failure": result.failure, "audit": result.audit_document()})
            notify(f"{label}: {result.failure or 'frozen'}")

    seed = randbits(128)
    holdout = draw(seed, per_tier=HOLDOUT_PER_TIER, exclude=public)
    _write(output / "holdout.json", {"protocol": PROTOCOL, "seed": f"{seed:032x}",
                                     "tasks": [rule_document(rule) for rule in holdout]})
    notify("All construction attempts closed. The shared holdout was drawn.")
    controls = _controls(reference, holdout)
    _write(output / "controls.json", controls)
    scores = _score(output, holdout, attempts)
    summary = _summary(attempts, scores)
    _write(output / "report.json", {"protocol": PROTOCOL, "attempts": attempts, "tasks": scores,
                                    "summary": summary, "controls_passed": controls["passed"]})
    _write(output / "spend.json", {"known_estimated_microusd": meter.known,
                                   "unknown_reserved_microusd": meter.unknown,
                                   "guarded_microusd": meter.guard, "cap_microusd": SPEND_CAP,
                                   "total_operations": meter.sequence})
    if not controls["passed"]:
        raise ValueError("holdout controls failed")
    return summary


def replay(output):
    holdout = json.loads((output / "holdout.json").read_text(encoding="utf-8"))
    rules = draw(int(holdout["seed"], 16), per_tier=HOLDOUT_PER_TIER, exclude=development_rules())
    if holdout != {"protocol": PROTOCOL, "seed": holdout["seed"],
                   "tasks": json.loads(json.dumps([rule_document(rule) for rule in rules]))}:
        raise ValueError("holdout does not match its seed")
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    allowed_labels = {f"{model}-{replicate}" for _, model in MODELS
                      for replicate in range(1, ATTEMPTS_PER_MODEL + 1)}
    if len(report["attempts"]) != len(allowed_labels) or {a["attempt_id"] for a in report["attempts"]} != allowed_labels:
        raise ValueError("unexpected attempt IDs")
    scores = _score(output, rules, report["attempts"])

    def no_timing(value):
        if isinstance(value, dict):
            return {key: no_timing(item) for key, item in value.items() if key != "elapsed_ns"}
        if isinstance(value, (tuple, list)):
            return [no_timing(item) for item in value]
        return value

    summary = _summary(report["attempts"], scores)
    if summary != report["summary"] or no_timing(scores) != no_timing(report["tasks"]):
        raise ValueError("replayed outcomes changed")
    controls = _controls((output / "frozen-reference.json").read_bytes(), rules)
    if not controls["passed"] or controls != json.loads((output / "controls.json").read_text(encoding="utf-8")):
        raise ValueError("replayed controls changed")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "replay"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        summary = replay(args.output)
    else:
        for name in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
            if not os.environ.get(name):
                parser.error(f"{name} is required")

        def send(request):
            if request["model"] == OPENAI_SOL:
                return _send(request, OPENAI_HOST, OPENAI_ENDPOINT,
                             {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
            return _send(request, HOST, ENDPOINT, {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})

        summary = run_pilot(args.output, send, lambda message: print(message, flush=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
