"""Run the pinned strict frontier pilot on a fresh or released task manifest."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
from math import ceil
from pathlib import Path

from .baselines import BaselineTurn, run_comparison
from .calibration import (
    LOOKUP_ARTIFACT_LIMIT, LOOKUP_SAMPLE_LIMIT, LOOKUP_SAMPLE_SEED, calibration_manifest,
    controls_pass, evaluate_controls, precompute_lookup,
)
from .construction import ConstructionConfig, ConstructorTurn, Usage, run_construction
from .hypernetwork import evaluate_hypernetwork, train_hypernetwork
from .manifest import draw_evaluation_manifest, load_manifest, save_manifest, validate_split
from .neural import unique_fields
from .rounds import run_round

MODELS = ("gemini-4-carbon", "gemini-4-argon")
HYDROGEN = "gemini-4-hydrogen"
FLASH_LITE = "gemini-3.5-flash-lite"
OPENAI_SOL = "gpt-6.2-sol"
SINGLE_MODEL_RATES = {HYDROGEN: (1.5, 7.5), FLASH_LITE: (0.30, 2.50), OPENAI_SOL: (2, 10)}
ATTEMPTS_PER_MODEL = 2
ACTIONS_PER_ATTEMPT = 2
OUTPUT_TOKENS = {"construction": 8192, "direct_a_to_c": 1800, "direct_a_solver": 900}
HOST = "generativelanguage.googleapis.com"
ENDPOINT = "/v1/interactions"
OPENAI_HOST = "api.openai.com"
OPENAI_ENDPOINT = "/v1/responses"
OPENAI_SHORT_CONTEXT_LIMIT = 272_000
TIMEOUT_SECONDS = 240
SPEND_CAP = 2_000_000  # USD millionths
GUARD_RATES = (4, 20)  # USD per million tokens
INPUT_MARGIN_TOKENS = 1024

ACTION_PROMPT = (
    "Return exactly one complete JSON action described in instructions. Use compact JSON, "
    "using the numerical row program to calculate repeated weights when useful. On the last "
    "available action, submit your final graph. The previous reply, if any, is supplied as data."
)
DIRECT_PROMPTS = {
    "direct_a_to_c": (
        "Return only a JSON array of 268 finite numeric weights for the circuit below. "
        "Use eight fixed slots, one per gate, with unused slots padded. The fresh input "
        "assignment initializes signal wires 0 to 3 and wires 4 to 11 start at zero. "
        "Gate slots are topologically ordered and write wires 4 to 11. Per slot, emit "
        "two consecutive vectors of 12 routing weights (dot products against the current "
        "signals), then two rows [w_left,w_right,bias] applied to the routed pair with "
        "ReLU, then two coefficients applied linearly to the two activations. After the "
        "eight slots, emit 12 final weights; their dot product against the final signals "
        "is thresholded at >= 0.5 to return a bit. NOT uses only its left operand. Use "
        "the circuit's selected output wire. Supply every weight in flat row-major order."
    ),
    "direct_a_solver": (
        "Evaluate this Boolean circuit on each supplied bit assignment in order. Gates "
        "are topologically ordered and output wires start at input_count. NOT uses only "
        "its left operand. Return only one JSON array with one integer 0 or 1 per assignment."
    ),
}


def _write(path, document):
    path.write_text(json.dumps(document, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _send(request, host, endpoint, credential, *, timeout=TIMEOUT_SECONDS):
    connection = HTTPSConnection(host, timeout=timeout)
    try:
        connection.request("POST", endpoint, json.dumps(request), {
            "Content-Type": "application/json", **credential,
        })
        with connection.getresponse() as response:
            if response.status != 200:
                return response.status, {}
            return response.status, json.load(response, object_pairs_hook=unique_fields)
    finally:
        connection.close()


class _Meter:
    def __init__(self, send, journal, notify, guard_rates, *, thinking_level=None):
        self.send = send
        self.journal = journal
        self.notify = notify
        self.guard_rates = guard_rates
        self.thinking_level = thinking_level
        self.known = 0
        self.unknown = 0
        self.guard = 0
        self.sequence = 0
        self.stopped = False
        self.provider_failures = {}

    def _log(self, document):
        with self.journal.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(document, ensure_ascii=True, allow_nan=False) + "\n")

    def request(self, model, label, mode, context):
        self.sequence += 1
        timestamp = datetime.now(UTC).isoformat()
        openai = model == OPENAI_SOL
        rates = SINGLE_MODEL_RATES.get(model, (2, 10) if timestamp[:10] < "2026-12-01" else GUARD_RATES)
        prompt = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        input_bound = len(prompt.encode("utf-8")) + INPUT_MARGIN_TOKENS
        output_bound = OUTPUT_TOKENS[mode]
        reserve = ceil(input_bound * self.guard_rates[0] + output_bound * self.guard_rates[1])
        row = {
            "sequence": self.sequence, "model": model, "label": label, "mode": mode,
            "started_utc": timestamp, "reserved_microusd": reserve,
            "request_input_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
            "estimated_rates_usd_per_million": rates,
        }
        failure = self.provider_failures.get(openai)
        if failure is None and (self.stopped or self.guard + reserve > SPEND_CAP
                                or (openai and input_bound > OPENAI_SHORT_CONTEXT_LIMIT)):
            failure = "budget_preflight"
        if failure is not None:
            self._log({**row, "event": "skipped", "failure": failure})
            self.notify(f"{label} {mode}: {failure}")
            return None, Usage(), failure

        self.guard += reserve
        self.unknown += reserve
        self._log({**row, "event": "reserved"})
        self.notify(f"{label} {mode}: request {self.sequence} started")
        failure = None
        status = None
        try:
            request = {"model": model, "input": prompt, "store": False}
            if openai:
                request.update(max_output_tokens=output_bound, reasoning={"effort": self.thinking_level or "high"},
                               service_tier="default", prompt_cache_options={"mode": "explicit"})
            else:
                request["generation_config"] = {"thinking_level": self.thinking_level or "low",
                                                "max_output_tokens": output_bound}
            code, response = self.send(request)
        except (OSError, HTTPException, ValueError):
            code, response = None, {}
            failure = "provider_transport"
        if code is not None and code != 200:
            failure = f"provider_http_{code}"
            if code in (401, 402) or (openai and code in (403, 404, 429)):
                self.provider_failures[openai] = f"provider_unavailable_after_http_{code}"
        elif code == 200 and type(response) is not dict:
            response = {}
        if code == 200:
            status = response.get("status")
            if status not in ("completed", "incomplete"):
                failure = "provider_" + status if status in ("failed", "cancelled", "requires_action",
                                                               "in_progress", "requires_continuation") else "provider_response"

        usage = Usage()
        usage_data = response.get("usage")
        if type(usage_data) is dict:
            if openai:
                input_tokens = usage_data.get("input_tokens")
                output_tokens = usage_data.get("output_tokens")
                thought_tokens = 0  # Responses includes reasoning in output_tokens.
            else:
                input_tokens = usage_data.get("total_input_tokens")
                output_tokens = usage_data.get("total_output_tokens")
                thought_tokens = usage_data.get("total_thought_tokens", 0)
            if all(type(count) is int and count >= 0 for count in (input_tokens, output_tokens, thought_tokens)):
                billed_output = output_tokens + thought_tokens
                estimate = ceil(input_tokens * rates[0] + billed_output * rates[1])
                guarded = ceil(input_tokens * self.guard_rates[0] + billed_output * self.guard_rates[1])
                self.unknown -= reserve
                self.guard += guarded - reserve
                self.known += estimate
                usage = Usage(input_tokens, billed_output, estimate / 1_000_000)
                self.stopped |= input_tokens > input_bound or billed_output > output_bound

        raw = None
        steps_key, message_type, text_type = (
            ("output", "message", "output_text") if openai else ("steps", "model_output", "text")
        )
        steps = response.get(steps_key)
        if failure is None and type(steps) is list:
            raw = "".join(
                content["text"] for step in steps
                if type(step) is dict and step.get("type") == message_type and type(step.get("content")) is list
                for content in step["content"]
                if type(content) is dict and content.get("type") == text_type and type(content.get("text")) is str
            )
        self._log({
            **row, "event": "returned", "http_status": code, "provider_status": status,
            "returned_model": response.get("model"), "failure": failure, "usage": asdict(usage),
            "output": raw, "guarded_microusd": self.guard,
            **({"incomplete_details": response.get("incomplete_details")} if openai else {}),
        })
        self.notify(f"{label} {mode}: {failure or status}, guarded {self.guard} millionths USD")
        return raw, usage, failure


def _parse(raw):
    if raw is None:
        return None
    raw = raw.strip()
    if raw.startswith(("```json\n", "```\n")) and raw.endswith("\n```"):
        raw = raw.split("\n", 1)[1][:-4]
    try:
        return json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return None


def _construct(meter, config, attempt_id, tasks, **construction_options):
    previous = None

    def adapter(context):
        nonlocal previous
        previous, usage, failure = meter.request(config.model, attempt_id, "construction", {
            **context, "request": ACTION_PROMPT, "previous_reply": previous,
        })
        return ConstructorTurn(_parse(previous), usage, failure)

    return run_construction(adapter, tasks, config=config, **construction_options)


def _direct(meter, model):
    def adapter(context):
        mode = context["mode"]
        raw, usage, failure = meter.request(model, context["task_id"], mode, {
            **context, "request": DIRECT_PROMPTS[mode],
        })
        return BaselineTurn(_parse(raw), usage, failure)
    return adapter


def run_pilot(output: Path, send, notify=lambda _: None, *, hydrogen: bool = False,
              model: str | None = None, manifest_path: Path | None = None):
    """Run preflight, construct, and score offline against the evaluation manifest."""
    if hydrogen and model is not None:
        raise ValueError("select Hydrogen or specify a single model")
    selected_model = HYDROGEN if hydrogen else model
    models = MODELS if selected_model is None else (selected_model,)
    guard_rates = GUARD_RATES if selected_model is None else SINGLE_MODEL_RATES[selected_model]
    openai = selected_model == OPENAI_SOL
    provider = "openai" if openai else "google-gemini"
    development_path = Path("fixtures/development.json")
    development = load_manifest(development_path)
    calibration = calibration_manifest(development)
    public_tables = {task.truth_table for task in calibration.tasks}
    manifest = load_manifest(manifest_path) if manifest_path is not None else None
    if manifest is not None:
        validate_split(development, manifest)
        if not public_tables.isdisjoint(task.truth_table for task in manifest.tasks):
            raise ValueError("evaluation manifest overlaps the public calibration tasks")
    config = ConstructionConfig(provider, models[0], ACTIONS_PER_ATTEMPT)
    output.mkdir()
    _write(output / "protocol.json", {
        "version": 2, "models": models, "attempts_per_model": ATTEMPTS_PER_MODEL,
        "construction_actions": config.max_actions, "generation_work_limit": config.generation_limit,
        "inference_work_limit": config.inference_limit, "max_output_tokens": OUTPUT_TOKENS,
        "thinking_level": "high" if openai else "low",
        "endpoint": f"https://{OPENAI_HOST}{OPENAI_ENDPOINT}" if openai else f"https://{HOST}{ENDPOINT}",
        "store": False,
        **({"service_tier": "default", "prompt_cache_options": {"mode": "explicit"}} if openai else {}),
        **({"manifest_source": "released_replay"} if manifest is not None else {}),
        "spend_cap_microusd": SPEND_CAP, "guard_rates_usd_per_million": guard_rates,
        "pricing_basis": "standard paid rates, estimated from returned token usage",
        "input_margin_tokens": INPUT_MARGIN_TOKENS, "timeout_seconds": TIMEOUT_SECONDS,
        "development_utf8_lf_sha256": sha256(development_path.read_text(encoding="utf-8").encode()).hexdigest(),
        "calibration_seed": f"{calibration.seed:032x}",
        "lookup_sample_seed": f"{LOOKUP_SAMPLE_SEED:032x}", "lookup_sample_limit": LOOKUP_SAMPLE_LIMIT,
        "lookup_artifact_byte_limit": LOOKUP_ARTIFACT_LIMIT,
        "difficulty_counts": {"3-3": 3, "5-4": 3, "8-5": 3},
        "direct_task_selection": "first manifest task in each difficulty",
        "target_exact_accuracy": 1.0, "local_cost_per_second_usd": None,
    })
    lookup = precompute_lookup(development)
    public_checks = evaluate_controls(development, development, lookup=lookup)
    calibration_checks = evaluate_controls(development, calibration, lookup=lookup)
    passed = controls_pass(public_checks) and controls_pass(calibration_checks)
    _write(output / "preflight-controls.json", {
        "passed": passed, "development": asdict(public_checks), "calibration": asdict(calibration_checks),
    })
    if not passed:
        raise ValueError("the public controls failed preflight")

    trained = train_hypernetwork(development)
    (output / "frozen-trained-hypernetwork.json").write_bytes(trained.artifact)
    meter = _Meter(send, output / "requests.jsonl", notify, guard_rates)
    tasks = {task.task_id: task.circuit for task in development.tasks}
    attempts = {}
    for model in models:
        for replicate in range(1, ATTEMPTS_PER_MODEL + 1):
            attempt_id = f"{model}-{replicate}"
            result = _construct(meter, ConstructionConfig(provider, model, ACTIONS_PER_ATTEMPT), attempt_id, tasks)
            attempts[attempt_id] = result
            if result.artifact is not None:
                (output / f"frozen-{attempt_id}.json").write_bytes(result.artifact)
            notify(f"{attempt_id}: {result.failure or 'frozen'}")

    if manifest is None:
        while True:
            manifest = draw_evaluation_manifest(development)
            if public_tables.isdisjoint(task.truth_table for task in manifest.tasks):
                break
        notify("All construction attempts closed. The private manifest has been drawn.")
    else:
        notify("All construction attempts closed. Scoring on the released manifest.")
    save_manifest(manifest, output / "manifest.json")

    report = run_round(manifest, attempts, development=development)
    _write(output / "strict-round.json", report)
    controls = evaluate_controls(development, manifest, lookup=lookup)
    _write(output / "round-controls.json", {
        "passed": controls_pass(controls), "results": asdict(controls),
    })
    hypernetwork = evaluate_hypernetwork(trained, manifest)
    _write(output / "round-hypernetwork.json", asdict(hypernetwork))
    by_difficulty = {}
    for task in manifest.tasks:
        by_difficulty.setdefault(task.difficulty, task.task_id)
    for model in models:
        adapter = _direct(meter, model)
        comparison = run_comparison(
            manifest, report, adapter, adapter,
            constructor=(config.provider, model), task_ids=list(by_difficulty.values()),
        )
        _write(output / f"direct-{model}.json", comparison)
    _write(output / "spend.json", {
        "known_estimated_microusd": meter.known,
        "unknown_reserved_microusd": meter.unknown,
        "guarded_microusd": meter.guard,
        "cap_microusd": SPEND_CAP,
        "total_operations": meter.sequence,
        "closed_utc": datetime.now(UTC).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local directory for the pilot release")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--hydrogen", action="store_true", help="run only Gemini 4 Hydrogen")
    selection.add_argument("--model", choices=SINGLE_MODEL_RATES, help="run one model")
    parser.add_argument("--manifest", type=Path, help="reuse a released evaluation manifest")
    args = parser.parse_args()
    openai = args.model == OPENAI_SOL
    key_name = "OPENAI_API_KEY" if openai else "GEMINI_API_KEY"
    key = os.environ.get(key_name)
    if not key:
        parser.error(f"{key_name} is required")
    if openai:
        host, endpoint, credential = OPENAI_HOST, OPENAI_ENDPOINT, {"Authorization": "Bearer " + key}
    else:
        host, endpoint, credential = HOST, ENDPOINT, {"x-goog-api-key": key}
    run_pilot(args.output, lambda request: _send(request, host, endpoint, credential),
              lambda message: print(message, flush=True), hydrogen=args.hydrogen, model=args.model,
              manifest_path=args.manifest)


if __name__ == "__main__":
    main()
