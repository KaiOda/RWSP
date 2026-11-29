"""Calibrate the balanced mixed benchmark with independent, guarded construction attempts."""

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from secrets import randbits
from types import MappingProxyType

from . import candidate_controls, mixed_hypernetwork, mixed_report, mixed_round
from .baselines import BaselineTurn
from .calibration_requests import CALIBRATION_CAP, EXTENDED_CALIBRATION_CAP, SPEND_CAP, GuardedRequests, SpendLedger
from .construction import ConstructionConfig, ConstructorTurn, Usage, is_unavailable
from .direct import SOLVER, WEIGHTS
from .neural import unique_fields
from .pilot import ACTION_PROMPT, ENDPOINT, HOST, INPUT_MARGIN_TOKENS, OPENAI_ENDPOINT, OPENAI_HOST, _parse, _send

PROTOCOL = "rwsp-mixed-calibration-v1"
RELEASE_PROTOCOL = "rwsp-mixed-release-registration-v1"
ATTEMPTS_PER_COHORT = 2
HARD_TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class Model:
    provider: str
    model: str
    reasoning: str
    rates: tuple[int, int]


@dataclass(frozen=True)
class Budget:
    name: str
    actions: int
    output_tokens: int
    generation_limit: int


ASTRA = Model("openai", "gpt-6.2-astra", "high", (8, 40))
CARBON = Model("google-gemini", "gemini-4-carbon", "high", (4, 20))
SOL = Model("openai", "gpt-6.2-sol", "high", (2, 10))
MODELS = MappingProxyType({model.model: model for model in (ASTRA, CARBON, SOL)})
STANDARD = Budget("standard", 2, 8192, mixed_round.CANDIDATE_CONFIG.generation_limit)
GENEROUS = Budget("generous", 3, 16384, 500_000)
PROFILES = MappingProxyType({budget.name: budget for budget in (STANDARD, GENEROUS)})
DIRECT_TOKENS = MappingProxyType({WEIGHTS: 6144, SOLVER: 1024})
DIRECT_SELECTION = "first task in each family, first replicate of each generous cohort"


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def _write(path, document):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def _config(model, budget, benchmark=mixed_round.BALANCED_PROTOCOL):
    return ConstructionConfig(model.provider, model.model, budget.actions,
                              budget.generation_limit, mixed_round.config_for_protocol(benchmark).inference_limit)


def _calibration_cap(benchmark):
    return EXTENDED_CALIBRATION_CAP if benchmark in mixed_round.RECURRENT_GRAPH_PROTOCOLS else CALIBRATION_CAP


def _protocol(models, budgets, phase, benchmark=mixed_round.BALANCED_PROTOCOL):
    document = {
        "protocol": PROTOCOL, "phase": phase, "benchmark": benchmark,
        "models": [asdict(model) for model in models], "profiles": [asdict(budget) for budget in budgets],
        "attempts_per_cohort": ATTEMPTS_PER_COHORT,
        "inference_ceiling": mixed_round.config_for_protocol(benchmark).inference_limit,
        "spend_cap_microusd": SPEND_CAP, "calibration_cap_microusd": _calibration_cap(benchmark),
        "direct_selection": DIRECT_SELECTION, "direct_output_tokens": dict(DIRECT_TOKENS),
        "transport": {
            "openai": {"endpoint": OPENAI_ENDPOINT, "service_tier": "default", "prompt_cache_mode": "explicit"},
            "google-gemini": {"endpoint": ENDPOINT}, "store": False, "retries": 0,
        },
    }
    if benchmark in mixed_round.HARD_PROTOCOLS:
        document["transport"]["http_timeout_seconds"] = HARD_TIMEOUT_SECONDS
    return document


def _constructor(requests, model, budget, label):
    previous = None

    def adapter(context):
        nonlocal previous
        previous, usage, failure = requests.request(model, label, "construction", _construction_prompt(context, previous),
                                                    output_bound=budget.output_tokens)
        return ConstructorTurn(_parse(previous), usage, failure)

    return adapter


def _construction_prompt(context, previous):
    # The audit retains the artifact. The repair prompt needs the original reply and test result.
    history = [{key: value for key, value in event.items() if key not in ("candidate", "source")}
               for event in context["history"]]
    return {**context, "history": history, "request": ACTION_PROMPT, "previous_reply": previous}


def _direct_session(requests, model, cohort):
    def open_session(method, session_id, _):
        def adapter(context):
            instruction = (
                "Return only one JSON array of finite weights for the specified specialist."
                if method == WEIGHTS else "Solve this task from its observation. Return only the requested JSON array."
            )
            raw, usage, failure = requests.request(
                model, f"{cohort}:{session_id}", method, {**context, "request": instruction},
                output_bound=DIRECT_TOKENS[method],
            )
            return BaselineTurn(_parse(raw), usage, failure)
        return adapter
    return open_session


def _selected_direct_tasks(manifest):
    first = {}
    for task in manifest.tasks:
        first.setdefault(task.family, task.task_id)
    return list(first.values())


def _assessment(report):
    strata = {task["task_id"]: (task["family"], task["tier"]) for task in report["manifest"]["tasks"]}
    cohorts = {}
    for cohort, recursive in report["cohorts"].items():
        attempts = []
        for attempt in recursive["attempts"]:
            audit = attempt["construction"]
            frozen = audit["receipt"] is not None
            exact = []
            valid = []
            misses = []
            correct_instances = 0
            for row in attempt["tasks"]:
                task_id, result = row["task_id"], row["result"]
                if frozen and result["generation_success"] and all(
                    item["failure"] not in ("inference_budget", "invalid_inference") for item in result["instances"]
                ):
                    valid.append(task_id)
                    correct_instances += result["correct_instances"]
                    if result["exact_success"]:
                        exact.append(task_id)
                    else:
                        misses.append(task_id)
            attempts.append({
                "attempt_id": attempt["attempt_id"], "frozen": frozen, "failure": audit["failure"],
                "available": not is_unavailable(audit["failure"]),
                "valid_specialist_tasks": valid, "exact_tasks": exact, "behavioral_misses": misses,
                "correct_instances_from_valid_specialists": correct_instances,
                "scored_tasks": len(strata),
            })
        usable = [attempt for attempt in attempts if attempt["valid_specialist_tasks"]]
        partial = [attempt for attempt in usable if attempt["exact_tasks"] and attempt["behavioral_misses"]]
        recurrent = set.intersection(*(set(attempt["behavioral_misses"]) for attempt in partial)) if len(partial) >= 2 else set()
        if all(not attempt["available"] for attempt in attempts):
            finding = "provider_or_budget_unavailable"
        elif not usable:
            finding = "construction_or_generation_floor"
        elif any(len(attempt["exact_tasks"]) == len(strata) for attempt in usable):
            finding = "behavioral_ceiling"
        elif not any(attempt["exact_tasks"] for attempt in usable):
            finding = "exact_task_floor"
        elif not recurrent:
            finding = "insufficient_recurring_behavioral_misses"
        else:
            finding = "partial_success_with_recurring_misses"
        cohorts[cohort] = {
            "finding": finding, "attempts": attempts, "scheduled_attempts": len(attempts),
            "available_attempts": sum(attempt["available"] for attempt in attempts),
            "frozen_attempts": sum(attempt["frozen"] for attempt in attempts),
            "recurring_behavioral_misses": [key for key in strata if key in recurrent],
        }
    return cohorts


def run_calibration(output, ledger_path, send, *, models=(ASTRA, CARBON), budgets=(STANDARD, GENEROUS),
                    seed_source=randbits, exposed=(), notify=print, benchmark=mixed_round.BALANCED_PROTOCOL):
    """Freeze every cohort before drawing the common calibration manifest."""
    if (not models or not budgets or len(set(models)) != len(models) or len(set(budgets)) != len(budgets)
            or any(model not in MODELS.values() for model in models)
            or any(budget not in PROFILES.values() for budget in budgets)):
        raise ValueError("choose distinct named models and budget profiles")
    if benchmark not in mixed_round.CALIBRATION_PROTOCOLS:
        raise ValueError("benchmark is not eligible for mixed calibration")
    protocol = _protocol(models, budgets, "calibration", benchmark)
    harness = _harness_snapshot() if benchmark in mixed_round.DENSE_RELATIONAL_PROTOCOLS else None
    output.mkdir()
    _write(output / "protocol.json", protocol)
    trained = mixed_hypernetwork.fit_mixed_hypernetwork(protocol=benchmark)
    (output / "frozen-hypernetwork.json").write_bytes(trained.artifact)
    with SpendLedger(ledger_path, calibration_cap=protocol["calibration_cap_microusd"]) as ledger:
        if any(row.get("run") == output.name for row in ledger.rows):
            raise ValueError("choose a run directory name unused in this journal")
        requests = GuardedRequests(ledger, send, run_id=output.name, notify=notify)
        closed = {}
        for model in models:
            for budget in budgets:
                name = f"{model.model}:{budget.name}"
                config = _config(model, budget, benchmark)
                cohort = {}
                closed[name] = cohort
                for index in range(1, ATTEMPTS_PER_COHORT + 1):
                    attempt_id = f"{model.model}-{budget.name}-{index}"
                    attempt = mixed_round.close_attempt(
                        _constructor(requests, model, budget, attempt_id), config, benchmark,
                    )
                    cohort[attempt_id] = attempt
                    _write(output / f"{attempt_id}.json", attempt.audit_document())
                    if attempt.artifact is not None:
                        (output / f"frozen-{attempt_id}.json").write_bytes(attempt.artifact)
                    notify(f"{attempt_id}: {attempt.failure or 'frozen'}")

        manifest = mixed_round.draw_disjoint_manifest(exposed, protocol=benchmark, seed_source=seed_source)
        _write(output / "manifest.json", manifest.document())
        notify("All construction attempts closed. The shared balanced manifest was drawn.")
        reports = {name: mixed_round.score_attempts(cohort, manifest) for name, cohort in closed.items()}
        controls = candidate_controls.run_round(seed=manifest.seed, protocol=manifest.protocol)
        admission = candidate_controls.replay(controls)
        _write(output / "controls.json", controls)
        fitted = mixed_hypernetwork.score_fit(trained, manifest)
        _write(output / "hypernetwork.json", fitted)

        comparisons = {}
        selected = _selected_direct_tasks(manifest)
        for model in models:
            name = f"{model.model}:{GENEROUS.name}"
            if name not in reports:
                continue
            recursive = reports[name]
            first = recursive["attempts"][0]["attempt_id"]
            comparisons[name] = {first: mixed_report.run_direct_comparison(
                recursive, first, _direct_session(requests, model, name), task_ids=selected,
                paired_families=mixed_report.CANDIDATE_DIRECT_PAIRINGS,
            )}
        spend = ledger.summary()
    report = {
        "protocol": protocol, "manifest": manifest.document(), "manifest_sha256": manifest.sha256,
        "exposed": [suite.document() for suite in exposed], "cohorts": reports,
        "controls": controls, "hypernetwork": fitted, "admission": admission, "direct_task_ids": selected,
        "comparisons": comparisons, "spend": spend,
    }
    if harness is not None:
        report["harness"] = harness
    report["assessment"] = _assessment(report)
    _write(output / "calibration.json", report)
    _write(output / "spend.json", spend)
    return report


def _transport(benchmark=mixed_round.BALANCED_PROTOCOL):
    endpoints = {
        "openai": (OPENAI_HOST, OPENAI_ENDPOINT, "OPENAI_API_KEY", "Authorization"),
        "google-gemini": (HOST, ENDPOINT, "GEMINI_API_KEY", "x-goog-api-key"),
    }

    def send(provider, request):
        host, endpoint, variable, header = endpoints[provider]
        key = os.environ.get(variable)
        if not key:
            return 401, {}
        value = f"Bearer {key}" if provider == "openai" else key
        if benchmark in mixed_round.HARD_PROTOCOLS:
            return _send(request, host, endpoint, {header: value}, timeout=HARD_TIMEOUT_SECONDS)
        return _send(request, host, endpoint, {header: value})
    return send


def _manifest(document):
    manifest = mixed_round.draw_mixed_manifest(int(document["seed"], 16), protocol=document["protocol"])
    if manifest.document() != document:
        raise ValueError("exposed manifest differs from deterministic replay")
    return manifest


def _same_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def replay(report):
    """Rebuild scores, coverage, local controls and comparisons without API access."""
    protocol = report["protocol"]
    phase = protocol["phase"]
    benchmark = protocol["benchmark"]
    models = tuple(MODELS[entry["model"]] for entry in protocol["models"])
    budgets = tuple(PROFILES[entry["name"]] for entry in protocol["profiles"])
    if (not models or not budgets or len(set(models)) != len(models) or len(set(budgets)) != len(budgets)
            or phase != "calibration" or benchmark not in mixed_round.CALIBRATION_PROTOCOLS):
        raise ValueError("invalid mixed calibration cohort or phase")
    expected = _protocol(models, budgets, phase, benchmark)
    if not _same_json(protocol, expected):
        raise ValueError("recorded model or budget settings differ from the pinned protocol")

    manifest = _manifest(report["manifest"])
    exposed = tuple(_manifest(document) for document in report["exposed"])
    mixed_round.validate_disjoint_manifest(manifest, exposed)
    selected = _selected_direct_tasks(manifest)
    if (manifest.protocol != benchmark or manifest.sha256 != report["manifest_sha256"]
            or selected != report["direct_task_ids"]):
        raise ValueError("recorded calibration manifest or direct subset differs from replay")
    controls = candidate_controls.replay(report["controls"])
    trained = mixed_hypernetwork.replay(report["hypernetwork"])
    if (controls != report["admission"] or controls["manifest_sha256"] != manifest.sha256
            or trained["manifest_sha256"] != manifest.sha256):
        raise ValueError("recorded controls or fitted comparison differ from the calibration draw")

    cohort_names = {f"{model.model}:{budget.name}" for model in models for budget in budgets}
    direct_names = {f"{model.model}:{GENEROUS.name}" for model in models} & cohort_names
    if cohort_names != report["cohorts"].keys() or direct_names != report["comparisons"].keys():
        raise ValueError("recorded cohorts or comparison coverage differ from the calibration schedule")
    sources = []
    for model in models:
        for budget in budgets:
            name = f"{model.model}:{budget.name}"
            recursive = report["cohorts"][name]
            ids = [f"{model.model}-{budget.name}-{index}" for index in range(1, ATTEMPTS_PER_COHORT + 1)]
            if (recursive["manifest_sha256"] != manifest.sha256
                    or [row["attempt_id"] for row in recursive["attempts"]] != ids
                    or any(row["construction"]["public_context"]["config"] != asdict(_config(model, budget, benchmark))
                           for row in recursive["attempts"])):
                raise ValueError("recorded attempts differ from the calibration schedule or common draw")
            comparisons = report["comparisons"].get(name, {})
            if name in direct_names and (comparisons.keys() != {ids[0]} or comparisons[ids[0]].keys() != set(selected)):
                raise ValueError("recorded comparison does not cover the pinned direct tasks")
            sources.append({"budget_profile": name, "recursive": recursive, "comparisons": comparisons})
    assessment = _assessment(report)
    if not _same_json(assessment, report["assessment"]):
        raise ValueError("recorded behavioral assessment differs from replay")
    aggregation = mixed_report.build_report(sources, paired_families=mixed_report.CANDIDATE_DIRECT_PAIRINGS)
    return {"manifest_sha256": manifest.sha256, "assessment": assessment, "admission": controls,
            "trained": trained, "summary": aggregation["summary"]}


def verify_ledger(report, ledger_path, run_id):
    """Match all scheduled constructor and comparison requests to the durable spend journal."""
    if not ledger_path.is_file():
        raise ValueError("the shared spend journal is missing")
    calibration_cap = _calibration_cap(report["protocol"]["benchmark"])
    with SpendLedger(ledger_path, calibration_cap=calibration_cap) as ledger:
        if ledger.summary(through_run=run_id) != report["spend"]:
            raise ValueError("recorded spend differs from the shared journal")
        rows = [row for row in ledger.rows if row.get("run") == run_id]
        if any(row["sequence"] not in ledger.closed for row in rows if row["event"] == "reserved"):
            raise ValueError("completed calibration contains an outstanding request")
        for row in rows:
            if row["event"] == "returned":
                reservation = ledger.reserved[row["sequence"]]
                if any(row[field] != value for field, value in reservation.items() if field != "event"):
                    raise ValueError("returned request differs from its reservation")

    outcomes = defaultdict(list)
    for row in rows:
        if row["event"] in ("returned", "skipped"):
            outcomes[row["label"]].append(row)

    def check(label, mode, model, bound, events):
        observed = outcomes.pop(label, [])
        if len(observed) != len(events):
            raise ValueError("request count differs from the calibration audit")
        for row, event in zip(observed, events, strict=True):
            if (row["mode"] != mode or row["model"] != model.model or row["provider"] != model.provider
                    or row["phase"] != report["protocol"]["phase"] or row["output_token_bound"] != bound
                    or row.get("calibration_cap_microusd", CALIBRATION_CAP) != calibration_cap
                    or tuple(row["guard_rates_usd_per_million"]) != model.rates):
                raise ValueError("request parameters differ from the pinned calibration settings")
            rates = (2, 10) if model == CARBON and row["started_utc"][:10] < "2026-12-01" else model.rates
            if (tuple(row["rates_usd_per_million"]) != rates
                    or row["reserved_microusd"] != row["input_token_bound"] * model.rates[0] + bound * model.rates[1]):
                raise ValueError("request rates or reservation arithmetic differ from the pinned settings")
            incoming, outgoing, billed = (row.get(field) for field in ("input_tokens", "output_tokens", "billed_microusd"))
            if (event["usage"] != asdict(Usage(incoming, outgoing, None if billed is None else billed / 1_000_000))
                    or (row["failure"] is not None and row["failure"] != event["failure"])):
                raise ValueError("request usage or availability differs from the calibration audit")
            if incoming is not None and outgoing is not None:
                guarded = incoming * model.rates[0] + outgoing * model.rates[1]
                if (billed != incoming * rates[0] + outgoing * rates[1] or row["guarded_microusd"] != guarded
                        or row["token_reservation_exceeded"] != (incoming > row["input_token_bound"] or outgoing > bound)):
                    raise ValueError("request settlement differs from measured token usage")
        return observed

    constructor_requests = {}
    for name, cohort in report["cohorts"].items():
        model_name, profile = name.split(":", 1)
        model, budget = MODELS[model_name], PROFILES[profile]
        for attempt in cohort["attempts"]:
            label = attempt["attempt_id"]
            audit = attempt["construction"]
            events = audit["events"]
            constructor_requests[label] = check(label, "construction", model, budget.output_tokens, events)
            public = json.loads(json.dumps(audit["public_context"], sort_keys=True))
            previous = None
            for index, row in enumerate(constructor_requests[label]):
                history = json.loads(json.dumps(events[:index], sort_keys=True))
                context = _construction_prompt({**public, "history": history}, previous)
                prompt = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
                if (sha256(prompt).hexdigest() != row["request_input_sha256"]
                        or len(prompt) + INPUT_MARGIN_TOKENS != row["input_token_bound"]):
                    raise ValueError("constructor request input differs from the public context and feedback")
                previous = row.get("output")
        for comparison in report["comparisons"].get(name, {}).values():
            for evidence in comparison.values():
                for task in evidence["tasks"]:
                    for method in (WEIGHTS, SOLVER):
                        for event in task[method]["requests"]:
                            check(f"{name}:{event['session_id']}", method, model, DIRECT_TOKENS[method], (event,))
    if outcomes:
        raise ValueError("calibration journal has an unscheduled request")
    counts = Counter((row.get("provider_status") or row.get("failure")) for row in rows if row["event"] != "reserved")
    return {"spend": report["spend"], "request_statuses": dict(counts), "constructor_requests": constructor_requests}


def _harness_snapshot():
    return {path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))}


def _harness_digest():
    return sha256(json.dumps(_harness_snapshot(), sort_keys=True).encode("utf-8")).hexdigest()


def register_release(report, ledger_path, run_id):
    """Pin release criteria only when replayed, provider-reported calibration supports them."""
    if report["protocol"]["phase"] != "calibration":
        raise ValueError("release criteria require dedicated calibration evidence")
    verified = replay(report)
    journal = verify_ledger(report, ledger_path, run_id)
    if not verified["admission"]["admitted"]:
        raise ValueError("release registration blocked by reference or conditioning controls")
    if any(row["finding"] == "behavioral_ceiling" for row in verified["assessment"].values()):
        raise ValueError("release registration blocked by an observed perfect construction attempt")

    model_gates = {}
    scheduled = len(report["manifest"]["tasks"])
    for name, cohort in verified["assessment"].items():
        model, budget = name.split(":", 1)
        if budget != GENEROUS.name or cohort["finding"] != "partial_success_with_recurring_misses":
            continue
        attempts = cohort["attempts"]
        requests = [journal["constructor_requests"][attempt["attempt_id"]][-1] for attempt in attempts]
        versions = {request.get("returned_model") for request in requests}
        if (len(versions) != 1 or not all(type(version) is str and version.removeprefix("models/").startswith(model)
                                         for version in versions)
                or any(request.get("provider_status") != "completed" or not request.get("output_tokens")
                       for request in requests)
                or any(len(attempt["valid_specialist_tasks"]) != scheduled or not attempt["exact_tasks"]
                       or not attempt["behavioral_misses"] for attempt in attempts)):
            continue
        model_gates[model] = {
            "returned_model": versions.pop(), "minimum_valid_attempts_per_round": len(attempts),
            "minimum_exact_tasks_per_valid_attempt": min(len(attempt["exact_tasks"]) for attempt in attempts),
            "minimum_behavioral_misses_per_valid_attempt": min(len(attempt["behavioral_misses"]) for attempt in attempts),
            "tasks_per_attempt": scheduled, "calibration_recurring_miss_task_ids": cohort["recurring_behavioral_misses"],
        }
    if not model_gates:
        raise ValueError("release registration blocked without repeated completed runs with exact successes and valid misses")

    exposed = tuple(_manifest(document) for document in (*report["exposed"], report["manifest"]))
    benchmark = report["protocol"]["benchmark"]
    harness = _harness_snapshot()
    if benchmark in mixed_round.DENSE_RELATIONAL_PROTOCOLS and report.get("harness") != harness:
        raise ValueError("release registration requires the source used for calibration")
    if not mixed_round.check_two_round_pool(exposed, protocol=benchmark):
        raise ValueError("release registration blocked by the remaining two-round goal and observation pool")
    registration = {
        "protocol": RELEASE_PROTOCOL, "calibration_run_id": run_id,
        "calibration_report_sha256": sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest(),
        "benchmark": benchmark, "harness_sha256": _harness_digest(),
        "calibration_assessment": {name: row["finding"] for name, row in verified["assessment"].items()},
        "cohorts": _protocol(tuple(MODELS[model] for model in model_gates), (GENEROUS,), "release", benchmark),
        "calibrated_standard": asdict(STANDARD), "gates": model_gates, "private_rounds": 2,
        "instances_per_task": 8, "http_timeout_seconds": 600,
        "exposed_manifest_digests": [manifest.sha256 for manifest in exposed],
        "draw": {
            "policy": "After closing every scheduled attempt, take the first eligible independent 128-bit seed",
            "limit": mixed_round.DISJOINT_DRAW_LIMIT, "diagnostic_seeds_excluded": [0, 159],
            "exclude": ["development", "calibration", "earlier release rounds"],
            "overlap_checks": ["encoded goal", "task ID", "instance ID", "accepted outputs on pooled witnesses"],
        },
        "scoring": {
            "task_exact": "Every fresh instance meets the published family criterion",
            "behavioral_miss": "A frozen B emits valid weights and C runs within the inference contract, with an incorrect outcome",
            "coverage": "Eligible attempts need valid inference for all nine tasks. Report all scheduled and available attempts.",
            "uncertainty": "Report n, mean, min, max and sample SD for independent attempts and for round means",
            "eligibility": "Require admitted reference and conditioning controls and all model gates in both rounds",
        },
    }
    if benchmark in mixed_round.DENSE_RELATIONAL_PROTOCOLS:
        registration["harness"] = harness
    return registration


def _dry_run(models, budgets, benchmark=mixed_round.BALANCED_PROTOCOL):
    schedule = []

    class Measure:
        def request(self, model, label, mode, context, *, output_bound):
            prompt = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
            size = len(prompt.encode("utf-8"))
            schedule.append({
                "attempt_id": label, "model": model.model, "reasoning": model.reasoning,
                "first_prompt_bytes": size,
                "first_action_reserved_microusd": (size + INPUT_MARGIN_TOKENS) * model.rates[0]
                + output_bound * model.rates[1],
            })
            return None, Usage(), "provider_dry_run"

    for model in models:
        for budget in budgets:
            for index in range(1, ATTEMPTS_PER_COHORT + 1):
                attempt_id = f"{model.model}-{budget.name}-{index}"
                mixed_round.close_attempt(_constructor(Measure(), model, budget, attempt_id),
                                          _config(model, budget, benchmark), benchmark)
    return {
        "protocol": _protocol(models, budgets, "calibration", benchmark), "ordered_attempts": schedule,
        "first_action_sum_reserved_microusd": sum(slot["first_action_reserved_microusd"] for slot in schedule),
        "all_construction_output_ceiling_microusd": ATTEMPTS_PER_COHORT * sum(
            model.rates[1] * budget.actions * budget.output_tokens for budget in budgets for model in models
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live")
    live.add_argument("output", type=Path)
    live.add_argument("--ledger", type=Path, required=True)
    live.add_argument("--model", choices=tuple(MODELS), action="append")
    live.add_argument("--profile", choices=tuple(PROFILES), action="append")
    live.add_argument("--exclude", type=Path, action="append", default=[])
    dry = commands.add_parser("dry-run")
    dry.add_argument("--model", choices=tuple(MODELS), action="append")
    dry.add_argument("--profile", choices=tuple(PROFILES), action="append")
    for command in (live, dry):
        variants = command.add_mutually_exclusive_group()
        variants.add_argument("--hard", action="store_const", const=mixed_round.HARD_PROTOCOL, dest="benchmark")
        variants.add_argument("--dense", action="store_const", const=mixed_round.DENSE_PROTOCOL, dest="benchmark")
        variants.add_argument("--recurrent", action="store_const", const=mixed_round.RECURRENT_PROTOCOL, dest="benchmark")
        variants.add_argument("--schedule", action="store_const", const=mixed_round.RECURRENT_PLANNING_PROTOCOL,
                              dest="benchmark")
    playback = commands.add_parser("replay")
    playback.add_argument("report", type=Path)
    playback.add_argument("--ledger", type=Path)
    register = commands.add_parser("register")
    register.add_argument("calibration", type=Path)
    register.add_argument("output", type=Path)
    register.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "register":
            registration = register_release(_read(args.calibration), args.ledger, args.calibration.parent.name)
            _write(args.output, registration)
            print(json.dumps(registration))
            return 0
        if args.command == "replay":
            report = _read(args.report)
            evidence = replay(report)
            if args.ledger is not None:
                ledger = verify_ledger(report, args.ledger, args.report.parent.name)
                evidence["ledger"] = {key: value for key, value in ledger.items() if key != "constructor_requests"}
            print(json.dumps(evidence))
            return 0
        models = tuple(MODELS[model] for model in args.model) if args.model else (ASTRA, CARBON)
        budgets = tuple(PROFILES[profile] for profile in args.profile) if args.profile else (STANDARD, GENEROUS)
        benchmark = args.benchmark or mixed_round.BALANCED_PROTOCOL
        if len(set(models)) != len(models) or len(set(budgets)) != len(budgets):
            raise ValueError("choose each named model and budget profile at most once")
        if args.command == "dry-run":
            print(json.dumps(_dry_run(models, budgets, benchmark)))
            return 0
        for model in models:
            variable = "OPENAI_API_KEY" if model.provider == "openai" else "GEMINI_API_KEY"
            if not os.environ.get(variable):
                raise ValueError(f"set {variable} locally before starting the selected cohort")
        report = run_calibration(args.output, args.ledger, _transport(benchmark), models=models, budgets=budgets,
                                 exposed=tuple(_manifest(_read(path)) for path in args.exclude), benchmark=benchmark)
        print(json.dumps({name: row["finding"] for name, row in report["assessment"].items()}))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
