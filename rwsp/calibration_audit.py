"""Audit recorded mixed calibration or release evidence without provider access."""

import argparse
import json
import re
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from . import hard_planning, mixed_release, mixed_round, planning, recurrent_graph
from .calibration_requests import SpendLedger
from .direct import SOLVER, WEIGHTS
from .mixed_calibration import _manifest, _read, _same_json, replay, verify_ledger
from .neural import unique_fields
from .pilot import _parse
from .replay import normalize_elapsed
from .rounds import _totals

STANDALONE_MODULES = frozenset(("calibration_audit.py", "mixed_release.py"))


def _safe_run_name(name):
    return (type(name) is str and bool(name) and name == name.strip() and not name.endswith(".")
            and not any(char in name for char in "/\\:"))


def _journal_prefix(ledger, run_id):
    """Pin literal journal bytes through the audited run while holding the spend lock."""
    last = max(index for index, row in enumerate(ledger.rows) if row.get("run") == run_id)
    prefix = ledger.rows[:last + 1]
    runs = []
    seen = set()
    for (name, phase), _ in groupby(prefix, lambda row: (row.get("run"), row.get("phase"))):
        if not _safe_run_name(name) or name in seen or phase not in ("calibration", "release"):
            raise ValueError("invalid run or phase order in the shared journal")
        seen.add(name)
        runs.append({"run": name, "phase": phase})
    digest = sha256()
    ledger.stream.seek(0)
    for _ in range(last + 1):
        digest.update(ledger.stream.readline())
    return {"prefix_sha256": digest.hexdigest(), "prefix_rows": last + 1, "runs": runs}


def _verify_direct_response(row, event):
    raw = row.get("output")
    if raw is not None and type(raw) is not str:
        raise ValueError("invalid raw direct provider response in the shared journal")
    response, failure = _parse(raw), row["failure"]
    try:
        matches = _same_json(response, event["response"])
    except ValueError:
        matches = event["response"] is None
        failure = failure or "invalid_output"
    if not matches or event["failure"] != failure:
        raise ValueError("recorded direct response differs from the raw shared journal")


def _audit_journal(report, ledger_path, run_id):
    verified = verify_ledger(report, ledger_path, run_id)
    cap = report["protocol"]["calibration_cap_microusd"]
    with SpendLedger(ledger_path, calibration_cap=cap) as ledger:
        if ledger.summary(through_run=run_id) != verified["spend"]:
            raise ValueError("recorded spend differs from the shared journal")
        provenance = _journal_prefix(ledger, run_id)
        responses = {
            row["label"]: row for row in ledger.rows
            if row.get("run") == run_id and row["event"] in ("returned", "skipped")
            and row["mode"] in (WEIGHTS, SOLVER)
        }
    for cohort, comparisons in report["comparisons"].items():
        for by_task in comparisons.values():
            for paired_report in by_task.values():
                paired, = paired_report["tasks"]
                for method in (WEIGHTS, SOLVER):
                    for event in paired[method]["requests"]:
                        _verify_direct_response(responses[f"{cohort}:{event['session_id']}"], event)
    return {"spend": verified["spend"], "request_statuses": verified["request_statuses"], **provenance}


def _digest_field(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _manifest_path(run_root, run):
    run_id = run["run"]
    flat = run_root / run_id / "manifest.json"
    candidates = [flat]
    if run["phase"] == "release":
        directory, marker, number = run_id.rpartition("-round-")
        if marker and number in ("1", "2"):
            if not _safe_run_name(directory):
                raise ValueError(f"invalid release directory in journal run {run_id}")
            candidates.append(run_root / directory / f"round-{number}" / "manifest.json")
    found = [path for path in candidates if path.is_file()]
    if not found:
        raise ValueError(f"original manifest is missing for journal run {run_id}")
    if len(found) > 1:
        raise ValueError(f"ambiguous original manifests for journal run {run_id}")
    original = found[0].resolve()
    if not original.is_relative_to(run_root.resolve()):
        raise ValueError(f"original manifest escapes the run root for journal run {run_id}")
    return original


def _original_draws(report, run_root, journal, exposed):
    draws = []
    for run in journal["runs"]:
        raw = _manifest_path(run_root, run).read_bytes()
        manifest = _manifest(json.loads(raw, object_pairs_hook=unique_fields))
        draws.append({**run, "manifest_sha256": manifest.sha256, "file_sha256": sha256(raw).hexdigest()})
    if draws[-1]["manifest_sha256"] != report["manifest_sha256"]:
        raise ValueError("calibration draw differs from the original run manifest")
    remaining = iter(exposed)
    for draw in draws[:-1]:
        if draw["manifest_sha256"] not in remaining:
            raise ValueError(f"exposed manifest sequence omits or reorders journal draw {draw['run']}")
    return draws


def _answer_gap(task, instance, answer):
    if task.family == "graph":
        goal = task.goal
        constraints = recurrent_graph._direct_permissions(goal, instance)
        if recurrent_graph._assignment_failure(answer, goal, instance, constraints) is not None:
            return None
        optimum = recurrent_graph.accepted_assignments(goal, instance)[0]
        return recurrent_graph._objective(optimum, goal, instance) - recurrent_graph._objective(answer, goal, instance)
    score = hard_planning.score_plan if task.protocol in mixed_round.HARD_PROTOCOLS else planning.score_plan
    plan = score(task.goal, instance, answer)
    return plan.objective_gap if plan.actions_legal and plan.terminated else None


def _direct_objective_gaps(report, manifest):
    by_task = {task.task_id: task for task in manifest.tasks}
    gaps = {}
    for cohort, comparisons in report["comparisons"].items():
        families = {}
        for comparison in comparisons.values():
            for task_id, evidence in comparison.items():
                task = by_task[task_id]
                if task.family == "planning":
                    unit = "completed_reward"
                elif task.family == "graph" and task.protocol in mixed_round.RECURRENT_GRAPH_PROTOCOLS:
                    unit = "weighted_reward"
                else:
                    continue
                paired, = evidence["tasks"]
                solver = paired[SOLVER]
                requests = solver["requests"]
                totals = _totals((
                    _answer_gap(task, instance, request["response"])
                    for request, instance in zip(requests, task.instances, strict=True)
                    if request["failure"] is None
                ), len(requests))
                families[task.family] = {
                    "family_version": task.family_version, "unit": unit, "scheduled": totals["expected"],
                    "available": solver["result"]["available_instances"], "measured": totals["measured"],
                    "total": totals["total"],
                    "mean": totals["total"] / totals["measured"] if totals["measured"] else None,
                }
        gaps[cohort] = families
    return gaps


def audit(report_path, *, expected_exposed=None, ledger_path=None, run_root=None, source_dir=None):
    """Audit offline evidence using optional independent exposure, journal and source inputs."""
    if (ledger_path is None) != (run_root is None):
        raise ValueError("audit the shared journal with its original run root")
    raw = report_path.read_bytes()
    report = json.loads(raw, object_pairs_hook=unique_fields)
    source = _audit_source(report, source_dir)
    exposed = [_manifest(document).sha256 for document in report["exposed"]]
    if len(set(exposed)) != len(exposed):
        raise ValueError("exposed manifests must be distinct for an audit")
    if expected_exposed is not None and (
        type(expected_exposed) not in (list, tuple) or not all(map(_digest_field, expected_exposed))
        or exposed != list(expected_exposed)
    ):
        raise ValueError("exposed manifest sequence differs from the independent expected sequence")
    exposure = {"manifest_sha256": exposed, "verification": "recorded-in-report",
                "matched_expected_sequence": expected_exposed is not None}
    if expected_exposed is not None:
        exposure["verification"] = "caller-supplied-sequence"
    ledger = None
    if ledger_path is not None:
        journal = _audit_journal(report, ledger_path, report_path.absolute().parent.name)
        exposure["draws"] = _original_draws(report, run_root, journal, exposed)
        exposure["verification"] = "journal-and-original-runs"
        ledger = {key: value for key, value in journal.items() if key != "runs"}
    evidence = replay(report)
    if ledger is not None:
        evidence["ledger"] = ledger
    evidence["report_file_sha256"] = sha256(raw).hexdigest()
    evidence["exposure"] = exposure
    evidence["source"] = source
    evidence["direct_objective_gaps"] = _direct_objective_gaps(report, _manifest(report["manifest"]))
    return evidence


def _harness_snapshot(source_dir, recorded):
    return {
        path.name: sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sorted(source_dir.glob("*.py"))
        if path.name in recorded or path.name not in STANDALONE_MODULES
    }


def _validate_harness(report):
    benchmark = report["protocol"]["benchmark"]
    if benchmark not in mixed_round.DENSE_RELATIONAL_PROTOCOLS:
        return None
    snapshot = report.get("harness")
    required = {"__init__.py", "mixed_calibration.py", "mixed_round.py", "dense_relational.py"}
    if benchmark in mixed_round.RECURRENT_GRAPH_PROTOCOLS:
        required.add("recurrent_graph.py")
    if benchmark == mixed_round.RECURRENT_PLANNING_PROTOCOL:
        required.add("recurrent_planning.py")
    if (type(snapshot) is not dict or not required <= snapshot.keys()
            or not all(type(name) is str and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.py", name)
                       and _digest_field(digest) for name, digest in snapshot.items())):
        raise ValueError("invalid recorded calibration harness snapshot")
    return snapshot


def _audit_source(report, source_dir):
    snapshot = _validate_harness(report)
    if snapshot is None:
        if source_dir is not None:
            raise ValueError("this legacy benchmark has no recorded harness source pin")
        return {"verification": "legacy-no-snapshot"}
    if source_dir is not None and snapshot != _harness_snapshot(source_dir / "rwsp", snapshot):
        raise ValueError("recorded harness differs from the supplied source directory")
    return {"verification": "recorded-snapshot" if source_dir is None else "matched-source-directory",
            "harness_sha256": _harness_digest(snapshot)}


def _harness_digest(snapshot):
    return sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()


def _release_journal(ledger_path):
    if not ledger_path.is_file():
        raise ValueError("the shared spend journal is missing")
    calibration_cap = mixed_release.calibration._calibration_cap(mixed_release.BENCHMARK)
    with SpendLedger(ledger_path, calibration_cap=calibration_cap) as ledger:
        mixed_release._locked_prefix(ledger)
        ledger.stream.seek(0)
        raw = ledger.stream.read()
        prefix = mixed_release.JOURNAL_PREFIX
        return {
            "sha256": sha256(raw).hexdigest(), "size_bytes": len(raw), "records": len(ledger.rows),
            "preregistered_prefix": dict(prefix),
        }, ledger.rows[prefix["records"]:]


def _release_requests(rows, start, expected_model):
    requests = []
    pending = None
    model = mixed_release.calibration.ASTRA
    rates = model.rates
    for index, row in enumerate(rows, start + 1):
        kind = row["event"]
        if pending is not None and (kind != "returned" or any(
            row[key] != value for key, value in pending.items() if key != "event"
        )):
            raise ValueError("release journal settlement does not match the preceding reservation")
        request = {key: row[key] for key in ("sequence", "label", "mode", "model", "request_input_sha256",
                                               "input_token_bound", "output_token_bound", "reserved_microusd")}
        input_bound, output_bound = request["input_token_bound"], request["output_token_bound"]
        if (row["provider"] != model.provider or request["model"] != model.model
                or request["mode"] not in ("construction", WEIGHTS, SOLVER)
                or not _digest_field(request["request_input_sha256"])
                or any(type(bound) is not int or bound <= 0 for bound in (input_bound, output_bound))
                or tuple(row["rates_usd_per_million"]) != rates or tuple(row["guard_rates_usd_per_million"]) != rates
                or request["reserved_microusd"] != input_bound * rates[0] + output_bound * rates[1]):
            raise ValueError("release journal reservation differs from the pinned model or token bounds")
        request.update(journal_record=index, status=kind, failure=row.get("failure"))
        if kind == "reserved":
            pending = row
            request["status"] = "outstanding_reservation"
        elif kind == "returned":
            if pending is None:
                raise ValueError("release journal settlement has no preceding reservation")
            requests.pop()
            request["reservation_record"] = index - 1
            pending = None
            input_tokens, output_tokens = row.get("input_tokens"), row.get("output_tokens")
            if input_tokens is None and output_tokens is None:
                input_exceeded = output_exceeded = None
                spend = None
            elif all(type(tokens) is int and tokens >= 0 for tokens in (input_tokens, output_tokens)):
                input_exceeded = input_tokens > input_bound
                output_exceeded = output_tokens > output_bound
                spend = input_tokens * rates[0] + output_tokens * rates[1]
            else:
                raise ValueError("release journal has invalid token usage")
            if (row["billed_microusd"], row["guarded_microusd"]) != (spend, spend):
                raise ValueError("release journal settlement differs from measured token usage")
            exceeded = row.get("token_reservation_exceeded")
            if exceeded is not bool(input_exceeded or output_exceeded):
                raise ValueError("release journal token reservation flag differs from measured usage")
            feeds_constructor = (row["mode"] == "construction" and row.get("http_status") == 200
                                 and row.get("failure") is None and row.get("provider_status") in ("completed", "incomplete"))
            request.update(
                provider_status=row.get("provider_status"), http_status=row.get("http_status"),
                incomplete_details=row.get("incomplete_details"), billed_microusd=spend, guarded_microusd=spend,
                input_tokens=input_tokens, output_tokens=output_tokens, input_token_reservation_exceeded=input_exceeded,
                output_token_reservation_exceeded=output_exceeded, token_reservation_exceeded=exceeded,
                feeds_constructor=feeds_constructor, returned_model=row.get("returned_model"),
                exact_returned_model=(row.get("returned_model") == expected_model) if feeds_constructor else None,
            )
        requests.append(request)
    return requests


def _release_attempt(directory, attempt_id, requests, rows, construction_closed):
    audit_path = directory / f"{attempt_id}.json"
    artifact_path = directory / f"frozen-{attempt_id}.json"
    recorded_audit = audit_path.is_file()
    recorded_artifact = artifact_path.is_file()
    outstanding = any(request["status"] == "outstanding_reservation" for request in requests)
    if (recorded_artifact and not recorded_audit) or (recorded_audit and (outstanding or not requests)):
        raise ValueError(f"orphan construction receipt for {directory.name}/{attempt_id}")
    audit = _read(audit_path) if recorded_audit else None
    if recorded_audit and not construction_closed:
        release = mixed_release
        calibration = release.calibration
        model, budget = calibration.ASTRA, calibration.GENEROUS
        recording = release._RecordedRequests(row for row in rows if row["event"] != "reserved")
        config = calibration._config(model, budget, release.BENCHMARK)
        attempt = mixed_round.close_attempt(calibration._constructor(recording, model, budget, attempt_id),
                                            config, release.BENCHMARK)
        recording.finish()
        if not _same_json(normalize_elapsed(audit, preserve_submissions=True),
                          normalize_elapsed(attempt.audit_document(), preserve_submissions=True)):
            raise ValueError(f"interrupted construction audit differs from the journal for {attempt_id}")
        if recorded_artifact and artifact_path.read_bytes() != attempt.artifact:
            raise ValueError(f"interrupted frozen artifact differs from the journal for {attempt_id}")
    if recorded_audit:
        status = "audit_recorded"
    elif outstanding:
        status = "outstanding_reservation"
    else:
        status = "interrupted" if requests else "not_started"
    responses = [request for request in requests if request.get("feeds_constructor")]
    within_bounds = None
    if any(response["token_reservation_exceeded"] for response in responses):
        within_bounds = False
    elif responses and all(response["input_tokens"] is not None for response in responses):
        within_bounds = True
    return {
        "attempt_id": attempt_id, "status": status, "requests": requests,
        "construction_failure": audit["failure"] if audit is not None else None,
        "all_construction_responses_match_returned_model": all(response["exact_returned_model"] for response in responses)
        if responses else None,
        "all_construction_responses_within_token_reservations": within_bounds,
        "audit_sha256": _receipt_digest(audit_path), "frozen_artifact_sha256": _receipt_digest(artifact_path),
    }


def _receipt_digest(path):
    if path.exists() and not path.is_file():
        raise ValueError(f"release receipt is not a file: {path.parent.name}/{path.name}")
    return sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _release_direct_slots(manifest, recorded, expected):
    selected = mixed_release.calibration._selected_direct_tasks(manifest)
    schedule = []
    cohort = mixed_release.COHORT
    for task in manifest.tasks:
        if task.task_id not in selected:
            continue
        schedule.append((WEIGHTS, f"{cohort}:{WEIGHTS}:{task.task_id}"))
        schedule.extend((SOLVER, f"{cohort}:{SOLVER}:{task.task_id}:{instance.instance_id}")
                        for instance in task.instances)
    if len(schedule) != expected or [(entry["mode"], entry["label"]) for entry in recorded] != schedule[:len(recorded)]:
        raise ValueError("direct requests do not follow the archived release manifest schedule")
    return recorded + [{"mode": mode, "label": label, "status": "not_started"}
                       for mode, label in schedule[len(recorded):]]


def _release_round(directory, scheduled, official, rows, start, expected_model):
    receipts = {name: _receipt_digest(directory / name) for name in ("closed.json", "draws.jsonl", "manifest.json")}
    closed, drawn, manifest = (receipts[name] is not None for name in receipts)
    if (manifest and not drawn) or (drawn and not closed):
        raise ValueError(f"orphan release draw or manifest receipt for {directory.name}")
    if rows and not directory.is_dir():
        raise ValueError(f"orphan release journal activity for {directory.name}")

    requests = _release_requests(rows, start, expected_model)
    calibration = mixed_release.calibration
    output_bounds = {"construction": calibration.GENEROUS.output_tokens, **calibration.DIRECT_TOKENS}
    if any(request["output_token_bound"] != output_bounds[request["mode"]] for request in requests):
        raise ValueError(f"recorded output reservation differs from the release schedule for {directory.name}")
    attempts = scheduled["attempt_ids"]
    construction = [request for request in requests if request["mode"] == "construction"]
    direct = [request for request in requests if request["mode"] != "construction"]
    order = [request["label"] for request in construction]
    slots_started = [label for label, _ in groupby(order)]
    if (slots_started != attempts[:len(slots_started)] or any(
        order.count(attempt_id) > calibration.GENEROUS.actions for attempt_id in attempts
    )):
        raise ValueError(f"interrupted construction requests differ from the scheduled slots for {directory.name}")
    if direct and not manifest:
        raise ValueError(f"orphan direct requests before a release manifest for {directory.name}")
    if closed:
        end = _read(directory / "closed.json")["journal_records"]
        if (type(end) is not int or not start < end <= start + len(rows)
                or any(request["journal_record"] > end or request["status"] == "outstanding_reservation"
                       for request in construction)
                or any(request.get("reservation_record", request["journal_record"]) <= end for request in direct)):
            raise ValueError(f"orphan or out-of-order construction closure for {directory.name}")

    slot_evidence = []
    for attempt_id in attempts:
        slot = _release_attempt(directory, attempt_id, [request for request in construction if request["label"] == attempt_id],
                                [row for row in rows if row["mode"] == "construction" and row["label"] == attempt_id], closed)
        if slot["status"] != "not_started" and slot_evidence and slot_evidence[-1]["status"] != "audit_recorded":
            raise ValueError(f"later construction slot started without the earlier audit for {directory.name}")
        slot_evidence.append(slot)

    gaps = None
    direct_count = scheduled["direct_requests"]
    if official is not None:
        report = _read(directory / "round.json")
        suite = _manifest(report["manifest"])
        gaps = _direct_objective_gaps(report, suite)[mixed_release.COHORT]
        direct = _release_direct_slots(suite, direct, direct_count)
    elif manifest:
        direct = _release_direct_slots(_manifest(_read(directory / "manifest.json")), direct, direct_count)
    return {
        "run_id": scheduled["run_id"], "status": "complete" if official is not None else
        ("interrupted" if directory.is_dir() else "not_started"),
        "first_journal_record": start + 1 if rows else None, "last_journal_record": start + len(rows) if rows else None,
        "receipt_sha256": receipts, "attempts": slot_evidence,
        "direct_scheduled_requests": direct_count, "direct_requests": direct,
        "direct_objective_gaps": gaps,
    }


def _release_interruption(output, official, journal):
    path = output / "interrupted.json"
    digest = _receipt_digest(path)
    if digest is None:
        return None
    receipt = _read(path)
    completed = [round_["run_id"] for round_ in official["rounds"]]
    recorded = receipt["completed_rounds"]
    if (receipt.keys() != {"error_type", "completed_rounds", "journal_records", "spend"}
            or (output / "release.json").exists() or recorded not in (completed, completed[:-1])
            or type(receipt["journal_records"]) is not int or receipt["journal_records"] != journal["records"]
            or not _same_json(receipt["spend"], official["spend"])
            or type(receipt["error_type"]) is not str or not receipt["error_type"].isidentifier()):
        raise ValueError("interruption receipt differs from the release journal or completed rounds")
    return {"sha256": digest, **receipt}


def audit_release(output, ledger_path, registration_path, calibration_path):
    """Replay the official release and report supplemental diagnostics from the same evidence."""
    before, _ = _release_journal(ledger_path)
    official = mixed_release.replay(output, ledger_path, registration_path, calibration_path)
    journal, rows = _release_journal(ledger_path)
    if journal != before:
        raise ValueError("shared release journal changed during offline replay")
    raw_plan = (output / "plan.json").read_bytes()
    if sha256(raw_plan).hexdigest() != official["plan_sha256"]:
        raise ValueError("release plan changed during offline replay")
    plan = json.loads(raw_plan, object_pairs_hook=unique_fields)
    expected_model = plan["gates"][mixed_release.calibration.ASTRA.model]["returned_model"]
    completed = {round_["run_id"]: round_ for round_ in official["rounds"]}
    start = journal["preregistered_prefix"]["records"]
    rounds, narrowed = [], []
    for index, slot in enumerate(plan["schedule"], 1):
        run_id = slot["run_id"]
        current = [row for row in rows if row["run"] == run_id]
        archived = completed.get(run_id)
        round_ = _release_round(output / f"round-{index}", slot, archived, current, start, expected_model)
        start += len(current)
        rounds.append(round_)
        if archived is not None:
            attempts = archived["assessment"]["attempts"]
            named = [attempt for attempt, construction in zip(attempts, round_["attempts"], strict=True)
                     if construction["all_construction_responses_match_returned_model"] is True
                     and construction["all_construction_responses_within_token_reservations"] is True]
            narrowed.append({"assessment": {"attempts": named}})
    return {"official": official, "supplemental": {
        "expected_returned_model": expected_model, "journal": journal, "rounds": rounds,
        "interruption_receipt": _release_interruption(output, official, journal),
        "headroom_uncertainty_counts_named_model": mixed_release._headroom_uncertainty(narrowed),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="calibration report or archived release directory with --release")
    parser.add_argument("--expected-exposed", type=Path, help="JSON array of manifest digests in exposure order")
    parser.add_argument("--ledger", type=Path, help="shared spend journal")
    parser.add_argument("--run-root", type=Path, help="directory containing the original journal run folders")
    parser.add_argument("--source-dir", type=Path, help="checkout containing the recorded rwsp source tree")
    parser.add_argument("--release", action="store_true", help="audit an archived release directory")
    parser.add_argument("--registration", type=Path, help="original release preregistration")
    parser.add_argument("--calibration-report", type=Path, help="original calibration report pinned by the release")
    args = parser.parse_args()
    try:
        if args.release:
            if None in (args.ledger, args.registration, args.calibration_report):
                raise ValueError("release audit requires --ledger, --registration and --calibration-report")
            if any((args.expected_exposed, args.run_root, args.source_dir)):
                raise ValueError("calibration audit options cannot be used in release mode")
            print(json.dumps(audit_release(args.report, args.ledger, args.registration, args.calibration_report)))
            return 0
        if args.registration is not None or args.calibration_report is not None:
            raise ValueError("--registration and --calibration-report require --release")
        expected = _read(args.expected_exposed) if args.expected_exposed is not None else None
        if args.expected_exposed is not None and type(expected) is not list:
            raise ValueError("expected exposed manifests must be a JSON array of SHA-256 digests")
        print(json.dumps(audit(args.report, expected_exposed=expected, ledger_path=args.ledger,
                               run_root=args.run_root, source_dir=args.source_dir)))
    except (KeyError, OSError, RecursionError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
