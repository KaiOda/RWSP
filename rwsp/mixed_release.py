"""Run and verify the two-round preregistered mixed v7 release evaluation."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from secrets import randbits

from . import candidate_controls, mixed_calibration as calibration, mixed_hypernetwork, mixed_report, mixed_round
from .calibration_requests import GuardedRequests, SpendLedger
from .construction import Usage
from .direct import SOLVER, WEIGHTS
from .replay import normalize_elapsed

PROTOCOL = "rwsp-mixed-release-v1"
BENCHMARK = mixed_round.RECURRENT_PLANNING_PROTOCOL
COHORT = f"{calibration.ASTRA.model}:{calibration.GENEROUS.name}"
REGISTRATION_SHA256 = "c72fd841df6cdccd5906f41554f8e0174080b12c7833a54cf40ba83ba6e56bf8"
CALIBRATION_SHA256 = "37004b242d5c649c61f4e0a4613b2b9ad5343d1c09327e4032745de5420eb4ee"
JOURNAL_PREFIX = {
    "size_bytes": 526133, "records": 368,
    "sha256": "d663b1bad09b430c41caafebdd2795d6f5a895e4b48f665ea6702364a259df5d",
}


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("ascii")


def _hash(data):
    return sha256(data).hexdigest()


def _pinned_json(path, expected, label):
    data = path.read_bytes()
    if _hash(data) != expected:
        raise ValueError(f"{label} file digest differs from the preregistered evidence")
    return json.loads(data, object_pairs_hook=calibration.unique_fields)


def _source_digest(path):
    return _hash(path.read_bytes().replace(b"\r\n", b"\n"))


def _inputs(registration_path, calibration_path, ledger_path):
    registration = _pinned_json(registration_path, REGISTRATION_SHA256, "registration")
    report = _pinned_json(calibration_path, CALIBRATION_SHA256, "calibration report")
    protocol = calibration._protocol((calibration.ASTRA,), (calibration.GENEROUS,), "release", BENCHMARK)
    if (registration["protocol"] != calibration.RELEASE_PROTOCOL or registration["cohorts"] != json.loads(_json(protocol))
            or registration["benchmark"] != BENCHMARK
            or registration["harness"] != report["harness"]
            or _hash(_json(registration["harness"])) != registration["harness_sha256"]
            or _hash(_json(report)) != registration["calibration_report_sha256"]):
        raise ValueError("inconsistent release registration or calibration evidence")
    source = Path(__file__).resolve()
    if any(_source_digest(source.with_name(name)) != expected for name, expected in registration["harness"].items()):
        raise ValueError("evaluator source differs from the pinned calibration files")
    exposed = tuple(calibration._manifest(document) for document in (*report["exposed"], report["manifest"]))
    if [manifest.sha256 for manifest in exposed] != registration["exposed_manifest_digests"]:
        raise ValueError("exposed manifests differ from the preregistration")
    with ledger_path.open("rb") as stream:
        if _hash(stream.read(JOURNAL_PREFIX["size_bytes"])) != JOURNAL_PREFIX["sha256"]:
            raise ValueError("shared journal prefix differs from preregistered calibration evidence")
    calibration.verify_ledger(report, ledger_path, registration["calibration_run_id"])
    return registration, exposed


def _attempt_ids():
    return [f"{calibration.ASTRA.model}-{calibration.GENEROUS.name}-{index}" for index in (1, 2)]


def _round_ids(output):
    return [f"{output.name}-round-{index}" for index in (1, 2)]


def _plan(output, registration):
    return {
        "protocol": PROTOCOL, "run_id": output.name,
        "registration_sha256": REGISTRATION_SHA256, "calibration_raw_report_sha256": CALIBRATION_SHA256,
        "calibration_report_sha256": registration["calibration_report_sha256"],
        "journal_prefix": JOURNAL_PREFIX, "harness_sha256": registration["harness_sha256"],
        "orchestrator_sha256": _source_digest(Path(__file__)),
        "cohorts": registration["cohorts"], "gates": registration["gates"],
        "exposed_manifest_digests": registration["exposed_manifest_digests"],
        "draw": registration["draw"], "scoring": registration["scoring"],
        "schedule": [{"run_id": run_id, "attempt_ids": _attempt_ids(), "direct_attempt": _attempt_ids()[0],
                      "direct_tasks": 3, "direct_requests": 3 * (1 + registration["instances_per_task"])}
                     for run_id in _round_ids(output)],
    }


def _locked_prefix(ledger):
    ledger.stream.seek(0)
    prefix = ledger.stream.read(JOURNAL_PREFIX["size_bytes"])
    if _hash(prefix) != JOURNAL_PREFIX["sha256"] or len(ledger.rows) < JOURNAL_PREFIX["records"]:
        raise ValueError("shared journal changed before lock acquisition")
    ledger.stream.seek(0, os.SEEK_END)


def _fresh_ledger(ledger):
    _locked_prefix(ledger)
    if len(ledger.rows) != JOURNAL_PREFIX["records"]:
        raise ValueError("the preregistered release already has activity in this journal")


def preview(output, ledger_path, registration_path, calibration_path):
    """Validate the frozen inputs and describe the schedule without calls or draws."""
    registration, _ = _inputs(registration_path, calibration_path, ledger_path)
    if output.exists() or not output.parent.is_dir():
        raise ValueError("choose a fresh output directory with an existing parent")
    with SpendLedger(ledger_path, calibration_cap=registration["cohorts"]["calibration_cap_microusd"]) as ledger:
        _fresh_ledger(ledger)
        spend = ledger.summary()
    schedule = calibration._dry_run((calibration.ASTRA,), (calibration.GENEROUS,), BENCHMARK)
    return {
        "plan": _plan(output, registration), "spend_before_release": spend,
        "remaining_microusd": spend["spend_cap_microusd"] - spend["guarded_microusd"],
        "first_round_attempt_reservations": schedule["ordered_attempts"],
        "total_construction_output_ceiling_microusd": 2 * schedule["all_construction_output_ceiling_microusd"],
    }


def _write(path, value):
    _write_bytes(path, _json(value) + b"\n")


def _write_bytes(path, data):
    with path.open("xb") as stream:
        _sync(stream, data)


def _sync(stream, data):
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())


def _draw(exposed, draw_policy, next_seed):
    first_diagnostic, last_diagnostic = draw_policy["diagnostic_seeds_excluded"]
    for _ in range(draw_policy["limit"]):
        seed = next_seed()
        if type(seed) is not int or not 0 <= seed < 2**128:
            raise ValueError("draw source must supply an unsigned 128-bit seed")
        if first_diagnostic <= seed <= last_diagnostic:
            continue
        manifest = mixed_round.draw_mixed_manifest(seed, protocol=BENCHMARK)
        try:
            mixed_round.validate_disjoint_manifest(manifest, exposed)
        except ValueError:
            continue
        return manifest
    raise ValueError("no eligible release manifest within the preregistered draw limit")


def _freeze_round(directory, requests, exposed, registration, trained, seed_source, notify):
    directory.mkdir()
    model, budget = calibration.ASTRA, calibration.GENEROUS
    config = calibration._config(model, budget, BENCHMARK)
    attempts = {}
    audit_digests = {}
    for attempt_id in _attempt_ids():
        attempt = mixed_round.close_attempt(calibration._constructor(requests, model, budget, attempt_id), config, BENCHMARK)
        attempts[attempt_id] = attempt
        audit_path = directory / f"{attempt_id}.json"
        _write(audit_path, attempt.audit_document())
        audit_digests[attempt_id] = _hash(audit_path.read_bytes())
        if attempt.artifact is not None:
            _write_bytes(directory / f"frozen-{attempt_id}.json", attempt.artifact)
        notify(f"{directory.name}/{attempt_id}: {attempt.failure or 'frozen'}")

    _write(directory / "closed.json", {
        "attempt_audits_sha256": audit_digests, "journal_records": len(requests.ledger.rows),
    })
    with (directory / "draws.jsonl").open("xb") as stream:
        def next_seed():
            seed = seed_source(128)
            _sync(stream, _json(seed) + b"\n")
            return seed

        manifest = _draw(exposed, registration["draw"], next_seed)
    _write(directory / "manifest.json", manifest.document())
    notify(f"{directory.name}: constructions closed and shared manifest drawn")
    recursive = mixed_round.score_attempts(attempts, manifest)
    _write(directory / "recursive.json", recursive)
    controls = candidate_controls.run_round(seed=manifest.seed, protocol=BENCHMARK)
    admission = candidate_controls._summary(controls)
    _write(directory / "controls.json", controls)
    fitted = mixed_hypernetwork.score_fit(trained, manifest)
    _write(directory / "hypernetwork.json", fitted)

    selected = calibration._selected_direct_tasks(manifest)
    first = _attempt_ids()[0]
    comparisons = {COHORT: {first: mixed_report.run_direct_comparison(
        recursive, first, calibration._direct_session(requests, model, COHORT), task_ids=selected,
        paired_families=mixed_report.CANDIDATE_DIRECT_PAIRINGS,
    )}}
    report = {
        "protocol": registration["cohorts"], "harness": registration["harness"],
        "manifest": manifest.document(), "manifest_sha256": manifest.sha256,
        "exposed": [suite.document() for suite in exposed], "cohorts": {COHORT: recursive},
        "controls": controls, "hypernetwork": fitted, "admission": admission, "direct_task_ids": selected,
        "comparisons": comparisons, "spend": requests.ledger.summary(),
    }
    report["assessment"] = calibration._assessment(report)
    _write(directory / "round.json", report)
    return manifest


def run_release(output, ledger_path, registration_path, calibration_path, send, *, seed_source=randbits, notify=print):
    """Run the pinned schedule in a new directory using the shared release spend guard."""
    registration, exposed = _inputs(registration_path, calibration_path, ledger_path)
    plan = _plan(output, registration)
    completed = []
    with SpendLedger(ledger_path, calibration_cap=plan["cohorts"]["calibration_cap_microusd"]) as ledger:
        _fresh_ledger(ledger)
        output.mkdir()
        _write(output / "plan.json", plan)
        try:
            trained = mixed_hypernetwork.fit_mixed_hypernetwork(protocol=BENCHMARK)
            _write_bytes(output / "frozen-hypernetwork.json", trained.artifact)
            requests = GuardedRequests(ledger, send, run_id=None, phase="release", notify=notify)
            for index, entry in enumerate(plan["schedule"], 1):
                requests.run_id = entry["run_id"]
                manifest = _freeze_round(output / f"round-{index}", requests, exposed, registration,
                                         trained, seed_source, notify)
                completed.append(requests.run_id)
                exposed += (manifest,)
        except BaseException as error:
            _write(output / "interrupted.json", {
                "error_type": type(error).__name__, "completed_rounds": completed,
                "journal_records": len(ledger.rows), "spend": ledger.summary(),
            })
            raise
    report = replay(output, ledger_path, registration_path, calibration_path)
    _write(output / "release.json", report)
    return report


def assess_round(assessment, admission, constructor_requests, gate):
    """Classify coverage and behavioral evidence under the preregistered model gate."""
    attempts = []
    for attempt in assessment["attempts"]:
        requests = constructor_requests[attempt["attempt_id"]]
        returned = [row.get("returned_model") for row in requests if row.get("provider_status") == "completed"]
        terminal = requests[-1] if requests else {}
        completed = terminal.get("provider_status") == "completed" and bool(terminal.get("output_tokens"))
        matched = completed and set(returned) == {gate["returned_model"]}
        valid = len(attempt["valid_specialist_tasks"]) == gate["tasks_per_attempt"]
        exact, misses = len(attempt["exact_tasks"]), len(attempt["behavioral_misses"])
        reasons = []
        if not matched:
            reasons.append("unconfirmed_or_different_returned_model")
        if not valid:
            reasons.append("incomplete_valid_specialist_coverage")
        if exact < gate["minimum_exact_tasks_per_valid_attempt"]:
            reasons.append("exact_task_count_below_gate")
        if misses < gate["minimum_behavioral_misses_per_valid_attempt"]:
            reasons.append("behavioral_miss_count_below_gate")
        attempts.append({
            **attempt, "completed_provider_construction": completed, "completed_returned_models": returned,
            "fully_valid": valid, "gate_failures": reasons, "meets_gate": not reasons,
        })
    qualifying = sum(row["meets_gate"] for row in attempts)
    return {
        "passed": admission["admitted"] and qualifying >= gate["minimum_valid_attempts_per_round"],
        "controls_admitted": admission["admitted"], "finding": assessment["finding"], "attempts": attempts,
        "scheduled_attempts": len(attempts), "available_attempts": sum(row["available"] for row in attempts),
        "frozen_attempts": sum(row["frozen"] for row in attempts),
        "fully_valid_attempts": sum(row["fully_valid"] for row in attempts), "gate_qualifying_attempts": qualifying,
    }


class _RecordedRequests:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.mismatch = False

    def request(self, model, label, mode, context, *, output_bound):
        row = next(self.rows, {})
        prompt = json.dumps(context, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
        if (row.get("label") != label or row.get("mode") != mode or row.get("model") != model.model
                or row.get("request_input_sha256") != _hash(prompt)
                or row.get("output_token_bound") != output_bound
                or row.get("input_token_bound") != len(prompt) + calibration.INPUT_MARGIN_TOKENS):
            self.mismatch = True
            raise ValueError("replayed request differs from the release journal")
        billed = row.get("billed_microusd")
        usage = Usage(row.get("input_tokens"), row.get("output_tokens"), None if billed is None else billed / 1_000_000)
        return row.get("output"), usage, row["failure"]

    def finish(self):
        if self.mismatch or next(self.rows, None) is not None:
            raise ValueError("release requests or their order differ from offline replay")


def _replay_closed(directory, rows, start, closure, recursive=None):
    recordings = _RecordedRequests(row for row in rows if row["event"] != "reserved")
    expected_digests = {}
    model, budget = calibration.ASTRA, calibration.GENEROUS
    config = calibration._config(model, budget, BENCHMARK)
    for index, attempt_id in enumerate(_attempt_ids()):
        attempt = mixed_round.close_attempt(calibration._constructor(recordings, model, budget, attempt_id), config, BENCHMARK)
        path = directory / f"{attempt_id}.json"
        audit = calibration._read(path)
        expected_digests[attempt_id] = _hash(path.read_bytes())
        if (not calibration._same_json(normalize_elapsed(audit, preserve_submissions=True),
                                       normalize_elapsed(attempt.audit_document(), preserve_submissions=True))
                or (recursive is not None and audit != recursive["attempts"][index]["construction"])):
            raise ValueError("construction audit differs from the release journal or round report")
        artifact = directory / f"frozen-{attempt_id}.json"
        if attempt.artifact is None:
            if artifact.exists():
                raise ValueError("unexpected artifact for an unfrozen attempt")
        elif artifact.read_bytes() != attempt.artifact:
            raise ValueError("frozen artifact differs from the construction audit")
    recordings.finish()
    if closure != {"attempt_audits_sha256": expected_digests, "journal_records": start + len(rows)}:
        raise ValueError("construction close receipt differs from the audited attempts")


def _replay_draw(directory, exposed, registration, *, has_manifest):
    with (directory / "draws.jsonl").open("rb") as stream:
        seeds = [json.loads(line) for line in stream]
    iterator = iter(seeds)
    try:
        manifest = _draw(exposed, registration["draw"], lambda: next(iterator))
    except (StopIteration, ValueError):
        if has_manifest or any(type(seed) is not int or not 0 <= seed < 2**128 for seed in seeds):
            raise ValueError("release draw transcript does not reproduce its manifest") from None
        if len(seeds) > registration["draw"]["limit"]:
            raise ValueError("release draw transcript exceeds the preregistered limit") from None
        return None
    sentinel = object()
    if next(iterator, sentinel) is not sentinel or (has_manifest and calibration._read(directory / "manifest.json") != manifest.document()):
        raise ValueError("release manifest is not the first eligible recorded seed")
    return manifest


def _verify_round(directory, current, ledger_path, rows, prefix, registration, exposed, trained_artifact):
    report = calibration._read(directory / "round.json")
    if (report["protocol"] != registration["cohorts"] or report["harness"] != registration["harness"]
            or report["exposed"] != [suite.document() for suite in exposed]):
        raise ValueError("recorded round differs from the preregistered protocol or exclusions")
    closure = calibration._read(directory / "closed.json")
    count = closure["journal_records"] - prefix
    if not 0 < count <= len(rows) or any(row["mode"] != "construction" for row in rows[:count]):
        raise ValueError("construction closure is out of order in the release journal")
    recursive = report["cohorts"][COHORT]
    _replay_closed(directory, rows[:count], prefix, closure, recursive)
    manifest = _replay_draw(directory, exposed, registration, has_manifest=True)
    if manifest.document() != report["manifest"] or manifest.sha256 != report["manifest_sha256"]:
        raise ValueError("release round report uses a different manifest from the draw transcript")
    for name, document in (("recursive", recursive), ("controls", report["controls"]), ("hypernetwork", report["hypernetwork"])):
        if calibration._read(directory / f"{name}.json") != document:
            raise ValueError(f"round {name} file differs from the round report")
    if report["hypernetwork"]["methods"]["fitted_hypernetwork"]["artifact"].encode("ascii") != trained_artifact:
        raise ValueError("fitted hypernetwork differs from the pre-draw freeze")

    journal = calibration.verify_ledger(report, ledger_path, current)
    requests = _RecordedRequests(row for row in rows[count:] if row["event"] != "reserved")
    first = _attempt_ids()[0]
    comparisons = mixed_report.run_direct_comparison(
        recursive, first, calibration._direct_session(requests, calibration.ASTRA, COHORT),
        task_ids=report["direct_task_ids"], paired_families=mixed_report.CANDIDATE_DIRECT_PAIRINGS,
    )
    requests.finish()
    saved_comparisons = report["comparisons"][COHORT][first]
    for task_id in report["direct_task_ids"]:
        replayed_task, = comparisons[task_id]["tasks"]
        saved_task, = saved_comparisons[task_id]["tasks"]
        for method in (WEIGHTS, SOLVER):
            if not calibration._same_json(normalize_elapsed(replayed_task[method]["requests"]),
                                          normalize_elapsed(saved_task[method]["requests"])):
                raise ValueError("direct request results differ from the release journal")
    # The pinned behavioral replay accepts calibration documents. The spend verifier sees release.
    semantic = calibration.replay({**report, "protocol": {**report["protocol"], "phase": "calibration"}})
    gate = registration["gates"][calibration.ASTRA.model]
    assessment = assess_round(semantic["assessment"][COHORT], semantic["admission"], journal["constructor_requests"], gate)
    return manifest, {
        "run_id": current, "manifest_sha256": manifest.sha256, "assessment": assessment,
        "admission": semantic["admission"], "fitted_and_standalone": semantic["trained"]["scores"],
        "direct_task_ids": report["direct_task_ids"], "requests": journal["request_statuses"], "spend": journal["spend"],
        "journal_outcomes": {kind: sum(row["event"] == kind for row in rows) for kind in ("reserved", "returned", "skipped")},
    }, {"budget_profile": COHORT, "recursive": recursive, "comparisons": report["comparisons"][COHORT]}


def _headroom_uncertainty(rounds):
    result = {}
    for metric in ("exact_tasks", "behavioral_misses"):
        by_round = [[len(row[metric]) for row in round_["assessment"]["attempts"] if row["fully_valid"]] for round_ in rounds]
        result[metric] = {
            "independent_fully_valid_attempts": mixed_report._distribution(value for values in by_round for value in values),
            "round_means": mixed_report._distribution(sum(values) / len(values) for values in by_round if values),
        }
    return result


def replay(output, ledger_path, registration_path, calibration_path):
    """Verify the saved release rounds and ledger offline, or report incomplete coverage."""
    registration, exposed = _inputs(registration_path, calibration_path, ledger_path)
    plan = _plan(output, registration)
    if not calibration._same_json(calibration._read(output / "plan.json"), plan):
        raise ValueError("saved plan differs from the preregistration, schedule or orchestrator source")
    with SpendLedger(ledger_path, calibration_cap=plan["cohorts"]["calibration_cap_microusd"]) as ledger:
        _locked_prefix(ledger)
        rows = ledger.rows[JOURNAL_PREFIX["records"]:]
        spend = ledger.summary()
        outstanding = [row for row in ledger.rows if row["event"] == "reserved" and row["sequence"] not in ledger.closed]
    order = _round_ids(output)
    observed_order = list(dict.fromkeys(row.get("run") for row in rows))
    if (observed_order != order[:len(observed_order)] or any(row["phase"] != "release" for row in rows)
            or rows != [row for run_id in order for row in rows if row["run"] == run_id]):
        raise ValueError("release rounds are missing, unexpected or interleaved in the shared journal")

    rounds, sources = [], []
    prefix = JOURNAL_PREFIX["records"]
    partial = None
    fitted = output / "frozen-hypernetwork.json"
    for index, run_id in enumerate(order, 1):
        directory = output / f"round-{index}"
        current_rows = [row for row in rows if row["run"] == run_id]
        if (directory / "round.json").is_file():
            if partial is not None:
                raise ValueError("later round closed before the earlier round completed")
            manifest, summary, source = _verify_round(directory, run_id, ledger_path, current_rows, prefix,
                                                      registration, exposed, fitted.read_bytes())
            exposed += (manifest,)
            rounds.append(summary)
            sources.append(source)
        else:
            if partial is not None and (directory.exists() or current_rows):
                raise ValueError("later round started before the earlier round completed")
            if partial is None:
                partial = {"run_id": run_id, "requests_recorded": sum(row["event"] != "reserved" for row in current_rows)}
                closure_path = directory / "closed.json"
                if closure_path.is_file():
                    closure = calibration._read(closure_path)
                    count = closure["journal_records"] - prefix
                    if not 0 < count <= len(current_rows):
                        raise ValueError("interrupted round closure is out of order in the journal")
                    _replay_closed(directory, current_rows[:count], prefix, closure)
                    partial["construction_closed"] = True
                    if (directory / "draws.jsonl").is_file():
                        manifest_path = directory / "manifest.json"
                        manifest = _replay_draw(directory, exposed, registration, has_manifest=manifest_path.is_file())
                        partial["recorded_draw_sha256"] = None if manifest is None else manifest.sha256
        prefix += len(current_rows)

    complete = len(rounds) == registration["private_rounds"]
    report = {
        "protocol": PROTOCOL, "run_id": plan["run_id"], "status": "complete" if complete else "interrupted",
        "plan_sha256": _hash((output / "plan.json").read_bytes()),
        "qualified_for_release": complete and all(round_["assessment"]["passed"] for round_ in rounds),
        "rounds": rounds, "partial_round": partial, "spend": spend,
        "outstanding_reservations": [{"sequence": row["sequence"], "run_id": row.get("run"),
                                      "reserved_microusd": row["reserved_microusd"]} for row in outstanding],
        "headroom_uncertainty_counts": _headroom_uncertainty(rounds),
        "methods": mixed_report.build_report(sources, paired_families=mixed_report.CANDIDATE_DIRECT_PAIRINGS)["summary"]
        if sources else None,
    }
    saved = output / "release.json"
    if saved.is_file() and not calibration._same_json(calibration._read(saved), report):
        raise ValueError("saved release decision differs from offline replay")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "live", "replay"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--calibration-report", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = (args.output, args.ledger, args.registration, args.calibration_report)
    try:
        if args.command == "preview":
            report = preview(*paths)
        elif args.command == "live":
            report = run_release(*paths, calibration._transport(BENCHMARK))
        else:
            report = replay(*paths)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        parser.error(str(error))
    print(_json(report).decode("ascii"))
    return int(args.command == "replay" and report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
