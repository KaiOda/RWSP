"""Audit recorded mixed calibration evidence without provider access."""

import argparse
import json
import re
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from . import hard_planning, mixed_round, planning, recurrent_graph
from .calibration_requests import SpendLedger
from .direct import SOLVER, WEIGHTS
from .mixed_calibration import _manifest, _read, _same_json, replay, verify_ledger
from .neural import unique_fields
from .pilot import _parse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected-exposed", type=Path, help="JSON array of manifest digests in exposure order")
    parser.add_argument("--ledger", type=Path, help="shared spend journal")
    parser.add_argument("--run-root", type=Path, help="directory containing the original journal run folders")
    parser.add_argument("--source-dir", type=Path, help="checkout containing the recorded rwsp source tree")
    args = parser.parse_args()
    try:
        expected = _read(args.expected_exposed) if args.expected_exposed is not None else None
        if args.expected_exposed is not None and type(expected) is not list:
            raise ValueError("expected exposed manifests must be a JSON array of SHA-256 digests")
        print(json.dumps(audit(args.report, expected_exposed=expected, ledger_path=args.ledger,
                               run_root=args.run_root, source_dir=args.source_dir)))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
