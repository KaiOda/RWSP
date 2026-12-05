"""Export original, unrepaired learning outcomes from the published v2 evidence.

Usage: python tools/import_learning.py PATH_TO_RWSP_V2_RELEASE
The public Page consumes data/learning.json. Regeneration needs only Python's
standard library and the public tag rwsp-v2-research-cycle.
"""

import argparse
import hashlib
import json
from pathlib import Path

COMMIT = "08f7834f91c4d9613a682d76bf8d36234dc46737"
MANIFEST_SHA = "6f56800cc17a5a79dd2f2594cb843866df31b3e5cd6df9bc1cc1c5f69aa7046d"
BASE = f"https://github.com/KaiOda/RWSP/blob/{COMMIT}"
MODELS = {"gpt-6.2-sol": "sol", "gpt-6-luna": "luna"}
REASONS = {
    "admitted": None,
    "incomplete": "Output truncated at the construction token limit",
    "invalid_source": "Invalid submitted Python source",
    "failed": "Provider error with unverifiable terminal usage",
    "stopped_before_dispatch": "Unsent after the registered provider stop",
}


def measure(summary):
    """Represent a full endpoint, never substituting its finite-case subset."""
    value, interval = None, None
    if summary["missing_or_indeterminate"] == 0:
        if summary["finite"] == summary["scheduled"]:
            value, interval = summary["finite_mean"], summary["finite_mean_interval95"]
        elif summary["positive_infinite"] and not summary["negative_infinite"]:
            value = "Infinity"
        elif summary["negative_infinite"] and not summary["positive_infinite"]:
            value = "-Infinity"
    return {"value": value, "interval": interval}


def construction(case, protocol):
    attempt = int(case["slot"].split("/")[1])
    model = MODELS[case["model"]]
    status = case["admission"]
    usd = case["settled_nusd"]
    if not case["dispatched"]:
        usd = 0
    row = {
        "id": f"{protocol}-{model}-{case['role']}-{attempt}",
        "protocol": protocol,
        "model": model,
        "representation": case["role"].title(),
        "attempt": attempt,
        "status": status,
        "reason": REASONS[status],
        "dispatched": case["dispatched"],
        "exact": None,
        "loss": None,
        "regret": None,
        "interval": None,
        "bytes": None,
        "latency": None,
        "memory": None,
        "cost": None if usd is None else usd / 1e9,
        "held": case["held_nusd"] / 1e9,
        "tokens": case["construction_tokens"],
        "streamCurve": [],
        "probeCurve": [],
    }
    if case["behavior"] is None:
        return row
    behavior = case["behavior"]
    cumulative = behavior["cumulative_distributions"]
    resources = case["resources"]
    prep = resources["preparation"]
    scored = measure(cumulative["bits"])
    assert scored["value"] == behavior["stream_bits_per_episode"]
    return {
        **row,
        "exact": (behavior["stream_exact"] == 640
                  and behavior["probe_exact"] == behavior["masked_exact"] == 3840),
        "loss": scored["value"],
        "interval": scored["interval"],
        "regret": measure(cumulative["kl"])["value"],
        "realizedExcess": measure(cumulative["excess"])["value"],
        "streamValid": behavior["stream_valid"],
        "streamExact": behavior["stream_exact"],
        "probeValid": behavior["probe_valid"],
        "probeExact": behavior["probe_exact"],
        "maskedValid": behavior["masked_valid"],
        "maskedExact": behavior["masked_exact"],
        "streamCurve": [measure(item) for item in behavior["stream_curve"]],
        "probeCurve": [measure(item) for item in behavior["focal_probe_curve"]],
        "maskGains": {key: measure(v) for key, v in behavior["focal_mask_gains"].items()},
        "bytes": prep["artifact_bytes"],
        "generatorBytes": resources["generator_bytes"],
        "latency": resources["timing_by_endpoint"]["stream"]["median_ns"] / 1e6,
        "memory": resources["close_job_peak_commit_bytes"],
        "prepMs": prep["setup_ns"] / 1e6,
        "compileMs": prep["compile_ns"] / 1e6,
        "loadMs": prep["load_ns"] / 1e6,
        "compiledBytes": prep.get("compiled_wasm_bytes"),
        "compiledInstructionContainerBytes": prep.get("compiled_instruction_container_bytes"),
        "compiledOperandBytes": prep.get("compiled_operand_integer_bytes"),
    }


def export(release):
    raw = (release / "SHA256.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unrecognized public v2 release manifest")
    manifest = json.loads(raw)

    def read(path):
        raw = (release / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest[path]:
            raise ValueError(f"Evidence digest mismatch for {path}")
        return json.loads(raw)

    rows, protocols = [], {}
    comparisons = read("docs/results/learn-late-r2/round-comparisons.json")
    for index, cohort in enumerate(comparisons, start=1):
        protocol = f"learn-r{index}"
        folder = f"docs/results/learn-late-r{index}"
        replay = read(f"{folder}/independent-replay.json")
        evidence = read(f"{folder}/behavior.json")
        round_rows = [construction(case, protocol) for case in cohort["cases"]]
        assert len(round_rows) == 12
        assert sum(r["exact"] is True for r in round_rows) == (7 if index == 1 else 4)
        assert sum(r["exact"] is not None for r in round_rows) == (10 if index == 1 else 5)
        rows.extend(round_rows)
        cells = []
        for key, cell in cohort["enrollment"]["cells"].items():
            model, role = key.split("/")
            cells.append({"model": MODELS[model], "representation": role.title(),
                          "scheduled": cell["counts"]["scheduled"], "admitted": cell["counts"]["admitted"],
                          "exactStream": cell["counts"]["exact_stream"],
                          "interval": cell["exact_stream_yield_interval95"]})
        controls = {}
        for key in ("exact", "compatible", "prior", "memorization", "organizer_executable", "organizer_neural"):
            arm = evidence["arms"][key]
            controls[key] = {
                "streamCurve": [measure(s["eligible_bits"]) for s in arm["stream_curve"]],
                "probeCurve": [measure(s["eligible_bits"]) for s in arm["probe_curves"]["5"]],
                "loss": arm["cumulative_bits_per_episode"],
            }
        protocols[protocol] = {
            "name": cohort["enrollment"]["study"],
            "source": f"{BASE}/{folder}/README.md",
            "evidence": f"{BASE}/{folder}/behavior.json",
            "date": replay["verified_utc"][:10],
            "dateKind": "Independent replay (UTC)",
            "episodes": cohort["episodes"], "sampledAssignments": cohort["sampled_assignments"],
            "bankAssignments": replay["disclosed_assignments"],
            "controls": controls, "cells": cells, "intervalMethod": evidence["interval_method"],
        }
    assert len({r["id"] for r in rows}) == 24
    return {
        "schemaVersion": 1, "releaseCommit": COMMIT,
        "source": f"{BASE}/docs/results/learn-late-r2/round-comparisons.json",
        "units": {
            "loss": "Cumulative predict-before-reveal stream bits per episode",
            "regret": "Expected Bayesian KL regret in bits per episode",
            "interval": "Original 95% interval across episodes for a frozen learner",
            "streamCurve": "Mean bits at each of five distinct stream queries",
            "probeCurve": "Withheld AB(6) loss in bits after zero through five reveals",
            "bytes": "Serialized learner bytes including bank-specific tables",
            "latency": "Median warm stream dispatch in milliseconds",
            "memory": "Peak service job commit in bytes",
            "cost": "Settled construction USD (null if unresolved)",
            "tokens": "Original input, output and reasoning counts; reasoning is part of output",
        },
        "protocols": protocols, "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "learning.json")
    args = parser.parse_args()
    data = export(args.release)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
