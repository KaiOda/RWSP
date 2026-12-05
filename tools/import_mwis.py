"""Translate the public, immutable MWIS-EXEC-R1 release to the site's data schema.

Run python tools/import_mwis.py PATH_TO_PUBLIC_V2_RELEASE.
No restricted inputs, evaluation, browser dependencies or network access are needed.
"""

import argparse
import hashlib
import json
from pathlib import Path


DATA = Path("docs/results/mwis-exec-r1")
BASE = "https://github.com/KaiOda/RWSP/blob/08f7834f91c4d9613a682d76bf8d36234dc46737/"
MANIFEST_HASH = "6f56800cc17a5a79dd2f2594cb843866df31b3e5cd6df9bc1cc1c5f69aa7046d"
NAMES = {
    "all_masks": "All-mask enumeration",
    "feasible_sets": "Feasible-set enumeration",
    "highs": "HiGHS",
    "separator_dp": "Separator dynamic programming",
    "cached_direct": "Cached direct solver",
    "generated_vm": "Generated executable reference",
}


def metric(record, name, unit=1, stat="median"):
    values = record.get(name)
    return values[stat] / unit if values else None


def compile_data(root):
    manifest = (root / "SHA256.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError("Expected the published rwsp-v2-research-cycle manifest")
    files = json.loads(manifest)
    sources = {}

    def verified(name):
        path = DATA / name
        content = (root / path).read_bytes()
        if hashlib.sha256(content).hexdigest() != files[path.as_posix()]:
            raise ValueError(f"Evidence digest mismatch for {path}")
        sources[name] = BASE + path.as_posix()
        return content.decode()

    scores = json.loads(verified("construction-and-reference-scores.json"))
    resources = json.loads(verified("resource-measurements.json"))
    replay = json.loads(verified("independent-replay.json"))
    finance = json.loads(verified("financial-replay.json"))
    review = json.loads(verified("algorithm-review.json"))
    report = verified("README.md")
    size_line = next(line for line in report.splitlines() if line.startswith("| B source bytes |"))
    sizes = [int(v.strip().replace(",", "")) for v in size_line.strip("|").split("|")[1:]]
    sizes = dict(zip(["sol", "luna"], sizes, strict=True))
    by_slot = {v["slot"]: (key, v) for key, v in scores["builds"].items()}
    rows = []
    method_ids = {key: key for key in NAMES}
    for item in finance["builds"]:
        build, score = by_slot[item["slot"]]
        model = {"gpt-6.2-sol": "sol", "gpt-6-luna": "luna"}[item["model"]]
        attempt = int(item["slot"].split("/")[1])
        row_id = f"mwis-r1-{model}-exec-{attempt}"
        executing = score["b_executed"]
        stats = resources.get(build, {}).get("all", {})
        tokens = item["tokens"] or {}
        reason = {
            "admitted": None,
            "failed": "Provider server error. No artifact or usage was delivered.",
            "stopped_before_dispatch": "Scheduled construction was never sent after the dispatch stop.",
        }[item["status"]]
        if executing:
            assert review["unblinding"][build] == item["slot"]
            assert replay["builds"][build]["budgeted_successes"] == score["primary"]
            method_ids[build] = row_id
        cost = None if item["settled_nusd"] is None else item["settled_nusd"] / 1e9
        rows.append({
            "id": row_id, "protocol": "mwis-r1", "model": model, "representation": "Executable",
            "attempt": attempt, "status": {"admitted": "Executed", "failed": "Provider failure",
                "stopped_before_dispatch": "Not dispatched"}[item["status"]],
            "admitted": item["status"] == "admitted", "executing": executing,
            "reason": reason, "accuracy": score["yield_fraction"] if executing else None,
            "legalOptimal": score["primary"] if executing else None, "queries": score["scheduled"],
            "returned": score["returned"] if executing else None,
            "qualified": score["qualified"] if executing else None,
            "algorithm": review["source_and_execution_evidence"]["review_A"][build]["strategy"] if executing else None,
            "bytes": sizes[model] if executing else None,
            "latency": metric(stats, "query_wall_ns", 1e6),
            "memory": metric(stats.get("worker_memory", {}), "peak_rss", stat="max"),
            "cost": cost if item["dispatched"] else 0, "held": item["held_nusd"] / 1e9,
            "tokens": (tokens["input"] + tokens["output"]) if tokens else None,
            "inputTokens": tokens.get("input"), "outputTokens": tokens.get("output"),
            "reasoningTokens": tokens.get("reasoning"),
            "prepareMs": metric(stats, "graph_to_ready_ns", 1e6), "compileMs": metric(stats, "compile_ns", 1e6),
            "loadMs": metric(stats, "load_ns", 1e6), "teardownMs": metric(stats, "graph_teardown_ns", 1e6),
            "wasmBytes": metric(stats, "wasm_bytes"), "queryFuel": metric(stats, "query_fuel"),
            "outcomes": score["status_counts"],
        })

    references = []
    strata = []
    reuse = []
    for key, method in method_ids.items():
        reference = key in NAMES
        score = (scores["baselines"] if reference else scores["builds"])[key]
        info = resources[key]
        if reference:
            assert replay["baselines"][key]["budgeted_successes"] == score["primary"]
            references.append({"id": method, "name": NAMES[key], "successes": score["primary"],
                               "queries": score["scheduled"], "accuracy": score["yield_fraction"],
                               "outcomes": score["status_counts"]})
        for cell, stats in info["strata"].items():
            vertices, width = map(int, cell.split("/"))
            strata.append({"method": method, "vertices": vertices, "width": width,
                           "graphsPassed": score["pass_counts"][cell], "graphs": replay["graphs_per_stratum"],
                           "successes": stats["budgeted_success"], "queries": stats["opportunities"],
                           "queryFuel": metric(stats, "query_fuel"), "latency": metric(stats, "query_wall_ns", 1e6)})
        for n in [1, 8, 64]:
            profile = info["all"]["reuse"][str(n)]
            reuse.append({"method": method, "queries": n, "warmMs": metric(profile, "warm_ns_per_query", 1e6),
                          "coldMs": metric(profile, "cold_ns_per_query", 1e6),
                          "graphs": (profile["warm_ns_per_query"] or {}).get("n", 0)})
        assert sum(s["successes"] for s in strata if s["method"] == method) == score["primary"]

    observed_pair = next(p for p in scores["pairs"] if p["left"] in method_ids and p["right"] in method_ids)
    assert sum(r["executing"] for r in rows) == replay["admitted_builds"] == 2
    assert len(rows) == replay["scheduled_builds"] == 6
    assert len(strata) == 72 and len(reuse) == 24
    return {
        "schemaVersion": 1, "protocol": "mwis-r1", "version": "v2", "evaluationDate": None,
        "dateNote": "Registration records a readiness check on 2026-12-03. The public results omit a dated evaluation receipt.",
        "source": sources["README.md"], "sources": sources,
        "units": {"accuracy": "Budgeted legal optima / scheduled objectives for an executing build",
                  "bytes": "Submitted B source bytes", "latency": "Median returned objective latency in milliseconds",
                  "memory": "Maximum observed C worker RSS in bytes", "cost": "Settled construction charge in USD",
                  "held": "Unresolved reservation in USD", "tokens": "Input plus output tokens; reasoning is included in output",
                  "reuse": "Median milliseconds per query across graphs with complete prefixes, including preparation and teardown",
                  "queryFuel": "Median Wasmtime fuel units per returned query"},
        "rows": rows, "references": references, "strata": strata, "reuse": reuse,
        "interval": {"left": method_ids[observed_pair["left"]], "right": method_ids[observed_pair["right"]],
                     "budgetedYieldDifference95": observed_pair["stratified_yield_difference_interval95"],
                     "byStratum": {key: value["budgeted_yield_difference"]["interval95"]
                                   if value["budgeted_yield_difference"] else None
                                   for key, value in observed_pair["cells"].items()},
                     "method": "10,000 paired graph bootstrap resamples within strata, conditional on the two artifacts."},
        "budget": {"preparationMs": 1000, "queryMs": 50, "queriesPerGraph": 64, "graphs": 72},
        "status": "Paid construction interrupted; local scoring and independent replay complete. Replication closed.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_release", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/mwis.json")
    args = parser.parse_args()
    output = compile_data(args.public_release)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
