"""Summarize original sealed round reports. Does not access providers, sources or private draws."""
from collections import Counter
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/results"
MODELS = ("gpt-6.2-sol", "gpt-6-luna")
ROLES = ("executable", "neural")


def read(p):
    return json.loads(p.read_bytes())


def binomial_interval(k, n):
    """Two-sided Clopper–Pearson 95% interval, using monotone binomial tails."""
    def tail_root(indices, target, increasing):
        low, high = 0.0, 1.0
        for _ in range(60):
            p = (low + high) / 2
            tail = sum(comb(n, i) * p**i * (1-p)**(n-i) for i in indices)
            if (tail < target) == increasing:
                low = p
            else:
                high = p
        return (low + high) / 2
    return [0.0 if k == 0 else tail_root(range(k, n+1), .025, True),
            1.0 if k == n else tail_root(range(k+1), .025, False)]


def summarize(folder):
    money = read(folder / "financial-replay.json")
    slots = money["builds"]
    assert len(slots) == len({s["slot"] for s in slots}) == 12
    assert Counter((s["model"],s["role"]) for s in slots) == {(m,r):3 for m in MODELS for r in ROLES}
    has_admitted = any(s["status"] == "admitted" for s in slots)
    behavior = read(folder/"behavior.json") if has_admitted else {}
    resources = read(folder/"resources.json") if has_admitted else {}
    ids = {s["slot"]:s["blind_id"] for s in behavior.get("construction_rows", [])}
    cells = {}
    for model in MODELS:
        for role in ROLES:
            counts = Counter()
            settled = 0
            for s in (s for s in slots if s["model"]==model and s["role"]==role):
                counts["scheduled"] += 1
                counts["dispatched"] += int(s["dispatched"])
                counts["admitted"] += int(s["status"] == "admitted")
                counts["response_status_"+s["status"]] += 1
                settled += s["settled_nusd"] or 0
                if s["status"] != "admitted":
                    if s["status"] not in ("incomplete","invalid_source","invalid_envelope"):
                        counts["administratively_unavailable"] += 1
                    continue
                bid = ids[s["slot"]]
                arm = behavior["arms"][bid]
                counts["prepared"] += int(resources[bid]["preparation"]["status"] == "ready")
                counts["observed_stream_vectors"] += arm["stream"]["observed_valid_mass_vectors"]
                counts["measured_stream_calls"] += arm["stream"]["measured_calls"]
                counts["stream_calls_measured_builds"] += int(arm["stream"]["measured_calls"] > 0)
                counts["full_valid_stream"] += int(arm["stream"]["valid"] == 640)
                counts["full_finite_stream"] += int(arm["complete_finite_stream"])
                counts["exact_stream"] += int(arm["stream"]["budget_qualified_exact_posterior_matches"] == 640)
                counts["exact_all"] += int(all(arm[e]["budget_qualified_exact_posterior_matches"] == n
                                               for e,n in (("stream",640),("probe",3840),("diagnostics",3840))))
            cells[model+"/"+role] = dict(counts=counts, exact_stream_yield_interval95=binomial_interval(counts["exact_stream"],3),
                cost_settled_nusd=settled, settled_nusd_per_admission=settled/counts["admitted"] if counts["admitted"] else None,
                settled_nusd_per_exact_stream=settled/counts["exact_stream"] if counts["exact_stream"] else None)
    def difference(roles):
        exact, unavailable = [], []
        for m in MODELS:
            exact.append(sum(cells[m+"/"+r]["counts"]["exact_stream"] for r in roles))
            unavailable.append(sum(cells[m+"/"+r]["counts"]["administratively_unavailable"] for r in roles))
        n=3*len(roles)
        return dict(exact_counts_in_model_order=exact, scheduled_per_model=n, sol_minus_luna=(exact[0]-exact[1])/n,
                    complete_delivery_bounds=[(exact[0]-exact[1]-unavailable[1])/n,
                                              (exact[0]+unavailable[0]-exact[1])/n])
    return dict(study=money["study"], cells=cells, model_order=MODELS,
                differences={r:difference([r]) for r in ROLES} | {"overall":difference(ROLES)},
                settled_nusd=money["settled_nusd"],unresolved_nusd=money["unresolved_nusd"])


if __name__ == "__main__":
    # Fixed order and no pooling across independently sampled banks.
    print(json.dumps([summarize(ROOT/n) for n in ("learn-late-r1","learn-late-r2")], indent=2))
