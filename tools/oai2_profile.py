"""Render and independently verify the public OAI2 aggregate from its episode rows."""
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import random
from direct_learning import metric, table

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"evidence/dl-threshold-oai2"
MODELS=("gpt-6-luna","gpt-5.6-luna")


def verify():
    raw=(DIR/"reviewed.json").read_bytes()
    if sha256(raw).hexdigest()!=(DIR/"reviewed.sha256").read_text().strip():
        raise ValueError("wrong reviewed aggregate")
    d=json.loads(raw)
    s=d["science"]
    assert d["kind"]=="independently_verified_paid" and d["protocol"]==s["protocol"]=="DL-THRESHOLD-OAI2"
    assert tuple(m["model"] for m in s["models"])==MODELS
    vals=[]
    lows=[]
    highs=[]
    for m,cap in zip(s["models"],(12288000,27033600)):
        es=m["episodes"]
        assert len(es)==16 and [r["episode"] for r in es]==list(range(16))
        assert all(r["block"]==1+i//8 for i,r in enumerate(es))
        f=d["operations"][m["model"]]
        assert f["sent"]<=f["scheduled"]==m["scheduled_calls"]==96
        assert f["metered_nusd"]+f["outstanding_nusd"]<=cap
        assert f["max_input_tokens"]==512 and f["max_output_tokens"]==128 and f["reasoning_effort"]=="none"
        for k,n in [("stream",6),("probes",12)]:
            assert all(r[k]["scheduled_positions"]==n for r in es)
            assert sum(r[k]["valid_positions"] for r in es)==m[k]["valid_positions"]
            assert math.isclose(sum(r[k]["operational_bits_per_episode"] for r in es)/16,
                                m[k]["operational_bits_per_episode"],abs_tol=1e-10)
        vals.append([r["stream"]["complete_bits_per_episode"] for r in es])
        lows.append(sum(r["stream"]["missing_bounds_bits_per_episode"][0] for r in es)/16)
        highs.append(sum(r["stream"]["missing_bounds_bits_per_episode"][1] for r in es)/16)
    pair=s["pair"]
    groups=[[],[]]
    for i,(x,y) in enumerate(zip(*vals)):
        if x is not None and y is not None:
            groups[i//8].append(x-y)
    sizes=list(map(len,groups))
    n=sum(sizes)
    eligible=n>=15 and min(sizes)>=7
    assert sizes==pair["joint_complete_by_block"] and eligible==pair["coverage_pass"]
    lo,hi=lows[0]-highs[1],highs[0]-lows[1]
    assert all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip((lo,hi),pair["missing_bounds"]))
    winner=None
    if eligible:
        rng=random.Random(0x585031)
        draws=sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups)/n for _ in range(10000))
        ci=[draws[249],draws[9749]]
        assert all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(ci,pair["interval95"]))
        if ci[1]<0 and max(map(sum,groups))<0 and hi<0:
            winner=MODELS[0]
        if ci[0]>0 and min(map(sum,groups))>0 and lo>0:
            winner=MODELS[1]
    assert winner==pair["lower_loss_model"]
    return d


def render():
    d=verify()
    s=d["science"]
    pair=s["pair"]
    winner=pair["lower_loss_model"]
    body=["<p>"+(html.escape(winner)+" achieved lower stream log loss under all registered criteria."
                  if winner else "No model ranking qualified under the registered criteria.")+"</p>"]
    counts=pair["joint_complete_by_block"]
    body.append(f"<p>Jointly complete stream episodes by block: {counts[0]}/8 and {counts[1]}/8. "
                "The study required 15/16 overall, aligned block directions, a paired 95% interval excluding zero, "
                "and a direction robust to all missing stream positions.</p>")
    def span(items):
        return "Unavailable" if items is None else " to ".join(metric(v) for v in items)
    body.append(table("Paired stream loss in bits per episode (GPT-6 minus GPT-5.6)",
                      ["Complete-episode difference","Paired 95% interval","Block 1 / block 2 differences","Worst-case range across all 16"],
                      [[metric(pair["delta_bits_per_episode"]),span(pair["interval95"]),
                        " / ".join(metric(v) for v in pair["block_deltas_bits_per_episode"]),span(pair["missing_bounds"])]]))
    rows=[]; costs=[]; checkpoints=[]
    for m in s["models"]:
        f=d["operations"][m["model"]]; v=m["stream"]
        rows.append([m["model"],f'{f["sent"]} / 96',v["complete_episodes"],metric(v["complete_bits_per_episode"]),
                     metric(v["expected_grid_regret_bits_per_complete_episode"]),metric(v["operational_bits_per_episode"])])
        costs.append([m["model"],metric(f["p50_ms"]),metric(f["p95_ms"]),metric(f["input_tokens"]),metric(f["output_tokens"]),
                      f'${f["metered_nusd"]/1e9:.7f}',f'${f["outstanding_nusd"]/1e9:.7f}'])
        for k in m["curves"]["stream"]:
            checkpoints.append([m["model"],k["checkpoint"],k["valid"],metric(k["valid_bits_per_position"])])
    body.append(table("Stream forecasts",["Configuration","Sent / scheduled","Complete episodes / 16","Complete bits/episode",
               "Expected Bayesian regret, bits/complete episode","Operational bits/episode"],rows))
    body.append(table("Resource use",["Configuration","Median ms","95th percentile ms","Input tokens","Output tokens","Usage-priced USD","Held USD"],costs))
    body.append(table("Stream learning curves",["Configuration","Prior observations","Valid stream forecasts / 16","Mean valid bits"],checkpoints))
    body.append('<p><a href="https://github.com/KaiOda/RWSP/blob/codex/rwsp-observatory/evidence/dl-threshold-oai2/README.md">Disposition and reproduction</a> · <a href="evidence/dl-threshold-oai2/reviewed.json">Reviewed episode, probe and reference results</a></p>')
    return "".join(body)


if __name__=="__main__":
    verify()
    print("Verified OAI2 public aggregate, both financial ceilings and the registered ranking decision.")

