"""Import reviewed public forecast aggregates. Never import operator journals."""
import argparse
from datetime import datetime
import hashlib
import html
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("gpt-6-luna", "gpt-5.6-luna")
PROTOCOL = "DL-THRESHOLD-OAI1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def link(value):
    u = urlsplit(value)
    require(u.scheme == "https" and u.netloc == "github.com" and
            u.path.startswith("/KaiOda/RWSP/"), "missing public evidence URL")
    return html.escape(value, quote=True)


def metric(x):
    if x is None:
        return "Unavailable"
    require(type(x) in (int,float) and math.isfinite(x), "invalid metric")
    return f"{x:,.6g}"


def table(title, labels, rows):
    head = "".join(f'<th scope="col">{l}</th>' for l in labels)
    body = "".join('<tr>' + "".join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return (f'<div class="table-wrap" role="region" tabindex="0" aria-label="{title}">'
            f'<table><caption>{title}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def eligible(a, b, key):
    for ids in (a[key],b[key]):
        require(isinstance(ids,list) and all(type(i) is int and 0 <= i < 16 for i in ids)
                and len(set(ids)) == len(ids),"invalid episode IDs")
    joint = set(a[key]) & set(b[key])
    return [sum(i//8==g for i in joint) for g in (0,1)]


def public_view(bundle):
    require(bundle["kind"]=="independently_verified_paid" and bundle["protocol"]==PROTOCOL,
            "only independently replayed paid evidence is publishable")
    s=bundle["science"]
    require(s["protocol"]==PROTOCOL and {m["model"] for m in s["models"]}==set(MODELS)
            and len(s["models"])==2, "wrong enrollment")
    rows=[]
    for m in s["models"]:
        model=m["model"]
        f=bundle["operations"][model]
        require(f["reasoning_effort"]=="none" and f["provider"]=="OpenAI" and
                f["max_output_tokens"]==2048 and f["max_input_tokens"]==4096 and
                m["scheduled_calls"]==112 and 0<=m["delivered_calls"]<=112 and
                m["stream"]["scheduled_positions"]==96 and m["probes"]["scheduled_positions"]==224,
                "configuration or denominator mismatch")
        date=f["evaluation_date"]
        require((date is None and f["sent"]==0) or (isinstance(date,str) and
                datetime.fromisoformat(date).date().isoformat()==date),"invalid evaluation date")
        require(isinstance(f["returned_models"],list) and all(type(v) is str and len(v)<=160 for v in f["returned_models"]), "invalid returned model metadata")
        require(len(m["curves"]["stream"])==6 and len(m["curves"]["probes"])==7,
                "checkpoint mismatch")
        info={k:f[k] for k in ("provider","returned_models","evaluation_date","reasoning_effort",
                "sent","p50_ms","p95_ms","input_tokens","output_tokens","reasoning_tokens",
                "metered_nusd","outstanding_nusd","invoice_nusd","max_input_tokens","max_output_tokens")}
        rows.append({k:m[k] for k in ("model","scheduled_calls","delivered_calls","coverage","stream",
                    "probes","curves","complete_stream_episode_ids","complete_probe_episode_ids","complete_stream_interval95",
                    "reasons","versus_prior")}|{"operations":info})
    require(len(s["pairs"])==1,"pair denominator")
    pair=s["pairs"][0]
    require({pair["left"],pair["right"]}==set(MODELS),"pair identity")
    contrasts={}
    for title,key,result in (("Stream","complete_stream_episode_ids",pair),
                             ("Withheld probes","complete_probe_episode_ids",pair["withheld_probes"])):
        counts=eligible(*rows,key)
        allowed=sum(counts)>=15 and min(counts)>=7
        require(result["joint_complete_by_block"]==counts and result["eligible"] is allowed,"comparison eligibility mismatch")
        contrasts[title]={"eligible":allowed,"joint":counts,
                          "delta":result["delta_bits_per_episode"] if allowed else None,
                          "interval95":result["interval95"] if allowed else None}
    for k in ("evidence","reproduction"):
        link(bundle[k])
    return dict(protocol=PROTOCOL, models=rows, pairs=contrasts,controls=s["controls"],left=pair["left"],right=pair["right"],
                evidence=bundle["evidence"],reproduction=bundle["reproduction"])


def render(filename=None):
    file=Path(filename or ROOT/"data/direct-learning.json")
    if not file.exists():
        return '<p>No independently verified OAI1 forecast results have been released.</p>'
    d=json.loads(file.read_bytes())
    body=["<p>Each model forecast six successive outcomes per episode and revisited two withheld queries. Stream and probe scores use separate coverage gates. Operational loss charges 16 bits for each missing or invalid position. Lower loss and regret are better.</p>"]
    for m in d["models"]:
        f=m["operations"]
        body.append(f'<section class="article-section"><h2>{html.escape(m["model"])}</h2>')
        body.append('<p>OpenAI · explicit reasoning off · '+html.escape(f["evaluation_date"] or "Evaluation date unavailable")+
                    ' UTC · returned '+html.escape(", ".join(f["returned_models"]) or "no model ID")+
                    ' · 4,096 input / 2,048 inclusive output tokens per request.</p>')
        body.append(table("Forecast coverage",["Scheduled","Sent","Delivered","Valid stream","Valid probes"],
                          [[112,f["sent"],m["delivered_calls"],f'{m["coverage"]["valid_stream"]} / 96',f'{m["coverage"]["valid_probes"]} / 224']]))
        body.append(table("Loss and expected Bayesian regret",["Endpoint","Complete episodes","Conditional bits/episode","Expected excess on Q16 grid","All-scheduled bits/episode"],
                  [[label,endpoint["complete_episodes"],metric(endpoint["complete_bits_per_episode"]),metric(endpoint["expected_grid_regret_bits_per_complete_episode"]),metric(endpoint["operational_bits_per_episode"])]
                   for label,endpoint in (("Stream",m["stream"]),("Withheld probes",m["probes"]))]))
        body.append('<p>Complete-stream 95% episode interval: '+("Unavailable" if m["complete_stream_interval95"] is None else " to ".join(metric(x) for x in m["complete_stream_interval95"]))+'</p>')
        body.append(table("Forecast disposition",["Reason","Calls"],[[html.escape(k),v] for k,v in sorted(m["reasons"].items())]))
        body.append(table("Evidence checkpoints",["Endpoint","Checkpoint","Valid / scheduled","Mean valid bits","Mean expected excess"],
                    [[title,point["checkpoint"],f'{point["valid"]} / {point["scheduled"]}',metric(point["valid_bits_per_position"]),
                      metric(point["expected_grid_regret_bits_per_valid_position"])]
                     for kind,title in (("stream","Stream"),("probes","Withheld probes")) for point in m["curves"][kind]]))
        def dollars(n): return "Unavailable" if n is None else f'${n/1e9:.7f}'
        body.append(table("Execution and cost",["p50 / p95 ms","Verified input / output / reasoning tokens","Usage-priced USD","Invoice USD","Unresolved USD"],
                  [[" / ".join(metric(f[k]) for k in ("p50_ms","p95_ms"))," / ".join(metric(f[k]) for k in ("input_tokens","output_tokens","reasoning_tokens")),
                    dollars(f["metered_nusd"]),dollars(f["invoice_nusd"]),dollars(f["outstanding_nusd"])]]))
        body.append('</section>')
    body.append('<h2>Same-panel reference forecasts</h2>')
    body.append(table("Reference loss on all 16 episodes",["Reference","Stream bits/episode","Probe bits/episode"],
                      [[name,metric(d["controls"][key]["stream"]["complete_bits_per_episode"]),
                        metric(d["controls"][key]["probes"]["complete_bits_per_episode"])]
                       for key,name in (("weighted","Exact weighted Bayes"),("prior","Prior only"),
                                        ("uniform_compatible","Uniform over compatible rules"),("uniform","Always one half"))]))
    body.append('<h2>Paired comparisons</h2>')
    for title,p in d["pairs"].items():
        text=(f'{html.escape(d["left"])} minus {html.escape(d["right"])}: {metric(p["delta"])} bits per episode, 95% interval {html.escape(str(p["interval95"]))}.'
              if p["eligible"] else 'Comparative behavioral result withheld for insufficient joint coverage.')
        body.append(f'<p>{title}: {p["joint"][0]}/8 and {p["joint"][1]}/8 jointly complete. {text}</p>')
    body.append(f'<a href="{link(d["evidence"])}">Verified evidence</a> · <a href="{link(d["reproduction"])}">Reproduce these results</a>')
    body.append('<p><a href="https://github.com/KaiOda/RWSP/blob/codex/rwsp-observatory/evidence/dl-threshold-oai1/disposition.md">Scientific disposition and release limitations</a></p>')
    return "".join(body)


def ingest(path, approved_sha, destination):
    raw=path.read_bytes()
    require(re.fullmatch("[0-9a-f]{64}",approved_sha) and hashlib.sha256(raw).hexdigest()==approved_sha,
            "independent release digest mismatch")
    d=public_view(json.loads(raw))
    d["source_sha256"]=approved_sha
    # Render and verify before replacing an existing public view.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=destination.parent,delete=False) as f:
        temp=Path(f.name)
        f.write(json.dumps(d,allow_nan=False,indent=2).encode())
    try:
        render(temp)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("verified_export",type=Path)
    ap.add_argument("reviewed_sha256")
    args=ap.parse_args()
    ingest(args.verified_export,args.reviewed_sha256,ROOT/"data/direct-learning.json")

