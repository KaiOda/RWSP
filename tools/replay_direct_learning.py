"""Replay the public episode aggregates and website export without network access."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from direct_learning import public_view

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/dl-threshold-oai1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(directory=EVIDENCE):
    bundle_path=directory / "reviewed.json"
    raw=bundle_path.read_bytes()
    checksum=hashlib.sha256(raw).hexdigest()
    require(checksum==(directory/"reviewed.sha256").read_text().strip(),"release digest")
    bundle=json.loads(raw)
    rows=public_view(bundle)
    exported=json.loads((ROOT/"data/direct-learning.json").read_bytes())
    require(exported==rows|{"source_sha256":checksum},"published profile differs")
    models=bundle["science"]["models"]
    for model in models:
        episodes=model["episodes"]
        require([e["episode"] for e in episodes]==list(range(16)),"episode order")
        for kind in ("stream","probes"):
            totals=model[kind]
            require(totals["valid_positions"]==sum(e[kind]["valid_positions"] for e in episodes),"coverage")
            require(math.isclose(totals["operational_bits_per_episode"],
                sum(e[kind]["operational_bits_per_episode"] for e in episodes)/16,
                rel_tol=1e-12),"all-scheduled loss")
            ids=[e["episode"] for e in episodes if e[kind]["complete_episodes"]]
            key="complete_stream_episode_ids" if kind=="stream" else "complete_probe_episode_ids"
            require(ids==model[key],"complete episodes")
            if ids:
                for metric in ("complete_bits_per_episode","expected_grid_regret_bits_per_complete_episode"):
                    require(math.isclose(totals[metric],sum(episodes[i][kind][metric] for i in ids)/len(ids),
                                         abs_tol=1e-12),"complete-episode average")
            else:
                require(totals["complete_bits_per_episode"] is None,"missing behavior")
    by_name={m["model"]:m["episodes"] for m in models}
    for title,pair in rows["pairs"].items():
        if not pair["eligible"]:
            require(pair["interval95"] is None and pair["delta"] is None,"inadmissible contrast")
            continue
        kind="stream" if title=="Stream" else "probes"
        diffs=[[] for _ in range(2)]
        for l,r in zip(by_name[rows["left"]],by_name[rows["right"]]):
            a,b=l[kind]["complete_bits_per_episode"],r[kind]["complete_bits_per_episode"]
            if a is not None and b is not None:
                diffs[l["block"]-1].append(a-b)
        n=sum(map(len,diffs))
        mean=sum(map(sum,diffs))/n
        require(math.isclose(mean,pair["delta"],abs_tol=1e-12),"paired contrast")
        rng=random.Random(0x585031)
        bootstrap=sorted(sum(sum(rng.choices(b,k=len(b))) for b in diffs)/n for _ in range(10000))
        require(all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(
            [bootstrap[249],bootstrap[9749]],pair["interval95"])),"paired interval")
    print("Verified both model rows, all 16 paired episodes, coverage gates and published aggregates.")


if __name__=="__main__":
    verify()

