"""Independent, read-only LEARN-LATE-R1 replay from the sealed bank and original journal."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from functools import cache
from hashlib import sha256
from itertools import accumulate
import json
from math import fsum, inf, isclose, isfinite, log2, prod, sqrt
from pathlib import Path
from random import Random
import sqlite3


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def truth(row):
    """Generate the truth tables by modular finite differences, then compose tables by indexing."""
    a, b, c, d, e = row[:5]
    affine = [a]
    quad = [c]
    first = d - c
    for _ in range(10):
        affine.append((affine[-1] + b - a) % 11)
        quad.append((quad[-1] + first) % 11)
        first += e - 2*d + c
    ab = [quad[k] for k in affine]
    ba = [affine[k] for k in quad]
    return ((affine[0], quad[0], affine[2], quad[3], quad[4],
             ab[6], ba[6], ab[7], quad[6], affine[6]),
            (ab == quad, ab != ba, ab[6] != ba[6]))


def weight(row):
    knots = [(0,2,4), (1,3,7), (1,4,8), (2,5,9), (0,3,6)]
    rates = [(4,2,1), (2,3,1), (3,1,2), (1,4,2), (4,1,2)]
    def index(x, initial):
        return (list(initial) + [v for v in range(11) if v not in initial]).index(x) % 3
    return prod(p[index(x, k)] for x,k,p in zip(row, knots, rates, strict=True))


def schedule():
    jobs = []
    for checkpoint in range(6):
        prefix = list(range(checkpoint))
        for q in range(5, 10):
            jobs.append(("probe", checkpoint, q, tuple(prefix), None))
        for endpoint, skips in (("mask_at_reveal", [checkpoint-1] if checkpoint in (2,4,5) else []),
                                ("mask_final", [1,3,4] if checkpoint == 5 else [])):
            for skip in skips:
                for q in range(5,10):
                    jobs.append((endpoint, checkpoint, q, tuple(i for i in prefix if i != skip), skip))
        if checkpoint < 5:
            jobs.append(("stream", checkpoint, checkpoint, tuple(prefix), None))
    return jobs


def valid_masses(vector):
    return (type(vector) is list and len(vector)==11 and
            all(type(x) is int and 0<=x<=2**48 for x in vector) and sum(vector)>0)


def difference(a, b):
    if a is None or b is None or (a==b and not isfinite(a)):
        return None
    return a-b


def paired(values):
    finite = [x for x in values if x is not None and isfinite(x)]
    avg = fsum(finite)/len(finite) if finite else None
    interval = None
    if len(finite)>1:
        se = sqrt(fsum((x-avg)**2 for x in finite)/(len(finite)-1)/len(finite))
        interval = [avg-1.96*se, avg+1.96*se]
    return dict(scheduled=len(values),finite=len(finite),positive_infinite=values.count(inf),
                negative_infinite=values.count(-inf),missing_or_indeterminate=values.count(None),
                finite_mean=avg, finite_mean_interval95=interval)


def replay(folder, *, episodes=128):
    """Reconstruct shared samples, every eligible mass vector's loss, and control posteriors."""
    exposure = read(folder / "bank-exposure.json")
    rows = exposure["weighted_rows"]
    require(exposure["bank_ordinal"] == 1 and all(len(r)==6 and r[5]==weight(r[:5]) for r in rows),
            "bank identity or mass drift")
    require(digest([r[:5] for r in rows])==exposure["bank_sha256"], "bank hash")
    opening = read(folder / "opening.json")
    barrier = read(folder / "barrier.json")
    require(opening["barrier_sha256"]==digest(barrier) and barrier["exposure_sha256"]==digest(exposure),
            "episode opening precedes a different barrier")
    bounds = list(accumulate(r[5] for r in rows))
    rng = Random(opening["seed"])
    draws = [bisect_right(bounds, rng.randrange(bounds[-1])) for _ in range(episodes)]
    sample = read(folder / "episodes.json")
    require(sample["draws"]==draws and sample["multiplicities"]==Counter(str(i) for i in draws)
            and sample["opening_sha256"]==digest(opening), "episode draws")
    labels, aliases = zip(*(truth(r) for r in rows))
    jobs = schedule()
    @cache
    def compatible_bins(observed, query, weighted):
        v = [0] * 11
        for i, y in enumerate(labels):
            if all(y[k]==value for k,value in observed):
                v[y[query]] += rows[i][5] if weighted else 1
        return v
    close = read(folder / "local-close.json")
    dbpath = folder / "observations.sqlite"
    require(sha256(dbpath.read_bytes()).hexdigest()==close["journal_sha256"], "observation journal bytes")
    controls = {"exact","compatible","prior","memorization","organizer_neural","organizer_executable"}
    results = {}
    with closing(sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        for arm, prep_hash in sorted(barrier["preparations"].items()):
            prep = read(folder/"artifacts"/arm/"preparation.json")
            require(digest(prep)==prep_hash, "preparation digest")
            ready = prep["status"]=="ready"
            deterministic = True
            if ready:
                artifact = folder/"artifacts"/arm/"learner.json"
                require(sha256(artifact.read_bytes()).hexdigest()==prep["artifact_sha256"], "learner bytes")
                if arm not in controls:
                    check = read(folder/"verification"/(arm+".json"))
                    deterministic = (check["status"]=="ok" and check.get("within_window") is True
                                     and check["matches"] is True)
            groups = defaultdict(Counter)
            losses = defaultdict(list)
            regrets = defaultdict(list)
            actual, excess, flat_gain = {}, {}, {}
            count = 0
            for ep,pos,raw in db.execute("SELECT ep,pos,receipt FROM calls WHERE arm=? ORDER BY ep,pos",(arm,)):
                require(ready and 0<=ep<episodes and 0<=pos<len(jobs), "unscheduled observation")
                count += 1
                outcome, cp, q, indices, skip = jobs[pos]
                y = labels[draws[ep]]
                observed = tuple((j,y[j]) for j in indices)
                posterior = compatible_bins(observed,q,True)
                r = json.loads(raw)
                if r["status"]!="returned":
                    continue
                v = r["masses"]
                if not valid_masses(v):
                    continue
                if arm in controls:
                    ref = posterior
                    if arm=="compatible":
                        ref = compatible_bins(observed,q,False)
                    elif arm=="prior":
                        ref = compatible_bins((),q,True)
                    elif arm=="memorization":
                        ref = [int(i==y[q]) for i in range(11)] if q in indices else [1]*11
                    require(all(a*sum(ref)==b*sum(v) for a,b in zip(v,ref,strict=True)), "control forecast differs")
                if not (deterministic and 0<prep["artifact_bytes"]<=2**21 and 0<=prep["setup_ns"]<=10**9
                        and 0<=r["wall_ns"]<=50_000_000 and r.get("within_local_window",True)):
                    continue
                groups[outcome]["valid"] += 1
                key = (ep,outcome,cp,q,skip)
                actual[key] = (log2(sum(v))-log2(v[y[q]])) if v[y[q]] else inf
                if outcome=="stream":
                    excess[ep,cp] = actual[key] - log2(sum(posterior)/posterior[y[q]])
                    flat = compatible_bins(observed,q,False)
                    flat_gain[ep,cp] = log2(sum(flat)/flat[y[q]])-actual[key]
                if v[y[q]]==0:
                    groups[outcome]["infinite"] += 1
                else:
                    losses[outcome].append(log2(sum(v))-log2(v[y[q]]))
                if any(n and m==0 for n,m in zip(posterior,v,strict=True)):
                    groups[outcome]["infinite_kl"] += 1
                else:
                    den = sum(posterior)
                    regrets[outcome].append(fsum(n/den*log2(n*sum(v)/(den*m))
                                                for n,m in zip(posterior,v,strict=True) if n))
            result = {}
            for outcome,num in Counter(j[0] for j in jobs).items():
                result[outcome] = dict(scheduled=num*episodes,valid=groups[outcome]["valid"],
                                       infinite=groups[outcome]["infinite"],infinite_kl=groups[outcome]["infinite_kl"],
                                       finite_bits_sum=fsum(losses[outcome]),finite_kl_sum=fsum(regrets[outcome]))
            masked = {}
            for skip in (1,3,4):
                for kind,cp in (("mask_at_reveal",skip+1),("mask_final",5)):
                    for q in range(5,10):
                        masked[f"{skip+1}/{kind}/{q}"] = paired([
                            difference(actual.get((e,kind,cp,q,skip)),actual.get((e,"probe",cp,q,None)))
                            for e in range(episodes)])
            episodic = {}
            for measure, values in (("excess",excess),("flat_gain",flat_gain)):
                episodic[measure] = paired([sum(values[e,i] for i in range(5))
                                            if all((e,i) in values for i in range(5)) else None
                                            for e in range(episodes)])
            results[arm] = dict(calls=count,endpoints=result,masked_contrasts=masked,episode_cumulative=episodic)
        all_arms={x[0] for x in db.execute("SELECT DISTINCT arm FROM calls")}
        require(all_arms <= results.keys(), "unscheduled arm")
    names = ("ab_equals_b","ab_differs_ba","focal_order_changes")
    fractions={name:dict(realized=sum(aliases[i][j] for i in draws)/episodes,
                         prior=sum(r[5]*a[j] for r,a in zip(rows,aliases,strict=True))/bounds[-1])
               for j,name in enumerate(names)}
    return {"episodes":episodes,"assignments":len(rows),"events_per_episode":len(jobs),
            "bank_sha256":exposure["bank_sha256"],"journal_sha256":close["journal_sha256"],
            "function_aliases":fractions,"arms":results}


def compare(folder, *, episodes=128):
    holdout = replay(folder, episodes=episodes)
    score = read(folder/"score.json")
    require(holdout["arms"].keys()<=score["arms"].keys(), "scored arm missing")
    freeze=(folder.parent.parent/"freeze.json")
    if freeze.is_file():
        cohort = read(freeze)
        require(len(cohort["slots"])==12 and
                set(score["arms"])==set(holdout["arms"])|{s["blind_id"] for s in cohort["slots"]},
                "missing construction disposition")
    def compare_interval(a,b):
        for k in ("scheduled","finite","positive_infinite","negative_infinite","missing_or_indeterminate"):
            require(a[k]==b[k], "paired interval denominator")
        if a["finite"]:
            require(isclose(a["finite_mean"],b["finite_mean"],rel_tol=1e-10,abs_tol=1e-10),"paired effect")
        if a["finite"]>1:
            require(all(isclose(x,y,rel_tol=1e-10,abs_tol=1e-10)
                        for x,y in zip(a["finite_mean_interval95"],b["finite_mean_interval95"],strict=True)),
                    "paired episode interval")
    require(score["episodes"]==episodes and score["stream_events"]==episodes*5 and
            score["ordinary_probes"]==score["diagnostic_calls"]==episodes*30, "report denominators")
    for name, before in holdout["function_aliases"].items():
        after = score["alias_fractions"][name]
        require(before["realized"]==after["realized_fraction"] and before["prior"]==after["prior_weighted"],
                "order/alias fractions")
    for arm, original in score["arms"].items():
        if arm not in holdout["arms"]:
            require(all(original[k]["valid"]==0 for k in ("stream","probe","diagnostics")) and
                    original["stream"]["scheduled"]==episodes*5 and original["probe"]["scheduled"]==episodes*30
                    and original["cumulative_bits_per_episode"] is None, "unavailable slot coverage or score")
            continue
        endpoints = holdout["arms"][arm]["endpoints"]
        for k, contrast in holdout["arms"][arm]["masked_contrasts"].items():
            compare_interval(contrast,original["masked_contrasts"][k]["masked_minus_full_bits"])
        for k, contrast in holdout["arms"][arm]["episode_cumulative"].items():
            compare_interval(contrast,original["episode_cumulative"][k])
        for group, names in (("stream", ("stream",)), ("probe", ("probe",)),
                             ("diagnostics", ("mask_at_reveal","mask_final"))):
            output = original[group]
            def total(field):
                return sum(endpoints[name][field] for name in names)
            require(total("valid")==output["valid"] and total("scheduled")==output["scheduled"], "endpoint counts")
            for original_key, inf_key, sum_key in (("eligible_bits","infinite","finite_bits_sum"),
                                                  ("expected_kl","infinite_kl","finite_kl_sum")):
                endpoint = output[original_key]
                count = total("valid")-total(inf_key)
                require(total(inf_key)==endpoint["positive_infinite"] and endpoint["finite"]==count, "finite coverage")
                if count:
                    require(isclose(total(sum_key)/count,endpoint["finite_mean"],rel_tol=1e-10,abs_tol=1e-10),
                            "conditional finite loss/expected KL")
        stream = endpoints["stream"]
        cumulative = original["cumulative_bits_per_episode"]
        if stream["valid"]!=episodes*5:
            require(cumulative is None,"incomplete complete-case score")
        elif stream["infinite"]:
            require(cumulative=="Infinity","unreported infinite stream loss")
        else:
            require(isclose(stream["finite_bits_sum"]/episodes,cumulative,rel_tol=1e-10,abs_tol=1e-10),
                    "cumulative log loss")
    return holdout


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed_round",type=Path)
    parser.add_argument("--episodes",type=int,default=128)
    args=parser.parse_args()
    outcome=compare(args.sealed_round,episodes=args.episodes)
    print(json.dumps(outcome,allow_nan=False,sort_keys=True))
