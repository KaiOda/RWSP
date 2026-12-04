"""Read-only financial replay for the twelve registered learning constructions."""
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / ".rwsp-private" / "learn-late-r1"
ENROLLMENT = ROOT / "docs/registrations/learning-frontier-proposal/enrollment.json"
RATES = {"gpt-6.2-sol": (2000, 100, 2500, 10000), "gpt-6-luna": (100, 10, 125, 500)}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def replay(folder=LIVE):
    slots = json.loads(ENROLLMENT.read_bytes())["slots"]
    freeze = json.loads((folder/"freeze.json").read_bytes())
    require(len(freeze["slots"]) == len(slots) == 12, "expected twelve frozen builds")
    rows = []
    with closing(sqlite3.connect((folder/"requests.sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "damaged request journal")
        require(bytes(db.execute("SELECT data FROM seals WHERE name='admission'").fetchone()[0]) ==
                (folder/"freeze.json").read_bytes(), "admission seal mismatch")
        requests = list(db.execute("SELECT * FROM slots ORDER BY idx"))
        require(len(requests) == 12, "changed denominator")
        seen = set()
        for plan, request, frozen in zip(slots, requests, freeze["slots"], strict=True):
            model = plan["model"]
            cap = plan["reservation_nusd"]
            require(plan["slot"] == request["slot"] == frozen["slot"] and
                    model == request["model"] == frozen["model"] and cap == request["cap"], "slot drift")
            packet = json.loads(request["body"])
            require(packet.pop("metadata") == {"rwsp_slot":request["tag"]}, "slot binding")
            original = json.dumps(packet, sort_keys=True, separators=(",",":")).encode()
            require(hashlib.sha256(original).hexdigest() == plan["wire_sha256"], "wire drift")
            events = list(db.execute("SELECT * FROM wire WHERE idx=? ORDER BY seq", (request["idx"],)))
            require(sum(ev["path"] == "/v1/responses" for ev in events) <= 1, "duplicate create")
            require(sum(ev["path"].endswith("/cancel") for ev in events) <= 1, "duplicate cancel")
            rid = request["rid"]
            if rid:
                require(rid not in seen, "reused response")
                seen.add(rid)
            cost = request["cost"]
            hold = cap if request["sent"] is not None and cost is None else 0
            item = dict(slot=plan["slot"], model=model, role=plan["role"], status=frozen["status"], dispatched=request["sent"] is not None,
                        reservation_nusd=cap, settled_nusd=cost, held_nusd=hold, tokens=None,
                        frozen_receipt_sha256=frozen["receipt_sha256"], source_sha256=frozen["source_sha256"],
                        wire_evidence_sha256=[hashlib.sha256(ev["raw"]).hexdigest() for ev in events])
            if frozen["receipt_sha256"]:
                require(frozen["receipt_sha256"] in item["wire_evidence_sha256"], "missing frozen receipt")
            if cost is not None:
                ev = next(e for e in events if e["seq"] == request["terminal"])
                require(200 <= ev["http"] < 300, "unverified terminal transport")
                reply = json.loads(ev["raw"])
                require((reply["model"],reply["id"],reply["metadata"],reply["service_tier"]) ==
                        (model,rid,{"rwsp_slot":request["tag"]},"default"), "unverified provider identity")
                u = reply["usage"]
                i,o = u["input_tokens"],u["output_tokens"]
                details = u["input_tokens_details"]
                read,write = details["cached_tokens"],details.get("cache_write_tokens",0)
                reason = u["output_tokens_details"]["reasoning_tokens"]
                require(0 <= read+write <= i <= 8192 and 0 <= reason <= o <= 32768 and i+o == u["total_tokens"], "invalid counts")
                rates = RATES[model]
                actual = sum(n*p for n,p in zip((i-read-write,read,write,o),rates,strict=True))
                require(actual == cost and actual <= cap, "tariff mismatch")
                item["tokens"] = dict(input=i,output=o,reasoning=reason,cache_read=read,cache_write=write)
            rows.append(item)
    gross = sum(x["reservation_nusd"] for x in rows if x["dispatched"])
    settled = sum(x["settled_nusd"] or 0 for x in rows)
    held = sum(x["held_nusd"] for x in rows)
    require(settled+held <= gross <= 2193408000, "authorization exceeded")
    for model,maximum in (("gpt-6.2-sol",2088960000),("gpt-6-luna",104448000)):
        require(sum(x["reservation_nusd"] for x in rows if x["model"]==model)==maximum, "subcap")
    return dict(study="LEARN-LATE-R1",scheduled=12,gross_reserved_nusd=gross,settled_nusd=settled,
                unresolved_nusd=held,historical_unresolved_nusd=4020933000,builds=rows)

if __name__ == "__main__":
    result = replay()
    print(json.dumps(result, indent=2))
