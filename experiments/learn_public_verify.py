"""Public offline reproducibility check. Run at the root of the v2 research profile export."""
import hashlib
import json
from pathlib import Path

from .learn_cycle_tables import for_round
from .learn_replication_summary import binomial_interval

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT/'SHA256.json').read_bytes())
    for name,expected in manifest.items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('Export digest mismatch: '+name)
    folders=[ROOT/'docs/results'/n for n in ('learn-late-r1','learn-late-r2')]
    rounds=[for_round(p) for p in folders]
    published=json.loads((folders[-1]/'round-comparisons.json').read_bytes())
    if json.loads(json.dumps(rounds)) != published:
        raise ValueError('Per-construction resource and score tables differ')
    if abs(binomial_interval(0,3)[1]-(1-.025**(1/3)))>1e-12:
        raise ValueError('Construction uncertainty check failed')
    for path, report in zip(folders,rounds,strict=True):
        rows=report['cases']
        if len(rows)!=12 or len({r['slot'] for r in rows})!=12:
            raise ValueError('Incomplete enrollment')
        finance=json.loads((path/'financial-replay.json').read_bytes())
        if sum((r['settled_nusd'] or 0) for r in rows)!=finance['settled_nusd'] or sum(r['held_nusd'] for r in rows)!=finance['unresolved_nusd']:
            raise ValueError('Financial reconciliation failed')
        print(report['enrollment']['study'], report['enrollment']['differences']['overall'],
              'settled nano-USD', finance['settled_nusd'], 'held nano-USD', finance['unresolved_nusd'])
    print('Verified',len(manifest),'files and all 24 original construction entries.')


if __name__=='__main__':
    verify()
