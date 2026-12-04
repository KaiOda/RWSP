"""Build auditable per-construction comparisons from the two original public round exports."""
import json
from pathlib import Path

from .learn_replication_summary import summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'docs/results'


def read(path):
    return json.loads(path.read_bytes())


def for_round(folder):
    financial = read(folder/'financial-replay.json')
    behavior = read(folder/'behavior.json') if (folder/'behavior.json').exists() else {}
    resources = read(folder/'resources.json') if behavior else {}
    services = read(folder/'services.json') if behavior else []
    ids = {x['slot']: x['blind_id'] for x in behavior.get('construction_rows', [])}
    closes = {s['arm']:s['receipt'] for s in services if s['event']=='close'}
    starts = {s['arm']:s['cold'] for s in services if s['event']=='start'}
    cases = []
    for build in financial['builds']:
        slot = build['slot']
        bid = ids.get(slot)
        row = dict(slot=slot,model=build['model'],role=build['role'],admission=build['status'],
                   dispatched=build['dispatched'],settled_nusd=build['settled_nusd'],held_nusd=build['held_nusd'],
                   construction_tokens=build['tokens'],behavior=None,resources=None)
        cases.append(row)
        if build['status']!='admitted':
            continue
        a = behavior['arms'][bid]
        r = resources[bid]
        prep = r['preparation']
        close = closes.get(bid,{})
        start = starts.get(bid,{})
        row['behavior'] = dict(preparation=prep['status'],deterministic=a['deterministic'],
            stream_valid=a['stream']['valid'],stream_observed=a['stream']['observed_valid_mass_vectors'],
            stream_bits_per_episode=a['cumulative_bits_per_episode'],
            cumulative_distributions=a['episode_cumulative'],stream_exact=a['stream']['budget_qualified_exact_posterior_matches'],
            stream_well_formed_exact=a['stream']['observed_exact_posterior_matches'],
            probe_valid=a['probe']['valid'],probe_exact=a['probe']['budget_qualified_exact_posterior_matches'],
            masked_valid=a['diagnostics']['valid'],masked_exact=a['diagnostics']['budget_qualified_exact_posterior_matches'],
            stream_curve=[ep['eligible_bits'] for ep in a['stream_curve']],
            focal_probe_curve=[ep['eligible_bits'] for ep in a['probe_curves']['5']],
            focal_mask_gains={k:v['masked_minus_full_bits'] for k,v in a['masked_contrasts'].items() if k.endswith('/5')},
            unequal_prior=a['unequal_prior_stream'],stream_reasons=a['stream']['reasons'],
            calibration=a['stream']['top_label_calibration'],mean_brier=a['stream']['mean_multiclass_brier'])
        row['resources']=dict(generator_bytes=r['source_bytes'],constructor=r['constructor'],
            preparation=prep,service_start_ns=start.get('service_start_ns'),shutdown_ns=close.get('shutdown_ns'),
            close_job_peak_commit_bytes=close.get('worker_memory',{}).get('job_peak_commit_bytes'),
            timing_by_endpoint=r['timing_by_endpoint'])
    return dict(enrollment=summarize(folder),cases=cases,alias_fractions=behavior.get('alias_fractions'),
                episodes=behavior.get('episodes'),sampled_assignments=behavior.get('unique_assignments'))


def main():
    results=[for_round(RESULTS/n) for n in ('learn-late-r1','learn-late-r2')]
    dest=RESULTS/'learn-late-r2'/'round-comparisons.json'
    raw=(json.dumps(results,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if dest.exists():
        if dest.read_bytes()!=raw:
            raise ValueError('Previously exported round comparisons differ')
    else:
        with dest.open('xb') as out:
            out.write(raw)
    print('Reproduced both original cohorts in registration order.')


if __name__=='__main__':
    main()
