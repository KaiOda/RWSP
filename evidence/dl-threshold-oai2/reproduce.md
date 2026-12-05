# Reproduce DL-THRESHOLD-OAI2

From a checkout of the RWSP Pages branch `codex/rwsp-observatory`, run:

```sh
python -B tools/oai2_profile.py
python -B tools/build.py
python -B tools/verify.py
```

The verifier checks the reviewed JSON checksum, all 192 scheduled positions at the request level, token limits, lane exposure, valid-position totals, and episode-level operational loss. It uses the episode aggregates to recompute joint coverage, a 10,000-resample block-stratified paired interval when eligible, the direction in each block and the worst-case interval with all missing stream forecasts assigned their most favorable or unfavorable legal loss. The ranking decision requires agreement across these checks. Scores in the two prior-configuration blocks are paired on episodes; the repeated probes are descriptive.

The [public measurements](reviewed.json) include all 16 episodes, each model's complete-episode loss, expected Bayesian regret, reference contrasts, uncertainty, resource usage and missingness. Monetary amounts in the JSON use integer nano-USD. The original operator additionally replayed independent reference predictions, provider receipts, exposure and dispatch history from restricted evidence. The public verifier starts at the aggregate. All commands above work offline; no key is required.

[Registration](registration.md) · [Frozen enrollment](enrollment.json) · [Disposition](README.md)

