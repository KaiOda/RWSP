# DL-THRESHOLD-OAI1 · public reproduction

This exploratory Direct Learning study scheduled two OpenAI configurations to forecast the same 16 episodes. There were 112 one-shot stateless forecasting opportunities per configuration. The scoring unit is an episode. Six stream predictions and 14 withheld-probe predictions per episode have separate endpoints. The higher-level construction experiments on this site have different units of analysis.

## Reproduce the public results

From the root of the `codex/rwsp-observatory` branch, with Python 3.12 or later:

```shell
python -B tools/replay_direct_learning.py
python -B tools/build.py
python -B tools/verify.py
```

The first command checks the SHA-256 of the reviewed export, reconstructs published values from episode aggregates, and verifies that the website's data matches. It checks the episode and block coverage requirements independently for the stream and withheld probes. When eligible it recomputes the paired loss contrast and block-stratified bootstrap. The remaining commands rebuild the static pages and verify their local links and historical records.

- [Reviewed public measurements](reviewed.json) include episode-level and block results, checkpoint curves, calibrated reference scores, classification of missing reports, financial accounting and latency.
- [Release digest](reviewed.sha256) identifies the exact exported bytes.
- [Frozen enrollment](enrollment.json) and [scoring and custody protocol](protocol.md) define the two configurations, incentives, timing, spending envelopes and endpoints.
- [Experimental disposition](disposition.md) reports coverage, behavior and the limits of interpretation.

## Restricted replay

The operator retains the original requests, stored raw responses, request identifiers, draw seeds, journal, signed-off launch evidence and exposed query schedule. Restricted replay verifies original response identity, eligibility, timing, charges, panel hashes and individual Q16 forecasts before recomputing all behavioral measures. The public verifier starts at the redacted episode-level evidence. Its loss checks do not require anyone to resend an API request.

A usage-priced amount is calculated from verified receipt tokens at the frozen tariff. A missing invoice has a null value. Outstanding holds remain separate. A configuration without a complete episode has no complete-episode behavioral score. Scheduled loss includes the registered 16-bit charge per missing position.

