# DL-THRESHOLD-OAI2 · unranked

The fresh OpenAI threshold comparison closed December 5, 2026 under its prospective early stopping rule. Two episodes were jointly complete in block one and none in block two. A directional result required 15 of 16 jointly complete episodes, including seven in each block, a block-stratified paired interval excluding zero, matching block directions, and a result robust to legal values for missing forecasts. A paired loss estimate and interval were ineligible. The worst-case range for GPT-6 minus GPT-5.6 stream loss was −74.618 to +75.382 bits per episode.

| Configuration, reasoning off | Sent / scheduled | Forecasts returned | Valid stream positions / 96 | Complete episodes / 16 | Loss on own complete episodes | Expected Bayesian regret on own complete episodes |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna | 22 / 96 | 21 | 20 | 2 | 11.577 bits/episode | 7.111 bits/episode |
| GPT-5.6 Luna | 22 / 96 | 22 | 22 | 3 | 16.545 bits/episode | 10.474 bits/episode |

The complete-episode averages cover different episode sets. Descriptive probes had 40 and 44 valid positions respectively, out of 192 per model. The configured input limit was 512 tokens and the output limit was 128.

In episode two GPT-6 Luna delivered a forecast that failed the required array format. In episode four its fourth forecast request returned HTTP 400, code `invalid_response`, with the message “Request blocked.” The receipt supplied neither a recoverable response ID nor usage. It did not identify a cause. OAI1's earlier rejection had supplied a different code and an explicit policy message. The OAI2 operator preserved the full reservation, stopped the lane and sealed all 148 unsent slots as the joint coverage requirement had become unreachable. No request was repeated or replaced.

| Configuration | Verified input / output / reasoning tokens | Usage-priced cost | Unresolved |
|---|---:|---:|---:|
| GPT-6 Luna | 4,976 / 299 / 0 | $0.0006471 | $0.0001280 |
| GPT-5.6 Luna | 5,216 / 306 / 0 | $0.0014104 | $0 |
| **Total** | **10,192 / 605 / 0** | **$0.0020575** | **$0.0001280** |

Including the new hold, OAI2 occupied $0.0021855 of the approved $0.0393216. Total unresolved reservations across studies are $4.040005. Costs are derived from verified usage at registered tariffs. A project invoice was unavailable.

The restricted round manifest SHA-256 is `46bdaa1f187c5954dbfb26871d1742d66472de6481dd83795f198ac96ebad33c`. The score-input seal is `4fdd5929ec4ec5f1460dace05a9af56bed4ac6fc5ab7bf9a5ebb092eacbeb8fd` and the restricted archive SHA-256 is `b93690cee4020f9c9129755da7dec7264dea0353994159ad4351d2811fd31055`.

[Reproduction instructions](reproduce.md) · [Reviewed measurements](reviewed.json) · [Frozen registration](registration.md)

