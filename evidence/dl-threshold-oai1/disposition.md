# Scientific disposition · DL-THRESHOLD-OAI1

The threshold task left measurable room for improvement for GPT-5.6 Luna with reasoning explicitly disabled. The study could not establish a behavioral difference between the two Luna configurations. They shared zero complete stream episodes and zero complete probe episodes. Each comparison required 15 of 16, including seven in each block.

## Results

| Registered configuration | Forecasts sent / scheduled | Delivered | Valid stream positions | Valid probe positions | Complete stream / probe episodes |
|---|---:|---:|---:|---:|---:|
| GPT-5.6 Luna, none | 112 / 112 | 112 | 96 / 96 | 217 / 224 | 16 / 12 |
| GPT-6 Luna, none | 4 / 112 | 3 | 3 / 96 | 6 / 224 | 0 / 0 |

GPT-5.6 Luna used 13.100 bits per six-outcome stream episode, with a block-stratified 95% episode-bootstrap interval of 7.450 to 19.228. The exact weighted Bayesian reference used 2.492 bits and a prior-only predictor used 3.210 bits. The paired excess over prior-only was 9.890 bits per episode (95% interval 3.991 to 16.357). Expected regret relative to the optimal legal Bayesian grid forecast was 12.333 bits per episode. Realized excess over the reference was 10.608 bits. Nine of 96 stream probabilities matched the exact grid predictions. These are observations about this model configuration, disclosed task and panel.

Across the 12 complete withheld-probe episodes, GPT-5.6 Luna used 59.253 bits per episode. Seven probe probabilities were invalid across six calls. Valid stream positions in those calls retained their original scores. The loss on all scheduled probe positions, including the registered missing-position penalty, was 59.498 bits per episode. Repeating the two probes across checkpoints supplies a learning curve but does not produce additional independent episodes.

GPT-6 Luna returned three valid forecast vectors before its fourth request received HTTP 400 with provider code `invalid_prompt`. That request had no verified usage or recoverable response ID. The operator stopped the lane and retained 108 unsent slots. Its 93.889 all-scheduled stream bits per episode include 1,488 penalty bits across 93 missing positions. Its complete-episode behavioral loss and expected regret are unavailable. No replacement request was sent. GPT-5.6 Luna completed independently.

## Resources and custody

| Configuration | Verified input / output / reasoning tokens | Usage-priced cost | New unresolved exposure |
|---|---:|---:|---:|
| GPT-5.6 Luna | 26,832 / 1,517 / 0 | $0.0071868 | $0 |
| GPT-6 Luna | 695 / 45 / 0 | $0.0000920 | $0.0015360 |
| Total | 27,527 / 1,562 / 0 | $0.0072788 | $0.0015360 |

The prior unresolved balance was $4.038341. The combined outstanding reservation is $4.039877. The new metered amount and reservation together occupy $0.0088148 of the $0.5619712 authorized envelope. Invoice reconciliation is unavailable. The returned model identifiers match both registered aliases. No additional serving fingerprint was supplied. The run took place December 4 Pacific time (December 5 UTC).

The restricted round manifest SHA-256 is `b648e3c355e6837840ce24801366f7df8276cbae17dab4e166706bb00f2d7f5a`. The science input seal is `389ea8c12439f2d1b72886e1f39fea4e6db33e66422453c056981796272f6ed5`. The restricted evidence archive SHA-256 is `9f0b03336ed0915f6d87304fc957b0ecbd6052abcef15e37ffdd7a161b335cb8`.

The scheduled enrollment is closed. The public results support evaluation of direct probability forecasting relative to calibrated controls in this task. Cross-model behavioral discrimination, population-level rankings and general learning ability remain unresolved. [Public measurements](reviewed.json) · [Reproduction instructions](README.md)

