# RWSP sequence-rule pilot results

On November 29, 2026, GPT-6.2 Sol and Gemini 3.5 Flash-Lite each ran two independent construction attempts. The evaluator generated nine shared eight-bit sequence rules after all four attempts ended. Both models were configured for high reasoning and received up to two actions with an 8,192-token output limit per request. The study used a shared $2 estimated API spend cap.

| Metric | GPT-6.2 Sol | Gemini 3.5 Flash-Lite |
| --- | ---: | ---: |
| Frozen programmers | 2/2 | 0/2 |
| Valid specialist generations | 18/18 | 0/18 |
| Exact sequence rules | 18/18 | 0/18 |
| Correct individual assignments | 4,608/4,608 | 0/4,608 |
| Estimated API cost | $0.077588 | $0.064243 |

Sol solved all six attempt-task pairs in each of the one-count, two-count, and conditional tiers. Each Sol attempt submitted on its first action. Its programmers used 575 and 594 scalar work units per generation under the 250,000-unit limit. The two perfect submissions establish a ceiling for Sol in this pilot.

Gemini exhausted both two-action budgets. Its first attempt produced an invalid row program for development testing and an invalid final action. Its second attempt completed a development test with a behavior mismatch, then returned an incomplete final action. The provider reported 8,476 output and thinking tokens together for that final call, above the configured 8,192-token limit. There was no accepted submission on that call, and every scheduled attempt was observed. The estimated total cost was $0.141831 at standard paid rates. No reported usage was missing. [Gemini usage fields](https://aistudio.google.com/api-reference/interactions-api?api-version=v1#Resource:Usage)

The human-engineered programmer solved all nine holdout tasks. Constant-zero and swapped-weight controls each failed all nine. Offline replay regenerated the same manifest, checked the artifact digests, and reproduced the assignment-level outcomes. The original circuit smoke test passed all 16 inputs.

The nine rules characterize each frozen programmer. The independent sample remains two construction attempts per model, so these results describe the two tested configurations on this draw. The sequence suite increases the computation B must derive from each rule. It still yielded perfect scores on both Sol attempts.

The [protocol](sequence-pilot.md) defines scoring and the run interface. Extract the evidence archive and run `python -m rwsp.sequence_pilot replay <extracted-run-directory>` from the source checkout to re-score the artifacts without provider access.
