# Study 44 · Interrupted Adaptive and Direct Learning comparison

Study 44 stopped in its first round when one Sol forecast remained queued for 60 minutes. The operator cancelled it once under the approved queue rule. The round never reached its final seal, and round 2 did not enroll. The independent review confirmed the interruption. The study contributes no scored model comparison or new rank to the RWSP capability profile.

## What reached closure

| Administrative outcome | Round 1 | Round 2 | Study total |
| --- | ---: | ---: | ---: |
| Registered construction slots | 12 | 12 | 24 |
| Construction slots closed | 12 | 0 | 12 |
| Registered hosted forecast requests | 144 | 144 | 288 |
| Forecast requests closed | 86 | 0 | 86 |
| Acknowledged requests across both stages | 99 | 0 | 99 |
| Requests closed before the stop | 98 | 0 | 98 |
| Requests cancelled under the queue rule | 1 | 0 | 1 |
| Scheduled requests never sent | 57 | 156 | 213 |

All twelve round 1 construction slots closed before two private draws produced 128 episodes. Those panels are now exposed. Luna closed 45 of its 72 scheduled first-round forecast requests and Sol closed 41 of 72. These counts describe transport and enrollment. Measuring forecast validity, output correctness, complete execution and behavioral sensitivity requires scored evidence.

## First-round construction admission

Ten of twelve closed builds passed artifact admission. Sol admitted three of three fixed programmers and three of three cached direct learners. Luna admitted two of three in each role. Admission describes the artifact check before behavioral scoring. The study stopped before either role received a sealed panel score.

The public measurement file includes all twelve individual dispositions, construction tokens and costs. For admitted artifacts it also records serialized size, static preparation work and work per query.

## What the registration would have tested

The registration allocated three fixed-programmer and three cached-direct construction slots per model in each independent round. The primary endpoint was Luna minus Sol mean full-history Bayesian regret in bits per withheld double-shift probe among complete cached direct learners. Qualification required at least two of three complete builds per compared cell in each round, a difference of at least 0.05 bits per probe in the same direction in both rounds, and a construction interval excluding zero. The conditional Direct Learning comparison additionally required at least 90% strict valid-position coverage for each model in each round and complete final full-history vectors on both sampled blocks.

The interrupted enrollment has no published score, empirical coverage estimate, model contrast or uncertainty interval. The planned cross-context and masked-history analyses also remain unscored. The 21 historical configurations and attempts in the immutable v1.0 preview retain their original results.

## Release-gate decision

RWSP v1.0 remains an experimental research preview. Gate 7 retains public admission of the linked adaptive family. The mixed Explicit holdout remains ineligible. The one-shot v1.1 calibration stopped before measurement when the Windows CPU-affinity check failed. Its solver also lacked a complete joint-capacity certificate. Both engineering limitations are deferred to a separate future version.

Gate 8 still lacks two independently sealed fresh cohorts. Gate 9 has no qualifying behavioral sensitivity result from this study. Gate 10 gains auditable construction-admission and interruption counts. Existing engineering and public-preview reproduction results stand. The archived planning study (#41) reached ceiling, including an exhaustive planner. The original linked cohort (#40) ended before its private draw. Neither supplies a replacement round for #44.

## Accounting and evidence

The campaign’s metered amount was **$0.3570254** against the **$14.570640** authorized ceiling. The cancellation initially retained the full **$0.066560** slot reservation. Authenticated usage later established **$0** for that slot. The original reservation remains visible in the historical ledger. The **$4.003525** of unresolved reservations from earlier studies belongs to those studies.

| Model and stage | Acknowledged | Closed | Input tokens | Output tokens | Metered USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Luna, construction | 6 | 6 | 4,728 | 80,165 | $0.0405553 |
| Luna, forecast | 45 | 45 | 12,496 | 62,413 | $0.0324561 |
| Sol, construction | 6 | 6 | 4,728 | 17,192 | $0.1813760 |
| Sol, forecast | 42 | 41 | 11,344 | 7,995 | $0.1026380 |

The independent terminal review bound the operator archive and its separate receipt to the following SHA-256 digests. These commitments identify the retained evidence. The aggregate measurement file is the public record.

| Evidence | SHA-256 |
| --- | --- |
| Operator-held interrupted archive | `5c0beb10caed260e37fad7c51227f2f5ca3ae3b78cca1b5a4a6a81d65957f276` |
| Independent review receipt | `713d8b0d0ebaf4892ce1617170f32df793257d1e51d0fb9b6e98dabcbe646c6f` |

[Public measurements](public-44-measurements.json) · [Capability profile](index.html#study-44) · [Rights and attribution](rights.html)

RWSP contributors. This follow-up to the v1.0 experimental research preview is licensed under CC BY 4.0 for original text and the presentation of measurements.
