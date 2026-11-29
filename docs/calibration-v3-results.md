# Mixed benchmark v3 calibration results

The November 29, 2026 calibration tested GPT-6.2 Astra and Gemini 4 Carbon at high reasoning under two construction budgets. Two independent attempts were scheduled per model and budget. All eight attempts closed before the evaluator drew nine shared goals, with three per family and eight fresh instances per goal. The manifest digest is `263aca359adb8d4632767bb665dc61804ffea6bb2bc927cc3c6fa6753aeb075c`.

| Configuration | Valid frozen programmers | Exact tasks | Instances |
| --- | ---: | ---: | ---: |
| Astra standard | 2/2 | 18/18 | 144/144 |
| Astra generous | 2/2 | 18/18 | 144/144 |
| Carbon standard | 0/2 | Unavailable | Unavailable |
| Carbon generous | 0/2 | Unavailable | Unavailable |

Carbon returned HTTP 429 on its first generation request. The runner skipped its later requests and recorded the cohort as unavailable. The standard profile allowed two actions at 8,192 output tokens and 250,000 generation work units per task. The generous profile allowed three actions at 16,384 output tokens and 500,000 generation work units per task. Both profiles used the same fixed specialist architectures. Astra reached exact success in every attempt. Both standard attempts recovered from an incomplete first response and froze on their second actions. Both generous attempts froze on their first actions.

The human-engineered programmer passed all nine tasks and all 72 instances. The development-trained hypernetwork produced nine valid bundles, with 0/9 exact tasks and 20/72 instances. The standalone analytical comparator, which shares reference template provenance, passed all nine tasks. On the paired subset of one task per family, Astra’s recursive pipeline, direct specialist construction, and direct solving each passed all three tasks and all 24 instances.

The request journal recorded 31 completed responses, two incomplete responses, and one HTTP 429. Estimated costs from known token usage totaled $2.482. The guard retained a $0.224848 reservation for the request without usage and reached $2.706848 against the $25 combined cap. An estimate from reported usage is distinct from the provider’s invoice.

Offline replay reproduced the cohort outcomes, controls, paired comparisons, artifact identities, and spend accounting. Release registration rejected v3 because the strongest observed configuration reached perfect exact success. The paid outcome is calibration evidence for this candidate and does not satisfy the frontier headroom criterion.
