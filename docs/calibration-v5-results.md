# Mixed benchmark v5 calibration results

The November 29, 2026 calibration gave GPT‑6.2 Astra two independent generous-budget constructions at high reasoning. The private draw excluded the v3 and v4 manifests. It supplied the same nine goals and 72 fresh instances after both construction attempts closed. The evaluator ran from commit `bfa4f93c9a4e5f1994ca1d3176fb5252310c66c0`. The shared manifest digest is `3fb5e98953c042c49b3b4a1c22c093776fbc124e885f9e63617d776471f671b4`.

| Generous attempt | Construction | Exact tasks | Correct instances |
| --- | --- | ---: | ---: |
| First | Valid frozen programmer | 9/9 | 72/72 |
| Second | Invalid numerical construction program | 0/9 | 0/72 |

The first programmer solved all three families, including the new dense recurrent relational tasks. The second attempt's submission failed construction validation before B could generate any specialist. Its failed tasks count in the scheduled-attempt scores. Behavioral headroom requires incorrect predictions from valid specialists.

The human-engineered programmer, conventional controls, and standalone analytical control passed 9/9 tasks and 72/72 instances. The fitted hypernetwork emitted nine valid bundles and passed 0/9 exact tasks and 11/72 instances. The three relational tasks all exposed errors in the four-edge shortcut. Conditioning swaps and independent checks passed in each family.

The recursive pipeline, direct A-to-C and direct solving each scored 3/3 tasks and 24/24 instances on the paired subset. That subset used the first task in each family and paired with the first generous attempt.

All 29 requests returned completed status. Known v5 usage was **$1.670440**, including $0.988056 for construction, $0.529136 for direct specialist construction and $0.153248 for direct solving. Across v3, v4 and v5, estimated usage totaled $6.976008. The guard accounted for $7.200856 against the authorized $25 combined cap, including the unresolved $0.224848 v3 reservation.

Offline replay reproduced the scores, frozen artifact, controls, paired comparisons and request accounting. Release registration rejected v5 because a valid construction reached 100% on the shared holdout. [Calibration protocol](mixed-calibration.md)
