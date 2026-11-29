# Mixed benchmark v4 calibration results

The November 29, 2026 calibration ran GPT‑6.2 Astra at high reasoning. It scheduled two independent constructions per profile and drew the same nine goals for all attempts after they closed. Each goal had eight fresh instances. The v4 draw excluded the exposed v3 manifest. The shared v4 manifest digest is `a0d9428b68b30073215d8888c66ff3a47bc5f5ccc2810ea5b6e1ab747a5c9f62`. The calibration used evaluator commit `21799ad6013aff090677f7d260b6bf894637c400`.

| Profile | Valid frozen programmers | Exact tasks across scheduled attempts | Correct instances across scheduled attempts |
| --- | ---: | ---: | ---: |
| Generous | 2/2 | 18/18 | 144/144 |
| Standard | 1/2 | 9/18 | 72/144 |

Each valid freeze scored 9/9 exact tasks and 72/72 instances. The generous attempts submitted valid programmers on their first actions. Both standard attempts hit the first response's 8,192-token ceiling. One recovered and the other exhausted its two-action budget.

The human-engineered programmer and conventional controls passed all nine tasks and all 72 instances. All admitted strata passed their independent and task-conditioning controls. The fitted hypernetwork generated nine valid bundles and scored 0/9 exact tasks and 5/72 instances. The standalone analytical comparator, which shares reference template provenance, scored 9/9 and 72/72.

The first generous replicate and direct A-to-C each passed 3/3 exact tasks and 24/24 instances on the paired subset with one task per family. The direct solver passed 2/3 and 22/24, with both misses in graph cases. One direct solve response stopped at its token limit.

The journal recorded 29 completed and four incomplete responses. The v4 estimate was **$2.823568** for reported usage, including $2.267968 for construction, $0.339536 for direct specialist construction and $0.216064 for direct solving. Across both calibrations, the guard accounted for $5.530416 of the $25 combined cap. That includes $0.224848 reserved for unreported v3 usage.

Offline replay reproduced the recorded scores, frozen artifacts, controls, paired comparisons and request accounting. Release registration rejected the observed perfect attempts. These scores document calibration saturation and remain outside release rankings. [Calibration protocol](mixed-calibration.md)
