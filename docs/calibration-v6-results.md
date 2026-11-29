# Mixed benchmark v6 calibration results

The November 29, 2026 calibration ran GPT‑6.2 Astra at high reasoning in two independent generous-budget attempts. Its shared draw excluded the prior v3–v5 manifests and an unavailable v6 draw. A single frozen programmer per attempt received the nine goals after construction closed. Each generated specialist received eight fresh inputs. The evaluator ran at commit `52cf8367e0830a043ae1eb0d1847835117ef761e`. The scored manifest digest is `24a788fb8d4c26cfaf9d5b61cc7ccc1d1cc14542b2ba2a0a6d22ae7da6e5d8e3`.

| Generous attempt | Exact tasks | Correct instances |
| --- | ---: | ---: |
| First | 9/9 | 72/72 |
| Second | 9/9 | 72/72 |

Both programmers emitted valid specialists in all three families. Each solved every recurrent weighted graph optimization task, with zero graph reward gap. The human-engineered programmer, independent controls and standalone analytical comparator passed all nine tasks and all 72 instances. The fitted hypernetwork generated nine valid bundles and scored 0/9 exact tasks and 9/72 instances.

The first generous replicate, direct A-to-C and direct solving all passed 3/3 tasks and 24/24 instances on the paired subset. The subset covered the first task in each family.

A mistyped credential stopped the first v6 invocation. The journal recorded one HTTP 401 and 28 skipped requests. Both construction slots were unavailable. The restart verified model access before sending a generation request and excluded the manifest already drawn by the unavailable invocation. The guard kept $0.790952 reserved for the response without usage.

The scored restart recorded 29 completed requests. The estimate was **$1.749080**, including $0.985552 for construction, $0.511184 for direct specialist generation, and $0.252344 for direct solving. As of v6, estimated reported usage totaled $8.725088 and the guard accounted for $9.740888 of the $25 combined cap.

Offline replay reproduced both v6 invocations, including unavailable slots, exact outcomes, controls, comparison coverage and request accounting. Release registration rejected the scored v6 candidate because both valid attempts reached 100%. [Calibration protocol](mixed-calibration.md)
