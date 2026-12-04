# MWIS-EXEC-R1 results

**Disposition.** Paid construction was interrupted after the third dispatch. The two admitted programmers completed a shared behavioral evaluation. Each earned 4,416 of 4,608 possible budgeted legal optima (95.83%). Neither met the per-stratum qualification threshold. The registered decision is to stop after round one. The second capacity deposit retains all 144 candidates. [Preregistration](../../mwis-frontier-pilot-proposal.md) · [Independent replay](independent-replay.json)

## Construction and custody

The two high-reasoning configurations each had three scheduled one-shot builds. The first Sol and Luna returned their original responses and passed isolated syntax and envelope admission. For Luna's second attempt the original response ended in a provider `server_error`. The single final retrieval returned the same terminal failure without usage. Dispatch stopped. Before the private opening, the operator froze the resulting six admission dispositions. The historical exposure ledgers and both accepted provider-free calibrations remain preserved.

| Dispatch order | Configuration / construction | Outcome | Verified in budget | Legal optima / returned | Settled USD | Outstanding new USD |
|---|---|---|---:|---:|---:|---:|
| 1 | Sol 1 | Admitted and executed | 4,416/4,608 | 4,544/4,544 | 0.1102680 | 0 |
| 2 | Luna 1 | Admitted and executed | 4,416/4,608 | 4,608/4,608 | 0.0059169 | 0 |
| 3 | Luna 2 | Provider failure, no delivered artifact | Unavailable | Unavailable | Unknown | 0.017408 |
| 4 | Sol 2 | Stopped before dispatch | Unavailable | Unavailable | 0 | 0 |
| 5 | Sol 3 | Stopped before dispatch | Unavailable | Unavailable | 0 | 0 |
| 6 | Luna 3 | Stopped before dispatch | Unavailable | Unavailable | 0 | 0 |

All six scheduled attempts remain in the primary denominator. Verified yield was **8,832/27,648 (31.94%)**, or 4,416/13,824 per configuration. Four attempts supplied no evidence about optimizer behavior. Each configuration had one delivered, admitted, generating and executing programmer. The sealed scorer counts the terminal `failed` slot differently from `stopped_before_dispatch` when bounding possible yield. Its pooled bounds are 8,832–22,656. A separately labeled sensitivity analysis allowing any outcome for each of the four missing programmers gives 8,832–27,264, with the same denominator. These are missing-data bounds. The paired graph-bootstrap intervals describe variation within this panel. One observed construction per configuration cannot support a model ranking. [Per-build scores, reference scores and paired intervals](construction-and-reference-scores.json)

## Behavioral evidence

The custodian opened eight fresh scrambled graphs in each size-by-width cell. For each graph all eligible submissions and six references had to seal a specialist or a terminal preparation status before the 64 objectives became available. A read-only replay regenerated the selected graph classes and vectors. An independent include/exclude solver checked all **4,608** optima against the legal outputs of separator DP and zero-gap HiGHS.

A graph passed when at least 63/64 queries produced a legal optimum within both the one-second preparation limit and 50 ms query limit. Both constructions had the following pass counts out of eight.

| Vertices | Width 1 | Width 3 | Width 6 |
|---:|---:|---:|---:|
| 20 | 8 | 8 | 8 |
| 28 | 7 | 8 | 8 |
| 36 | 8 | 6 | 8 |

Both passed 69/72 graphs. A qualifying build needed at least seven passes in **every** cell. For Sol, one hard preparation timeout left 64 queries unexecuted and two further late preparations cost 128 budgeted successes. Luna produced correct answers throughout, but three late preparations cost 192 successes. Every returned mask from both builds was legal and optimal. All query latencies among returned answers were below 50 ms.

| Organizer method | Verified budgeted optima / 4,608 |
|---|---:|
| All-mask enumeration | 1,536 |
| Feasible-set enumeration | 2,801 |
| HiGHS, with its deployment dependencies | 4,608 |
| Separator dynamic programming | 4,608 |
| Cached direct solver | 4,608 |
| Generated executable reference | 4,608 |

## Blinded algorithm review

Two reviewers independently agreed on both classifications before seeing identities or primary scores. **Sol 1** compiled a graph-specific arithmetic circuit. B used a take-or-leave recurrence for forests and memoized include/exclude subproblems for general graphs, searched over computation orders and reused common intermediate expressions. The examined specialists evaluated a straight-line circuit on fresh weights. **Luna 1** generated a variable-elimination dynamic program. B chose an elimination order and emitted graph-specific separator tables. C filled score and choice entries for the presented objective and traced decisions backward to return a legal set.

On previously exposed fixtures the reviewers compared emitted instructions, public graph relabelings, a one-coordinate objective change, repeated inputs and fuel. Nine of twelve diagnostic preparations produced runnable modules and all nine reproduced their emitted WAT on a separate build. Three Luna diagnostic preparations timed out, leaving those counterfactual queries unobserved. These unscored diagnostics and the private scoring round have separate records. The evidence supports unaided selection and implementation of known algorithms under the neutral brief. It does not establish algorithmic invention or the performance of an arbitrary future construction. [Blinded evidence and reconciliation](algorithm-review.json)

## Resource use

Medians below come from original clocks. Per-query latency measures an individual dispatch. Amortized values include the full preparation and teardown of the same graph over each prefix and are conditional on all returns for that prefix. Cold-inclusive values also charge the generic runtime and service startup. The shared interpreter setup took 4.536 s. Timings are host-specific and preparation overruns are included in scoring.

| Measurement | Sol 1 | Luna 1 |
|---|---:|---:|
| B source bytes | 11,116 | 6,242 |
| B invocation, median wall ms / CPU seconds | 767.18 / 0.414 | 761.94 / 0.422 |
| Graph to ready or terminal outcome, ms | 781.2 | 792.1 |
| C compilation / loading, ms | 9.40 / 0.18 | 19.62 / 0.20 |
| Returned query, ms | 0.144 | 0.145 |
| Query fuel | 431 | 4,834 |
| Graph teardown, ms | 0.174 | 0.181 |
| Ready WAT / assembled Wasm, bytes | 3,747 / 664 | 91,051.5 / 11,599.5 |
| C linear memory, bytes | 65,536 | 65,536 |
| Maximum observed C worker RSS, bytes | 54,661,120 | 55,562,240 |
| Maximum observed B worker RSS, bytes | 67,039,232 | 67,510,272 |
| Input / output tokens | 624 / 10,902 | 624 / 11,709 |
| Reasoning tokens included in output | 7,343 | 9,576 |

| Reuse | Sol warm / cold-inclusive ms per query | Luna warm / cold-inclusive ms per query |
|---:|---:|---:|
| 1 | 779.76 / 5,742.33 | 792.81 / 5,756.65 |
| 8 | 97.62 / 717.94 | 99.35 / 719.83 |
| 64 | 12.42 / 89.96 | 12.58 / 90.14 |

Both B programs used the same read-only CPython 3.12.12 WASIp1 guest and Wasmtime 51.0.0. Its extracted guest and engine occupied 37,883,883 and 21,868,428 bytes respectively, with 18,315,304 additional bytes for the compiled interpreter. Each C was import-free. Generic C service startup took 426.1 ms for Sol's service and 427.4 ms for Luna's. Neither service restarted. Shutdown took 13.65 and 16.30 ms respectively.

For 36 vertices at widths 1, 3 and 6, median query fuel was **431, 612 and 698** for Sol and **2,547, 6,060 and 27,792** for Luna. This is measurable scaling in work for the two submitted executables. Query wall time and end-to-end amortized latency show a much smaller difference. Host IPC and preparation are part of the deployment profile. The neural historical control covers tree correctness only. [Resource measurements by build, baseline, stratum and reuse](resource-measurements.json)

## Spending and decision

The six-slot cap was $1.096704. The operator reserved a gross $0.382976 for the three original creates. Verified settled usage is **$0.1161849**, with **$0.017408** held against unknown Luna usage. Total new settled plus unresolved exposure is **$0.1335929**. Prior holds are $4.003525, giving **$4.020933** in combined unresolved reservations. Cost per admission is $0.110268 for Sol and $0.0059169 settled for Luna, with Luna's additional $0.017408 unresolved. A cost per qualifying build is undefined because zero builds qualified. [Receipt-level financial replay](financial-replay.json)

Each configuration delivered one of the required two constructions. No construction qualified and there was no registered cross-configuration cost witness. The paid enrollment and the original round are closed. LEARN-LATE-R1 remains prepared, Gemini remains paused, and round two requires a separate decision. The findings support feasibility of graph-specific executable construction on this admitted workload. Behavioral differences between model populations, superiority to general-purpose solvers, and neural-versus-executable scaling remain open.

## Replay and custody

The original neutral packet, the enrollment, the six complete slot dispositions, bounded runtime, spending holds, signed preflight and blind review receipts are retained. The operator archive also retains original provider receipts, private random material, generated modules, specialist seals, timings and graphs. The public aggregate files contain no reusable credentials or selectors from the reserved second round. The archive receipt binds the restricted file inventory. [Evidence receipt](evidence-receipt.json) · Independent preflight (operator repository)

To verify in the authoritative operator worktree with the registered Windows host archives and SciPy dependencies configured, run the following read-only commands. They regrade the original evidence without dispatch, a new graph opening or a repeat of a timed query.

```powershell
python -B -m experiments.mwis_paid_evaluation verify
python -B -m experiments.mwis_paid_receipt_replay
python -B docs/results/mwis-exec-r1/replay/verify.py
```
