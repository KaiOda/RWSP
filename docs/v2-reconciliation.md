# Final provider-free MVP disposition

The [parent design issue](https://github.com/KaiOda/RWSP/issues/48) and [final reconciliation issue](https://github.com/KaiOda/RWSP/issues/58) track the two-family calibration and its stopping decision.

Both original calibrations reproduced. Learning qualifies for single-stage usefulness and eventual focal predictability in each sampled condition. Optimization qualifies for equal-quality deployment-cost comparison at reuse one and four on the registered host. The joint correction allowance closed unused. The four original family/batch openings and eight original graph-values openings are the complete calibration record. No corrected batches were opened. Signed reconciliation payload (operator repository) · Operator signature (operator repository)

| Family | What the two batches establish | Failed or unavailable |
| --- | --- | --- |
| Finite transformations | All six episodes had ambiguous focal outputs before the first reveal. Each first A observation resolved that episode's focal prediction. Direct's mean cumulative stream loss exceeded the full adaptive learner's by 12.691 and 11.634 bits per episode in batches 1 and 2. Both adaptive arms matched the exact reference at all checkpoints. | Each episode cleared only one adjacent gain threshold. Intermediate focal ambiguity occurred at 0/3 checkpoints. Neither later B reveal improved the unfamiliar-semantics focal prediction. |
| Static conflicts | All six arms achieved legal optima on every offered vector. The program met the 20% and 1 ms cost margins against the neural specialist in all eight graphs at each reuse. | Every paired legal-optimal rate difference was zero. The 0.25 behavioral-sensitivity gate failed in both profiles. Portable resource dominance and general planning remain unestablished. |

These are descriptive comparisons of the fixed paired classes and scripted builds. Population intervals, between-build precision, confirmatory comparisons and equivalence remain unavailable. Neither family establishes frontier-model discrimination, independent algorithm discovery by a constructor, or incremental measurement value beyond ordinary programming. Learning results by episode (operator repository) · Optimization results by graph and reuse (operator repository)

## What the replay checks

The review supplement reports exact top-label calibration and majority-decision errors for all six original learning episodes. It also documents recovery of completed optimization arms after an interrupted original or incomplete publication. Supplement and offline commands (operator repository) · Learning counts by condition, arm and checkpoint (operator repository)

- **Learning.** Signed batch indexes and cell markers bind all six original episodes. The replay independently maps the original signed entropy to weighted banks, reruns all nine arms and compares deterministic artifacts, schedules, forecasts, work, grades, reasons, summaries and family gates. A separate step-by-step interpreter checks the 252 executable, neural and reference vectors against exact bank masses. Each arm delivered 12/12 stream and 30/30 probe predictions per batch. All 756 arm slots had finite scores.
- **Optimization.** The replay derives each seed and vector from its signed opening, checks fresh B and C seals and reruns the six arms. A separate enumeration over vertex combinations checks all 32 vector optima and 192 returned subsets. Each arm supplied 4/4 and 16/16 eligible successes per batch at reuse one and four. Reuse one shares the first vector of reuse four. All eight cells reproduced as canonical JSON. Each original supplementary `cells_reproduced` flag remains false. In each case only the width certificate's clique differed in Python container type. Original diagnostic and digests (operator repository)
- **Timing.** All 72 learning and 36 optimization stage medians met the registered tolerance in the sealed reconciliation. The larger median must be at most five times the smaller plus 100 µs. The final replay independently records OS, Python, SQLite and Node versions. The original optimization first-replay receipts record comparisons without their own host stamp. A new run reports its host, observed divergences and currently eligible uses separately from the sealed result. A host mismatch withholds timing-based uses. An out-of-tolerance primary program or neural stage withholds the optimization cost use.
- **Capacity and custody.** The public exposure ledger includes both public menus, retired alternatives, development exposures, six realized learning assignments and eight realized graphs. It has 300 assignment/vocabulary entries, 152 graph seed entries, eight adjacency lists and six excluded sizes. The operator reverified both prelaunch certificates and compared every signed opening against the complete live journal in a read-only transaction. The historical allocation reproduced under its historical ledger and failed on the final ledger with “duplicate or exposed focus class.” The revised allocation passed on the full ledger with **two future rounds, six learning slots and eight graph slots**. Public verification authenticates these private-input results by the operator's signature, reconstructs the exposure ledger and reruns the disclosed surrogate. Restricted verification recomputes both private certificates and the journal comparison. Prelaunch correction and historical scope (operator repository)
- **Interruption and stopping.** The synthetic #51 evidence retains two scheduled construction slots, one admitted build and 2/4 local accuracy. Forecast accuracy and matched contrast each retain 1/4 coverage and remain unavailable. Slot f2 retains the unresolved original reservation and f3 stopped before dispatch. All original calibration cells sealed. The #57 original runner preserves a durable partial phase log after an interruption. The supplemental recovery procedure and learning diagnostics are documented separately. The final joint decline consumes zero corrections and leaves zero remaining. Interruption rehearsal (operator repository) · Review supplement (operator repository)

## Offline replay

From the root of a checkout containing the seal, run one command. It verifies the launch and both initial decisions, all original receipt signatures, the final signature, fresh measurements and the closure record. It needs no provider account or network. A successful run prints `verified: true`, the sealed disposition, the current replay disposition and any timing differences.

```powershell
python -B -m experiments.v2_reconciliation
```

Use CPython 3.12.10 with SQLite 3.49.1 and an installed Ed25519-capable `cryptography` (operator version 46.0.6). The local isolated WebAssembly workers require Node v24.14.1 on PATH with permission-mode support. The registered timing deployment is Windows 11. Use an uninstrumented Python process for timing. SQL artifact bytes must reproduce for semantic verification. Allow approximately 40 MB of disk for the compressed and expanded source archive, in addition to the installed runtimes. A worker uses one 64 KiB WebAssembly linear memory page within a Node process with a 96 MiB V8 old-space limit. Runtime overhead and the Python parent require additional RAM. The operator replay took about three seconds on the registered host.

For a fresh checkout-independent reproduction, use a new scratch directory and these commands from the repository root. The shell commands extract tracked files only. The operator's pre-attestation replay used source commit `606ba639a97678799338d9cddaf1d271fcfa1387` on evidence tip `23f9b0c4807e5491e40ba7e5e7d110bf2876c8e5`. Its source ZIP SHA-256 was `73009aecb004525cc49d245b9ef686a9faee7d8281a36512d8eadf9da762494f`. The final signed payload also pins the launch, both pre-opening runners and the normalized reconciliation source.

```powershell
$revision = git rev-parse HEAD
$scratch = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("rwsp-replay-" + [guid]::NewGuid()))
git archive --format=zip -o "$scratch/source.zip" $revision
python -m zipfile -e "$scratch/source.zip" "$scratch/source"
Push-Location "$scratch/source"
python -B -m experiments.v2_reconciliation --details
Pop-Location
```

An authorized custodian can add the existing private paths in this order to the same command. It reads the original journal's openings table and returns only the aggregate verification result. The operator-held witnesses stay outside the archive.

```powershell
python -B -m experiments.v2_reconciliation --operator-files ORIGINAL_WITNESS FINAL_WITNESS ORIGINAL_JOURNAL
```

