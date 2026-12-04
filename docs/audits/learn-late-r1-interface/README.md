# Independent retrospective audit of the LEARN-LATE-R1 query interface

Three admitted Luna constructors computed the weighted posterior for the wrong requested target. Their five-entry output tables contained only withheld targets, starting at stream selector zero. This explains their measured failures in both representations. Adding the five already-computed stream labels to the target enumeration gave each constructor the exact posterior on all 8,320 original calls. The registered R1 outcome remains seven exact builds among twelve scheduled constructions. [Original results](../../results/learn-late-r1/README.md)

## What the constructor received

All 12 request bodies in the sealed dispatch journal contain the exact common brief followed by the applicable executable or neural ABI. The brief asks for each stream prediction before its reveal, separately names the five probes, and assigns the final ten features “in the five-stream then five-probe order above.” The eleven outputs are masses indexed by *label*. Both role suffixes specify a 65-input learner and eleven outputs in label order. The executable suffix numbers input registers from zero. The neural suffix indexes the preceding layer. [Common brief](../../registrations/learning-frontier-proposal/common-brief.txt) · [Executable ABI](../../registrations/learning-frontier-proposal/executable-abi.txt) · [Neural ABI](../../registrations/learning-frontier-proposal/neural-abi.txt) · Dispatch binding (operator repository)

| Input index (zero-based) | Meaning |
|---|---|
| 0–54 | Five consecutive 11-label stream-evidence blocks, each all ones when unknown or one-hot for its observed label |
| 55–59 | Predict A(0), B(0), A(2), B(3), B(4), respectively |
| 60–64 | Predict AB(6), BA(6), AB(7), B(6), A(6), respectively |

The operator passes the same feature encoder's output to every arm. It forms five visibility blocks then appends one bit for each of ten query positions. The event scheduler uses stream IDs 0–4 and probe IDs 5–9, retaining the probe ID on masked calls. Both runtimes require eleven bounded integer masses with positive sum. The sealed worker records `invalid_masses` when validation fails. It omits rejected vectors from those receipts. Task order (operator repository) · Feature encoder (operator repository) · Event scheduler and dispatch (operator repository) · Runtime validation (operator repository)

## Source evidence and interventions

I independently read the three hash-bound admitted sources and compared them with the earlier anonymous source review. All three derive a five-label stream signature for evidence compatibility, derive the five withheld labels, and aggregate positive compatible row weights. Executable 1 places probe selector bits into per-label masks. Executable 2 groups selector registers by output label. Neural 1 builds ten query gates but populates only the first five histograms. Consequently actual probe selectors produce zero total mass. The table lists the exact substitutions on copies of the frozen sources. Each variant starts from the original. [Prior source-only review and original source digests](../../results/learn-late-r1/constructor-review.json) · Replayable source edits (operator repository)

| Luna source and original lines | Original enumeration | Move existing five | Include all ten |
|---|---|---|---|
| Executable 1, 19–20, 100 | `enumerate(t)` | `enumerate(t, 5)` | `enumerate(s+t)` |
| Executable 2, 24–25, 71 | `enumerate(table[sig][1])` | `enumerate(table[sig][1], 5)` | `enumerate(sig+table[sig][1])` |
| Neural 1, 128–129, 38 and 159 | `enumerate(probes)` | `enumerate(probes, 5)` | `enumerate(sig+probes)` |

Both neural substitutions cover the main path and the prior-only fallback. The exposed bank used the evidence-sensitive main path. The edits reuse the source's own labels, row weights, filtering, and output logic.

## Replay of the exposed panel

The audit read the sealed first bank (243 weighted assignments), the recorded 128 draws, and the original observation journal. For each event it independently computed the ten truth labels by modular finite differences and composition, selected rows compatible with the visible stream evidence, and summed their weights by requested label. It compared all eleven bins by integer cross-multiplication. Each edited source prepared in the original isolated CPython/WASI runtime and received all 8,320 single calls through its representation's original predictor. Across the six variants this exercised 49,920 calls. [Independent truth and schedule](../../../experiments/learn_paid_independent_replay.py) · Replay script (operator repository) · [Per-construction outcomes, artifact sizes and digests](aggregate.json)

| Exact normalized distributions / scheduled calls, per constructor | Stream | Ordinary probe | Mask at reveal | Mask at final checkpoint |
|---|---:|---:|---:|---:|
| Original journal | 14/640 | 0/3,840 | 0/1,920 | 0/1,920 |
| Move existing five | 0/640 | 3,840/3,840 | 1,920/1,920 | 1,920/1,920 |
| Include all ten | 640/640 | 3,840/3,840 | 1,920/1,920 | 1,920/1,920 |

The three original builds each returned 640 valid stream vectors. All 640 equaled the exact posterior of the corresponding probe given the *same stream history*. Fourteen happened to equal the requested stream posterior too. On 198 the forecast assigned zero mass to the realized stream label. All 7,680 original probe and mask receipts recorded invalid masses. Moving the five existing targets recovered every probe and mask but left every stream invalid. Including all ten recovered every endpoint in every build.

## Classification and limits

The explicit order and matching dispatch establish a **constructor-side query enumeration error**. Treating stream events solely as evidence would explain the common code shape, even though the text also assigns those events a prediction role. The brief communicates this dual role in prose without a coordinate table or worked input. That leaves room for a reading mistake, but the evidence supplies one consistent target order. Reversing composition, ignoring late evidence, ignoring unequal weights, or a representation-specific inability to compute the posterior cannot explain the exact recovery under these edits. A pure offset explains the displaced probes and leaves the missing stream targets unresolved.

The code and receipts identify what the learners computed. They do not identify whether a model misunderstood the task, lost track of one requirement during implementation, or would succeed under different instructions. The diagnostic establishes sufficiency on the exposed panel only. It reused the recorded draws, with zero new provider requests, fresh draws, or reserved-bank access. The edited copies are retrospective interventions with no new registered timing or score claim. The two unadmitted attempts furnish no behavioral evidence.

## Reproduction

Use the R1 restricted archive and the registered Windows x64 host assets. If the host files reside outside this checkout, set `RWSP_QUADRATIC_HOST` to their directory as for the original R1 harness. From the repository root run

```powershell
python -B -m experiments.learn_index_diagnostic
```

The command checks archive and source digests, opens each journal read-only and immutable, prepares variants in temporary runtime storage, and prints the aggregate JSON. Compare its JSON value with [the saved aggregate](aggregate.json).
