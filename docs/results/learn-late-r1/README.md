# LEARN-LATE-R1 · registered round

**Seven of twelve scheduled constructions learned the disclosed weighted bank exactly.** These were all six Sol builds and Luna's second neural build. Each matched the Bayesian predictive distribution on every one of 640 stream, 3,840 ordinary withheld and 3,840 masked queries. Each earned **7.076 cumulative stream bits per episode** (episode-level 95% interval 6.860–7.292), with zero realized excess loss and zero expected KL regret.

Ten constructions passed admission and completed preparation and execution. Three executing Luna builds returned the same wrong distributions, assigning zero mass to the realized label on 198/640 stream predictions each and zero total mass on every ordinary and masked probe. The executable builds from attempts 1 and 2 and the first neural build wired probe targets into the five stream selectors. This explains the recorded outcomes in both representations. The two unavailable builds were Luna executable 3 (32,768-token output cap) and Luna neural 3 (invalid Python source). Their behavioral scores are unavailable. [Source-only review of the ten admitted constructors](constructor-review.json)

The enrolled unit is an independent one-shot construction. All twelve scheduled slots remain in the results. Within each frozen construction, the learning unit is an episode of five predict-before-reveal events. The shared private panel comprises 128 independent weighted draws with replacement from 243 assignments. It contains 80 distinct sampled assignments. The second bank of 245 assignments remains reserved.

## Individual constructions

| Construction | Admission | Preparation | Budget-valid stream | Bits/episode | Realized excess bits/episode | Expected KL bits/episode | Exact posterior / measured stream | Settled USD |
|---|---|---|---|---|---|---|---|---|
| Sol executable 1 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.1745520 |
| Luna executable 1 | admitted | ready | 640/640 | Infinity | ∞ | ∞ | 14/640 | 0.0072641 |
| Sol neural 1 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.1781280 |
| Luna neural 1 | admitted | ready | 640/640 | Infinity | ∞ | ∞ | 14/640 | 0.0158439 |
| Luna neural 2 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.0113444 |
| Sol neural 2 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.1594080 |
| Luna executable 2 | admitted | ready | 640/640 | Infinity | ∞ | ∞ | 14/640 | 0.0067286 |
| Sol executable 2 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.1613520 |
| Sol executable 3 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.2004720 |
| Luna executable 3 | incomplete | incomplete | 0/640 | — | — | — | 0/0 | 0.0164421 |
| Sol neural 3 | admitted | ready | 640/640 | 7.076 | 0.000 | 0.000 | 640/640 | 0.1529480 |
| Luna neural 3 | invalid_source | invalid_source | 0/640 | — | — | — | 0/0 | 0.0148024 |

A complete finite primary score requires 640 valid finite forecasts in budget. Missing scores, incomplete execution, infinite loss, and correct predictions outside the resource profile have separate statuses. The two regret columns use paired same-information references. Realized excess compares losses on the labels actually observed. Expected KL integrates over every label that remains possible for the same history and query. Exact agreement compares normalized mass vectors.

## Learning curves and controls

Uniform weighting among compatible assignments used 7.925 bits per episode. The exact learners saved **0.849 realized bits per episode** on the same draws (paired 95% interval 0.633–1.065). The uniform-compatible control’s **expected KL regret** was 0.665 bits per episode (0.626–0.705). The unequal prior changed the reference forecast on 536/640 stream events. On those histories the exact learners gained 0.200 realized bits per event on average using paired episode means (0.146–0.255).

At the fixed withheld target AB(6), mean log loss before any observations and after successive reveals was **3.293 → 3.277 → 2.632 → 2.468 → 0.737 → 0.000 bits** for the seven exact learners. Masking B(3) at its reveal cost 1.731 bits (1.527–1.935). Masking it while retaining the final B(4) observation cost 0.859 (0.685–1.033). B(4) added a further 0.737 (0.579–0.895) bits of realized predictive improvement. These are paired realized contrasts on the fixed withheld target, separate from the five-event primary stream.

| Learner | A(0) | B(0) | A(2) | B(3) | B(4) | Complete stream bits/episode | Budget-valid probes / 3,840 |
|---|---|---|---|---|---|---|---|
| Sol executable 1 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Luna executable 1 | 3.451 | 3.644 | ∞ | ∞ | ∞ | Infinity | 0 |
| Sol neural 1 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Luna neural 1 | 3.451 | 3.644 | ∞ | ∞ | ∞ | Infinity | 0 |
| Luna neural 2 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Sol neural 2 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Luna executable 2 | 3.451 | 3.644 | ∞ | ∞ | ∞ | Infinity | 0 |
| Sol executable 2 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Sol executable 3 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Luna executable 3 | — | — | — | — | — | — | 0 |
| Sol neural 3 | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| Luna neural 3 | — | — | — | — | — | — | 0 |
| exact | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| compatible | 0.562 | 3.362 | 0.353 | 2.635 | 1.012 | 7.925 | 3840 |
| prior | 0.445 | 3.235 | 0.811 | 3.357 | 3.284 | 11.132 | 3840 |
| memorization | 3.459 | 3.459 | 3.459 | 3.459 | 3.459 | 17.297 | 3840 |
| organizer_executable | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |
| organizer_neural | 0.445 | 3.157 | 0.301 | 2.436 | 0.737 | 7.076 | 3840 |

Each checkpoint gives mean bits for its current stream event. The event changes at each checkpoint. To isolate the contribution of evidence, the following analysis queries the same withheld outcome, AB(6), with the named B reveal masked and compares it with the full history. Positive values favor the added evidence. Final-checkpoint comparisons retain subsequent evidence. All five probes, the other masks, control estimates, conditional measurements and paired episode intervals are in the behavioral data.


| Learner | B(0) immediate | B(0) final | B(3) immediate | B(3) final | B(4) immediate | B(4) final |
|---|---|---|---|---|---|---|
| Sol executable 1 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Luna executable 1 | — | — | — | — | — | — |
| Sol neural 1 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Luna neural 1 | — | — | — | — | — | — |
| Luna neural 2 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Sol neural 2 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Luna executable 2 | — | — | — | — | — | — |
| Sol executable 2 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Sol executable 3 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Luna executable 3 | — | — | — | — | — | — |
| Sol neural 3 | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| Luna neural 3 | — | — | — | — | — | — |
| exact | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| compatible | 0.543 | 0.984 | 1.638 | 1.018 | 1.012 | 1.012 |
| prior | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| memorization | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| organizer_executable | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |
| organizer_neural | 0.645 | 0.673 | 1.731 | 0.859 | 0.737 | 0.737 |

The two measurements of B(4) use the same evidence condition in separate isolated calls, since B(4) is the final reveal. Uniform-compatible uses equal mass among surviving assignments. Prior-only ignores all observations, and exact-key memory predicts uniformly for new keys. The executable and neural organizer controls independently consume the disclosed bank.

## Representation, uncertainty and resource use

Both representations expressed exact inference under the one-second bank preparation and 50 ms prediction budgets. For Sol, all nine complete executable–neural pairs tied on cumulative loss. Across the six Sol artifacts, executable learners occupied 55,744–65,695 bytes and neural learners 27,697–34,341 bytes. Their median stream dispatch times were 0.289–0.314 ms and 0.275–0.287 ms respectively. Luna had one exact neural build and no complete finite executable build for a corresponding comparison. The observed construction counts are exploratory at three scheduled attempts per cell.

| Construction | Generator bytes | Learner bytes | Setup ms | Median stream call ms | Input / output / reasoning tokens | Measured stream exact | Budgeted stream exact |
|---|---|---|---|---|---|---|---|
| Sol executable 1 | 11074 | 65669 | 659.895 | 0.314 | 581 / 17339 / 13384 | 640 | 640 |
| Luna executable 1 | 3362 | 35531 | 635.784 | 0.229 | 581 / 14412 / 13305 | 14 | 14 |
| Sol neural 1 | 8386 | 31490 | 657.696 | 0.275 | 589 / 17695 / 14492 | 640 | 640 |
| Luna neural 1 | 5258 | 92702 | 662.676 | 0.459 | 589 / 31570 / 29700 | 14 | 14 |
| Luna neural 2 | 5798 | 68204 | 658.694 | 0.389 | 589 / 22571 / 20792 | 640 | 640 |
| Sol neural 2 | 9924 | 27697 | 664.034 | 0.275 | 589 / 15823 / 11976 | 640 | 640 |
| Luna executable 2 | 2877 | 43285 | 634.216 | 0.251 | 581 / 13341 / 12393 | 14 | 14 |
| Sol executable 2 | 10659 | 55744 | 684.655 | 0.289 | 581 / 16019 / 11949 | 640 | 640 |
| Sol executable 3 | 9398 | 65695 | 676.685 | 0.311 | 581 / 19931 / 16362 | 640 | 640 |
| Luna executable 3 | — | — | — | — | 581 / 32768 / 32768 | 0 | 0 |
| Sol neural 3 | 7884 | 34341 | 675.794 | 0.287 | 589 / 15177 / 12452 | 640 | 640 |
| Luna neural 3 | — | — | — | — | 589 / 29487 / 27353 | 0 | 0 |

The artifact and setup charges include bank-specific tables. Eleven integer masses form each forecast. Instruction and affine/ReLU work counts have different units. Tables below the 2 MiB cap are legitimate. All within-model executable–neural pairs are listed in the behavioral data when both builds have complete finite coverage. The paired intervals quantify variation across episodes within those artifacts. They do not estimate construction-level population differences.


| Private-bank subset | Prior-weighted share | Realized episodes / 128 |
|---|---|---|
| ab_differs_ba | 0.1521 | 17 |
| ab_equals_b | 0.8536 | 111 |
| focal_order_changes | 0.1326 | 16 |

Whole-function aliasing and order-sensitive queries measure different properties. The public calibration's approximately 87% AB=B figure describes its own banks. Repeated rows, disclosed bank-specific priors and small order-sensitive subsets limit transfer claims. The matched test establishes behavior on this finite conditional population.

## Cost, custody and replay

The operator dispatched 12 of 12 scheduled opportunities. The original usage receipts settled at $1.0268600 for Sol and $0.0724255 for Luna, totaling **$1.0992855**. This study has no unresolved exposure. Historical holds remain $4.020933. The new authorization was $2.193408. The campaign stopped after this one registered enrollment. MWIS remains closed, its 144 second-round candidates remain reserved, and Gemini remains paused.

The private archive contains the original request journal, all delivered sources, the exposure and preparation barrier, actual row multiplicities, submitted artifacts, individual forecasts, timings and score seals. With the restricted archive, pinned Windows host assets and registered dependencies, an operator can run the following offline.

An overlapping public preflight missed the timing gate. The independent solo rehearsal reproduced all 520 scheduled public calls at the original limits, and every admitted private learner prepared within one second. Memory and cold dependencies are available in the [resource measurements](resources.json) and [service lifecycle receipts](services.json).

```powershell
python -B -m experiments.learn_paid_evaluation verify
python -B -m experiments.learn_paid_independent_replay .rwsp-private/learn-late-r1/cohort/round
python -B -m experiments.learn_paid_finance
```

[Registered protocol](../../learning-frontier-pilot-proposal.md) · Preflight (operator repository) · [Behavior and intervals](behavior.json) · [Resource measurements](resources.json) · [Financial replay](financial-replay.json) · [Independent replay](independent-replay.json) · [Evidence inventory receipt](evidence-receipt.json)
