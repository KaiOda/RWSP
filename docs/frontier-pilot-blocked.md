# Frontier pilot v1 launch result

On November 28, 2026 Pacific time (November 29 UTC), the Gemini Developer API rejected all 16 generation requests with HTTP 402 Payment Required. The launch used protocol commit `6ccaa27` and scheduled two construction attempts each for Gemini 4 Carbon and Gemini 4 Argon, plus three direct weight-writing and three direct solving requests per model. No construction reply, artifact, direct solution, or token usage was returned. The number of observed frontier construction attempts is zero, so frontier scores, uncertainty, and matched-accuracy cost comparisons are unavailable. [Current protocol](frontier-pilot-protocol.md) · [Gemini API billing](https://aistudio.google.com/docs/billing#prepay)

The four construction slots closed in 1.251 seconds total. Stage B generated no frontier specialists and stage C ran no frontier inference. Returned usage accounts for $0 of known estimated spend. The ledger retained $1.205448 of conservative reservations for the rejected calls under the $2 cap. The reservations estimate possible unreported charges and are distinct from billed spend.

## Verified local results

The controls passed on the nine development circuits and the separate public nine-circuit calibration set before the first provider call. The human-engineered B and conventional compiler also passed every circuit on the private draw, including the three hardest. The launch lookup contained only the nine development specifications and missed every task. Each constant and swapped specialist failed its truth table. The trained hypernetwork generated valid weights for all nine held-out tasks. These results establish feasibility for the benchmark architecture and scorer. Protocol v2 uses a lookup populated from a larger public circuit sample. [Lookup calibration](calibration.md)

| Local method | Exact tasks | Valid generations | Correct inputs | Median B work and time | Median C work and time |
| --- | ---: | ---: | ---: | --- | --- |
| Human-engineered B | 9/9 | 9/9 | 144/144 | 103,518 units, 3.630 ms | 285 units, 30.8 µs |
| Conventional compiler | 9/9 | 9/9 | 144/144 | 293 units, 7.5 µs | 285 units, 48.3 µs |
| Precomputed lookup | 0/9 | 0/9 | 0/144 | 25 units, 2.1 µs | Unavailable |
| Constant zero | 0/9 | 9/9 | 79/144 | 268 units, 105.2 µs | 285 units, 30.4 µs |
| Swapped weights | 0/9 | 9/9 | 74/144 | 268 units, 0.1 µs | 285 units, 30.2 µs |
| Trained hypernetwork | 0/9 | 9/9 | 71/144 | 9,708 units, 0.404 ms | 285 units, 30.6 µs |

The trained graph fit took 23.0 ms on the development suite and froze a 110,682-byte artifact. The human-engineered graph was 208,397 bytes. The generic oracle evaluated 256 gates across the 48 assignments of the paired direct subset. Gate evaluations and specialist work count different operations. Times are observations from one Windows x64 run using Python 3.12.10.

An offline replay reproduced the private manifest from its recorded seed, all recorded strict-round aggregates, control and hypernetwork scores, direct adapter failure classifications, and the hypernetwork artifact digest. The operator archive retains the full audit and private manifest. The provider failure leaves the scored frontier round open and its evaluation tasks private. A successful retry requires a Gemini key with a funded eligible project and a new private draw. The runner now records all remaining slots as unavailable after a provider-wide HTTP 401 or 402. [Public calibration](calibration.md) · [Paired replay](paired-rounds.md) · [AI Studio billing status](https://aistudio.google.com/docs/billing#verify-billing)
