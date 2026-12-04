# Original construction outcomes

Each row is an independently scheduled construction. A dash denotes unavailable behavior or missing downstream execution. Each interval describes exact stream yield out of three scheduled opportunities. Unit costs include settled failed attempts. The additional $0.017408 held for R2 Luna executable is separately unresolved.

## LEARN-LATE-R1

| Model and representation | Attempt | Admission / preparation | Valid stream / 640 | Exact stream / 640 | Cumulative bits/episode | Realized excess / expected KL bits/episode | Exact ordinary / masked (3,840 each) | Settled USD |
|---|---:|---|---:|---:|---:|---|---|---:|
| Sol executable | 1 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.1745520 |
| Luna executable | 1 | admitted / ready | 640 | 14 | Infinity | ∞ / ∞ | 0 / 0 | 0.0072641 |
| Sol neural | 1 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.1781280 |
| Luna neural | 1 | admitted / ready | 640 | 14 | Infinity | ∞ / ∞ | 0 / 0 | 0.0158439 |
| Luna neural | 2 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.0113444 |
| Sol neural | 2 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.1594080 |
| Luna executable | 2 | admitted / ready | 640 | 14 | Infinity | ∞ / ∞ | 0 / 0 | 0.0067286 |
| Sol executable | 2 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.1613520 |
| Sol executable | 3 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.2004720 |
| Luna executable | 3 | incomplete | — | — | — | — | — | 0.0164421 |
| Sol neural | 3 | admitted / ready | 640 | 640 | 7.076 | 0.000 / 0.000 | 3840 / 3840 | 0.1529480 |
| Luna neural | 3 | invalid_source | — | — | — | — | — | 0.0148024 |

| Scheduled cell | Exact stream yield (exact 95% interval) | Admissions | USD settled / admitted | USD settled / exact stream |
|---|---|---:|---:|---:|
| gpt-6.2-sol/executable | 3/3 (0.292–1.000) | 3 | 0.178792 | 0.178792 |
| gpt-6.2-sol/neural | 3/3 (0.292–1.000) | 3 | 0.163495 | 0.163495 |
| gpt-6-luna/executable | 0/3 (0.000–0.708) | 2 | 0.015217 | undefined |
| gpt-6-luna/neural | 1/3 (0.008–0.906) | 2 | 0.020995 | 0.041991 |

## LEARN-LATE-R2

| Model and representation | Attempt | Admission / preparation | Valid stream / 640 | Exact stream / 640 | Cumulative bits/episode | Realized excess / expected KL bits/episode | Exact ordinary / masked (3,840 each) | Settled USD |
|---|---:|---|---:|---:|---:|---|---|---:|
| Sol executable | 1 | admitted / ready | 640 | 640 | 7.142 | 0.000 / 0.000 | 3840 / 3840 | 0.2641820 |
| Luna executable | 1 | admitted / ready | 640 | 2 | Infinity | ∞ / ∞ | 0 / 0 | 0.0105881 |
| Sol neural | 1 | admitted / ready | 640 | 640 | 7.142 | 0.000 / 0.000 | 3840 / 3840 | 0.1903780 |
| Luna neural | 1 | incomplete | — | — | — | — | — | 0.0164429 |
| Luna neural | 2 | admitted / ready | 640 | 640 | 7.142 | 0.000 / 0.000 | 3840 / 3840 | 0.0163444 |
| Sol neural | 2 | admitted / ready | 640 | 640 | 7.142 | 0.000 / 0.000 | 3840 / 3840 | 0.1699580 |
| Luna executable | 2 | failed | — | — | — | — | — | unsettled |
| Sol executable | 2 | stopped_before_dispatch | — | — | — | — | — | 0 |
| Sol executable | 3 | stopped_before_dispatch | — | — | — | — | — | 0 |
| Luna executable | 3 | stopped_before_dispatch | — | — | — | — | — | 0 |
| Sol neural | 3 | stopped_before_dispatch | — | — | — | — | — | 0 |
| Luna neural | 3 | stopped_before_dispatch | — | — | — | — | — | 0 |

| Scheduled cell | Exact stream yield (exact 95% interval) | Admissions | USD settled / admitted | USD settled / exact stream |
|---|---|---:|---:|---:|
| gpt-6.2-sol/executable | 1/3 (0.008–0.906) | 1 | 0.264182 | 0.264182 |
| gpt-6.2-sol/neural | 2/3 (0.094–0.992) | 2 | 0.180168 | 0.180168 |
| gpt-6-luna/executable | 0/3 (0.000–0.708) | 1 | 0.010588 | undefined |
| gpt-6-luna/neural | 1/3 (0.008–0.906) | 1 | 0.032787 | 0.032787 |
