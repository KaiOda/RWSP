# DL-THRESHOLD-OAI1

This exploratory Direct Learning enrollment compares two OpenAI configurations on one disclosed, nonuniform two-context threshold family. The owner approved 112 forecasts per model and confirmed funding for both. The three-provider XP1 enrollment stayed unopened. The historical USD 4.038341 in holds belongs to earlier campaigns.

## Design

Two independent eight-episode blocks share their drawn episodes between the models. The ordering alternates the leading configuration at successive checkpoints. Each forecast sees only the common task description, observations revealed so far, and current queries. The operator starts a new stateless request at each checkpoint. Within an episode it requests six successive stream forecasts plus two withheld probes at all seven checkpoints. These produce 96 stream positions and 224 probe positions per model. There are 16 episode-level replication units. Query schedules exclude exact historical exposures. Repeated cutoff assignments are allowed. An unexpected schedule collision stops dispatch without replacement.

| Configuration | Effort | Input / inclusive output cap | Forecasts | Lane cap in USD |
|---|---|---|---:|---:|
| gpt-6-luna | none | 4,096 / 2,048 | 112 | 0.1720320 |
| gpt-5.6-luna | none | 4,096 / 2,048 | 112 | 0.3899392 |

Both lanes use the first-party, standard-tier, synchronous text endpoint with tools disabled. The operator explicitly disables automatic cache writes and counts the complete registered input before generating. A free count exposes only the already eligible prompt for that slot. Per-call reserves use the short cache-write rate for the entire input envelope. Actual measured usage uses the verified applicable rates. The combined cap is USD 0.5619712. A receipt without verified usage retains the full slot reservation.

## Scoring and stopping

The primary score is cumulative stream loss in bits per episode. Each valid report is an integer numerator 1 through 65,535 over 65,536. The operational score charges 16 bits per missing or invalid position. Valid-only scores, absent scores, expected Bayesian excess loss on the legal probability grid, and realized excess are reported separately. Withheld probes have a distinct endpoint. Weighted Bayes, prior-only, uniform-compatible and uniform predictions supply controls. The independent verifier enumerates cutoffs, checks every posterior and selects the optimal grid probability using integer arithmetic.

For a pairwise stream comparison, require at least 15 jointly complete stream episodes, including at least seven from each block. Apply a separate joint gate for probes. A 10,000-resample block-stratified episode bootstrap estimates uncertainty. The registered outcome retains its individual episode values, leave-one-out range and missingness bounds. This comparison describes two hosted configurations on a specific panel.

Close a request at the earlier of ten minutes from slot start or its block deadline. Block one closes to new sends at 24 hours and all dispatch at 48 hours. Permit one same-ID retrieval before 72 hours for an unresolved identified request. Preserve original behavioral seals. Store requests and raw receipts durably, with no duplicate sends, replacement slots or redraw. An affected lane stops on uncertain billing, identity drift or access failure. A shared account or evidence-integrity failure stops both lanes. Independently complete endpoints survive provider interruptions.

## Verification and custody

The prospective numerical record is in `docs/oai1-enrollment.json`. The operator holds the launch, panel, schedule and score-input receipts in restricted custody. The public release contains the reviewed measurements, episode-level aggregates, checksums and reproduction instructions. The episode-level reconstruction can be run offline. The original wire packets, raw provider receipts and private draw remain in operator custody.

