# Mixed v7 release evaluation

[Completed v7 results and offline replay](release-v7-results.md)

Run from the repository root with Python 3.12 or later. Use the [preregistered v7 protocol](release-v7-protocol.json), the original private v7 calibration report and the shared request journal. The journal enforces the combined $25 cap, including calibration spend and unresolved reservations.

```powershell
$paid = 'C:\path\to\.rwsp-private\rwsp11-paid'
$run = Join-Path $paid 'release-v7'
$flags = @('--registration', (Join-Path $paid 'release-registration-v7.json'),
           '--calibration-report', (Join-Path $paid 'calibration-v7-20261129T211817Z\calibration.json'),
           '--ledger', (Join-Path $paid 'requests.jsonl'), '--output', $run)
python -m rwsp.mixed_release preview @flags
python -u -m rwsp.mixed_release live @flags
python -m rwsp.mixed_release replay @flags
```

`preview` verifies the frozen inputs and prints the ordered schedule and available guard balance. `live` uses the local `OPENAI_API_KEY` environment variable and creates the plan before any construction request. Once each round closes both construction slots, the runner journals its seed draws and scores the first eligible manifest. Each round pairs the first attempt with direct weight-writing and direct solving on the first task in each family. Keep the output and journal private because they contain manifests, constructor responses, and frozen artifacts.

`replay` uses the saved evidence and the original journal without credentials. It regenerates both manifests, refreezes and scores the recorded submissions, verifies the controls and comparisons, and checks spend. `release.json` records the decision, request coverage and descriptive uncertainty. An interrupted execution leaves its plan, completed evidence and outstanding reservations in place. Replay identifies the completed rounds and the interrupted slot. Preserve the original output directory name when copying the evidence, since that name identifies its requests in the journal.

Run the supplemental audit against the same archive.

```powershell
python -m rwsp.calibration_audit $run --release `
  --registration (Join-Path $paid 'release-registration-v7.json') `
  --calibration-report (Join-Path $paid 'calibration-v7-20261129T211817Z\calibration.json') `
  --ledger (Join-Path $paid 'requests.jsonl')
```

`official` contains the registered replay result. `supplemental` records journal and receipt hashes, round and construction slot status, and direct request status for each slot once a manifest is recorded. It shows the exact returned model and token reservation checks for construction responses, including incomplete responses accepted by the constructor adapter. The supplemental uncertainty counts include fully valid attempts with an exact returned model match and measured usage within both token bounds for every consumed construction response. Direct objective gaps cover feasible graph assignments and legal, terminated plans in completed rounds. The audit can return valid interrupted evidence with exit code 0.
