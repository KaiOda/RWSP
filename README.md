# Run and reproduce RWSP v1.0

**Final release: experimental research preview.** Direct Learning measures a model's forecasts after observations. Adaptive RWSP measures the independent learner or neural programmer it builds. Explicit RWSP measures a frozen programmer that generates specialists from task specifications. Read the [fourteen-gate decision and study outcomes](FINAL-DISPOSITION.md) or the [public #44 measurements](study-44.md).

## Open the capability profile

Download this [export-only branch as a ZIP](https://github.com/KaiOda/RWSP/archive/refs/heads/release/rwsp-v1.0-preview.zip), extract it and open `index.html`. It includes the final status, 21 historical result rows, resource measurements and a guide to restricted evidence. The [original prerelease](https://github.com/KaiOda/RWSP/releases/tag/rwsp-v1.0-research-preview) remains available with the site as originally published. The executable benchmark source is inside `rwsp-v1-preview-46.zip`.

## Verify and run public controls

The tested setup is Windows x64, CPython 3.12.10 and Node.js 24.14.1 with permission support. Put both executables on PATH. Start PowerShell in the extracted export directory. Download [RWSP-v7-evidence.zip](https://github.com/KaiOda/RWSP/releases/download/rwsp-v7-evidence/RWSP-v7-evidence.zip) into the same directory for the full replay. Use fresh output directories. After download, the following commands run offline without API credentials.

```powershell
$preview = 'a6672acbab9e5432507bb0250e108f4fbc47387fe5bb0e3e5cd801bf3518551c'
$v7 = 'a0011f8b229948b8cc883bceb905a1a09c821babb882085839691435d38b31ee'
if ((Get-FileHash rwsp-v1-preview-46.zip).Hash -ne $preview) { throw 'Preview hash mismatch' }
if ((Get-FileHash RWSP-v7-evidence.zip).Hash -ne $v7) { throw 'v7 hash mismatch' }
python -I -m zipfile -e rwsp-v1-preview-46.zip source
Set-Location source
python -E -s -m experiments.preview_export verify ../rwsp-v1-preview-46.zip $preview ../verified
```

For a quick check, run any of these from `source`. The direct forecast fixture exercises the interface locally. Actual historical model forecasts are in the released measurements.

```powershell
python -E -s -m rwsp
python -E -s -m experiments.quadratic_direct_learning ../direct-smoke.json
python -E -s -m experiments.adaptive_boolean run ../adaptive-smoke.json --seed 1129 --episodes 1
python -E -s -m experiments.adaptive_boolean replay ../adaptive-smoke.json
```

The circuit control returns 16/16 correct assignments. On the adaptive fixture the neural programmer and cached direct learner each match the Bayesian reference on 20/20 forecasts. For the complete public replay run:

```powershell
python -E -s -m experiments.preview_export replay ../rwsp-v1-preview-46.zip $preview ../RWSP-v7-evidence.zip ../replay
Get-Content ../replay/receipt.json
```

The receipt records the runtime, commands, selected regression counts, profile and original v7 decision. A successful replay reproduces the **failed** v7 qualification. See `source/docs/release-baseline.md` for individual controls and `source/docs/release-baseline-inventory.csv` for historical evidence locations. In the site, open `archive-links.html` for intentional omissions and operator-only evidence. The public data include aggregate #44 counts. Private panel contents, provider responses and restricted receipts remain with the operator.

The original outer release ZIP has SHA-256 `d2f2e2d8065ffb68866531591890a0e2707f2cdad872c6a29e1653be8926a710`. The inner executable ZIP uses the separate preview digest above. The export branch's [checksums](SHA256SUMS.txt) cover the final documentation as well.

Project-owned code is MIT licensed. Original documentation, figures and measurement datasets are CC BY 4.0, attributed to RWSP contributors. See the [rights inventory](rights-inventory.json) for scope.
