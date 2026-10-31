# Reproducibility record

This public document describes the completed private experiment. The local execution/report/verification recipes named below are retained in its authorized archive, not distributed in this PR. A public clone or the five-record preview cannot reproduce the full study. Authorized reproduction requires the complete frozen dataset, model/adapter and historical evidence, machine-bound lock and archived recipes. No private artifacts are uploaded by these instructions.

The evaluation source is commit `5ae610558bc80c975d72197247d5ccf0830f3ead`; this later publication commit changes documentation only. For original-machine verification, use the unchanged frozen source checkout. Do not evaluate from the publication commit or edit the lock to accommodate it. The archived Git snapshot checks describe pre-publication state; the later PR and issue actions intentionally alter branch/history/remote metadata. Verify archived file hashes, source and official ledgers separately after publication.

Official experiment: freeze-v1-001; source 5ae610558bc80c975d72197247d5ccf0830f3ead.
All commands below run from the repository root in PowerShell. The default system `python` may be Python 2.7; use the explicit environment path.

## Prerequisites and access

Windows, Python 3.11.9, NVIDIA NVIDIA GeForce RTX 4070 Ti SUPER (17170956288 bytes), CUDA-enabled pinned PyTorch, BF16 and a compatible NVIDIA driver. Both official arms used the same device/precision/software. Environment package inventory is preflight/packages.json; recorded driver information is preflight/hardware.txt when available. Matching hardware is needed to compare latency; other kernels or stacks may change outputs.

Authorized access is required to the unchanged private 500-incident dataset, canonical catalog, historical baseline and all pilot evidence, selected adapter, freeze manifest and model assets. The five-record public preview cannot reproduce the full evaluation. Accept model terms and obtain access to google/functiongemma-270m-it through your own account; this workflow never accepts terms automatically or publishes credentials.

## Installation

The dependency inventory exists in this later publication, not in the frozen source commit. Before running the commands below in the frozen checkout, copy or download this publication's `reports/final-pilot/requirements-resolved.txt` into its ignored `artifacts/reproduction/requirements-resolved.txt`. Preserve the original experiment archive; do not copy publication files over any frozen artifact.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-training.txt
.venv/Scripts/python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r artifacts/reproduction/requirements-resolved.txt
.venv/Scripts/hf.exe auth login
```

Use the exact Python patch version above for the frozen runtime. [requirements-resolved.txt](requirements-resolved.txt) pins the complete measured environment, including all transitive dependencies and analysis tools; its original machine-readable inventory is preflight/packages.json. The lock additionally verifies these exact package versions:

- accelerate==1.12.0
- datasets==4.4.1
- fsspec==2025.10.0
- huggingface-hub==0.36.2
- jinja2==3.1.6
- jsonschema==4.26.0
- pandas==2.3.3
- peft==0.18.0
- pyarrow==22.0.0
- safetensors==0.8.0
- tokenizers==0.22.2
- torch==2.9.1+cu128
- transformers==4.57.3
- trl==0.25.1

Install any analysis-only tools using the versions in the saved inventory rather than upgrading the model stack. Make the model/tokenizer revision 39eccb091651513a5dfb56892d3714c1b5b8276c available under .cache/huggingface/hub. All official commands used local_files_only=True; they require no download during inference.

## Frozen artifacts and identities

- Authoritative lock: artifacts/experiment_freeze/freeze-v1-001/freeze_manifest.json
- Byte-identical lock copy: artifacts/final_test/freeze-v1-001/freeze_manifest.json
- Manifest SHA-256: 36531fce5371040fcc196e821e593629be22da81de6168a3cf6e8cae072c753a
- Adapter: artifacts/bounded_pilot/pilot-v1-001/selected_adapter, B epoch 2
- Adapter weight SHA-256: f6831ad82db58bc7efb3ccef72af33571394316a977b61b9f58fbe35c88c35e8
- Tools SHA-256: 764d28848489a6564cfdcf02a4a701486671067fc7dfddb2901adeae9b730c66
- Full dataset source hashes, input allowlist, chat-template checksum, native instruction, complete generation config, precision/device policy, source hashes and uncertainty settings: freeze_manifest.json

Local absolute artifact paths are bound by this existing lock. On a different authorized workstation, retain the original lock and evidence unchanged; use the established freeze-creation procedure to create a separately named, machine-bound lock only after evidence/source verification. Record relocation and any prior exposure explicitly, never edit the original manifest or call the relocated run the original attempt. Do not regenerate the dataset or retrain the adapter. Creating a new lock may require the full historical pilot artifacts; a preview-only clone is insufficient.

## Preflight and tests (no test inference)

```powershell
git rev-parse HEAD
.venv/Scripts/python.exe -m huntlora.freeze verify --manifest artifacts/experiment_freeze/freeze-v1-001/freeze_manifest.json
.venv/Scripts/python.exe -m huntlora.freeze check-pilot --pilot artifacts/bounded_pilot/pilot-v1-001
$env:HUNTLORA_NATIVE_TESTS='1'
$env:HUNTLORA_TRAINING_TESTS='1'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m mypy huntlora --ignore-missing-imports
.venv/Scripts/python.exe -m pip check
git diff --check
```

Stop on BLOCKED or any mandatory failure. Do not debug using held-out inputs. The unchanged shared APIs are the evaluation implementation. execute.py is a local execution recipe, not an alternative evaluator or scorer.

## Official sequence used

```powershell
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/execute.py prepare
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/execute.py determinism
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/execute.py baseline
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/execute.py finetuned
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/execute.py compare
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/report.py
```

Each command runs in a fresh process. Train-only determinism repeats five inputs per arm and checks exact output token IDs; its model objects are not used in official timing. The arm-specific loaded-source preflight occurs before the first held-out parse. Both official arms call run_evaluation and the comparison calls compare_runs with the same freeze. The official run is already completed: these mutating commands intentionally refuse an existing output or completed arm. Do not delete the ledger or use a renamed lock to bypass that guard. Exact repetition is possible only in a separately authorized, isolated replica with preserved provenance and disclosed test reuse; it is not another untouched official test.

If infrastructure interrupts an arm, retain its output and ledger, exclude it from official metrics, and restart the whole affected arm through run_evaluation(restart_from=<latest incomplete output>) using identical frozen arguments and a fresh output directory. The convenience recipe deliberately has no automatic retry or recovery. Never combine partial predictions or retry only an incident. Repeated failures are blockers; changes to settings require a disclosed new experiment.

## Output map and checks

At artifacts/final_test/freeze-v1-001/:

- baseline/ and finetuned/: predictions.jsonl (raw text/tokens, parsed call, expected call, parse/schema flags, match flags, failure category, tokens/latency), run.json (identity/settings/ledger), metrics.json and report.md.
- prediction_provenance.json maps prediction configuration_id to condition, run ID, model revision, exact adapter identity and freeze identity. This join supplies run-level fields without modifying original prediction records.
- comparison/: comparison.json, paired_outcomes.jsonl, uncertainty.json and the shared detailed comparison.md. These include private full calls and must remain local.
- error_analysis.json: descriptive failure flags derived after evaluation, without changing official scores.
- reports/final_report.md and reports/reproducibility.md: derived report and these instructions.
- preflight/: original authoritative tickets, tests, reviews, packages, Git/tracked-byte snapshot, readiness and deterministic-output checks.
- integrity_report.json: checks and SHA-256 inventory, including official attempts outside this root. It excludes itself and explicitly identifies transient execution logs.

For read-only revalidation, run freeze verify, compare current SHA-256 values against integrity_report.json, and use the existing offline compare command with a fresh ignored output. It performs no inference and recomputes scores from retained raw outputs:

```powershell
.venv/Scripts/python.exe -m huntlora compare --baseline artifacts/final_test/freeze-v1-001/baseline --finetuned artifacts/final_test/freeze-v1-001/finetuned --records security-incident-dataset/data/test.jsonl --families security-incident-dataset/data/label_rationales.jsonl --catalog security-incident-dataset/configs/tools.json --output artifacts/final_test_verification/freeze-v1-001 --freeze-manifest artifacts/experiment_freeze/freeze-v1-001/freeze_manifest.json --experiment-id freeze-v1-001
Get-FileHash artifacts/final_test/freeze-v1-001/freeze_manifest.json -Algorithm SHA256
```

No expected calls enter model prompts. Full records, raw predictions, weights and original local paths remain private. All results are report-only; no post-test model/prompt/parser/configuration changes are permitted in this experiment.

## Read-only delivery verification

```powershell
.venv/Scripts/python.exe artifacts/final_test/freeze-v1-001/verify_integrity.py
```

This checks the sealed file inventory, original freeze, completed official ledgers and unchanged Git/tracked bytes without inference or artifact mutation. The unchanged-Git assertions describe the original verification state and may fail after the authorized publication changes shared refs, history or remotes; this does not mean archived prediction bytes changed. Preserve that historical evidence and check the inventory hashes, original freeze and completed ledgers separately. Do not weaken the archived verifier or edit the original snapshot to hide the publication. Both final independent reviews are postflight_spec_review.md and postflight_standards_review.md. verification_summary.json records the full check outcomes; integrity_report.json is the self-excluded inventory. No transient logs were excluded from the final inventory.

## Public aggregate verification

`aggregate_results.json` is a whitelist export of counts, rates, per-tool metrics, confusion matrices, paired totals, uncertainty, latency and immutable identities from the private machine-readable results. It contains no incident IDs, per-incident labels, prompts, raw responses, model files or absolute workstation paths. The public report tables were checked against this export. Verifying the original raw predictions still requires authorized private-archive access; aggregate checks alone are not an independent rerun of the model.
