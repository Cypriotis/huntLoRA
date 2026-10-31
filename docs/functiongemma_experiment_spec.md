# FunctionGemma single-step investigation tool-selection experiment

Status: local specification with user-confirmed testing boundaries. Scope
remains design only. Implementation, dependency installation, model downloads,
training, inference, commits, and pushes are not authorized by this
specification-writing task. Project tracker and triage setup is complete;
the specification has not been published.

## Problem Statement

The researcher has a frozen, labeled synthetic dataset but no reproducible
experiment showing whether LoRA supervised fine-tuning improves FunctionGemma
270M's ability to select a preferred investigation tool and construct its exact
arguments. Comparing loosely related prompts, parsing rules, or incident splits
would confound model changes with harness changes. A correct tool name alone
would also conceal invalid arguments and incomplete calls.

The researcher needs a small, auditable paired comparison that preserves the
existing dataset, separates tool-choice and argument errors, and reports an
improvement, regression, or inconclusive finding honestly. The result concerns
this synthetic benchmark, not real-world threat-hunting competence.

## Solution

Specify a local, Windows-compatible experiment using the untouched
`google/functiongemma-270m-it` model and the identical pinned base model with a
reloadable LoRA adapter. Both arms consume the same frozen incidents, unchanged
tool definitions, native function-calling format, deterministic generation
settings, parser, and evaluator.

Use the existing 350 training incidents for optimization and 75 validation
incidents for development and checkpoint selection. Run an exploratory pilot
with one training seed and at most three predeclared LoRA configurations. After
selection, freeze the adapter and protocol before final paired inference on the
75 incidents in the frozen test split. Preserve real raw predictions, exact-call
metrics, paired changes, and family-clustered uncertainty as local artifacts.

This document is an implementation handoff, not permission to execute it.

## User Stories

1. As a researcher, I want the existing frozen splits loaded directly, so that
   the experiment does not create a new benchmark or alter family membership.
2. As a dataset owner, I want source checksums recorded and verified, so that
   I can detect any accidental change to incidents, labels, or audit metadata.
3. As a researcher, I want configurable dataset locations, so that the pipeline
   works without paths tied to one Windows account.
4. As a collaborator, I want a precise missing-data error, so that an absent
   full dataset cannot silently fall back to the five public preview records.
5. As a researcher, I want the published and local tool catalogs compared,
   so that a definition mismatch stops execution rather than changing the task.
6. As an auditor, I want split counts, tool counts, unique IDs, and family
   isolation checked, so that I know the frozen corpus is wired correctly.
7. As a researcher, I want an explicit model-input allowlist, so that preferred
   calls, rationales, and family or split metadata cannot leak into prompts.
8. As a researcher, I want only each incident's available tools exposed, so that
   the model cannot select from a silently expanded tool set.
9. As a researcher, I want native FunctionGemma formatting, so that training
   targets and inference prompts match the actual model interface.
10. As an auditor, I want prompt and target token inspection, so that format
    mistakes and answer leakage can be demonstrated before training.
11. As a researcher, I want truncation detected, so that missing evidence or tool
    declarations cannot silently change the prediction task.
12. As a researcher, I want one shared generation path for both arms, so that
    adapter application is the intended difference between their predictions.
13. As an evaluator, I want exactly one complete supported call parsed, so that
    tool-name mentions or partial outputs cannot earn complete-call credit.
14. As an evaluator, I want argument types and values preserved exactly, so that
    string PIDs, extra keys, or guessed hostnames are scored as errors.
15. As a researcher, I want tool-choice match reported independently of argument
    validity, so that the source of a complete-call failure remains visible.
16. As an auditor, I want raw generated tokens and text retained, so that parser
    behavior can be checked against actual outputs.
17. As a researcher, I want a baseline on validation before full training, so
    that the harness can be diagnosed without test-driven model changes.
18. As a researcher, I want a small train-only smoke test, so that forward and
    backward passes, adapter saving, reloading, and generation are verified.
19. As a researcher, I want optimization confined to the 350 training incidents,
    so that validation and test remain outside gradient updates.
20. As a researcher, I want the supervised loss boundary verified, so that
    assistant targets are learned without accidentally supervising prompt text.
21. As a researcher, I want a bounded, predeclared configuration search, so that
    disappointing results do not cause unlimited validation-set experimentation.
22. As a researcher, I want validation evaluation after each full epoch, so that
    checkpoint selection follows the agreed task metric.
23. As an auditor, I want deterministic checkpoint tie-breaking, so that the
    selected adapter does not depend on retrospective preference.
24. As a researcher, I want a reloadable adapter tied to its original base
    revision, so that the selected tuned model can be reproduced.
25. As an auditor, I want a protocol lock verified before final test inference,
    so that changes in inputs, settings, or implementation are detected.
26. As a researcher, I want identical incident order and prompt hashes in the
    paired test arms, so that each outcome refers to the same prediction task.
27. As an evaluator, I want every final incident included in metric denominators,
    so that invalid responses cannot inflate reported accuracy.
28. As a researcher, I want per-tool metrics and a confusion matrix, so that
    aggregate accuracy does not hide failures concentrated in one tool.
29. As a researcher, I want corrected, regressed, both-correct, and both-wrong
    counts, so that the effect of tuning is visible at the paired-incident level.
30. As a researcher, I want uncertainty that respects scenario families, so that
    five correlated variations are not treated as five independent situations.
31. As an auditor, I want documented latency timing boundaries and warm-up, so
    that noisy or incomparable timings are not presented as speed gains.
32. As an operator, I want infrastructure failures separated from model-output
    failures, so that a crash does not become a prediction or a silent retry.
33. As an auditor, I want interrupted runs retained and restarted in full under
    identical settings, so that partial predictions are never selectively merged.
34. As a researcher, I want genuine held-out failure examples in the final
    report, so that conclusions are supported by recorded predictions.
35. As a collaborator, I want exact runtime versions, model identity, seeds,
    configurations, and commands documented, so that a later run is reproducible.
36. As a dataset owner, I want private data, model artifacts, credentials, and
    results excluded from Git, so that implementation does not publish them.
37. As a reader, I want the synthetic-label and prior-review limitations stated,
    so that the study is not mistaken for independent operational validation.
38. As the project owner, I want implementation to wait for a later instruction,
    so that specification work respects the current design-only boundary.

## Implementation Decisions

### Authority and existing assets

- The agreed interview decisions override conflicting or stale statements in
  the original implementation brief. Glossary terms define the domain language.
- Preserve the existing 500 incidents, 100 scenario families, five variations
  per family, and 350/75/75 split membership. Each tool has 100 incidents overall
  and 70/15/15 incidents across the three splits. There are 70/15/15 families.
- Resolve family membership from existing audit metadata, never from titles or
  a new split procedure. Consume existing labels without automatic repair.
- Treat the unchanged published tool catalog as authoritative and compare it
  with the local catalog before use. Mismatches are errors, not migration input.
- Source access is read-only. Derived representations may exist in memory or
  ignored local artifacts. Mechanical checks may validate frozen test records;
  test content and outcomes must not guide model or harness development.
- Dataset audit output records source references, hashes, split and tool counts,
  unique incident coverage, family overlap, catalog identity, and validation
  status. A hash audit is not semantic validation of the preferred calls.

### Shared components and contracts

- A frozen-data adapter supplies split records, audit-only family membership,
  available-tool resolution, and a strict model-input projection.
- A native-format boundary constructs inference messages and supervised
  conversations using the pinned model's actual processor or tokenizer and
  tool-aware chat template. Keep the inference prompt builder independent of
  the preferred call. Add an assistant target only for supervised examples.
- A shared model runner loads either untouched base weights or the same base
  plus an adapter, and returns raw tokens, decoded generation, token counts,
  timing, and run identity. No component invokes investigation functions.
- A shared parser and evaluator distinguish structural call extraction,
  supported/available tool resolution, argument schema validation, reference
  matching, and aggregated metrics. Preserve a structurally extracted call for
  diagnostic scoring even when its arguments fail validation.
- A training boundary handles the declared LoRA candidates, native supervised
  examples, loss masking, checkpoint evaluation, and reloadable adapter output.
- A protocol boundary freezes experiment identities and rejects incompatible
  test runs. A reporting boundary consumes paired per-incident results without
  modifying prompts, predictions, labels, or checkpoints.
- Public operations cover dataset validation, train-only smoke testing,
  baseline and tuned validation, training, protocol freezing, final test
  inference, and paired comparison. Paths resolve relative to project or
  configuration locations rather than a particular user's home directory.

### Input and native-format boundary

- Model input contains the actual incident and only the unchanged definitions
  resolved from its available-tool names in a deterministic canonical order.
  Audit rationales, preferred calls, family IDs, split names, evaluator results,
  and generated explanatory features remain outside the input boundary.
- Inference uses developer and user turns only. Native supervised examples add
  exactly one assistant tool-call target. Do not serialize the full labeled
  record into a user turn or substitute a freeform JSON-only response task.
- Verify the required developer instruction, native call grammar, special
  tokens, template support, and loss behavior against the actual pinned model
  assets and primary documentation during implementation. Do not invent a
  grammar or assume native generations are ordinary JSON.
- Keep prompt construction, tool order, deterministic decoding, generation
  limits, parser, and evaluator identical across baseline and tuned arms.
- Measure feasible lengths during permitted development and reject silent
  truncation of declarations, incident facts, or assistant targets. A test-time
  overflow is a reported protocol failure, not permission to tune on the test.

### Parsing and scoring

- Accept complete-call validity only for exactly one complete call to a
  supported available tool with arguments satisfying its unchanged schema.
  Reject unknown or unavailable tools, extra or missing arguments, invalid
  types, incomplete or multiple calls, and non-call prose. Permit only native
  structural framing established by the verified model format.
- Never repair output, fill missing values, coerce a string PID to an integer,
  infer an intended tool from substring mentions, or normalize away a mismatch.
- Primary complete-call accuracy is complete-call matches divided by every
  record in the evaluated split. The name and entire typed argument object
  must equal the preferred tool call; irrelevant object key ordering is ignored.
- Tool-choice accuracy credits a complete, unambiguous single call naming the
  preferred supported tool even when its arguments fail schema validation.
  Unparseable, incomplete, unknown-tool, and multiple-call outputs earn no such
  credit. A string PID can therefore yield a tool-choice match but no validity
  or complete-call match.
- Unconditional argument exact-match compares the extracted typed argument
  object with the reference over all records. No usable extracted object counts
  wrong. Matching arguments can earn this diagnostic even for a wrong tool;
  that outcome never earns a complete-call match.
- Report call validity, per-expected-tool counts, and a confusion matrix. The
  matrix follows structural tool extraction, so a supported tool with bad
  arguments remains in its tool column, while no usable supported single call
  is assigned to a separate invalid/no-call category. Show schema errors
  separately to avoid conflating these diagnostics.
- Every metric includes its numerator and denominator as well as percentage.
  Preserve specific failure categories rather than a single generic error.

### Development and checkpoint selection

- Use one training seed and at most three exact LoRA configurations, with fixed
  ordering, declared before full training. Choose numeric hyperparameters after
  train-only smoke tests and resource measurements; they are not finalized by
  this specification. Do not add candidates in response to validation results.
- Run the original pinned base on validation before full candidate training.
  No demonstrations, fallback rules, answer repair, label changes, or selective
  prediction retries are allowed in either arm.
- Smoke-test two to five training incidents for a few gradient steps, including
  forward loss, backward pass, adapter saving/reloading, and tool-call
  generation. Smoke results are plumbing checks, not scientific outcomes.
- Optimize only on training incidents. Prefer verified assistant-completion-only
  loss; implement a correct tested mask when required by template support.
  Any alternative loss treatment must be explicit and documented before full
  training, never silently substituted.
- Evaluate saved adapters after each full training epoch. Select by highest
  validation complete-call accuracy, then fewer training steps, then fewer
  trainable parameters, then predeclared configuration order. Validation loss
  is diagnostic, not the agreed tie-breaker. Test scores never select an adapter.
- Record the immutable base revision, software versions, training seed, target
  modules, rank, alpha, dropout, trainable parameter count, optimizer, scheduler,
  learning rate, epochs, effective batch size, accumulation, precision, token
  limits, checkpoint cadence, losses, task metrics, and GPU memory behavior.
- Save a reloadable adapter with its original base identity. Do not modify or
  duplicate base weights as the tuned-model deliverable.

### Final paired comparison and recovery

- Freeze dataset and membership hashes, catalog hash, original model revision,
  selected adapter identity and checksum, formatter/parser/evaluator identities,
  generation settings, metric definitions, seed, and software versions before
  final performance inference on the frozen test split.
- Verify the lock before both test arms and comparison. Evaluate the original
  base and then the same base plus selected adapter on the same 75 incident IDs
  in the same order. Require equal prompt and catalog hashes and matching run
  settings except for adapter application and necessary arm identity.
- A per-incident artifact includes incident ID, split, model and adapter
  identities, evaluator-only reference, raw generated token IDs and decoded
  text, structurally extracted call, normalized result when valid, parsing and
  schema status, specific errors, each match indicator, prompt/generation token
  counts, generation latency, and run configuration reference.
- Infrastructure errors stop the affected run. Preserve its partial artifacts
  as an unsuccessful attempt. Restart the entire affected run with identical
  locked settings; do not resume it, combine partial attempts, or selectively
  retry malformed predictions. Do not repeatedly restart completed runs merely
  because their scores disappoint.
- A required settings change invalidates the affected comparison and requires
  a revised protocol and disclosure of any test reuse. Final test results are
  report-only; subsequent performance-driven changes constitute a different
  experiment, not a continuation of the same untouched evaluation.
- Reports include side-by-side counts, percentages, absolute percentage-point
  changes, per-tool results, confusion matrices, and the four paired outcome
  groups, which must sum to 75. Corrected, regressed, and persistent-failure
  examples must come from actual retained predictions.
- Report family-clustered bootstrap uncertainty for the paired complete-call
  difference, preserving each family's five records and both arms together
  when resampling the 15 test families. Document the resampling procedure,
  seed, number of replicates, and interval definition before final test
  scoring. Exact numeric settings remain to be declared. Any optional
  case-independent statistic is explicitly secondary and qualified.
- Report median and p95 generation latency with device, warm-up, CUDA
  synchronization, generation limit, and timing boundaries. State whether model
  loading is excluded. Do not infer reliable speed gains from noisy timings.

### Runtime and preservation

- Target Windows with the available RTX 4070 Ti SUPER and approximately 16 GB
  VRAM, using an isolated Python 3.11/3.12 environment. Pin a compatible CUDA
  PyTorch, Transformers, datasets, accelerate, TRL, and PEFT stack. Prefer BF16
  when verified supported; document any compatible fallback. No quantization
  is introduced by default.
- Verify model access and license prerequisites; never silently accept terms,
  bypass an access restriction, or store credentials in source. Missing access,
  packages, device support, data, or adapters produce precise actionable errors.
- Keep existing published examples, source dataset, split assignments, Git
  history, remote, and pre-existing index intact. Add ignore protection for
  future local artifacts as needed without weakening existing protections.
- Separate implemented, unit-tested, smoke-tested, and fully executed stages.
  Report missing prerequisites and literal working commands rather than
  fabricate successful runs, weights, curves, or metrics.

## Testing Decisions

### Confirmed testing boundaries

The user confirmed the following boundaries during specification review.

Use one primary externally observable boundary: frozen split plus canonical
tools through the experiment workflow to raw, scored, locked, and reported
artifacts. A controlled prediction source supplies deliberate outputs for
CPU-only tests of that workflow; those outputs are test fixtures, not model
results or replacement training data. Both real model arms use the same runner.

A focused native-format integration check additionally inspects rendered tokens
and supervised loss masks with the actual pinned processor/tokenizer. This is
necessary because an otherwise correct report can conceal an incorrect prompt
or training boundary. Do not assert private helper layout, internal call counts,
or a particular module decomposition.

### Required behavior checks

1. Frozen-data audit: verify 500 incidents, 100 families, five records per
   family, 350/75/75 counts, per-tool distribution, unique IDs, unchanged source
   hashes, canonical-tool equality, and zero family overlap. Missing or corrupt
   data fails explicitly; the preview is never a fallback corpus.
2. Inference invariance: changing a preferred call, audit rationale, family
   membership field, or split metadata does not change inference prompt tokens.
   Changing an incident fact or available tool definition does change them.
   Unknown or mismatched catalog definitions fail before generation.
3. Native formatting: inference has no supervised assistant turn; training has
   one native call target; tools and required declarations remain in context;
   supervised tokens and mask cover the intended assistant completion only.
   Unexpected overflow or unsupported template behavior fails explicitly.
4. Parser and scoring golden cases: correct call, supported wrong tool, wrong
   PID, wrong hostname, string and boolean PIDs, extra or missing arguments,
   unknown and unavailable tools, no call, tool-name prose, multiple calls,
   incomplete output, and trailing non-call prose. Assert raw evidence is
   retained and nothing is repaired.
5. Diagnostic distinctions: correct supported name with a string PID earns
   tool-choice credit but not argument exact-match, validity, or complete-call
   credit. Wrong tool with identical arguments may earn unconditional argument
   credit but never complete-call credit. All denominators include failures.
6. Aggregation and pairing: controlled predictions produce exact expected
   metric numerators, denominators, confusion cells, and all four outcome
   groups. Duplicated or missing IDs, mismatched order, prompt changes, or
   incompatible arms fail comparison rather than silently dropping records.
7. Selection: synthetic checkpoint results enforce epoch-based evaluation,
   maximum three declared candidates, the single training seed, and each
   tie-breaking step. Never use test outcomes as selection inputs.
8. Protocol lock: mutations to source bytes, membership, catalog, model,
   adapter, relevant configuration, formatter, parser, evaluator, or software
   identities prevent use of a stale lock. Final test operations require it.
9. Infrastructure interruption: retain partial attempts; restart every incident
   of the affected arm under identical settings; never merge partial results.
   A malformed prediction is scored once and does not trigger restart logic.
10. Family-clustered reporting: fixed controlled predictions and a declared
    resampling seed produce reproducible uncertainty outputs; family membership
    and paired predictions stay together during resampling.
11. GPU smoke test, only after execution is authorized: forward/backward pass,
    finite supervised loss, expected trainable parameters, adapter save/reload,
    generation through the shared path, and retention of the original base
    identity. Do not present this as held-out model performance.
12. Preservation: source hashes and pre-existing Git staging remain unchanged
    after permitted operations. Artifact paths are ignored. No test or runtime
    code executes any investigation function.

Prior art is the existing dataset tests' temporary-directory isolation,
byte-for-byte checks, allowlisted input projection, family-isolation assertions,
and fault injection. Reuse those behavioral patterns. Do not rewrite existing
dataset tests to accommodate a broken adapter or run dataset regeneration over
the source during integration. The historical 18-test result is not a claim that
new pipeline tests have already run. Later verification must run the existing
validator/tests in isolation as needed to protect the original source bytes.

## Out of Scope

- Implementing or executing the pipeline during this specification task.
- Regenerating incidents, changing preferred calls, changing splits, or using
  the five-record preview for optimization or evaluation.
- Actual Windows investigation functions, live endpoint access, SSH, Tailscale,
  Proxmox, API servers, multi-step agents, orchestration frameworks, RAG, vector
  search, dashboards, reinforcement learning, or automatic label repair.
- Unbounded hyperparameter search, a repeated-training-seed study, few-shot
  assistance to one arm, rule-based fallback predictions, or output repair.
- Silent model-term acceptance, source-code secrets, automatic publication of
  full data, private rationales, model weights, or experiment outputs.
- Git staging, commits, pushes, history rewrites, or remote changes.
- Claims of independent expert labels, causal learning mechanisms, repeatable
  gains across seeds, operational detection accuracy, or threat-hunting skill.

## Further Notes

### Source documents and precedence

- [Updated implementation brief](../security_tool_selection_codex_prompt_updated.md).
- [Confirmed design decisions](experiment_design.md).
- [Domain glossary](../GLOSSARY.md).
- [Published tool definitions](../examples/tools.json).
- [Public preview explanation](../examples/README.md).

The later confirmed design controls scoring, checkpoint selection, restart
behavior, pilot budget, and execution authorization. This document supersedes
the brief's stale claim that the initial public files are still uncommitted:
the initial commit is c7cb68c and was already pushed before the design session.

### Existing asset references

The full local project is `security-incident-dataset/`. Its frozen split files
are `data/train.jsonl`, `data/validation.jsonl`, and `data/test.jsonl` under that
root. Audit membership is in `data/label_rationales.jsonl` and
`data/split_manifest.json`; record and tool schemas are in its `configs/`
directory. These are discovery references, not permission to modify them.
The public `examples/tools.json` catalog is authoritative and was previously
verified byte-identical to the local tool catalog.

The current ignore rules protect the full local dataset, original task prompt,
and model directories. Future implementation must additionally protect its
results directory before producing experiment artifacts. The updated brief and
new design documents are untracked; this task does not stage them.

### Test-set disclosure and evidential limits

The historical 25-case author pilot included test incidents INC-249 (FAM-038)
and INC-264 (FAM-046). Preserve the frozen test split and disclose this prior
review. Do not describe it as never seen by every contributor or independently
blind. The public five-record preview contains no test incidents. Prior author
review does not itself establish model-training contamination.

The 75 test incidents represent only 15 correlated scenario families. Labels
are author-reviewed and synthetic, with one preferred tool as an experimental
simplification. Clear information-gap wording, five fixed tools, a tiny model
and corpus, one training seed, simulated tool coverage, and no real execution
limit generalization. Zero or negative tuning improvement is a valid finding.

### Deferred engineering facts

At implementation time, verify the exact immutable model revision, native
format, compatible package versions, accepted model access, and GPU precision
support. Finalize feasible token, batch, and hyperparameter values only after
the permitted measurements, and declare candidates before full training.
The Windows default Python resolves to 2.7; explicit 3.11/3.12 environments
exist, but the proposed ML stack was absent in the inspected environments.

The brief identifies the following primary references for that future work;
their current compatibility has not been verified as part of this spec task:

- [FunctionGemma model card](https://huggingface.co/google/functiongemma-270m-it).
- [Google fine-tuning guide](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma).
- [Google Hugging Face function-calling guide](https://ai.google.dev/gemma/docs/functiongemma/function-calling-with-hf).

### Publication and handoff

The to-spec workflow requests issue-tracker publication with the
`ready-for-agent` label. Setup is complete: GitHub Issues in Cypriotis/huntLoRA
is the configured tracker, and the five default triage labels exist. The user
has confirmed the testing boundaries, but this specification has not been
published or labeled. The setup approval explicitly excluded specification
publication. Tracker readiness is not permission to start implementation;
the design-only boundary remains active.

A later implementation handoff must report discovered asset paths, changes,
checks actually run, stages actually executed, real paired results if available,
blockers with exact commands, artifact locations, and source/Git preservation.
No new pipeline code, tests, model downloads, training, or inference were run
to produce this specification.
