# huntLoRA reproducible exploratory pilot report

Status: completed official paired test. This publication contains aggregate results only; the full dataset, per-incident predictions, labels, model weights and machine-bound freeze artifacts remain private. Publication was authorized after the experiment completed.

## 1. Executive summary

We tested whether supervised LoRA fine-tuning helps FunctionGemma 270M select the preferred Windows investigation tool and construct its exact arguments. Both conditions evaluated the same 75 held-out incidents (15 families) from an unchanged 500-record synthetic corpus.

Complete-call accuracy: original 2/75 (2.67%); selected LoRA 51/75 (68.00%); change +65.33 percentage points. The selected adapter improved measured complete-call accuracy on this synthetic split. This single-seed, small-family pilot does not establish production readiness or real-incident investigation quality.

## 2. Research question and hypothesis

Does supervised LoRA fine-tuning improve FunctionGemma 270M’s ability to select the correct Windows investigation tool and generate valid, exact arguments on unseen synthetic incident families?

The original motivation is that supervised examples may specialize a small native function-calling model to the domain’s immediate information gaps and target-argument policy. This is an exploratory expectation, not a guaranteed positive result. No hypothesis, checkpoint, prompt, parser, metric or uncertainty method was revised after test predictions. Family-disjoint membership does not guarantee semantic novelty.

## 3. Dataset and ground truth

The author first defined a labeling policy and 100 curated investigative situations (20 per tool). Each family has five controlled variations of context, facts, wording/order, time, hostname and PID while preserving its immediate unanswered question. These dependent variations produce 500 records. Seed 731029 assigns whole families per tool before expansion: 350 train/70 families, 75 validation/15 families, 75 test/15 families. Existing bytes and assignments were preserved.

Preferred calls reflect the immediate missing fact: process relationships → get_process_tree; invocation/image/identity → get_process_details; live endpoints/flows → get_network_connections; host audit chronology/actors → get_windows_events; current automatic-launch registration → get_persistence_entries. Process tools require the supplied integer process_id; host tools require the exact supplied hostname string. Extra parameters are forbidden. Every incident supplies both targets.

Labels and rationales were author-reviewed synthetic ground truth, without independent expert validation. Synthetic tool-selection correctness is agreement with this simplified policy, not evidence of real investigation quality. The private dataset is not distributed with the five-record public preview. Prior dataset-author review included two test incidents, disclosed before evaluation; the test was isolated from model development, but was not unseen to every contributor.

## 4. Experimental setup

Base and tokenizer: `google/functiongemma-270m-it@39eccb091651513a5dfb56892d3714c1b5b8276c`. Both conditions use the pinned native FunctionGemma chat template, canonical tools, developer instruction and allowlisted incident fields. Preferred calls, rationales, family metadata and split information never enter prompts. The shared evaluator reads the preferred call after generating each prediction. No selected tool executes.

Freeze: `freeze-v1-001`; source: `5ae610558bc80c975d72197247d5ccf0830f3ead`; manifest SHA-256: `36531fce5371040fcc196e821e593629be22da81de6168a3cf6e8cae072c753a`. Adapter weights SHA-256: `f6831ad82db58bc7efb3ccef72af33571394316a977b61b9f58fbe35c88c35e8`. Adapter config SHA-256: `13ff8e46831fb1a45b0a617365ed0e840a3699cdbf0b4c45578b8b1fe6506f7c`.

Inference is unquantized CUDA BF16, eager attention, batch 1, seed 0, deterministic algorithms enabled, greedy single-beam generation, dynamic cache, compilation disabled, maximum 128 new tokens and 4096 input tokens, without truncating prompts or repairing outputs. Adapter merging is disabled. Both conditions run the same frozen parser, schema validator and scoring implementation.

Training uses TRL SFTTrainer and PEFT LoRA with assistant-completion-only loss. The frozen training implementation audits loss masks, nonzero adapter gradients, fixed base weights and serialized adapter tensors. Runtime versions and full settings are preserved in the lock and machine-readable manifests.

| Environment | Baseline | Fine-tuned |
|---|---|---|
| device_name | NVIDIA GeForce RTX 4070 Ti SUPER | NVIDIA GeForce RTX 4070 Ti SUPER |
| device_memory_bytes | 17170956288 | 17170956288 |
| dtype | torch.bfloat16 | torch.bfloat16 |
| cuda_version | 12.8 | 12.8 |
| python | 3.11.9 | 3.11.9 |
| platform | Windows | Windows |

## 5. Training and model selection

The bounded pilot trained exactly A (rank 8, LR 0.0001), B (rank 8, LR 0.0002), C (rank 16, LR 0.0001), in that fixed order, three full epochs each on 350 training records. All saved epochs were evaluated on the same 75 validation incidents. Alpha=2×rank, dropout=0, q_proj/v_proj, AdamW Torch, constant scheduler, weight decay/warmup=0, betas=(0.9,0.999), epsilon=1e-8, clipping=1, batch/accumulation=1/1, supervised length=1024, seed=0, BF16, no packing or gradient checkpointing.

| Candidate | Epoch | Steps | Trainable parameters | Validation complete calls | Training loss |
|---|---:|---:|---:|---:|---:|
| A | 1 | 350 | 368640 | 22/75 | 0.06630185222 |
| A | 2 | 700 | 368640 | 45/75 | 0.014905224 |
| A | 3 | 1050 | 368640 | 46/75 | 0.002702817988 |
| B | 1 | 350 | 368640 | 32/75 | 0.04617811579 |
| B | 2 | 700 | 368640 | 52/75 | 0.004498266535 |
| B | 3 | 1050 | 368640 | 45/75 | 0.0008419934731 |
| C | 1 | 350 | 737280 | 30/75 | 0.04404343528 |
| C | 2 | 700 | 737280 | 46/75 | 0.003547145195 |
| C | 3 | 1050 | 737280 | 43/75 | 0.0001739840599 |

Selected B, epoch 2, 52/75 validation complete calls, 700 steps, 368640 trainable parameters. It uniquely maximized validation complete-call count; no tie-breaker was needed. The fixed fallback tie-breakers are fewer cumulative optimizer steps, fewer trainable parameters, then earlier configuration order. Untouched-base validation complete-call accuracy was 1/75 (1.33%). Selection did not require improvement over baseline. Selected weights were copied byte-for-byte, all nine checkpoints were reverified, and historical fresh-process reload matched all 75 validation predictions. No retraining or checkpoint substitution occurred for this final test.

Before test exposure, repeated generation on five training inputs per condition (twice each) matched exact output token IDs. Official arms used separate fresh processes without warmup. This checks local repeatability, not universal numerical determinism.

## 6. Final test results

Primary success requires exactly one supported, complete, parseable call, schema-valid arguments, the preferred tool and exact normalized arguments. All 75 records remain in every accuracy denominator. Tool-choice credit requires one unambiguous supported complete call and is diagnostic even if arguments violate schema. Argument accuracy compares the entire argument object independently of tool name; it can therefore exceed tool accuracy. No value coercion, output repair, retries or fallback predictions are allowed.

| Metric | Baseline | Fine-tuned | Difference |
|---|---:|---:|---:|
| Tool-selection accuracy | 2/75 (2.67%) | 51/75 (68.00%) | +65.33 pp |
| Argument exact accuracy | 6/75 (8.00%) | 68/75 (90.67%) | +82.67 pp |
| Function-call validity | 9/75 (12.00%) | 75/75 (100.00%) | +88.00 pp |
| Complete-call accuracy (primary) | 2/75 (2.67%) | 51/75 (68.00%) | +65.33 pp |
| Median latency | 1.953286 s | 0.727048 s | -1.226238 s |
| P95 latency | 2.784830 s | 1.014210 s | -1.770619 s |

Matched recorded timing and hardware conditions; first-call effects included.

Latency is synchronized CUDA wall time around model.generate, including prompt processing/prefill and autoregressive generation, excluding loading, CPU tokenization, tensor transfer before timing, decoding text, parsing and scoring. Each run includes its first call, with no warmup. P95 is nearest rank ceil(0.95×75), the 72nd sorted observation. Output lengths and first-call effects can affect latency; matched recorded environments do not establish a general speed advantage.

## 7. Paired analysis

| Category | Count |
|---|---:|
| both_correct | 1 |
| both_wrong | 23 |
| corrected | 50 |
| regressed | 1 |

Net improvement = corrected − regressed = +49 incidents. Accuracy difference = 100×net/75 = +65.33 pp. Categories are mutually exclusive and sum to 75; paired calls and prompts were aligned by incident ID and checked for unchanged order.

## 8. Statistical uncertainty

Exact two-sided McNemar: corrected=50, regressed=1, discordant=51, p=4.61852778244e-14. The exact binomial tail uses p=0.5 under equal marginal success probabilities. Independence of incident pairs is not satisfied by related within-family variations, so this p-value is exploratory and not family-adjusted.

95% interval for the complete-call difference: [+45.33, +84.00] pp. Frozen method: paired family-cluster percentile bootstrap; seed=731029; replications=10000; families=15. Each replicate samples 15 whole families with replacement, retaining all five variations and both model outcomes. Python MT19937, sorted family IDs, percentile endpoints and linear interpolation at (B−1)q are fixed. Exchangeable independent families are assumed; only 15 clusters limit interval coverage and precision. This interval describes the paired incident accuracy change under family resampling, not uncertainty across training seeds or model-selection procedures. A nonsignificant result would not establish equivalence; a positive result does not prove deployment safety.

## 9. Per-tool performance

The test distribution below was measured from retained expected calls, rather than assumed.

| Expected tool | Baseline complete calls | Fine-tuned complete calls | Change (pp) |
|---|---:|---:|---:|
| get_process_tree | 2/15 (13.33%) | 7/15 (46.67%) | +33.33 |
| get_process_details | 0/15 (0.00%) | 12/15 (80.00%) | +80.00 |
| get_network_connections | 0/15 (0.00%) | 9/15 (60.00%) | +60.00 |
| get_windows_events | 0/15 (0.00%) | 8/15 (53.33%) | +53.33 |
| get_persistence_entries | 0/15 (0.00%) | 15/15 (100.00%) | +100.00 |

Tool categories have only three test families each. Differences describe these predictions; their causal mechanism is not identified. Full aggregate secondary per-tool counts are in [aggregate_results.json](aggregate_results.json).

### Baseline tool-selection confusion matrix

Rows are preferred tools; columns are predicted tools. <invalid> retains missing, malformed or unsupported calls.

| Expected | get_process_tree | get_process_details | get_network_connections | get_windows_events | get_persistence_entries | <invalid> |
|---|---:|---:|---:|---:|---:|---:|
| get_process_tree | 2 | 0 | 0 | 0 | 0 | 13 |
| get_process_details | 1 | 0 | 0 | 0 | 0 | 14 |
| get_network_connections | 3 | 0 | 0 | 0 | 0 | 12 |
| get_windows_events | 0 | 0 | 0 | 0 | 0 | 15 |
| get_persistence_entries | 3 | 0 | 0 | 0 | 0 | 12 |

### Finetuned tool-selection confusion matrix

Rows are preferred tools; columns are predicted tools. <invalid> retains missing, malformed or unsupported calls.

| Expected | get_process_tree | get_process_details | get_network_connections | get_windows_events | get_persistence_entries | <invalid> |
|---|---:|---:|---:|---:|---:|---:|
| get_process_tree | 7 | 0 | 5 | 2 | 1 | 0 |
| get_process_details | 0 | 12 | 3 | 0 | 0 | 0 |
| get_network_connections | 4 | 1 | 9 | 1 | 0 | 0 |
| get_windows_events | 0 | 3 | 0 | 8 | 4 | 0 |
| get_persistence_entries | 0 | 0 | 0 | 0 | 15 | 0 |

## 10. Error analysis

Independent flags below can overlap and are descriptive; they do not redefine frozen scores. Wrong PID/hostname counts compare that same argument key when present in both predicted and expected calls. Missing/type/extra-argument counts use the predicted canonical tool schema. A wrong tool with a different argument schema is not automatically a copied-value error.

| Observed flag | Baseline | Fine-tuned |
|---|---:|---:|
| wrong_tool | 7 | 24 |
| wrong_arguments | 3 | 7 |
| invalid_function_call | 66 | 0 |
| schema_violation | 0 | 0 |
| malformed | 66 | 0 |
| missing_call | 0 | 0 |
| multiple_calls | 66 | 0 |
| unsupported_tool | 0 | 0 |
| unavailable_tool | 0 | 0 |
| output_truncation | 0 | 0 |
| incorrect_pid | 0 | 0 |
| incorrect_hostname | 0 | 0 |
| missing_arguments | 0 | 0 |
| invalid_argument_types | 0 | 0 |
| unexpected_arguments | 0 | 0 |
| wrong_arguments_with_correct_tool | 0 | 0 |

Measured diagnostic changes were tool selection +65.33 pp, unconditional argument match +82.67 pp, and call validity +88.00 pp. Thus these metrics must be interpreted jointly: the complete-call difference cannot be attributed solely to tool selection. Malformed output counts were 66 and 0; wrong-tool flags among parsed calls were 7 and 24. These are descriptions of observed outputs, not a causal decomposition of learning.


### Private example analysis

Actual corrected, regressed and persistent-failure examples were reviewed against retained raw predictions. Their full calls, preferred labels, incident identifiers and per-incident outcomes remain in the private archive. Neither condition had a correct-tool prediction with incorrect arguments. No example was fabricated for that absent category.

## 11. Threats to validity

The evidence is synthetic and ground truth is author-reviewed rather than independently expert-validated. The training sample is small (350), validation and test are limited (75 each), and five variations within each family are dependent. Family-disjoint membership prevents literal family crossover, but different families can share wording, semantics or broad objectives. Keyword learning can explain some performance without robust reasoning. Prior author exposure to two test cases is disclosed. Single-step selection among five tools has limited complexity: no tools execute, no multi-step investigation occurs, and no real-world deployment is evaluated. A single training seed and selection among nine validation checkpoints introduce model-selection uncertainty and do not demonstrate repeatability across seeds. GPU kernels, precision, software and hardware can produce numerical differences on other systems despite observed local repeatability. Unsigned local hashes detect changes, not cryptographic authenticity. The small number of families limits uncertainty estimation.

## 12. Conclusion

Under the frozen protocol, the selected adapter improved measured complete-call accuracy from 2/75 (2.67%) to 51/75 (68.00%) (+65.33 pp). The observed paired balance was 50 corrections and 1 regression. These results support the stated observation of generalization to this held-out synthetic family split, with the reported family-clustered uncertainty. They do not establish real investigation quality, autonomous threat hunting, deployment readiness, causally better reasoning or training-seed robustness. No post-test optimization or additional training was performed.

## 13. Reproduction instructions

See [reproducibility.md](reproducibility.md) for exact Windows commands, dependencies, protected dataset requirements, output paths, provenance checks and the one-completed-run restriction. The exact freeze and its integrity sidecars are retained in the private experiment archive. Published [aggregate_results.json](aggregate_results.json) preserves the aggregate measurements and immutable model, adapter and freeze identities. Machine-readable predictions, metrics, paired outcomes and uncertainty were generated before this human-readable report.

## Verification and review record

The mandatory freeze check passed before inference and again after execution. All 104 discovered tests ran before exposure: 102 passed, two historical opt-in real-model/LoRA smoke integrations skipped. Native-tokenizer and training-mask integrations were enabled; actual repeated train-only generation and both final model evaluations ran separately. Mypy passed all 20 source files, pip check passed, and git diff --check passed. No experiment source changed and no new implementation tests were needed. Existing synthetic fixture tests validate software behavior, not measured model outcomes.

Independent standards and specification reviews found no blocker for this execution. Standards identified one pre-existing issue: a rejected output path in the unused freeze create CLI can still receive a failure report. That command was not used; final artifacts are confined to ignored artifacts/. The issue is preserved in preflight/standards_review.md rather than changing the primary frozen implementation. A request-shape duplication suggestion is nonblocking. Final consistency reviews are retained separately. At experiment completion, source, tracked files, public preview, index, commit history, remote and frozen data/tool/adapter bytes were checked unchanged. Publication and issue closure were authorized afterward, without rerunning inference or changing the experimental protocol.

The experiment used frozen commit `5ae610558bc80c975d72197247d5ccf0830f3ead`. This subsequent documentation commit publishes aggregate evidence only. The original experiment checkout remains at the frozen source revision; publishing branch/history/remote changes occur after its archived Git preservation checks. Those historical checks describe the completed evaluation, not a requirement to undo the later authorized publication.
