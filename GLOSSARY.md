# Windows Investigation Tool-Selection Experiment

A controlled experiment comparing a base model and a fine-tuned model on one
preferred investigative action per synthetic incident.

## Language

**Incident**:
A synthetic case containing observed evidence and an immediate unanswered
investigative question.
_Avoid_: Real investigation, attack confirmation

**Scenario family**:
A curated investigative situation with five controlled incident variations
that share the same underlying decision.
_Avoid_: Five independent scenarios

**Preferred tool call**:
The policy-derived next tool and exact arguments assigned to an incident.
_Avoid_: Expert-validated truth, proven correct investigation

**Model input**:
The incident context and definitions of its available tools, without the
preferred call or audit metadata.
_Avoid_: Full labeled record, rationale-enriched prompt

**Complete-call match**:
Exactly one supported, schema-valid tool call whose name and entire argument
object equal the incident's preferred call.
_Avoid_: Tool-name match, approximate correctness

**Tool-choice match**:
A complete, unambiguous single call naming the preferred supported tool,
regardless of whether its arguments satisfy the schema or match the reference.
_Avoid_: Complete-call match, argument validity

**Exploratory pilot**:
The initial bounded comparison using one training seed and at most three
predeclared LoRA configurations, without a claim of repeatability across seeds.
_Avoid_: Confirmatory study, demonstrated general improvement

**Frozen test split**:
The existing 75 incidents from 15 families reserved for final performance
comparison after development choices are fixed; prior dataset-author review
does not make it previously unseen to every contributor.
_Avoid_: Never-seen data, independently blind holdout

**Paired comparison**:
Base and tuned predictions on the same incidents under the same input,
decoding, parsing, and scoring rules.
_Avoid_: Comparison across different prompts or test cases

**Protocol lock**:
A recorded commitment to the inputs, model identities, and experimental rules
used for the final comparison.
_Avoid_: Proof of independent validation
