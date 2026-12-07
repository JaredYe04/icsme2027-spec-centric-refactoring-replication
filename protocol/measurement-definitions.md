# Measurement Definitions

These definitions match Section III and Section IV of the submission.

## Controlled Multi-Language Conditions (Six Conditions, `T = 0`)

| JSON Label | Paper Name | Meaning |
|---|---|---|
| `baseline` | Code and task only | Source code, task prompt, and public tests |
| `doc-assisted` | Code and documentation | Adds comments and docstrings |
| `nl-contract` | Natural-language specification | Prose summary of decision rules before editing |
| `spec-context` | Structured specification | Machine-readable behavior specification before editing without post-edit checking |
| `checker-only` | Checker only | No upfront specification; post-edit differential checking with counterexample mismatch feedback |
| `full` | RefactorSeal | Structured specification and return rules before editing, post-edit checking, and rule-level revision feedback |

## Original Python Repository Conditions (Five Conditions, `T = 0`)

| JSON Label | Paper Name | Meaning |
|---|---|---|
| `project-tests` | Ordinary refactoring | Source code, neutral task instructions, and project tests |
| `spec-before-edit` | Specification before editing | Extracted behavior specification provided up front without post-edit checking |
| `llm-regtest` | LLM regression tests (Choi et al.) | External baseline: pre-refactoring LLM-generated pytest regression tests (baseline-filtered) gating refactoring alongside project tests |
| `checker-only` | Checker only | No upfront specification; post-edit checking on $X_f$ with counterexample I/O feedback and no rule attribution |
| `full-lifecycle` | RefactorSeal | Extracted specification guides editing and checks revised code after each edit with rule-level feedback |

## Scoring Criteria

- **Success**: The coding agent modifies the target code, passes all public or project tests used for the task, and preserves the original results in additional behavioral checks (disjoint held-out checks in original repositories).
- **Silent behavioral regression**: An edit that passes all tests used for the task while altering an original result on an additional behavioral check.

## Mapping to Research Questions

- **RQ1 (Completion across approaches)**: Completion counts across the 27 controlled test-blind-spot tasks (`15` library, `12` four-language template) and 47 original Python repository tasks (`20` repositories), plus independent patch review (`128` patches).
- **RQ2 (Effect of test coverage)**: Comparison between the 112 non-blind-spot controlled tasks (where public tests catch regressions) and the 27 test-blind-spot tasks.
- **RQ3 (Silent behavioral regressions)**: Count of edits passing all tests while altering original results.
- **RQ4 (Runtime cost and revision effort)**: Mean specification recovery time, post-edit checking time, coding time, and retries/attempts.
