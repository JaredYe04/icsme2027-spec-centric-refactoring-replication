# Measurement Definitions

These definitions match Section III and Section IV of the submission.

## Controlled Multi-Language Conditions (Five Conditions)

| JSON Label | Paper Name | Meaning |
|---|---|---|
| `code-only` | Code and task only | Source code, task prompt, and public tests |
| `doc-assisted` | Code and documentation | Adds comments and docstrings |
| `nl-contract` | Natural-language specification | Prose summary of decision rules before editing |
| `spec-context` | Structured specification | Machine-readable behavior specification before editing without post-edit checking |
| `full` | RefactorSeal | Structured specification before editing, post-edit checking, and branch-level revision feedback |

## Original Python Repository Conditions (Four Conditions)

| JSON Label | Paper Name | Meaning |
|---|---|---|
| `project-tests` | Ordinary refactoring | Source code, task instructions, and project tests |
| `spec-before-edit` | Specification before editing | Extracted behavior specification provided up front without post-edit checking |
| `checker-only` | Post-edit checking only | No upfront specification; post-edit checking on $X_f$ with counterexample I/O feedback and no rule attribution |
| `full-lifecycle` | RefactorSeal | Extracted specification guides editing and checks revised code after each edit with rule-level feedback |

## Scoring Criteria

- **Success**: The coding agent modifies the target code, passes all public or project tests used for the task, and preserves the original results in additional behavioral checks.
- **Silent behavioral regression**: An edit that passes all tests used for the task while altering an original result on an additional behavioral check.

## Mapping to Research Questions

- **RQ1 (Completion across approaches)**: Overall completion counts across controlled library tasks (`n = 79`), cross-language template tasks (`n = 60`), and original Python repository tasks (`n = 47`), plus independent patch review (`128` patches).
- **RQ2 (Effect of test coverage)**: Stratified completion across test-blind-spot tasks vs. tasks whose public tests detect the specified change.
- **RQ3 (Silent behavioral regressions)**: Count of edits passing all tests while altering original results.
- **RQ4 (Runtime cost and revision effort)**: Mean specification recovery time, post-edit checking time, coding time, and retries/attempts.
