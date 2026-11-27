# Measurement definitions

These definitions match Section III and Section IV of the submission.

## Settings (five arms)

| Label | Meaning |
|-------|---------|
| `code-only` | Repository + natural-language task only |
| `doc-assisted` | Above + README / doc summaries |
| `spec-context` | Above + recovered specification as read-only context |
| `nl-contract` | Above + prose list with same content as the specification |
| `full` | Specification in plan, execution-time judge rejection, post-edit semantic check |

## Per-run outcomes

**Done (completed):** Agent changed target files and the public test suite passes.

**Behavior-preserving completion:** Done **and** recovered specification after the edit is
equivalent to the pre-edit specification **and** hidden differential cases derived from the
pre-edit specification still pass.

Scores for all five settings use the same judge and the same definition.

## Research questions (artifact fields)

| RQ | Primary fields in `tier3-real.json` / `paper-baseline.json` |
|----|----------------------------------------------------------------|
| RQ1 | `H1_behavioralSuccessRates`, `H1_gap_vs_best_baseline` |
| RQ2 | `H2_behavioralGap.highStructuralGap`, `H2_behavioralGap.lowStructuralGap` |
| RQ3 | `H4_testPassButHiddenBreak` (`cases`, `fullRejected`) |
| RQ4 | `H5_costTotals`, `H5_complexOffset` (revisions, recovery time) |

Internal hypothesis labels (`H1`–`H5`) in JSON match the research plan and baseline
builder; the paper prose uses RQ1–RQ4.