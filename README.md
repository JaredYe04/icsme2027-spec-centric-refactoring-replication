# RefactorSeal Replication Package

This anonymous replication package accompanies *RefactorSeal: Specification-Based Quality Assurance for LLM-Assisted Refactoring* (submitted to ICSME 2027). It archives the task definitions, repository revisions, and per-run outcomes across all studies reported in the paper:

1. **Prevalence and standalone checker validation**: 800 refactoring commits across 26 open-source repositories, 78 audited refactoring tasks across 23 repositories, and 95 paired edits for standalone checker validation.
2. **Controlled multi-language evaluation**: 139 tasks (79 open-source library tasks and 60 cross-language template tasks across Python, JavaScript, Java, and Go) evaluated under five conditions with DeepSeek V4.1 Flash and Qwen 3.8 Flash (1,390 runs).
3. **Evaluation in original Python repositories**: 47 test-blind-spot refactoring tasks across 20 open-source Python repositories under four conditions including *Post-edit checking only* (376 runs) and 128 test-passing patches across 48 tasks for independent patch review.

It also includes the anonymized RefactorSeal tool implementation (specification extractor, input synthesizer, behavioral checker, and prompt templates) and an offline replay of the motivating Werkzeug example that runs without model access. The package contains no API keys, personal paths, or institutional identifiers.

## Contents

| Path | What it provides |
|---|---|
| `aggregated-metrics.md` | Summary of all final counts reported in the paper. |
| `tool/` | Anonymized RefactorSeal core implementation: specification extractor, boundary input synthesizer, checker, and prompt templates (`extract_and_check.py`, `checker_only_ablation.py`, `controlled_prompt_pack.mjs`, `controlled_judge.mjs`). |
| `metrics/prevalence-summary.json` | Commit-mining and test-blind-spot audit summary (26 repositories, 800 commits, 78 audited tasks). |
| `metrics/checker-validation-*.json` | Per-pair outcomes for the 95 standalone checker validation pairs. |
| `metrics/controlled-summary.json` & `metrics/controlled-*.json` | Per-run outcomes and summary counts for all 1,390 controlled multi-language runs. |
| `metrics/original-repo-summary.json` | Four-condition summary, first-attempt passes, mean attempts, and paired statistics for the 47 original Python repository tasks (20 repositories, 376 runs). |
| `corpus-list.json` | Anonymized task metadata and repository revisions. |
| `case-replay/` | Source snapshots and tests for replaying the Werkzeug example offline. |
| `protocol/measurement-definitions.md` | Condition definitions, success criteria, and mapping to RQ1--RQ4. |
| `scripts/verify_final_metrics.mjs` | Offline Node.js script that recomputes and checks the main paper counts from the shipped JSON files. |
| `LICENSE.md` | Licensing and attribution information. |

## Verify Paper Counts Offline

With Node.js 18+ installed, run from the package root:

```sh
node scripts/verify_final_metrics.mjs
```

## Replay the Werkzeug Example Offline

With Python 3 installed, run from the package root:

```sh
python case-replay/replay_case.py
```

The replay runs public tests, relocation checks, and boundary behavior checks against the original module and saved model edits without calling external models.
