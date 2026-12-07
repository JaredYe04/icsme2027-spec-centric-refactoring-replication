# RefactorSeal Replication Package

This anonymous replication package accompanies *RefactorSeal: Specification-Based Quality Assurance for LLM-Assisted Refactoring* (submitted to ICSME 2027). It archives the task definitions, repository revisions, anonymized core tool implementation, and per-trial outcomes across all studies reported in the paper (deterministic decoding `T = 0` with DeepSeek-V3.2 and Qwen3.5-Plus):

1. **Prevalence and standalone checker validation**: 800 refactoring commits across 26 open-source repositories, 78 audited refactoring tasks across 23 repositories, and 95 paired edits for standalone checker validation.
2. **Controlled multi-language stress test (`T = 0`, 324 runs)**: 27 test-blind-spot tasks (15 open-source library tasks and 12 cross-language template tasks across Python, JavaScript, Java, and Go) evaluated under six conditions (`baseline`, `doc-assisted`, `nl-contract`, `spec-context`, `checker-only`, `full`) with identical simplification-pressure task prompts, plus 112 non-blind-spot control tasks.
3. **Evaluation in original Python repositories (`T = 0`, 376 runs)**: 47 test-blind-spot refactoring tasks across 20 open-source Python repositories under four conditions (`project-tests`, `spec-before-edit`, `checker-only`, `full-lifecycle`) with neutral refactoring instructions and disjoint held-out behavioral checks, plus 128 test-passing patches across 48 tasks for independent patch review.

It also includes the anonymized RefactorSeal core tool modules (Python and multi-language AST specification extractors, boundary input synthesizer, differential behavioral checkers, and prompt templates) and an offline replay of the motivating Werkzeug example that runs without model access. The package contains no API keys, personal paths, or institutional identifiers.

## Contents

| Path | What it provides |
|---|---|
| `aggregated-metrics.md` | Summary of all final counts reported in the paper. |
| `tool/python_ast_extractor_and_checker.py` | Python AST behavior specification extractor, boundary input synthesizer, and differential checker. |
| `tool/python_project_context.py` | Repository checkout, test runner, and structural verification helpers for original Python repositories. |
| `tool/python_repo_runner.py` | Four-condition deterministic (`T = 0`) original-repository evaluation runner. |
| `tool/multilang_ast_extractor.mjs` | Multi-language (Python, JS/TS, Java, Go) AST behavior specification extractor. |
| `tool/multilang_differential.mjs` | Multi-language differential input evaluation module. |
| `tool/controlled_prompt_pack.mjs` | Shared prompt builder for the six controlled conditions. |
| `tool/controlled_judge.mjs` | Public test and behavioral check harness for controlled tasks. |
| `tool/controlled_fair_runner.mjs` | Six-condition deterministic (`T = 0`) controlled blind-spot evaluation runner. |
| `metrics/prevalence-summary.json` | Commit-mining and test-blind-spot audit summary (26 repositories, 800 commits, 78 audited tasks). |
| `metrics/checker-validation-*.json` | Per-pair outcomes for the 95 standalone checker validation pairs. |
| `metrics/controlled-blindspot-trials.jsonl` & `metrics/controlled-blindspot-summary.json` | Per-trial outcomes (324 rows) and aggregated summary for the 27 controlled multi-language test-blind-spot tasks across six conditions. |
| `metrics/controlled-nonblindspot-summary.json` | Summary counts for the 112 non-blind-spot controlled tasks. |
| `metrics/original-repo-trials.jsonl` & `metrics/original-repo-summary.json` | Per-trial outcomes (376 rows) and aggregated four-condition summary for the 47 original Python repository tasks (20 repositories). |
| `corpus-list.json` | Anonymized task metadata and repository revisions. |
| `case-replay/` | Source snapshots and tests for replaying the Werkzeug example offline. |
| `protocol/measurement-definitions.md` | Condition definitions, success criteria, and mapping to RQ1--RQ4. |
| `scripts/verify_final_metrics.mjs` | Offline Node.js script that recomputes all paper counts directly from the per-trial JSONL logs and checks them against the summaries. |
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
