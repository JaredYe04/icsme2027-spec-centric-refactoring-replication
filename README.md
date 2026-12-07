# RefactorSeal Replication Package

This anonymous replication package accompanies *RefactorSeal: Specification-Based Quality Assurance for LLM-Assisted Refactoring* (submitted to ICSME 2027). It archives the task definitions, repository revisions, anonymized core tool implementation, and per-trial outcomes across all studies reported in the paper (deterministic decoding `T = 0` with DeepSeek-V3.2 and Qwen3.5-Plus):

1. **Prevalence and standalone checker validation**: 800 refactoring commits across 26 open-source repositories (485 Python commits analyzed for decision-function prevalence; 315 JS/TS commits used for library task sourcing), 78 audited refactoring tasks across 23 repositories, and 95 paired edits for standalone checker validation.
2. **Controlled multi-language stress test (`T = 0`, 324 runs)**: 27 test-blind-spot tasks (15 open-source library tasks and 12 cross-language template tasks across Python, JavaScript, Java, and Go) evaluated under six conditions (`baseline`, `doc-assisted`, `nl-contract`, `spec-context`, `checker-only`, `full`) with identical simplification-pressure task prompts and no caller-rewrite hints.
3. **Evaluation in original Python repositories (`T = 0`, 470 runs)**: 47 test-blind-spot refactoring tasks across 20 open-source Python repositories under five conditions (`project-tests`, `spec-before-edit`, `llm-regtest` [Choi et al., 2024 external baseline], `checker-only`, `full-lifecycle`) with neutral refactoring instructions and disjoint held-out behavioral checks, plus 128 test-passing patches across 48 tasks for independent patch review.

## Contents

| Path | What it provides |
|---|---|
| `aggregated-metrics.md` | Summary of all final counts reported in the paper. |
| `tool/run_spec_effect_v2.py` | Python `ast` behavior specification extractor, boundary input synthesizer, and differential checker. |
| `tool/project_context.py`, `tool/run_project_context.py`, `tool/run_spec_effect.py`, `tool/run_checker_only_v2.py` | Complete Python repository checkout, test runner, structural verification, and feedback helper modules. |
| `tool/run_spec_effect_v3.py`, `tool/run_llm_regtest_v3.py` | Deterministic (`T = 0`) original-repository runners (4-arm RefactorSeal ablation + external Choi et al. LLM regression-test baseline). |
| `tool/controlled_fair_runner.mjs` & `tool/lib/*.mjs` | Complete controlled 6-condition runner, lightweight multi-language rule extractor (`lib/spec_agent.mjs`), differential evaluator, prompt builder, and judge. |
| `metrics/prevalence-summary.json` | Commit-mining and test-blind-spot audit summary (26 repositories, 800 commits, 78 audited tasks). |
| `metrics/checker-validation-*.json` | Per-pair outcomes for the 95 standalone checker validation pairs. |
| `metrics/controlled-blindspot-trials.jsonl` & `metrics/controlled-blindspot-summary.json` | Per-trial outcomes (324 rows) and aggregated summary for the 27 controlled multi-language test-blind-spot tasks across six conditions. |
| `metrics/original-repo-trials.jsonl`, `metrics/original-repo-summary.json`, `metrics/original-repo-llm-regtest.json` | Per-trial outcomes (470 rows) and aggregated five-condition summaries for the 47 original Python repository tasks (20 repositories). |
| `metrics/patch-review-summary.json` | Verified findings summary for the 128-patch independent patch-review study (Table II(b)). |
| `corpus-list.json` | Anonymized task metadata and repository revisions. |
| `case-replay/` | Source snapshots and tests for replaying the Werkzeug example offline. |
| `protocol/measurement-definitions.md` | Condition definitions, success criteria, and mapping to RQ1--RQ4. |
| `scripts/verify_final_metrics.mjs` | Offline Node.js script that recomputes all paper counts directly from the 324 + 470 per-trial JSONL logs and checks them against all summaries. |
| `LICENSE.md` | Licensing and attribution information. |

## Verify Paper Counts Offline

```sh
node scripts/verify_final_metrics.mjs
```

## Replay the Werkzeug Example Offline

```sh
python case-replay/replay_case.py
```
