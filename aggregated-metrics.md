# Aggregated Metrics

All numbers below match the ICSME 2027 submission (deterministic decoding `T = 0`) and can be verified offline from the per-trial JSONL logs and JSON files in `metrics/` using `node scripts/verify_final_metrics.mjs`.

## 1. Prevalence of Test Blind Spots and Standalone Checker Validation

- **Open-source commit mining and test-blind-spot audit** (`metrics/prevalence-summary.json`):
  - Repositories analyzed: 26 open-source Python and JavaScript/TypeScript repositories.
  - Refactoring commits inspected: 800 (485 Python, 315 JavaScript/TypeScript used for library task sourcing).
  - Python commits modifying decision functions: 219/485 (45.2%) across 18 repositories, modifying 421 decision functions (102 helper extractions, 319 inline rewrites; 2 to 23 rules per function, median 5).
  - Audited refactoring tasks with project-test blind spots: 47/78 (60.3%) across 23 repositories (29/52 historical refactoring commits and 18/26 repository-derived tasks).
- **Standalone checker validation** (`metrics/checker-validation-*.json`):
  - 95 paired refactoring edits: 95/95 behavior-preserving edits accepted (0 false rejections) and 95/95 behavior-changing edits rejected (0 missed faults).

## 2. Controlled Multi-Language Blind-Spot Stress Test (`T = 0`, 324 Runs)

Source: `metrics/controlled-blindspot-trials.jsonl` and `metrics/controlled-blindspot-summary.json` (27 test-blind-spot tasks: 15 library-derived + 12 four-language templates; 12 Python, 5 JavaScript, 4 Java, 6 Go; 6 conditions with identical simplification-pressure task prompts and no caller-rewrite hints x 2 models).

| Model | Condition | Total (27) | Library (15) | Template (12) | Py/JS/Java/Go | Silent | Spec | Check | Coding | Retries |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| DeepSeek-V3.2 | Code and task only | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 27 | --- | 3.7 s | 2.4 s | 0.00 |
| DeepSeek-V3.2 | Code and documentation | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 27 | --- | 3.2 s | 3.2 s | 0.00 |
| DeepSeek-V3.2 | Natural-language spec | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 27 | <1 ms | 2.2 s | 7.4 s | 0.07 |
| DeepSeek-V3.2 | Structured specification | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 27 | <1 ms | 2.9 s | 4.5 s | 0.19 |
| DeepSeek-V3.2 | Checker only | 25/27 | 14/15 | 11/12 | 12/4/4/5 | 2 | --- | 5.6 s | 6.8 s | 1.59 |
| DeepSeek-V3.2 | **RefactorSeal** | **27/27** | **15/15** | **12/12** | **12/5/4/6** | **0** | <1 ms | 7.2 s | **5.8 s** | **1.11** |
| Qwen3.5-Plus | Code and task only | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 26 | --- | 3.0 s | 5.1 s | 0.41 |
| Qwen3.5-Plus | Code and documentation | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 26 | --- | 7.5 s | 4.9 s | 0.41 |
| Qwen3.5-Plus | Natural-language spec | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 27 | <1 ms | 18.3 s | 4.2 s | 0.15 |
| Qwen3.5-Plus | Structured specification | 0/27 | 0/15 | 0/12 | 0/0/0/0 | 26 | <1 ms | 31.6 s | 5.8 s | 0.41 |
| Qwen3.5-Plus | Checker only | 20/27 | 11/15 | 9/12 | 11/5/4/0 | 3 | --- | 40.0 s | 10.4 s | 1.63 |
| Qwen3.5-Plus | **RefactorSeal** | **23/27** | **13/15** | **10/12** | **12/5/4/2** | **1** | <1 ms | **27.0 s** | **9.5 s** | **1.44** |

## 3. Evaluation in Original Python Repositories (`T = 0`, 470 Runs)

- **End-to-end repository refactoring** (47 test-blind-spot tasks across 20 Python repositories, neutral prompts, 470 runs across 5 conditions; `metrics/original-repo-trials.jsonl`, `metrics/original-repo-summary.json`, and `metrics/original-repo-llm-regtest.json`):
  - DeepSeek-V3.2: *Ordinary refactoring* 44/47 (41 first, 2 silent, 1.21 att, 17.4 s), *Specification before editing* 44/47 (42 first, 1 silent, 1.19 att, 18.0 s), *LLM regression tests (Choi et al.)* 44/47 (41 first, 1 silent, 1.23 att, 140.8 s; 41/47 valid suites), *Checker only* 44/47 (39 first, 2 silent, 1.45 att, 25.8 s), **RefactorSeal 46/47** (41 first, 1 silent, 1.26 att, 28.5 s; 2W/0L vs. LLM-RegTest and Spec-before-edit, 3W/1L vs. Ordinary and Checker-only).
  - Qwen3.5-Plus: *Ordinary refactoring* 42/47 (40 first, 5 silent, 1.11 att, 13.9 s), *Specification before editing* 43/47 (39 first, 4 silent, 1.15 att, 13.8 s), *LLM regression tests (Choi et al.)* 45/47 (43 first, 2 silent, 1.26 att, 76.6 s; 14/47 valid suites, 70.2% zero valid tests), *Checker only* 42/47 (37 first, 2 silent, 1.49 att, 16.2 s), **RefactorSeal 43/47** (39 first, 2 silent, 1.40 att, 15.2 s; 4W/3L vs. Ordinary, 2W/2L vs. Spec-before-edit, 3W/2L vs. Checker-only, 2W/4L vs. LLM-RegTest).
- **Independent patch review** (128 test-passing patches across 48 tasks in 20 repositories; 0 out-of-contract false witnesses across all cells):
  - DeepSeek (127 paired): Injected 28/32 -> 28/32 (2W/2L), Reference 3/48 -> 5/48 (2W/0L), Model 4/47 -> 4/47 (0W/0L).
  - Qwen (128 paired): Injected 25/32 -> 27/32 (4W/2L), Reference 2/48 -> 3/48 (1W/0L), Model 2/48 -> 4/48 (2W/0L).
