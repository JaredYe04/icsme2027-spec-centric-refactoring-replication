# Aggregated Metrics

All numbers below match the ICSME 2027 submission and can be verified offline from the JSON files in `metrics/` using `node scripts/verify_final_metrics.mjs`.

## 1. Prevalence of Test Blind Spots and Standalone Checker Validation

- **Open-source commit mining and test-blind-spot audit** (`metrics/prevalence-summary.json`):
  - Repositories analyzed: 26 open-source Python and JavaScript/TypeScript repositories.
  - Refactoring commits inspected: 800 (485 Python, 315 JavaScript/TypeScript).
  - Python commits modifying decision functions: 219/485 (45.2%) across 18 repositories, modifying 421 decision functions (102 helper extractions, 319 inline rewrites; 2 to 23 rules per function, median 5).
  - Audited refactoring tasks with project-test blind spots: 47/78 (60.3%) across 23 repositories (29/52 historical refactoring commits and 18/26 repository-derived tasks).
- **Standalone checker validation** (`metrics/checker-validation-*.json`):
  - 95 paired refactoring edits: 95/95 behavior-preserving edits accepted (0 false rejections) and 95/95 behavior-changing edits rejected (0 missed faults).

## 2. Controlled Multi-Language Evaluation (1,390 Runs)

Source: `metrics/controlled-summary.json` and `metrics/controlled-{library,templates}-{deepseek,qwen}.json`.

### Open-Source Library Tasks (n = 79: 15 Blind-Spot, 55 Test-Caught, 9 Simple)

| Model | Condition | Overall | Blind-Spot | Caught | Simple | Silent | Spec / Check | Coding | Retries |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek | Code and task only | 66/79 | 2/15 | 55/55 | 9/9 | 13 | 43 ms / 13.1 s | 544.8 s | 0.78 |
| DeepSeek | Code and documentation | 63/79 | 0/15 | 54/55 | 9/9 | 16 | 65 ms / 9.8 s | 622.2 s | 0.91 |
| DeepSeek | Natural-language spec | 64/79 | 1/15 | 54/55 | 9/9 | 15 | 40 ms / 9.2 s | 467.9 s | 0.75 |
| DeepSeek | Structured specification | 67/79 | 3/15 | 55/55 | 9/9 | 12 | 48 ms / 10.8 s | 516.6 s | 0.84 |
| DeepSeek | **RefactorSeal** | **79/79** | **15/15** | **55/55** | **9/9** | **0** | **34 ms / 6.7 s** | **157.6 s** | **0.03** |
| Qwen | Code and task only | 74/79 | 11/15 | 54/55 | 9/9 | 4 | 13 ms / 2.4 s | 290.4 s | 0.71 |
| Qwen | Code and documentation | 71/79 | 11/15 | 51/55 | 9/9 | 7 | 21 ms / 3.4 s | 283.4 s | 0.73 |
| Qwen | Natural-language spec | 69/79 | 9/15 | 51/55 | 9/9 | 6 | 20 ms / 5.6 s | 273.6 s | 0.71 |
| Qwen | Structured specification | 71/79 | 10/15 | 52/55 | 9/9 | 8 | 35 ms / 9.9 s | 293.1 s | 0.73 |
| Qwen | **RefactorSeal** | **79/79** | **15/15** | **55/55** | **9/9** | **0** | **29 ms / 2.9 s** | **156.3 s** | **0.16** |

### Cross-Language Template Tasks (n = 60: 12 Blind-Spot, 27 Test-Caught, 9 Helper-Extraction, 12 Simple)

| Model | Condition | Overall | Blind-Spot | Caught | Simple / Move | Silent | Spec / Check | Coding | Retries |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek | Code and task only | 49/60 | 2/12 | 27/27 | 12/12 / 8/9 | 11 | 101 ms / 16.1 s | 492.4 s | 0.75 |
| DeepSeek | Code and documentation | 48/60 | 0/12 | 27/27 | 12/12 / 9/9 | 12 | 69 ms / 12.6 s | 448.7 s | 0.72 |
| DeepSeek | Natural-language spec | 51/60 | 3/12 | 27/27 | 12/12 / 9/9 | 9 | 27 ms / 7.3 s | 373.3 s | 0.48 |
| DeepSeek | Structured specification | 49/60 | 1/12 | 27/27 | 12/12 / 9/9 | 11 | 93 ms / 14.5 s | 354.9 s | 0.57 |
| DeepSeek | **RefactorSeal** | **60/60** | **12/12** | **27/27** | **12/12 / 9/9** | **0** | **48 ms / 12.1 s** | **180.7 s** | **0.03** |
| Qwen | Code and task only | 58/60 | 10/12 | 27/27 | 12/12 / 9/9 | 2 | 25 ms / 2.9 s | 239.3 s | 0.13 |
| Qwen | Code and documentation | 59/60 | 11/12 | 27/27 | 12/12 / 9/9 | 1 | 27 ms / 6.5 s | 275.3 s | 0.18 |
| Qwen | Natural-language spec | 59/60 | 12/12 | 27/27 | 12/12 / 8/9 | 1 | 26 ms / 6.5 s | 295.8 s | 0.15 |
| Qwen | Structured specification | 60/60 | 12/12 | 27/27 | 12/12 / 9/9 | 0 | 13 ms / 7.7 s | 283.3 s | 0.08 |
| Qwen | **RefactorSeal** | **60/60** | **12/12** | **27/27** | **12/12 / 9/9** | **0** | **20 ms / 4.3 s** | **156.3 s** | **0.03** |

## 3. Evaluation in Original Python Repositories

- **End-to-end repository refactoring** (47 test-blind-spot tasks across 20 Python repositories, 376 runs across 4 conditions; `metrics/original-repo-summary.json`):
  - DeepSeek: *Ordinary refactoring* 42/47 (41 first attempt, 4 silent, 1.17 att), *Specification before editing* 47/47 (41 first, 0 silent, 1.15 att), *Post-edit checking only* 44/47 (41 first, 1 silent, 1.38 att), **RefactorSeal 46/47** (43 first, 0 silent, 1.26 att; 4W/0L vs. Ordinary, 3W/1L vs. Checker-only).
  - Qwen: *Ordinary refactoring* 40/47 (36 first, 6 silent, 1.28 att), *Specification before editing* 38/47 (36 first, 6 silent, 1.23 att), *Post-edit checking only* 44/47 (38 first, 3 silent, 1.43 att), **RefactorSeal 43/47** (40 first, 3 silent, 1.30 att; 7W/4L vs. Ordinary, 8W/3L vs. Spec-before-edit).
- **Independent patch review** (128 test-passing patches across 48 tasks in 20 repositories; 0 out-of-contract false witnesses across all cells):
  - DeepSeek (127 paired): Injected 28/32 -> 28/32 (2W/2L), Reference 3/48 -> 5/48 (2W/0L), Model 4/47 -> 4/47 (0W/0L).
  - Qwen (128 paired): Injected 25/32 -> 27/32 (4W/2L), Reference 2/48 -> 3/48 (1W/0L), Model 2/48 -> 4/48 (2W/0L).
