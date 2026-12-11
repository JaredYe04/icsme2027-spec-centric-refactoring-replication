# Aggregated Metrics

All numbers below are synced with `metrics/final-stats-route-a.json` and can be verified offline from `metrics/` using `node scripts/verify_final_metrics.mjs` or recomputed directly from the shipped trial logs using `python -B tool/analysis/summarize_route_a.py`.

## Static Specification Recovery Latency

Source: `metrics/final-stats-route-a.json` (`timings`).

- **Study 2 (`90` Python OSS tasks)**: min `2.07 ms`, mean **`29.84 ms`**, max `255.92 ms`.
- **Study 3 (`120` cross-language tasks)**: min `4.48 ms`, mean **`559.11 ms`**, max `1,471.77 ms`.

## 1. Study 1 — Prevalence and Zero-LLM Checker Validation

Source: `metrics/study1-prevalence-summary.json`, `metrics/study1-checker-validation.json`, and `metrics/final-stats-route-a.json` (`study1`).

- **Open-source commit mining & blind-spot audit**:
  - Repositories analyzed: `26` open-source repositories (`18` Python, `8` JavaScript/TypeScript).
  - Refactoring commits inspected: `800` (`485` Python, `315` JavaScript/TypeScript).
  - Commits touching decision functions: `372/800` (`46.5%`) altering `677` functions (`139` helper extractions, `538` inline rewrites; `2` to `24` decisions, median `5`): Python `219/485` (`45.2%`, `421` functions across `18` repos), JS/TS `153/315` (`48.6%`, `256` functions across `8` repos).
  - Audited Python tasks with native project-test blind spots: `47/78` (`60.3%`) across `23` repositories (`29/52 = 55.8%` historical, `18/26 = 69.2%` repository-derived).
- **Standalone deterministic checker validation (`0` LLM calls, `<= 96` probes per pair)**:
  - `128` paired edits (`64` safe + `64` buggy; `32` pairs each in Python, JS/TS, Java, and Go): `TP=64`, `TN=64`, `FP=0`, `FN=0`, precision `1.0`, recall `1.0`, F1 `1.0`, false-positive rate `0.0%`.

## 2. Study 2A — Escaping-Regression Detection Benchmark (Zero-Leakage)

Source: `metrics/study2a-detection/summary.json`, `metrics/study2-v5/funnel.json`, and `metrics/final-stats-route-a.json` (`study2a`).

Evaluates `90` Python decision-function tasks across `24` repositories (`45` **Full-Suite** with native `pytest` suites, `45` **Sparse-Smoke** with `2`--`7` [median `6`] visible smoke checks; `32` `consolidate_dispatch`, `30` `extract_decision_helper`, `28` `flatten_nested_conditionals`). Across `1,136` generated AST mutants, `508` are valid and behaviorally non-equivalent (`360` caught by $P_t(e)$: `186` **Full-Suite**, `174` **Sparse-Smoke**; **`148` escape $P_t(e)$**: `91` **Full-Suite**, `57` **Sparse-Smoke**), alongside **`318` verified semantics-preserving refactorings** (`177` deterministic AST micro-rewrites + `141` real Attempt-1 LLM refactorings across `76` unique LLM negative tasks).

### Overall Detection Performance (`148` Escaping Mutants, `318` Verified Equivalent)

| Detector | TP | FN | FP | TN | TPR | FPR | Precision | F1 | LLM Calls | Mean Synth | Mean Suite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blind Diff-Check (`b3ExtraObs`) | 63 | 85 | **0** | **318** | 42.57% | **0.00%** | **100.00%** | 59.72% | 0 | 2,075.83 ms | 32.00 |
| Cov-Guided Fuzz (`covFuzzExtraObs`) | 87 | 61 | **0** | **318** | 58.78% | **0.00%** | **100.00%** | 74.04% | 0 | 3,161.80 ms | 32.00 |
| LLM-TestGen (`Qwen 3.8 Flash Next`) | 100 | 48 | 2 | 316 | 67.57% | 0.63% | 98.04% | 80.00% | 90 | 9,270.25 ms | 22.49 |
| LLM-TestGen (`DeepSeek V4.1 Flash`) | 107 | 41 | 2 | 316 | 72.30% | 0.63% | 98.17% | 83.27% | 90 | 11,161.93 ms | 24.41 |
| **RefactorSeal (`rsExtraObs`)** | **122** | **26** | **0** | **318** | **82.43%** | **0.00%** | **100.00%** | **90.37%** | **0** | 9,818.82 ms (9.82 s) | 32.00 |

- **False-positive breakdown (`318` verified equivalent across `76` unique LLM negative tasks)**: on the `177` deterministic AST-equivalent rewrites, all five detectors achieve `0/177` (`0.00%`) false positives; on the `141` real Attempt-1 LLM refactorings (`76` unique tasks), `b3ExtraObs` has `0/141` (`0.00%`), `covFuzzExtraObs` has `0/141` (`0.00%`), `LLM-TestGen (DeepSeek)` has `2/141` (`1.42%`), `LLM-TestGen (Qwen)` has `2/141` (`1.42%`), and **`rsExtraObs` achieves `0/141` (`0.00%`)** via signature-type-aware probe filtering.
- **Exact two-sided McNemar tests & matched odds ratios (`rsExtraObs` vs. baselines, Holm--Bonferroni 4-way adjusted)**:
  - vs. `b3ExtraObs`: `61` RefactorSeal-only kills vs. `2` baseline-only (`p < 1e-12`, `p_Holm < 1e-12`, matched `OR = 30.5`).
  - vs. `covFuzzExtraObs`: `40` vs. `5` (`p = 8e-8`, `p_Holm = 2.4e-7`, matched `OR = 8.0`).
  - vs. `LLM-TestGen (DeepSeek V4.1 Flash)`: `27` vs. `12` (`p = 0.023703`, `p_Holm = 0.023703`, matched `OR = 2.25`, `205,652` prompt + `73,288` completion tokens saved).
  - vs. `LLM-TestGen (Qwen 3.8 Flash Next)`: `31` vs. `9` (`p = 0.000680`, `p_Holm = 0.001359`, matched `OR = 3.44`, `159,708` prompt + `85,724` completion tokens saved).
- **Stratified Study 2A mutant breakdown (`116` structural AST logic vs. `32` `unhashable_none_dispatch` entry type-guard mutants)**:
  - Across the `116` structural AST logic mutants (excluding `unhashable_none_dispatch`): `RefactorSeal (rsExtraObs)` kills `103/116` (`88.79%`), vs. `LLM-TestGen (DeepSeek)` `99/116` (`85.34%`, `p = 0.5034`), `LLM-TestGen (Qwen)` `91/116` (`78.45%`, `p = 0.0290`), `Cov-Guided Fuzz (covFuzzExtraObs)` `87/116` (`75.00%`, `p = 0.0025`), and `Blind Diff-Check (b3ExtraObs)` `63/116` (`54.31%`, `p = 1.13e-10`).
  - Across the `32` `unhashable_none_dispatch` entry type-guard mutants: `rsExtraObs` kills `19/32` (`59.38%`) vs. `LLM-TestGen (Qwen)` `9/32` (`28.12%`, `p = 0.0129`), `LLM-TestGen (DeepSeek)` `8/32` (`25.00%`, `p = 0.0192`), `covFuzzExtraObs` `0/32` (`0.00%`, `p = 3.81e-6`), and `b3ExtraObs` `0/32` (`0.00%`).
- **Real Attempt-1 LLM silent regressions (`realAttempt1SilentRegressions`)**: across `18` archived Attempt-1 LLM silent regressions spanning **`8` unique tasks** (`uniqueTaskSummary`), `rsExtraObs` catches **`4/18`** instances (`22.2%`) and **`4/8` unique tasks (`50.0%`)**, matching `LLM-TestGen (DeepSeek)` (`4/18`, `4/8`), compared with `3/18` (`3/8`) for `LLM-TestGen (Qwen)`, `2/18` (`2/8`) for `b3ExtraObs`, and `1/18` (`1/8`) for `covFuzzExtraObs`.

### Detection Breakdown by Test Density, Category, and Mutant Family

| Slice | Escaping Mutants | `b3ExtraObs` TP (TPR) | `covFuzzExtraObs` TP (TPR) | `LLM-TestGen (DeepSeek)` TP (TPR) | `LLM-TestGen (Qwen)` TP (TPR) | **`rsExtraObs` TP (TPR)** |
|---|---:|---:|---:|---:|---:|---:|
| **Full-Suite** | 91 | 51 (56.04%) | 59 (64.84%) | 72 (79.12%) | 65 (71.43%) | **80 (87.91%)** |
| **Sparse-Smoke** | 57 | 12 (21.05%) | 28 (49.12%) | 35 (61.40%) | 35 (61.40%) | **42 (73.68%)** |
| `consolidate_dispatch` | 64 | 34 (53.12%) | 40 (62.50%) | 47 (73.44%) | 42 (65.62%) | **51 (79.69%)** |
| `extract_decision_helper` | 51 | 21 (41.18%) | 35 (68.63%) | 42 (82.35%) | 39 (76.47%) | **44 (86.27%)** |
| `flatten_nested_conditionals` | 33 | 8 (24.24%) | 12 (36.36%) | 18 (54.55%) | 19 (57.58%) | **27 (81.82%)** |
| Family: `dispatch_fallback` | 47 | 2 (4.26%) | 10 (21.28%) | 20 (42.55%) | 19 (40.43%) | **30 (63.83%)** |
| Family: `branch_boundary` | 42 | 25 (59.52%) | 33 (78.57%) | 36 (85.71%) | 32 (76.19%) | **40 (95.24%)** |
| Family: `guard_negation` | 23 | 15 (65.22%) | 15 (65.22%) | **21 (91.30%)** | 19 (82.61%) | 19 (82.61%) |
| Family: `default_return_value` | 36 | 21 (58.33%) | 29 (80.56%) | 30 (83.33%) | 30 (83.33%) | **33 (91.67%)** |

Offline 3-family mutant gate (`metrics/study2-v5/offline-mutant-gate.json`, `0` LLM calls): across `88` surviving mutants, `b3ExtraObs` kills `28/88` (`31.82%`) vs. `rsExtraObs` `67/88` (`76.14%`).

## 3. Study 2B — In-Repository Python End-to-End Evaluation (`1,080` Paired Trials)

Source: `metrics/final-stats-route-a.json` (`study2b`, `90` tasks across `24` repositories: `45` **Full-Suite**, `45` **Sparse-Smoke**; `6` equal-budget $B=4$ conditions $\times$ `2` models, symmetric `(model, T, prompt)` cache `_prompt_cache` + shared Attempt-1 cache `_shared_a1`, `use_spec_upfront = True` with Dispatch Rule Table formatting for `spec-before-edit`, `refactorseal-no-rule-fb`, and `refactorseal`). `Mean Calls` includes `meanTestGenCalls = 1.0` for `testgen-loop` (`2.944` on DeepSeek, `3.044` on Qwen, `2.994` pooled).

| Model | Condition | True Pass / 90 | 1st Try | Struct Pass | Eval Agrees | Beh \| Struct | Silent ($\downarrow$) | SR Breakdown (`evalMM / crash / devOnly`) | Ovf ($X_f$) | Mean Calls | Total Time |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| DeepSeek V4.1 Flash | Ordinary | 73 (81.11%) | **55** | 84 | 79 | 86.90% | 7 (7.78%) | `7 / 0 / 0` | 0 | 1.867 | 29.37s |
| DeepSeek V4.1 Flash | TestGen-Loop | 76 (84.44%) | **55** | 83 | **83** | **91.57%** | 6 (6.67%) | `6 / 0 / 0` | 0 | 2.944 | 41.01s |
| DeepSeek V4.1 Flash | Spec-before-Edit | 76 (84.44%) | 54 | 86 | 80 | 88.37% | 6 (6.67%) | `5 / 0 / 1` | 0 | 1.867 | **22.45s** |
| DeepSeek V4.1 Flash | Diff-Check-Only | 78 (86.67%) | **55** | 86 | **83** | 90.70% | **5 (5.56%)** | `5 / 0 / 0` | **4** | **1.833** | 29.91s |
| DeepSeek V4.1 Flash | No-Rule-FB | 78 (86.67%) | 54 | 86 | 81 | 90.70% | 6 (6.67%) | `5 / 0 / 1` | 5 | 1.922 | 36.15s |
| DeepSeek V4.1 Flash | **RefactorSeal** | **79 (87.78%)** | 54 | **87** | 82 | 90.80% | 6 (6.67%) | `5 / 0 / 1` | 5 | **1.833** | 39.75s |
| Qwen 3.8 Flash Next | Ordinary | 67 (74.44%) | 48 | 82 | 74 | 81.71% | 9 (10.00%) | `5 / 1 / 3` | 0 | 2.067 | 15.28s |
| Qwen 3.8 Flash Next | TestGen-Loop | 68 (75.56%) | 48 | 85 | 73 | 80.00% | 9 (10.00%) | `5 / 1 / 3` | 0 | 3.044 | 23.80s |
| Qwen 3.8 Flash Next | Spec-before-Edit | 70 (77.78%) | **50** | 83 | 74 | **84.34%** | **8 (8.89%)** | `6 / 1 / 1` | 0 | **1.967** | **14.86s** |
| Qwen 3.8 Flash Next | Diff-Check-Only | 69 (76.67%) | 48 | 86 | 74 | 80.23% | **8 (8.89%)** | `5 / 0 / 3` | **6** | 2.189 | 21.35s |
| Qwen 3.8 Flash Next | No-Rule-FB | 70 (77.78%) | **50** | 85 | 75 | 82.35% | **8 (8.89%)** | `5 / 1 / 2` | 7 | 2.078 | 28.15s |
| Qwen 3.8 Flash Next | **RefactorSeal** | **73 (81.11%)** | **50** | **87** | **78** | 83.91% | **8 (8.89%)** | `5 / 1 / 2` | 7 | 2.011 | 32.99s |

### Pooled Study 2B Summary (`n = 180` Paired Trials per Condition)

| Condition | True Pass / 180 | 1st Try | Struct Pass | Eval Agrees | Beh \| Struct | Silent ($\downarrow$) | SR Breakdown (`evalMM / crash / devOnly`) | Ovf ($X_f$) | Mean Calls | Total Time |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Ordinary | 140 (77.78%) | 103 | 166 | 153 | 84.34% | 16 (8.89%) | `12 / 1 / 3` | 0 | 1.967 | 22.33s |
| TestGen-Loop | 144 (80.00%) | 103 | 168 | 156 | 85.71% | 15 (8.33%) | `11 / 1 / 3` | 0 | 2.994 | 32.41s |
| Spec-before-Edit | 146 (81.11%) | **104** | 169 | 154 | 86.39% | 14 (7.78%) | `11 / 1 / 2` | 0 | **1.917** | **18.66s** |
| Diff-Check-Only | 147 (81.67%) | 103 | 172 | 157 | 85.47% | **13 (7.22%)** | `10 / 0 / 3` | **10** | 2.011 | 25.63s |
| No-Rule-FB | 148 (82.22%) | **104** | 171 | 156 | 86.55% | 14 (7.78%) | `10 / 1 / 3` | 12 | 2.000 | 32.15s |
| **RefactorSeal** | **152 (84.44%)** | **104** | **174** | **160** | **87.36%** | 14 (7.78%) | `10 / 1 / 3` | 12 | 1.922 | 36.37s |

### Study 2B Stratification by Test Density and Refactoring Category

| Slice | Ordinary | TestGen-Loop | Spec-before-Edit | Diff-Check-Only | No-Rule-FB | **RefactorSeal** |
|---|---:|---:|---:|---:|---:|---:|
| DS **Full-Suite** (`n = 45`) | 37 (82.22%, SR 3) | 37 (82.22%, SR 3) | 41 (91.11%, SR 3) | 40 (88.89%, SR 2) | **42 (93.33%, SR 2)** | **42 (93.33%, SR 3)** |
| DS **Sparse-Smoke** (`n = 45`) | 36 (80.00%, SR 4) | **39 (86.67%, SR 3)** | 35 (77.78%, SR 3) | 38 (84.44%, SR 3) | 36 (80.00%, SR 4) | 37 (82.22%, SR 3) |
| QW **Full-Suite** (`n = 45`) | 31 (68.89%, SR 5) | 34 (75.56%, SR 4) | 36 (80.00%, SR 4) | 32 (71.11%, SR 4) | 37 (82.22%, SR 3) | **39 (86.67%, SR 3)** |
| QW **Sparse-Smoke** (`n = 45`) | 36 (80.00%, SR 4) | 34 (75.56%, SR 5) | 34 (75.56%, SR 4) | **37 (82.22%, SR 4)** | 33 (73.33%, SR 5) | 34 (75.56%, SR 5) |
| Pooled **Full-Suite** (`n = 90`) | 68 (75.56%, SR 8) | 71 (78.89%, SR 7) | 77 (85.56%, SR 7) | 72 (80.00%, SR 6) | 79 (87.78%, SR 5) | **81 (90.00%, SR 6)** |
| Pooled **Sparse-Smoke** (`n = 90`) | 72 (80.00%, SR 8) | 73 (81.11%, SR 8) | 69 (76.67%, SR 7) | **75 (83.33%, SR 7)** | 69 (76.67%, SR 9) | 71 (78.89%, SR 8) |
| Pooled `consolidate_dispatch` (`n = 64`) | 34 (53.12%, SR 11) | 38 (59.38%, SR 10) | 40 (62.50%, SR 11) | 39 (60.94%, SR 9) | 40 (62.50%, SR 11) | **44 (68.75%, SR 11)** |
| Pooled `flatten_nested_conditionals` (`n = 56`) | 49 (87.50%, SR 2) | **53 (94.64%, SR 1)** | 50 (89.29%, SR 2) | 50 (89.29%, SR 2) | 50 (89.29%, SR 2) | 51 (91.07%, SR 2) |
| Pooled `extract_decision_helper` (`n = 60`) | 57 (95.00%, SR 3) | 53 (88.33%, SR 4) | 56 (93.33%, SR 1) | **58 (96.67%, SR 2)** | **58 (96.67%, SR 1)** | 57 (95.00%, SR 1) |

- **Study 2B McNemar & cluster-free `taskLevelTests` (`N = 90`, `RefactorSeal` vs. baselines)**:
  - Pooled McNemar (`n = 180`): vs. `ordinary` `truePass` `24` vs. `12` (`p = 0.065245`, `p_Holm = 0.3262`); vs. `spec-before-edit` `7` vs. `1` (`p = 0.070313`, `p_Holm = 0.3262`); vs. `testgen-loop` `20` vs. `12` (`p = 0.2153`); vs. `refactorseal-no-rule-fb` `6` vs. `2` (`p = 0.2891`); vs. `diff-check-only` `19` vs. `14` (`p = 0.4869`).
  - Cluster-free `taskLevelTests` (`N = 90` independent tasks): vs. `ordinary` `truePass` `18` vs. `10` (`signPValue = 0.184933`, `signPValueHolm = 0.739733`, `wilcoxonPValue = 0.055637`, `wilcoxonPValueHolm = 0.278183`); vs. `spec-before-edit` `6` vs. `1` (`signPValue = 0.125`, `wilcoxonPValue = 0.070760`, `wilcoxonPValueHolm = 0.283039`).
- **Representative Study 2B live paired cases**:
  - `metrics/study2-v5/trials-v5-det/qwen-3.8-flash-next/r0/s2-pygments-brainfucklexer-analyse-text-a3c5d6/`: `refactorseal.json` passes (`truePass: true`, `silentRegression: false`, `attemptsUsed: 2`), whereas `ordinary.json`, `testgen-loop.json`, `spec-before-edit.json`, `diff-check-only.json`, and `refactorseal-no-rule-fb.json` all fail (`truePass: false`, `attemptsUsed: 4`).
  - `metrics/study2-v5/trials-v5-det/{deepseek-v4.1-flash,qwen-3.8-flash-next}/r0/rb10a-attrs-determine-attrs-eq-order/`: `refactorseal.json` passes on both models (`truePass: true` in `3` attempts on DeepSeek and `4` attempts on Qwen), whereas `ordinary.json`, `spec-before-edit.json`, `diff-check-only.json`, and `refactorseal-no-rule-fb.json` (`silentRegression: true` on DeepSeek) all fail on both models (`testgen-loop.json` passes on DeepSeek and fails on Qwen).

## 4. Study 3 — Cross-Language Generalization (`960` Deterministic 0-Flip Trials)

Source: `metrics/final-stats-route-a.json` (`study3`) and `metrics/crosslang-v3/summary.json` (`120` tasks from `59` repos: `30` Python, `30` JS/TS, `30` Java, `30` Go; `4` equal-budget $B=4$ conditions $\times$ `2` models, shared Attempt-1 cache `_shared_a1`).

| Model | Condition | True Pass / 120 | 1st Try | Py | JS/TS | Java | Go | Silent ($\downarrow$) | Ovf ($X_f$) | Mean Att | Mean Calls | Total Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | Ordinary | 100 (83.33%) | 60 | 26 | 22 | 25 | 27 | 11 (9.17%) | 0 | 1.725 | 1.733 | 23.39s |
| DeepSeek V4.1 Flash | Spec-before-Edit | 106 (88.33%) | **68** | **28** | 20 | **30** | **28** | **4 (3.33%)** | 0 | **1.692** | **1.692** | 25.75s |
| DeepSeek V4.1 Flash | Diff-Check-Only | 106 (88.33%) | 60 | 26 | 24 | 28 | **28** | 9 (7.50%) | 7 | 1.750 | 1.775 | 24.75s |
| DeepSeek V4.1 Flash | **RefactorSeal** | **109 (90.83%)** | **68** | 27 | **25** | 29 | **28** | 5 (4.17%) | **3** | 1.725 | 1.733 | **23.01s** |
| Qwen 3.8 Flash Next | Ordinary | 94 (78.33%) | 57 | 24 | 20 | 25 | 25 | 14 (11.67%) | 0 | 1.833 | 1.842 | 13.97s |
| Qwen 3.8 Flash Next | Spec-before-Edit | 101 (84.17%) | **64** | 25 | **21** | 28 | 27 | 9 (7.50%) | 0 | **1.658** | **1.667** | **13.57s** |
| Qwen 3.8 Flash Next | Diff-Check-Only | 98 (81.67%) | 57 | 22 | **21** | 27 | **28** | 12 (10.00%) | 10 | 1.917 | 1.925 | 15.32s |
| Qwen 3.8 Flash Next | **RefactorSeal** | **104 (86.67%)** | **64** | **27** | **21** | **29** | 27 | **6 (5.00%)** | **4** | 1.767 | 1.767 | 15.17s |

### Pooled Study 3 Summary (`n = 240` Paired Trials per Condition)

| Condition | True Pass / 240 | 1st Try | Py | JS/TS | Java | Go | Struct Pass | Eval Agrees | Silent ($\downarrow$) | Ovf ($X_f$) | Mean Att | Mean Calls | Total Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 194 (80.83%) | 117 | 50 | 42 | 50 | 52 | 227 | 205 | 25 (10.42%) | 0 | 1.779 | 1.788 | **18.68s** |
| Diff-Check-Only | 204 (85.00%) | 117 | 48 | 45 | 55 | **56** | 229 | 214 | 21 (8.75%) | 17 | 1.833 | 1.850 | 20.04s |
| Spec-before-Edit | 207 (86.25%) | **132** | 53 | 41 | **58** | 55 | 226 | 220 | 13 (5.42%) | 0 | **1.675** | **1.679** | 19.66s |
| **RefactorSeal** | **213 (88.75%)** | **132** | **54** | **46** | **58** | 55 | **230** | **222** | **11 (4.58%)** | **7** | 1.746 | 1.750 | 19.09s |

- **Per-model McNemar (`RefactorSeal` vs. `Ordinary`)**:
  - DeepSeek V4.1 Flash: `+7.50 pp` true-pass gain (`100` to `109`; `13` vs. `4`, raw `p = 0.04904`, `p_Holm = 0.1471`), silent regressions reduced `11` to `5` (`7` vs. `1`, raw `p = 0.07031`, `p_Holm = 0.2109`).
  - Qwen 3.8 Flash Next: `+8.33 pp` true-pass gain (`94` to `104`; `15` vs. `5`, raw `p = 0.04139`, `p_Holm = 0.1242`), silent regressions reduced `14` to `6` (`11` vs. `3`, raw `p = 0.05737`, `p_Holm = 0.1721`).
- **Pooled McNemar (`n = 240`) & cluster-free `taskLevelTests` (`N = 120` independent tasks)**:
  - Pooled McNemar `rs_vs_ordinary`: `+7.92 pp` true-pass gain (`194` to `213`; `28` vs. `9`, raw `p = 0.002563`, **`p_Holm = 0.007690`**); **`-56.0%` silent-regression reduction** (`25` to `11`; `18` vs. `4`, raw `p = 0.004344`, **`p_Holm = 0.013031`**).
  - Cluster-free `taskLevelTests` `rs_vs_ordinary` (`N = 120`): `truePass` `24` vs. `6` improved tasks (`signPValue = 0.001431`, **`signPValueHolm = 0.004293`**, `wilcoxonPValue = 0.002621`, **`wilcoxonPValueHolm = 0.007864`**); `silentRegressionReduction` `18` vs. `4` improved tasks (`signPValue = 0.004344`, **`signPValueHolm = 0.013031`**, `wilcoxonPValue = 0.003014`, **`wilcoxonPValueHolm = 0.009043`**).
  - Pooled `rs_vs_diff-check-only`: cuts `overfitToXf` by `58.8%` (`17` to `7`); `silentRegressionReduction` `15` vs. `5` McNemar (`p = 0.04139`, `p_Holm = 0.08278`), task-level Wilcoxon `p = 0.03490` (`p_Holm = 0.06979`).
  - Pooled `rs_vs_spec-before-edit`: `truePass` `213` vs. `207` (`10` vs. `4`, McNemar `p = 0.1796`, `p_Holm = 0.2721`); `silentRegressionReduction` `11` vs. `13` (`5` vs. `3`, `p = 0.7266`).
- **Representative Study 3 paired case (`qwen-3.8-flash-next/java_15_FasterXML__jackson-databind___parseOctet`)**: in `metrics/crosslang-v3/trials/qwen-3.8-flash-next/java_15_FasterXML__jackson-databind___parseOctet/`, `spec-before-edit.json` passes Attempt 1 checks with a held-out silent regression (`truePass: false`, `silentRegression: true`), whereas `refactorseal.json` flags $X_f$ at Attempt 1 (`answerCheck: "changed"`, `mismatches: 1`), recovers from a structural/compile failure at Attempt 2, and passes all checks at Attempt 3 (`truePass: true`, `silentRegression: false`).
