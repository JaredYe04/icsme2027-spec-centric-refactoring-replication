# RefactorSeal Replication Package (`icsme2027-replication-anon`)

This anonymous replication package (`icsme2027-replication-anon.zip`, unpacked directory `icsme2027-replication-anon/`) accompanies *RefactorSeal: Specification-Based Quality Assurance for LLM-Assisted Refactoring* (submitted to ICSME 2027). It archives the core implementation, task manifests, verified metrics, trial logs, and statistical outputs across all studies reported in the paper:

1. **Study 1 — Prevalence and zero-LLM checker validation**: `800` refactoring commits across `26` open-source repositories (`485` Python, `315` JavaScript/TypeScript), `78` audited Python tasks across `23` repositories (`47/78 = 60.3%` native test blind spots), and `128` cross-language paired edits (`32` each in Python, JavaScript/TypeScript, Java, and Go; `64` safe + `64` buggy; `<= 96` probes) evaluated deterministically with zero LLM calls (`100%` precision/recall, `0.0%` false-positive rate).
2. **Study 2A — Escaping-regression detection benchmark (`90` tasks, `148` escaping mutants, `318` equivalent refactorings)**: Compares black-box random/property-based differential sampling (`b3ExtraObs`, `blind_random_diff_inputs`, `0` LLM calls), deterministic zero-LLM execution-trace coverage-guided fuzzing (`covFuzzExtraObs`, `coverage_guided_diff_inputs`, `0` LLM calls), zero-leakage `LLM-TestGen` (`DeepSeek V4.1 Flash` and `Qwen 3.8 Flash Next`), and RefactorSeal's deterministic specification-guided input synthesis (`rsExtraObs`, `0` LLM calls; `82.43%` TPR, `0.00%` FPR, `100.00%` precision, `90.37%` F1, `9.82 s` mean synthesis) on valid non-equivalent AST mutants that escape each task's visible test suite $P_t(e)$ across `45` **Full-Suite** and `45` **Sparse-Smoke** (`2`--`7` checks, median `6`) Python repository tasks (`116` structural AST logic mutants across `branch_boundary`, `guard_negation`, `default_return_value`, and `consolidate_dispatch` fallback + `32` `unhashable_none_dispatch` entry type-guard mutants), alongside `318` verified equivalent refactorings across `76` unique LLM negative tasks (`177` AST micro-rewrites + `141` real Attempt-1 LLM passes) and `18` exploratory archived Attempt-1 LLM silent regressions across `8` unique tasks (`4/18 = 22.2%`, `4/8 = 50.0%` caught by `rsExtraObs`).
3. **Study 2B — In-repository Python end-to-end evaluation (`1,080` trials)**: Evaluates those same `90` Python decision-function tasks across `24` open-source repositories (`45` **Full-Suite**, `45` **Sparse-Smoke** [`2`--`7` checks, median `6`]; `32` dispatch consolidations, `28` conditional flattenings, `30` helper extractions) under six equal-budget ($B=4$, $T=0.0$, symmetric `(model, T, prompt)` and `_shared_a1` caching) conditions with `DeepSeek V4.1 Flash` (`79/90 = 87.78%`) and `Qwen 3.8 Flash Next` (`73/90 = 81.11%`; **`152/180 = 84.44%`** pooled, **`81/90 = 90.00%`** Full-Suite, **`44/64 = 68.75%`** dispatch consolidation), adjudicated against full native project `pytest` suites and strictly disjoint held-out oracles ($\mathrm{canonical}(X_f) \cap \mathrm{canonical}(O_{\mathrm{eval}}) = \varnothing$).
4. **Study 3 — Cross-language generalization (`960` deterministic 0-flip trials)**: Evaluates `120` real-source refactoring tasks from `59` repositories across Python (`30`), JavaScript/TypeScript (`30`), Java (`30`), and Go (`30`) across four equal-budget ($B=4$, $T=0.0$) conditions with both models (`960` trials, `2`--`5` nominal $P_t(e)$ checks at `mean 39.1%` / `median 38.2%` rule coverage, `<= 24` probes in $X_f$ / coverage-guided $X_f^{\mathrm{blind}}$, `88.75%` pooled true pass, `4.58%` pooled trial-level silent regression rate).

It also includes the anonymized RefactorSeal core modules (AST normalizer with Dispatch Rule Table formatting, signature-type-aware branch-guided input synthesizer, structural edit harness, rule-attributed checker feedback, and statistical verification) and an offline replay of the motivating Werkzeug example without model access. The package contains no API keys, personal paths, model-vendor endpoints, or institutional identifiers.

## Contents

| Path | What it provides |
|---|---|
| `aggregated-metrics.md` | Summary of all final verified Study 1, Study 2A, Study 2B, and Study 3 counts, per-model McNemar tests, and cluster-free $N=90$/$N=120$ Sign and Wilcoxon signed-rank tests with Holm--Bonferroni correction. |
| `tool/method/` | Anonymized RefactorSeal core modules (`spec_normalizer.py`, `spec_input_synthesizer.py`, `ast_edit_harness.py`, `rule_feedback.py`, and `polyglot_ast/` for Python, JS/TS, Java, and Go). |
| `tool/shared/` | Anonymized provider pool interface (`provider_pool.py`). |
| `tool/studies/` | Live benchmark builders, LLM runners, and harnesses: Study 1 JS/TS and checker-validation scripts (`prevalence/`, `summarize_prevalence.py`), Study 2 builders/oracles/runners (`inrepo/`), and Study 3 cross-language runner/harnesses (`crosslang/`, with `build_crosslang_real.py` synced to `max_keep=24` matching `run_crosslang_v2.py` and `crosslang-v3/manifest.json`). Note: raw external OSS repository tarballs are referenced by repository slug and commit SHA in `metrics/study2-v5/manifest.json` and `metrics/crosslang-v3/manifest.json` and excluded from this compact archive; raw commit-mining intermediate files (`metrics/repo-study/`) and raw 78-task blind-spot harvest scripts/caches are also excluded to keep the anonymized bundle focused while shipping precomputed summary statistics in `metrics/study1-prevalence-summary.json`. |
| `tool/analysis/` | **Offline verification & aggregation drivers** (`summarize_route_a.py`, `verify_zero_leakage.py`) runnable directly over `metrics/`, plus the Study 2A mutant/detection evaluators (`run_study2a_detection.py`, `offline_mutant_gate.py`). |
| `metrics/study1-prevalence-summary.json` | Commit-mining and test-blind-spot audit summary (`26` repos, `800` commits, `78` audited tasks). |
| `metrics/study1-checker-validation.json` | Zero-LLM deterministic validation outcomes across all `128` cross-language edit pairs. |
| `metrics/final-stats-route-a.json` | Unified verified summary across Study 1, Study 2A, Study 2B (`1,080` trials), and Study 3 (`960` deterministic trials) with exact per-model McNemar and cluster-free $N=90$/$N=120$ Sign/Wilcoxon Holm--Bonferroni `p`-values. |
| `metrics/study2a-detection/` | Escaping-mutant detection summary (`summary.json`) and full mutant/equivalent-pair roster (`mutants.json`). |
| `metrics/study2-v5/` | Complete Study 2 task manifest (`90` tasks with repo slugs and commit SHAs), deterministic zero-leakage preflight suites (`ordinaryObs`, `b3ExtraObs`, `rsExtraObs`, `evalObs`), funnel (`funnel.json`), offline mutant gate (`offline-mutant-gate.json`), summary (`summary.json`), and all `1,080` trial records plus `_shared_a1/` and `_prompt_cache/` caches (`trials-v5-det/`). |
| `metrics/crosslang-v3/` | Complete Study 3 cross-language task manifest (`120` tasks with repo slugs, commit SHAs, and self-contained sources), zero-leakage preflight report, summary (`summary.json`), and all `960` deterministic trial records plus `_shared_a1/` caches (`trials/`). |
| `case-replay/` | Offline Werkzeug case-study replay (`replay_case.py`, `snapshots.json`, `test/public.py`, `test/differential.py`). |
| `protocol/measurement-definitions.md` | Condition definitions, `_prompt_cache` & `_shared_a1` caching, zero-leakage oracle criteria, composite `silentRegression` definition, cluster-free task-level tests, and mapping to RQ1--RQ4. |
| `scripts/verify_final_metrics.mjs` | Offline Node.js script that verifies all headline counts, statistical bounds, trial completeness, and zero-leakage hygiene directly from `metrics/`. |
| `LICENSE.md` | Licensing and attribution information. |

## Verify Paper Counts, Zero-Leakage, & Statistics Offline

Run all offline verification commands from the unpacked `icsme2027-replication-anon/` root directory.

With Node.js 18+ installed:

```sh
node scripts/verify_final_metrics.mjs
```

To verify Python syntax, run the strictly **read-only** zero-leakage disjointness audit ($\mathrm{canonical}(P_t \cup X_f) \cap \mathrm{canonical}(O_{\mathrm{eval}}) = \varnothing$; `verify_zero_leakage.py` does not write any file unless `--out <path>` is passed), and recompute `metrics/final-stats-route-a.json` directly from all `1,080 + 960` shipped trial JSON files using Python 3.10+:

```sh
python -B -m compileall -q tool case-replay
python -B tool/analysis/verify_zero_leakage.py
python -B tool/analysis/summarize_route_a.py
```

## Replay the Werkzeug Example Offline

With Python 3 installed, run from the package root:

```sh
python -B case-replay/replay_case.py
```

The replay runs public tests, relocation checks, and boundary behavior checks against the original module and saved model edits without calling external models.

## Exact Prompt Templates (Upfront Specification & Retry Feedback)

Every end-to-end arm shares the same base refactoring prompt (`_build_edit_prompt` in `tool/studies/inrepo/run_study2_full.py` and `tool/studies/crosslang/run_crosslang_v2.py`). Conditions with `use_spec_upfront = True` (`spec-before-edit`, `refactorseal-no-rule-fb`, `refactorseal`) append the normalized Agile-SOFL `Behavioral Contract` section (with `Dispatch Rule Table` guidance when `refactor_kind` is `consolidate_dispatch` or `declarative_rule_table`); retries (`attempt >= 2`) prepend `Previous attempt feedback` and (in Study 2B, when source differs from original) the read-only original entry snippet.

### 1. Upfront Base & Specification Prompt (`use_spec_upfront = True`)

In Study 2B (`run_study2_full.py`):

```text
<task.instruction>

Target entry symbol: '<task.entry>' in '<task.source>'; target destination symbol: '<task.target>' in '<task.destination>'.

Edit only the listed source files. Keep all externally observable behavior, signatures, and exception semantics identical.

You MUST apply concrete structural code changes satisfying the refactoring instruction on your very first edit; returning unmodified source code will be rejected.

Respond with ONLY one JSON object of this exact form:
{"edits": [{"path": "<task.source>", "symbol": "<task.entry>", "action": "replace", "code": "complete def/method code"}]}
Allowed actions: "replace", "insert_after", "insert_before", "add_import", "create". ...

=== <editable_file_rel> ===
<focused source context or full file if <= 250 lines>

Behavioral Contract (<Dispatch Rule Table ... | implement the full structural refactoring ...>):
- 1. [<guard_1>] => <outcome_1>
- 2. [<guard_2>] => <outcome_2>
...
- Default => <default_outcome>
```

In Study 3 (`run_crosslang_v2.py`), the JSON schema is single-file `{"code": "<complete updated self-contained source file>"}`, followed by `=== Current source (<language>) ===` and the same `Behavioral Contract` section when `use_spec_upfront = True`.

### 2. Retry Prompt Feedback & Rollback Delta (`RefactorSeal`, `attempt >= 2`)

When an edit violates $M_t(e)$, $P_t(e)$, or $X_f$, `Previous attempt feedback (fix all remaining issues):` is inserted before the source files (alongside the read-only original `task.entry` snippet in Study 2B).

1. **Structural-first gate** (`evidence["structure"] == False`): reports structural/localization diagnostics only, suppressing behavioral mismatches until structure passes.
2. **CFG-aware rule-attributed repair** (`evidence["structure"] == True` and `answerCheck == "changed"`, up to `3` diverse mismatches via `format_rule_level_feedback`):

```text
Behavioral mismatch 1 (Violated Agile-SOFL Rule #<i> [<failure_mode_tag>]):
  Input: <input_json> | Expected: <expected_outcome> | Observed: <actual_outcome> | Delta: <delta_note>
  Violated Rule #<i> (<guard> -> <outcome>) | Precedence: <higher_priority_rules>
  Original branch: <original_source_line_slice>
...
Anti-overfitting directive: Patch ONLY your current structurally-valid refactored code (keeping any extracted helpers, cross-module delegation, or dispatch tables intact) to fix the general conditional/precedence logic for the violated rule(s) above; do NOT hardcode input values, add single-value special cases, or revert to unrefactored code.
```

3. **Three-part rollback delta** (when a retry breaks structure or fails to reduce $X_f$ mismatches via `format_rollback_delta_feedback`):

```text
[Kept Best State]
Rolled back to your best structurally valid refactoring (best mismatches: <k>). Keep its refactored structure intact.

[Why Last Attempt Was Rejected]
<Last edit broke structure (...) | Last edit did not reduce behavioral mismatches (...)>

[Remaining Behavioral Fixes Needed]
<rule-attributed or raw behavioral feedback on the kept candidate>
```
