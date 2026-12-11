"""Unified Route-A statistical summary across Study 1, Study 2A, Study 2B, and Study 3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "metrics"

STUDY2B_ARMS: tuple[str, ...] = (
    "ordinary",
    "testgen-loop",
    "spec-before-edit",
    "diff-check-only",
    "refactorseal-no-rule-fb",
    "refactorseal",
)
STUDY3_ARMS: tuple[str, ...] = (
    "ordinary",
    "spec-before-edit",
    "diff-check-only",
    "refactorseal",
)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_tail), 8)


def _apply_holm_bonferroni(
    mcnemar_dict: dict[str, dict[str, Any]],
    metric_key: str,
    p_field: str = "pValue",
    holm_field: str = "pValueHolm",
) -> None:
    """Attach Holm-Bonferroni adjusted p-values in place for one metric across baselines."""
    items = [(k, block[metric_key]) for k, block in mcnemar_dict.items() if metric_key in block and p_field in block[metric_key]]
    m = len(items)
    if m == 0:
        return
    ordered = sorted(items, key=lambda kv: float(kv[1][p_field]))
    running_max = 0.0
    for rank, (_, cell) in enumerate(ordered):
        adj = min(1.0, float(cell[p_field]) * (m - rank))
        running_max = max(running_max, adj)
        cell[holm_field] = round(running_max, 8)


def _wilcoxon_two_sided_p(diffs: list[int]) -> float:
    """Deterministic tie- and continuity-corrected two-sided Wilcoxon signed-rank p-value."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    w_pos = 0.0
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][0] == indexed[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        t_len = j - i
        tie_term += t_len * (t_len * t_len - 1)
        for k in range(i, j):
            if indexed[k][1] > 0:
                w_pos += avg_rank
        i = j
    w_neg = n * (n + 1) / 2.0 - w_pos
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - tie_term / 2.0) / 24.0
    if var <= 0.0:
        return 1.0
    z = (abs(min(w_pos, w_neg) - mu) - 0.5) / math.sqrt(var)
    return round(min(1.0, max(0.0, math.erfc(max(0.0, z) / math.sqrt(2.0)))), 8)


def _paired_task_level(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    outcome_fn,
) -> dict[str, Any]:
    """Cluster-free task-level test summing outcomes across models per independent task."""
    sum_a: dict[str, int] = {}
    sum_b: dict[str, int] = {}
    for r in rows_a:
        tid = str(r["task"])
        sum_a[tid] = sum_a.get(tid, 0) + int(bool(outcome_fn(r)))
    for r in rows_b:
        tid = str(r["task"])
        sum_b[tid] = sum_b.get(tid, 0) + int(bool(outcome_fn(r)))
    shared = sorted(set(sum_a) & set(sum_b))
    diffs = [sum_a[tid] - sum_b[tid] for tid in shared]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    tied = len(shared) - pos - neg
    return {
        "tasksN": len(shared),
        "rsBetterTasks": pos,
        "otherBetterTasks": neg,
        "tiedTasks": tied,
        "discordantTasks": pos + neg,
        "signPValue": exact_mcnemar_p(pos, neg),
        "wilcoxonPValue": _wilcoxon_two_sided_p(diffs),
    }


def _paired_mcnemar(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    key_fn,
    outcome_fn,
) -> dict[str, Any]:
    map_a = {key_fn(r): bool(outcome_fn(r)) for r in rows_a}
    map_b = {key_fn(r): bool(outcome_fn(r)) for r in rows_b}
    shared = sorted(set(map_a) & set(map_b))
    a_only = sum(1 for k in shared if map_a[k] and not map_b[k])
    b_only = sum(1 for k in shared if map_b[k] and not map_a[k])
    both = sum(1 for k in shared if map_a[k] and map_b[k])
    neither = sum(1 for k in shared if not map_a[k] and not map_b[k])
    return {
        "pairedN": len(shared),
        "rsOnly": a_only,
        "otherOnly": b_only,
        "both": both,
        "neither": neither,
        "discordant": a_only + b_only,
        "pValue": exact_mcnemar_p(a_only, b_only),
    }


def _agg_study2b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    tp = sum(1 for r in rows if r.get("truePass"))
    st_ok = sum(1 for r in rows if r["final"].get("structure"))
    dev_ok = sum(1 for r in rows if r["final"].get("devPytestOk"))
    ev_ok = sum(1 for r in rows if r["final"].get("evalAgrees"))
    beh_st = sum(
        1
        for r in rows
        if r["final"].get("structure") and r["final"].get("devPytestOk") and r["final"].get("evalAgrees")
    )
    sr = sum(1 for r in rows if r.get("silentRegression"))
    sr_eval_mm = sum(
        1
        for r in rows
        if r.get("silentRegression")
        and r["final"].get("evalSilentRegression")
        and int(r["final"].get("evalMismatches", 0)) > 0
    )
    sr_eval_unavail = sum(
        1
        for r in rows
        if r.get("silentRegression")
        and r["final"].get("evalSilentRegression")
        and int(r["final"].get("evalMismatches", 0)) == 0
    )
    sr_dev_only = sum(
        1
        for r in rows
        if r.get("silentRegression")
        and not r["final"].get("evalSilentRegression")
        and r["final"].get("devPytestSilentRegression")
    )
    ovf = sum(1 for r in rows if r.get("overfitToXf"))
    inv = sum(int(r.get("invalidEdits", 0)) for r in rows)
    fmt = sum(int(r.get("formatRepairs", 0)) for r in rows)
    edit_calls = sum(int(r.get("attemptsUsed", 0)) + int(r.get("formatRepairs", 0)) for r in rows)
    testgen_calls = sum(
        1 for r in rows if r.get("arm") == "testgen-loop" or isinstance(r.get("b2Stats"), dict)
    )
    calls = edit_calls + testgen_calls
    errs = sum(1 for r in rows if r.get("error") or r["final"].get("answerCheck") == "error")
    return {
        "n": n,
        "truePass": tp,
        "passRatePct": round(100.0 * tp / n, 2),
        "firstTryPass": sum(1 for r in rows if r.get("firstTryPass")),
        "structPass": st_ok,
        "structFail": n - st_ok,
        "devPytestOk": dev_ok,
        "evalAgrees": ev_ok,
        "evalFail": n - ev_ok,
        "behGivenStruct": beh_st,
        "behGivenStructPct": round(100.0 * beh_st / st_ok, 2) if st_ok else 0.0,
        "silentRegressions": sr,
        "silentRatePct": round(100.0 * sr / n, 2),
        "srBreakdown": {
            "evalMismatch": sr_eval_mm,
            "evalUnavailableOrCrash": sr_eval_unavail,
            "devPytestOnly": sr_dev_only,
        },
        "overfitToXf": ovf,
        "invalidEdits": inv,
        "formatRepairs": fmt,
        "meanEditCalls": round(edit_calls / n, 3),
        "meanTestGenCalls": round(testgen_calls / n, 3),
        "meanCalls": round(calls / n, 3),
        "meanTotalS": round(sum(float(r["timing"]["totalS"]) for r in rows) / n, 2),
        "errors": errs,
    }


def _agg_study3(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    tp = sum(1 for r in rows if r.get("truePass"))
    ftp = sum(1 for r in rows if r.get("firstTryPass"))
    sr = sum(1 for r in rows if r.get("silentRegression"))
    ovf = sum(1 for r in rows if r.get("overfitToXf"))
    st_ok = sum(1 for r in rows if r["final"].get("structure"))
    ev_ok = sum(1 for r in rows if r["final"].get("evalAgrees"))
    calls = sum(int(r.get("attemptsUsed", 0)) + int(r.get("formatRepairs", 0)) for r in rows)
    return {
        "n": n,
        "truePass": tp,
        "passRatePct": round(100.0 * tp / n, 2),
        "firstTryPass": ftp,
        "structPass": st_ok,
        "structFail": n - st_ok,
        "evalAgrees": ev_ok,
        "silentRegressions": sr,
        "silentRatePct": round(100.0 * sr / n, 2),
        "overfitToXf": ovf,
        "invalidEdits": sum(int(r.get("invalidEdits", 0)) for r in rows),
        "formatRepairs": sum(int(r.get("formatRepairs", 0)) for r in rows),
        "meanAttempts": round(sum(int(r.get("attemptsUsed", 0)) for r in rows) / n, 3),
        "meanCalls": round(calls / n, 3),
        "meanTotalS": round(sum(float(r["timing"]["totalS"]) for r in rows) / n, 2),
    }


def _load_study2b(trials_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for p in sorted(trials_dir.rglob("*.json")):
        if "_shared_a1" in p.parts:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "arm" in d and "model" in d and "task" in d:
            rows.append(d)

    models_out: dict[str, Any] = {}
    for model_id in ("deepseek-v4.1-flash", "qwen-3.8-flash-next"):
        sub_m = [r for r in rows if r["model"] == model_id]
        if not sub_m:
            continue
        disp = sub_m[0].get("displayModel", model_id)
        by_arm = {arm: [r for r in sub_m if r["arm"] == arm] for arm in STUDY2B_ARMS}
        overall = {arm: _agg_study2b(by_arm[arm]) for arm in STUDY2B_ARMS if by_arm[arm]}
        mcnemar = {}
        rs_rows = by_arm.get("refactorseal", [])
        for base in ("ordinary", "diff-check-only", "testgen-loop", "spec-before-edit", "refactorseal-no-rule-fb"):
            if rs_rows and by_arm.get(base):
                mcnemar[f"rs_vs_{base}"] = {
                    "truePass": _paired_mcnemar(rs_rows, by_arm[base], lambda r: r["task"], lambda r: r["truePass"]),
                    "behClean": _paired_mcnemar(
                        rs_rows,
                        by_arm[base],
                        lambda r: r["task"],
                        lambda r: r["final"].get("devPytestOk") and r["final"].get("evalAgrees"),
                    ),
                    "silentRegressionReduction": _paired_mcnemar(
                        rs_rows,
                        by_arm[base],
                        lambda r: r["task"],
                        lambda r: not r.get("silentRegression"),
                    ),
                }
        _apply_holm_bonferroni(mcnemar, "truePass")
        _apply_holm_bonferroni(mcnemar, "silentRegressionReduction")
        by_cohort = {}
        for reg in ("full", "smoke"):
            by_cohort[reg] = {
                arm: _agg_study2b([r for r in by_arm[arm] if r.get("testRegime") == reg])
                for arm in STUDY2B_ARMS
                if any(r.get("testRegime") == reg for r in by_arm[arm])
            }
        by_cat = {}
        for cat in ("consolidate_dispatch", "flatten_nested_conditionals", "extract_decision_helper"):
            by_cat[cat] = {
                arm: _agg_study2b([r for r in by_arm[arm] if r.get("category") == cat])
                for arm in STUDY2B_ARMS
                if any(r.get("category") == cat for r in by_arm[arm])
            }
        models_out[disp] = {
            "modelId": model_id,
            "overall": overall,
            "mcnemar": mcnemar,
            "byCohort": by_cohort,
            "byCategory": by_cat,
        }
    pooled_by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in STUDY2B_ARMS}
    pooled_mcnemar = {}
    pooled_task_tests = {}
    pooled_rs = pooled_by_arm.get("refactorseal", [])
    for base in ("ordinary", "diff-check-only", "testgen-loop", "spec-before-edit", "refactorseal-no-rule-fb"):
        if pooled_rs and pooled_by_arm.get(base):
            pooled_mcnemar[f"rs_vs_{base}"] = {
                "truePass": _paired_mcnemar(pooled_rs, pooled_by_arm[base], lambda r: (r["model"], r["task"]), lambda r: r["truePass"]),
                "silentRegressionReduction": _paired_mcnemar(pooled_rs, pooled_by_arm[base], lambda r: (r["model"], r["task"]), lambda r: not r.get("silentRegression")),
            }
            pooled_task_tests[f"rs_vs_{base}"] = {
                "truePass": _paired_task_level(pooled_rs, pooled_by_arm[base], lambda r: r["truePass"]),
                "silentRegressionReduction": _paired_task_level(pooled_rs, pooled_by_arm[base], lambda r: not r.get("silentRegression")),
            }
    _apply_holm_bonferroni(pooled_mcnemar, "truePass")
    _apply_holm_bonferroni(pooled_mcnemar, "silentRegressionReduction")
    for m_k in ("truePass", "silentRegressionReduction"):
        _apply_holm_bonferroni(pooled_task_tests, m_k, "signPValue", "signPValueHolm")
        _apply_holm_bonferroni(pooled_task_tests, m_k, "wilcoxonPValue", "wilcoxonPValueHolm")
    pooled_by_cohort = {
        reg: {arm: _agg_study2b([r for r in pooled_by_arm[arm] if r.get("testRegime") == reg]) for arm in STUDY2B_ARMS if pooled_by_arm[arm]}
        for reg in ("full", "smoke")
    }
    pooled_by_cat = {
        cat: {arm: _agg_study2b([r for r in pooled_by_arm[arm] if r.get("category") == cat]) for arm in STUDY2B_ARMS if pooled_by_arm[arm]}
        for cat in ("consolidate_dispatch", "flatten_nested_conditionals", "extract_decision_helper")
    }
    return {
        "trialsDir": str(trials_dir.relative_to(REPO_ROOT)),
        "totalTrialFiles": len(rows),
        "models": models_out,
        "pooled": {
            "overall": {arm: _agg_study2b(pooled_by_arm[arm]) for arm in STUDY2B_ARMS if pooled_by_arm[arm]},
            "byCohort": pooled_by_cohort,
            "byCategory": pooled_by_cat,
            "mcnemar": pooled_mcnemar,
            "taskLevelTests": pooled_task_tests,
        },
    }


def _load_study3(trials_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for p in sorted(trials_dir.rglob("*.json")):
        if "_shared_a1" in p.parts:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "arm" in d and "model" in d and "task" in d:
            rows.append(d)

    models_out: dict[str, Any] = {}
    for model_id in ("deepseek-v4.1-flash", "qwen-3.8-flash-next"):
        sub_m = [r for r in rows if r["model"] == model_id]
        if not sub_m:
            continue
        disp = sub_m[0].get("displayModel", model_id)
        by_arm = {arm: [r for r in sub_m if r["arm"] == arm] for arm in STUDY3_ARMS}
        overall = {arm: _agg_study3(by_arm[arm]) for arm in STUDY3_ARMS if by_arm[arm]}
        mcnemar = {}
        rs_rows = by_arm.get("refactorseal", [])
        for base in ("ordinary", "diff-check-only", "spec-before-edit"):
            if rs_rows and by_arm.get(base):
                mcnemar[f"rs_vs_{base}"] = {
                    "truePass": _paired_mcnemar(rs_rows, by_arm[base], lambda r: r["task"], lambda r: r["truePass"]),
                    "silentRegressionReduction": _paired_mcnemar(
                        rs_rows,
                        by_arm[base],
                        lambda r: r["task"],
                        lambda r: not r.get("silentRegression"),
                    ),
                }
        _apply_holm_bonferroni(mcnemar, "truePass")
        _apply_holm_bonferroni(mcnemar, "silentRegressionReduction")
        by_group = {}
        for grp in ("python", "jsts", "java", "go"):
            by_group[grp] = {
                arm: _agg_study3([r for r in by_arm[arm] if r.get("group") == grp])
                for arm in STUDY3_ARMS
                if any(r.get("group") == grp for r in by_arm[arm])
            }
        by_kind = {}
        for kind in ("guard_clauses", "extract_helper", "consolidate_dispatch"):
            by_kind[kind] = {
                arm: _agg_study3([r for r in by_arm[arm] if r.get("refactorKind") == kind])
                for arm in STUDY3_ARMS
                if any(r.get("refactorKind") == kind for r in by_arm[arm])
            }
        models_out[disp] = {
            "modelId": model_id,
            "overall": overall,
            "mcnemar": mcnemar,
            "byGroup": by_group,
            "byKind": by_kind,
        }
    pooled_by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in STUDY3_ARMS}
    pooled_mcnemar = {}
    pooled_task_tests = {}
    pooled_rs = pooled_by_arm.get("refactorseal", [])
    for base in ("ordinary", "diff-check-only", "spec-before-edit"):
        if pooled_rs and pooled_by_arm.get(base):
            pooled_mcnemar[f"rs_vs_{base}"] = {
                "truePass": _paired_mcnemar(pooled_rs, pooled_by_arm[base], lambda r: (r["model"], r["task"]), lambda r: r["truePass"]),
                "silentRegressionReduction": _paired_mcnemar(pooled_rs, pooled_by_arm[base], lambda r: (r["model"], r["task"]), lambda r: not r.get("silentRegression")),
            }
            pooled_task_tests[f"rs_vs_{base}"] = {
                "truePass": _paired_task_level(pooled_rs, pooled_by_arm[base], lambda r: r["truePass"]),
                "silentRegressionReduction": _paired_task_level(pooled_rs, pooled_by_arm[base], lambda r: not r.get("silentRegression")),
            }
    _apply_holm_bonferroni(pooled_mcnemar, "truePass")
    _apply_holm_bonferroni(pooled_mcnemar, "silentRegressionReduction")
    for m_k in ("truePass", "silentRegressionReduction"):
        _apply_holm_bonferroni(pooled_task_tests, m_k, "signPValue", "signPValueHolm")
        _apply_holm_bonferroni(pooled_task_tests, m_k, "wilcoxonPValue", "wilcoxonPValueHolm")
    pooled_by_group = {
        grp: {arm: _agg_study3([r for r in pooled_by_arm[arm] if r.get("group") == grp]) for arm in STUDY3_ARMS if pooled_by_arm[arm]}
        for grp in ("python", "jsts", "java", "go")
    }
    pooled_by_kind = {
        kind: {arm: _agg_study3([r for r in pooled_by_arm[arm] if r.get("refactorKind") == kind]) for arm in STUDY3_ARMS if pooled_by_arm[arm]}
        for kind in ("guard_clauses", "extract_helper", "consolidate_dispatch")
    }
    return {
        "trialsDir": str(trials_dir.relative_to(REPO_ROOT)),
        "totalTrialFiles": len(rows),
        "models": models_out,
        "pooled": {
            "overall": {arm: _agg_study3(pooled_by_arm[arm]) for arm in STUDY3_ARMS if pooled_by_arm[arm]},
            "byLanguage": pooled_by_group,
            "byGroup": pooled_by_group,
            "byKind": pooled_by_kind,
            "mcnemar": pooled_mcnemar,
            "taskLevelTests": pooled_task_tests,
        },
    }


def build_summary(
    study2b_trials: Path = RESULTS_ROOT / "study2-v5" / "trials-v5-det",
    study3_trials: Path = RESULTS_ROOT / "crosslang-v3" / "trials",
    out_path: Path = RESULTS_ROOT / "final-stats-route-a.json",
) -> dict[str, Any]:
    s1_prev = json.loads((RESULTS_ROOT / "study1-prevalence-summary.json").read_text(encoding="utf-8"))
    s1_chk = json.loads((RESULTS_ROOT / "study1-checker-validation.json").read_text(encoding="utf-8"))
    s2a = json.loads((RESULTS_ROOT / "study2a-detection" / "summary.json").read_text(encoding="utf-8"))
    s2_pre = json.loads((RESULTS_ROOT / "study2-v5" / "preflight.json").read_text(encoding="utf-8"))
    s3_man = json.loads((RESULTS_ROOT / "crosslang-v3" / "manifest.json").read_text(encoding="utf-8"))
    s2a_mut_path = study2b_trials.parent.parent / "study2a-detection" / "mutants.json"
    if not s2a_mut_path.is_file():
        s2a_mut_path = RESULTS_ROOT / "study2a-detection" / "mutants.json"
    if s2a_mut_path.is_file():
        s2a_mut = json.loads(s2a_mut_path.read_text(encoding="utf-8"))
        llm_eq = [
            e for e in s2a_mut.get("equivalentRefactorings", [])
            if e.get("sourceKind") == "llm_first_try_pass"
        ]
        if isinstance(s2a.get("equivalentVerification"), dict):
            s2a["equivalentVerification"]["llmFirstTryUniqueTasks"] = len({e["task"] for e in llm_eq if "task" in e})

    r1_sr = s2a.get("realAttempt1SilentRegressions")
    if isinstance(r1_sr, dict) and isinstance(r1_sr.get("items"), list):
        by_t: dict[str, list[dict[str, Any]]] = {}
        for item in r1_sr["items"]:
            by_t.setdefault(str(item.get("task") or ""), []).append(item)
        by_t.pop("", None)
        r1_sr["uniqueTaskSummary"] = {
            "uniqueTasks": len(by_t),
            "b3Kills": sum(1 for v in by_t.values() if any(bool(i.get("b3Killed")) for i in v)),
            "covFuzzKills": sum(1 for v in by_t.values() if any(bool(i.get("covFuzzKilled")) for i in v)),
            "llmMaxKills": sum(1 for v in by_t.values() if any(bool(i.get("llmMaxKilled")) for i in v)),
            "llmPlusKills": sum(1 for v in by_t.values() if any(bool(i.get("llmPlusKilled")) for i in v)),
            "rsKills": sum(1 for v in by_t.values() if any(bool(i.get("rsKilled")) for i in v)),
        }

    s2_ms = [float(c.get("specRecoveryMs", 0.0)) for c in s2_pre.get("cases", [])]
    s3_ms = [float(t.get("specRecoveryMs", 0.0)) for t in s3_man.get("tasks", [])]

    payload = {
        "architecture": "Route A: Study 1 (Prevalence + Deterministic Checker) -> Study 2A (Large-Scale Escaping-Defect Detection) -> Study 2B (In-Repo Python End-to-End) + Study 3 (Cross-Language End-to-End)",
        "timings": {
            "study2SpecRecoveryMs": {
                "min": round(min(s2_ms), 2) if s2_ms else 0.0,
                "mean": round(sum(s2_ms) / len(s2_ms), 2) if s2_ms else 0.0,
                "max": round(max(s2_ms), 2) if s2_ms else 0.0,
            },
            "study3SpecRecoveryMs": {
                "min": round(min(s3_ms), 2) if s3_ms else 0.0,
                "mean": round(sum(s3_ms) / len(s3_ms), 2) if s3_ms else 0.0,
                "max": round(max(s3_ms), 2) if s3_ms else 0.0,
            },
        },
        "study1": {
            "prevalence": s1_prev.get("combined", {}),
            "blindSpots": s1_prev.get("snapshotAndTaskQualification", {}),
            "checkerValidation": {
                "overall": s1_chk.get("overall", {}),
                "byLanguage": s1_chk.get("byLanguage", {}),
            },
        },
        "study2a": s2a,
        "study2b": _load_study2b(study2b_trials),
        "study3": _load_study3(study3_trials),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study2b-trials", default=str(RESULTS_ROOT / "study2-v5" / "trials-v5-det"))
    ap.add_argument("--study3-trials", default=str(RESULTS_ROOT / "crosslang-v3" / "trials"))
    ap.add_argument("--out", default=str(RESULTS_ROOT / "final-stats-route-a.json"))
    args = ap.parse_args()
    summary = build_summary(
        study2b_trials=Path(args.study2b_trials),
        study3_trials=Path(args.study3_trials),
        out_path=Path(args.out),
    )
    print(json.dumps(
        {
            "study2a_overall": {k: {m: v[m] for m in ("tp", "fn", "fp", "tprPct", "fprPct", "f1Pct", "llmCalls")} for k, v in summary["study2a"]["overall"]["detectors"].items()},
            "study2b_trials": summary["study2b"]["totalTrialFiles"],
            "study3_trials": summary["study3"]["totalTrialFiles"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
