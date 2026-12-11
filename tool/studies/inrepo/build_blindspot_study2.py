"""Objective, model-free Study 2 N=120 Test-Blind-Spot Benchmark Constructor.

Uses native project pytest execution over deterministic single-rule AST boundary
and default-answer mutants (zero LLM calls, zero trial-outcome inspection) to audit
test blind spots across all cached Python tasks, then stratifies a balanced
N=120 Study 2 benchmark (40 Flatten / 40 Consolidate / 40 Extract):
  - 96 Verified Blind-Spot tasks (32 per category): mutationSurvived=True and/or
    partial native branch coverage (<85%).
  - 24 High-Coverage Control tasks (8 per category): nativeBranchCoveragePct >= 90%,
    prioritizing mutationSurvived=False.

Also refreshes contractText (non-conservative header), normalizedSpec, and
equalized check suites (max_keep=32 for both b3ExtraObs and rsExtraObs) against
the frozen O_eval oracle with zero canonical overlap.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
INREPO_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(INREPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import project_context as context
import run_spec_effect_v2 as v2
from run_smoke_v3 import PersistentProber
from build_benchmark_v2 import _assign_helper_name, _build_instruction
import study2_oracle as oracle
from tool.method.spec_input_synthesizer import (
    assert_disjoint,
    coverage_guided_diff_inputs,
    synthesize_spec_guided_inputs,
)
from tool.method.spec_normalizer import (
    extract_ordered_rules,
    format_behavior_contract,
    format_invariant_brief,
    locate_entry_node,
    normalize_rules,
)


def _build_calibrated_instruction(task: dict[str, Any]) -> str:
    cat = task["category"]
    entry = task["entry"]
    source = task["source"]
    target = task["target"]
    dest = task["destination"]
    m = task["metrics"]
    if cat == "flatten_nested_conditionals":
        if_d = m.get("ifNestingDepth", m["maxNestingDepth"])
        return (
            f"Refactor '{entry}' in '{source}' to flatten its nested control flow "
            f"(current max nesting depth {m['maxNestingDepth']}, if/try/match depth {if_d}: "
            f"strictly reduce max or if-nesting depth) "
            "using early-return/continue guard clauses, simplified boolean conditions, or a small helper. "
            "Preserve the callable signature and all existing public behavior."
        )
    if cat == "consolidate_dispatch":
        b_cnt = m["conditionalBranches"]
        return (
            f"Refactor '{entry}' in '{source}' to consolidate its {b_cnt} explicit "
            "conditional branches into a structured dispatch table, mapping lookup, loop, or helper logic "
            "(reducing explicit if/elif/ternary branches by >=2, or >=1 when introducing a lookup/loop/helper). "
            "Preserve the callable signature and all existing public behavior."
        )
    return (
        f"Decompose '{entry}' in '{source}' by extracting a cohesive, non-trivial sub-decision helper "
        f"'{target}' in '{dest}' and invoking it from '{entry}', reducing caller decision/statement "
        "complexity (>=25% drop or >=2 decisions, not a one-line wrapper). "
        "Preserve the callable signature and all existing public behavior."
    )

STUDY2_DIR = REPO_ROOT / "metrics" / "study2-v2"
SOURCES_DIR = STUDY2_DIR / "sources"
PREFLIGHT_CACHE_DIR = STUDY2_DIR / "preflight-cache"
AUDIT_CACHE_PATH = STUDY2_DIR / "blindspot-audit-cache.json"


_CMP_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}


def _node_span_offsets(lines_with_ends: list[str], node: ast.AST) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if None in (lineno, col, end_lineno, end_col):
        return None
    line_starts = [0]
    for ln in lines_with_ends:
        line_starts.append(line_starts[-1] + len(ln))
    start_off = line_starts[int(lineno) - 1] + int(col)
    end_off = line_starts[int(end_lineno) - 1] + int(end_col)
    return start_off, end_off


def _generate_single_rule_mutants(source_text: str, entry: str, max_mutants: int = 4) -> list[tuple[str, str]]:
    """Generate minimal single-rule AST boundary/default mutants inside `entry`."""
    try:
        fn_node, _ = locate_entry_node(source_text, entry)
    except Exception:
        return []

    lines_with_ends = source_text.splitlines(keepends=True)
    mutants: list[tuple[str, str]] = []
    seen_srcs: set[str] = {source_text}

    # Collect target nodes inside entry without descending into nested defs
    inner_nodes: list[ast.AST] = []
    stack: list[ast.AST] = [fn_node]
    while stack:
        cur = stack.pop()
        inner_nodes.append(cur)
        for child in ast.iter_child_nodes(cur):
            if child is not fn_node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)

    # 1. Boundary comparator flips (< <-> <=, > <-> >=, == <-> !=, in <-> not in)
    for node in inner_nodes:
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_SWAPS:
                copied_fn = copy.deepcopy(fn_node)
                for sub in ast.walk(copied_fn):
                    if (
                        isinstance(sub, ast.Compare)
                        and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                        and getattr(sub, "col_offset", None) == getattr(node, "col_offset", None)
                        and len(sub.ops) == 1
                        and type(sub.ops[0]) is op_type
                    ):
                        sub.ops[0] = _CMP_SWAPS[op_type]()
                        break
                span = _node_span_offsets(lines_with_ends, fn_node)
                if span:
                    new_fn_txt = ast.unparse(copied_fn)
                    indent = " " * int(getattr(fn_node, "col_offset", 0))
                    indented = "\n".join((indent + ln if ln.strip() else ln) for ln in new_fn_txt.splitlines())
                    cand_src = source_text[: span[0] - int(getattr(fn_node, "col_offset", 0))] + indented + source_text[span[1] :]
                    try:
                        ast.parse(cand_src)
                        if cand_src not in seen_srcs:
                            seen_srcs.add(cand_src)
                            mutants.append((f"cmp_flip:{op_type.__name__}@L{node.lineno}", cand_src))
                    except SyntaxError:
                        pass
        if len(mutants) >= max_mutants:
            return mutants

    # 2. Default/fallback return constant flip
    returns = [n for n in inner_nodes if isinstance(n, ast.Return) and n.value is not None]
    for ret in reversed(returns):
        if len(mutants) >= max_mutants:
            break
        if isinstance(ret.value, ast.Constant):
            old_v = ret.value.value
            new_v: Any = (not old_v) if isinstance(old_v, bool) else ("__mutated_default__" if old_v is None else None)
            copied_fn = copy.deepcopy(fn_node)
            for sub in ast.walk(copied_fn):
                if (
                    isinstance(sub, ast.Return)
                    and getattr(sub, "lineno", None) == getattr(ret, "lineno", None)
                    and getattr(sub, "col_offset", None) == getattr(ret, "col_offset", None)
                    and isinstance(sub.value, ast.Constant)
                ):
                    sub.value = ast.Constant(value=new_v)
                    break
            span = _node_span_offsets(lines_with_ends, fn_node)
            if span:
                new_fn_txt = ast.unparse(copied_fn)
                indent = " " * int(getattr(fn_node, "col_offset", 0))
                indented = "\n".join((indent + ln if ln.strip() else ln) for ln in new_fn_txt.splitlines())
                cand_src = source_text[: span[0] - int(getattr(fn_node, "col_offset", 0))] + indented + source_text[span[1] :]
                try:
                    ast.parse(cand_src)
                    if cand_src not in seen_srcs:
                        seen_srcs.add(cand_src)
                        mutants.append((f"return_flip@L{ret.lineno}", cand_src))
                except SyntaxError:
                    pass
    return mutants[:max_mutants]


def _audit_one_task(cache_file: Path) -> dict[str, Any] | None:
    obj = json.loads(cache_file.read_text(encoding="utf-8"))
    m = obj["manifest"]
    pf = obj["preflight"]
    tar_path = SOURCES_DIR / m["tarFile"]
    if not tar_path.is_file():
        return None
    pub_timeout = max(25, min(60, int(float(m.get("publicTestSeconds", 10.0)) * 3 + 15)))
    with context.checkout(tar_path) as folder:
        base_ok, _ = v2.public_tests_v2(m, folder, timeout=pub_timeout)
        if not base_ok:
            return {
                "id": m["id"],
                "baseTestsOk": False,
                "mutationSurvived": False,
                "mutantsTested": 0,
                "mutantsSurvived": 0,
                "survivedKinds": [],
            }
        src_path = folder / m["source"]
        orig_src = context.text(src_path)
        mutants = _generate_single_rule_mutants(orig_src, m["entry"], max_mutants=4)
        survived: list[str] = []
        tested = 0
        for kind, mut_src in mutants:
            tested += 1
            src_path.write_text(mut_src, encoding="utf-8")
            ok, _ = v2.public_tests_v2(m, folder, timeout=pub_timeout)
            if ok:
                survived.append(kind)
                # Early exit once blind spot is confirmed to keep audit fast
                break
        src_path.write_text(orig_src, encoding="utf-8")
    return {
        "id": m["id"],
        "baseTestsOk": True,
        "mutationSurvived": len(survived) > 0,
        "mutantsTested": tested,
        "mutantsSurvived": len(survived),
        "survivedKinds": survived,
    }


def load_cached_pool() -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for p in sorted(PREFLIGHT_CACHE_DIR.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        m = obj.get("manifest")
        pf = obj.get("preflight")
        if not isinstance(m, dict) or not isinstance(pf, dict):
            continue
        tar_path = SOURCES_DIR / m.get("tarFile", "")
        if not tar_path.is_file():
            continue
        k = (m["repo"], m["source"], m["entry"])
        if k in seen_keys:
            continue
        seen_keys.add(k)
        met = dict(m.get("metrics") or {})
        if met.get("ifNestingDepth") is None or met.get("returnRaiseCount") is None:
            try:
                with tarfile.open(tar_path) as tf:
                    src_txt = tf.extractfile(m["source"]).read().decode("utf-8", errors="replace")
                fn_node, _ = locate_entry_node(src_txt, m["entry"])
                fresh_met = oracle.compute_ast_metrics(fn_node)
                for mk, mv in fresh_met.items():
                    if met.get(mk) is None:
                        met[mk] = mv
                m["metrics"] = met
            except Exception:
                pass
        recs.append({"cachePath": p, "manifest": m, "preflight": pf})
    return recs


def run_audit(pool: list[dict[str, Any]], workers: int = 8) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if AUDIT_CACHE_PATH.is_file():
        cached = json.loads(AUDIT_CACHE_PATH.read_text(encoding="utf-8"))

    todo = [r for r in pool if r["manifest"]["id"] not in cached]
    if todo:
        print(f"[audit] running native-pytest single-rule mutation probe on {len(todo)} tasks ({workers} workers)...", flush=True)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_audit_one_task, r["cachePath"]): r["manifest"]["id"] for r in todo}
            for idx, fut in enumerate(as_completed(futs), 1):
                tid = futs[fut]
                res = fut.result()
                if res is not None:
                    cached[tid] = res
                if idx % 25 == 0 or idx == len(todo):
                    context.atomic_json(AUDIT_CACHE_PATH, cached)
                    surv_cnt = sum(1 for v in cached.values() if v.get("mutationSurvived"))
                    print(f"  [audit {idx}/{len(todo)}] elapsed={time.perf_counter() - t0:.1f}s survived_total={surv_cnt}", flush=True)
        context.atomic_json(AUDIT_CACHE_PATH, cached)
    return cached


def _coverage_bin(pct: float) -> str:
    if pct < 50.0:
        return "<50%"
    if pct < 75.0:
        return "50-75%"
    if pct < 90.0:
        return "75-90%"
    return ">=90%"


def _select_blindspot_120(
    pool: list[dict[str, Any]],
    audit: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stratify N=120 Study 2 tasks (40 per category = 32 blind-spot + 8 >=90% control)."""
    eligible = []
    _temp_markers = ("candidate-", "refactorseal-", "\\temp\\", "/tmp/")
    for r in pool:
        m = r["manifest"]
        pf = r["preflight"]
        au = audit.get(m["id"], {})
        if not au.get("baseTestsOk", True):
            continue
        obs_blob = json.dumps(list(pf.get("ordinaryObs") or []) + list(pf.get("evalObs") or [])).lower()
        if any(tok in obs_blob for tok in _temp_markers):
            continue
        r["audit"] = au
        r["mutationSurvived"] = bool(au.get("mutationSurvived", False))
        eligible.append(r)

    def _is_flatten_cand(r: dict[str, Any], tier: int = 1) -> bool:
        met = r["manifest"]["metrics"]
        has_ret = met.get("returnRaiseCount", 1) >= 1
        if tier == 1:
            return has_ret and met["maxNestingDepth"] >= 3 and (met.get("ifNestingDepth") or 0) >= 2 and met["conditionalBranches"] >= 4
        if tier == 2:
            return has_ret and met["maxNestingDepth"] >= 3 and met["conditionalBranches"] >= 3
        return met["maxNestingDepth"] >= 3

    def _is_consolidate_cand(r: dict[str, Any], tier: int = 1) -> bool:
        met = r["manifest"]["metrics"]
        has_ret = met.get("returnRaiseCount", 1) >= 1
        if tier == 1:
            return has_ret and met["conditionalBranches"] >= 5 and met["maxNestingDepth"] <= 2
        if tier == 2:
            return has_ret and met["conditionalBranches"] >= 5
        return met["conditionalBranches"] >= 4

    def _is_extract_cand(r: dict[str, Any], tier: int = 1) -> bool:
        met = r["manifest"]["metrics"]
        has_ret = met.get("returnRaiseCount", 1) >= 1
        if tier == 1:
            return has_ret and met["decisionNodes"] >= 5 and met["statementCount"] >= 14 and met["conditionalBranches"] >= 4
        if tier == 2:
            return has_ret and met["decisionNodes"] >= 4 and met["statementCount"] >= 10
        return met["cyclomaticComplexity"] >= 6 or met["explicitBranches"] >= 5

    # Blind-spot sort: verified mutationSurvived & cov < 85% first, then low coverage & high complexity
    def _bs_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        m = r["manifest"]
        pf = r["preflight"]
        cov = float(m["nativeBranchCoveragePct"])
        surv = 0 if r["mutationSurvived"] else 1
        cov_tier = 0 if cov < 50.0 else (1 if cov < 75.0 else (2 if cov < 85.0 else (3 if cov < 90.0 else 4)))
        rcov = float(pf["synthStats"]["rule_coverage_pct"])
        return (surv, cov_tier, 0 if rcov >= 80.0 else 1, cov, -m["metrics"].get("conditionalBranches", 0), m["id"])

    def _ctrl_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        m = r["manifest"]
        cov = float(m["nativeBranchCoveragePct"])
        not_surv = 0 if not r["mutationSurvived"] else 1
        return (not_surv, -cov, m["id"])

    assigned_ids: set[str] = set()
    by_cat_bs: dict[str, list[dict[str, Any]]] = {c: [] for c in oracle.STUDY2_CATEGORIES}
    by_cat_ctrl: dict[str, list[dict[str, Any]]] = {c: [] for c in oracle.STUDY2_CATEGORIES}
    repo_counts: Counter[str] = Counter()

    def _pick(
        target_list: list[dict[str, Any]],
        limit: int,
        pred: Any,
        sort_key: Any,
        max_per_repo: tuple[int, ...] = (3, 6, 12, 99),
    ) -> None:
        cands = [r for r in eligible if r["manifest"]["id"] not in assigned_ids and pred(r)]
        cands.sort(key=sort_key)
        for cap in max_per_repo:
            for r in cands:
                if len(target_list) >= limit:
                    return
                tid = r["manifest"]["id"]
                if tid in assigned_ids:
                    continue
                if repo_counts[r["manifest"]["repo"]] >= cap:
                    continue
                assigned_ids.add(tid)
                target_list.append(r)
                repo_counts[r["manifest"]["repo"]] += 1

    # 1. Select 96 Blind-Spot tasks (32 per category; must satisfy mutationSurvived or cov < 85%)
    def _is_bs_qual(r: dict[str, Any]) -> bool:
        return bool(r["mutationSurvived"] or float(r["manifest"]["nativeBranchCoveragePct"]) < 85.0)

    for cat, fn_pred in (
        ("flatten_nested_conditionals", _is_flatten_cand),
        ("consolidate_dispatch", _is_consolidate_cand),
        ("extract_decompose_helper", _is_extract_cand),
    ):
        for t_idx in (1, 2, 3):
            _pick(by_cat_bs[cat], 32, lambda r, fp=fn_pred, ti=t_idx: _is_bs_qual(r) and fp(r, ti), _bs_sort_key)
        # Fallback within <90% if strict blind-spot pool for a category is <32
        _pick(by_cat_bs[cat], 32, lambda r, fp=fn_pred: float(r["manifest"]["nativeBranchCoveragePct"]) < 90.0 and fp(r, 3), _bs_sort_key)

    # 2. Select 24 High-Coverage Control tasks (8 per category, cov >= 90%)
    for cat, fn_pred in (
        ("flatten_nested_conditionals", _is_flatten_cand),
        ("consolidate_dispatch", _is_consolidate_cand),
        ("extract_decompose_helper", _is_extract_cand),
    ):
        for t_idx in (1, 2, 3):
            _pick(by_cat_ctrl[cat], 8, lambda r, fp=fn_pred, ti=t_idx: float(r["manifest"]["nativeBranchCoveragePct"]) >= 90.0 and fp(r, ti), _ctrl_sort_key)

    selected: list[dict[str, Any]] = []
    for cat in oracle.STUDY2_CATEGORIES:
        for cohort, bucket in (("blind_spot", by_cat_bs[cat]), ("high_cov_control", by_cat_ctrl[cat])):
            for r in bucket:
                m = copy.deepcopy(r["manifest"])
                pf = copy.deepcopy(r["preflight"])
                m["category"] = cat
                m["cohort"] = cohort
                m["mutationSurvived"] = r["mutationSurvived"]
                m["coverageBin"] = _coverage_bin(float(m["nativeBranchCoveragePct"]))
                if cat != "extract_decompose_helper":
                    m["target"] = m["entry"]
                    m["destination"] = m["source"]
                else:
                    tar_file = SOURCES_DIR / m["tarFile"]
                    with tarfile.open(tar_file) as tf:
                        src_text = tf.extractfile(m["source"]).read().decode("utf-8", errors="replace")
                    m["target"] = _assign_helper_name(src_text, m["entry"])
                    m["destination"] = m["source"]
                m["instruction"] = _build_calibrated_instruction(m)
                pf["category"] = cat
                pf["cohort"] = cohort
                pf["mutationSurvived"] = r["mutationSurvived"]
                selected.append({"manifest": m, "preflight": pf})

    summary = {
        "eligiblePool": len(eligible),
        "selectedTotal": len(selected),
        "blindSpotByCat": {c: len(by_cat_bs[c]) for c in oracle.STUDY2_CATEGORIES},
        "controlByCat": {c: len(by_cat_ctrl[c]) for c in oracle.STUDY2_CATEGORIES},
        "mutationSurvivedInBlindSpot": sum(1 for r in selected if r["manifest"]["cohort"] == "blind_spot" and r["manifest"]["mutationSurvived"]),
        "mutationSurvivedInControl": sum(1 for r in selected if r["manifest"]["cohort"] == "high_cov_control" and r["manifest"]["mutationSurvived"]),
    }
    return selected, summary


def _refresh_one_selected(rec: dict[str, Any]) -> dict[str, Any]:
    m = rec["manifest"]
    pf = rec["preflight"]
    tar_path = SOURCES_DIR / m["tarFile"]
    full_ordinary_inputs = list(m["ordinary"])
    smoke_obs = list(pf["ordinaryObs"])[:2]
    smoke_inputs = [r["input"] for r in smoke_obs]
    native_lines = {int(ln) for ln in (pf.get("nativeCoveredLines") or ())}

    with context.checkout(tar_path) as folder:
        source_text = context.text(folder / m["source"])
        raw_spec = extract_ordered_rules(source_text, m["entry"])
        norm_spec = normalize_rules(raw_spec)
        contract_text = format_behavior_contract(norm_spec)
        invariant_brief = format_invariant_brief(norm_spec)

        with PersistentProber(m, folder, timeout_s=3.0) as prober:
            # 1. Run B3 coverage-guided fuzzing & RefactorSeal spec-guided synthesis independently from symmetric 2-case smoke seeds
            t_b3 = time.perf_counter()
            b3_res = coverage_guided_diff_inputs(
                seed_inputs=smoke_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=[],
                max_keep=48,
                rng_seed=2027,
            )
            b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
            b3_obs = [prober.probe_one(c)["row"] for c in b3_res["check_inputs"] if prober.probe_one(c).get("ok")]

            t_rs = time.perf_counter()
            rs_res = synthesize_spec_guided_inputs(
                source_text=source_text,
                entry_name=m["entry"],
                normalized_spec=norm_spec,
                seed_inputs=smoke_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=[],
                llm_pool=None,
                model=None,
                max_keep=48,
            )
            rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            rs_obs = [prober.probe_one(c)["row"] for c in rs_res["check_inputs"] if prober.probe_one(c).get("ok")]

            # 2. Rebuild independent O_eval AFTER B3 & RS with strict disjointness (dropped extra seeds feed into held-out O_eval)
            exclude_all = smoke_inputs + [r["input"] for r in b3_obs] + [r["input"] for r in rs_obs]
            new_eval = oracle.build_independent_eval_oracle(
                m,
                source_text,
                prober.probe_one,
                smoke_inputs,
                exclude_inputs=exclude_all,
                native_covered_lines=native_lines,
                target_total=32,
            )
            if len(new_eval) >= 16:
                eval_obs = new_eval
            else:
                eval_obs = pf["evalObs"]
                eval_inputs = [r["input"] for r in eval_obs]
                t_b3 = time.perf_counter()
                b3_res = coverage_guided_diff_inputs(
                    seed_inputs=smoke_inputs,
                    probe_fn=prober.probe_one,
                    exclude_inputs=eval_inputs,
                    max_keep=48,
                    rng_seed=2027,
                )
                b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
                b3_obs = [prober.probe_one(c)["row"] for c in b3_res["check_inputs"] if prober.probe_one(c).get("ok")]

                t_rs = time.perf_counter()
                rs_res = synthesize_spec_guided_inputs(
                    source_text=source_text,
                    entry_name=m["entry"],
                    normalized_spec=norm_spec,
                    seed_inputs=smoke_inputs,
                    probe_fn=prober.probe_one,
                    exclude_inputs=eval_inputs,
                    llm_pool=None,
                    model=None,
                    max_keep=48,
                )
                rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
                rs_obs = [prober.probe_one(c)["row"] for c in rs_res["check_inputs"] if prober.probe_one(c).get("ok")]

    eval_inputs = [r["input"] for r in eval_obs]
    assert_disjoint([r["input"] for r in smoke_obs + rs_obs], eval_inputs, label=f"blind120:{m['id']}:RS")
    assert_disjoint([r["input"] for r in smoke_obs + b3_obs], eval_inputs, label=f"blind120:{m['id']}:B3")
    pf["ordinaryObs"] = smoke_obs
    m["ordinary"] = smoke_inputs
    pf["normalizedSpec"] = norm_spec
    pf["contractText"] = contract_text
    pf["invariantBrief"] = invariant_brief
    pf["evalObs"] = eval_obs
    if b3_obs:
        pf["b3ExtraObs"] = b3_obs
        pf["b3Stats"] = b3_res["stats"]
        pf["b3SynthMs"] = b3_ms
    if rs_obs:
        pf["rsExtraObs"] = rs_obs
        pf["synthStats"] = rs_res["stats"]
        pf["rsSynthMs"] = rs_ms
    return {"manifest": m, "preflight": pf}


def _refresh_rs_only(rec: dict[str, Any]) -> dict[str, Any]:
    """Refresh ONLY contractText, invariantBrief, normalizedSpec, and rsExtraObs across a frozen manifest."""
    m = rec["manifest"]
    pf = rec["preflight"]
    tar_path = SOURCES_DIR / m["tarFile"]
    eval_obs = pf["evalObs"]
    ordinary_obs = pf["ordinaryObs"]
    eval_inputs = [r["input"] for r in eval_obs]

    with context.checkout(tar_path) as folder:
        source_text = context.text(folder / m["source"])
        raw_spec = extract_ordered_rules(source_text, m["entry"])
        norm_spec = normalize_rules(raw_spec)
        contract_text = format_behavior_contract(norm_spec)
        invariant_brief = format_invariant_brief(norm_spec)

        with PersistentProber(m, folder, timeout_s=3.0) as prober:
            t_rs = time.perf_counter()
            rs_res = synthesize_spec_guided_inputs(
                source_text=source_text,
                entry_name=m["entry"],
                normalized_spec=norm_spec,
                seed_inputs=list(m["ordinary"]),
                probe_fn=prober.probe_one,
                exclude_inputs=eval_inputs,
                llm_pool=None,
                model=None,
                max_keep=48,
            )
            rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            rs_obs = [prober.probe_one(c)["row"] for c in rs_res["check_inputs"] if prober.probe_one(c).get("ok")]

    assert_disjoint([r["input"] for r in ordinary_obs + rs_obs], eval_inputs, label=f"rs_only:{m['id']}")
    pf["normalizedSpec"] = norm_spec
    pf["contractText"] = contract_text
    pf["invariantBrief"] = invariant_brief
    if rs_obs:
        pf["rsExtraObs"] = rs_obs
        pf["synthStats"] = rs_res["stats"]
        pf["rsSynthMs"] = rs_ms
    return {"manifest": m, "preflight": pf}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--rs-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.rs_only:
        manifest_doc = json.loads((STUDY2_DIR / "manifest.json").read_text(encoding="utf-8"))
        preflight_doc = json.loads((STUDY2_DIR / "preflight.json").read_text(encoding="utf-8"))
        cases = preflight_doc.get("cases", [])
        case_map = {c["id"]: c for c in cases} if isinstance(cases, list) else cases
        selected = [{"manifest": m, "preflight": case_map[m["id"]]} for m in manifest_doc["tasks"]]
        print(f"\n[rs-only] Refreshing contractText & rsExtraObs across {len(selected)} frozen tasks...", flush=True)
        refreshed: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_refresh_rs_only, rec) for rec in selected]
            for idx, fut in enumerate(as_completed(futs), 1):
                refreshed.append(fut.result())
                if idx % 30 == 0 or idx == len(selected):
                    print(f"  [rs-only {idx}/{len(selected)}]", flush=True)
        by_id = {rec["manifest"]["id"]: rec for rec in refreshed}
        preflight_cases = [by_id[m["id"]]["preflight"] for m in manifest_doc["tasks"]]
        preflight_doc["cases"] = preflight_cases
        preflight_doc["zeroInputTasks"] = sum(
            1 for c in preflight_cases if not c.get("rsExtraObs") or not c.get("b3ExtraObs")
        )
        preflight_doc["meanRuleCoveragePct"] = round(
            sum(c["synthStats"]["rule_coverage_pct"] for c in preflight_cases) / len(preflight_cases), 2
        )
        context.atomic_json(STUDY2_DIR / "preflight.json", preflight_doc)
        print("DONE --rs-only refresh. meanRuleCoveragePct=", preflight_doc["meanRuleCoveragePct"], flush=True)
        return 0

    pool = load_cached_pool()
    audit = run_audit(pool, workers=args.workers)
    selected, summary = _select_blindspot_120(pool, audit)

    print("\n=== MUTATION AUDIT + N=120 SELECTION PREVIEW ===")
    print("Total cached valid tasks:", len(pool))
    print("Total mutationSurvived==True:", sum(1 for r in pool if audit.get(r["manifest"]["id"], {}).get("mutationSurvived")))
    by_cov = Counter()
    by_cov_surv = Counter()
    for r in pool:
        b = _coverage_bin(float(r["manifest"]["nativeBranchCoveragePct"]))
        by_cov[b] += 1
        if audit.get(r["manifest"]["id"], {}).get("mutationSurvived"):
            by_cov_surv[b] += 1
    for b in ("<50%", "50-75%", "75-90%", ">=90%"):
        print(f"  bin {b:7s}: total={by_cov[b]:3d}, mutationSurvived={by_cov_surv[b]:3d}")
    print("Selection summary:", json.dumps(summary, indent=2))

    if args.audit_only or not args.build:
        return 0

    assert summary["selectedTotal"] == 120, f"Expected 120 tasks, got {summary['selectedTotal']}"
    print("\n[build] Refreshing contractText & equalized 32/32 check suites across 120 tasks...", flush=True)
    refreshed: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_refresh_one_selected, rec) for rec in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            refreshed.append(fut.result())
            if idx % 30 == 0 or idx == len(selected):
                print(f"  [refresh {idx}/{len(selected)}]", flush=True)

    # Restore canonical ordering
    by_id = {rec["manifest"]["id"]: rec for rec in refreshed}
    ordered = [by_id[rec["manifest"]["id"]] for rec in selected]
    manifest_tasks = [r["manifest"] for r in ordered]
    preflight_cases = [r["preflight"] for r in ordered]

    cat_counts = Counter(m["category"] for m in manifest_tasks)
    cov_bins = Counter(m["coverageBin"] for m in manifest_tasks)
    cohort_counts = Counter(m["cohort"] for m in manifest_tasks)
    mean_rcov = round(sum(c["synthStats"]["rule_coverage_pct"] for c in preflight_cases) / len(preflight_cases), 2)

    manifest_doc = {
        "benchmark": "study2-v2-blindspot120",
        "totalTasks": len(manifest_tasks),
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "coverageBins": dict(cov_bins),
        "distinctRepos": len({m["repo"] for m in manifest_tasks}),
        "tasks": manifest_tasks,
    }
    preflight_doc = {
        "benchmark": "study2-v2-blindspot120",
        "totalTasks": len(preflight_cases),
        "zeroLeakageVerified": True,
        "leakageCount": 0,
        "zeroInputTasks": sum(1 for c in preflight_cases if not c["rsExtraObs"] or not c["b3ExtraObs"]),
        "meanRuleCoveragePct": mean_rcov,
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "coverageBins": dict(cov_bins),
        "cases": preflight_cases,
    }
    funnel_doc = {
        "benchmark": "study2-v2-blindspot120",
        "generatedWithLLM": False,
        "auditPool": len(pool),
        "mutationSurvivedPool": sum(1 for v in audit.values() if v.get("mutationSurvived")),
        "selectionSummary": summary,
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "coverageBins": dict(cov_bins),
    }
    context.atomic_json(STUDY2_DIR / "manifest.json", manifest_doc)
    context.atomic_json(STUDY2_DIR / "preflight.json", preflight_doc)
    context.atomic_json(STUDY2_DIR / "funnel.json", funnel_doc)
    print("DONE building N=120 blind-spot Study 2 benchmark:", json.dumps(funnel_doc, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
