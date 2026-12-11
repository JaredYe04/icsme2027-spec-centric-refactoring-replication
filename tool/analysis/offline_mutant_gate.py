"""Offline Mutant Gate & Cross-Language Suite Auditor (0 LLM calls).

Evaluates ``b3ExtraObs`` vs ``rsExtraObs`` on valid, behaviorally non-equivalent
AST refactoring mutants that SURVIVE the agent's visible test oracle ``P_t(e)``:
  - Cohort A (``testRegime="full"``): mutant survives native ``pytest`` AND differs on ``evalObs``.
  - Cohort B (``testRegime="smoke"``): mutant agrees on ``ordinaryObs`` AND differs on ``evalObs``.

Mutant families injected:
  1. ``dispatch_fallback``: missing dict/dispatch fallback for ``None`` or unhashable
     sentinels (``[]``, ``{}``) and dropped default/type guards.
  2. ``branch_boundary``: dropped/reordered ``elif`` branch, comparator boundary flip
     (``<``<->``<=``, ``!=``<->``==``), strict ``is True``/``is False`` truthiness bug,
     ``lstrip``/``removeprefix``/slice bug.
  3. ``guard_negation``: dropped clause in ``and``/``or`` guard, inverted ``not`` guard,
     or dropped early ``return``/``continue`` guard.

Also reports ``crosslang-v3`` preflight & coverage/crash/distinct-outcome statistics.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
INREPO_DIR = REPO_ROOT / "tool" / "studies" / "inrepo"
for _p in (str(REPO_ROOT), str(INREPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_blindspot_study2 as blind_mod  # noqa: E402
import project_context as context  # noqa: E402
import run_spec_effect_v2 as v2  # noqa: E402
import study2_oracle as oracle  # noqa: E402
from tool.method.spec_input_synthesizer import canonical_key  # noqa: E402
from tool.method.spec_normalizer import locate_entry_node  # noqa: E402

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


def _splice_fn(source_text: str, fn_node: ast.AST, new_fn: ast.AST) -> str | None:
    lines_with_ends = source_text.splitlines(keepends=True)
    span = blind_mod._node_span_offsets(lines_with_ends, fn_node)
    if not span:
        return None
    col = int(getattr(fn_node, "col_offset", 0))
    indent = " " * col
    new_txt = ast.unparse(new_fn)
    indented = "\n".join((indent + ln if ln.strip() else ln) for ln in new_txt.splitlines())
    cand = source_text[: span[0] - col] + indented + source_text[span[1] :]
    try:
        ast.parse(cand)
        return cand
    except SyntaxError:
        return None


def generate_realistic_mutants(
    source_text: str,
    entry: str,
    category: str = "",
    max_per_family: int = 5,
) -> list[tuple[str, str, str]]:
    """Return ``[(family, tag, mutated_source), ...]`` across 3 realistic refactoring bug families."""
    try:
        fn_node, is_bound = locate_entry_node(source_text, entry)
    except Exception:
        return []

    seen: set[str] = {source_text}
    out: list[tuple[str, str, str]] = []
    fam_counts: Counter[str] = Counter()

    def _add(family: str, tag: str, cand: str | None) -> None:
        if cand is None or cand in seen or fam_counts[family] >= max_per_family:
            return
        seen.add(cand)
        fam_counts[family] += 1
        out.append((family, tag, cand))

    inner = oracle._walk_without_nested_defs(fn_node)

    # 1. dispatch_fallback: missing dict/dispatch fallback for None or unhashable ([], {}), or dropped fallback branch
    param_names = [a.arg for a in fn_node.args.posonlyargs + fn_node.args.args]
    if is_bound and param_names and param_names[0] in ("self", "cls"):
        param_names = param_names[1:]
    for p_idx, pname in enumerate(param_names[:2]):
        if fam_counts["dispatch_fallback"] >= max_per_family:
            break
        # Simulate unguarded dict[pname] lookup failing on None / unhashable ([], {})
        copied = copy.deepcopy(fn_node)
        guard_stmt = ast.parse(
            f"if {pname} is None or isinstance({pname}, (list, dict, set)):\n"
            f"    raise TypeError(f'unhashable or missing dispatch key: {{{pname}!r}}')"
        ).body[0]
        insert_pos = 1 if (copied.body and oracle._is_docstring_stmt(copied.body[0])) else 0
        copied.body.insert(insert_pos, guard_stmt)
        ast.fix_missing_locations(copied)
        _add("dispatch_fallback", f"unhashable_none_dispatch:{pname}@p{p_idx}", _splice_fn(source_text, fn_node, copied))

    # Also drop `is None` / `isinstance` fallback checks inside entry
    for node in inner:
        if fam_counts["dispatch_fallback"] >= max_per_family:
            break
        if isinstance(node, ast.If):
            test_txt = ast.unparse(node.test)
            if "None" in test_txt or "isinstance" in test_txt:
                copied = copy.deepcopy(fn_node)
                for sub in ast.walk(copied):
                    if isinstance(sub, ast.If) and getattr(sub, "lineno", None) == getattr(node, "lineno", None):
                        sub.test = ast.Constant(value=False)
                        break
                _add("dispatch_fallback", f"drop_fallback_guard@L{node.lineno}", _splice_fn(source_text, fn_node, copied))

    # 2. branch_boundary: dropped/reordered elif, comparator flip, `is True` truthiness, lstrip/slice
    for node in inner:
        if fam_counts["branch_boundary"] >= max_per_family:
            break
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAPS:
            op_type = type(node.ops[0])
            copied = copy.deepcopy(fn_node)
            for sub in ast.walk(copied):
                if (
                    isinstance(sub, ast.Compare)
                    and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                    and getattr(sub, "col_offset", None) == getattr(node, "col_offset", None)
                    and len(sub.ops) == 1
                    and type(sub.ops[0]) is op_type
                ):
                    sub.ops[0] = _CMP_SWAPS[op_type]()
                    break
            _add("branch_boundary", f"cmp_flip:{op_type.__name__}@L{node.lineno}", _splice_fn(source_text, fn_node, copied))

        elif isinstance(node, ast.If) and node.orelse and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            # Reorder adjacent if/elif branches OR drop elif branch
            copied_swap = copy.deepcopy(fn_node)
            for sub in ast.walk(copied_swap):
                if (
                    isinstance(sub, ast.If)
                    and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                    and len(sub.orelse) == 1
                    and isinstance(sub.orelse[0], ast.If)
                ):
                    nxt = sub.orelse[0]
                    sub.test, nxt.test = nxt.test, sub.test
                    sub.body, nxt.body = nxt.body, sub.body
                    break
            _add("branch_boundary", f"elif_reorder@L{node.lineno}", _splice_fn(source_text, fn_node, copied_swap))

            copied_drop = copy.deepcopy(fn_node)
            for sub in ast.walk(copied_drop):
                if (
                    isinstance(sub, ast.If)
                    and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                    and len(sub.orelse) == 1
                    and isinstance(sub.orelse[0], ast.If)
                ):
                    sub.orelse = sub.orelse[0].orelse
                    break
            _add("branch_boundary", f"elif_drop@L{node.lineno}", _splice_fn(source_text, fn_node, copied_drop))

        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name):
            # Truthiness bug: `if x:` -> `if x is True:`
            copied = copy.deepcopy(fn_node)
            for sub in ast.walk(copied):
                if isinstance(sub, ast.If) and getattr(sub, "lineno", None) == getattr(node, "lineno", None) and isinstance(sub.test, ast.Name):
                    sub.test = ast.Compare(left=sub.test, ops=[ast.Is()], comparators=[ast.Constant(value=True)])
                    ast.fix_missing_locations(sub)
                    break
            _add("branch_boundary", f"truthiness_is_true@L{node.lineno}", _splice_fn(source_text, fn_node, copied))

        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "lstrip"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and len(node.args[0].value) == 1
        ):
            copied = copy.deepcopy(fn_node)
            for sub in ast.walk(copied):
                if (
                    isinstance(sub, ast.Call)
                    and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "lstrip"
                ):
                    sub.func.attr = "removeprefix"
                    break
            _add("branch_boundary", f"lstrip_to_removeprefix@L{node.lineno}", _splice_fn(source_text, fn_node, copied))

    # 3. guard_negation: drop BoolOp clause, invert `not`, or drop early return guard
    for node in inner:
        if fam_counts["guard_negation"] >= max_per_family:
            break
        if isinstance(node, ast.If):
            if isinstance(node.test, ast.BoolOp) and len(node.test.values) >= 2:
                copied = copy.deepcopy(fn_node)
                for sub in ast.walk(copied):
                    if (
                        isinstance(sub, ast.If)
                        and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                        and isinstance(sub.test, ast.BoolOp)
                        and len(sub.test.values) >= 2
                    ):
                        sub.test = sub.test.values[0]
                        break
                _add("guard_negation", f"drop_boolop_rhs@L{node.lineno}", _splice_fn(source_text, fn_node, copied))
            elif isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not):
                copied = copy.deepcopy(fn_node)
                for sub in ast.walk(copied):
                    if (
                        isinstance(sub, ast.If)
                        and getattr(sub, "lineno", None) == getattr(node, "lineno", None)
                        and isinstance(sub.test, ast.UnaryOp)
                        and isinstance(sub.test.op, ast.Not)
                    ):
                        sub.test = sub.test.operand
                        break
                _add("guard_negation", f"invert_not_guard@L{node.lineno}", _splice_fn(source_text, fn_node, copied))
            elif any(isinstance(s, (ast.Return, ast.Continue)) for s in node.body) and not node.orelse:
                copied = copy.deepcopy(fn_node)
                for sub in ast.walk(copied):
                    if isinstance(sub, ast.If) and getattr(sub, "lineno", None) == getattr(node, "lineno", None):
                        sub.test = ast.Constant(value=False)
                        break
                _add("guard_negation", f"drop_early_guard@L{node.lineno}", _splice_fn(source_text, fn_node, copied))

    return out


def _probe_outcomes_map(
    task: dict[str, Any],
    folder: Path,
    rows: list[dict[str, Any]],
    timeout: int = 20,
) -> dict[str, Any] | None:
    if not rows:
        return {}
    try:
        actual = v2.probe_v2(task, folder, [r["input"] for r in rows], timeout=timeout)
    except Exception:
        return None
    return {canonical_key(r["input"]): a["outcome"] for r, a in zip(rows, actual, strict=True)}


def _evaluate_task_mutants(
    task: dict[str, Any],
    pcase: dict[str, Any],
    sources_dir: Path,
    max_mutants_per_task: int = 3,
) -> dict[str, Any]:
    tar = sources_dir / task["tarFile"]
    regime = str(task.get("testRegime") or "full")
    ord_rows = pcase["ordinaryObs"]
    b3_rows = pcase["b3ExtraObs"]
    rs_rows = pcase["rsExtraObs"]
    eval_rows = pcase["evalObs"]
    all_rows = ord_rows + b3_rows + rs_rows + eval_rows
    expected_map = {canonical_key(r["input"]): r["outcome"] for r in all_rows}

    records: list[dict[str, Any]] = []
    with context.checkout(tar) as folder:
        src_path = folder / task["source"]
        orig_src = context.text(src_path)
        candidates = generate_realistic_mutants(orig_src, task["entry"], category=task["category"], max_per_family=4)

        # Interleave across families so up to max_mutants_per_task covers multiple families
        by_fam: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for item in candidates:
            by_fam[item[0]].append(item)
        ordered_cands: list[tuple[str, str, str]] = []
        while any(by_fam.values()):
            for fam in ("dispatch_fallback", "branch_boundary", "guard_negation"):
                if by_fam[fam]:
                    ordered_cands.append(by_fam[fam].pop(0))

        for family, tag, mut_src in ordered_cands:
            if len(records) >= max_mutants_per_task:
                break
            src_path.write_text(mut_src, encoding="utf-8")
            act_map = _probe_outcomes_map(task, folder, all_rows, timeout=20)
            if act_map is None:
                continue

            # Must differ from original on held-out evalObs (guaranteed behaviorally non-equivalent)
            eval_diffs = sum(1 for r in eval_rows if act_map.get(canonical_key(r["input"])) != expected_map[canonical_key(r["input"])])
            if eval_diffs == 0:
                continue

            ord_diffs = sum(1 for r in ord_rows if act_map.get(canonical_key(r["input"])) != expected_map[canonical_key(r["input"])])
            if regime == "smoke":
                # Cohort B P_t(e) = ordinaryObs
                if ord_diffs > 0:
                    continue
            else:
                # Cohort A P_t(e) = native pytest
                pub_ok, _ = v2.public_tests_v2(task, folder, timeout=20)
                if not pub_ok:
                    continue

            b3_diffs = sum(1 for r in b3_rows if act_map.get(canonical_key(r["input"])) != expected_map[canonical_key(r["input"])])
            rs_diffs = sum(1 for r in rs_rows if act_map.get(canonical_key(r["input"])) != expected_map[canonical_key(r["input"])])
            records.append({
                "task": task["id"],
                "category": task["category"],
                "testRegime": regime,
                "family": family,
                "tag": tag,
                "evalDiffs": eval_diffs,
                "b3Killed": b3_diffs > 0,
                "rsKilled": rs_diffs > 0,
                "b3DiffCount": b3_diffs,
                "rsDiffCount": rs_diffs,
            })

        src_path.write_text(orig_src, encoding="utf-8")

    return {
        "task": task["id"],
        "category": task["category"],
        "testRegime": regime,
        "candidatesGenerated": len(candidates),
        "survivingMutants": records,
    }


def _summarize_kill_rates(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"survivingMutants": 0, "b3Kills": 0, "rsKills": 0, "b3KillPct": 0.0, "rsKillPct": 0.0}
    b3_k = sum(1 for r in records if r["b3Killed"])
    rs_k = sum(1 for r in records if r["rsKilled"])
    rs_only = sum(1 for r in records if r["rsKilled"] and not r["b3Killed"])
    b3_only = sum(1 for r in records if r["b3Killed"] and not r["rsKilled"])
    return {
        "survivingMutants": n,
        "b3Kills": b3_k,
        "rsKills": rs_k,
        "b3KillPct": round(100.0 * b3_k / n, 2),
        "rsKillPct": round(100.0 * rs_k / n, 2),
        "rsOnlyKills": rs_only,
        "b3OnlyKills": b3_only,
    }


def audit_crosslang_stats(crosslang_dir: Path) -> dict[str, Any] | None:
    mf = crosslang_dir / "manifest.json"
    if not mf.is_file():
        return None
    doc = json.loads(mf.read_text(encoding="utf-8"))
    tasks = doc.get("tasks", [])
    if not tasks:
        return None

    ord_over_50 = 0
    ord_covs: list[float] = []
    rs_crash_rates: list[float] = []
    rs_over_20 = 0
    rs_rule_covs: list[float] = []
    b3_rule_covs: list[float] = []
    rs_distinct_outs: list[int] = []
    b3_distinct_outs: list[int] = []

    for t in tasks:
        tlines = {int(r["line"]) for r in t["normalizedSpec"]["rules"] if isinstance(r.get("line"), int)}
        ord_lines = set().union(*(set(r.get("ruleLines") or ()) for r in t.get("ordinaryObs", [])))
        if tlines:
            oc = 100.0 * len(ord_lines & tlines) / len(tlines)
            ord_covs.append(oc)
            if oc > 50.0 + 1e-6:
                ord_over_50 += 1

        rs_obs = t.get("rsExtraObs", [])
        b3_obs = t.get("b3ExtraObs", [])
        if rs_obs:
            crashes = sum(1 for r in rs_obs if isinstance(r.get("outcome"), dict) and "exception" in r["outcome"])
            cr = 100.0 * crashes / len(rs_obs)
            rs_crash_rates.append(cr)
            if cr > 20.0 + 1e-6:
                rs_over_20 += 1
            rs_lines = set().union(*(set(r.get("ruleLines") or ()) for r in rs_obs))
            if tlines:
                rs_rule_covs.append(100.0 * len(rs_lines & tlines) / len(tlines))
            rs_distinct_outs.append(len({canonical_key(r["outcome"]) for r in rs_obs}))
        if b3_obs:
            b3_lines = set().union(*(set(r.get("ruleLines") or ()) for r in b3_obs))
            if tlines:
                b3_rule_covs.append(100.0 * len(b3_lines & tlines) / len(tlines))
            b3_distinct_outs.append(len({canonical_key(r["outcome"]) for r in b3_obs}))

    def _mean(xs: list[float] | list[int]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    return {
        "dir": str(crosslang_dir.name),
        "totalTasks": len(tasks),
        "ordinaryOver50PctRuleTasks": ord_over_50,
        "meanOrdinaryRuleCovPct": _mean(ord_covs),
        "rsOver20PctCrashTasks": rs_over_20,
        "meanRsCrashPct": _mean(rs_crash_rates),
        "maxRsCrashPct": round(max(rs_crash_rates), 2) if rs_crash_rates else 0.0,
        "meanRsRuleLinesCovPct": _mean(rs_rule_covs),
        "meanB3RuleLinesCovPct": _mean(b3_rule_covs),
        "meanRsDistinctOutcomes": _mean(rs_distinct_outs),
        "meanB3DistinctOutcomes": _mean(b3_distinct_outs),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study2-dir", default=None)
    ap.add_argument("--crosslang-dir", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-mutants-per-task", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_base = REPO_ROOT / "metrics"
    if args.study2_dir:
        s2_dir = Path(args.study2_dir)
        if not s2_dir.is_absolute():
            s2_dir = REPO_ROOT / s2_dir
    else:
        s2_dir = results_base / ("study2-v5" if (results_base / "study2-v5" / "manifest.json").is_file() else "study2-v4")

    if args.crosslang_dir:
        s3_dir = Path(args.crosslang_dir)
        if not s3_dir.is_absolute():
            s3_dir = REPO_ROOT / s3_dir
    else:
        s3_dir = results_base / ("crosslang-v3" if (results_base / "crosslang-v3" / "manifest.json").is_file() else "crosslang-v2")

    manifest = json.loads((s2_dir / "manifest.json").read_text(encoding="utf-8"))
    preflight = json.loads((s2_dir / "preflight.json").read_text(encoding="utf-8"))
    pmap = {c["id"]: c for c in preflight["cases"]}
    sources_dir = s2_dir / "sources"
    tasks = manifest["tasks"][: args.limit] if args.limit > 0 else manifest["tasks"]

    t0 = time.monotonic()
    print(f"[mutant-gate] Running offline mutant gate on {len(tasks)} tasks in {s2_dir.name} (workers={args.workers})...", flush=True)
    task_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_evaluate_task_mutants, t, pmap[t["id"]], sources_dir, args.max_mutants_per_task): t["id"]
            for t in tasks
        }
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            task_results.append(res)
            if idx % 15 == 0 or idx == len(tasks):
                print(f"  [mutant-gate {idx}/{len(tasks)}] {res['task']} surviving={len(res['survivingMutants'])}", flush=True)

    all_mutants = [m for tr in task_results for m in tr["survivingMutants"]]
    by_regime = {
        reg: _summarize_kill_rates([m for m in all_mutants if m["testRegime"] == reg])
        for reg in sorted({m["testRegime"] for m in all_mutants})
    }
    by_category = {
        cat: _summarize_kill_rates([m for m in all_mutants if m["category"] == cat])
        for cat in sorted({m["category"] for m in all_mutants})
    }
    by_family = {
        fam: _summarize_kill_rates([m for m in all_mutants if m["family"] == fam])
        for fam in sorted({m["family"] for m in all_mutants})
    }

    report = {
        "llmCallsUsed": 0,
        "study2Dir": s2_dir.name,
        "elapsedSeconds": round(time.monotonic() - t0, 2),
        "tasksEvaluated": len(task_results),
        "tasksWithSurvivingMutants": sum(1 for tr in task_results if tr["survivingMutants"]),
        "overall": _summarize_kill_rates(all_mutants),
        "byCohortRegime": by_regime,
        "byCategory": by_category,
        "byMutantFamily": by_family,
        "crosslangStats": audit_crosslang_stats(s3_dir),
    }
    out_path = Path(args.out) if args.out else (s2_dir / "offline-mutant-gate.json")
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    context.atomic_json(out_path, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
