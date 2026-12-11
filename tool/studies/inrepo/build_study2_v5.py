"""Objective, model-free Study 2 v5 Logic-Restructuring Benchmark Builder (N = 90).

Constructs a de-confounded Python repository refactoring benchmark under
``metrics/study2-v5/`` with ZERO LLM calls, reusing existing local
``study2-v4`` / ``study2-v3`` / ``study2-v2`` caches and tarballs:
  - Option 1 (N = 90 target):
      Cohort A (45 tasks): ``testRegime="full"`` with ``mutationSurvived == True``
      Cohort B (45 tasks): ``testRegime="smoke"`` (``ordinaryObs`` visible, held-out ``devPytest`` + ``evalObs``)
  - 3 categories (``STUDY2_V5_CATEGORIES``):
      1) ``flatten_nested_conditionals``: STRICTLY ``ifNestingDepth >= 3`` (target 15 A + 15 B;
         if fewer than 15 A or 15 B pass preflight, uses exact even Cohort A/B count and
         shifts the remainder evenly into ``consolidate_dispatch``)
      2) ``extract_decision_helper``: ``decisionNodes >= 6, statementCount >= 20`` (15 A + 15 B)
      3) ``consolidate_dispatch``: ``conditionalBranches >= 5``, ``returnRaiseCount >= 3``
         or ``maxSharedTargetAssigns >= 3``, and non-sequential-parser filter (15 A + 15 B + any shift)

Enforces:
  - Zero overlap with Study 3 Python tasks and disjoint functions across categories.
  - 2x uncached determinism across ``ordinaryObs``, ``b3ExtraObs``, ``rsExtraObs``, ``evalObs``.
  - Equal check budget (``max_keep = 32``), ``timeout_s = 2.5``, 6-timeout cap, ``wall <= 90s`` when ``timeouts == 0``.
  - Hard zero-leakage assertion: ``canonical(ordinary | B3 | X_f) & canonical(O_eval) == empty``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
INREPO_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(INREPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_benchmark_v2 as bmv2
import build_blindspot_study2 as blind_mod
import build_study2_v4 as b4
import project_context as context
import run_spec_effect_v2 as v2
from run_smoke_v3 import PersistentProber
import study2_oracle as oracle
from tool.method.spec_input_synthesizer import (
    assert_disjoint,
    blind_random_diff_inputs,
    extract_explicit_raise_info,
    is_unintended_builtin_crash,
    synthesize_spec_guided_inputs,
)
from tool.method.spec_normalizer import (
    extract_ordered_rules,
    format_behavior_contract,
    format_invariant_brief,
    normalize_rules,
)

V2_DIR = REPO_ROOT / "metrics" / "study2-v2"
V2_SOURCES = V2_DIR / "sources"
V2_PREFLIGHT_CACHE = V2_DIR / "preflight-cache"
V2_HARVEST_CACHE = V2_DIR / "harvest-cache"
V2_AUDIT_CACHE = V2_DIR / "blindspot-audit-cache.json"

V3_DIR = REPO_ROOT / "metrics" / "study2-v3"
V3_SOURCES = V3_DIR / "sources"
V3_AUDIT_CACHE = V3_DIR / "blindspot-audit-cache.json"

V4_DIR = REPO_ROOT / "metrics" / "study2-v4"
V4_SOURCES = V4_DIR / "sources"
V4_HARVEST_CACHE = V4_DIR / "harvest-cache"
V4_AUDIT_CACHE = V4_DIR / "blindspot-audit-cache.json"
V4_PREFLIGHT_CACHE = V4_DIR / "preflight-cache"

V5_DIR = REPO_ROOT / "metrics" / "study2-v5"
V5_SOURCES = V5_DIR / "sources"
V5_AUDIT_CACHE = V5_DIR / "blindspot-audit-cache.json"
V5_PREFLIGHT_CACHE = V5_DIR / "preflight-cache"

TARGET_PER_COHORT = 45
TARGET_PER_CAT_COHORT = 15
MAX_REPO_TASKS = 14


def _coverage_bin(pct: float) -> str:
    if pct < 50.0:
        return "<50%"
    if pct < 75.0:
        return "50-75%"
    if pct < 90.0:
        return "75-90%"
    return ">=90%"


def _analyze_v5_ast_metrics(source_text: str, entry: str) -> dict[str, Any]:
    """Compute exact v5 AST complexity and dispatch/parser indicators for ``entry``."""
    fn_node, _ = oracle.locate_entry_node(source_text, entry)
    m = oracle.compute_ast_metrics(fn_node)
    nodes = oracle._walk_without_nested_defs(fn_node)

    assign_targets: Counter[str] = Counter()
    for node in nodes:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assign_targets[tgt.id] += 1
                elif isinstance(tgt, ast.Attribute):
                    assign_targets[ast.unparse(tgt)] += 1
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                assign_targets[node.target.id] += 1
            elif isinstance(node.target, ast.Attribute):
                assign_targets[ast.unparse(node.target)] += 1
    max_shared_assign = max(assign_targets.values(), default=0)

    has_while_if = any(
        isinstance(n, ast.While)
        and any(isinstance(sub, ast.If) for sub in oracle._walk_without_nested_defs(n))
        for n in nodes
    )
    loop_ifs = sum(
        sum(1 for sub in oracle._walk_without_nested_defs(n) if isinstance(sub, (ast.If, ast.IfExp)))
        for n in nodes
        if isinstance(n, (ast.For, ast.AsyncFor, ast.While))
    )
    cb = m["conditionalBranches"]
    rr = m["returnRaiseCount"]
    is_seq_parser = has_while_if or (cb > 0 and (loop_ifs / cb) > 0.60 and rr < 3)

    return {
        **m,
        "maxSharedTargetAssigns": max_shared_assign,
        "isSequentialParser": is_seq_parser,
    }


def _v5_eligibility(metrics: dict[str, Any]) -> dict[str, bool]:
    cb = int(metrics.get("conditionalBranches", 0))
    dn = int(metrics.get("decisionNodes", 0))
    st = int(metrics.get("statementCount", 0))
    ifd = int(metrics.get("ifNestingDepth", 0))
    rr = int(metrics.get("returnRaiseCount", 0))
    max_assign = int(metrics.get("maxSharedTargetAssigns", 0))
    is_seq_parser = bool(metrics.get("isSequentialParser", False))

    is_flat = ifd >= 3 and dn >= 4 and st >= 10
    is_edh = dn >= 6 and st >= 20
    is_disp = (cb >= 5) and (rr >= 3 or max_assign >= 3) and (not is_seq_parser)
    return {
        "consolidate_dispatch": is_disp,
        "flatten_nested_conditionals": is_flat,
        "extract_decision_helper": is_edh,
        "any": is_disp or is_flat or is_edh,
    }


def _build_v5_instruction(task: dict[str, Any]) -> str:
    cat = task["category"]
    entry = task["entry"]
    source = task["source"]
    m = task["metrics"]
    b_cnt = int(m["conditionalBranches"])
    d_cnt = int(m["decisionNodes"])
    if_depth = int(m.get("ifNestingDepth", m.get("maxNestingDepth", 0)))

    if cat == "consolidate_dispatch":
        req_entry = max(0, b_cnt - 2)
        req_total = max(0, b_cnt - 1)
        return (
            f"Refactor '{entry}' in '{source}' to consolidate its {b_cnt} conditional branches "
            f"into a dispatch table, mapping lookup, or handler registry (reducing explicit branches in '{entry}' "
            f"to <= {req_entry} and total branches across '{entry}' and any helpers to <= {req_total}). "
            "Preserve the callable signature, rule evaluation precedence, and all exception/return behavior."
        )
    if cat == "flatten_nested_conditionals":
        return (
            f"Refactor '{entry}' in '{source}' to flatten its nested conditionals "
            f"(currently ifNestingDepth {if_depth}; reduce if-nesting depth strictly below {if_depth} "
            f"without hiding nesting >= {if_depth} in helpers, preserving conditional logic) using early-return/continue "
            "guard clauses, simplified boolean conditions, or a small helper. "
            "Preserve the callable signature and all exception/return behavior."
        )
    req_entry_dn = max(0, d_cnt - 2)
    return (
        f"Decompose '{entry}' in '{source}' by extracting one or more cohesive, non-trivial decision helper "
        f"function(s) (at least one helper with >=2 decision nodes and >=2 statements) and invoking it from '{entry}', "
        f"reducing '{entry}' own decision nodes from {d_cnt} to <= {req_entry_dn} while preserving >=80% of "
        "decision logic across caller and helpers (not a 1-line wrapper). "
        "Preserve the callable signature and all exception/return behavior."
    )


def _find_v5_tar(cand: dict[str, Any]) -> Path | None:
    V5_SOURCES.mkdir(parents=True, exist_ok=True)
    tid = cand["id"]
    rev = cand.get("revision", "HEAD")
    tar_name = cand.get("tarFile") or f"{tid}-{rev}.tar"
    v5_tar = V5_SOURCES / tar_name
    if v5_tar.is_file():
        return v5_tar
    for src_dir in (V4_SOURCES, V3_SOURCES, V2_SOURCES):
        exact = src_dir / tar_name
        if exact.is_file():
            shutil.copy2(exact, v5_tar)
            return v5_tar
    for src_dir in (V4_SOURCES, V3_SOURCES, V2_SOURCES):
        for hit in src_dir.glob(f"{tid}*.tar"):
            dst = V5_SOURCES / hit.name
            if not dst.is_file():
                shutil.copy2(hit, dst)
            return dst
    repo_dir = bmv2._find_repo_dir(cand["repo"])
    if repo_dir is not None and (repo_dir / ".git").exists():
        try:
            bmv2.ensure_git_tar(repo_dir, rev, v5_tar)
            if v5_tar.is_file():
                return v5_tar
        except Exception:
            pass
    return None


def _gather_v5_candidates(exclude_s3: set[tuple[str, str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Gather all unique OSS/historical/harvested candidates from local caches & tarballs."""
    raw_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    stats: Counter[str] = Counter()

    def _add_row(row: dict[str, Any]) -> None:
        key = (row["repo"], row["source"], row["entry"])
        if key in raw_by_key:
            existing = raw_by_key[key]
            for fld in ("origin", "witness", "undisclosed", "publicTestSeconds", "nativeBranchCoveragePct", "nativeStatementCoveragePct", "nativeCoveredLines", "pythonCall", "tests", "ordinary"):
                if fld in row and fld not in existing:
                    existing[fld] = row[fld]
            return
        raw_by_key[key] = dict(row)

    for mf_path in (
        V4_DIR / "manifest.json",
        V3_DIR / "manifest.json",
        V2_DIR / "manifest.json",
        V2_DIR / "manifest-v2.3-n150.json",
    ):
        if mf_path.is_file():
            doc = json.loads(mf_path.read_text(encoding="utf-8"))
            for t in doc.get("tasks", []):
                _add_row(t)

    if V2_PREFLIGHT_CACHE.is_dir():
        for p in sorted(V2_PREFLIGHT_CACHE.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if not d.get("rejected") and "manifest" in d:
                _add_row(d["manifest"])

    for hc_dir in (V4_HARVEST_CACHE, V2_HARVEST_CACHE):
        if not hc_dir.is_dir():
            continue
        for p in sorted(hc_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            rev = d.get("revision", "HEAD")
            for r in d.get("harvested") or []:
                row = {
                    "id": bmv2._slug_id(r["repo"], r["source"], r["entry"]),
                    "origin": "oss-harvested",
                    "repo": r["repo"],
                    "revision": r.get("revision", rev),
                    "source": r["source"],
                    "destination": r["source"],
                    "entry": r["entry"],
                    "target": r["entry"],
                    "tests": r["tests"],
                    "ordinary": r["ordinary"],
                    "pythonCall": bmv2._build_python_call(r["source"], r["entry"], r["ordinary"]),
                    "autoRules": True,
                    "observeAdapter": "study2",
                    "metrics": r["metrics"],
                    "nativeBranchCoveragePct": r["coverage"]["branchPct"],
                    "nativeStatementCoveragePct": r["coverage"]["stmtPct"],
                    "nativeCoveredLines": r["coverage"]["coveredLines"],
                }
                _add_row(row)

    eligible: list[dict[str, Any]] = []
    for key, row in sorted(raw_by_key.items()):
        stats["rawUnique"] += 1
        if (row["repo"], row["entry"]) in exclude_s3 or (row["repo"], row["entry"].split(".")[-1]) in exclude_s3:
            stats["excludedStudy3Overlap"] += 1
            continue
        if "pythonCall" not in row or not row.get("ordinary"):
            stats["excludedNoCallOrOrdinary"] += 1
            continue
        tid = row.get("id") or bmv2._slug_id(row["repo"], row["source"], row["entry"])
        row["id"] = tid
        tar_path = _find_v5_tar(row)
        if tar_path is None:
            stats["excludedNoTar"] += 1
            continue
        try:
            with tarfile.open(tar_path, "r") as tf:
                mem = tf.getmember(row["source"])
                fobj = tf.extractfile(mem)
                if fobj is None:
                    stats["excludedMissingSource"] += 1
                    continue
                src_text = fobj.read().decode("utf-8", errors="replace")
            ast_m = _analyze_v5_ast_metrics(src_text, row["entry"])
        except Exception:
            stats["excludedAstError"] += 1
            continue

        elig = _v5_eligibility(ast_m)
        if not elig["any"]:
            stats["excludedV5Floor"] += 1
            continue
        stats["eligibleStatic"] += 1
        eligible.append({
            **row,
            "_tarPath": str(tar_path),
            "tarFile": tar_path.name,
            "metrics": ast_m,
            "elig": elig,
        })

    return eligible, dict(stats)


def _generate_extra_ast_mutants(source_text: str, entry: str, max_mutants: int = 10) -> list[tuple[str, str]]:
    """Generate boundary, constant-return, and guard-negation mutants inside ``entry``."""
    base = blind_mod._generate_single_rule_mutants(source_text, entry, max_mutants=max_mutants)
    if len(base) >= max_mutants:
        return base[:max_mutants]
    try:
        fn_node, _ = oracle.locate_entry_node(source_text, entry)
    except Exception:
        return base

    seen_srcs = {source_text} | {src for _, src in base}
    lines_with_ends = source_text.splitlines(keepends=True)
    span = blind_mod._node_span_offsets(lines_with_ends, fn_node)
    if not span:
        return base
    indent = " " * int(getattr(fn_node, "col_offset", 0))
    out = list(base)

    def _emit(tag: str, mutated_fn: ast.AST) -> None:
        if len(out) >= max_mutants:
            return
        new_fn_txt = ast.unparse(mutated_fn)
        indented = "\n".join((indent + ln if ln.strip() else ln) for ln in new_fn_txt.splitlines())
        cand_src = source_text[: span[0] - int(getattr(fn_node, "col_offset", 0))] + indented + source_text[span[1] :]
        try:
            ast.parse(cand_src)
        except SyntaxError:
            return
        if cand_src not in seen_srcs:
            seen_srcs.add(cand_src)
            out.append((tag, cand_src))

    # BoolOp drop (`if a and b` -> `if a`) and UnaryOp `not` drop (`if not x` -> `if x`)
    inner_nodes = oracle._walk_without_nested_defs(fn_node)
    for node in inner_nodes:
        if len(out) >= max_mutants:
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
                _emit(f"boolop_drop@L{node.lineno}", copied)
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
                _emit(f"neg_drop@L{node.lineno}", copied)
    return out[:max_mutants]


def _audit_one_v5(
    cand: dict[str, Any],
    cached_audit: dict[str, Any],
    *,
    count_live_mutants: bool = False,
) -> dict[str, Any]:
    """Audit spec extractability, native pytest, 2x determinism, and live mutant survival."""
    tid = cand["id"]
    tar_path = Path(cand["_tarPath"])
    sha = context.file_hash(tar_path)
    prev = cached_audit.get(tid)
    is_flat = bool(cand["elig"].get("flatten_nested_conditionals"))
    need_reaudit_mut = (
        isinstance(prev, dict)
        and prev.get("archiveSHA256") == sha
        and bool(prev.get("pytestOk"))
        and bool(prev.get("seedsDeterministic"))
        and not prev.get("mutationSurvived")
        and (int(prev.get("mutantsTested", 0)) < 6)
        and is_flat
    )
    has_live_count = isinstance(prev, dict) and ("liveMutantCount" in prev)
    if (
        isinstance(prev, dict)
        and prev.get("archiveSHA256") == sha
        and bool(prev.get("pytestOk"))
        and bool(prev.get("seedsDeterministic"))
        and "mutationSurvived" in prev
        and not need_reaudit_mut
        and (not count_live_mutants or not prev.get("mutationSurvived") or has_live_count)
    ):
        return prev

    res: dict[str, Any] = {
        "id": tid,
        "archiveSHA256": sha,
        "specExtractOk": False,
        "pytestOk": False,
        "seedsDeterministic": False,
        "mutationSurvived": bool(prev.get("mutationSurvived")) if isinstance(prev, dict) else False,
        "survivedMutantKind": prev.get("survivedMutantKind") if isinstance(prev, dict) else None,
        "ruleCount": 0,
        "mutantsTested": int(prev.get("mutantsTested", 0)) if isinstance(prev, dict) else 0,
        "liveMutantCount": int(prev.get("liveMutantCount", 1 if (isinstance(prev, dict) and prev.get("mutationSurvived")) else 0)),
    }

    with context.checkout(tar_path) as folder:
        src_path = folder / cand["source"]
        if not src_path.is_file():
            res["failDetail"] = "missing_source_file"
            return res
        source_text = context.text(src_path)
        try:
            raw_spec = extract_ordered_rules(source_text, cand["entry"])
            norm_spec = normalize_rules(raw_spec)
        except Exception as exc:
            res["failDetail"] = f"spec_extract_failed:{type(exc).__name__}"
            return res
        res["specExtractOk"] = True
        res["ruleCount"] = int(norm_spec.get("rule_count", 0))
        if res["ruleCount"] < 2:
            res["failDetail"] = "too_few_rules"
            return res

        if isinstance(prev, dict) and prev.get("archiveSHA256") == sha and prev.get("pytestOk") and prev.get("seedsDeterministic"):
            res["pytestOk"] = True
            res["seedsDeterministic"] = True
            res["publicTestSeconds"] = prev.get("publicTestSeconds", 10.0)
        else:
            t0 = time.perf_counter()
            pub_ok, pub_out = v2.public_tests_v2(cand, folder, timeout=90)
            res["publicTestSeconds"] = round(time.perf_counter() - t0, 3)
            res["pytestOk"] = bool(pub_ok)
            if not pub_ok:
                res["failDetail"] = f"pytest_failed:{pub_out[-160:].strip()}"
                return res

            seeds = list(cand.get("ordinary") or [])
            if len(seeds) < 2:
                return res
            obs1: list[Any] = []
            with PersistentProber(cand, folder, timeout_s=10.0) as prober1:
                for inp in seeds:
                    r1 = prober1.probe_one(inp)
                    r2 = prober1.probe_one(inp, use_cache=False)
                    if not r1.get("ok") or not r2.get("ok") or "row" not in r1 or "row" not in r2:
                        res["failDetail"] = f"probe_err:{r1.get('error') or r2.get('error')}"
                        return res
                    if r1["row"]["outcome"] != r2["row"]["outcome"]:
                        res["failDetail"] = "outcome_mismatch"
                        return res
                    obs1.append(r1["row"]["outcome"])
            if all(isinstance(o, dict) and "exception" in o for o in obs1):
                return res
            res["seedsDeterministic"] = True

        # Live mutant survival check (checking >=1 and >=2 surviving AST mutants under native pytest)
        mutants = _generate_extra_ast_mutants(source_text, cand["entry"], max_mutants=8)
        survived_kinds: list[str] = []
        if isinstance(prev, dict) and prev.get("mutationSurvived") and prev.get("survivedMutantKind"):
            survived_kinds.append(str(prev["survivedMutantKind"]))
        tested = 0
        target_surv = 2 if count_live_mutants else 1
        for kind, mutated_src in mutants:
            if len(survived_kinds) >= target_surv:
                break
            if kind in survived_kinds:
                continue
            tested += 1
            src_path.write_text(mutated_src, encoding="utf-8")
            m_ok, _ = v2.public_tests_v2(cand, folder, timeout=30)
            if m_ok:
                survived_kinds.append(kind)
        src_path.write_text(source_text, encoding="utf-8")

        res["mutationSurvived"] = bool(survived_kinds)
        res["survivedMutantKind"] = survived_kinds[0] if survived_kinds else None
        res["liveMutantCount"] = max(len(survived_kinds), int(prev.get("liveMutantCount", 0)) if isinstance(prev, dict) else 0)
        res["mutantsTested"] = max(tested, int(prev.get("mutantsTested", 0)) if isinstance(prev, dict) else 0)
    return res


def _build_preflight_one_v5(
    task: dict[str, Any],
    *,
    refresh_preflight: bool = False,
) -> dict[str, Any] | tuple[None, str]:
    """Build 2x-deterministic, zero-leakage 32/32 preflight for 1 task (wall<=90s if timeouts==0)."""
    tar_path = V5_SOURCES / task["tarFile"]
    sha = context.file_hash(tar_path)
    V5_PREFLIGHT_CACHE.mkdir(parents=True, exist_ok=True)
    cache_key_str = f"{task['id']}-{task['category']}-{sha[:12]}"
    cache_p = V5_PREFLIGHT_CACHE / f"{cache_key_str}.json"

    if cache_p.is_file() and not refresh_preflight:
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if cached.get("rejected"):
            rsn = str(cached.get("reason", "cached_reject"))
            if not rsn.startswith("probe_timeout_heavy"):
                return None, rsn
        else:
            pf_cached = dict(cached["preflight"])
            if len(pf_cached.get("evalObs", [])) >= 20:
                mf_cached = dict(cached["manifest"])
                mf_cached["instruction"] = task["instruction"]
                mf_cached["metrics"] = task["metrics"]
                mf_cached["cohort"] = task["cohort"]
                mf_cached["testRegime"] = task["testRegime"]
                pf_cached["cohort"] = task["cohort"]
                pf_cached["testRegime"] = task["testRegime"]
                pf_cached["contractText"] = format_behavior_contract(pf_cached["normalizedSpec"])
                return {"manifest": mf_cached, "preflight": pf_cached}

    # Cross-category cache reuse within V5_PREFLIGHT_CACHE (built with upgraded synthesizer)
    if not refresh_preflight and V5_PREFLIGHT_CACHE.is_dir():
        for sib_p in sorted(V5_PREFLIGHT_CACHE.glob(f"{task['id']}-*-{sha[:12]}.json")):
            sib = json.loads(sib_p.read_text(encoding="utf-8"))
            if sib.get("rejected") or "preflight" not in sib or "manifest" not in sib:
                continue
            pf_sib = dict(sib["preflight"])
            if len(pf_sib.get("evalObs", [])) < 20:
                continue
            mf_sib = dict(sib["manifest"])
            mf_sib["category"] = task["category"]
            mf_sib["destination"] = task["destination"]
            mf_sib["target"] = task["target"]
            mf_sib["instruction"] = task["instruction"]
            mf_sib["metrics"] = task["metrics"]
            mf_sib["cohort"] = task["cohort"]
            mf_sib["testRegime"] = task["testRegime"]
            pf_sib["category"] = task["category"]
            pf_sib["cohort"] = task["cohort"]
            pf_sib["testRegime"] = task["testRegime"]
            pf_sib["contractText"] = format_behavior_contract(pf_sib["normalizedSpec"])
            context.atomic_json(cache_p, {"manifest": mf_sib, "preflight": pf_sib})
            return {"manifest": mf_sib, "preflight": pf_sib}

    with context.checkout(tar_path) as folder:
        source_text = context.text(folder / task["source"])
        t0 = time.perf_counter()
        raw_spec = extract_ordered_rules(source_text, task["entry"])
        norm_spec = normalize_rules(raw_spec)
        spec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if norm_spec["rule_count"] < 2:
            return None, "too_few_rules"
        contract_text = format_behavior_contract(norm_spec)

        explicit_raise_lines, explicit_exc_types = extract_explicit_raise_info(source_text, task["entry"])
        reject_fn = lambda row: is_unintended_builtin_crash(row, explicit_raise_lines, explicit_exc_types)

        class _ProbeBudgetExceeded(Exception):
            pass

        ordinary_inputs = list(task["ordinary"])
        t_synth_start = time.perf_counter()
        try:
            with PersistentProber(task, folder, timeout_s=2.5) as prober:
                def _check_budget() -> None:
                    wall = time.perf_counter() - t_synth_start
                    wall_cap = 90.0 if prober.timeout_count == 0 else 45.0
                    if prober.timeout_count >= 6 or wall > wall_cap:
                        raise _ProbeBudgetExceeded(f"timeouts={prober.timeout_count},wall={wall:.1f}s")

                def _guarded_probe(cand: Any, *, use_cache: bool = True) -> dict[str, Any]:
                    _check_budget()
                    res_p = prober.probe_one(cand, use_cache=use_cache)
                    _check_budget()
                    return res_p

                ordinary_obs: list[dict[str, Any]] = []
                for idx_ord, inp in enumerate(ordinary_inputs):
                    r1 = _guarded_probe(inp)
                    if not r1.get("ok") and idx_ord == 0:
                        # Retry once after cold module import warmup (e.g., importlib.metadata fallback)
                        r1 = _guarded_probe(inp, use_cache=False)
                    r2 = _guarded_probe(inp, use_cache=False)
                    if not r1.get("ok") or not r2.get("ok") or "row" not in r1 or "row" not in r2:
                        return None, "ordinary_probe_failed"
                    if r1["row"]["outcome"] != r2["row"]["outcome"]:
                        return None, "ordinary_non_deterministic"
                    ordinary_obs.append(r1["row"])

                t_synth_start = time.perf_counter()
                t_b3 = time.perf_counter()
                b3_res = blind_random_diff_inputs(
                    seed_inputs=ordinary_inputs,
                    probe_fn=_guarded_probe,
                    exclude_inputs=[],
                    max_keep=32,
                    rng_seed=2027,
                    reject_fn=reject_fn,
                )
                b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
                b3_obs = []
                for c in b3_res["check_inputs"]:
                    p1 = _guarded_probe(c)
                    p2 = _guarded_probe(c, use_cache=False)
                    if p1.get("ok") and p2.get("ok") and p1["row"]["outcome"] == p2["row"]["outcome"] and not reject_fn(p1["row"]):
                        b3_obs.append(p1["row"])

                t_rs = time.perf_counter()
                rs_res = synthesize_spec_guided_inputs(
                    source_text=source_text,
                    entry_name=task["entry"],
                    normalized_spec=norm_spec,
                    seed_inputs=ordinary_inputs,
                    probe_fn=_guarded_probe,
                    exclude_inputs=[],
                    llm_pool=None,
                    model=None,
                    max_keep=32,
                    reject_fn=reject_fn,
                )
                rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
                rs_obs = []
                for c in rs_res["check_inputs"]:
                    p1 = _guarded_probe(c)
                    p2 = _guarded_probe(c, use_cache=False)
                    if p1.get("ok") and p2.get("ok") and p1["row"]["outcome"] == p2["row"]["outcome"] and not reject_fn(p1["row"]):
                        rs_obs.append(p1["row"])

                if not b3_obs or not rs_obs:
                    reason = f"zero_synth:b3={len(b3_obs)},rs={len(rs_obs)}"
                    context.atomic_json(cache_p, {"rejected": True, "reason": reason})
                    return None, reason

                exclude_all = [r["input"] for r in b3_obs + rs_obs]
                eval_obs = oracle.build_independent_eval_oracle(
                    task=task,
                    source_text=source_text,
                    probe_fn=_guarded_probe,
                    ordinary_inputs=ordinary_inputs,
                    exclude_inputs=exclude_all,
                    native_covered_lines=set(task.get("nativeCoveredLines") or ()),
                    target_total=32,
                    reject_fn=reject_fn,
                    require_deterministic=True,
                )
                det_eval_obs: list[dict[str, Any]] = []
                for row in eval_obs:
                    chk = _guarded_probe(row["input"], use_cache=False)
                    if chk.get("ok") and "row" in chk and chk["row"].get("outcome") == row.get("outcome"):
                        det_eval_obs.append(row)
                eval_obs = det_eval_obs
                if len(eval_obs) < 20:
                    reason = f"insufficient_eval_obs:{len(eval_obs)}"
                    context.atomic_json(cache_p, {"rejected": True, "reason": reason})
                    return None, reason
        except _ProbeBudgetExceeded as exc:
            reason = f"probe_timeout_heavy:{exc}"
            context.atomic_json(cache_p, {"rejected": True, "reason": reason})
            return None, reason

        eval_inputs = [r["input"] for r in eval_obs]
        assert_disjoint([r["input"] for r in ordinary_obs + b3_obs], eval_inputs, label=f"v5:{task['id']}:B3")
        assert_disjoint([r["input"] for r in ordinary_obs + rs_obs], eval_inputs, label=f"v5:{task['id']}:RS")

        orig_files = {
            rel: context.text(folder / rel)
            for rel in dict.fromkeys([task["source"], task["destination"]])
            if (folder / rel).is_file()
        }
        noop_ok, _ = oracle.check_structure_study2(task, orig_files, orig_files)
        if noop_ok:
            return None, "noop_accepted"

    audit = task["_audit"]
    pub_s = float(audit.get("publicTestSeconds") or task.get("publicTestSeconds") or 10.0)
    cov_pct = float(task.get("nativeBranchCoveragePct", 0.0))
    manifest_entry = {
        "id": task["id"],
        "category": task["category"],
        "origin": task.get("origin", "oss-harvested"),
        "repo": task["repo"],
        "revision": task.get("revision", "HEAD"),
        "source": task["source"],
        "destination": task["destination"],
        "entry": task["entry"],
        "target": task["target"],
        "tests": task["tests"],
        "instruction": task["instruction"],
        "autoRules": True,
        "observeAdapter": task.get("observeAdapter", "study2"),
        "pythonCall": task["pythonCall"],
        "ordinary": ordinary_inputs,
        "metrics": task["metrics"],
        "nativeBranchCoveragePct": cov_pct,
        "nativeStatementCoveragePct": float(task.get("nativeStatementCoveragePct", 0.0)),
        "nativeCoveredLines": list(task.get("nativeCoveredLines") or []),
        "coverageBin": _coverage_bin(cov_pct),
        "archiveSHA256": sha,
        "tarFile": tar_path.name,
        "publicTestSeconds": pub_s,
        "cohort": task["cohort"],
        "testRegime": task["testRegime"],
        "mutationSurvived": bool(audit["mutationSurvived"]),
        "liveMutantCount": int(audit.get("liveMutantCount", 1 if audit["mutationSurvived"] else 0)),
        **({"survivedMutantKind": audit.get("survivedMutantKind")} if audit.get("survivedMutantKind") else {}),
    }
    preflight_record = {
        "id": task["id"],
        "category": task["category"],
        "cohort": task["cohort"],
        "testRegime": task["testRegime"],
        "archiveSHA256": sha,
        "publicTestSeconds": pub_s,
        "nativeBranchCoveragePct": cov_pct,
        "coverageBin": _coverage_bin(cov_pct),
        "specRecoveryMs": spec_ms,
        "b3SynthMs": b3_ms,
        "rsSynthMs": rs_ms,
        "synthStats": rs_res["stats"],
        "b3Stats": b3_res["stats"],
        "normalizedSpec": norm_spec,
        "contractText": contract_text,
        "invariantBrief": format_invariant_brief(norm_spec),
        "ordinaryObs": ordinary_obs,
        "b3ExtraObs": b3_obs,
        "rsExtraObs": rs_obs,
        "evalObs": eval_obs,
    }
    context.atomic_json(cache_p, {"manifest": manifest_entry, "preflight": preflight_record})
    return {"manifest": manifest_entry, "preflight": preflight_record}


def _prepare_task_for_cat(cand: dict[str, Any], category: str, cohort: str, test_regime: str) -> dict[str, Any]:
    t = copy.deepcopy(cand)
    t["category"] = category
    t["destination"] = t["source"]
    t["target"] = t["entry"]
    t["cohort"] = cohort
    t["testRegime"] = test_regime
    t["instruction"] = _build_v5_instruction(t)
    return t


def _rank_for_category(cand: dict[str, Any], cat: str, *, cohort_a: bool) -> tuple[Any, ...]:
    m = cand["metrics"]
    mut = bool(cand["_audit"]["mutationSurvived"])
    live_cnt = int(cand["_audit"].get("liveMutantCount", 1 if mut else 0))
    cov = float(cand.get("nativeBranchCoveragePct", 100.0))
    elig_cnt = sum(1 for f in oracle.STUDY2_V5_CATEGORIES if cand["elig"][f])
    if cohort_a:
        if cat == "flatten_nested_conditionals":
            return (0 if live_cnt >= 2 else 1, elig_cnt, -int(m["ifNestingDepth"]), -int(m["decisionNodes"]), cand["id"])
        if cat == "extract_decision_helper":
            return (0 if live_cnt >= 2 else 1, elig_cnt, -int(m["decisionNodes"]), -int(m["statementCount"]), cand["id"])
        return (0 if live_cnt >= 2 else 1, elig_cnt, -int(m["conditionalBranches"]), -int(m["returnRaiseCount"]), cand["id"])
    # Cohort B: prioritize non-Cohort-A (not mutationSurvived first) so Cohort A keeps mutSurvived tasks
    if cat == "flatten_nested_conditionals":
        return (0 if not mut else 1, elig_cnt, -int(m["ifNestingDepth"]), -cov, -int(m["decisionNodes"]), cand["id"])
    if cat == "extract_decision_helper":
        return (0 if not mut else 1, elig_cnt, -int(m["decisionNodes"]), -cov, -int(m["statementCount"]), cand["id"])
    return (0 if not mut else 1, elig_cnt, -int(m["conditionalBranches"]), -cov, -int(m["returnRaiseCount"]), cand["id"])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refresh-preflight", action="store_true")
    args = ap.parse_args()

    V5_DIR.mkdir(parents=True, exist_ok=True)
    V5_SOURCES.mkdir(parents=True, exist_ok=True)

    exclude_s3 = b4._load_study3_python_exclusions()
    cached_audit: dict[str, Any] = {}
    for ac_p in (V2_AUDIT_CACHE, V3_AUDIT_CACHE, V4_AUDIT_CACHE, V5_AUDIT_CACHE):
        if ac_p.is_file():
            cached_audit.update(json.loads(ac_p.read_text(encoding="utf-8")))

    pool, gather_stats = _gather_v5_candidates(exclude_s3)
    print(f"[v5-gather] Eligible v5 static pool: {len(pool)} | stats={gather_stats}", flush=True)

    # Audit all eligible candidates (with live-mutant count check on mutSurvived & flatten candidates)
    audited: list[dict[str, Any]] = []
    rej: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                _audit_one_v5,
                c,
                cached_audit,
                count_live_mutants=bool((cached_audit.get(c["id"]) or {}).get("mutationSurvived") or c["elig"]["flatten_nested_conditionals"]),
            ): c
            for c in pool
        }
        for done, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                ares = fut.result()
            except Exception as exc:
                rej[f"err:{type(exc).__name__}"] += 1
                continue
            cached_audit[c["id"]] = ares
            fd = str(ares.get("failDetail") or "")
            if (
                ares.get("specExtractOk") is False
                or fd.startswith("spec_extract_failed")
                or fd == "too_few_rules"
                or (ares.get("ruleCount") is not None and int(ares.get("ruleCount", 0)) < 2)
            ):
                rej["spec_or_rules"] += 1
            elif not ares.get("pytestOk"):
                rej["pytest_failed"] += 1
            elif not ares.get("seedsDeterministic"):
                rej["non_det_seeds"] += 1
            else:
                copied = dict(c)
                copied["_audit"] = ares
                audited.append(copied)
            if done % 30 == 0 or done == len(pool):
                context.atomic_json(V5_AUDIT_CACHE, cached_audit)
                print(f"  [v5-audit {done}/{len(pool)}] passed={len(audited)} rej={dict(rej)}", flush=True)
    context.atomic_json(V5_AUDIT_CACHE, cached_audit)

    mut_pool = [c for c in audited if c["_audit"].get("mutationSurvived")]
    fam_all = {f: sum(1 for c in audited if c["elig"][f]) for f in oracle.STUDY2_V5_CATEGORIES}
    fam_mut = {f: sum(1 for c in mut_pool if c["elig"][f]) for f in oracle.STUDY2_V5_CATEGORIES}
    live2_cnt = sum(1 for c in mut_pool if int(c["_audit"].get("liveMutantCount", 0)) >= 2)
    print(
        f"[v5-audit] Deterministic pool={len(audited)} | mutSurvived={len(mut_pool)} (live>=2: {live2_cnt}) | "
        f"fam_all={fam_all} | fam_mut={fam_mut}",
        flush=True,
    )

    if args.audit_only or not args.build:
        return 0

    # Step 1: Preflight flatten_nested_conditionals candidates FIRST (strictly ifNestingDepth >= 3)
    # in parallel so we know the exact even Cohort A/B count k_flat before allocating consolidate_dispatch.
    used_ids: set[str] = set()
    repo_used: Counter[str] = Counter()
    pf_rejects: Counter[str] = Counter()

    def _preflight_batch(prep_tasks: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any] | tuple[None, str]]:
        if not prep_tasks:
            return {}
        print(f"[{label}] Running parallel preflight for {len(prep_tasks)} tasks (workers={args.workers})...", flush=True)
        out_map: dict[str, dict[str, Any] | tuple[None, str]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(_build_preflight_one_v5, t, refresh_preflight=args.refresh_preflight): t
                for t in prep_tasks
            }
            for done_i, fut in enumerate(as_completed(futs), 1):
                t = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = (None, f"preflight_exc:{type(exc).__name__}")
                out_map[t["id"]] = res
                if isinstance(res, tuple):
                    pf_rejects[str(res[1]).split(":", 1)[0]] += 1
                    print(f"  [{label}] dropped {t['id']} ({t['category']}): {res[1]}", flush=True)
                if done_i % 15 == 0 or done_i == len(prep_tasks):
                    ok_cnt = sum(1 for v in out_map.values() if not isinstance(v, tuple))
                    print(f"  [{label} {done_i}/{len(prep_tasks)}] passed={ok_cnt}", flush=True)
        return out_map

    flat_a_cands = sorted(
        [c for c in mut_pool if c["elig"]["flatten_nested_conditionals"]],
        key=lambda c: _rank_for_category(c, "flatten_nested_conditionals", cohort_a=True),
    )
    flat_a_ids = {c["id"] for c in flat_a_cands}
    flat_b_cands = sorted(
        [c for c in audited if c["id"] not in flat_a_ids and c["elig"]["flatten_nested_conditionals"]],
        key=lambda c: _rank_for_category(c, "flatten_nested_conditionals", cohort_a=False),
    )[: max(22, TARGET_PER_CAT_COHORT + 8)]

    flat_prep = (
        [_prepare_task_for_cat(c, "flatten_nested_conditionals", "cohort_a_full", "full") for c in flat_a_cands]
        + [_prepare_task_for_cat(c, "flatten_nested_conditionals", "cohort_b_smoke", "smoke") for c in flat_b_cands]
    )
    flat_res = _preflight_batch(flat_prep, "pf-flatten")

    flat_a_built: list[dict[str, Any]] = []
    for c in flat_a_cands:
        if len(flat_a_built) >= TARGET_PER_CAT_COHORT:
            break
        res = flat_res.get(c["id"])
        if res is None or isinstance(res, tuple):
            continue
        if repo_used[c["repo"]] >= MAX_REPO_TASKS:
            continue
        used_ids.add(c["id"])
        repo_used[c["repo"]] += 1
        flat_a_built.append(res)

    flat_b_built: list[dict[str, Any]] = []
    for c in flat_b_cands:
        if len(flat_b_built) >= len(flat_a_built):
            break
        if c["id"] in used_ids:
            continue
        res = flat_res.get(c["id"])
        if res is None or isinstance(res, tuple):
            continue
        if repo_used[c["repo"]] >= MAX_REPO_TASKS:
            continue
        used_ids.add(c["id"])
        repo_used[c["repo"]] += 1
        flat_b_built.append(res)

    k_flat = min(TARGET_PER_CAT_COHORT, len(flat_a_built), len(flat_b_built))
    for rec in flat_a_built[k_flat:] + flat_b_built[k_flat:]:
        used_ids.discard(rec["manifest"]["id"])
        repo_used[rec["manifest"]["repo"]] -= 1
    flat_a_built = flat_a_built[:k_flat]
    flat_b_built = flat_b_built[:k_flat]

    shift_per_cohort = TARGET_PER_CAT_COHORT - k_flat
    edh_quota = TARGET_PER_CAT_COHORT
    disp_quota = TARGET_PER_CAT_COHORT + shift_per_cohort
    print(
        f"[v5-balance] flatten_nested_conditionals={k_flat}+{k_flat}={2*k_flat} | "
        f"extract_decision_helper={edh_quota}+{edh_quota}={2*edh_quota} | "
        f"consolidate_dispatch={disp_quota}+{disp_quota}={2*disp_quota}",
        flush=True,
    )

    # Step 2: Partition remaining Cohort A (mut_pool) and Cohort B (audited) candidates for parallel preflight
    staged_ids: set[str] = set(used_ids)
    bucket_specs: list[tuple[str, bool, int]] = [
        ("extract_decision_helper", True, edh_quota),
        ("consolidate_dispatch", True, disp_quota),
        ("extract_decision_helper", False, edh_quota),
        ("consolidate_dispatch", False, disp_quota),
    ]
    bucket_cands: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    batch_prep: list[dict[str, Any]] = []
    for cat, is_a, quota in bucket_specs:
        base_pool = mut_pool if is_a else audited
        cands = sorted(
            [c for c in base_pool if c["id"] not in staged_ids and c["elig"][cat]],
            key=lambda c: _rank_for_category(c, cat, cohort_a=is_a),
        )
        picked_stage: list[dict[str, Any]] = []
        for c in cands:
            if len(picked_stage) >= quota + 8:
                break
            staged_ids.add(c["id"])
            picked_stage.append(c)
            batch_prep.append(
                _prepare_task_for_cat(c, cat, "cohort_a_full" if is_a else "cohort_b_smoke", "full" if is_a else "smoke")
            )
        bucket_cands[(cat, is_a)] = picked_stage

    batch_res = _preflight_batch(batch_prep, "pf-main")

    built_buckets: dict[tuple[str, bool], list[dict[str, Any]]] = {(cat, is_a): [] for cat, is_a, _ in bucket_specs}
    for cat, is_a, quota in bucket_specs:
        for cap in (8, MAX_REPO_TASKS):
            for c in bucket_cands[(cat, is_a)]:
                if len(built_buckets[(cat, is_a)]) >= quota:
                    break
                if c["id"] in used_ids or repo_used[c["repo"]] >= cap:
                    continue
                res = batch_res.get(c["id"])
                if res is None or isinstance(res, tuple):
                    continue
                used_ids.add(c["id"])
                repo_used[c["repo"]] += 1
                built_buckets[(cat, is_a)].append(res)

    # Backfill any bucket short of quota from unused reserves
    for cat, is_a, quota in bucket_specs:
        if len(built_buckets[(cat, is_a)]) >= quota:
            continue
        base_pool = mut_pool if is_a else audited
        reserves = sorted(
            [c for c in base_pool if c["id"] not in used_ids and c["id"] not in staged_ids and c["elig"][cat]],
            key=lambda c: _rank_for_category(c, cat, cohort_a=is_a),
        )
        if reserves:
            need = quota - len(built_buckets[(cat, is_a)])
            res_prep = [
                _prepare_task_for_cat(c, cat, "cohort_a_full" if is_a else "cohort_b_smoke", "full" if is_a else "smoke")
                for c in reserves[: need + 8]
            ]
            res_map = _preflight_batch(res_prep, f"pf-backfill-{cat}")
            for c in reserves[: need + 8]:
                if len(built_buckets[(cat, is_a)]) >= quota:
                    break
                if c["id"] in used_ids or repo_used[c["repo"]] >= MAX_REPO_TASKS:
                    continue
                res = res_map.get(c["id"])
                if res is None or isinstance(res, tuple):
                    continue
                used_ids.add(c["id"])
                repo_used[c["repo"]] += 1
                built_buckets[(cat, is_a)].append(res)

    edh_a = built_buckets[("extract_decision_helper", True)]
    disp_a = built_buckets[("consolidate_dispatch", True)]
    edh_b = built_buckets[("extract_decision_helper", False)]
    disp_b = built_buckets[("consolidate_dispatch", False)]

    built_by_cat: dict[str, list[dict[str, Any]]] = {
        "consolidate_dispatch": disp_a + disp_b,
        "flatten_nested_conditionals": flat_a_built + flat_b_built,
        "extract_decision_helper": edh_a + edh_b,
    }
    expected_totals = {
        "consolidate_dispatch": 2 * disp_quota,
        "flatten_nested_conditionals": 2 * k_flat,
        "extract_decision_helper": 2 * edh_quota,
    }
    for cat, exp_n in expected_totals.items():
        if len(built_by_cat[cat]) < exp_n:
            print(f"ERROR: Shortfall in {cat}: {len(built_by_cat[cat])}/{exp_n}", flush=True)
            return 2

    ordered: list[dict[str, Any]] = []
    for cat in oracle.STUDY2_V5_CATEGORIES:
        built_by_cat[cat].sort(key=lambda rec: (rec["manifest"]["testRegime"], rec["manifest"]["id"]))
        ordered.extend(built_by_cat[cat])

    manifest_tasks = [r["manifest"] for r in ordered]
    preflight_cases = [r["preflight"] for r in ordered]

    cat_counts = Counter(m["category"] for m in manifest_tasks)
    cohort_counts = Counter(m["cohort"] for m in manifest_tasks)
    regime_counts = Counter(m["testRegime"] for m in manifest_tasks)
    cov_bins = Counter(m["coverageBin"] for m in manifest_tasks)
    eval_lens = [len(c["evalObs"]) for c in preflight_cases]
    rs_lens = [len(c["rsExtraObs"]) for c in preflight_cases]
    b3_lens = [len(c["b3ExtraObs"]) for c in preflight_cases]
    mut_selected = sum(1 for m in manifest_tasks if m.get("mutationSurvived"))
    live2_selected = sum(1 for m in manifest_tasks if int(m.get("liveMutantCount", 0)) >= 2)
    mean_rcov = round(sum(c["synthStats"]["rule_coverage_pct"] for c in preflight_cases) / max(1, len(preflight_cases)), 2)

    manifest_doc = {
        "benchmark": "study2-v5-option1-90",
        "totalTasks": len(manifest_tasks),
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "testRegimes": dict(regime_counts),
        "cohortsByCategory": {
            f: dict(Counter(m["cohort"] for m in manifest_tasks if m["category"] == f))
            for f in oracle.STUDY2_V5_CATEGORIES
        },
        "coverageBins": dict(cov_bins),
        "distinctRepos": len({m["repo"] for m in manifest_tasks}),
        "mutationSurvivedCount": mut_selected,
        "liveMutantGe2Count": live2_selected,
        "tasks": manifest_tasks,
    }
    preflight_doc = {
        "benchmark": "study2-v5-option1-90",
        "totalTasks": len(preflight_cases),
        "zeroLeakageVerified": True,
        "leakageCount": 0,
        "zeroInputTasks": sum(1 for c in preflight_cases if not c["rsExtraObs"] or not c["b3ExtraObs"]),
        "minEvalObs": min(eval_lens) if eval_lens else 0,
        "medianEvalObs": sorted(eval_lens)[len(eval_lens) // 2] if eval_lens else 0,
        "minRsObs": min(rs_lens) if rs_lens else 0,
        "minB3Obs": min(b3_lens) if b3_lens else 0,
        "meanRuleCoveragePct": mean_rcov,
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "testRegimes": dict(regime_counts),
        "cases": preflight_cases,
    }
    funnel_doc = {
        "benchmark": "study2-v5-option1-90",
        "generatedWithLLM": False,
        "gatherStats": gather_stats,
        "auditRejects": dict(rej),
        "auditedDeterministicPool": len(audited),
        "familyEligibility": fam_all,
        "familyMutSurvivedEligibility": fam_mut,
        "preflightRejects": dict(pf_rejects),
        "finalCounts": {
            "totalTasks": len(manifest_tasks),
            "categories": dict(cat_counts),
            "cohorts": dict(cohort_counts),
            "testRegimes": dict(regime_counts),
            "cohortsByCategory": manifest_doc["cohortsByCategory"],
            "distinctRepos": manifest_doc["distinctRepos"],
            "mutationSurvivedCount": mut_selected,
            "liveMutantGe2Count": live2_selected,
            "meanRuleCoveragePct": mean_rcov,
            "minEvalObs": preflight_doc["minEvalObs"],
            "medianEvalObs": preflight_doc["medianEvalObs"],
            "zeroInputTasks": preflight_doc["zeroInputTasks"],
        },
    }

    context.atomic_json(V5_DIR / "manifest.json", manifest_doc)
    context.atomic_json(V5_DIR / "preflight.json", preflight_doc)
    context.atomic_json(V5_DIR / "funnel.json", funnel_doc)
    print("\nDONE Study 2 v5 build:", json.dumps(funnel_doc["finalCounts"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
