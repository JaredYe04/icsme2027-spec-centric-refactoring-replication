"""Objective, model-free Study 2 v4 Logic-Restructuring Benchmark Builder (N = 90).

Constructs a de-confounded, high-risk Python repository refactoring benchmark under
``metrics/study2-v4/`` with ZERO LLM calls:
  - 30 ``consolidate_dispatch`` (conditionalBranches >= 6, decisionNodes >= 7, statementCount >= 15)
  - 30 ``declarative_rule_table`` (conditionalBranches >= 6, decisionNodes >= 7, statementCount >= 18)
  - 30 ``normalize_guard_algebra`` (conditionalBranches >= 6, decisionNodes >= 8,
    maxNestingDepth >= 3, statementCount >= 18)

Stratification (zero LLM outcome peeking):
  - 66 Verified Blind-Spot tasks (22/family: ``mutationSurvived=True`` strictly
    prioritized first, then ``nativeBranchCoveragePct < 85%``)
  - 24 High-Coverage Control tasks (8/family: ``nativeBranchCoveragePct >= 90%`` and
    ``mutationSurvived=False``)

Enforces:
  - Zero overlap with Study 3 Python tasks and disjoint functions across families.
  - True 2x cross-run determinism (bypassing probe cache) across ``ordinaryObs``,
    ``b3ExtraObs``, ``rsExtraObs``, and ``evalObs``.
  - Equal check budget (``max_keep = 32``), unintended builtin-crash filtering, and
    ``minEvalObs >= 20``.
  - Hard zero-leakage assertion: ``canonical(ordinary | B3 | X_f) & canonical(O_eval) == empty``.
"""

from __future__ import annotations

import argparse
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

TARGET_PER_FAMILY = 30
BLIND_SPOT_QUOTA = 22
CONTROL_QUOTA = 8
MAX_REPO_TASKS = 14


def _coverage_bin(pct: float) -> str:
    if pct < 50.0:
        return "<50%"
    if pct < 75.0:
        return "50-75%"
    if pct < 90.0:
        return "75-90%"
    return ">=90%"


def _load_study3_python_exclusions() -> set[tuple[str, str]]:
    """Load (repo, entry) pairs already used in Study 3 Python so crossStudyOverlaps == 0."""
    s3_manifest = REPO_ROOT / "metrics" / "crosslang-v2" / "manifest.json"
    excluded: set[tuple[str, str]] = set()
    if s3_manifest.is_file():
        doc = json.loads(s3_manifest.read_text(encoding="utf-8"))
        for t in doc.get("tasks", []):
            if t.get("language") == "python":
                excluded.add((str(t.get("repo", "")).replace("__", "/"), str(t.get("entry", ""))))
    return excluded


def _passes_static_v4_floor(
    metrics: dict[str, int],
    *,
    allow_max_depth_fallback: bool = False,
) -> dict[str, bool]:
    cb = int(metrics.get("conditionalBranches", 0))
    dn = int(metrics.get("decisionNodes", 0))
    nd = int(metrics.get("maxNestingDepth", 0))
    ifd = metrics.get("ifNestingDepth")
    st = int(metrics.get("statementCount", 0))
    is_cd = cb >= 6 and dn >= 7 and st >= 15
    is_rt = cb >= 6 and dn >= 7 and st >= 18
    if ifd is None:
        depth_ok = nd >= 3
    elif allow_max_depth_fallback:
        depth_ok = (int(ifd) >= 2) or (nd >= 3)
    else:
        depth_ok = int(ifd) >= 2
    is_nga = cb >= 6 and dn >= 8 and depth_ok and st >= 18
    return {
        "consolidate_dispatch": is_cd,
        "declarative_rule_table": is_rt,
        "normalize_guard_algebra": is_nga,
        "any": is_cd or is_rt or is_nga,
    }


def _refresh_ast_metrics(cand: dict[str, Any]) -> dict[str, int]:
    """Read entry AST metrics directly from tar archive so ``ifNestingDepth`` is always exact."""
    metrics = dict(cand.get("metrics") or {})
    if "ifNestingDepth" in metrics and isinstance(metrics["ifNestingDepth"], int):
        return metrics
    tar_path = Path(cand["_tarPath"])
    try:
        with tarfile.open(tar_path, "r") as tf:
            mem = tf.getmember(cand["source"])
            fobj = tf.extractfile(mem)
            if fobj is not None:
                src_text = fobj.read().decode("utf-8", errors="replace")
                fn_node, _ = oracle.locate_entry_node(src_text, cand["entry"])
                fresh = oracle.compute_ast_metrics(fn_node)
                metrics.update(fresh)
    except Exception:
        pass
    return metrics


def _build_v4_instruction(task: dict[str, Any]) -> str:
    cat = task["category"]
    entry = task["entry"]
    source = task["source"]
    m = task["metrics"]
    b_cnt = m["conditionalBranches"]
    d_cnt = m["decisionNodes"]
    if_depth = int(m.get("ifNestingDepth", m.get("maxNestingDepth", 0)))

    if cat == "consolidate_dispatch":
        req_max = min(b_cnt - 3, math.ceil(b_cnt * 0.6)) if b_cnt >= 6 else 3
        return (
            f"Refactor '{entry}' in '{source}' to consolidate its {b_cnt} conditional branches "
            f"into a dispatch table, mapping lookup, or handler registry (reducing explicit branches to <= {req_max}). "
            "Preserve the callable signature, rule evaluation precedence, and all exception/return behavior."
        )
    if cat == "declarative_rule_table":
        req_entry = min(b_cnt - 2, max(3, math.ceil(0.65 * b_cnt)))
        req_total = b_cnt - 1
        return (
            f"Refactor '{entry}' in '{source}' to replace its imperative if/elif/else decision chain ({b_cnt} branches) "
            f"with a declarative ordered rule table (e.g., a >=3-entry sequence or dict of predicates/handlers "
            f"evaluated via a compact loop, comprehension, or table lookup), reducing conditional branches inside '{entry}' "
            f"to <= {req_entry} and total branches across '{entry}' and any helpers to <= {req_total}. "
            "Preserve the callable signature, first-match precedence, short-circuit safety, and all exception/return behavior."
        )
    # normalize_guard_algebra
    if if_depth >= 2:
        nest_desc = f"currently ifNestingDepth {if_depth}; reduce if-nesting depth strictly below {if_depth} and to <= 2"
    else:
        nest_desc = f"currently maxNestingDepth {m['maxNestingDepth']}; strictly reduce max nesting depth"
    return (
        f"Refactor '{entry}' in '{source}' to flatten nested conditionals ({nest_desc} without hiding nesting in helpers) "
        f"without increasing total conditional branches across '{entry}' and any helpers (keep total branches <= {b_cnt}; "
        f"prefer merging redundant conditions or simplifying guards cleanly). Preserve the exact callable signature, "
        "None/falsy handling, and all exception/return behavior."
    )


def _match_test_files_thorough(
    source_rel: str,
    entry: str,
    all_test_files: list[str],
    test_text_cache: dict[str, str],
) -> list[str]:
    stem = Path(source_rel).stem.lstrip("_")
    short = entry.split(".")[-1]
    exact = [tf for tf in all_test_files if Path(tf).stem in (f"test_{stem}", f"{stem}_test", f"test_{short}")]
    if exact:
        return exact[:4]
    partial = [tf for tf in all_test_files if stem in Path(tf).stem]
    if partial:
        return partial[:4]
    hits: list[str] = []
    for tf in all_test_files:
        txt = test_text_cache.get(tf, "")
        if short and short in txt:
            hits.append(tf)
            if len(hits) >= 4:
                break
    return hits


def _harvest_one_v4_repo(
    repo_slug: str,
    repo_dir: Path,
    exclude_s3: set[tuple[str, str]],
    skip_ids: set[str],
) -> list[dict[str, Any]]:
    """Harvest untouched complex functions (cb>=6, dn>=7, st>=15) from one cloned OSS repo."""
    V4_HARVEST_CACHE.mkdir(parents=True, exist_ok=True)
    slug_safe = repo_slug.replace("/", "__")
    cache_file = V4_HARVEST_CACHE / f"{slug_safe}.json"

    rev = "HEAD"
    if (repo_dir / ".git").exists():
        try:
            rev = subprocess.check_output(
                ["git", "-c", f"safe.directory={repo_dir.resolve().as_posix()}", "-C", str(repo_dir), "rev-parse", "HEAD"],
                text=True,
                timeout=20,
            ).strip()
        except Exception:
            rev = "HEAD"

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("revision") == rev:
            return cached.get("harvested", [])

    _, raw_cands = bmv2._scan_repo_functions(repo_dir, repo_slug)
    candidates = [
        c
        for c in raw_cands
        if _passes_static_v4_floor(c["metrics"])["any"]
        and (c["repo"], c["entry"]) not in exclude_s3
        and bmv2._slug_id(c["repo"], c["source"], c["entry"]) not in skip_ids
    ]
    if not candidates:
        context.atomic_json(cache_file, {"revision": rev, "harvested": []})
        return []

    all_tests = bmv2._discover_test_files_for_repo(repo_dir)
    if not all_tests:
        context.atomic_json(cache_file, {"revision": rev, "harvested": []})
        return []

    test_text_cache: dict[str, str] = {}
    for tf in all_tests:
        try:
            test_text_cache[tf] = (repo_dir / tf).read_text(encoding="utf-8", errors="replace")
        except OSError:
            test_text_cache[tf] = ""

    test_to_cands: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        matched = _match_test_files_thorough(cand["source"], cand["entry"], all_tests, test_text_cache)
        for tf in matched:
            test_to_cands.setdefault(tf, []).append(cand)

    harvested: dict[tuple[str, str], dict[str, Any]] = {}
    tested_files = 0
    for tf, cands in sorted(test_to_cands.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if tested_files >= 16:
            break
        tested_files += 1
        res = bmv2._run_coverage_worker(repo_dir, [tf], cands, capture_calls=True, timeout=15)
        if res.get("rc") != 0:
            continue
        cov_map = res.get("coverage", {})
        cap_map = res.get("captured", {})
        for cand in cands:
            key_id = cand["source"] + "::" + cand["entry"]
            inputs = cap_map.get(key_id, [])
            cov_info = cov_map.get(key_id, {})
            if len(inputs) < 2 or "branchPct" not in cov_info:
                continue
            pair = (cand["source"], cand["entry"])
            prev = harvested.get(pair)
            if prev is None or len(inputs) > len(prev["ordinary"]):
                harvested[pair] = {
                    **cand,
                    "revision": rev,
                    "tests": [tf],
                    "ordinary": inputs[:6],
                    "coverage": cov_info,
                }

    out_list = list(harvested.values())
    context.atomic_json(cache_file, {"revision": rev, "harvested": out_list})
    return out_list


def _harvest_v4_repos(exclude_s3: set[tuple[str, str]], v3_audits: dict[str, Any], workers: int = 6) -> None:
    """Parallel targeted harvest across fast pure-Python OSS + context-history repos."""
    skip_ids = set(v3_audits.keys())
    # Skip known ultra-heavy suites or broken/non-Python test setups in .venv
    skip_slugs = {
        "agronholm/anyio", "aio-libs/aiohttp", "benoitc/gunicorn", "coleifer/peewee",
        "encode/httpcore", "encode/uvicorn", "fastapi/fastapi", "gitpython-developers/GitPython",
        "Kludex/starlette", "psf/black", "prompt-toolkit/python-prompt-toolkit", "tornadoweb/tornado",
        "urllib3/urllib3", "PyCQA/isort",
    }

    repo_dirs: dict[str, Path] = {}
    # 1. Repos that already proved working pytest environments in v2 harvest cache
    if V2_HARVEST_CACHE.is_dir():
        for p in sorted(V2_HARVEST_CACHE.glob("*.json")):
            rows = json.loads(p.read_text(encoding="utf-8")).get("harvested", [])
            if rows:
                slug = p.stem.replace("__", "/")
                rdir = bmv2._find_repo_dir(slug)
                if rdir is not None and slug not in skip_slugs:
                    repo_dirs[slug] = rdir
    # 2. Python repos in CH_HISTORY_ROOT and OSS_ROOT (pure-Python friendly subset)
    for base in (bmv2.CH_HISTORY_ROOT, bmv2.OSS_ROOT):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            slug = d.name.replace("__", "/")
            if slug in repo_dirs or slug in skip_slugs:
                continue
            if (d / "pyproject.toml").exists() or (d / "setup.py").exists() or (d / "setup.cfg").exists():
                repo_dirs[slug] = d

    target_list = sorted(repo_dirs.items())
    print(f"[v4-harvest] Parallel scanning {len(target_list)} Python repos (workers={workers})...", flush=True)
    total_new = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_harvest_one_v4_repo, slug, rdir, exclude_s3, skip_ids): slug
            for slug, rdir in target_list
        }
        for idx, fut in enumerate(as_completed(futs), 1):
            slug = futs[fut]
            try:
                rows = fut.result()
                total_new += len(rows)
                if rows or idx % 8 == 0 or idx == len(target_list):
                    print(f"  [v4-harvest {idx}/{len(target_list)}] {slug}: +{len(rows)} (cum={total_new})", flush=True)
            except Exception as exc:
                print(f"  [v4-harvest {idx}/{len(target_list)}] {slug}: skipped ({exc})", flush=True)
    print(f"[v4-harvest] Finished {len(target_list)} Python repos; total v4 harvested candidates={total_new}", flush=True)


def _find_tar_for_candidate(task: dict[str, Any]) -> Path | None:
    V4_SOURCES.mkdir(parents=True, exist_ok=True)
    tid = task["id"]
    rev = task.get("revision", "HEAD")
    tar_name = task.get("tarFile") or f"{tid}-{rev}.tar"
    v4_tar = V4_SOURCES / tar_name
    if v4_tar.is_file():
        return v4_tar
    for src_dir in (V3_SOURCES, V2_SOURCES):
        cand = src_dir / tar_name
        if cand.is_file():
            shutil.copy2(cand, v4_tar)
            return v4_tar
    repo_dir = bmv2._find_repo_dir(task["repo"])
    if repo_dir is not None and (repo_dir / ".git").exists():
        try:
            bmv2.ensure_git_tar(repo_dir, rev, v4_tar)
            if v4_tar.is_file():
                return v4_tar
        except Exception:
            pass
    for src_dir in (V3_SOURCES, V2_SOURCES):
        for cand_p in src_dir.glob(f"{tid}*.tar"):
            shutil.copy2(cand_p, V4_SOURCES / cand_p.name)
            return V4_SOURCES / cand_p.name
    return None


def _audit_one_candidate(cand: dict[str, Any], cached_audit: dict[str, Any]) -> dict[str, Any]:
    """Verify spec extractability, native pytest, 2x uncached determinism, and mutation survival (0 LLM)."""
    tid = cand["id"]
    tar_path = Path(cand["_tarPath"])
    sha = context.file_hash(tar_path)
    prev = cached_audit.get(tid)
    if (
        isinstance(prev, dict)
        and prev.get("archiveSHA256") == sha
        and bool(prev.get("pytestOk"))
        and bool(prev.get("seedsDeterministic"))
        and "mutationSurvived" in prev
        and int(prev.get("mutantsTested", 0)) >= 1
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

        # Single-rule mutation blind-spot audit (re-audit up to 6 mutants if not already survived)
        if isinstance(prev, dict) and prev.get("mutationSurvived"):
            res["mutationSurvived"] = True
            res["survivedMutantKind"] = prev.get("survivedMutantKind")
            res["mutantsTested"] = int(prev.get("mutantsTested", 1))
        else:
            mutants = blind_mod._generate_single_rule_mutants(source_text, cand["entry"], max_mutants=6)
            survived = False
            surv_kind = None
            tested = 0
            for kind, mutated_src in mutants:
                tested += 1
                src_path.write_text(mutated_src, encoding="utf-8")
                m_ok, _ = v2.public_tests_v2(cand, folder, timeout=45)
                if m_ok:
                    survived = True
                    surv_kind = kind
                    break
            src_path.write_text(source_text, encoding="utf-8")
            res["mutationSurvived"] = survived
            res["survivedMutantKind"] = surv_kind
            res["mutantsTested"] = tested

    return res


def _passes_fallback_cb5_floor(metrics: dict[str, int]) -> dict[str, bool]:
    cb = int(metrics.get("conditionalBranches", 0))
    dn = int(metrics.get("decisionNodes", 0))
    nd = int(metrics.get("maxNestingDepth", 0))
    st = int(metrics.get("statementCount", 0))
    is_base = cb == 5 and dn >= 6 and st >= 15
    return {
        "consolidate_dispatch": is_base,
        "declarative_rule_table": is_base,
        "normalize_guard_algebra": is_base and nd >= 3,
        "any": is_base,
    }


def _gather_candidate_pool(
    exclude_s3: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Load deduplicated candidates from v2 caches + v4 harvests passing strict (and bounded cb=5 fallback) floors."""
    v2_meta_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for fn in ("manifest.json", "manifest-v2.3-n150.json"):
        p = V2_DIR / fn
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            for t in doc.get("tasks", []):
                k = (t["repo"], t["source"], t["entry"])
                if k not in v2_meta_by_key:
                    v2_meta_by_key[k] = t

    pool_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    fallback_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    stats = Counter()

    def _consider(row: dict[str, Any]) -> None:
        key = (row["repo"], row["source"], row["entry"])
        if key in pool_by_key or key in fallback_by_key:
            return
        stats["rawUnique"] += 1
        if (row["repo"], row["entry"]) in exclude_s3:
            stats["excludedStudy3Overlap"] += 1
            return
        m = row.get("metrics") or {}
        elig = _passes_static_v4_floor(m)
        fb_elig = _passes_fallback_cb5_floor(m) if not elig["any"] else None
        if not elig["any"] and not (fb_elig and fb_elig["any"]):
            stats["excludedStaticFloor"] += 1
            return
        if "pythonCall" not in row:
            stats["excludedNoPythonCall"] += 1
            return
        tid = row.get("id") or bmv2._slug_id(row["repo"], row["source"], row["entry"])
        tar_path = _find_tar_for_candidate({**row, "id": tid})
        if tar_path is None:
            stats["excludedNoTar"] += 1
            return
        if elig["any"]:
            stats["eligibleStatic"] += 1
            pool_by_key[key] = {
                **row,
                "id": tid,
                "_tarPath": str(tar_path),
                "tarFile": tar_path.name,
                "elig": elig,
                "_isFallbackCb5": False,
            }
        else:
            stats["eligibleFallbackCb5"] += 1
            fallback_by_key[key] = {
                **row,
                "id": tid,
                "_tarPath": str(tar_path),
                "tarFile": tar_path.name,
                "elig": fb_elig,
                "_isFallbackCb5": True,
            }

    # 1. Validated v2 preflight-cache tasks
    if V2_PREFLIGHT_CACHE.is_dir():
        for p in sorted(V2_PREFLIGHT_CACHE.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("rejected") or "manifest" not in d:
                continue
            tm = dict(d["manifest"])
            k = (tm["repo"], tm["source"], tm["entry"])
            if k in v2_meta_by_key:
                for fld in ("origin", "witness", "undisclosed", "publicTestSeconds"):
                    if fld in v2_meta_by_key[k] and fld not in tm:
                        tm[fld] = v2_meta_by_key[k][fld]
            _consider(tm)

    # 2. Both v2 and v4 harvest-cache files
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
                _consider(row)

    return list(pool_by_key.values()), list(fallback_by_key.values()), dict(stats)


def _select_v4_ordered(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Select balanced 30/30/30 tasks (22 blind_spot + 8 control each) across v4 logic-restructuring families."""
    for c in candidates:
        cov = float(c.get("nativeBranchCoveragePct", 100.0))
        mut = bool(c["_audit"]["mutationSurvived"])
        c["_isBlindSpot"] = mut or cov < 85.0
        c["_isControl"] = (not mut) and cov >= 90.0

    def _prio_bs(c: dict[str, Any]) -> tuple[Any, ...]:
        mut = bool(c["_audit"]["mutationSurvived"])
        cov = float(c.get("nativeBranchCoveragePct", 100.0))
        m = c["metrics"]
        orig_rank = 0 if c.get("origin") in ("historical", "repository-derived") else 1
        return (
            0 if mut else 1,
            orig_rank,
            0 if cov < 85.0 else 1,
            cov,
            -m["conditionalBranches"],
            -m["decisionNodes"],
            c["id"],
        )

    def _prio_ctrl(c: dict[str, Any]) -> tuple[Any, ...]:
        cov = float(c.get("nativeBranchCoveragePct", 0.0))
        m = c["metrics"]
        return (
            0 if not c["_audit"]["mutationSurvived"] else 1,
            -cov,
            -m["conditionalBranches"],
            -m["decisionNodes"],
            c["id"],
        )

    by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in oracle.STUDY2_V4_CATEGORIES}
    reserves: list[dict[str, Any]] = []
    assigned: set[str] = set()
    repo_total: Counter[str] = Counter()
    fam_repo_total: dict[str, Counter[str]] = {f: Counter() for f in oracle.STUDY2_V4_CATEGORIES}

    def _pick_next_for(fam: str, cohort_flag: str, total_cap: int, per_fam_cap: int) -> bool:
        key_fn = _prio_bs if cohort_flag == "_isBlindSpot" else _prio_ctrl
        eligible = [
            c
            for c in candidates
            if c["id"] not in assigned
            and c.get(cohort_flag)
            and c["elig"][fam]
            and repo_total[c["repo"]] < total_cap
            and fam_repo_total[fam][c["repo"]] < per_fam_cap
        ]
        if not eligible:
            return False
        eligible.sort(
            key=lambda c: (
                1 if c.get("_isFallbackCb5") else 0,
                0 if (fam != "normalize_guard_algebra" or int(c["metrics"].get("ifNestingDepth", 0)) >= 2) else 1,
                sum(1 for f in oracle.STUDY2_V4_CATEGORIES if c["elig"][f]),
                *key_fn(c),
            )
        )
        c = eligible[0]
        assigned.add(c["id"])
        repo_total[c["repo"]] += 1
        fam_repo_total[fam][c["repo"]] += 1
        copied = copy.deepcopy(c)
        copied["_assignedFam"] = fam
        copied["cohort"] = "blind_spot" if cohort_flag == "_isBlindSpot" else "high_cov_control"
        by_fam[fam].append(copied)
        return True

    def _fill_cohort_groups(groups: list[list[str]], cohort_flag: str, quota: int) -> None:
        for total_cap, per_fam_cap in ((4, 2), (8, 4), (12, 6), (MAX_REPO_TASKS, 8)):
            for fam_group in groups:
                while True:
                    progressed = False
                    for fam in fam_group:
                        if sum(1 for x in by_fam[fam] if x.get(cohort_flag)) < quota:
                            if _pick_next_for(fam, cohort_flag, total_cap, per_fam_cap):
                                progressed = True
                    if not progressed:
                        break

    # Fill controls (8 each): normalize_guard_algebra first (strictest floor), then declarative & consolidate
    _fill_cohort_groups(
        [["normalize_guard_algebra"], ["declarative_rule_table", "consolidate_dispatch"]],
        "_isControl",
        CONTROL_QUOTA,
    )
    # Fill blind spots (32 each)
    _fill_cohort_groups(
        [["normalize_guard_algebra"], ["declarative_rule_table", "consolidate_dispatch"]],
        "_isBlindSpot",
        BLIND_SPOT_QUOTA,
    )

    # Top up any remaining shortfall (<40) respecting repo cap <= MAX_REPO_TASKS
    for fam in ("normalize_guard_algebra", "declarative_rule_table", "consolidate_dispatch"):
        if len(by_fam[fam]) < TARGET_PER_FAMILY:
            extra_pool = [
                c
                for c in candidates
                if c["id"] not in assigned
                and c["elig"][fam]
                and repo_total[c["repo"]] < MAX_REPO_TASKS
            ]
            extra_pool.sort(key=lambda c: (1 if c.get("_isFallbackCb5") else 0, *_prio_bs(c)))
            for c in extra_pool:
                if len(by_fam[fam]) >= TARGET_PER_FAMILY:
                    break
                assigned.add(c["id"])
                repo_total[c["repo"]] += 1
                copied = copy.deepcopy(c)
                copied["_assignedFam"] = fam
                copied["cohort"] = "blind_spot" if c["_isBlindSpot"] else "high_cov_control"
                by_fam[fam].append(copied)

    for c in candidates:
        if c["id"] not in assigned:
            reserves.append(c)

    selected: list[dict[str, Any]] = []
    for fam in oracle.STUDY2_V4_CATEGORIES:
        for c in by_fam[fam]:
            c["category"] = fam
            c["destination"] = c["source"]
            c["target"] = c["entry"]
            c["instruction"] = _build_v4_instruction(c)
            selected.append(c)

    summary = {
        "eligibleAuditedTotal": len(candidates),
        "selectedTotal": len(selected),
        "perFamily": {f: len(by_fam[f]) for f in oracle.STUDY2_V4_CATEGORIES},
        "cohortsPerFamily": {
            f: dict(Counter(x["cohort"] for x in by_fam[f])) for f in oracle.STUDY2_V4_CATEGORIES
        },
        "mutationSurvivedSelected": sum(1 for c in selected if c["_audit"]["mutationSurvived"]),
        "distinctReposSelected": len({c["repo"] for c in selected}),
        "repoCounts": dict(repo_total.most_common()),
    }
    return selected, reserves, summary


def _build_preflight_one(task: dict[str, Any], *, refresh_preflight: bool = False) -> dict[str, Any] | tuple[None, str]:
    """Build 2x-deterministic, builtin-crash-purified, zero-leakage preflight for 1 task."""
    tar_path = V4_SOURCES / task["tarFile"]
    sha = context.file_hash(tar_path)
    V4_PREFLIGHT_CACHE.mkdir(parents=True, exist_ok=True)
    cache_key_str = f"{task['id']}-{task['category']}-{sha[:12]}"
    cache_p = V4_PREFLIGHT_CACHE / f"{cache_key_str}.json"
    if cache_p.is_file():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if cached.get("rejected"):
            return None, str(cached.get("reason", "cached_reject"))
        if not refresh_preflight:
            pf_cached = cached["preflight"]
            if len(pf_cached.get("evalObs", [])) >= 20:
                mf_cached = dict(cached["manifest"])
                mf_cached["instruction"] = task["instruction"]
                mf_cached["metrics"] = task["metrics"]
                mf_cached["cohort"] = task["cohort"]
                pf_cached["contractText"] = format_behavior_contract(pf_cached["normalizedSpec"])
                return {"manifest": mf_cached, "preflight": pf_cached}

    # Cross-category cache reuse: input synthesis & spec depend only on (id, archiveSHA256)
    if not refresh_preflight:
        for sib_p in sorted(V4_PREFLIGHT_CACHE.glob(f"{task['id']}-*-{sha[:12]}.json")):
            if sib_p == cache_p:
                continue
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
            pf_sib["category"] = task["category"]
            pf_sib["cohort"] = task["cohort"]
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
                def _guarded_probe(cand: Any, *, use_cache: bool = True) -> dict[str, Any]:
                    if prober.timeout_count >= 6 or (time.perf_counter() - t_synth_start) > 45.0:
                        raise _ProbeBudgetExceeded(
                            f"timeouts={prober.timeout_count},wall={time.perf_counter() - t_synth_start:.1f}s"
                        )
                    res_p = prober.probe_one(cand, use_cache=use_cache)
                    if prober.timeout_count >= 6 or (time.perf_counter() - t_synth_start) > 45.0:
                        raise _ProbeBudgetExceeded(
                            f"timeouts={prober.timeout_count},wall={time.perf_counter() - t_synth_start:.1f}s"
                        )
                    return res_p

                ordinary_obs: list[dict[str, Any]] = []
                for inp in ordinary_inputs:
                    r1 = _guarded_probe(inp)
                    r2 = _guarded_probe(inp, use_cache=False)
                    if not r1.get("ok") or not r2.get("ok") or "row" not in r1 or "row" not in r2:
                        return None, "ordinary_probe_failed"
                    if r1["row"]["outcome"] != r2["row"]["outcome"]:
                        return None, "ordinary_non_deterministic"
                    ordinary_obs.append(r1["row"])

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
                # Re-verify determinism once more with explicit use_cache=False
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
        assert_disjoint([r["input"] for r in ordinary_obs + b3_obs], eval_inputs, label=f"v4:{task['id']}:B3")
        assert_disjoint([r["input"] for r in ordinary_obs + rs_obs], eval_inputs, label=f"v4:{task['id']}:RS")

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
        "mutationSurvived": bool(audit["mutationSurvived"]),
        **({"survivedMutantKind": audit.get("survivedMutantKind")} if audit.get("survivedMutantKind") else {}),
    }
    preflight_record = {
        "id": task["id"],
        "category": task["category"],
        "cohort": task["cohort"],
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


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-new-harvest", action="store_true")
    ap.add_argument("--refresh-preflight", action="store_true")
    args = ap.parse_args()

    V4_DIR.mkdir(parents=True, exist_ok=True)
    V4_SOURCES.mkdir(parents=True, exist_ok=True)

    exclude_s3 = _load_study3_python_exclusions()

    cached_audit: dict[str, Any] = {}
    for ac_p in (V2_AUDIT_CACHE, V3_AUDIT_CACHE, V4_AUDIT_CACHE):
        if ac_p.is_file():
            cached_audit.update(json.loads(ac_p.read_text(encoding="utf-8")))

    if not args.skip_new_harvest:
        _harvest_v4_repos(exclude_s3, cached_audit, workers=args.workers)

    pool, fallback_pool, gather_stats = _gather_candidate_pool(exclude_s3)
    print(
        f"[gather] Eligible static v4 pool: {len(pool)} (fallback cb=5 pool={len(fallback_pool)}) | stats={gather_stats}",
        flush=True,
    )

    def _run_audit_batch(items: list[dict[str, Any]], label: str) -> tuple[list[dict[str, Any]], Counter[str]]:
        print(f"[{label}] Auditing {len(items)} candidates (0 LLM calls, workers={args.workers})...", flush=True)
        passed: list[dict[str, Any]] = []
        rej: Counter[str] = Counter()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_audit_one_candidate, cand, cached_audit): cand for cand in items}
            done = 0
            for fut in as_completed(futs):
                cand = futs[fut]
                done += 1
                try:
                    ares = fut.result()
                except Exception as exc:
                    rej[f"error:{type(exc).__name__}"] += 1
                    continue
                cached_audit[cand["id"]] = ares
                fd = str(ares.get("failDetail") or "")
                if fd.startswith("spec_extract_failed") or not ares.get("specExtractOk", True):
                    rej["spec_extract_failed"] += 1
                elif ares.get("ruleCount", 0) < 2 or fd == "too_few_rules":
                    rej["too_few_rules"] += 1
                elif not ares.get("pytestOk"):
                    rej["pytest_failed"] += 1
                elif not ares.get("seedsDeterministic"):
                    rej["seeds_non_deterministic_or_all_exc"] += 1
                else:
                    copied = dict(cand)
                    copied["_audit"] = ares
                    cov = float(copied.get("nativeBranchCoveragePct", 100.0))
                    mut = bool(ares["mutationSurvived"])
                    copied["_isBlindSpot"] = mut or cov < 85.0
                    copied["_isControl"] = (not mut) and cov >= 90.0
                    passed.append(copied)
                if done % 25 == 0 or done == len(items):
                    context.atomic_json(V4_AUDIT_CACHE, cached_audit)
                    print(
                        f"  [{label} {done}/{len(items)}] passed={len(passed)} rejects={dict(rej)}",
                        flush=True,
                    )
        context.atomic_json(V4_AUDIT_CACHE, cached_audit)
        return passed, rej

    audited_strict, reject_audit = _run_audit_batch(pool, "audit")

    fam_counts = {f: sum(1 for c in audited_strict if c["elig"][f]) for f in oracle.STUDY2_V4_CATEGORIES}
    mut_count = sum(1 for c in audited_strict if c["_audit"].get("mutationSurvived"))
    fam_bs = {
        f: sum(
            1
            for c in audited_strict
            if c["elig"][f]
            and (c["_audit"]["mutationSurvived"] or float(c.get("nativeBranchCoveragePct", 100.0)) < 85.0)
        )
        for f in oracle.STUDY2_V4_CATEGORIES
    }
    print(
        f"[audit] Strict cb>=6 deterministic pool: {len(audited_strict)} (mutSurvived={mut_count}) | "
        f"by_family={fam_counts} | blind_spot={fam_bs} | rejects={dict(reject_audit)}",
        flush=True,
    )

    audited_fb: list[dict[str, Any]] = []
    if len(audited_strict) < 100 and fallback_pool:
        audited_fb, rej_fb = _run_audit_batch(fallback_pool, "audit-fallback-cb5")
        reject_audit.update({f"fb5_{k}": v for k, v in rej_fb.items()})
    audited = audited_strict + audited_fb

    # Refresh exact AST metrics (specifically ifNestingDepth) across all audited tasks
    for c in audited:
        c["metrics"] = _refresh_ast_metrics(c)
        c["elig"] = _passes_fallback_cb5_floor(c["metrics"]) if c.get("_isFallbackCb5") else _passes_static_v4_floor(c["metrics"])
    nga_ifd2_cnt = sum(1 for c in audited if c["elig"]["normalize_guard_algebra"])
    if nga_ifd2_cnt < TARGET_PER_FAMILY:
        for c in audited:
            if not c.get("_isFallbackCb5"):
                c["elig"] = _passes_static_v4_floor(c["metrics"], allow_max_depth_fallback=True)
    print(f"[metrics] Refreshed ifNestingDepth across {len(audited)} audited tasks (normalize_guard_algebra ifd>=2 count={nga_ifd2_cnt})", flush=True)

    selected, reserves, strat_summary = _select_v4_ordered(audited)
    print(f"[select] Preview: {json.dumps(strat_summary, indent=2)}", flush=True)

    if args.audit_only or not args.build:
        return 0

    for fam in oracle.STUDY2_V4_CATEGORIES:
        if strat_summary["perFamily"].get(fam, 0) < TARGET_PER_FAMILY:
            print(
                f"ERROR: Family {fam} has too few tasks ({strat_summary['perFamily'].get(fam, 0)} vs {TARGET_PER_FAMILY}).",
                flush=True,
            )
            return 2

    print(f"[preflight] Building deterministic 32/32 zero-leakage preflight for {len(selected)} tasks...", flush=True)
    built_by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in oracle.STUDY2_V4_CATEGORIES}
    pf_rejects: Counter[str] = Counter()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_build_preflight_one, t, refresh_preflight=args.refresh_preflight): t for t in selected}
        for done_idx, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            res = fut.result()
            if isinstance(res, tuple):
                pf_rejects[str(res[1]).split(":", 1)[0]] += 1
                print(f"  [preflight] dropped {t['id']} ({t['category']}): {res[1]}", flush=True)
            else:
                built_by_fam[t["category"]].append(res)
            if done_idx % 5 == 0 or done_idx >= len(selected) - 10 or done_idx == len(selected):
                print(f"  [preflight {done_idx}/{len(selected)}] {t['id']} ({t['category']})", flush=True)

    used_ids = {rec["manifest"]["id"] for recs in built_by_fam.values() for rec in recs}
    repo_used = Counter(rec["manifest"]["repo"] for recs in built_by_fam.values() for rec in recs)

    def _backfill_from(pool_list: list[dict[str, Any]], label_tag: str) -> int:
        added = 0
        for fam in oracle.STUDY2_V4_CATEGORIES:
            if len(built_by_fam[fam]) >= TARGET_PER_FAMILY:
                continue
            bs_count = sum(1 for rec in built_by_fam[fam] if rec["manifest"]["cohort"] == "blind_spot")
            res_cands = [
                c
                for c in pool_list
                if c["id"] not in used_ids
                and c["elig"][fam]
                and repo_used[c["repo"]] < MAX_REPO_TASKS
            ]
            res_cands.sort(
                key=lambda c: (
                    1 if c.get("_isFallbackCb5") else 0,
                    0 if c["_audit"]["mutationSurvived"] else 1,
                    0 if (bs_count < BLIND_SPOT_QUOTA and c["_isBlindSpot"]) or (bs_count >= BLIND_SPOT_QUOTA and c["_isControl"]) else 1,
                    -c["metrics"]["conditionalBranches"],
                    c["id"],
                )
            )
            for rc in res_cands:
                if len(built_by_fam[fam]) >= TARGET_PER_FAMILY:
                    break
                cand = copy.deepcopy(rc)
                cand["category"] = fam
                cand["cohort"] = "blind_spot" if cand["_isBlindSpot"] else "high_cov_control"
                cand["destination"] = cand["source"]
                cand["target"] = cand["entry"]
                cand["instruction"] = _build_v4_instruction(cand)
                out = _build_preflight_one(cand, refresh_preflight=args.refresh_preflight)
                if isinstance(out, tuple):
                    pf_rejects[str(out[1]).split(":", 1)[0]] += 1
                    continue
                used_ids.add(cand["id"])
                repo_used[cand["repo"]] += 1
                built_by_fam[fam].append(out)
                added += 1
                if cand["cohort"] == "blind_spot":
                    bs_count += 1
                print(
                    f"  [backfill:{label_tag}] {fam}: promoted {cand['id']} ({cand['cohort']}) -> {len(built_by_fam[fam])}/{TARGET_PER_FAMILY}",
                    flush=True,
                )
        return added

    _backfill_from(reserves, "reserves")

    for fam in oracle.STUDY2_V4_CATEGORIES:
        if len(built_by_fam[fam]) < TARGET_PER_FAMILY:
            print(
                f"ERROR: Post-preflight shortfall in {fam}: {len(built_by_fam[fam])}/{TARGET_PER_FAMILY}",
                flush=True,
            )
            return 2

    ordered: list[dict[str, Any]] = []
    for fam in oracle.STUDY2_V4_CATEGORIES:
        built_by_fam[fam].sort(key=lambda rec: rec["manifest"]["id"])
        ordered.extend(built_by_fam[fam][:TARGET_PER_FAMILY])

    manifest_tasks = [r["manifest"] for r in ordered]
    preflight_cases = [r["preflight"] for r in ordered]

    cat_counts = Counter(m["category"] for m in manifest_tasks)
    cohort_counts = Counter(m["cohort"] for m in manifest_tasks)
    cov_bins = Counter(m["coverageBin"] for m in manifest_tasks)
    eval_lens = [len(c["evalObs"]) for c in preflight_cases]
    rs_lens = [len(c["rsExtraObs"]) for c in preflight_cases]
    b3_lens = [len(c["b3ExtraObs"]) for c in preflight_cases]
    mut_selected = sum(1 for m in manifest_tasks if m.get("mutationSurvived"))
    fallback_cb5_used = sum(
        1 for m in manifest_tasks if int((m.get("metrics") or {}).get("conditionalBranches", 0)) < 6
    )
    mean_rcov = round(sum(c["synthStats"]["rule_coverage_pct"] for c in preflight_cases) / max(1, len(preflight_cases)), 2)

    manifest_doc = {
        "benchmark": "study2-v4-logicrestruct90",
        "totalTasks": len(manifest_tasks),
        "categories": dict(cat_counts),
        "cohorts": dict(cohort_counts),
        "cohortsByCategory": {
            f: dict(Counter(m["cohort"] for m in manifest_tasks if m["category"] == f))
            for f in oracle.STUDY2_V4_CATEGORIES
        },
        "coverageBins": dict(cov_bins),
        "distinctRepos": len({m["repo"] for m in manifest_tasks}),
        "mutationSurvivedCount": mut_selected,
        "fallbackCb5Used": fallback_cb5_used,
        "tasks": manifest_tasks,
    }
    preflight_doc = {
        "benchmark": "study2-v4-logicrestruct90",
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
        "coverageBins": dict(cov_bins),
        "cases": preflight_cases,
    }
    funnel_doc = {
        "benchmark": "study2-v4-logicrestruct90",
        "generatedWithLLM": False,
        "gatherStats": gather_stats,
        "auditRejects": dict(reject_audit),
        "auditedDeterministicPool": len(audited),
        "familyEligibility": fam_counts,
        "familyBlindSpotEligibility": fam_bs,
        "selectionSummary": strat_summary,
        "preflightRejects": dict(pf_rejects),
        "fallbackCb5Used": fallback_cb5_used,
        "finalCounts": {
            "totalTasks": len(manifest_tasks),
            "categories": dict(cat_counts),
            "cohortsByCategory": manifest_doc["cohortsByCategory"],
            "coverageBins": dict(cov_bins),
            "distinctRepos": manifest_doc["distinctRepos"],
            "mutationSurvivedCount": mut_selected,
            "fallbackCb5Used": fallback_cb5_used,
            "meanRuleCoveragePct": mean_rcov,
            "minEvalObs": preflight_doc["minEvalObs"],
            "medianEvalObs": preflight_doc["medianEvalObs"],
            "zeroInputTasks": preflight_doc["zeroInputTasks"],
        },
    }

    context.atomic_json(V4_DIR / "manifest.json", manifest_doc)
    context.atomic_json(V4_DIR / "preflight.json", preflight_doc)
    context.atomic_json(V4_DIR / "funnel.json", funnel_doc)
    print("\nDONE Study 2 v4 build:", json.dumps(funnel_doc["finalCounts"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
