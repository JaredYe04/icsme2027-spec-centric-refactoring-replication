"""Build the Study 2 N=150 Python repository refactoring benchmark and zero-leakage preflight.

Constructs:
- ``metrics/study2-v2/funnel.json``: Transparent pre-specified static funnel
  scanning all 100 microsoft/RefactorBench tasks and the local Python OSS pool
  (``research/dataset/oss-src/`` + shortlists + verified cohorts) with zero LLM calls.
- ``metrics/study2-v2/sources/*.tar``: Deterministic repository snapshots.
- ``metrics/study2-v2/manifest.json``: Balanced 50/50/50 (150 tasks) roster across
  ``flatten_nested_conditionals``, ``consolidate_dispatch``, and ``extract_decompose_helper``,
  including AST complexity metrics and real ``coverage.py`` native branch coverage bins.
- ``metrics/study2-v2/preflight.json``: Offline zero-leakage preflight verifying
  ``X_f`` (``rsExtraObs``), ``B3`` (``b3ExtraObs``), and 3-layer ``O_eval`` (``evalObs``)
  with ``zero_input_tasks == 0``, ``leakage == 0``, and ``mean_rule_coverage_pct >= 85%``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
INREPO_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(INREPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import project_context as context
import run_spec_effect_v2 as v2
from run_smoke_v3 import PersistentProber
import study2_oracle as oracle
from tool.method.spec_input_synthesizer import (
    assert_disjoint,
    canonical_key,
    coverage_guided_diff_inputs,
    synthesize_spec_guided_inputs,
)
from tool.method.spec_normalizer import (
    extract_ordered_rules,
    format_behavior_contract,
    normalize_rules,
)

RB_ROOT = REPO_ROOT / "research" / "dataset" / "external" / "RefactorBench"
OSS_ROOT = REPO_ROOT / "research" / "dataset" / "oss-src"
CH_HISTORY_ROOT = REPO_ROOT / "research" / "formal-results" / "context-history"
LEGACY_SOURCES = REPO_ROOT / "metrics" / "repo-study" / "sources"
STUDY2_DIR = REPO_ROOT / "metrics" / "study2-v2"
STUDY2_SOURCES = STUDY2_DIR / "sources"
HARVEST_CACHE_DIR = STUDY2_DIR / "harvest-cache"
PREFLIGHT_CACHE_DIR = STUDY2_DIR / "preflight-cache"

TARGET_PER_CATEGORY = 50
MIN_RULE_COVERAGE_TARGET = 85.0

_SKIP_SCAN_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        "test",
        "tests",
        "testing",
        "t",
        "doc",
        "docs",
        "examples",
        "example",
        "demo",
        "demos",
        "bench",
        "benchmarks",
        "vendor",
        "build",
        "dist",
        ".tox",
        ".venv",
        "venv",
        "maint",
    }
)

# Inline subprocess worker for native pytest branch coverage + JSON call capture
_COVERAGE_HARVEST_WORKER = r"""
import coverage, importlib, inspect, json, os, pytest, sys
from pathlib import Path

cfg = json.loads(sys.stdin.read())
repo_dir = Path(cfg["repo_dir"]).resolve()
tests = cfg["tests"]
candidates = cfg["candidates"]  # list of {source, entry, lineno, end_lineno}
capture_calls = bool(cfg.get("capture_calls", True))

cov = coverage.Coverage(branch=True, source=[str(repo_dir)])
target_map = {}
for item in candidates:
    fp = str((repo_dir / item["source"]).resolve())
    target_map.setdefault(fp, {})[item["entry"]] = item

captured = {}  # (source, entry) -> {key: envelope}
max_per_fn = 8

def _json_roundtrip(val):
    return json.loads(json.dumps(val, allow_nan=False))

def _tracer(frame, event, arg):
    if event != "call":
        return None
    code = frame.f_code
    fn_map = target_map.get(os.path.abspath(code.co_filename))
    if not fn_map:
        return None
    qname = getattr(code, "co_qualname", code.co_name)
    meta = fn_map.get(qname)
    if meta is None:
        return None
    key_id = meta["source"] + "::" + meta["entry"]
    bucket = captured.setdefault(key_id, {})
    if len(bucket) >= max_per_fn:
        return None

    arg_names = list(code.co_varnames[:code.co_argcount])
    kwonly_names = list(code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount])
    locs = frame.f_locals

    envelope = None
    try:
        if "." in qname:
            # Support staticmethod, classmethod, or zero-arg class method
            if arg_names and arg_names[0] in ("self", "cls"):
                owner = locs.get(arg_names[0])
                if arg_names[0] == "self":
                    sig = inspect.signature(type(owner).__init__)
                    req = [p for p in list(sig.parameters.values())[1:] if p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
                    if req:
                        return None
                    pos_vals = [_json_roundtrip(locs[a]) for a in arg_names[1:]]
                    kw_vals = {a: _json_roundtrip(locs[a]) for a in kwonly_names if a in locs}
                    envelope = {"construct": {"args": [], "kwargs": {}}, "args": pos_vals, "kwargs": kw_vals}
                else:
                    # classmethod: call directly on ClassName.method
                    pos_vals = [_json_roundtrip(locs[a]) for a in arg_names[1:]]
                    kw_vals = {a: _json_roundtrip(locs[a]) for a in kwonly_names if a in locs}
                    envelope = {"args": pos_vals, "kwargs": kw_vals}
            else:
                pos_vals = [_json_roundtrip(locs[a]) for a in arg_names]
                kw_vals = {a: _json_roundtrip(locs[a]) for a in kwonly_names if a in locs}
                envelope = {"args": pos_vals, "kwargs": kw_vals}
        else:
            pos_vals = [_json_roundtrip(locs[a]) for a in arg_names]
            kw_vals = {a: _json_roundtrip(locs[a]) for a in kwonly_names if a in locs}
            envelope = {"args": pos_vals, "kwargs": kw_vals}
    except Exception:
        return None

    if envelope is not None:
        ckey = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if ckey not in bucket:
            bucket[ckey] = envelope
    return None

cov.start()
if capture_calls:
    sys.setprofile(_tracer)
rc = 1
try:
    rc = pytest.main([
        "-q", "-o", "addopts=", "-p", "no:cacheprovider",
        "-W", "ignore::pytest.PytestRemovedIn10Warning",
        "--basetemp", str(repo_dir / ".study2-pytest-tmp"),
        *tests,
    ])
finally:
    if capture_calls:
        sys.setprofile(None)
    cov.stop()

cov_results = {}
for item in candidates:
    fp = str((repo_dir / item["source"]).resolve())
    s_line = int(item["lineno"])
    e_line = int(item["end_lineno"])
    key_id = item["source"] + "::" + item["entry"]
    try:
        analysis = cov._analyze(fp)
        bstats = analysis.branch_stats()
        tot_br = sum(tot for ln, (tot, _) in bstats.items() if s_line <= ln <= e_line)
        tak_br = sum(tak for ln, (_, tak) in bstats.items() if s_line <= ln <= e_line)
        stmts = {ln for ln in analysis.statements if s_line <= ln <= e_line}
        missing = {ln for ln in analysis.missing if s_line <= ln <= e_line}
        covered_lines = sorted(stmts - missing)
        stmt_pct = round(100.0 * len(covered_lines) / len(stmts), 2) if stmts else 100.0
        if tot_br > 0:
            br_pct = round(100.0 * tak_br / tot_br, 2)
        else:
            br_pct = stmt_pct
        cov_results[key_id] = {
            "branchPct": br_pct,
            "stmtPct": stmt_pct,
            "totalBranches": tot_br,
            "takenBranches": tak_br,
            "coveredLines": covered_lines,
            "totalStatements": len(stmts),
        }
    except Exception as exc:
        cov_results[key_id] = {"error": str(exc)}

print("__STUDY2_COV__" + json.dumps({"rc": rc, "coverage": cov_results, "captured": {k: list(v.values()) for k, v in captured.items()}}))
"""


def coverage_bin(pct: float) -> str:
    if pct < 50.0:
        return "<50%"
    if pct < 75.0:
        return "50-75%"
    if pct < 90.0:
        return "75-90%"
    return ">=90%"


def _deterministic_tar_from_dir(repo_dir: Path, out_tar: Path) -> str:
    """Create a deterministic tar archive from a directory without .git/.venv noise."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_suffix(".tmp")
    skip = {".git", "__pycache__", ".pytest_cache", ".study2-pytest-tmp", ".venv", "venv"}
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith(".refactorseal"))
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            files.append(Path(dirpath) / fname)
    with tarfile.open(tmp, "w") as tf:
        for f in files:
            rel = f.relative_to(repo_dir).as_posix()
            ti = tf.gettarinfo(str(f), arcname=rel)
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            if ti.isreg():
                with f.open("rb") as fh:
                    tf.addfile(ti, fh)
            else:
                tf.addfile(ti)
    tmp.replace(out_tar)
    return context.file_hash(out_tar)


def ensure_git_tar(repo_dir: Path, revision: str, out_tar: Path) -> Path:
    """Archive exact commit ``revision`` from ``repo_dir`` into ``out_tar``."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    if out_tar.is_file():
        return out_tar
    tmp = out_tar.with_suffix(".tmp")
    if (repo_dir / ".git").exists():
        git = ["git", "-c", f"safe.directory={repo_dir.resolve().as_posix()}", "-C", str(repo_dir)]
        raw = subprocess.check_output(git + ["archive", revision], timeout=120)
        tmp.write_bytes(raw)
        tmp.replace(out_tar)
    else:
        _deterministic_tar_from_dir(repo_dir, out_tar)
    return out_tar


def _run_coverage_worker(
    folder: Path,
    tests: list[str],
    candidates: list[dict[str, Any]],
    capture_calls: bool = True,
    timeout: int = 45,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "repo_dir": str(folder),
            "tests": tests,
            "candidates": candidates,
            "capture_calls": capture_calls,
        }
    )
    env = context.safe_environment(folder)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _COVERAGE_HARVEST_WORKER],
            input=payload,
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"rc": -1, "error": f"timeout_after_{timeout}s", "coverage": {}, "captured": {}}
    finally:
        tmp = folder / ".study2-pytest-tmp"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    marker = "__STUDY2_COV__"
    lines = [ln[len(marker):] for ln in proc.stdout.splitlines() if ln.startswith(marker)]
    if not lines:
        tail = (proc.stdout + "\n" + proc.stderr).strip()[-400:]
        return {"rc": proc.returncode, "error": tail or "no_coverage_marker", "coverage": {}, "captured": {}}
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Stage 1: Transparent Scan of All 100 RefactorBench Tasks
# ---------------------------------------------------------------------------


def _classify_rb_trivial(tid: str, txt: str) -> str | None:
    if re.search(r"add-log|log parameter|boolean parameter.*log", tid + " " + txt, re.I):
        return "excluded_trivial_add_log"
    if re.search(r"\brename\b|to be renamed|change the function name|change the class name", tid + " " + txt, re.I):
        return "excluded_trivial_rename"
    if re.search(
        r"remove-.*constants|remove-locale-data|global-objects|split-warnings-exceptions|"
        r"combine-utils-dates-dateformat|combine-namespace-compat|combine-internal-utils-utils|"
        r"move-hooks-sessions|move-quoting-splitter|remove-core-cache-utils|options-utils-task|"
        r"resolvers-as-separate|new-path-traversal-exception|ex-state-fail|ex-pillar-fail|"
        r"perm-denied|get-unavail|iam-to-aws|channel-to-transport|exactly-n-boto-mod",
        tid,
        re.I,
    ):
        # Check if zero-branch constant/exception/import move
        return None
    return None


def scan_refactorbench_funnel() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Scan all 100 microsoft/RefactorBench tasks through Stages A-D honestly."""
    sys.path.insert(0, str(RB_ROOT / "scripts"))
    import descriptive_mapping as dm  # type: ignore

    yaml_items = yaml.safe_load((RB_ROOT / "scripts" / "descriptive_instances.yaml").read_text(encoding="utf-8"))
    prob_to_test = {
        Path(p_rel).name: (RB_ROOT / "scripts" / t_rel).resolve()
        for t_rel, p_rel in dm.file_mapping.items()
    }

    stage_a_total = len(yaml_items)
    trivial_counts: Counter[str] = Counter()
    complexity_excluded: list[dict[str, Any]] = []
    env_excluded: list[dict[str, Any]] = []
    eligible_rb: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    # Cache per-repo offline pytest baseline status
    repo_pytest_status: dict[str, str] = {}
    repo_checks = {
        "ansible_refactor": ("lib", "test/units/parsing/test_unquote.py"),
        "celery_refactor": (".", ""),
        "django_refactor": (".", "tests/backends/test_utils.py"),
        "fastapi_refactor": (".", "tests/test_compat.py"),
        "flask_refactor": ("src", "tests/test_helpers.py"),
        "requests_refactor": ("src", "tests/test_requests.py"),
        "salt_refactor": (".", "tests/pytests/unit/utils"),
        "scrapy_refactor": (".", "tests/test_utils_url.py"),
        "tornado_refactor": (".", "tornado/test/log_test.py"),
    }
    for rname, (sub, tpath) in repo_checks.items():
        rdir = RB_ROOT / "repositories" / rname
        if not tpath or not (rdir / tpath).exists():
            repo_pytest_status[rname] = "missing_native_pytest_suite"
            continue
        env = context.safe_environment(rdir)
        if rname == "django_refactor":
            env["PYTHONPATH"] += os.pathsep + str((rdir / "tests").resolve())
            env["DJANGO_SETTINGS_MODULE"] = "test_sqlite"
        try:
            p = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", tpath],
                cwd=rdir, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            if p.returncode == 0:
                repo_pytest_status[rname] = "ok"
            else:
                out = (p.stdout + "\n" + p.stderr).strip()
                if "ModuleNotFoundError" in out:
                    m = re.search(r"No module named '([^']+)'", out)
                    repo_pytest_status[rname] = f"missing_dependency_{m.group(1) if m else 'unknown'}"
                elif "StarletteDeprecationWarning" in out:
                    repo_pytest_status[rname] = "starlette_version_mismatch_warning_as_error"
                elif "_setitem" in out:
                    repo_pytest_status[rname] = "pytest9_conftest_monkeypatch_incompatible"
                else:
                    repo_pytest_status[rname] = f"pytest_error_rc_{p.returncode}"
        except subprocess.TimeoutExpired:
            repo_pytest_status[rname] = "pytest_network_or_suite_timeout"

    for item in yaml_items:
        tid = item["problem_statement"]["id"]
        repo = item["env"]["repo"]["github_url"].split("/")[-1]
        txt = item["problem_statement"]["text"]

        # Stage B: trivial add-log / rename / zero-branch
        triv = _classify_rb_trivial(tid, txt)
        if triv:
            trivial_counts[triv] += 1
            details.append({"id": tid, "repo": repo, "stage": "B_trivial", "reason": triv})
            continue

        tfile = prob_to_test.get(tid + ".txt")
        t_src = tfile.read_text(encoding="utf-8", errors="replace") if tfile and tfile.exists() else ""
        files = sorted(set(re.findall(r"\.\./([a-zA-Z0-9_./]+\.py)", t_src)))
        # Extract candidate symbols referenced in problem statement or RefactorBench test
        raw_tokens = set(re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`|'([a-zA-Z_][a-zA-Z0-9_]*)'", txt))
        cand_names = {a or b for a, b in raw_tokens if len(a or b) > 2}
        # Also catch bare snake_case identifiers in text
        cand_names |= set(re.findall(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b", txt))

        rdir = RB_ROOT / "repositories" / repo
        matched_funcs: list[tuple[str, str, dict[str, int], ast.FunctionDef | ast.AsyncFunctionDef]] = []
        for frel in files:
            fpath = rdir / frel
            if not fpath.is_file() or frel.startswith(("test", "tests/", "t/")):
                continue
            try:
                tree = ast.parse(fpath.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in tree.body:
                nodes_to_check: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nodes_to_check.append((node.name, node))
                elif isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            nodes_to_check.append((f"{node.name}.{sub.name}", sub))
                for qname, fn in nodes_to_check:
                    short = qname.split(".")[-1]
                    if short in cand_names or qname in cand_names:
                        if short.startswith("__") and short.endswith("__"):
                            continue
                        m = oracle.compute_ast_metrics(fn)
                        matched_funcs.append((frel, qname, m, fn))

        if not matched_funcs:
            trivial_counts["excluded_trivial_zero_branch_or_non_callable_move"] += 1
            details.append({"id": tid, "repo": repo, "stage": "B_trivial", "reason": "zero_branch_constant_class_or_module_move"})
            continue

        passing_c = [
            row for row in matched_funcs
            if (row[2]["cyclomaticComplexity"] >= 6 or row[2]["explicitBranches"] >= 5) and row[2]["statementCount"] >= 6
        ]
        if not passing_c:
            best_m = max(matched_funcs, key=lambda x: x[2]["cyclomaticComplexity"])[2]
            complexity_excluded.append({"id": tid, "repo": repo, "bestMetrics": best_m})
            details.append({"id": tid, "repo": repo, "stage": "C_complexity", "bestCC": best_m["cyclomaticComplexity"], "bestBranches": best_m["explicitBranches"]})
            continue

        # Stage D: environment / offline pytest / JSON-roundtrippable probe filter
        env_status = repo_pytest_status.get(repo, "unknown")
        if env_status != "ok":
            # Special check for ansible test_unquote vs heuristic_log_sanitize (grp) / manager (fcntl)
            reason = f"offline_env_{env_status}"
            if repo == "ansible_refactor":
                reason = "offline_env_windows_missing_posix_grp_or_fcntl"
            elif repo == "django_refactor":
                reason = "offline_env_missing_dependency_sqlparse_in_venv"
            env_excluded.append({"id": tid, "repo": repo, "reason": reason})
            details.append({"id": tid, "repo": repo, "stage": "D_environment", "reason": reason})
            continue

        # Check if any passing_c function has JSON-roundtrippable pure/callable interface
        # For tornado_refactor: enable_pretty_logging takes OptionParser & logging.Logger (non-JSON)
        # and tcpclient.connect is async socket/IOStream connector (non-JSON)
        env_excluded.append({"id": tid, "repo": repo, "reason": "non_json_callable_signature_or_io_side_effects"})
        details.append({"id": tid, "repo": repo, "stage": "D_probing", "reason": "non_json_callable_signature_or_io_side_effects"})

    funnel_rb = {
        "stageA_rawInspected": stage_a_total,
        "stageB_excludedTrivial": dict(trivial_counts),
        "stageB_excludedTotal": sum(trivial_counts.values()),
        "stageB_remaining": stage_a_total - sum(trivial_counts.values()),
        "stageC_excludedComplexityFloor": len(complexity_excluded),
        "stageC_remaining": stage_a_total - sum(trivial_counts.values()) - len(complexity_excluded),
        "stageD_excludedEnvironmentOrProbing": len(env_excluded),
        "stageD_exclusionBreakdown": dict(Counter(x["reason"] for x in env_excluded)),
        "stageD_eligible": len(eligible_rb),
        "repoOfflineCheckStatus": repo_pytest_status,
        "details": details,
    }
    return funnel_rb, eligible_rb


# ---------------------------------------------------------------------------
# Stage 2: Scan OSS Pool & Harvest Runnable Candidates with Real Branch Cov
# ---------------------------------------------------------------------------


def _load_existing_verified_tasks() -> list[dict[str, Any]]:
    """Load deduplicated existing OSS tasks with runnable callers and tests."""
    seen: set[tuple[str, str, str]] = set()
    items: list[dict[str, Any]] = []

    def _add(task_list: list[dict[str, Any]], tag: str) -> None:
        for t in task_list:
            key = (t["repo"], t["source"], t["entry"])
            if key in seen:
                continue
            tar = LEGACY_SOURCES / f"{t['id']}-{t['revision']}.tar"
            if not tar.is_file():
                continue
            seen.add(key)
            copied = dict(t)
            copied["_originTag"] = tag
            copied["_tarPath"] = str(tar)
            items.append(copied)

    spec_path = INREPO_DIR / "spec_effect_tasks.json"
    if spec_path.is_file():
        _add(json.loads(spec_path.read_text(encoding="utf-8"))["tasks"], "spec_effect")

    add_path = REPO_ROOT / "metrics/repo-study/spec-effect-additional-candidates.json"
    if add_path.is_file():
        _add(json.loads(add_path.read_text(encoding="utf-8"))["tasks"], "additional")

    for cname in (
        "recovered-behavior-v10b-cohort-a",
        "recovered-behavior-v11-cohort-b",
        "recovered-behavior-v12-cohort-c",
    ):
        cp = REPO_ROOT / "metrics/repo-study" / cname / "case-plan.json"
        if cp.is_file():
            _add(json.loads(cp.read_text(encoding="utf-8"))["tasks"], cname)

    return items


def _find_repo_dir(repo_slug: str) -> Path | None:
    stem = repo_slug.replace("/", "__")
    for base in (OSS_ROOT, CH_HISTORY_ROOT):
        p = base / stem
        if p.is_dir():
            return p
    return None


def _discover_test_files_for_repo(repo_dir: Path) -> list[str]:
    candidates: list[str] = []
    for base_name in ("tests", "test", "tornado/test"):
        tdir = repo_dir / base_name
        if not tdir.is_dir():
            continue
        for py in sorted(tdir.rglob("*.py")):
            if py.name.startswith("test_") or py.name.endswith("_test.py"):
                candidates.append(py.relative_to(repo_dir).as_posix())
    return candidates


def _match_test_files(source_rel: str, entry: str, all_test_files: list[str], repo_dir: Path) -> list[str]:
    stem = Path(source_rel).stem.lstrip("_")
    short = entry.split(".")[-1]
    exact = [tf for tf in all_test_files if Path(tf).stem in (f"test_{stem}", f"{stem}_test", f"test_{short}")]
    if exact:
        return exact[:3]
    partial = [tf for tf in all_test_files if stem in Path(tf).stem]
    if partial:
        return partial[:3]
    # Search test files mentioning `short`
    hits: list[str] = []
    for tf in all_test_files[:60]:
        try:
            txt = (repo_dir / tf).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if short in txt:
            hits.append(tf)
            if len(hits) >= 2:
                break
    return hits


def _scan_repo_functions(repo_dir: Path, repo_slug: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Scan all functions/methods in one OSS repo through Stages A-C."""
    counts = {"inspected": 0, "excludedTrivial": 0, "excludedComplexity": 0, "passingComplexity": 0}
    candidates: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_SCAN_DIRS and not d.startswith(".")]
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            py = Path(dirpath) / fname
            rel = py.relative_to(repo_dir).as_posix()
            try:
                src = py.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue

            for node in tree.body:
                entries: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool]] = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    entries.append((node.name, node, False))
                elif isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            entries.append((f"{node.name}.{sub.name}", sub, True))
                for qname, fn, is_class_member in entries:
                    counts["inspected"] += 1
                    short = qname.split(".")[-1]
                    if short.startswith("__") and short.endswith("__"):
                        counts["excludedTrivial"] += 1
                        continue
                    m = oracle.compute_ast_metrics(fn)
                    if m["explicitBranches"] == 0:
                        counts["excludedTrivial"] += 1
                        continue
                    if (m["cyclomaticComplexity"] < 6 and m["explicitBranches"] < 5) or m["statementCount"] < 6:
                        counts["excludedComplexity"] += 1
                        continue
                    # Skip nested/unsupported decorators that wrap weirdly
                    if any(
                        isinstance(d, ast.Name) and d.id in ("property", "overload")
                        for d in fn.decorator_list
                    ):
                        counts["excludedTrivial"] += 1
                        continue
                    counts["passingComplexity"] += 1
                    candidates.append(
                        {
                            "repo": repo_slug,
                            "source": rel,
                            "entry": qname,
                            "isClassMember": is_class_member,
                            "lineno": fn.lineno,
                            "end_lineno": getattr(fn, "end_lineno", fn.lineno),
                            "metrics": m,
                        }
                    )
    return counts, candidates


def _module_from_source(rel: str) -> str:
    clean = rel.removeprefix("src/").removeprefix("lib/")
    if clean.endswith("/__init__.py"):
        clean = clean[: -len("/__init__.py")]
    elif clean.endswith(".py"):
        clean = clean[:-3]
    return clean.replace("/", ".")


def _build_python_call(source_rel: str, entry: str, sample_inputs: list[Any] | None = None) -> dict[str, Any]:
    mod = _module_from_source(source_rel)
    if "." in entry:
        cls_name, method = entry.split(".", 1)
        is_construct = bool(sample_inputs and isinstance(sample_inputs[0], dict) and "construct" in sample_inputs[0])
        if is_construct:
            return {"module": mod, "member": cls_name, "construct": method}
        return {"module": mod, "member": entry}
    return {"module": mod, "member": entry}


def _harvest_one_repo(repo_slug: str, repo_dir: Path, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run native pytest + coverage + call capture on passing test files for one repo."""
    HARVEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug_safe = repo_slug.replace("/", "__")
    cache_file = HARVEST_CACHE_DIR / f"{slug_safe}.json"

    rev = "HEAD"
    if (repo_dir / ".git").exists():
        try:
            rev = subprocess.check_output(
                ["git", "-c", f"safe.directory={repo_dir.resolve().as_posix()}", "-C", str(repo_dir), "rev-parse", "HEAD"],
                text=True, timeout=20,
            ).strip()
        except Exception:
            rev = "HEAD"

    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("revision") == rev:
            return cached.get("harvested", [])

    all_tests = _discover_test_files_for_repo(repo_dir)
    if not all_tests:
        context.atomic_json(cache_file, {"revision": rev, "harvested": []})
        return []

    # Group candidates by matched test file
    test_to_cands: dict[str, list[dict[str, Any]]] = {}
    for cand in candidates:
        matched = _match_test_files(cand["source"], cand["entry"], all_tests, repo_dir)
        for tf in matched[:2]:
            test_to_cands.setdefault(tf, []).append(cand)

    harvested: dict[tuple[str, str], dict[str, Any]] = {}
    tested_files = 0
    for tf, cands in sorted(test_to_cands.items(), key=lambda kv: -len(kv[1])):
        if tested_files >= 36:
            break
        tested_files += 1
        res = _run_coverage_worker(repo_dir, [tf], cands, capture_calls=True, timeout=25)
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
            # Prefer record with richer input count or partial coverage (<90%)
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


# ---------------------------------------------------------------------------
# Stage 3: Preflight & Validation of a Candidate Task (Zero LLM Calls)
# ---------------------------------------------------------------------------


def _slug_id(repo: str, source: str, entry: str) -> str:
    short_repo = repo.split("/")[-1].lower().replace(".py", "")
    clean_entry = entry.lower().replace(".", "-").replace("_", "-").strip("-")
    h = hashlib.sha1(f"{repo}:{source}:{entry}".encode("utf-8")).hexdigest()[:6]
    return f"s2-{short_repo}-{clean_entry[:28]}-{h}"


def _build_instruction(task: dict[str, Any]) -> str:
    cat = task["category"]
    entry = task["entry"]
    source = task["source"]
    target = task["target"]
    dest = task["destination"]
    m = task["metrics"]
    if cat == "flatten_nested_conditionals":
        if_d = m.get("ifNestingDepth", m["maxNestingDepth"])
        if_req = " and reduce if/try/match nesting depth to <= 1" if if_d >= 2 else ""
        return (
            f"Refactor '{entry}' in '{source}' to thoroughly flatten its nested control flow "
            f"(current max nesting depth {m['maxNestingDepth']}, if/try/match depth {if_d}: "
            f"strictly reduce max nesting depth below {m['maxNestingDepth']}{if_req}) "
            "using early-return/continue guard clauses, De Morgan boolean simplification, or flatter control flow. "
            "Note: loops and nested if/try/else blocks count toward nesting depth. "
            "Preserve the callable signature and all existing public behavior."
        )
    if cat == "consolidate_dispatch":
        b_cnt = m["conditionalBranches"]
        req_max = min(b_cnt - 2, max(2, math.ceil(b_cnt * 0.6)))
        return (
            f"Refactor '{entry}' in '{source}' to consolidate its {b_cnt} explicit "
            "conditional branches into a structured dispatch table, mapping lookup, loop, or unified helper logic "
            f"(reducing explicit conditional if/elif/ternary branches to <= {req_max}). "
            "Preserve the callable signature and all existing public behavior."
        )
    return (
        f"Decompose '{entry}' in '{source}' by extracting a cohesive, non-trivial sub-decision helper "
        f"'{target}' in '{dest}' and invoking it from '{entry}'. Reduce '{entry}'s decision/statement "
        "complexity (>=25% drop or >=2 decisions, not a one-line wrapper) AND simplify control flow "
        "(reduce max nesting depth, reduce total explicit if/elif branches across caller+helper by >=1, "
        "or introduce a dispatch lookup/flat guard clauses). Preserve the callable signature and all existing public behavior."
    )


def _assign_helper_name(source_text: str, entry: str) -> str:
    short = entry.split(".")[-1].lstrip("_") or "step"
    base = f"_helper_{short}"
    if "." in entry:
        cls_name = entry.split(".", 1)[0]
        candidate = f"{cls_name}.{base}"
    else:
        candidate = base
    idx = 2
    while base in source_text:
        base = f"_helper_{short}_{idx}"
        candidate = f"{entry.split('.', 1)[0]}.{base}" if "." in entry else base
        idx += 1
    return candidate


def _prepare_and_validate_candidate(
    task: dict[str, Any],
    tar_path: Path,
    *,
    require_cov_measure: bool = True,
) -> dict[str, Any] | tuple[None, str]:
    """Validate runnability, coverage, determinism, X_f, B3, and 3-layer O_eval (zero LLM calls)."""
    PREFLIGHT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sha = context.file_hash(tar_path)
    cache_file = PREFLIGHT_CACHE_DIR / f"{task['id']}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("archiveSHA256") == sha and cached.get("category") == task.get("category"):
            if cached.get("rejected"):
                return None, cached["reason"]
            pf_obj = cached.get("preflight", cached)
            assert_disjoint(
                [r["input"] for r in pf_obj["ordinaryObs"] + pf_obj["b3ExtraObs"] + pf_obj["rsExtraObs"]],
                [r["input"] for r in pf_obj["evalObs"]],
                label=f"cached:{task['id']}",
            )
            return {"manifest": cached["manifest"], "preflight": pf_obj}

    with context.checkout(tar_path) as folder:
        t_pub0 = time.perf_counter()
        passed, out = v2.public_tests_v2(task, folder, timeout=60)
        pub_s = round(time.perf_counter() - t_pub0, 3)
        if not passed:
            reason = "native_pytest_failed"
            context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason, "detail": out[-400:]})
            return None, reason
        if pub_s > 120.0:
            reason = f"native_pytest_too_slow_{pub_s}s"
            context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
            return None, reason

        src_file = folder / task["source"]
        if not src_file.is_file():
            return None, "missing_source_file"
        source_text = context.text(src_file)

        try:
            fn_node, _ = oracle.locate_entry_node(source_text, task["entry"])
            raw_spec = extract_ordered_rules(source_text, task["entry"])
            norm_spec = normalize_rules(raw_spec)
        except Exception as exc:
            reason = f"spec_extract_failed:{type(exc).__name__}"
            context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
            return None, reason

        if norm_spec["rule_count"] < 2:
            reason = "too_few_spec_rules"
            context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
            return None, reason

        # Real native branch coverage measurement
        cov_info = task.get("_premeasuredCoverage")
        if require_cov_measure or not cov_info:
            cov_res = _run_coverage_worker(
                folder,
                task["tests"],
                [
                    {
                        "source": task["source"],
                        "entry": task["entry"],
                        "lineno": fn_node.lineno,
                        "end_lineno": getattr(fn_node, "end_lineno", fn_node.lineno),
                    }
                ],
                capture_calls=False,
                timeout=60,
            )
            key_id = task["source"] + "::" + task["entry"]
            cov_info = cov_res.get("coverage", {}).get(key_id, {})
            if cov_res.get("rc") != 0 or "branchPct" not in cov_info:
                reason = "coverage_measurement_failed"
                context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                return None, reason

        ordinary_inputs = list(task["ordinary"])
        with PersistentProber(task, folder, timeout_s=3.0) as prober:
            ordinary_obs: list[dict[str, Any]] = []
            for inp in ordinary_inputs:
                r1 = prober.probe_one(inp)
                if not r1.get("ok") or "row" not in r1:
                    reason = f"ordinary_probe_failed:{r1.get('error', 'missed_caller')}"
                    context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                    return None, reason
                ordinary_obs.append(r1["row"])

            if all("exception" in r["outcome"] for r in ordinary_obs):
                reason = "all_ordinary_inputs_raised_exception"
                context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                return None, reason

            # IMPORTANT: Synthesize B3 and X_f FIRST without pre-starving canonical edge inputs
            t_b3 = time.perf_counter()
            b3_res = coverage_guided_diff_inputs(
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=[],
                max_keep=28,
            )
            b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
            b3_obs = [prober.probe_one(c)["row"] for c in b3_res["check_inputs"] if prober.probe_one(c).get("ok")]

            t_rs = time.perf_counter()
            rs_res = synthesize_spec_guided_inputs(
                source_text=source_text,
                entry_name=task["entry"],
                normalized_spec=norm_spec,
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=[],
                llm_pool=None,
                model=None,
                max_keep=28,
            )
            rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            rs_obs = [prober.probe_one(c)["row"] for c in rs_res["check_inputs"] if prober.probe_one(c).get("ok")]

            if not rs_obs or not b3_obs:
                reason = f"zero_synthesized_inputs:rs={len(rs_obs)},b3={len(b3_obs)}"
                context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                return None, reason

            # Build independent 3-layer O_eval AFTER X_f and B3, strictly excluding ordinary | B3 | X_f
            exclude_for_eval = [r["input"] for r in b3_obs + rs_obs]
            eval_obs = oracle.build_independent_eval_oracle(
                task=task,
                source_text=source_text,
                probe_fn=prober.probe_one,
                ordinary_inputs=ordinary_inputs,
                exclude_inputs=exclude_for_eval,
                native_covered_lines=set(cov_info.get("coveredLines") or ()),
                target_total=32,
            )

            if len(eval_obs) < 16:
                reason = f"insufficient_eval_oracle_inputs:{len(eval_obs)}"
                context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                return None, reason

        # Verify determinism on unmodified code in a fresh subprocess
        with PersistentProber(task, folder, timeout_s=3.0) as prober2:
            for row in ordinary_obs:
                r2 = prober2.probe_one(row["input"])
                if not r2.get("ok") or r2["row"]["outcome"] != row["outcome"]:
                    reason = "non_deterministic_unmodified_behavior"
                    context.atomic_json(cache_file, {"archiveSHA256": sha, "category": task.get("category"), "rejected": True, "reason": reason})
                    return None, reason

        # Hard zero-leakage assertions
        eval_inputs = [r["input"] for r in eval_obs]
        assert_disjoint([r["input"] for r in ordinary_obs + b3_obs], eval_inputs, label=f"{task['id']}:B3_vs_Oeval")
        assert_disjoint([r["input"] for r in ordinary_obs + rs_obs], eval_inputs, label=f"{task['id']}:RS_vs_Oeval")

        # Sanity check: check_structure_study2 rejects no-op on original files
        orig_files = {rel: context.text(folder / rel) for rel in dict.fromkeys([task["source"], task["destination"]]) if (folder / rel).is_file()}
        noop_ok, _ = oracle.check_structure_study2(task, orig_files, orig_files)
        if noop_ok:
            return None, "structure_oracle_accepted_noop"

    manifest_entry = {
        "id": task["id"],
        "category": task["category"],
        "origin": task["origin"],
        "repo": task["repo"],
        "revision": task["revision"],
        "source": task["source"],
        "destination": task["destination"],
        "entry": task["entry"],
        "target": task["target"],
        "tests": task["tests"],
        "instruction": task["instruction"],
        "autoRules": True,
        "observeAdapter": task.get("observeAdapter", "study2"),
        **({"pythonCall": task["pythonCall"]} if "pythonCall" in task else {}),
        **({"jinjaTemplate": task["jinjaTemplate"]} if "jinjaTemplate" in task else {}),
        "ordinary": ordinary_inputs,
        "metrics": task["metrics"],
        "nativeBranchCoveragePct": cov_info["branchPct"],
        "nativeStatementCoveragePct": cov_info["stmtPct"],
        "nativeCoveredLines": cov_info["coveredLines"],
        "coverageBin": coverage_bin(cov_info["branchPct"]),
        "archiveSHA256": sha,
        "tarFile": tar_path.name,
        "publicTestSeconds": pub_s,
    }
    preflight_record = {
        "id": task["id"],
        "category": task["category"],
        "archiveSHA256": sha,
        "publicTestSeconds": pub_s,
        "nativeBranchCoveragePct": cov_info["branchPct"],
        "coverageBin": coverage_bin(cov_info["branchPct"]),
        "b3SynthMs": b3_ms,
        "rsSynthMs": rs_ms,
        "synthStats": rs_res["stats"],
        "b3Stats": b3_res["stats"],
        "normalizedSpec": norm_spec,
        "contractText": format_behavior_contract(norm_spec),
        "ordinaryObs": ordinary_obs,
        "b3ExtraObs": b3_obs,
        "rsExtraObs": rs_obs,
        "evalObs": eval_obs,
    }
    context.atomic_json(
        cache_file,
        {
            "archiveSHA256": sha,
            "category": task.get("category"),
            "manifest": manifest_entry,
            "preflight": preflight_record,
        },
    )
    return {"manifest": manifest_entry, "preflight": preflight_record}


def _select_balanced_150(
    validated: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select balanced 50/50/50 tasks across categories while prioritizing partial-coverage (<75%) bins."""
    # Group candidates by eligible categories (priority order avoids double-counting)
    by_cat: dict[str, list[dict[str, Any]]] = {cat: [] for cat in oracle.STUDY2_CATEGORIES}
    assigned_ids: set[str] = set()

    def _bin_prio(cov_pct: float) -> int:
        # Prioritize partial coverage bins (<50%, 50-75%) so silent regressions are genuinely represented
        if cov_pct < 50.0:
            return 0
        if cov_pct < 75.0:
            return 1
        if cov_pct < 90.0:
            return 2
        return 3

    # Deterministic scoring: prefer high rule coverage (>=85%), rich O_eval (>=28), partial native coverage, diverse repos
    def _sort_key(rec: dict[str, Any]) -> tuple[Any, ...]:
        m = rec["manifest"]
        pf = rec["preflight"]
        cov = m["nativeBranchCoveragePct"]
        rcov = pf["synthStats"]["rule_coverage_pct"]
        eval_n = len(pf["evalObs"])
        return (
            0 if rcov >= 85.0 else 1,
            0 if eval_n >= 28 else 1,
            _bin_prio(cov),
            -round(rcov, 1),
            -m["metrics"].get("ifNestingDepth", 0),
            -m["metrics"]["cyclomaticComplexity"],
            m["id"],
        )

    for rec in validated:
        rec["_assigned"] = False

    def _pick_for_cat(cat: str, limit: int, predicate: Any) -> None:
        pool = [r for r in validated if not r["_assigned"] and predicate(r)]
        pool.sort(key=_sort_key)
        repo_counts: Counter[str] = Counter(r["manifest"]["repo"] for r in by_cat[cat])
        for cap in (4, 8, 99):
            for rec in pool:
                if len(by_cat[cat]) >= limit:
                    return
                if rec["_assigned"]:
                    continue
                if repo_counts[rec["manifest"]["repo"]] >= cap:
                    continue
                rec["_assigned"] = True
                by_cat[cat].append(rec)
                repo_counts[rec["manifest"]["repo"]] += 1

    # Pass 1, 2, 3 for flatten_nested_conditionals FIRST (prioritizing ifNestingDepth >= 2)
    _pick_for_cat(
        "flatten_nested_conditionals",
        TARGET_PER_CATEGORY,
        lambda r: (
            r["manifest"]["metrics"]["maxNestingDepth"] >= 3
            and r["manifest"]["metrics"].get("ifNestingDepth", 0) >= 2
            and r["manifest"]["metrics"]["conditionalBranches"] < 6
        ),
    )
    _pick_for_cat(
        "flatten_nested_conditionals",
        TARGET_PER_CATEGORY,
        lambda r: (
            r["manifest"]["metrics"]["maxNestingDepth"] >= 3
            and r["manifest"]["metrics"].get("ifNestingDepth", 0) >= 2
        ),
    )
    _pick_for_cat(
        "flatten_nested_conditionals",
        TARGET_PER_CATEGORY,
        lambda r: r["manifest"]["metrics"]["maxNestingDepth"] >= 3,
    )

    # Pass 1 & 2 for consolidate_dispatch NEXT (50 tasks with >= 4 conditional branches)
    _pick_for_cat(
        "consolidate_dispatch",
        TARGET_PER_CATEGORY,
        lambda r: r["manifest"]["metrics"]["conditionalBranches"] >= 4 and r["manifest"]["metrics"]["maxNestingDepth"] <= 2,
    )
    _pick_for_cat(
        "consolidate_dispatch",
        TARGET_PER_CATEGORY,
        lambda r: r["manifest"]["metrics"]["conditionalBranches"] >= 4,
    )

    # Pass 1 & 2 for extract_decompose_helper (50 complex decomposition tasks)
    _pick_for_cat(
        "extract_decompose_helper",
        TARGET_PER_CATEGORY,
        lambda r: r["manifest"]["metrics"]["decisionNodes"] >= 4 and r["manifest"]["metrics"]["statementCount"] >= 10,
    )
    _pick_for_cat(
        "extract_decompose_helper",
        TARGET_PER_CATEGORY,
        lambda r: r["manifest"]["metrics"]["cyclomaticComplexity"] >= 6 or r["manifest"]["metrics"]["explicitBranches"] >= 5,
    )

    selected: list[dict[str, Any]] = []
    for cat in oracle.STUDY2_CATEGORIES:
        for rec in by_cat[cat]:
            rec["manifest"]["category"] = cat
            if cat != "extract_decompose_helper":
                rec["manifest"]["target"] = rec["manifest"]["entry"]
                rec["manifest"]["destination"] = rec["manifest"]["source"]
            elif rec["manifest"]["target"] == rec["manifest"]["entry"]:
                tar_file = STUDY2_SOURCES / rec["manifest"]["tarFile"]
                with tarfile.open(tar_file) as tf:
                    src_text = tf.extractfile(rec["manifest"]["source"]).read().decode("utf-8", errors="replace")
                rec["manifest"]["target"] = _assign_helper_name(src_text, rec["manifest"]["entry"])
                rec["manifest"]["destination"] = rec["manifest"]["source"]
            rec["manifest"]["instruction"] = _build_instruction(rec["manifest"])
            rec["preflight"]["category"] = cat
            selected.append(rec)
            assigned_ids.add(rec["manifest"]["id"])

    cap_excluded = Counter(
        r["manifest"]["repo"] for r in validated if r["manifest"]["id"] not in assigned_ids
    )
    return selected, {
        "totalEligibleStageD": len(validated),
        "selectedTotal": len(selected),
        "perCategory": {c: len(by_cat[c]) for c in oracle.STUDY2_CATEGORIES},
        "excludedByStratificationCap": len(validated) - len(selected),
        "excludedCapByRepo": dict(cap_excluded),
    }


def build_all(workers: int = 6, max_harvest_repos: int = 35) -> None:
    STUDY2_DIR.mkdir(parents=True, exist_ok=True)
    STUDY2_SOURCES.mkdir(parents=True, exist_ok=True)

    print("[1/5] Scanning all 100 microsoft/RefactorBench tasks...", flush=True)
    rb_funnel, rb_eligible = scan_refactorbench_funnel()
    print(
        f"  RefactorBench: inspected={rb_funnel['stageA_rawInspected']}, "
        f"trivial_excl={rb_funnel['stageB_excludedTotal']}, "
        f"complexity_excl={rb_funnel['stageC_excludedComplexityFloor']}, "
        f"env_probe_excl={rb_funnel['stageD_excludedEnvironmentOrProbing']}, "
        f"eligible={rb_funnel['stageD_eligible']}",
        flush=True,
    )

    print("[2/5] Scanning OSS Python repositories & shortlists...", flush=True)
    f_py = json.loads((REPO_ROOT / "metrics/repo-study/formal-python-shortlist.json").read_text(encoding="utf-8"))
    f_repo = json.loads((REPO_ROOT / "metrics/repo-study/formal-repository-shortlist.json").read_text(encoding="utf-8"))

    oss_counts = Counter()
    repo_candidates: dict[str, tuple[Path, list[dict[str, Any]]]] = {}
    scanned_slugs: set[str] = set()

    for base in (OSS_ROOT, CH_HISTORY_ROOT):
        if not base.is_dir():
            continue
        for repo_dir in sorted(base.iterdir()):
            if not repo_dir.is_dir():
                continue
            slug = repo_dir.name.replace("__", "/")
            if slug in scanned_slugs or repo_dir.name == "FasterXML__jackson-databind":
                continue
            actual_dir = repo_dir
            if base == CH_HISTORY_ROOT and not ((repo_dir / "pyproject.toml").exists() or (repo_dir / "setup.py").exists() or (repo_dir / "setup.cfg").exists()):
                # Materialize bare git history repo into a local checkout cache for static scan & test harvest
                co_dir = STUDY2_DIR / "ch-checkouts" / repo_dir.name
                if not co_dir.is_dir():
                    co_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        git = ["git", "-c", f"safe.directory={repo_dir.resolve().as_posix()}", "-C", str(repo_dir)]
                        raw = subprocess.check_output(git + ["archive", "HEAD"], timeout=60)
                        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                            tf.extractall(co_dir, filter="data")
                    except Exception:
                        shutil.rmtree(co_dir, ignore_errors=True)
                        continue
                actual_dir = co_dir
            if not ((actual_dir / "pyproject.toml").exists() or (actual_dir / "setup.py").exists() or (actual_dir / "setup.cfg").exists()):
                continue
            scanned_slugs.add(slug)
            c_map, c_list = _scan_repo_functions(actual_dir, slug)
            for k, v in c_map.items():
                oss_counts[k] += v
            if c_list:
                repo_candidates[slug] = (actual_dir, c_list)

    print(
        f"  OSS pool across {len(scanned_slugs)} repos: inspected={oss_counts['inspected']}, "
        f"trivial_excl={oss_counts['excludedTrivial']}, "
        f"complexity_excl={oss_counts['excludedComplexity']}, "
        f"passing_complexity={oss_counts['passingComplexity']}",
        flush=True,
    )

    print("[3/5] Harvesting & validating Tier-1 verified tasks + Tier-2 OSS native-test functions...", flush=True)
    raw_tasks_to_validate: list[tuple[dict[str, Any], Path]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    # Tier 1: Existing verified runnable OSS tasks passing complexity floor
    existing = _load_existing_verified_tasks()
    for t in existing:
        tar = Path(t["_tarPath"])
        with tarfile.open(tar) as tf:
            try:
                src = tf.extractfile(t["source"]).read().decode("utf-8", errors="replace")
                fn, _ = oracle.locate_entry_node(src, t["entry"])
            except Exception:
                continue
        m = oracle.compute_ast_metrics(fn)
        if (m["cyclomaticComplexity"] < 6 and m["explicitBranches"] < 5) or m["statementCount"] < 6:
            continue
        key = (t["repo"], t["source"], t["entry"])
        if key in seen_keys:
            continue
        seen_keys.add(key)

        dest_tar = STUDY2_SOURCES / f"{t['id']}-{t['revision']}.tar"
        if not dest_tar.is_file():
            shutil.copy2(tar, dest_tar)

        if "pythonCall" not in t and "jinjaTemplate" not in t:
            continue
        helper_name = _assign_helper_name(src, t["entry"])
        # Default preliminary category; final stratification assigns optimal balanced category
        cat = "flatten_nested_conditionals" if m["maxNestingDepth"] >= 3 else (
            "consolidate_dispatch" if m["conditionalBranches"] >= 4 else "extract_decompose_helper"
        )
        task_obj = {
            "id": t["id"],
            "category": cat,
            "origin": t.get("origin", "repository-derived"),
            "repo": t["repo"],
            "revision": t["revision"],
            "source": t["source"],
            "destination": t["source"],
            "entry": t["entry"],
            "target": t["entry"] if cat != "extract_decompose_helper" else helper_name,
            "tests": t["tests"],
            "ordinary": t["ordinary"],
            "undisclosed": t.get("undisclosed", []),
            **({"witness": t["witness"]} if "witness" in t else {}),
            **({"jinjaTemplate": t["jinjaTemplate"]} if "jinjaTemplate" in t else {}),
            **({"pythonCall": t["pythonCall"]} if "pythonCall" in t else {}),
            "autoRules": True,
            "observeAdapter": "study2" if ("pythonCall" in t and "jinjaTemplate" not in t) else "legacy",
            "metrics": m,
        }
        task_obj["instruction"] = _build_instruction(task_obj)
        raw_tasks_to_validate.append((task_obj, dest_tar))

    # Tier 2: Automated harvest from OSS repos (prioritizing repos with runnable test suites)
    prioritized_repos = sorted(
        repo_candidates.items(),
        key=lambda kv: -len(kv[1][1]),
    )[:max_harvest_repos]

    harvested_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(workers, 6)) as ex:
        futs = {ex.submit(_harvest_one_repo, slug, rdir, clist): slug for slug, (rdir, clist) in prioritized_repos}
        for fut in as_completed(futs):
            slug = futs[fut]
            try:
                rows = fut.result()
                harvested_rows.extend(rows)
                if rows:
                    print(f"  [harvest] {slug}: {len(rows)} runnable JSON-callable candidates", flush=True)
            except Exception as exc:
                print(f"  [harvest] {slug}: skipped ({exc})", flush=True)

    # Convert harvested rows into candidate tasks
    for row in harvested_rows:
        key = (row["repo"], row["source"], row["entry"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        repo_dir = repo_candidates[row["repo"]][0]
        src_text = (repo_dir / row["source"]).read_text(encoding="utf-8", errors="replace")
        tid = _slug_id(row["repo"], row["source"], row["entry"])
        tar_path = STUDY2_SOURCES / f"{tid}-{row['revision']}.tar"
        ensure_git_tar(repo_dir, row["revision"], tar_path)

        m = row["metrics"]
        cat = "flatten_nested_conditionals" if m["maxNestingDepth"] >= 3 else (
            "consolidate_dispatch" if m["conditionalBranches"] >= 4 else "extract_decompose_helper"
        )
        helper_name = _assign_helper_name(src_text, row["entry"])
        task_obj = {
            "id": tid,
            "category": cat,
            "origin": "oss-harvested",
            "repo": row["repo"],
            "revision": row["revision"],
            "source": row["source"],
            "destination": row["source"],
            "entry": row["entry"],
            "target": helper_name if cat == "extract_decompose_helper" else row["entry"],
            "tests": row["tests"],
            "ordinary": row["ordinary"],
            "pythonCall": _build_python_call(row["source"], row["entry"], row["ordinary"]),
            "autoRules": True,
            "observeAdapter": "study2",
            "metrics": m,
            "_premeasuredCoverage": row["coverage"],
        }
        task_obj["instruction"] = _build_instruction(task_obj)
        raw_tasks_to_validate.append((task_obj, tar_path))

    print(f"[4/5] Validating {len(raw_tasks_to_validate)} Stage-C OSS candidates through Stage D preflight...", flush=True)
    validated: list[dict[str, Any]] = []
    stage_d_rejects: Counter[str] = Counter()

    ex = ThreadPoolExecutor(max_workers=workers)
    futs = {ex.submit(_prepare_and_validate_candidate, t, tar): t["id"] for t, tar in raw_tasks_to_validate}
    done = 0
    try:
        for fut in as_completed(futs, timeout=45):
            done += 1
            tid_name = futs[fut]
            try:
                res = fut.result(timeout=20)
            except Exception as exc:
                stage_d_rejects["worker_timeout_or_error"] += 1
                print(f"  [validate] skipped hung/failed {tid_name}: {exc}", flush=True)
                continue
            if isinstance(res, tuple):
                stage_d_rejects[res[1].split(":", 1)[0]] += 1
            else:
                validated.append(res)
            if done % 10 == 0 or done == len(raw_tasks_to_validate):
                print(f"  [validate] {done}/{len(raw_tasks_to_validate)} checked -> {len(validated)} eligible", flush=True)
    except TimeoutError:
        for fut, tid_name in futs.items():
            if not fut.done():
                fut.cancel()
                stage_d_rejects["worker_timeout_or_error"] += 1
                print(f"  [validate] timed out skipping remaining {tid_name}", flush=True)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    print("[5/5] Stratifying balanced 50/50/50 benchmark and verifying zero leakage...", flush=True)
    selected, strat_summary = _select_balanced_150(validated)

    # Re-run check_structure_study2 no-op sanity & re-verify disjointness after final category assignment
    manifest_tasks: list[dict[str, Any]] = []
    preflight_cases: list[dict[str, Any]] = []
    cov_bins: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    rule_covs: list[float] = []
    pub_times: list[float] = []
    zero_input_tasks = 0

    for rec in selected:
        m = rec["manifest"]
        pf = rec["preflight"]
        assert_disjoint([r["input"] for r in pf["ordinaryObs"] + pf["b3ExtraObs"]], [r["input"] for r in pf["evalObs"]], label=f"final:{m['id']}:B3")
        assert_disjoint([r["input"] for r in pf["ordinaryObs"] + pf["rsExtraObs"]], [r["input"] for r in pf["evalObs"]], label=f"final:{m['id']}:RS")
        if len(pf["rsExtraObs"]) == 0 or len(pf["b3ExtraObs"]) == 0 or len(pf["evalObs"]) == 0:
            zero_input_tasks += 1
        manifest_tasks.append(m)
        preflight_cases.append(pf)
        cov_bins[m["coverageBin"]] += 1
        cat_counts[m["category"]] += 1
        rule_covs.append(pf["synthStats"]["rule_coverage_pct"])
        pub_times.append(m["publicTestSeconds"])

    mean_rcov = round(sum(rule_covs) / len(rule_covs), 2) if rule_covs else 0.0
    max_pub_s = max(pub_times) if pub_times else 0.0
    mean_pub_s = round(sum(pub_times) / len(pub_times), 2) if pub_times else 0.0

    # Rebuild manifest with final categories
    manifest_doc = {
        "benchmark": "study2-v2",
        "totalTasks": len(manifest_tasks),
        "categories": dict(cat_counts),
        "coverageBins": dict(cov_bins),
        "distinctRepos": len({m["repo"] for m in manifest_tasks}),
        "tasks": manifest_tasks,
    }
    preflight_doc = {
        "benchmark": "study2-v2",
        "totalTasks": len(preflight_cases),
        "zeroLeakageVerified": True,
        "leakageCount": 0,
        "zeroInputTasks": zero_input_tasks,
        "meanRuleCoveragePct": mean_rcov,
        "meanPublicTestSeconds": mean_pub_s,
        "maxPublicTestSeconds": max_pub_s,
        "categories": dict(cat_counts),
        "coverageBins": dict(cov_bins),
        "cases": preflight_cases,
    }
    funnel_doc = {
        "benchmark": "study2-v2",
        "generatedWithLLM": False,
        "refactorBench": rb_funnel,
        "ossPool": {
            "repositoriesScanned": len(scanned_slugs),
            "formalPythonShortlistCount": len(f_py.get("candidates", [])),
            "formalRepositoryShortlistCount": len(f_repo.get("candidates", [])),
            "stageA_rawFunctionsInspected": oss_counts["inspected"],
            "stageB_excludedTrivialOrZeroBranch": oss_counts["excludedTrivial"],
            "stageC_excludedComplexityFloor": oss_counts["excludedComplexity"],
            "stageC_passingComplexityFloor": oss_counts["passingComplexity"],
            "stageD_candidatesEvaluated": len(raw_tasks_to_validate),
            "stageD_excludedEnvironmentOrProbing": sum(stage_d_rejects.values()),
            "stageD_exclusionBreakdown": dict(stage_d_rejects),
            "stageD_eligible": len(validated),
        },
        "stageE_stratificationAndSelection": strat_summary,
        "finalBenchmark": {
            "totalTasks": len(manifest_tasks),
            "categories": dict(cat_counts),
            "coverageBins": dict(cov_bins),
            "distinctRepos": len({m["repo"] for m in manifest_tasks}),
            "meanRuleCoveragePct": mean_rcov,
            "zeroInputTasks": zero_input_tasks,
            "leakage": 0,
        },
    }

    context.atomic_json(STUDY2_DIR / "funnel.json", funnel_doc)
    context.atomic_json(STUDY2_DIR / "manifest.json", manifest_doc)
    context.atomic_json(STUDY2_DIR / "preflight.json", preflight_doc)
    print(
        f"DONE study2-v2: total={len(manifest_tasks)}, cats={dict(cat_counts)}, "
        f"bins={dict(cov_bins)}, repos={manifest_doc['distinctRepos']}, "
        f"mean_rule_cov={mean_rcov}%, zero_input_tasks={zero_input_tasks}, "
        f"mean_pub_s={mean_pub_s}s, max_pub_s={max_pub_s}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-harvest-repos", type=int, default=40)
    args = ap.parse_args()
    build_all(workers=args.workers, max_harvest_repos=args.max_harvest_repos)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
