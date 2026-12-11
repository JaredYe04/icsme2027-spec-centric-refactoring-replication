"""Mine N=120 real OSS decision functions (30 each for Python, JS/TS, Java, Go)
using purely objective static eligibility criteria + verified native execution harnesses.

Outputs:
  - metrics/crosslang-v2/manifest.json
  - metrics/crosslang-v2/funnel.json
"""

from __future__ import annotations

import argparse
import ast
import base64
import builtins
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tool.studies.crosslang.runtime_harness import (  # noqa: E402
    HERE,
    JSTS_HARNESS,
    assert_disjoint,
    build_independent_eval_inputs,
    build_polyglot_spec,
    canonical_key,
    compute_python_if_nesting_depth,
    coverage_guided_diff_inputs,
    ensure_go_harness,
    ensure_java_harness,
    execute_inputs_on_source,
    generate_nominal_ordinary_candidates,
    open_prober,
    outcomes_equal,
    synthesize_polyglot_spec_inputs,
)
from tool.method.polyglot_ast import _resolve_node_exe, extract_polyglot_rules  # noqa: E402

OSS_SRC = REPO_ROOT / "research" / "dataset" / "oss-src"
PUREREFACTOR_GLOB = str(
    REPO_ROOT / "research" / "dataset" / "external" / "PureRefactor" / "code" / "data" / "*" / "*_pure_refactoring_data.json"
)
STUDY2_TASKS_PATH = REPO_ROOT / "tool" / "studies" / "inrepo" / "spec_effect_tasks.json"
STUDY2_MANIFEST_PATH = REPO_ROOT / "metrics" / "study2-v2" / "manifest.json"
OUT_DIR = REPO_ROOT / "metrics" / "crosslang-v2"

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "target", "dist", "build", "__pycache__",
    "test", "tests", "__tests__", "spec", "specs", "testdata", "fixtures",
    "fixture", "examples", "example", "docs", "doc", "bench", "benchmarks",
    ".tox", ".venv", "venv",
}

REFACTOR_KINDS: tuple[str, ...] = ("guard_clauses", "extract_helper", "consolidate_dispatch")

INSTRUCTION_TEMPLATES: dict[str, str] = {
    "guard_clauses": (
        "Refactor `{entry}` by flattening nested conditionals into early-return guard clauses "
        "while preserving all observable return values and exceptions."
    ),
    "extract_helper": (
        "Refactor `{entry}` by extracting a cohesive local helper function/method for one conditional "
        "sub-computation and calling it from `{entry}` while preserving all observable return values and exceptions."
    ),
    "consolidate_dispatch": (
        "Refactor `{entry}` by consolidating repeated conditional branches or dispatch logic into a clear "
        "structured lookup or switch/match block while preserving all observable return values and exceptions."
    ),
}

PY_SAFE_STDLIB = {
    "math", "cmath", "numbers", "statistics", "re", "string", "itertools", "functools",
    "collections", "collections.abc", "operator", "bisect", "heapq", "urllib",
    "urllib.parse", "ipaddress", "unicodedata", "decimal", "fractions", "typing",
    "enum", "json", "html", "base64", "binascii", "hashlib", "zlib", "pathlib",
    "posixpath", "copy", "codecs", "struct", "csv", "datetime", "textwrap", "shlex",
    "fnmatch", "mimetypes", "calendar", "difflib", "ast", "warnings", "email",
    "email.utils", "inspect", "types", "contextlib",
}

PY_BUILTINS = set(dir(builtins)) | {"True", "False", "None", "self", "cls"}

PY_FORBIDDEN_RE = re.compile(
    r"\b(?:open|print|input|eval|exec|compile|__import__|os\.|sys\.|random\.|time\.|datetime\.now|uuid\.|subprocess|socket)\b"
)


def _load_study2_exclusions() -> tuple[set[str], set[tuple[str, str, str]], set[tuple[str, str]]]:
    repos: set[str] = set()
    funcs_path: set[tuple[str, str, str]] = set()
    funcs_entry: set[tuple[str, str]] = set()
    for src_path in (STUDY2_TASKS_PATH, STUDY2_MANIFEST_PATH):
        if not src_path.is_file():
            continue
        data = json.loads(src_path.read_text(encoding="utf-8"))
        for t in data.get("tasks", []):
            repo = (t.get("repo") or "").replace("/", "__")
            entry = t.get("entry") or ""
            source = t.get("source") or ""
            if repo:
                repos.add(repo)
            if repo and entry:
                funcs_entry.add((repo, entry))
                funcs_entry.add((repo, entry.split(".")[-1]))
            if repo and source and entry:
                funcs_path.add((repo, source, entry))
    return repos, funcs_path, funcs_entry


def _walk_repo_files(repo_dir: Path, suffixes: tuple[str, ...], max_files: int = 350) -> list[Path]:
    found: list[Path] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS and not d.startswith("."))
        for fname in sorted(files):
            low = fname.lower()
            if not low.endswith(suffixes):
                continue
            if any(tok in low for tok in ("test", "spec", ".d.ts", ".min.", "mock", "fixture", "bench")):
                continue
            p = Path(root) / fname
            if p.stat().st_size > 120_000:
                continue
            found.append(p)
            if len(found) >= max_files:
                return found
    return found


# ---------------------------------------------------------------------------
# Python Objective Miner
# ---------------------------------------------------------------------------

PY_SAFE_PARAM_ATTRS = {
    "strip", "lstrip", "rstrip", "lower", "upper", "title", "capitalize",
    "casefold", "swapcase", "startswith", "endswith", "split", "rsplit",
    "splitlines", "join", "replace", "find", "rfind", "index", "rindex",
    "count", "encode", "decode", "isdigit", "isalpha", "isalnum", "isspace",
    "islower", "isupper", "isnumeric", "isdecimal", "isidentifier", "isascii",
    "isprintable", "istitle", "zfill", "center", "ljust", "rjust",
    "removeprefix", "removesuffix", "format", "partition", "rpartition",
    "expandtabs", "translate", "hex", "is_integer",
    "get", "items", "keys", "values", "copy", "setdefault", "update",
    "append", "extend", "pop", "insert", "remove", "sort", "reverse", "clear",
    "real", "imag", "bit_length",
}

PY_SAFE_ANN_TOKENS = {
    "int", "float", "bool", "str", "bytes", "bytearray", "list", "tuple", "dict",
    "Sequence", "Mapping", "MutableMapping", "Iterable", "Iterator", "Optional",
    "Union", "Any", "AnyStr", "Literal", "None", "List", "Dict", "Tuple",
    "Collection", "Container", "t", "ty", "typing", "abc", "collections",
}


def _py_has_opaque_param(fn: ast.FunctionDef) -> bool:
    """Return True if any parameter expects a callback, custom class, or opaque object."""
    params = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    param_names = {a.arg for a in params}
    for a in params:
        if a.annotation is not None:
            for sub in ast.walk(a.annotation):
                if isinstance(sub, ast.Name) and sub.id not in PY_SAFE_ANN_TOKENS:
                    return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in param_names:
            return True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in param_names:
            if node.attr not in PY_SAFE_PARAM_ATTRS:
                return True
    return False


def _py_infer_param_type(arg: ast.arg, default_node: ast.AST | None) -> str:
    if arg.annotation is not None:
        ann = ast.unparse(arg.annotation).lower()
        if ann in ("int", "int | none", "optional[int]"):
            return "int"
        if ann in ("float", "float | none", "optional[float]"):
            return "float"
        if ann in ("bool", "bool | none", "optional[bool]"):
            return "bool"
        if ann in ("str", "str | none", "optional[str]", "bytes"):
            return "str"
        if ann.startswith(("list", "sequence", "tuple")):
            return "list"
        if ann.startswith(("dict", "mapping")):
            return "dict"
    if default_node is not None:
        try:
            val = ast.literal_eval(default_node)
            if isinstance(val, bool):
                return "bool"
            if isinstance(val, int):
                return "int"
            if isinstance(val, float):
                return "float"
            if isinstance(val, str):
                return "str"
            if isinstance(val, list):
                return "list"
            if isinstance(val, dict):
                return "dict"
        except Exception:
            pass
    return "any"


def _py_bound_names(fn: ast.FunctionDef) -> set[str]:
    bound = {fn.name}
    for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
        bound.add(a.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
    return bound


def _py_free_names(fn: ast.FunctionDef) -> set[str]:
    bound = _py_bound_names(fn)
    # Ignore names occurring strictly inside type annotations (PEP 563 future annotations)
    ann_nodes: set[int] = set()
    for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
        if a.annotation is not None:
            for sub in ast.walk(a.annotation):
                ann_nodes.add(id(sub))
    if fn.returns is not None:
        for sub in ast.walk(fn.returns):
            ann_nodes.add(id(sub))
    for node in ast.walk(fn):
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            for sub in ast.walk(node.annotation):
                ann_nodes.add(id(sub))
    free: set[str] = set()
    for node in ast.walk(fn):
        if id(node) in ann_nodes:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in bound and node.id not in PY_BUILTINS:
                free.add(node.id)
    return free


def _py_module_const_text(node: ast.Assign | ast.AnnAssign, lines: list[str]) -> str | None:
    """Return source segment for pure literal or re.compile/frozenset/set constants."""
    val = node.value
    if val is None:
        return None
    seg = "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
    if len(seg) > 1200:
        return None
    try:
        ast.literal_eval(val)
        return seg
    except Exception:
        pass
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute):
        if isinstance(val.func.value, ast.Name) and val.func.value.id == "re" and val.func.attr == "compile":
            if all(isinstance(a, ast.Constant) for a in val.args):
                return seg
    if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in ("frozenset", "set", "tuple", "dict"):
        try:
            if len(val.args) == 1:
                ast.literal_eval(val.args[0])
                return seg
        except Exception:
            pass
    return None


def _iter_py_candidate_funcs(tree: ast.Module) -> list[tuple[ast.FunctionDef, bool]]:
    """Yield (FunctionDef, is_staticmethod) for top-level functions and @staticmethod class members."""
    out: list[tuple[ast.FunctionDef, bool]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if not node.decorator_list:
                out.append((node, False))
        elif isinstance(node, ast.ClassDef):
            for mem in node.body:
                if isinstance(mem, ast.FunctionDef) and len(mem.decorator_list) == 1:
                    dec = mem.decorator_list[0]
                    if isinstance(dec, ast.Name) and dec.id == "staticmethod":
                        out.append((mem, True))
    return out


def _mine_python_candidates() -> tuple[dict[str, int], list[dict[str, Any]]]:
    study2_repos, study2_funcs, study2_entries = _load_study2_exclusions()
    all_py_repos = sorted(
        p for p in OSS_SRC.iterdir()
        if p.is_dir() and ((p / "pyproject.toml").is_file() or (p / "setup.py").is_file())
    )
    ordered_repos = [r for r in all_py_repos if r.name not in study2_repos] + [
        r for r in all_py_repos if r.name in study2_repos
    ]

    stats = {
        "reposScanned": 0,
        "filesScanned": 0,
        "functionsScanned": 0,
        "passedComplexity": 0,
        "passedSelfContained": 0,
    }
    candidates: list[dict[str, Any]] = []

    for repo_dir in ordered_repos:
        stats["reposScanned"] += 1
        for fpath in _walk_repo_files(repo_dir, (".py",), max_files=800):
            stats["filesScanned"] += 1
            rel = fpath.relative_to(repo_dir).as_posix()
            try:
                src = fpath.read_text(encoding="utf-8")
                tree = ast.parse(src)
            except Exception:
                continue
            lines = src.splitlines()

            imports_map: dict[str, str] = {}
            consts_map: dict[str, str] = {}
            top_funcs_map: dict[str, tuple[ast.FunctionDef, str]] = {}
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in PY_SAFE_STDLIB:
                            key = alias.asname or alias.name.split(".")[0]
                            imports_map[key] = ast.unparse(node)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mod_root = node.module.split(".")[0]
                    if node.module in PY_SAFE_STDLIB or mod_root in PY_SAFE_STDLIB:
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            key = alias.asname or alias.name
                            imports_map[key] = f"from {node.module} import {alias.name}" + (
                                f" as {alias.asname}" if alias.asname else ""
                            )
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    seg = _py_module_const_text(node, lines)
                    if seg is not None:
                        consts_map[node.targets[0].id] = seg
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                    seg = _py_module_const_text(node, lines)
                    if seg is not None:
                        consts_map[node.target.id] = seg
                elif isinstance(node, ast.FunctionDef) and not node.decorator_list:
                    end_ln_f = getattr(node, "end_lineno", None)
                    if end_ln_f is not None:
                        fseg = "\n".join(lines[node.lineno - 1 : end_ln_f])
                        if len(fseg) <= 2400 and not PY_FORBIDDEN_RE.search(fseg):
                            top_funcs_map[node.name] = (node, fseg)

            for node, is_static in _iter_py_candidate_funcs(tree):
                stats["functionsScanned"] += 1
                if (repo_dir.name, rel, node.name) in study2_funcs or (repo_dir.name, node.name) in study2_entries:
                    continue
                if node.args.vararg or node.args.kwarg:
                    continue
                # Allow kwonlyargs only if all have defaults
                if node.args.kwonlyargs and any(d is None for d in node.args.kw_defaults):
                    continue
                pos_args = node.args.posonlyargs + node.args.args
                if not (1 <= len(pos_args) <= 5):
                    continue
                if pos_args[0].arg in ("self", "cls"):
                    continue
                if _py_has_opaque_param(node):
                    continue
                if any(isinstance(x, (ast.Yield, ast.YieldFrom, ast.Await)) for x in ast.walk(node)):
                    continue

                end_ln = getattr(node, "end_lineno", None)
                if end_ln is None:
                    continue
                line_count = end_ln - node.lineno + 1
                if not (8 <= line_count <= 140):
                    continue
                raw_fn_lines = lines[node.lineno - 1 : end_ln]
                if is_static:
                    import textwrap
                    fn_src = textwrap.dedent("\n".join(raw_fn_lines))
                    fn_src = re.sub(r"^\s*@staticmethod\s*\r?\n", "", fn_src)
                else:
                    fn_src = "\n".join(raw_fn_lines)

                if len(fn_src) > 4600 or PY_FORBIDDEN_RE.search(fn_src):
                    continue

                try:
                    metrics = extract_polyglot_rules("python", fn_src, entry_name=node.name)
                except Exception:
                    continue
                if metrics["decisionCount"] < 5 and not (
                    metrics["cyclomaticComplexity"] >= 6 and metrics["decisionCount"] >= 4
                ):
                    continue
                stats["passedComplexity"] += 1

                free = _py_free_names(node)
                helper_names: list[str] = []
                all_free = set(free)
                bad_ref = False
                pending = sorted(free)
                visited_helpers: set[str] = set()
                while pending and not bad_ref:
                    name = pending.pop(0)
                    if name in imports_map or name in consts_map or name == node.name:
                        continue
                    if name in top_funcs_map:
                        if name in visited_helpers:
                            continue
                        visited_helpers.add(name)
                        helper_names.append(name)
                        if len(helper_names) > 3:
                            bad_ref = True
                            break
                        hnode, _ = top_funcs_map[name]
                        hfree = _py_free_names(hnode)
                        all_free.update(hfree)
                        for hn in sorted(hfree):
                            if hn not in visited_helpers and hn != name:
                                pending.append(hn)
                        continue
                    bad_ref = True
                    break
                if bad_ref or len(helper_names) > 3:
                    continue

                used_imports = sorted({imports_map[n] for n in all_free if n in imports_map})
                used_consts = [consts_map[n] for n in sorted(all_free) if n in consts_map]
                used_helpers = [top_funcs_map[h][1] for h in helper_names]
                if used_consts and "re.compile" in "\n".join(used_consts) and "import re" not in used_imports:
                    used_imports.append("import re")
                has_ann = (
                    any(a.annotation is not None for a in pos_args + node.args.kwonlyargs)
                    or (node.returns is not None)
                    or any(isinstance(n, ast.AnnAssign) for n in ast.walk(node))
                    or any(
                        any(a.annotation is not None for a in top_funcs_map[h][0].args.posonlyargs + top_funcs_map[h][0].args.args + top_funcs_map[h][0].args.kwonlyargs)
                        or (top_funcs_map[h][0].returns is not None)
                        or any(isinstance(n, ast.AnnAssign) for n in ast.walk(top_funcs_map[h][0]))
                        for h in helper_names
                    )
                    or bool(used_consts and ":" in "\n".join(used_consts))
                )
                header_parts = (["from __future__ import annotations"] if has_ann else []) + used_imports + used_consts + used_helpers
                snippet = ("\n".join(header_parts) + "\n\n" if header_parts else "") + fn_src + "\n"
                if len(snippet) > 7000:
                    continue
                try:
                    compile(snippet, "<cand>", "exec")
                    extract_polyglot_rules("python", snippet, entry_name=node.name)
                except Exception:
                    continue

                defaults: list[ast.AST | None] = [None] * (len(pos_args) - len(node.args.defaults)) + list(
                    node.args.defaults
                )
                params_meta = [
                    {"name": a.arg, "type": _py_infer_param_type(a, d)}
                    for a, d in zip(pos_args, defaults)
                ]
                if_count = sum(1 for n in ast.walk(node) if isinstance(n, (ast.If, ast.IfExp)))
                stmt_count = sum(1 for n in ast.walk(node) if isinstance(n, ast.stmt) and n is not node)
                stats["passedSelfContained"] += 1
                candidates.append({
                    "repo": repo_dir.name,
                    "origin": "oss-src",
                    "path": rel,
                    "language": "python",
                    "entry": node.name,
                    "source": snippet,
                    "params": params_meta,
                    "returnType": "any",
                    "hasError": False,
                    "metrics": {
                        "decisionCount": metrics["decisionCount"],
                        "cyclomaticComplexity": metrics["cyclomaticComplexity"],
                        "maxNestingDepth": metrics["maxNestingDepth"],
                        "ifNestingDepth": compute_python_if_nesting_depth(node),
                        "ifCount": if_count,
                        "stmtCount": stmt_count,
                    },
                    "lineCount": line_count,
                })
    return stats, candidates


# ---------------------------------------------------------------------------
# JS/TS Objective Miner
# ---------------------------------------------------------------------------

def _mine_jsts_candidates() -> tuple[dict[str, int], list[dict[str, Any]]]:
    node_exe = _resolve_node_exe()
    js_repos = sorted(
        p for p in OSS_SRC.iterdir()
        if p.is_dir() and (p / "package.json").is_file()
    )
    files_payload: list[dict[str, str]] = []
    repos_scanned = 0
    for repo_dir in js_repos:
        repos_scanned += 1
        for fpath in _walk_repo_files(repo_dir, (".js", ".mjs", ".cjs", ".ts"), max_files=400):
            try:
                src = fpath.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(src) < 120:
                continue
            lang = "typescript" if fpath.suffix == ".ts" else "javascript"
            files_payload.append({
                "repo": repo_dir.name,
                "path": fpath.relative_to(repo_dir).as_posix(),
                "lang": lang,
                "source": src,
            })

    stats = {
        "reposScanned": repos_scanned,
        "filesScanned": 0,
        "functionsScanned": 0,
        "passedComplexity": 0,
        "passedSelfContained": 0,
    }
    candidates: list[dict[str, Any]] = []
    chunk_size = 200
    for idx in range(0, len(files_payload), chunk_size):
        chunk = files_payload[idx : idx + chunk_size]
        proc = subprocess.run(
            [node_exe, str(JSTS_HARNESS), "--mode", "inspect"],
            input=json.dumps({"files": chunk}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=True,
        )
        res = json.loads(proc.stdout)
        st = res["stats"]
        stats["filesScanned"] += st["filesScanned"]
        stats["functionsScanned"] += st["functionsScanned"]
        stats["passedComplexity"] += st["passedComplexity"]
        stats["passedSelfContained"] += st["passedSelfContained"]
        for c in res["candidates"]:
            c["origin"] = "oss-src"
            c["returnType"] = "any"
            c["hasError"] = False
            candidates.append(c)
    return stats, candidates


# ---------------------------------------------------------------------------
# Java Objective Miner (PureRefactor prioritized + oss-src supplement)
# ---------------------------------------------------------------------------

def _run_java_inspect(rows: list[tuple[str, str, str, str, str]]) -> dict[str, Any]:
    _, java_exe = ensure_java_harness()
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", encoding="utf-8", delete=False) as tf:
        tsv_path = Path(tf.name)
        for uid, repo, rel, kind, src in rows:
            b64 = base64.b64encode(src.encode("utf-8")).decode("ascii")
            tf.write(f"{uid}\t{repo}\t{rel}\t{kind}\t{b64}\n")
    try:
        proc = subprocess.run(
            [java_exe, "-cp", str(HERE), "JavaHarness", "--mode", "inspect", "--file", str(tsv_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        tsv_path.unlink(missing_ok=True)


def _mine_java_candidates() -> tuple[dict[str, int], list[dict[str, Any]]]:
    # 1. PureRefactor (prioritized; inspect full class context when available so static helpers/constants resolve)
    pr_files = sorted(glob.glob(PUREREFACTOR_GLOB))
    pr_rows: list[tuple[str, str, str, str, str]] = []
    pr_target_method: dict[str, str] = {}
    pr_repos = set()
    for fpath in pr_files:
        repo = Path(fpath).parent.name
        pr_repos.add(repo)
        data = json.loads(Path(fpath).read_text(encoding="utf-8"))
        for idx, item in enumerate(data):
            rel = item.get("filePathBefore", "")
            snippet = item.get("sourceCodeBeforeRefactoring", "")
            whole = item.get("sourceCodeBeforeForWhole", "")
            if "test" in rel.lower() or "@Test" in snippet:
                continue
            uid = f"purerefactor:{repo}:{idx}"
            m_before = item.get("methodNameBefore", "")
            short_m = m_before.split("#")[-1] if "#" in m_before else ""
            pr_target_method[uid] = short_m
            src_to_parse = whole if whole.strip() else snippet
            kind = "whole" if whole.strip() else "snippet"
            pr_rows.append((uid, repo, rel, kind, src_to_parse))

    pr_res = _run_java_inspect(pr_rows) if pr_rows else {"stats": {"filesScanned": 0, "functionsScanned": 0, "passedComplexity": 0, "passedSelfContained": 0}, "candidates": []}
    pr_cands: list[dict[str, Any]] = []
    for c in pr_res["candidates"]:
        want_m = pr_target_method.get(c.get("id", ""), "")
        if want_m and c.get("shortEntry") != want_m:
            continue
        c["origin"] = "PureRefactor"
        pr_cands.append(c)

    # 2. oss-src Java repos supplement (also in ONE JVM invocation!)
    java_repos = sorted(
        p for p in OSS_SRC.iterdir()
        if p.is_dir() and (
            (p / "pom.xml").is_file() or (p / "build.gradle").is_file() or (p / "build.gradle.kts").is_file()
        )
    )
    oss_rows: list[tuple[str, str, str, str, str]] = []
    for repo_dir in java_repos:
        for fpath in _walk_repo_files(repo_dir, (".java",), max_files=1000):
            try:
                src = fpath.read_text(encoding="utf-8")
            except Exception:
                continue
            rel = fpath.relative_to(repo_dir).as_posix()
            oss_rows.append((f"oss:{repo_dir.name}:{rel}", repo_dir.name, rel, "whole", src))

    oss_res = _run_java_inspect(oss_rows) if oss_rows else {"stats": {"filesScanned": 0, "functionsScanned": 0, "passedComplexity": 0, "passedSelfContained": 0}, "candidates": []}
    for c in oss_res["candidates"]:
        c["origin"] = "oss-src"

    stats = {
        "reposScanned": len(pr_repos) + len(java_repos),
        "pureRefactorFiles": pr_res["stats"]["filesScanned"],
        "pureRefactorPassedSelfContained": len(pr_cands),
        "filesScanned": pr_res["stats"]["filesScanned"] + oss_res["stats"]["filesScanned"],
        "functionsScanned": pr_res["stats"]["functionsScanned"] + oss_res["stats"]["functionsScanned"],
        "passedComplexity": pr_res["stats"]["passedComplexity"] + oss_res["stats"]["passedComplexity"],
        "passedSelfContained": len(pr_cands) + oss_res["stats"]["passedSelfContained"],
    }
    candidates = pr_cands + oss_res["candidates"]
    return stats, candidates


# ---------------------------------------------------------------------------
# Go Objective Miner
# ---------------------------------------------------------------------------

def _mine_go_candidates() -> tuple[dict[str, int], list[dict[str, Any]]]:
    _, go_bin = ensure_go_harness()
    go_repos = sorted(
        p for p in OSS_SRC.iterdir()
        if p.is_dir() and (p / "go.mod").is_file()
    )
    files_payload: list[dict[str, str]] = []
    for repo_dir in go_repos:
        for fpath in _walk_repo_files(repo_dir, (".go",), max_files=800):
            try:
                src = fpath.read_text(encoding="utf-8")
            except Exception:
                continue
            files_payload.append({
                "repo": repo_dir.name,
                "path": fpath.relative_to(repo_dir).as_posix(),
                "source": src,
            })

    stats = {
        "reposScanned": len(go_repos),
        "filesScanned": 0,
        "functionsScanned": 0,
        "passedComplexity": 0,
        "passedSelfContained": 0,
    }
    candidates: list[dict[str, Any]] = []
    chunk_size = 250
    for idx in range(0, len(files_payload), chunk_size):
        chunk = files_payload[idx : idx + chunk_size]
        proc = subprocess.run(
            [go_bin, "-mode", "inspect"],
            input=json.dumps({"files": chunk}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=True,
        )
        res = json.loads(proc.stdout)
        st = res["stats"]
        stats["filesScanned"] += st["filesScanned"]
        stats["functionsScanned"] += st["functionsScanned"]
        stats["passedComplexity"] += st["passedComplexity"]
        stats["passedSelfContained"] += st["passedSelfContained"]
        for c in res["candidates"]:
            c["origin"] = "oss-src"
            candidates.append(c)
    return stats, candidates


# ---------------------------------------------------------------------------
# Balanced Diversity Ordering & Runtime Verification + Disjoint Synthesis
# ---------------------------------------------------------------------------

def _round_robin_by_repo(candidates: list[dict[str, Any]], prioritize_origin: str | None = None) -> list[dict[str, Any]]:
    """Order candidates deterministically by alternating across repositories."""
    def _rr(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_sig: set[tuple[str, str, str]] = set()
        seen_dup: set[tuple[str, str, int, int]] = set()
        for c in sorted(group, key=lambda x: (x["repo"], x["path"], x["entry"])):
            sig = (c["repo"], c["path"], c["entry"])
            dup_sig = (c["repo"], c["entry"], int(c.get("lineCount", 0)), int(c["metrics"].get("decisionCount", 0)))
            if sig in seen_sig or dup_sig in seen_dup:
                continue
            seen_sig.add(sig)
            seen_dup.add(dup_sig)
            by_repo[c["repo"]].append(c)
        ordered: list[dict[str, Any]] = []
        repos = sorted(by_repo.keys())
        idx = 0
        while True:
            added = False
            for r in repos:
                if idx < len(by_repo[r]):
                    ordered.append(by_repo[r][idx])
                    added = True
            if not added:
                break
            idx += 1
        return ordered

    if prioritize_origin:
        first = [c for c in candidates if c.get("origin") == prioritize_origin]
        rest = [c for c in candidates if c.get("origin") != prioritize_origin]
        return _rr(first) + _rr(rest)

    # For JS/TS: interleave TypeScript and JavaScript across repos if both present
    ts_cands = [c for c in candidates if c["language"] == "typescript"]
    js_cands = [c for c in candidates if c["language"] == "javascript"]
    if ts_cands and js_cands:
        ts_rr = _rr(ts_cands)
        js_rr = _rr(js_cands)
        merged: list[dict[str, Any]] = []
        for i in range(max(len(ts_rr), len(js_rr))):
            if i < len(ts_rr):
                merged.append(ts_rr[i])
            if i < len(js_rr):
                merged.append(js_rr[i])
        return merged

    return _rr(candidates)


def _eligible_refactor_kinds(cand: dict[str, Any]) -> list[str]:
    """Return all refactoring categories strictly matching the function's AST geometry."""
    m = cand["metrics"]
    dec = int(m.get("decisionCount", 0))
    cc = int(m.get("cyclomaticComplexity", 0))
    if_depth = int(m.get("ifNestingDepth", 0))
    if_cnt = int(m.get("ifCount", dec))
    stmt_cnt = int(m.get("stmtCount", 0))
    has_switch = bool(m.get("hasSwitchOrMap", False))
    line_cnt = int(cand.get("lineCount", 0))

    kinds: list[str] = []
    if if_depth >= 2 and if_cnt >= 2:
        kinds.append("guard_clauses")
    if (dec >= 5 or (cc >= 6 and dec >= 4)) and line_cnt >= 18 and stmt_cnt >= 8:
        kinds.append("extract_helper")
    if dec >= 4 and not has_switch and (if_cnt >= 4 or (if_cnt >= 3 and dec >= 5)):
        kinds.append("consolidate_dispatch")
    return kinds


def _qualify_and_synthesize_task(cand: dict[str, Any], task_id: str, refactor_kind: str) -> dict[str, Any] | None:
    """Verify native execution, determinism, and build nominal ordinary + corner/boundary O_eval/B3/RefactorSeal."""
    try:
        t_spec0 = time.perf_counter()
        normalized_spec, contract_text = build_polyglot_spec(cand["language"], cand["source"], cand["entry"])
        spec_recovery_ms = round((time.perf_counter() - t_spec0) * 1000.0, 2)
    except Exception:
        return None

    if len(normalized_spec["rules"]) < 3:
        return None
    if normalized_spec["decisionCount"] < 5 and not (
        normalized_spec["cyclomaticComplexity"] >= 6 and normalized_spec["decisionCount"] >= 4
    ):
        return None

    try:
        with open_prober(cand, instrument=True) as prober:
            # 1. Select 3-5 strictly nominal/happy-path ordinary inputs (NO null/empty/zero/negative corners)
            seed_pool = generate_nominal_ordinary_candidates(cand["params"], cand["language"], rng_seed=101)
            ordinary_candidates: list[tuple[list[Any], dict[str, Any], str]] = []
            for inp in seed_pool[:160]:
                r1 = prober.probe_one(inp)
                if not r1["ok"] or "value" not in r1["outcome"]:
                    continue
                ordinary_candidates.append((inp, r1, canonical_key(r1["outcome"])))
                if len(ordinary_candidates) >= 24:
                    break

            if len(ordinary_candidates) < 3:
                return None

            # Pick 3-5 nominal inputs
            ordinary_chosen: list[tuple[list[Any], dict[str, Any]]] = []
            seen_out: set[str] = set()
            seen_ln: set[int] = set()
            rem = list(ordinary_candidates)
            while len(ordinary_chosen) < 5 and rem:
                best_i = 0
                best_sc = (-1, -1)
                for idx, (inp, row, okey) in enumerate(rem):
                    sc = (1 if okey not in seen_out else 0, len(row["covered_lines"] - seen_ln))
                    if sc > best_sc:
                        best_sc = sc
                        best_i = idx
                inp, row, okey = rem.pop(best_i)
                ordinary_chosen.append((inp, row))
                seen_out.add(okey)
                seen_ln |= row["covered_lines"]

            ordinary_inputs = [x[0] for x in ordinary_chosen]

            # 2. B3 coverage_guided_diff_inputs FIRST (NO AST/spec access, max_keep=24)
            t_b3 = time.perf_counter()
            b3_res = coverage_guided_diff_inputs(
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=[],
                max_keep=24,
                rng_seed=2027,
            )
            b3_synth_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
            b3_inputs = b3_res["check_inputs"]

            # 3. RefactorSeal spec_guided inputs SECOND (zero starvation on canonical boundaries, max_keep=24)
            t_rs = time.perf_counter()
            rs_res = synthesize_polyglot_spec_inputs(
                cand,
                normalized_spec,
                ordinary_inputs,
                prober.probe_one,
                exclude_inputs=[],
                max_keep=24,
            )
            rs_synth_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            rs_inputs = rs_res["check_inputs"]
            if len(rs_inputs) < 4:
                return None

            # 4. Independently build O_eval AFTER B3 and X_f, strictly disjoint from ordinary + B3 + X_f
            eval_inputs = build_independent_eval_inputs(
                cand["params"],
                cand["language"],
                ordinary_inputs,
                prober,
                target_count=24,
                rng_seed=99991,
                source_text=cand["source"],
                rules=normalized_spec["rules"],
                exclude_inputs=b3_inputs + rs_inputs,
            )
            if len(eval_inputs) < 16:
                return None

            # Require at least 2 distinct observable outcomes across ordinary + O_eval
            all_out_keys = {canonical_key(prober.probe_one(x)["outcome"]) for x in ordinary_inputs + eval_inputs}
            if len(all_out_keys) < 2:
                return None

            # Require meaningful O_eval rule coverage (>=50%) while allowing X_f to hold single-shot guard edges
            target_lines = {int(r["line"]) for r in normalized_spec["rules"] if isinstance(r.get("line"), int)}
            eval_cov_lines: set[int] = set()
            for einp in eval_inputs:
                eval_cov_lines |= prober.probe_one(einp)["covered_lines"]
            eval_rule_cov_pct = (
                round(100.0 * len(eval_cov_lines & target_lines) / len(target_lines), 2)
                if target_lines
                else 100.0
            )
            min_eval_cov = 50.0
            if eval_rule_cov_pct < min_eval_cov:
                return None

            def _to_obs(inp_list: list[Any]) -> list[dict[str, Any]]:
                out = []
                for inp in inp_list:
                    r = prober.probe_one(inp)
                    out.append({
                        "input": inp,
                        "outcome": r["outcome"],
                        "ruleLines": sorted(r["covered_lines"]),
                        "returnLine": r.get("returnLine"),
                    })
                return out

            ordinary_obs = _to_obs(ordinary_inputs)
            eval_obs = _to_obs(eval_inputs)
            b3_extra_obs = _to_obs(b3_inputs)
            rs_extra_obs = _to_obs(rs_inputs)

        # 5. Verify uninstrumented execution matches instrumented & deterministic replay
        all_check_and_eval = ordinary_inputs + eval_inputs + b3_inputs + rs_inputs
        uninst = execute_inputs_on_source(cand, cand["source"], all_check_and_eval, instrument=False)
        obs_all = ordinary_obs + eval_obs + b3_extra_obs + rs_extra_obs
        for u_row, i_row in zip(uninst, obs_all, strict=True):
            if not u_row["ok"] or not outcomes_equal(u_row["outcome"], i_row["outcome"]):
                return None

        assert_disjoint(
            [r["input"] for r in ordinary_obs + b3_extra_obs],
            [r["input"] for r in eval_obs],
            label=f"{task_id}:B3_vs_Oeval",
        )
        assert_disjoint(
            [r["input"] for r in ordinary_obs + rs_extra_obs],
            [r["input"] for r in eval_obs],
            label=f"{task_id}:RS_vs_Oeval",
        )
    except Exception:
        return None

    instruction = INSTRUCTION_TEMPLATES[refactor_kind].format(entry=cand["entry"])
    return {
        "id": task_id,
        "language": cand["language"],
        "group": "jsts" if cand["language"] in ("javascript", "typescript") else cand["language"],
        "repo": cand["repo"],
        "origin": cand["origin"],
        "path": cand["path"],
        "entry": cand["entry"],
        "params": cand["params"],
        "returnType": cand.get("returnType", "any"),
        "hasError": bool(cand.get("hasError", False)),
        "refactorKind": refactor_kind,
        "instruction": instruction,
        "source": cand["source"],
        "metrics": cand["metrics"],
        "lineCount": cand["lineCount"],
        "specRecoveryMs": spec_recovery_ms,
        "b3SynthMs": b3_synth_ms,
        "rsSynthMs": rs_synth_ms,
        "synthStats": rs_res["stats"],
        "evalRuleCoveragePct": eval_rule_cov_pct,
        "b3Stats": b3_res["stats"],
        "normalizedSpec": normalized_spec,
        "contractText": contract_text,
        "ordinaryObs": ordinary_obs,
        "b3ExtraObs": b3_extra_obs,
        "rsExtraObs": rs_extra_obs,
        "evalObs": eval_obs,
    }


def build_benchmark(per_lang: int = 30) -> tuple[dict[str, Any], dict[str, Any]]:
    t_start = time.monotonic()
    miners = {
        "python": (_mine_python_candidates, None),
        "jsts": (_mine_jsts_candidates, None),
        "java": (_mine_java_candidates, "PureRefactor"),
        "go": (_mine_go_candidates, None),
    }

    all_tasks: list[dict[str, Any]] = []
    funnel: dict[str, Any] = {}

    for grp, (miner_fn, prio_origin) in miners.items():
        t0 = time.monotonic()
        print(f"[mine] Scanning {grp}...", flush=True)
        stats, raw_cands = miner_fn()
        ordered = _round_robin_by_repo(raw_cands, prioritize_origin=prio_origin)
        print(
            f"[mine] {grp}: {stats['passedSelfContained']} self-contained candidates "
            f"({len(ordered)} unique across {len({c['repo'] for c in ordered})} repos) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # Pre-qualify only geometry-eligible candidates not overlapping Study 2
        _, study2_funcs_path, study2_funcs_entry = _load_study2_exclusions()
        eligible_ordered = [
            c for c in ordered
            if _eligible_refactor_kinds(c)
            and (c["repo"], c["path"], c["entry"]) not in study2_funcs_path
            and (c["repo"], c["entry"]) not in study2_funcs_entry
            and (c["repo"], c["entry"].split(".")[-1]) not in study2_funcs_entry
        ]
        selected: list[dict[str, Any]] = []
        runtime_tested = 0
        runtime_passed = 0
        repo_counts: Counter[str] = Counter()
        lang_counts: Counter[str] = Counter()
        kind_counts: Counter[str] = Counter()
        seen_entries: set[tuple[str, str, str]] = set()
        qualified_pool: list[tuple[dict[str, Any], dict[str, Any], list[str]]] = []

        def _try_cand(cand: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, list[str]]:
            ekinds = _eligible_refactor_kinds(cand)
            temp_id = f"{grp}_{cand['repo']}__{cand['entry'].split('.')[-1]}"
            res = _qualify_and_synthesize_task(cand, temp_id, ekinds[0])
            return cand, res, ekinds

        batch_size = 24
        cursor = 0
        target_per_kind = per_lang // len(REFACTOR_KINDS)
        with ThreadPoolExecutor(max_workers=6) as ex:
            while cursor < len(eligible_ordered):
                have_guard = sum(1 for _, _, ek in qualified_pool if "guard_clauses" in ek)
                have_extract = sum(1 for _, _, ek in qualified_pool if "extract_helper" in ek)
                have_disp = sum(1 for _, _, ek in qualified_pool if "consolidate_dispatch" in ek)
                if (
                    len(qualified_pool) >= max(per_lang * 2, 70)
                    and have_guard >= target_per_kind
                    and have_extract >= target_per_kind
                    and have_disp >= target_per_kind
                ):
                    break
                batch = eligible_ordered[cursor : cursor + batch_size]
                cursor += batch_size
                for cand, res, ekinds in ex.map(_try_cand, batch):
                    runtime_tested += 1
                    if res is not None:
                        runtime_passed += 1
                        qualified_pool.append((cand, res, ekinds))

        # Assign refactorKind strictly from each task's eligible AST geometry, prioritizing balanced 10/10/10
        chosen_sigs: set[tuple[str, str, str]] = set()
        for max_per_repo in (3, 6, 999):
            if len(selected) >= per_lang:
                break
            # Rarest-eligible-first pass to fill each category up to target_per_kind, then overflow cleanly
            for target_cap in (target_per_kind, per_lang):
                if len(selected) >= per_lang:
                    break
                while len(selected) < per_lang:
                    progressed = False
                    # Pick category with fewest assigned so far
                    for want_kind in sorted(REFACTOR_KINDS, key=lambda k: (kind_counts[k], REFACTOR_KINDS.index(k))):
                        if kind_counts[want_kind] >= target_cap or len(selected) >= per_lang:
                            continue
                        # Pick first eligible task; prefer stronger structural matches cleanly per kind
                        if want_kind == "guard_clauses":
                            pool_order = sorted(
                                qualified_pool,
                                key=lambda it: (
                                    0 if int(it[0]["metrics"].get("ifNestingDepth", 0)) >= 3 else 1,
                                    -int(it[0]["metrics"].get("ifNestingDepth", 0)),
                                    -int(it[0]["metrics"].get("ifCount", 0)),
                                    len(it[2]),
                                ),
                            )
                        elif want_kind == "consolidate_dispatch":
                            pool_order = sorted(
                                qualified_pool,
                                key=lambda it: (
                                    0 if int(it[0]["metrics"].get("ifCount", 0)) >= 4 else 1,
                                    -int(it[0]["metrics"].get("ifCount", 0)),
                                    len(it[2]),
                                ),
                            )
                        elif want_kind == "extract_helper":
                            pool_order = sorted(
                                qualified_pool,
                                key=lambda it: (
                                    0 if int(it[0]["metrics"].get("stmtCount", 0)) >= 10 else 1,
                                    -int(it[0]["metrics"].get("stmtCount", 0)),
                                    len(it[2]),
                                ),
                            )
                        else:
                            pool_order = sorted(qualified_pool, key=lambda it: len(it[2]))
                        best_item = None
                        for cand, res, ekinds in pool_order:
                            sig = (cand["repo"], cand["path"], cand["entry"])
                            if sig in chosen_sigs or want_kind not in ekinds:
                                continue
                            if repo_counts[cand["repo"]] >= max_per_repo:
                                continue
                            best_item = (cand, res, sig)
                            break
                        if best_item is not None:
                            cand, res, sig = best_item
                            chosen_sigs.add(sig)
                            idx = len(selected)
                            tid = f"{grp}_{idx + 1:02d}_{cand['repo']}__{cand['entry'].split('.')[-1]}"
                            res_copy = dict(res)
                            res_copy["id"] = tid
                            res_copy["refactorKind"] = want_kind
                            res_copy["instruction"] = INSTRUCTION_TEMPLATES[want_kind].format(entry=cand["entry"])
                            selected.append(res_copy)
                            repo_counts[cand["repo"]] += 1
                            lang_counts[cand["language"]] += 1
                            kind_counts[want_kind] += 1
                            progressed = True
                    if not progressed:
                        break

        print(
            f"  [{grp}] qualified {len(selected)}/{per_lang} (tested {runtime_tested}, pool={len(qualified_pool)}, kinds={dict(kind_counts)})",
            flush=True,
        )

        if len(selected) != per_lang:
            raise RuntimeError(f"Only qualified {len(selected)}/{per_lang} tasks for {grp}")

        all_tasks.extend(selected)
        funnel[grp] = {
            **stats,
            "uniqueSelfContained": len(ordered),
            "runtimeTested": runtime_tested,
            "passedRuntimeHarness": runtime_passed,
            "selectedCount": len(selected),
            "distinctReposSelected": len(repo_counts),
            "repoDistribution": dict(sorted(repo_counts.items())),
            "languageBreakdown": dict(sorted(lang_counts.items())),
            "originBreakdown": dict(Counter(t["origin"] for t in selected)),
            "refactorKindBreakdown": dict(Counter(t["refactorKind"] for t in selected)),
        }

    manifest = {
        "version": "crosslang-v2",
        "totalTasks": len(all_tasks),
        "perLanguage": per_lang,
        "zeroOutcomeCherryPicking": True,
        "builtInSeconds": round(time.monotonic() - t_start, 2),
        "tasks": all_tasks,
    }
    return manifest, funnel


def refresh_manifest_specs() -> None:
    """Recompute normalizedSpec, contractText, and specRecoveryMs in place without altering tasks/suites."""
    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks", [])
    line_counts: list[int] = []
    rule_counts: list[int] = []
    for t in tasks:
        t0 = time.perf_counter()
        normalized_spec, contract_text = build_polyglot_spec(t["language"], t["source"], t["entry"])
        t["specRecoveryMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        t["normalizedSpec"] = normalized_spec
        t["contractText"] = contract_text
        line_counts.append(len(contract_text.splitlines()))
        rule_counts.append(len(normalized_spec.get("rules", [])))
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)
    mean_lines = round(sum(line_counts) / len(line_counts), 2) if line_counts else 0.0
    max_lines = max(line_counts) if line_counts else 0
    mean_rules = round(sum(rule_counts) / len(rule_counts), 2) if rule_counts else 0.0
    print(
        f"Refreshed specs for {len(tasks)} tasks -> {manifest_path} "
        f"(meanContractLines={mean_lines}, maxContractLines={max_lines}, meanRules={mean_rules})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=30)
    ap.add_argument("--refresh-specs", action="store_true")
    args = ap.parse_args()

    if args.refresh_specs:
        refresh_manifest_specs()
        return

    manifest, funnel = build_benchmark(per_lang=args.per_lang)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "funnel.json").write_text(json.dumps(funnel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built crosslang-v2 manifest: {manifest['totalTasks']} tasks -> {OUT_DIR / 'manifest.json'}")
    print(json.dumps(funnel, indent=2))


if __name__ == "__main__":
    main()
