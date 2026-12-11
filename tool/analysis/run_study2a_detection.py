"""Study 2A: Escaping-Regression Detection Benchmark (Zero-Leakage).

Evaluates four behavioral regression detectors on valid, behaviorally
non-equivalent defects that escape the agent's visible test oracle ``P_t(e)``:
  1. ``b3ExtraObs`` (coverage-guided differential fuzzing, 0 LLM calls)
  2. ``llmTestGen(deepseek-v4.1-flash)`` (zero-leakage LLM-generated differential test suite)
  3. ``llmTestGen(qwen-3.8-flash-next)`` (zero-leakage LLM-generated differential test suite)
  4. ``rsExtraObs`` (RefactorSeal spec-guided input synthesizer, 0 LLM calls)

Also evaluates:
  - Total non-equivalent mutants caught by native ``P_t(e)`` vs escaping ``P_t(e)``
  - Verified equivalent refactorings (Attempt-1 ``truePass`` patches + deterministic
    semantics-preserving AST refactorings) for exact False-Positive Rate (``FPR``)
  - Any archived Attempt-1 LLM silent regressions found in trial caches on disk
  - Exact two-sided McNemar binomial p-values comparing ``rsExtraObs`` against
    each baseline detector.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
INREPO_DIR = REPO_ROOT / "tool" / "studies" / "inrepo"
ANALYSIS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(INREPO_DIR), str(ANALYSIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import offline_mutant_gate as omg  # noqa: E402
import project_context as context  # noqa: E402
from run_smoke_v3 import PersistentProber  # noqa: E402
import run_spec_effect_v2 as v2  # noqa: E402
from run_study2_full import UnifiedProviderPool, _focused_source_context  # noqa: E402
import study2_oracle as oracle  # noqa: E402
from tool.shared.provider_pool import API_MODEL_TO_DISPLAY  # noqa: E402
from tool.method.spec_input_synthesizer import (  # noqa: E402
    assert_disjoint,
    canonical_key,
    coverage_guided_diff_inputs,
    extract_explicit_raise_info,
    is_unintended_builtin_crash,
)
from tool.method.spec_normalizer import locate_entry_node  # noqa: E402

LLM_MODELS: tuple[str, ...] = ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
MUTANT_FAMILIES: tuple[str, ...] = (
    "dispatch_fallback",
    "branch_boundary",
    "guard_negation",
    "default_return_value",
)
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\r?\n(.*?)```", re.DOTALL)


def _resolve_path(path_arg: str | Path) -> Path:
    p = Path(path_arg)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _describe_input_schema(ordinary_obs: list[dict[str, Any]]) -> tuple[set[str], str]:
    """Infer required envelope keys and a human-readable schema hint from ordinaryObs."""
    keys: set[str] = set()
    sample_inp: dict[str, Any] = {"args": [], "kwargs": {}}
    for row in ordinary_obs:
        inp = row.get("input")
        if isinstance(inp, dict):
            keys.update(inp.keys())
            sample_inp = inp
            break
    if "context" in keys:
        return keys, '{"context": {<template variable bindings>}}'
    if "construct" in keys:
        c_ex = sample_inp.get("construct") or {"args": [], "kwargs": {}}
        return (
            keys,
            '{"construct": {"args": [...], "kwargs": {...}}, "args": [...], "kwargs": {...}} '
            f'(example construct: {json.dumps(c_ex, ensure_ascii=False)})',
        )
    return keys, '{"args": [...], "kwargs": {...}}'


def _build_llm_testgen_prompt(
    task: dict[str, Any],
    source_text: str,
    ordinary_obs: list[dict[str, Any]],
    max_inputs: int = 32,
) -> str:
    """Build zero-leakage prompt using only focused source context and ordinaryObs."""
    focused_src = _focused_source_context(source_text, task["entry"], str(task.get("target") or ""))
    _, schema_hint = _describe_input_schema(ordinary_obs)
    sample_rows = [
        {"input": r["input"], "outcome": r.get("outcome")}
        for r in ordinary_obs[:6]
    ]
    return "\n\n".join([
        f"You are writing differential edge-case test inputs for Python symbol `{task['entry']}` "
        f"in `{task['source']}` (repo: `{task['repo']}`).",
        "Goal: generate diverse, valid inputs that exercise subtle branches, boundary values, "
        "truthiness/None/empty containers, type corner cases, fallback paths, and explicit error paths "
        "NOT covered by the nominal examples below.",
        f"Every input MUST follow this exact JSON envelope format:\n{schema_hint}",
        "Observed nominal examples (do NOT repeat these exact inputs):\n"
        + json.dumps(sample_rows, indent=2, ensure_ascii=False),
        f"=== Focused source context ({task['source']}) ===\n{focused_src}",
        f"Respond with ONLY a single JSON array of up to {max_inputs} diverse input objects "
        "(no markdown explanation, no code outside the JSON array). "
        "Each element must be a valid JSON object matching the envelope format above.",
    ])


def _atomic_json_safe(path: Path, data: Any) -> None:
    """Write JSON atomically with ASCII escaping so lone UTF-16 surrogates never fail."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_p = Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8", closefd=True) as fh:
            fh.write(json.dumps(data, ensure_ascii=True, indent=2) + "\n")
        tmp_p.replace(path)
    finally:
        if tmp_p.is_file():
            tmp_p.unlink(missing_ok=True)


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    return obj


def _extract_json_array(raw_text: str) -> list[Any] | None:
    """Extract the largest dict-containing array from LLM output (JSON or Python literal fallback)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    decoder = json.JSONDecoder()
    dict_lists: list[list[Any]] = []
    any_lists: list[list[Any]] = []
    texts = [m.group(1) for m in _FENCE_RE.finditer(raw_text)] + [raw_text]
    for txt in texts:
        # 1. Strict JSON arrays
        for idx, ch in enumerate(txt):
            if ch != "[":
                continue
            try:
                obj, _ = decoder.raw_decode(txt, idx)
            except ValueError:
                continue
            if isinstance(obj, list) and obj:
                if any(isinstance(x, dict) for x in obj):
                    dict_lists.append(obj)
                else:
                    any_lists.append(obj)

        # 2. Python literal arrays (handles None/True/False from LLMs)
        stripped = txt.strip()
        if "[" in stripped:
            lidx = stripped.find("[")
            ridx = stripped.rfind("]")
            if ridx > lidx:
                try:
                    lit = ast.literal_eval(stripped[lidx : ridx + 1])
                    if isinstance(lit, list) and lit:
                        conv = _tuples_to_lists(lit)
                        if any(isinstance(x, dict) for x in conv):
                            dict_lists.append(conv)
                except Exception:
                    pass

        # 3. Object-level salvage from partially malformed or truncated arrays
        if not dict_lists:
            salvaged: list[Any] = []
            pos = 0
            n = len(txt)
            while pos < n:
                if txt[pos] != "{":
                    pos += 1
                    continue
                obj = None
                end_pos = pos + 1
                try:
                    cand_obj, end_idx = decoder.raw_decode(txt, pos)
                    if isinstance(cand_obj, dict) and ("args" in cand_obj or "context" in cand_obj):
                        obj = cand_obj
                        end_pos = end_idx
                except ValueError:
                    # Find balanced brace slice for ast.literal_eval
                    depth = 0
                    in_str: str | None = None
                    esc = False
                    for j in range(pos, n):
                        c = txt[j]
                        if esc:
                            esc = False
                            continue
                        if in_str is not None:
                            if c == "\\":
                                esc = True
                            elif c == in_str:
                                in_str = None
                            continue
                        if c in ('"', "'"):
                            in_str = c
                        elif c == "{":
                            depth += 1
                        elif c == "}":
                            depth -= 1
                            if depth == 0:
                                try:
                                    lit_obj = ast.literal_eval(txt[pos : j + 1])
                                    if isinstance(lit_obj, dict) and ("args" in lit_obj or "context" in lit_obj):
                                        obj = _tuples_to_lists(lit_obj)
                                        end_pos = j + 1
                                except Exception:
                                    pass
                                break
                if obj is not None:
                    salvaged.append(obj)
                    pos = end_pos
                else:
                    pos += 1
            if salvaged:
                dict_lists.append(salvaged)

    if dict_lists:
        return max(dict_lists, key=len)
    if any_lists:
        return max(any_lists, key=len)
    return None


def _normalize_candidate_envelope(
    item: Any,
    schema_keys: set[str],
    ordinary_obs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Normalize a parsed LLM input item into the exact envelope shape expected by probe_in_project."""
    if not isinstance(item, dict):
        return None
    if "context" in schema_keys:
        ctx = item.get("context")
        if not isinstance(ctx, dict):
            return None
        return {"context": ctx}

    if "args" not in item or not isinstance(item["args"], list):
        return None
    out: dict[str, Any] = {"args": item["args"]}
    if "kwargs" in item:
        if not isinstance(item["kwargs"], dict):
            return None
        out["kwargs"] = item["kwargs"]
    elif "kwargs" in schema_keys:
        out["kwargs"] = {}

    if "construct" in schema_keys:
        c_val = item.get("construct")
        if isinstance(c_val, dict):
            c_norm: dict[str, Any] = {"args": c_val.get("args", []) if isinstance(c_val.get("args"), list) else []}
            if "kwargs" in c_val and isinstance(c_val["kwargs"], dict):
                c_norm["kwargs"] = c_val["kwargs"]
            elif any(isinstance((r.get("input") or {}).get("construct"), dict) and "kwargs" in r["input"]["construct"] for r in ordinary_obs):
                c_norm["kwargs"] = {}
            out["construct"] = c_norm
        else:
            default_c = next(
                (r["input"]["construct"] for r in ordinary_obs if isinstance((r.get("input") or {}).get("construct"), dict)),
                None,
            )
            if default_c is None:
                return None
            out["construct"] = copy.deepcopy(default_c)
    return out


def _generate_and_cache_llm_testgen_one(
    task: dict[str, Any],
    pcase: dict[str, Any],
    tar: Path,
    model: str,
    cache_path: Path,
    pool: UnifiedProviderPool,
    max_inputs: int = 32,
) -> dict[str, Any]:
    """Generate (or load cached) validated zero-leakage LLM-TestGen differential suite."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("task") == task["id"] and cached.get("model") == model:
            assert_disjoint(
                [r["input"] for r in cached.get("llmTestGenObs", [])],
                [r["input"] for r in pcase["evalObs"]],
                label=f"llm_testgen_cache:{model}:{task['id']}",
            )
            return cached

    ordinary_obs = list(pcase["ordinaryObs"])
    eval_obs = list(pcase["evalObs"])
    schema_keys, _ = _describe_input_schema(ordinary_obs)

    with context.checkout(tar) as folder:
        source_text = context.text(folder / task["source"])
        prompt = _build_llm_testgen_prompt(task, source_text, ordinary_obs, max_inputs=max_inputs)

        t_llm = time.perf_counter()
        resp = pool.ask(model=pool.resolve_model(model), prompt=prompt, temperature=0.0, max_tokens=4500)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0

        parsed_list = _extract_json_array(resp.text)
        parse_ok = parsed_list is not None
        raw_items = parsed_list or []

        t_val = time.perf_counter()
        explicit_raise_lines, explicit_exc_types = extract_explicit_raise_info(source_text, task["entry"])
        seen_keys = {canonical_key(r["input"]) for r in eval_obs + ordinary_obs}
        kept_obs: list[dict[str, Any]] = []

        with PersistentProber(task, folder, timeout_s=3.0) as prober:
            for item in raw_items:
                if len(kept_obs) >= max_inputs:
                    break
                cand = _normalize_candidate_envelope(item, schema_keys, ordinary_obs)
                if cand is None:
                    continue
                k = canonical_key(cand)
                if k in seen_keys:
                    continue
                seen_keys.add(k)

                res1 = prober.probe_one(cand)
                if not res1.get("ok"):
                    continue
                res2 = prober.probe_one(cand, use_cache=False)
                if not res2.get("ok"):
                    continue
                row1 = res1["row"]
                row2 = res2["row"]
                if row1.get("outcome") != row2.get("outcome"):
                    continue
                if is_unintended_builtin_crash(row1, explicit_raise_lines, explicit_exc_types):
                    continue
                kept_obs.append(row1)
        validate_ms = (time.perf_counter() - t_val) * 1000.0

    assert_disjoint(
        [r["input"] for r in kept_obs],
        [r["input"] for r in eval_obs],
        label=f"llm_testgen_eval:{model}:{task['id']}",
    )
    assert_disjoint(
        [r["input"] for r in kept_obs],
        [r["input"] for r in ordinary_obs],
        label=f"llm_testgen_ord:{model}:{task['id']}",
    )

    payload = {
        "task": task["id"],
        "model": model,
        "displayModel": API_MODEL_TO_DISPLAY.get(model, model),
        "temperature": 0.0,
        "parseOk": parse_ok,
        "rawCount": len(raw_items),
        "keptCount": len(kept_obs),
        "llmMs": round(llm_ms, 2),
        "validateMs": round(validate_ms, 2),
        "synthesisMs": round(llm_ms + validate_ms, 2),
        "promptTokens": int(resp.prompt_tokens),
        "completionTokens": int(resp.completion_tokens),
        "llmTestGenObs": kept_obs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_safe(cache_path, payload)
    return payload


def _generate_and_cache_cov_fuzz_one(
    task: dict[str, Any],
    pcase: dict[str, Any],
    tar: Path,
    cache_path: Path,
    max_inputs: int = 32,
) -> dict[str, Any]:
    """Generate (or load cached) deterministic zero-LLM coverage-guided fuzzing suite."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("task") == task["id"]:
            cov_inputs = [r["input"] for r in cached.get("covFuzzObs", [])]
            assert_disjoint(
                cov_inputs,
                [r["input"] for r in pcase["evalObs"]],
                label=f"cov_fuzz_cache_eval:{task['id']}",
            )
            assert_disjoint(
                cov_inputs,
                [r["input"] for r in pcase["ordinaryObs"]],
                label=f"cov_fuzz_cache_ord:{task['id']}",
            )
            return cached

    ordinary_obs = list(pcase["ordinaryObs"])
    eval_obs = list(pcase["evalObs"])
    ordinary_inputs = [r["input"] for r in ordinary_obs]
    eval_inputs = [r["input"] for r in eval_obs]

    with context.checkout(tar) as folder:
        with PersistentProber(task, folder, timeout_s=3.0) as prober:
            t0 = time.perf_counter()
            cov_res = coverage_guided_diff_inputs(
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=eval_inputs,
                max_keep=max_inputs,
                rng_seed=2027,
            )
            synth_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            kept_obs: list[dict[str, Any]] = []
            for cand in cov_res["check_inputs"]:
                res = prober.probe_one(cand)
                if res.get("ok") and isinstance(res.get("row"), dict):
                    kept_obs.append(res["row"])

    assert_disjoint(
        [r["input"] for r in kept_obs],
        eval_inputs,
        label=f"cov_fuzz_eval:{task['id']}",
    )
    assert_disjoint(
        [r["input"] for r in kept_obs],
        ordinary_inputs,
        label=f"cov_fuzz_ord:{task['id']}",
    )

    payload = {
        "task": task["id"],
        "keptCount": len(kept_obs),
        "synthesisMs": synth_ms,
        "stats": cov_res.get("stats", {}),
        "covFuzzObs": kept_obs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json_safe(cache_path, payload)
    return payload


def _find_matching_node(copied_fn: ast.AST, orig_node: ast.AST) -> ast.AST | None:
    target_type = type(orig_node)
    lineno = getattr(orig_node, "lineno", None)
    col = getattr(orig_node, "col_offset", None)
    for sub in ast.walk(copied_fn):
        if (
            type(sub) is target_type
            and getattr(sub, "lineno", None) == lineno
            and getattr(sub, "col_offset", None) == col
        ):
            return sub
    return None


def generate_default_return_mutants(
    source_text: str,
    entry: str,
    max_mutants: int = 6,
) -> list[tuple[str, str, str]]:
    """Generate AST mutants for the 4th family ``default_return_value``."""
    try:
        fn_node, _ = locate_entry_node(source_text, entry)
    except Exception:
        return []

    seen: set[str] = {source_text}
    out: list[tuple[str, str, str]] = []
    inner = oracle._walk_without_nested_defs(fn_node)

    def _try_add(tag: str, copied: ast.AST) -> None:
        if len(out) >= max_mutants:
            return
        ast.fix_missing_locations(copied)
        cand = omg._splice_fn(source_text, fn_node, copied)
        if cand is not None and cand not in seen:
            seen.add(cand)
            out.append(("default_return_value", tag, cand))

    # 1. Else-branch default return -> return None
    for node in inner:
        if len(out) >= max_mutants:
            break
        if (
            isinstance(node, ast.If)
            and len(node.orelse) == 1
            and isinstance(node.orelse[0], ast.Return)
            and node.orelse[0].value is not None
            and not (isinstance(node.orelse[0].value, ast.Constant) and node.orelse[0].value.value is None)
        ):
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node.orelse[0])
            if isinstance(sub, ast.Return):
                sub.value = ast.Constant(value=None)
                _try_add(f"drop_else_default_ret@L{node.orelse[0].lineno}", copied)

    # 2. Return constant mutations (None <-> False/""/0, True <-> False, int +/- 1)
    for node in inner:
        if len(out) >= max_mutants:
            break
        if not isinstance(node, ast.Return):
            continue
        val_node = node.value
        if val_node is None or (isinstance(val_node, ast.Constant) and val_node.value is None):
            for repl, lbl in ((False, "false"), ("", "empty_str"), (0, "zero")):
                if len(out) >= max_mutants:
                    break
                copied = copy.deepcopy(fn_node)
                sub = _find_matching_node(copied, node)
                if isinstance(sub, ast.Return):
                    sub.value = ast.Constant(value=repl)
                    _try_add(f"ret_none_to_{lbl}@L{node.lineno}", copied)
        elif isinstance(val_node, ast.Constant) and isinstance(val_node.value, bool):
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node)
            if isinstance(sub, ast.Return):
                sub.value = ast.Constant(value=not val_node.value)
                _try_add(f"ret_bool_flip@L{node.lineno}", copied)
        elif isinstance(val_node, ast.Constant) and val_node.value == "":
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node)
            if isinstance(sub, ast.Return):
                sub.value = ast.Constant(value=None)
                _try_add(f"ret_empty_str_to_none@L{node.lineno}", copied)
        elif isinstance(val_node, ast.Constant) and isinstance(val_node.value, int):
            if val_node.value == 0:
                copied = copy.deepcopy(fn_node)
                sub = _find_matching_node(copied, node)
                if isinstance(sub, ast.Return):
                    sub.value = ast.Constant(value=None)
                    _try_add(f"ret_zero_to_none@L{node.lineno}", copied)
            for delta, lbl in ((1, "plus1"), (-1, "minus1")):
                if len(out) >= max_mutants:
                    break
                copied = copy.deepcopy(fn_node)
                sub = _find_matching_node(copied, node)
                if isinstance(sub, ast.Return):
                    sub.value = ast.Constant(value=val_node.value + delta)
                    _try_add(f"ret_int_{lbl}@L{node.lineno}", copied)

    # 3. dict.get(k, default) default fallback mutation
    for node in inner:
        if len(out) >= max_mutants:
            break
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) == 2
            and isinstance(node.args[1], ast.Constant)
        ):
            repl = False if node.args[1].value is None else None
            lbl = "false" if repl is False else "none"
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node)
            if isinstance(sub, ast.Call) and len(sub.args) == 2:
                sub.args[1] = ast.Constant(value=repl)
                _try_add(f"dict_get_default_{lbl}@L{node.lineno}", copied)

    # 3b. Empty container return literals (`[]`, `{}`, `()`) -> `return None`
    for node in inner:
        if len(out) >= max_mutants:
            break
        if isinstance(node, ast.Return) and isinstance(node.value, (ast.List, ast.Dict, ast.Tuple)):
            is_empty = (
                (isinstance(node.value, ast.Dict) and not node.value.keys)
                or (isinstance(node.value, (ast.List, ast.Tuple)) and not node.value.elts)
            )
            if is_empty:
                copied = copy.deepcopy(fn_node)
                sub = _find_matching_node(copied, node)
                if isinstance(sub, ast.Return):
                    sub.value = ast.Constant(value=None)
                    _try_add(f"ret_empty_container_to_none@L{node.lineno}", copied)

    # 3c. Fallback/conditional `return expr` -> `return None`
    for node in inner:
        if len(out) >= max_mutants:
            break
        if (
            isinstance(node, ast.Return)
            and node.value is not None
            and not (isinstance(node.value, ast.Constant) and node.value.value is None)
        ):
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node)
            if isinstance(sub, ast.Return):
                sub.value = ast.Constant(value=None)
                _try_add(f"ret_expr_to_none@L{node.lineno}", copied)

    # 4. Trailing unconditional return expr -> return None
    if len(out) < max_mutants and getattr(fn_node, "body", None):
        last_stmt = fn_node.body[-1]
        if (
            isinstance(last_stmt, ast.Return)
            and last_stmt.value is not None
            and not (isinstance(last_stmt.value, ast.Constant) and last_stmt.value.value is None)
        ):
            copied = copy.deepcopy(fn_node)
            if isinstance(copied.body[-1], ast.Return):
                copied.body[-1].value = ast.Constant(value=None)
                _try_add(f"drop_trailing_ret@L{last_stmt.lineno}", copied)

    return out


def generate_equivalent_refactorings(
    source_text: str,
    entry: str,
    max_variants: int = 2,
) -> list[tuple[str, str]]:
    """Generate deterministic semantics-preserving AST refactorings for FPR testing."""
    try:
        fn_node, _ = locate_entry_node(source_text, entry)
    except Exception:
        return []

    inner = oracle._walk_without_nested_defs(fn_node)
    is_generator = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in inner)
    seen: set[str] = {source_text}
    out: list[tuple[str, str]] = []

    def _try_add(tag: str, copied: ast.AST) -> None:
        if len(out) >= max_variants:
            return
        ast.fix_missing_locations(copied)
        cand = omg._splice_fn(source_text, fn_node, copied)
        if cand is not None and cand not in seen:
            seen.add(cand)
            out.append((tag, cand))

    # 1. Double negation on an `if` condition: `if cond:` -> `if not (not cond):`
    for node in inner:
        if len(out) >= max_variants:
            break
        if isinstance(node, ast.If):
            copied = copy.deepcopy(fn_node)
            sub = _find_matching_node(copied, node)
            if isinstance(sub, ast.If):
                sub.test = ast.UnaryOp(
                    op=ast.Not(),
                    operand=ast.UnaryOp(op=ast.Not(), operand=sub.test),
                )
                _try_add(f"equiv_double_negate_if@L{node.lineno}", copied)
                break

    # 2. Hoist trailing return into a fresh temporary variable
    if len(out) < max_variants and not is_generator and getattr(fn_node, "body", None):
        last_stmt = fn_node.body[-1]
        if isinstance(last_stmt, ast.Return) and last_stmt.value is not None:
            copied = copy.deepcopy(fn_node)
            ret_stmt = copied.body[-1]
            if isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None:
                tmp_assign = ast.Assign(
                    targets=[ast.Name(id="_rs_equiv_ret", ctx=ast.Store())],
                    value=ret_stmt.value,
                )
                ret_new = ast.Return(value=ast.Name(id="_rs_equiv_ret", ctx=ast.Load()))
                copied.body[-1] = tmp_assign
                copied.body.append(ret_new)
                _try_add(f"equiv_hoist_return_tmp@L{last_stmt.lineno}", copied)

    # 3. Unreachable dead guard fallback: `if False: return None`
    if len(out) < max_variants and getattr(fn_node, "body", None):
        copied = copy.deepcopy(fn_node)
        dead_guard = ast.parse("if False:\n    return None").body[0]
        insert_pos = 1 if (copied.body and oracle._is_docstring_stmt(copied.body[0])) else 0
        copied.body.insert(insert_pos, dead_guard)
        _try_add("equiv_dead_guard", copied)

    return out


def _build_unique_probe_inputs(suites: list[list[dict[str, Any]]]) -> list[tuple[str, Any]]:
    """Deduplicate inputs across detector and evaluation suites by canonical key."""
    seen: set[str] = set()
    unique_items: list[tuple[str, Any]] = []
    for rows in suites:
        for row in rows:
            inp = row["input"]
            k = canonical_key(inp)
            if k not in seen:
                seen.add(k)
                unique_items.append((k, inp))
    return unique_items


def _probe_and_compare(
    task: dict[str, Any],
    folder: Path,
    unique_inputs: list[tuple[str, Any]],
    expected_map: dict[str, Any],
    orig_explicit_exc_types: set[str],
    timeout: int = 25,
) -> dict[str, Any] | None:
    if not unique_inputs:
        return {}
    try:
        actual = v2.probe_v2(task, folder, [inp for _, inp in unique_inputs], timeout=timeout)
    except Exception:
        return None
    diffs: dict[str, bool] = {}
    for (k, _), act_row in zip(unique_inputs, actual, strict=True):
        diffs[k] = not v2._outcomes_match_v2(
            expected_map[k],
            act_row["outcome"],
            explicit_exc_types=orig_explicit_exc_types,
        )
    return diffs


def _count_suite_diffs(rows: list[dict[str, Any]], diff_map: dict[str, bool]) -> int:
    return sum(1 for r in rows if diff_map.get(canonical_key(r["input"]), False))


def _evaluate_task_detection(
    task: dict[str, Any],
    pcase: dict[str, Any],
    sources_dir: Path,
    cov_fuzz_rows: list[dict[str, Any]],
    llm_suites: dict[str, list[dict[str, Any]]],
    llm_first_try_patches: list[dict[str, Any]],
    llm_sr_patches: list[dict[str, Any]],
    max_mutants_per_task: int = 8,
) -> dict[str, Any]:
    """Evaluate escaping mutants, equivalent refactorings, and real Attempt-1 SRs for one task."""
    tar = sources_dir / task["tarFile"]
    regime = str(task.get("testRegime") or "full")
    ord_rows = list(pcase["ordinaryObs"])
    b3_rows = list(pcase["b3ExtraObs"])
    cov_rows = list(cov_fuzz_rows)
    rs_rows = list(pcase["rsExtraObs"])
    eval_rows = list(pcase["evalObs"])
    llm_max_rows = list(llm_suites.get("deepseek-v4.1-flash", []))
    llm_plus_rows = list(llm_suites.get("qwen-3.8-flash-next", []))

    all_rows = ord_rows + b3_rows + cov_rows + rs_rows + llm_max_rows + llm_plus_rows + eval_rows
    expected_map = {canonical_key(r["input"]): r["outcome"] for r in all_rows}
    unique_inputs = _build_unique_probe_inputs([all_rows])
    pub_timeout = max(30, min(90, int(float(task.get("publicTestSeconds", 15.0)) * 3 + 20)))

    escaping_records: list[dict[str, Any]] = []
    equiv_records: list[dict[str, Any]] = []
    real_sr_records: list[dict[str, Any]] = []

    total_non_equiv = 0
    caught_native_pt = 0
    caught_smoke_pt = 0
    candidates_generated = 0

    with context.checkout(tar) as folder:
        src_path = folder / task["source"]
        orig_src = context.text(src_path)
        orig_explicit_exc_types = v2._explicit_raise_types_in_folder(folder, task.get("source"))

        # Remove non-deterministic probe inputs (e.g. wall-clock timestamp outputs)
        # whose behavior on unmodified original code disagrees with cached expected_map
        # or fluctuates across two untouched executions.
        orig_diffs_1 = _probe_and_compare(
            task, folder, unique_inputs, expected_map, orig_explicit_exc_types, timeout=45
        )
        orig_diffs_2 = _probe_and_compare(
            task, folder, unique_inputs, expected_map, orig_explicit_exc_types, timeout=45
        )
        nondet_keys = {
            k
            for k, _ in unique_inputs
            if (orig_diffs_1 or {}).get(k, False) or (orig_diffs_2 or {}).get(k, False)
        }
        if nondet_keys:
            unique_inputs = [(k, inp) for k, inp in unique_inputs if k not in nondet_keys]

        base_cands = omg.generate_realistic_mutants(
            orig_src, task["entry"], category=task["category"], max_per_family=6
        )
        ret_cands = generate_default_return_mutants(orig_src, task["entry"], max_mutants=6)
        by_fam: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for item in base_cands + ret_cands:
            by_fam[item[0]].append(item)
        ordered_cands: list[tuple[str, str, str]] = []
        while any(by_fam.values()):
            for fam in MUTANT_FAMILIES:
                if by_fam[fam]:
                    ordered_cands.append(by_fam[fam].pop(0))
        candidates_generated = len(ordered_cands)

        try:
            # 1. Mutant evaluation
            for family, tag, mut_src in ordered_cands:
                if len(escaping_records) >= max_mutants_per_task:
                    break
                src_path.write_text(mut_src, encoding="utf-8")
                diff_map = _probe_and_compare(
                    task, folder, unique_inputs, expected_map, orig_explicit_exc_types, timeout=45
                )
                if diff_map is None:
                    continue

                eval_diffs = _count_suite_diffs(eval_rows, diff_map)
                if eval_diffs == 0:
                    continue
                total_non_equiv += 1

                ord_diffs = _count_suite_diffs(ord_rows, diff_map)
                if regime == "smoke":
                    if ord_diffs > 0:
                        caught_smoke_pt += 1
                        continue
                else:
                    pub_ok, _ = v2.public_tests_v2(task, folder, timeout=pub_timeout)
                    if not pub_ok:
                        caught_native_pt += 1
                        continue

                b3_diffs = _count_suite_diffs(b3_rows, diff_map)
                cov_diffs = _count_suite_diffs(cov_rows, diff_map)
                llm_max_diffs = _count_suite_diffs(llm_max_rows, diff_map)
                llm_plus_diffs = _count_suite_diffs(llm_plus_rows, diff_map)
                rs_diffs = _count_suite_diffs(rs_rows, diff_map)

                escaping_records.append({
                    "task": task["id"],
                    "category": task["category"],
                    "cohort": task.get("cohort"),
                    "testRegime": regime,
                    "family": family,
                    "tag": tag,
                    "evalDiffs": eval_diffs,
                    "ordDiffCount": ord_diffs,
                    "b3DiffCount": b3_diffs,
                    "covFuzzDiffCount": cov_diffs,
                    "llmMaxDiffCount": llm_max_diffs,
                    "llmPlusDiffCount": llm_plus_diffs,
                    "rsDiffCount": rs_diffs,
                    "b3Killed": b3_diffs > 0,
                    "covFuzzKilled": cov_diffs > 0,
                    "llmMaxKilled": llm_max_diffs > 0,
                    "llmPlusKilled": llm_plus_diffs > 0,
                    "rsKilled": rs_diffs > 0,
                })

            # 2. Verified equivalent refactorings (LLM firstTryPass + deterministic AST equiv)
            src_path.write_text(orig_src, encoding="utf-8")
            seen_equiv_hashes: set[str] = set()

            def _eval_equiv_candidate(kind: str, tag: str, edited_files: dict[str, str]) -> None:
                blob = json.dumps(edited_files, sort_keys=True)
                digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
                if digest in seen_equiv_hashes:
                    return
                saved: dict[str, str | None] = {}
                try:
                    for rel, txt in edited_files.items():
                        p = folder / rel
                        saved[rel] = context.text(p) if p.is_file() else None
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(txt, encoding="utf-8")
                    diff_map = _probe_and_compare(
                        task, folder, unique_inputs, expected_map, orig_explicit_exc_types, timeout=45
                    )
                    if diff_map is None:
                        return
                    if _count_suite_diffs(eval_rows, diff_map) != 0:
                        return
                    if regime == "smoke":
                        if _count_suite_diffs(ord_rows, diff_map) != 0:
                            return
                    else:
                        pub_ok, _ = v2.public_tests_v2(task, folder, timeout=pub_timeout)
                        if not pub_ok:
                            return
                    seen_equiv_hashes.add(digest)
                    b3_fp = _count_suite_diffs(b3_rows, diff_map) > 0
                    cov_fp = _count_suite_diffs(cov_rows, diff_map) > 0
                    llm_max_fp = _count_suite_diffs(llm_max_rows, diff_map) > 0
                    llm_plus_fp = _count_suite_diffs(llm_plus_rows, diff_map) > 0
                    rs_fp = _count_suite_diffs(rs_rows, diff_map) > 0
                    equiv_records.append({
                        "task": task["id"],
                        "category": task["category"],
                        "testRegime": regime,
                        "sourceKind": kind,
                        "tag": tag,
                        "b3FalsePositive": b3_fp,
                        "covFuzzFalsePositive": cov_fp,
                        "llmMaxFalsePositive": llm_max_fp,
                        "llmPlusFalsePositive": llm_plus_fp,
                        "rsFalsePositive": rs_fp,
                    })
                finally:
                    for rel, old_txt in saved.items():
                        p = folder / rel
                        if old_txt is None:
                            if p.is_file():
                                p.unlink()
                        else:
                            p.write_text(old_txt, encoding="utf-8")

            for patch in llm_first_try_patches[:2]:
                _eval_equiv_candidate("llm_first_try_pass", patch["tag"], patch["editedFiles"])

            for tag, eq_src in generate_equivalent_refactorings(orig_src, task["entry"], max_variants=2):
                _eval_equiv_candidate("ast_equivalent", tag, {task["source"]: eq_src})

            # 3. Archived real Attempt-1 LLM silent regressions (if any)
            for sr_patch in llm_sr_patches:
                edited_files = sr_patch["editedFiles"]
                saved_sr: dict[str, str | None] = {}
                try:
                    for rel, txt in edited_files.items():
                        p = folder / rel
                        saved_sr[rel] = context.text(p) if p.is_file() else None
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(txt, encoding="utf-8")
                    diff_map = _probe_and_compare(
                        task, folder, unique_inputs, expected_map, orig_explicit_exc_types, timeout=45
                    )
                    if diff_map is None:
                        continue
                    eval_diffs = _count_suite_diffs(eval_rows, diff_map)
                    if eval_diffs == 0:
                        continue
                    b3_diffs = _count_suite_diffs(b3_rows, diff_map)
                    cov_diffs = _count_suite_diffs(cov_rows, diff_map)
                    llm_max_diffs = _count_suite_diffs(llm_max_rows, diff_map)
                    llm_plus_diffs = _count_suite_diffs(llm_plus_rows, diff_map)
                    rs_diffs = _count_suite_diffs(rs_rows, diff_map)
                    real_sr_records.append({
                        "task": task["id"],
                        "category": task["category"],
                        "testRegime": regime,
                        "tag": sr_patch["tag"],
                        "evalDiffs": eval_diffs,
                        "b3Killed": b3_diffs > 0,
                        "covFuzzKilled": cov_diffs > 0,
                        "llmMaxKilled": llm_max_diffs > 0,
                        "llmPlusKilled": llm_plus_diffs > 0,
                        "rsKilled": rs_diffs > 0,
                    })
                finally:
                    for rel, old_txt in saved_sr.items():
                        p = folder / rel
                        if old_txt is None:
                            if p.is_file():
                                p.unlink()
                        else:
                            p.write_text(old_txt, encoding="utf-8")
        finally:
            src_path.write_text(orig_src, encoding="utf-8")

    return {
        "task": task["id"],
        "category": task["category"],
        "testRegime": regime,
        "candidatesGenerated": candidates_generated,
        "totalNonEquivalentMutants": total_non_equiv,
        "caughtByNativePt": caught_native_pt,
        "caughtBySmokePt": caught_smoke_pt,
        "caughtByPt": caught_native_pt + caught_smoke_pt,
        "escapingPtMutants": len(escaping_records),
        "escapingMutants": escaping_records,
        "equivalentRefactorings": equiv_records,
        "realSilentRegressions": real_sr_records,
    }


def _collect_archived_attempt1_patches(
    task_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Collect archived Attempt-1 firstTryPass and silentRegression patches from disk."""
    results_dir = REPO_ROOT / "metrics"
    candidate_dirs = [
        results_dir / "study2-v5" / "trials-v5-det",
        results_dir / "study2-v5" / "trials-pilot-v5",
        results_dir / "study2-v4" / "trials-pilot-v4",
        results_dir / "study2-v4" / "trials-pilot-v4b",
    ]
    for d in sorted(results_dir.glob("study2-v2/trials-*")):
        if d.is_dir():
            candidate_dirs.append(d)

    first_try_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sr_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ft: set[tuple[str, str]] = set()
    seen_sr: set[tuple[str, str]] = set()

    for tdir in candidate_dirs:
        if not tdir.is_dir():
            continue
        is_v5 = tdir.name in ("trials-v5-det", "trials-pilot-v5")
        for arm, grp in (("ordinary", "nospec"), ("spec-before-edit", "spec")):
            for tf in sorted(tdir.glob(f"*/*/*/{arm}.json")):
                if "_shared_a1" in tf.parts:
                    continue
                try:
                    trial = json.loads(tf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                tid = str(trial.get("task") or "")
                if tid not in task_ids:
                    continue
                model = str(trial.get("model") or "")
                r_idx = int(trial.get("runIdx", 0))
                a1_path = tdir / "_shared_a1" / grp / model / f"r{r_idx}" / f"{tid}.json"
                if not a1_path.is_file():
                    a1_path = tdir / "_shared_a1" / "temp_0" / grp / model / f"r{r_idx}" / f"{tid}.json"
                if not a1_path.is_file():
                    continue
                try:
                    a1 = json.loads(a1_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                edited_files = a1.get("editedFiles") or {}
                if not a1.get("applied") or not edited_files:
                    continue

                digest = hashlib.sha256(json.dumps(edited_files, sort_keys=True).encode("utf-8")).hexdigest()
                a0 = (trial.get("attempts") or [{}])[0]
                tag = f"{tdir.name}:{arm}:{model}:r{r_idx}"

                if (
                    is_v5
                    and trial.get("firstTryPass")
                    and (tdir.name != "trials-v5-det" or trial.get("truePass"))
                    and (tid, digest) not in seen_ft
                ):
                    seen_ft.add((tid, digest))
                    first_try_by_task[tid].append({"tag": tag, "editedFiles": edited_files})
                if (
                    a0.get("editReceived")
                    and a0.get("structure")
                    and a0.get("tests")
                    and not trial.get("firstTryPass")
                    and (tid, digest) not in seen_sr
                ):
                    seen_sr.add((tid, digest))
                    sr_by_task[tid].append({"tag": tag, "editedFiles": edited_files})

    return first_try_by_task, sr_by_task


def exact_mcnemar_p(b_rs_only: int, c_other_only: int) -> float:
    """Compute exact two-sided McNemar binomial p-value from discordant counts."""
    n = b_rs_only + c_other_only
    if n == 0:
        return 1.0
    k = min(b_rs_only, c_other_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 8)


def _mcnemar_block(mutants: list[dict[str, Any]]) -> dict[str, Any]:
    comparisons = (
        ("rs_vs_b3", "b3Killed"),
        ("rs_vs_cov", "covFuzzKilled"),
        ("rs_vs_llmTestGen_deepseek_v4_1_flash", "llmMaxKilled"),
        ("rs_vs_llmTestGen_qwen_3_8_flash_next", "llmPlusKilled"),
    )
    out: dict[str, Any] = {}
    for label, other_key in comparisons:
        b = sum(1 for m in mutants if m["rsKilled"] and not m[other_key])
        c = sum(1 for m in mutants if m[other_key] and not m["rsKilled"])
        both = sum(1 for m in mutants if m["rsKilled"] and m[other_key])
        neither = sum(1 for m in mutants if not m["rsKilled"] and not m[other_key])
        out[label] = {
            "rsOnlyKills": b,
            "otherOnlyKills": c,
            "bothKilled": both,
            "neitherKilled": neither,
            "discordant": b + c,
            "pValue": exact_mcnemar_p(b, c),
        }
    ordered = sorted(out.values(), key=lambda cell: float(cell["pValue"]))
    m = len(ordered)
    running_max = 0.0
    for rank, cell in enumerate(ordered):
        adj = min(1.0, float(cell["pValue"]) * (m - rank))
        running_max = max(running_max, adj)
        cell["pValueHolm"] = round(running_max, 8)
    return out


def _detector_metrics(
    mutants: list[dict[str, Any]],
    equivs: list[dict[str, Any]],
    kill_key: str,
    fp_key: str,
    *,
    llm_calls: int,
    synth_ms_list: list[float],
    suite_sizes: list[int],
) -> dict[str, Any]:
    n_pos = len(mutants)
    n_neg = len(equivs)
    tp = sum(1 for m in mutants if m[kill_key])
    fn = n_pos - tp
    fp = sum(1 for e in equivs if e[fp_key])
    tn = n_neg - fp

    tpr = (tp / n_pos) if n_pos > 0 else 0.0
    fpr = (fp / n_neg) if n_neg > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
    mean_ms = round(sum(synth_ms_list) / len(synth_ms_list), 2) if synth_ms_list else 0.0
    total_ms = round(sum(synth_ms_list), 2) if synth_ms_list else 0.0
    mean_sz = round(sum(suite_sizes) / len(suite_sizes), 2) if suite_sizes else 0.0

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "escapingMutants": n_pos,
        "verifiedEquivalent": n_neg,
        "tpr": round(tpr, 4),
        "tprPct": round(100.0 * tpr, 2),
        "fpr": round(fpr, 4),
        "fprPct": round(100.0 * fpr, 2),
        "precision": round(precision, 4),
        "precisionPct": round(100.0 * precision, 2),
        "f1": round(f1, 4),
        "f1Pct": round(100.0 * f1, 2),
        "llmCalls": llm_calls,
        "meanSynthesisMs": mean_ms,
        "totalSynthesisMs": total_ms,
        "meanSuiteSize": mean_sz,
    }


def _summarize_slice(
    mutants: list[dict[str, Any]],
    equivs: list[dict[str, Any]],
    task_results: list[dict[str, Any]],
    pmap: dict[str, dict[str, Any]],
    cov_caches: dict[str, dict[str, Any]],
    llm_caches: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    task_ids = {tr["task"] for tr in task_results}
    b3_ms = [float(pmap[tid].get("b3SynthMs", 0.0)) for tid in task_ids]
    cov_ms = [float(cov_caches[tid]["synthesisMs"]) for tid in task_ids]
    rs_ms = [float(pmap[tid].get("rsSynthMs", 0.0)) for tid in task_ids]
    llm_max_ms = [float(llm_caches[("deepseek-v4.1-flash", tid)]["synthesisMs"]) for tid in task_ids]
    llm_plus_ms = [float(llm_caches[("qwen-3.8-flash-next", tid)]["synthesisMs"]) for tid in task_ids]

    b3_sz = [len(pmap[tid]["b3ExtraObs"]) for tid in task_ids]
    cov_sz = [len(cov_caches[tid]["covFuzzObs"]) for tid in task_ids]
    rs_sz = [len(pmap[tid]["rsExtraObs"]) for tid in task_ids]
    llm_max_sz = [len(llm_caches[("deepseek-v4.1-flash", tid)]["llmTestGenObs"]) for tid in task_ids]
    llm_plus_sz = [len(llm_caches[("qwen-3.8-flash-next", tid)]["llmTestGenObs"]) for tid in task_ids]

    detectors = {
        "b3ExtraObs": _detector_metrics(
            mutants, equivs, "b3Killed", "b3FalsePositive",
            llm_calls=0, synth_ms_list=b3_ms, suite_sizes=b3_sz,
        ),
        "covFuzzExtraObs": _detector_metrics(
            mutants, equivs, "covFuzzKilled", "covFuzzFalsePositive",
            llm_calls=0, synth_ms_list=cov_ms, suite_sizes=cov_sz,
        ),
        "llmTestGen(deepseek-v4.1-flash)": _detector_metrics(
            mutants, equivs, "llmMaxKilled", "llmMaxFalsePositive",
            llm_calls=len(task_ids), synth_ms_list=llm_max_ms, suite_sizes=llm_max_sz,
        ),
        "llmTestGen(qwen-3.8-flash-next)": _detector_metrics(
            mutants, equivs, "llmPlusKilled", "llmPlusFalsePositive",
            llm_calls=len(task_ids), synth_ms_list=llm_plus_ms, suite_sizes=llm_plus_sz,
        ),
        "rsExtraObs": _detector_metrics(
            mutants, equivs, "rsKilled", "rsFalsePositive",
            llm_calls=0, synth_ms_list=rs_ms, suite_sizes=rs_sz,
        ),
    }

    return {
        "tasks": len(task_ids),
        "candidatesGenerated": sum(tr["candidatesGenerated"] for tr in task_results),
        "totalNonEquivalentMutants": sum(tr["totalNonEquivalentMutants"] for tr in task_results),
        "caughtByNativePt": sum(tr["caughtByNativePt"] for tr in task_results),
        "caughtBySmokePt": sum(tr["caughtBySmokePt"] for tr in task_results),
        "caughtByPt": sum(tr["caughtByPt"] for tr in task_results),
        "escapingPtMutants": len(mutants),
        "verifiedEquivalentRefactorings": len(equivs),
        "detectors": detectors,
        "mcnemar": _mcnemar_block(mutants),
    }


def _summarize_fpr_breakdown(equivs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("overall", "ast_equivalent", "llm_first_try_pass"):
        sub = equivs if kind == "overall" else [e for e in equivs if e["sourceKind"] == kind]
        n = len(sub)
        if n == 0:
            out[kind] = {"count": 0}
            continue
        out[kind] = {
            "count": n,
            "b3FalsePositives": sum(1 for e in sub if e["b3FalsePositive"]),
            "covFuzzFalsePositives": sum(1 for e in sub if e["covFuzzFalsePositive"]),
            "llmMaxFalsePositives": sum(1 for e in sub if e["llmMaxFalsePositive"]),
            "llmPlusFalsePositives": sum(1 for e in sub if e["llmPlusFalsePositive"]),
            "rsFalsePositives": sum(1 for e in sub if e["rsFalsePositive"]),
            "b3FprPct": round(100.0 * sum(1 for e in sub if e["b3FalsePositive"]) / n, 2),
            "covFuzzFprPct": round(100.0 * sum(1 for e in sub if e["covFuzzFalsePositive"]) / n, 2),
            "llmMaxFprPct": round(100.0 * sum(1 for e in sub if e["llmMaxFalsePositive"]) / n, 2),
            "llmPlusFprPct": round(100.0 * sum(1 for e in sub if e["llmPlusFalsePositive"]) / n, 2),
            "rsFprPct": round(100.0 * sum(1 for e in sub if e["rsFalsePositive"]) / n, 2),
        }
    return out


def run_study2a(
    study2_dir: Path,
    out_dir: Path,
    workers: int = 6,
    max_mutants_per_task: int = 8,
    limit: int = 0,
) -> dict[str, Any]:
    """Execute the full 3-part Study 2A Escaping-Regression Detection Benchmark."""
    t_start = time.monotonic()
    manifest = json.loads((study2_dir / "manifest.json").read_text(encoding="utf-8"))
    preflight = json.loads((study2_dir / "preflight.json").read_text(encoding="utf-8"))
    pmap = {c["id"]: c for c in preflight["cases"]}
    sources_dir = study2_dir / "sources"
    tasks = list(manifest["tasks"][:limit] if limit > 0 else manifest["tasks"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = out_dir / "llm-testgen-cache"

    # Part 1: Cached Zero-Leakage LLM-TestGen (deepseek-v4.1-flash, qwen-3.8-flash-next, temperature=0.0)
    llm_jobs: list[tuple[dict[str, Any], str, Path]] = []
    llm_caches: dict[tuple[str, str], dict[str, Any]] = {}
    for task in tasks:
        for model in LLM_MODELS:
            cpath = cache_root / model / f"{task['id']}.json"
            llm_jobs.append((task, model, cpath))

    uncached = sum(1 for _, _, cp in llm_jobs if not cp.is_file())
    print(
        f"[study2a-part1] LLM-TestGen on {len(tasks)} tasks x {len(LLM_MODELS)} models "
        f"({len(llm_jobs)} total, {uncached} uncached)...",
        flush=True,
    )
    pool = UnifiedProviderPool(
        per_account_total=10,
        per_model_limits={"deepseek-v4.1-flash": 4, "qwen-3.8-flash-next": 6},
    ) if uncached > 0 else None

    if uncached > 0:
        llm_workers = max(workers, 10)
        with ThreadPoolExecutor(max_workers=llm_workers) as ex:
            futs = {
                ex.submit(
                    _generate_and_cache_llm_testgen_one,
                    t,
                    pmap[t["id"]],
                    sources_dir / t["tarFile"],
                    m,
                    cp,
                    pool,  # type: ignore[arg-type]
                    32,
                ): (m, t["id"])
                for t, m, cp in llm_jobs
            }
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                llm_caches[(res["model"], res["task"])] = res
                done += 1
                if done % 15 == 0 or done == len(llm_jobs):
                    print(
                        f"  [llm-testgen {done}/{len(llm_jobs)}] {res['model']} {res['task']} "
                        f"parseOk={res['parseOk']} kept={res['keptCount']}/{res['rawCount']}",
                        flush=True,
                    )
    else:
        for t, m, cp in llm_jobs:
            res = json.loads(cp.read_text(encoding="utf-8"))
            assert_disjoint(
                [r["input"] for r in res.get("llmTestGenObs", [])],
                [r["input"] for r in pmap[t["id"]]["evalObs"]],
                label=f"llm_testgen_cache:{m}:{t['id']}",
            )
            llm_caches[(m, t["id"])] = res

    # Part 1b: Cached Zero-LLM Coverage-Guided Fuzzing (coverage_guided_diff_inputs)
    cov_cache_root = out_dir / "cov-fuzz-cache"
    cov_jobs = [(t, cov_cache_root / f"{t['id']}.json") for t in tasks]
    cov_caches: dict[str, dict[str, Any]] = {}
    cov_uncached = sum(1 for _, cp in cov_jobs if not cp.is_file())
    print(
        f"[study2a-part1b] Cov-Guided Fuzz (0 LLM) on {len(tasks)} tasks ({cov_uncached} uncached)...",
        flush=True,
    )
    if cov_uncached > 0:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _generate_and_cache_cov_fuzz_one,
                    t,
                    pmap[t["id"]],
                    sources_dir / t["tarFile"],
                    cp,
                    32,
                ): t["id"]
                for t, cp in cov_jobs
            }
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                cov_caches[res["task"]] = res
                done += 1
                if done % 15 == 0 or done == len(cov_jobs):
                    print(
                        f"  [cov-fuzz {done}/{len(cov_jobs)}] {res['task']} "
                        f"kept={res['keptCount']} ms={res['synthesisMs']}",
                        flush=True,
                    )
    else:
        for t, cp in cov_jobs:
            cov_caches[t["id"]] = _generate_and_cache_cov_fuzz_one(
                t, pmap[t["id"]], sources_dir / t["tarFile"], cp, 32
            )

    # Part 2: Defect Pool + Verified Equivalent Refactorings (0 LLM calls)
    task_ids = {t["id"] for t in tasks}
    first_try_by_task, sr_by_task = _collect_archived_attempt1_patches(task_ids)
    print(
        f"[study2a-part2] Evaluating AST mutants (max_per_task={max_mutants_per_task}), "
        f"equivalent refactorings, and {sum(len(v) for v in sr_by_task.values())} archived Attempt-1 SRs "
        f"(workers={workers})...",
        flush=True,
    )

    task_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _evaluate_task_detection,
                t,
                pmap[t["id"]],
                sources_dir,
                cov_caches[t["id"]]["covFuzzObs"],
                {m: llm_caches[(m, t["id"])]["llmTestGenObs"] for m in LLM_MODELS},
                first_try_by_task.get(t["id"], []),
                sr_by_task.get(t["id"], []),
                max_mutants_per_task,
            ): t["id"]
            for t in tasks
        }
        for idx, fut in enumerate(as_completed(futs), 1):
            tr = fut.result()
            task_results.append(tr)
            if idx % 15 == 0 or idx == len(tasks):
                print(
                    f"  [detect {idx}/{len(tasks)}] {tr['task']} "
                    f"escaping={tr['escapingPtMutants']} nonEquiv={tr['totalNonEquivalentMutants']} "
                    f"equiv={len(tr['equivalentRefactorings'])}",
                    flush=True,
                )

    task_results.sort(key=lambda r: r["task"])
    all_mutants = [m for tr in task_results for m in tr["escapingMutants"]]
    all_equivs = [e for tr in task_results for e in tr["equivalentRefactorings"]]
    all_real_srs = [s for tr in task_results for s in tr["realSilentRegressions"]]

    # Part 3: Statistical Summary
    by_cohort = {
        reg: _summarize_slice(
            [m for m in all_mutants if m["testRegime"] == reg],
            [e for e in all_equivs if e["testRegime"] == reg],
            [tr for tr in task_results if tr["testRegime"] == reg],
            pmap,
            cov_caches,
            llm_caches,
        )
        for reg in sorted({tr["testRegime"] for tr in task_results})
    }
    by_category = {
        cat: _summarize_slice(
            [m for m in all_mutants if m["category"] == cat],
            [e for e in all_equivs if e["category"] == cat],
            [tr for tr in task_results if tr["category"] == cat],
            pmap,
            cov_caches,
            llm_caches,
        )
        for cat in sorted({tr["category"] for tr in task_results})
    }
    by_family: dict[str, Any] = {}
    for fam in MUTANT_FAMILIES:
        sub_m = [m for m in all_mutants if m["family"] == fam]
        by_family[fam] = {
            "escapingPtMutants": len(sub_m),
            "detectors": {
                "b3ExtraObs": _detector_metrics(
                    sub_m, all_equivs, "b3Killed", "b3FalsePositive",
                    llm_calls=0, synth_ms_list=[], suite_sizes=[],
                ),
                "covFuzzExtraObs": _detector_metrics(
                    sub_m, all_equivs, "covFuzzKilled", "covFuzzFalsePositive",
                    llm_calls=0, synth_ms_list=[], suite_sizes=[],
                ),
                "llmTestGen(deepseek-v4.1-flash)": _detector_metrics(
                    sub_m, all_equivs, "llmMaxKilled", "llmMaxFalsePositive",
                    llm_calls=len(tasks), synth_ms_list=[], suite_sizes=[],
                ),
                "llmTestGen(qwen-3.8-flash-next)": _detector_metrics(
                    sub_m, all_equivs, "llmPlusKilled", "llmPlusFalsePositive",
                    llm_calls=len(tasks), synth_ms_list=[], suite_sizes=[],
                ),
                "rsExtraObs": _detector_metrics(
                    sub_m, all_equivs, "rsKilled", "rsFalsePositive",
                    llm_calls=0, synth_ms_list=[], suite_sizes=[],
                ),
            },
            "mcnemar": _mcnemar_block(sub_m),
        }

    llm_testgen_stats = {}
    for model in LLM_MODELS:
        rows = [llm_caches[(model, t["id"])] for t in tasks]
        n_m = len(rows)
        llm_testgen_stats[model] = {
            "displayModel": API_MODEL_TO_DISPLAY.get(model, model),
            "calls": n_m,
            "parseOkCount": sum(1 for r in rows if r["parseOk"]),
            "meanRawCount": round(sum(r["rawCount"] for r in rows) / n_m, 2) if n_m else 0.0,
            "meanKeptCount": round(sum(r["keptCount"] for r in rows) / n_m, 2) if n_m else 0.0,
            "minKeptCount": min((r["keptCount"] for r in rows), default=0),
            "meanSynthesisMs": round(sum(r["synthesisMs"] for r in rows) / n_m, 2) if n_m else 0.0,
            "totalPromptTokens": sum(r["promptTokens"] for r in rows),
            "totalCompletionTokens": sum(r["completionTokens"] for r in rows),
        }

    real_sr_section = {
        "count": len(all_real_srs),
        "b3Kills": sum(1 for r in all_real_srs if r["b3Killed"]),
        "covFuzzKills": sum(1 for r in all_real_srs if r["covFuzzKilled"]),
        "llmMaxKills": sum(1 for r in all_real_srs if r["llmMaxKilled"]),
        "llmPlusKills": sum(1 for r in all_real_srs if r["llmPlusKilled"]),
        "rsKills": sum(1 for r in all_real_srs if r["rsKilled"]),
        "items": all_real_srs,
    }

    summary = {
        "study": "Study 2A: Escaping-Regression Detection Benchmark",
        "study2Dir": study2_dir.name,
        "taskCount": len(tasks),
        "maxMutantsPerTask": max_mutants_per_task,
        "elapsedSeconds": round(time.monotonic() - t_start, 2),
        "llmTestGenStats": llm_testgen_stats,
        "overall": _summarize_slice(all_mutants, all_equivs, task_results, pmap, cov_caches, llm_caches),
        "byCohort": by_cohort,
        "byCategory": by_category,
        "byMutantFamily": by_family,
        "equivalentVerification": {
            "tasksCovered": len({e["task"] for e in all_equivs}),
            "totalVerifiedEquivalent": len(all_equivs),
            "fprBreakdown": _summarize_fpr_breakdown(all_equivs),
        },
        "realAttempt1SilentRegressions": real_sr_section,
    }

    mutants_payload = {
        "study2Dir": study2_dir.name,
        "taskCount": len(tasks),
        "perTaskCounts": [
            {
                "task": tr["task"],
                "category": tr["category"],
                "testRegime": tr["testRegime"],
                "candidatesGenerated": tr["candidatesGenerated"],
                "totalNonEquivalentMutants": tr["totalNonEquivalentMutants"],
                "caughtByNativePt": tr["caughtByNativePt"],
                "caughtBySmokePt": tr["caughtBySmokePt"],
                "caughtByPt": tr["caughtByPt"],
                "escapingPtMutants": tr["escapingPtMutants"],
                "equivalentRefactoringsCount": len(tr["equivalentRefactorings"]),
            }
            for tr in task_results
        ],
        "escapingMutants": all_mutants,
        "equivalentRefactorings": all_equivs,
        "realAttempt1SilentRegressions": all_real_srs,
    }

    _atomic_json_safe(out_dir / "summary.json", summary)
    _atomic_json_safe(out_dir / "mutants.json", mutants_payload)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study2-dir", default="metrics/study2-v5")
    ap.add_argument("--out-dir", default="metrics/study2a-detection")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-mutants-per-task", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run_study2a(
        study2_dir=_resolve_path(args.study2_dir),
        out_dir=_resolve_path(args.out_dir),
        workers=args.workers,
        max_mutants_per_task=args.max_mutants_per_task,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
