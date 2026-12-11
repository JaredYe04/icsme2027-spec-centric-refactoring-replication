"""Unified 6-arm Study 2 benchmark runner (N = 120 real Python repository tasks).

Executes all 6 experimental conditions:
  - ordinary (B1: neutral instruction + source + legacy smoke checks)
  - testgen-loop (B2: pre-edit LLM regression tests + legacy smoke checks)
  - spec-before-edit (A1: post-source Agile-SOFL contract on all attempts + legacy smoke checks, no X_f)
  - diff-check-only (B3: blind fuzzing diff check + raw counterexample feedback)
  - refactorseal-no-rule-fb (A2: structure-first editing + spec-guided X_f + raw counterexamples)
  - refactorseal (Ours: pure structure-first editing + spec-guided X_f + crisp on-demand 4-part rule-attributed repair)

Shared invariants:
  - UnifiedProviderPool (default temperature=0.0, B=4 attempts)
  - Shared AST-anchored edit harness (ast_edit_harness.apply_edits_with_repair)
  - Shared structural oracle (study2_oracle.check_structure_study2) with diagnostic reason
  - Hard zero-leakage check: canonical(X_f) & canonical(O_eval) == empty
"""

from __future__ import annotations

import ast
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
INREPO_DIR = Path(__file__).resolve().parent
if str(INREPO_DIR) not in sys.path:
    sys.path.insert(0, str(INREPO_DIR))

import project_context as context
import run_spec_effect_v2 as v2
import study2_oracle as oracle
from arm_testgen_loop import (
    generate_and_filter_regression_tests,
    run_augmented_project_tests,
    run_generated_tests_only,
)
from tool.shared.provider_pool import (
    API_MODEL_TO_DISPLAY,
    PoolResponse,
    UnifiedProviderPool,
)
from tool.method.ast_edit_harness import apply_edits_with_repair
from tool.method.rule_feedback import format_raw_feedback, format_rule_level_feedback
from tool.method.spec_input_synthesizer import assert_disjoint, canonical_key

try:
    from tool.method.rule_feedback import format_rollback_delta_feedback
except ImportError:
    def format_rollback_delta_feedback(
        kept_summary: str,
        rejected_reason: str,
        next_feedback: str,
    ) -> str:
        """Fallback 3-part rollback delta formatter if rule_feedback is older."""
        return (
            f"[Kept Best State]\n"
            f"Rolled back to your {kept_summary}. "
            f"Keep its refactored structure intact.\n\n"
            f"[Why Last Attempt Was Rejected]\n"
            f"{rejected_reason}\n\n"
            f"[Remaining Behavioral Fixes Needed]\n"
            f"{next_feedback}"
        )

ARMS: tuple[str, ...] = (
    "ordinary",
    "testgen-loop",
    "spec-before-edit",
    "diff-check-only",
    "refactorseal-no-rule-fb",
    "refactorseal",
)

_V5_DIR = REPO_ROOT / "metrics" / "study2-v5"
_V4_DIR = REPO_ROOT / "metrics" / "study2-v4"
_V3_DIR = REPO_ROOT / "metrics" / "study2-v3"
STUDY2_DIR = (
    _V5_DIR
    if (_V5_DIR / "manifest.json").is_file()
    else (_V4_DIR if (_V4_DIR / "manifest.json").is_file() else _V3_DIR)
)
SOURCES_DIR = STUDY2_DIR / "sources"
MANIFEST_PATH = STUDY2_DIR / "manifest.json"
PREFLIGHT_PATH = STUDY2_DIR / "preflight.json"

LOCAL_EXEC_SEM = threading.Semaphore(6)
_A1_CACHE_GUARD = threading.Lock()
_A1_INFLIGHT: dict[Path, threading.Event] = {}


class _PromptCachingPool:
    """Thread-safe arm-agnostic content-addressed (model, T, prompt) cache wrapper."""

    def __init__(self, pool: UnifiedProviderPool, cache_dir: Path) -> None:
        self._pool = pool
        self._cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)

    def ask(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 6500,
    ) -> PoolResponse:
        api_model = self._pool.resolve_model(model)
        display_name = API_MODEL_TO_DISPLAY.get(api_model, api_model)
        key_payload = f"{api_model}\0{float(temperature):g}\0{int(max_tokens)}\0{system or ''}\0{prompt}".encode("utf-8")
        h = hashlib.sha256(key_payload).hexdigest()
        cpath = self._cache_dir / api_model / h[:2] / f"{h}.json"

        while True:
            with self._lock:
                if cpath.is_file():
                    cached = json.loads(cpath.read_text(encoding="utf-8"))
                    return PoolResponse(
                        text=str(cached["text"]),
                        model=api_model,
                        display_name=display_name,
                        account_slot="cache",
                        prompt_tokens=int(cached["promptTokens"]),
                        completion_tokens=int(cached["completionTokens"]),
                        latency_s=float(cached["latencyS"]),
                        retries=0,
                    )
                ev = self._inflight.get(h)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[h] = ev
                    is_owner = True
                else:
                    is_owner = False
            if not is_owner:
                ev.wait()
                continue
            try:
                resp = self._pool.ask(
                    model=model,
                    prompt=prompt,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                cpath.parent.mkdir(parents=True, exist_ok=True)
                context.atomic_json(
                    cpath,
                    {
                        "text": resp.text,
                        "promptTokens": int(resp.prompt_tokens),
                        "completionTokens": int(resp.completion_tokens),
                        "latencyS": float(resp.latency_s),
                    },
                )
                return resp
            finally:
                with self._lock:
                    done_ev = self._inflight.pop(h, None)
                    if done_ev is not None:
                        done_ev.set()


def _run_pub_tests_guarded(
    arm: str,
    task: dict[str, Any],
    folder: Path,
    extra_test_rel: str | None,
    extra_test_src: str,
    timeout: int,
) -> tuple[bool, str]:
    for try_idx in range(2):
        with LOCAL_EXEC_SEM:
            if arm == "testgen-loop" and extra_test_rel:
                ok, rep = run_augmented_project_tests(task, folder, extra_test_rel, extra_test_src, timeout=timeout)
            else:
                ok, rep = v2.public_tests_v2(task, folder, timeout=timeout)
        if ok or try_idx == 1 or ("exceeded" not in rep.lower() or "seconds" not in rep.lower()):
            return ok, rep
    return ok, rep


def _run_compare_guarded(
    task: dict[str, Any],
    folder: Path,
    expected: list[dict[str, Any]],
    *,
    structure_ok: bool,
    timeout: int,
) -> dict[str, Any]:
    with LOCAL_EXEC_SEM:
        return v2.compare_answers_v2(task, folder, expected, structure_ok=structure_ok, timeout=timeout)


def _shared_a1_cache_path(
    shared_a1_dir: Path,
    a1_group: str,
    api_model: str,
    run_idx: int,
    task_id: str,
    temperature: float,
) -> Path:
    """Return temperature-isolated Attempt-1 cache path (preserving legacy 0.2 layout)."""
    if abs(float(temperature) - 0.2) < 1e-9:
        base = shared_a1_dir
    else:
        base = shared_a1_dir / f"temp_{float(temperature):g}"
    return base / a1_group / api_model / f"r{run_idx}" / f"{task_id}.json"


def _get_or_create_shared_a1(
    cache_path: Path,
    pool: UnifiedProviderPool,
    api_model: str,
    prompt: str,
    allowed: list[str],
    tar: Path,
    task: dict[str, Any],
    temperature: float,
) -> dict[str, Any]:
    """Generate Attempt 1 once per (model, run, task, temperature) for structure-first conditions."""
    while True:
        with _A1_CACHE_GUARD:
            if cache_path.is_file():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if abs(float(cached.get("temperature", 0.2)) - float(temperature)) < 1e-9:
                    return cached
            ev = _A1_INFLIGHT.get(cache_path)
            if ev is None:
                ev = threading.Event()
                _A1_INFLIGHT[cache_path] = ev
                is_owner = True
            else:
                is_owner = False
        if not is_owner:
            ev.wait()
            continue
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            t_llm = time.perf_counter()
            resp = pool.ask(model=api_model, prompt=prompt, temperature=temperature, max_tokens=6500)
            edit_s = time.perf_counter() - t_llm
            pt = int(resp.prompt_tokens)
            ct = int(resp.completion_tokens)
            with context.checkout(tar) as tmp_folder:
                t_apply = time.perf_counter()
                apply_res = apply_edits_with_repair(
                    allowed_paths=allowed,
                    folder=tmp_folder,
                    raw_answer=resp.text,
                    llm_pool=pool,
                    model=api_model,
                    temperature=temperature,
                )
                if apply_res["formatRepairs"] > 0:
                    edit_s += time.perf_counter() - t_apply
                edited_files = _source_files(task, tmp_folder) if apply_res["applied"] else {}
            payload = {
                "temperature": float(temperature),
                "applied": bool(apply_res["applied"]),
                "error": str(apply_res.get("error") or ""),
                "formatRepairs": int(apply_res["formatRepairs"]),
                "promptTokens": pt,
                "completionTokens": ct,
                "agentEditS": round(edit_s, 4),
                "editedFiles": edited_files,
            }
            context.atomic_json(cache_path, payload)
            return payload
        finally:
            with _A1_CACHE_GUARD:
                done_ev = _A1_INFLIGHT.pop(cache_path, None)
                if done_ev is not None:
                    done_ev.set()


def _prewarm_shared_a1(
    a1_group: str,
    task: dict[str, Any],
    pcase: dict[str, Any],
    tar: Path,
    api_model: str,
    run_idx: int,
    pool: UnifiedProviderPool,
    shared_a1_dir: Path,
    temperature: float = 0.0,
) -> tuple[str, str, int, str]:
    cache_p = _shared_a1_cache_path(shared_a1_dir, a1_group, api_model, run_idx, task["id"], temperature)
    if cache_p.is_file():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if abs(float(cached.get("temperature", 0.2)) - float(temperature)) < 1e-9:
            return a1_group, api_model, run_idx, task["id"]
    contract_text = pcase["contractText"] if a1_group == "spec" else None
    with context.checkout(tar) as folder:
        prompt = _build_edit_prompt(task, folder, "", contract_text, pcase["ordinaryObs"])
    allowed = _editable_paths(task)
    _get_or_create_shared_a1(cache_p, pool, api_model, prompt, allowed, tar, task, temperature)
    return a1_group, api_model, run_idx, task["id"]


def _editable_paths(task: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys([task["source"], task["destination"]]))


def _source_files(task: dict[str, Any], folder: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in _editable_paths(task):
        p = folder / rel
        if p.is_file():
            out[rel] = context.text(p)
    return out


def _restore_files(folder: Path, target_files: dict[str, str], allowed_paths: list[str]) -> None:
    for rel_p in allowed_paths:
        p = folder / rel_p
        if rel_p in target_files:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(target_files[rel_p], encoding="utf-8")
        elif p.is_file():
            p.unlink()


def _node_span(node: ast.AST) -> tuple[int, int]:
    decs = getattr(node, "decorator_list", ())
    lineno = int(getattr(node, "lineno", 1))
    start = min([int(getattr(d, "lineno", lineno)) for d in decs] + [lineno])
    end = int(getattr(node, "end_lineno", None) or lineno)
    return start, end


def _focused_source_context(
    source_text: str,
    entry_name: str,
    target_name: str = "",
    max_full_lines: int = 250,
) -> str:
    """Return verbatim full file if <=250 lines, else an equalized focused context slice."""
    lines = source_text.splitlines()
    if len(lines) <= max_full_lines:
        return source_text
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return source_text

    spans: list[tuple[int, int]] = []
    body = tree.body
    # 1. Module docstring, imports, and compact module-level constants
    if body and oracle._is_docstring_stmt(body[0]):
        spans.append(_node_span(body[0]))
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            spans.append(_node_span(stmt))
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            s, e = _node_span(stmt)
            if (e - s + 1) <= 40:
                spans.append((s, e))

    # 2. Target entry symbol & enclosing class context (if method)
    entry_node = None
    enclosing_cls: ast.ClassDef | None = None
    parts = [p.strip() for p in entry_name.split(".") if p.strip()]
    if len(parts) >= 2:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == parts[0]:
                enclosing_cls = stmt
                for mem in stmt.body:
                    if isinstance(mem, (ast.FunctionDef, ast.AsyncFunctionDef)) and mem.name == parts[-1]:
                        entry_node = mem
                        break
                break
    if entry_node is None:
        try:
            entry_node, _ = oracle.locate_entry_node(source_text, entry_name)
        except ValueError:
            entry_node = None
    if entry_node is None:
        return source_text

    if enclosing_cls is None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cs, ce = _node_span(stmt)
                if cs <= entry_node.lineno <= ce:
                    enclosing_cls = stmt
                    break

    called_names = oracle._call_names(entry_node)
    for ref in ast.walk(entry_node):
        if isinstance(ref, ast.Name):
            called_names.add(ref.id)

    if enclosing_cls is not None:
        cs, ce = _node_span(enclosing_cls)
        if (ce - cs + 1) <= 180:
            spans.append((cs, ce))
        else:
            # Class header + class attributes + target method + directly called methods
            first_method_line = next(
                (
                    _node_span(m)[0]
                    for m in enclosing_cls.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                ce + 1,
            )
            spans.append((cs, min(ce, max(cs, first_method_line - 1))))
            spans.append(_node_span(entry_node))
            for mem in enclosing_cls.body:
                if isinstance(mem, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    ms, me = _node_span(mem)
                    if (me - ms + 1) <= 25:
                        spans.append((ms, me))
                elif isinstance(mem, (ast.FunctionDef, ast.AsyncFunctionDef)) and mem.name in called_names:
                    spans.append(_node_span(mem))
    else:
        spans.append(_node_span(entry_node))

    # Optional target symbol (e.g., extracted helper) if distinct from entry
    if target_name and target_name != entry_name:
        try:
            t_node, _ = oracle.locate_entry_node(source_text, target_name)
            spans.append(_node_span(t_node))
            called_names.update(oracle._call_names(t_node))
        except ValueError:
            pass

    # 3. Directly called module-level helpers
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in called_names:
            spans.append(_node_span(stmt))

    # Merge overlapping or nearly-adjacent spans (gap <= 3 lines)
    norm_spans = sorted((max(1, s), min(len(lines), e)) for s, e in spans if s <= e)
    merged: list[tuple[int, int]] = []
    for s, e in norm_spans:
        if merged and s <= merged[-1][1] + 4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    chunks: list[str] = [
        f"# Focused context ({len(lines)} total lines in file; showing exact verbatim line slices):"
    ]
    prev_end = 0
    for s, e in merged:
        if s > prev_end + 1:
            chunks.append(f"# ... [omitted L{prev_end + 1}-L{s - 1}] ...")
        chunks.append(f"# --- L{s}-L{e} ---")
        chunks.extend(lines[s - 1 : e])
        prev_end = e
    if prev_end < len(lines):
        chunks.append(f"# ... [omitted L{prev_end + 1}-L{len(lines)}] ...")
    return "\n".join(chunks)


def _build_edit_prompt(
    task: dict[str, Any],
    folder: Path,
    feedback: str,
    contract_text: str | None,
    ordinary_obs: list[dict[str, Any]],
    original_entry_snippet: str | None = None,
) -> str:
    instruction = str(task.get("instruction") or "").strip()
    parts = [
        instruction,
        f"Target entry symbol: '{task['entry']}' in '{task['source']}'; "
        f"target destination symbol: '{task['target']}' in '{task['destination']}'.",
        "Edit only the listed source files. Keep all externally observable behavior, signatures, and exception semantics identical.",
        "You MUST apply concrete structural code changes satisfying the refactoring instruction on your very first edit; returning unmodified source code will be rejected.",
        "Respond with ONLY one JSON object of this exact form:\n"
        f'{{"edits": [{{"path": "{task["source"]}", "symbol": "{task["entry"]}", "action": "replace", "code": "complete def/method code"}}]}}'
        '\nAllowed actions: "replace", "insert_after", "insert_before", "add_import", "create". '
        'When extracting a new helper in the same file, include edits defining each helper ("insert_before" or "insert_after") and one edit updating the entry symbol ("replace"). '
        + (
            f'When relocating rules to new module "{task["destination"]}", include one edit creating it '
            f'({{"path": "{task["destination"]}", "action": "create", "code": "...complete module..."}}), '
            f'one edit adding the import in "{task["source"]}" ("add_import"), and one edit updating "{task["entry"]}" ("replace"). '
            if task["source"] != task["destination"]
            else ""
        )
        + "Prefer symbol-level edits using the exact qualified symbol name (e.g. 'ClassName.method'). "
        'For module-level constants or partial edits where symbol replacement does not apply, you may use {"path": "...", "before": "exact text", "after": "replacement"}.',
    ]
    if feedback:
        parts.append("Previous attempt feedback (fix all remaining issues):\n" + feedback)
    for rel in _editable_paths(task):
        p = folder / rel
        if p.is_file():
            raw_content = context.text(p)
            content = (
                _focused_source_context(raw_content, task["entry"], str(task.get("target") or ""))
                if rel.endswith(".py")
                else raw_content
            )
        else:
            content = "(new file)"
        parts.append(f"=== {rel} ===\n{content}")
    if feedback and original_entry_snippet:
        parts.append(
            f"=== Original '{task['entry']}' before refactoring (read-only behavioral reference — preserve exact outputs and exceptions while keeping the refactored structure) ===\n"
            + original_entry_snippet
        )
    if contract_text is not None:
        parts.append(contract_text)
    return "\n\n".join(parts)


def _category_repair_hint(category: str, struct_reason: str) -> str:
    if category in ("consolidate_dispatch", "declarative_rule_table"):
        return (
            f"\nNote: Current refactored structure passed ({struct_reason}); preserve this refactored structure "
            "(do NOT re-introduce imperative if/elif branches above the structural threshold) "
            "and fix the behavioral mismatches by adjusting the lookup table/mapping/rule entries in place."
        )
    if category in ("flatten_nested_conditionals", "normalize_guard_algebra"):
        return (
            f"\nNote: Current refactored structure passed ({struct_reason}); preserve this flattened guard structure "
            "(do NOT re-introduce deep nested if-blocks) "
            "and fix the behavioral mismatches by checking early-return conditions, negations, and fallthrough paths in place."
        )
    if category in ("extract_decision_helper", "extract_decompose_helper", "decompose_multistage", "relocate_shared_module"):
        return (
            f"\nNote: Current refactored structure passed ({struct_reason}); preserve the extracted helper decomposition "
            "(do NOT inline it back into a monolithic function) "
            "and fix the behavioral mismatches in the helper/caller logic in place."
        )
    return (
        f"\nNote: Current refactored structure passed ({struct_reason}); preserve this refactored structure "
        "and fix the behavioral mismatches in place."
    )


def _rotate_evidence_mismatches(ev: dict[str, Any], offset: int) -> dict[str, Any]:
    mms = list(ev.get("mismatches") or [])
    if offset <= 0 or len(mms) <= 1:
        return ev
    shift = (offset * 3) % len(mms)
    if shift == 0:
        shift = 1
    out = dict(ev)
    out["mismatches"] = mms[shift:] + mms[:shift]
    return out


def run_single_trial(
    pool: UnifiedProviderPool,
    model: str,
    task: dict[str, Any],
    arm: str,
    preflight_case: dict[str, Any],
    tar: Path,
    run_idx: int = 0,
    temperature: float = 0.0,
    max_attempts: int = 4,
    test_regime: str = "cohort",
    shared_a1_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one Study 2 refactoring trial under the unified 6-arm protocol."""
    assert arm in ARMS, f"Unknown arm {arm}"
    api_model = pool.resolve_model(model)
    display_model = API_MODEL_TO_DISPLAY.get(api_model, api_model)
    eff_regime = str(task.get("testRegime") or "full") if test_regime == "cohort" else test_regime

    eval_obs = preflight_case["evalObs"]
    ordinary_obs = preflight_case["ordinaryObs"]
    assert_disjoint(
        [r["input"] for r in ordinary_obs + preflight_case["b3ExtraObs"] + preflight_case["rsExtraObs"]],
        [r["input"] for r in eval_obs],
        label=f"trial:{task['id']}",
    )

    use_spec_upfront = arm in ("spec-before-edit", "refactorseal-no-rule-fb", "refactorseal")
    use_checker = arm in ("diff-check-only", "refactorseal-no-rule-fb", "refactorseal")
    use_rule_fb = arm == "refactorseal"
    a1_group = "spec" if use_spec_upfront else "nospec"
    if arm == "diff-check-only":
        extra_obs = preflight_case["b3ExtraObs"]
        input_synth_ms = float(preflight_case.get("b3SynthMs", 0.0))
    elif arm in ("refactorseal-no-rule-fb", "refactorseal"):
        extra_obs = preflight_case["rsExtraObs"]
        input_synth_ms = float(preflight_case.get("rsSynthMs", 0.0))
    else:
        extra_obs = []
        input_synth_ms = 0.0

    spec_recovery_ms = (
        float(preflight_case.get("specRecoveryMs", 1.5))
        if (use_spec_upfront or arm in ("refactorseal-no-rule-fb", "refactorseal"))
        else 0.0
    )
    contract_text = preflight_case["contractText"] if use_spec_upfront else None

    prompt_tokens = 0
    completion_tokens = 0
    agent_edit_s = 0.0
    check_s = 0.0
    format_repairs = 0
    invalid_edits = 0

    b2_meta: dict[str, Any] = {}
    feedback = ""
    last_behavioral_fb = ""
    first_eval: dict[str, Any] | None = None
    attempts_log: list[dict[str, Any]] = []
    last_tested_files: dict[str, str] | None = None
    last_public_tests_ok: bool | None = None
    last_dev_pytest_files: dict[str, str] | None = None
    last_dev_pytest_ok: bool | None = None
    last_checker_files: dict[str, str] | None = None
    last_checker_agrees: bool | None = None

    def _format_smoke_failures(mismatches: list[dict[str, Any]], ans_status: str) -> str:
        if ans_status == "unavailable":
            return "Nominal smoke check crashed or timed out during candidate execution."
        lines = []
        for mm in mismatches[:3]:
            inp_s = json.dumps(mm.get("input"), ensure_ascii=False, sort_keys=True, default=str)
            exp_s = json.dumps(mm.get("expected"), ensure_ascii=False, sort_keys=True, default=str)
            act_s = json.dumps(mm.get("actual"), ensure_ascii=False, sort_keys=True, default=str)
            lines.append(f"Nominal smoke input {inp_s}: expected {exp_s}; observed {act_s}.")
        if len(mismatches) > 3:
            lines.append(f"... and {len(mismatches) - 3} more nominal smoke mismatch(es).")
        return "\n".join(lines)

    with context.checkout(tar) as folder:
        original_files = _source_files(task, folder)
        original_entry_snippet: str | None = None
        try:
            src_text = original_files.get(task["source"], "")
            if src_text:
                entry_node = context.definition(src_text, task["entry"])
                end_ln = getattr(entry_node, "end_lineno", entry_node.lineno)
                entry_lines = src_text.splitlines()[entry_node.lineno - 1 : end_ln]
                if len(entry_lines) > 140:
                    entry_lines = entry_lines[:140] + ["# ... (truncated)"]
                original_entry_snippet = "\n".join(entry_lines)
        except Exception:
            original_entry_snippet = None

        extra_test_rel: str | None = None
        extra_test_src: str = ""
        if arm == "testgen-loop":
            src_node = context.definition(original_files[task["source"]], task["entry"])
            snippet = "\n".join(original_files[task["source"]].splitlines()[src_node.lineno - 1 : src_node.end_lineno])
            b2_meta = generate_and_filter_regression_tests(
                llm_pool=pool,
                model=api_model,
                task=task,
                folder=folder,
                source_snippet=snippet,
                temperature=temperature,
            )
            pt, ct = b2_meta.get("tokens", (0, 0))
            prompt_tokens += pt
            completion_tokens += ct
            input_synth_ms = round(float(b2_meta.get("synthTimeS", 0.0)) * 1000.0, 2)
            if b2_meta.get("keptCount", 0) > 0:
                extra_test_rel = b2_meta["testFileRel"]
                extra_test_src = b2_meta["testSource"]

        allowed = _editable_paths(task)
        pub_timeout = max(90, min(180, int(float(task.get("publicTestSeconds", 15.0)) * 5 + 45)))
        best_valid_files: dict[str, str] | None = None
        best_valid_evidence: dict[str, Any] | None = None
        best_valid_check_agrees = False
        best_mismatches = 10**9
        best_struct_files: dict[str, str] | None = None
        best_struct_evidence: dict[str, Any] | None = None
        best_struct_mismatches = 10**9
        prev_struct_ok_mismatches: int | None = None
        stagnant_count = 0
        rollback_round = 0
        rolled_back_final_clean = False

        def _build_fb(ev: dict[str, Any], cand_files: dict[str, str], stag_round: int) -> str:
            eff_max_mm = 1 if (ev.get("structure") and ev.get("tests") is False and ev.get("answerCheck") == "changed") else 3
            if use_rule_fb:
                fb = format_rule_level_feedback(
                    task,
                    ev,
                    preflight_case["normalizedSpec"],
                    max_mismatches=eff_max_mm,
                    candidate_files=cand_files,
                    language="python",
                    refactor_kind=str(task.get("category") or ""),
                    include_structural_localization=True,
                    original_source=original_files.get(task["source"]),
                    stagnant_round=stag_round,
                )
            else:
                ev_use = _rotate_evidence_mismatches(ev, stag_round)
                fb = format_raw_feedback(
                    task,
                    ev_use,
                    max_mismatches=eff_max_mm,
                    candidate_files=cand_files,
                    language="python",
                    refactor_kind=str(task.get("category") or ""),
                    include_structural_localization=True,
                )
            if ev.get("structure") and ev.get("answerCheck") == "changed":
                fb += _category_repair_hint(str(task.get("category") or ""), str(ev.get("structureReason") or ""))
            return fb

        for attempt_idx in range(max_attempts):
            rolled_back_final_clean = False
            active_contract = contract_text if use_spec_upfront else None
            retry_orig_ref = (
                original_entry_snippet
                if (attempt_idx > 0 and _source_files(task, folder) != original_files)
                else None
            )
            prompt = _build_edit_prompt(
                task,
                folder,
                feedback,
                active_contract,
                ordinary_obs,
                original_entry_snippet=retry_orig_ref,
            )
            if attempt_idx == 0 and shared_a1_dir is not None:
                cache_p = _shared_a1_cache_path(shared_a1_dir, a1_group, api_model, run_idx, task["id"], temperature)
                a1 = _get_or_create_shared_a1(
                    cache_p, pool, api_model, prompt, allowed, tar, task, temperature
                )
                agent_edit_s += float(a1["agentEditS"])
                prompt_tokens += int(a1["promptTokens"])
                completion_tokens += int(a1["completionTokens"])
                format_repairs += int(a1["formatRepairs"])
                apply_res = {"applied": bool(a1["applied"]), "error": a1.get("error", "")}
                if a1["applied"]:
                    _restore_files(folder, dict(a1.get("editedFiles") or {}), allowed)
            else:
                t_llm = time.perf_counter()
                resp = pool.ask(model=api_model, prompt=prompt, temperature=temperature, max_tokens=6500)
                agent_edit_s += time.perf_counter() - t_llm
                prompt_tokens += resp.prompt_tokens
                completion_tokens += resp.completion_tokens

                t_apply = time.perf_counter()
                apply_res = apply_edits_with_repair(
                    allowed_paths=allowed,
                    folder=folder,
                    raw_answer=resp.text,
                    llm_pool=pool,
                    model=api_model,
                    temperature=temperature,
                )
                if apply_res["formatRepairs"] > 0:
                    agent_edit_s += time.perf_counter() - t_apply
                format_repairs += apply_res["formatRepairs"]

            if not apply_res["applied"]:
                invalid_edits += 1
                feedback = f"Your edit response could not be applied ({apply_res['error']}). Return valid JSON matching the schema."
                if last_behavioral_fb:
                    feedback += "\n\nRemaining issues to fix:\n" + last_behavioral_fb
                attempts_log.append({"attempt": attempt_idx + 1, "editReceived": False, "error": apply_res["error"]})
                continue

            t_chk = time.perf_counter()
            current_files = _source_files(task, folder)
            changed = current_files != original_files
            struct_ok, struct_reason = oracle.check_structure_study2(task, folder, original_files)
            struct_ok = bool(struct_ok and changed)
            if not changed and struct_ok is False and "No source changes" not in struct_reason:
                struct_reason = "No source changes detected."

            smoke_cmp: dict[str, Any] | None = None
            if eff_regime == "smoke":
                smoke_cmp = _run_compare_guarded(task, folder, ordinary_obs, structure_ok=True, timeout=45)
                smoke_ok = smoke_cmp.get("answerCheck") == "agrees"
                smoke_rep = "" if smoke_ok else _format_smoke_failures(
                    list(smoke_cmp.get("mismatches", [])),
                    str(smoke_cmp.get("answerCheck") or "changed"),
                )
                if arm == "testgen-loop" and extra_test_rel:
                    with LOCAL_EXEC_SEM:
                        gen_ok, gen_rep = run_generated_tests_only(
                            folder, extra_test_rel, extra_test_src, timeout=pub_timeout
                        )
                    tests_ok = bool(smoke_ok and gen_ok)
                    parts_rep = [x for x in (smoke_rep, "" if gen_ok else gen_rep) if x]
                    test_report = "\n".join(parts_rep)
                    last_public_tests_ok = tests_ok
                else:
                    tests_ok = smoke_ok
                    test_report = smoke_rep
                    last_public_tests_ok = smoke_ok
            else:
                tests_ok, test_report = _run_pub_tests_guarded(
                    arm, task, folder, extra_test_rel, extra_test_src, timeout=pub_timeout
                )
                last_public_tests_ok = tests_ok
                if arm != "testgen-loop" or not extra_test_rel or tests_ok:
                    last_dev_pytest_files = dict(current_files)
                    last_dev_pytest_ok = bool(tests_ok)
            last_tested_files = dict(current_files)

            evidence: dict[str, Any] = {
                "structure": struct_ok,
                "structureReason": struct_reason,
                "tests": tests_ok,
                "projectReport": "" if tests_ok else test_report,
                "changedSource": changed,
            }
            if use_checker:
                if struct_ok:
                    chk_res = _run_compare_guarded(task, folder, extra_obs, structure_ok=True, timeout=60)
                    if chk_res.get("answerCheck") == "unavailable":
                        chk_res = _run_compare_guarded(task, folder, extra_obs, structure_ok=True, timeout=90)
                    evidence.update(chk_res)
                    if smoke_cmp is not None and smoke_cmp.get("mismatches"):
                        combined_mms = list(smoke_cmp.get("mismatches", [])) + list(evidence.get("mismatches", []))
                        evidence["mismatches"] = combined_mms
                        if evidence.get("answerCheck") == "agrees":
                            evidence["answerCheck"] = "changed"
                    last_checker_files = dict(current_files)
                    last_checker_agrees = (
                        evidence.get("answerCheck") == "agrees" and bool(evidence.get("routed", True))
                    )
                else:
                    evidence.update({"answerCheck": "skipped", "mismatches": []})
                    last_checker_files = dict(current_files)
                    last_checker_agrees = False
            check_s += time.perf_counter() - t_chk

            if attempt_idx == 0:
                if eff_regime == "smoke":
                    dev_ok_first, _ = _run_pub_tests_guarded(
                        "ordinary", task, folder, None, "", timeout=pub_timeout
                    )
                    last_dev_pytest_files = dict(current_files)
                    last_dev_pytest_ok = bool(dev_ok_first)
                elif arm == "testgen-loop" and extra_test_rel and not tests_ok:
                    dev_ok_first, _ = _run_pub_tests_guarded(
                        "ordinary", task, folder, None, "", timeout=pub_timeout
                    )
                    last_dev_pytest_files = dict(current_files)
                    last_dev_pytest_ok = bool(dev_ok_first)
                else:
                    dev_ok_first = bool(tests_ok)
                eval_cmp_first = _run_compare_guarded(task, folder, eval_obs, structure_ok=True, timeout=60)
                if eval_cmp_first.get("answerCheck") == "unavailable":
                    eval_cmp_first = _run_compare_guarded(task, folder, eval_obs, structure_ok=True, timeout=90)
                eval_ok_first = (
                    eval_cmp_first.get("answerCheck") == "agrees"
                    and bool(eval_cmp_first.get("routed", True))
                )
                first_eval = {
                    "structure": struct_ok,
                    "tests": tests_ok,
                    "devPytestOk": bool(dev_ok_first),
                    "evalAgrees": bool(eval_ok_first),
                    "evalPass": bool(dev_ok_first and eval_ok_first),
                    "taskPass": bool(struct_ok and dev_ok_first and eval_ok_first),
                    "mismatches": len(eval_cmp_first.get("mismatches", [])),
                }

            arm_accepted = bool(
                evidence["structure"]
                and evidence["tests"]
                and evidence.get("answerCheck", "agrees") == "agrees"
                and evidence.get("routed", True)
            )
            attempts_log.append(
                {
                    "attempt": attempt_idx + 1,
                    "editReceived": True,
                    "structure": struct_ok,
                    "structureReason": struct_reason,
                    "tests": tests_ok,
                    "answerCheck": evidence.get("answerCheck", "skipped"),
                    "mismatches": len(evidence.get("mismatches", [])),
                    "armAccepted": arm_accepted,
                }
            )
            if arm_accepted:
                break

            if struct_ok and tests_ok and use_checker:
                cur_mis = len(evidence.get("mismatches", []))
                if prev_struct_ok_mismatches is not None and cur_mis >= prev_struct_ok_mismatches:
                    stagnant_count += 1
                else:
                    stagnant_count = 0
                prev_struct_ok_mismatches = cur_mis

            last_behavioral_fb = _build_fb(evidence, current_files, stagnant_count)

            if use_checker:
                is_unavail = evidence.get("answerCheck") == "unavailable"
                n_mis_raw = len(evidence.get("mismatches", []))
                eff_mis = 10**6 if is_unavail else n_mis_raw
                if struct_ok and tests_ok and not is_unavail:
                    chk_agrees_cur = (
                        evidence.get("answerCheck", "agrees") == "agrees"
                        and bool(evidence.get("routed", True))
                    )
                    if best_valid_files is None or eff_mis < best_mismatches:
                        best_mismatches = eff_mis
                        best_valid_files = dict(current_files)
                        best_valid_evidence = dict(evidence)
                        best_valid_check_agrees = chk_agrees_cur
                    else:
                        rollback_round += 1
                        _restore_files(folder, best_valid_files, allowed)
                        last_public_tests_ok = True
                        last_tested_files = dict(best_valid_files)
                        last_checker_files = dict(best_valid_files)
                        last_checker_agrees = best_valid_check_agrees
                        rolled_back_final_clean = (best_mismatches == 0 and best_valid_check_agrees)
                        if attempt_idx + 1 < max_attempts and best_valid_evidence is not None:
                            next_fb = _build_fb(
                                best_valid_evidence,
                                best_valid_files,
                                stagnant_count + rollback_round,
                            )
                            last_behavioral_fb = format_rollback_delta_feedback(
                                f"best structurally valid refactoring (best mismatches: {best_mismatches})",
                                f"Last edit did not reduce behavioral mismatches ({n_mis_raw} vs best {best_mismatches}).",
                                next_fb,
                            )
                elif best_valid_files is not None:
                    rollback_round += 1
                    _restore_files(folder, best_valid_files, allowed)
                    last_public_tests_ok = True
                    last_tested_files = dict(best_valid_files)
                    last_checker_files = dict(best_valid_files)
                    last_checker_agrees = best_valid_check_agrees
                    rolled_back_final_clean = (best_mismatches == 0 and best_valid_check_agrees)
                    if attempt_idx + 1 < max_attempts and best_valid_evidence is not None:
                        if not struct_ok:
                            why = f"Last edit broke structure ({struct_reason})."
                        elif is_unavail:
                            why = "Last edit timed out or crashed during behavioral checking."
                        else:
                            why = "Last edit broke baseline checks/tests."
                        next_fb = _build_fb(
                            best_valid_evidence,
                            best_valid_files,
                            stagnant_count + rollback_round,
                        )
                        last_behavioral_fb = format_rollback_delta_feedback(
                            f"best structurally valid refactoring (best mismatches: {best_mismatches})",
                            why,
                            next_fb,
                        )
                elif struct_ok:
                    # Keep progressing on pytest/test fixes when no passing candidate exists yet;
                    # only track best_struct_files as fallback if a later edit loses struct_ok.
                    if best_struct_files is None or (not is_unavail and eff_mis <= best_struct_mismatches):
                        best_struct_mismatches = eff_mis
                        best_struct_files = dict(current_files)
                        best_struct_evidence = dict(evidence)
                elif best_struct_files is not None:
                    rollback_round += 1
                    _restore_files(folder, best_struct_files, allowed)
                    last_public_tests_ok = False
                    last_tested_files = dict(best_struct_files)
                    last_checker_files = dict(best_struct_files)
                    last_checker_agrees = False
                    if attempt_idx + 1 < max_attempts and best_struct_evidence is not None:
                        next_fb = _build_fb(
                            best_struct_evidence,
                            best_struct_files,
                            stagnant_count + rollback_round,
                        )
                        best_lbl = (
                            f"best structurally valid attempt (best mismatches: {best_struct_mismatches})"
                            if best_struct_mismatches < 10**6
                            else "best structurally valid attempt"
                        )
                        last_behavioral_fb = format_rollback_delta_feedback(
                            best_lbl,
                            f"Last edit broke structure ({struct_reason}).",
                            next_fb,
                        )
            feedback = last_behavioral_fb

        final_files = _source_files(task, folder)
        final_changed = final_files != original_files
        final_struct, final_struct_reason = oracle.check_structure_study2(task, folder, original_files)
        final_struct = bool(final_struct and final_changed)

        if eff_regime == "smoke":
            if last_tested_files == final_files and last_public_tests_ok is not None:
                final_tests_actual = bool(last_public_tests_ok)
            else:
                smoke_fin = _run_compare_guarded(task, folder, ordinary_obs, structure_ok=True, timeout=45)
                smoke_fin_ok = bool(smoke_fin.get("answerCheck") == "agrees")
                if arm == "testgen-loop" and extra_test_rel:
                    with LOCAL_EXEC_SEM:
                        gen_fin_ok, _ = run_generated_tests_only(
                            folder, extra_test_rel, extra_test_src, timeout=pub_timeout
                        )
                    final_tests_actual = bool(smoke_fin_ok and gen_fin_ok)
                else:
                    final_tests_actual = smoke_fin_ok
            if last_dev_pytest_files == final_files and last_dev_pytest_ok is not None:
                final_dev_pytest_ok = bool(last_dev_pytest_ok)
            else:
                final_dev_pytest_ok, _ = _run_pub_tests_guarded(
                    "ordinary", task, folder, None, "", timeout=pub_timeout
                )
        else:
            if last_tested_files == final_files and last_public_tests_ok is not None:
                final_tests_actual = bool(last_public_tests_ok)
            else:
                final_tests_actual, _ = _run_pub_tests_guarded(
                    arm, task, folder, extra_test_rel, extra_test_src, timeout=pub_timeout
                )
            if last_dev_pytest_files == final_files and last_dev_pytest_ok is not None:
                final_dev_pytest_ok = bool(last_dev_pytest_ok)
            elif arm == "testgen-loop" and extra_test_rel and not final_tests_actual:
                final_dev_pytest_ok, _ = _run_pub_tests_guarded(
                    "ordinary", task, folder, None, "", timeout=pub_timeout
                )
            else:
                final_dev_pytest_ok = bool(final_tests_actual)

        final_eval_cmp = _run_compare_guarded(task, folder, eval_obs, structure_ok=True, timeout=60)
        if final_eval_cmp.get("answerCheck") == "unavailable":
            final_eval_cmp = _run_compare_guarded(task, folder, eval_obs, structure_ok=True, timeout=90)
        final_eval_agrees = (
            final_eval_cmp.get("answerCheck") == "agrees" and bool(final_eval_cmp.get("routed", True))
        )

        any_edit_applied = any(a.get("editReceived") for a in attempts_log)
        if not use_checker:
            final_check_agrees = True
        elif not any_edit_applied:
            final_check_agrees = False
        elif rolled_back_final_clean:
            final_check_agrees = True
        elif last_checker_files == final_files and last_checker_agrees is not None:
            final_check_agrees = bool(last_checker_agrees)
        elif final_struct and final_tests_actual:
            chk_fin = _run_compare_guarded(task, folder, extra_obs, structure_ok=True, timeout=60)
            final_check_agrees = (
                chk_fin.get("answerCheck") == "agrees" and bool(chk_fin.get("routed", True))
            )
        else:
            final_check_agrees = False

    task_pass = bool(final_struct and final_dev_pytest_ok and final_eval_agrees)
    true_pass = task_pass
    first_try_pass = bool(
        first_eval and first_eval["structure"] and first_eval["devPytestOk"] and first_eval["evalAgrees"]
    )
    silent_regression = bool(
        final_struct and final_tests_actual and (not final_dev_pytest_ok or not final_eval_agrees)
    )
    dev_pytest_sr = bool(final_struct and final_tests_actual and not final_dev_pytest_ok)
    eval_only_sr = bool(final_struct and final_tests_actual and not final_eval_agrees)
    overfit_to_xf = bool(
        use_checker
        and final_struct
        and final_tests_actual
        and final_check_agrees
        and (not final_dev_pytest_ok or not final_eval_agrees)
    )
    overfit_after_beh_fb = bool(
        overfit_to_xf
        and any(a.get("editReceived") and int(a.get("mismatches", 0)) > 0 for a in attempts_log[:-1])
    )

    return {
        "task": task["id"],
        "repo": task["repo"],
        "category": task["category"],
        "origin": task["origin"],
        "cohort": task.get("cohort"),
        "testRegime": eff_regime,
        "nativeBranchCoveragePct": task["nativeBranchCoveragePct"],
        "coverageBin": task["coverageBin"],
        "model": api_model,
        "displayModel": display_model,
        "arm": arm,
        "runIdx": run_idx,
        "temperature": temperature,
        "truePass": true_pass,
        "firstTryPass": first_try_pass,
        "silentRegression": silent_regression,
        "overfitToXf": overfit_to_xf,
        "overfitAfterBehavioralFeedback": overfit_after_beh_fb,
        "final": {
            "structure": final_struct,
            "structureReason": final_struct_reason,
            "tests": final_tests_actual,
            "testsActual": final_tests_actual,
            "devPytestOk": final_dev_pytest_ok,
            "devPytestSilentRegression": dev_pytest_sr,
            "evalSilentRegression": eval_only_sr,
            "evalAgrees": final_eval_agrees,
            "evalMismatches": len(final_eval_cmp.get("mismatches", [])),
            "answerCheck": final_eval_cmp.get("answerCheck"),
            "taskPass": task_pass,
        },
        "attemptsUsed": len(attempts_log),
        "invalidEdits": invalid_edits,
        "formatRepairs": format_repairs,
        "timing": {
            "specRecoveryMs": spec_recovery_ms,
            "inputSynthMs": input_synth_ms,
            "checkS": round(check_s, 3),
            "agentEditS": round(agent_edit_s, 3),
            "totalS": round(spec_recovery_ms / 1000.0 + input_synth_ms / 1000.0 + check_s + agent_edit_s, 3),
        },
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": prompt_tokens + completion_tokens,
        },
        "b2Stats": b2_meta if b2_meta else None,
        "attempts": attempts_log,
    }


def _even_stride(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    picked: list[dict[str, Any]] = []
    used_pos: set[int] = set()
    for i in range(k):
        pos = min(len(items) - 1, round(i * (len(items) - 1) / (k - 1)))
        while pos in used_pos and pos + 1 < len(items):
            pos += 1
        while pos in used_pos and pos - 1 >= 0:
            pos -= 1
        if pos not in used_pos:
            used_pos.add(pos)
            picked.append(items[pos])
    return picked


def _interleave_by_category(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets = {cat: [t for t in tasks if t["category"] == cat] for cat in oracle.STUDY2_CATEGORIES}
    other = [t for t in tasks if t["category"] not in oracle.STUDY2_CATEGORIES]
    out: list[dict[str, Any]] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for idx in range(max_len):
        for cat in oracle.STUDY2_CATEGORIES:
            if idx < len(buckets[cat]):
                out.append(buckets[cat][idx])
    out.extend(other)
    return out


def select_tasks(
    manifest: dict[str, Any],
    limit: int = 0,
    pilot: bool = False,
    pilot_per_cat: int = 8,
    pilot_stratified: int = 0,
    pilot_multirule: int = 0,
    pmap: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    tasks = list(manifest["tasks"])
    if pilot_multirule > 0:
        per_cat = max(1, int(pilot_multirule) // len(oracle.STUDY2_CATEGORIES))
        selected: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for cat in oracle.STUDY2_CATEGORIES:
            cat_cands = [
                t for t in tasks
                if t["category"] == cat
                and t.get("mutationSurvived") is True
                and t["id"] not in used_ids
                and len((pmap or {}).get(t["id"], {}).get("normalizedSpec", {}).get("rules", [])) >= 5
            ]
            for t in cat_cands[:per_cat]:
                selected.append(t)
                used_ids.add(t["id"])
        return selected
    if pilot_stratified > 0:
        active_cats = [c for c in oracle.STUDY2_CATEGORIES if any(t["category"] == c for t in tasks)] or list(oracle.STUDY2_CATEGORIES)
        per_cat = max(1, int(pilot_stratified) // len(active_cats))
        bs_quota = max(1, round(per_cat * 0.8))
        ctrl_quota = max(0, per_cat - bs_quota)
        selected: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for cat in active_cats:
            cat_tasks = sorted([t for t in tasks if t["category"] == cat], key=lambda t: t["id"])
            full_cands = [t for t in cat_tasks if t.get("testRegime") == "full"]
            smoke_cands = [t for t in cat_tasks if t.get("testRegime") == "smoke"]
            bs_cands = [t for t in cat_tasks if t.get("cohort") == "blind_spot"]
            ctrl_cands = [t for t in cat_tasks if t.get("cohort") == "high_cov_control"]
            if full_cands or smoke_cands:
                half_a = max(1, per_cat // 2)
                half_b = max(0, per_cat - half_a)
                picked = _even_stride(full_cands, half_a) + _even_stride(smoke_cands, half_b)
            elif bs_cands or ctrl_cands:
                picked = _even_stride(bs_cands, bs_quota) + _even_stride(ctrl_cands, ctrl_quota)
            else:
                picked = _even_stride([t for t in cat_tasks if t.get("mutationSurvived") is True], per_cat)
            for t in picked:
                if t["id"] not in used_ids:
                    selected.append(t)
                    used_ids.add(t["id"])
            for t in cat_tasks:
                if sum(1 for x in selected if x["category"] == cat) >= per_cat:
                    break
                if t["id"] not in used_ids:
                    selected.append(t)
                    used_ids.add(t["id"])
        return selected
    if pilot:
        per_cat = max(1, int(pilot_per_cat))
        bs_quota = max(1, round(per_cat * 0.75))
        ctrl_quota = max(0, per_cat - bs_quota)
        selected: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        has_cohorts = any(t.get("cohort") in ("blind_spot", "high_cov_control") for t in tasks)
        for cat in oracle.STUDY2_CATEGORIES:
            cat_tasks = [t for t in tasks if t["category"] == cat]
            picked: list[dict[str, Any]] = []
            if has_cohorts:
                bs_cands = [t for t in cat_tasks if t.get("cohort") == "blind_spot" and t["id"] not in used_ids]
                ctrl_cands = [t for t in cat_tasks if t.get("cohort") == "high_cov_control" and t["id"] not in used_ids]
                for t in _even_stride(bs_cands, bs_quota) + _even_stride(ctrl_cands, ctrl_quota):
                    if t["id"] not in used_ids:
                        picked.append(t)
                        used_ids.add(t["id"])
            else:
                for cov_bin in ("<50%", "50-75%", "75-90%", ">=90%"):
                    bin_cands = [t for t in cat_tasks if t["id"] not in used_ids and t["coverageBin"] == cov_bin]
                    for t in _even_stride(bin_cands, max(1, per_cat // 4)):
                        if len(picked) >= per_cat:
                            break
                        if t["id"] not in used_ids:
                            picked.append(t)
                            used_ids.add(t["id"])
            for t in cat_tasks:
                if len(picked) >= per_cat:
                    break
                if t["id"] not in used_ids:
                    picked.append(t)
                    used_ids.add(t["id"])
            selected.extend(picked[:per_cat])
        return selected
    return tasks[:limit] if limit > 0 else tasks


def _resolve_study_dir(study_dir: Path | str | None) -> Path:
    if study_dir is None:
        return STUDY2_DIR
    p = Path(study_dir)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _load_benchmark(study_dir: Path | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    sdir = _resolve_study_dir(study_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    preflight = json.loads((sdir / "preflight.json").read_text(encoding="utf-8"))
    pmap = {c["id"]: c for c in preflight["cases"]}
    return manifest, pmap


def cmd_run(
    workers: int = 24,
    limit: int = 0,
    pilot: bool = False,
    pilot_per_cat: int = 8,
    pilot_stratified: int = 0,
    pilot_multirule: int = 0,
    runs: int | None = None,
    arms_filter: list[str] | None = None,
    models: list[str] | None = None,
    force: bool = False,
    trials_subdir: str = "trials",
    test_regime: str = "cohort",
    study_dir: Path | str | None = None,
    temperature: float = 0.0,
    task_ids_filter: list[str] | None = None,
) -> None:
    sdir = _resolve_study_dir(study_dir)
    sources_dir = sdir / "sources"
    manifest, pmap = _load_benchmark(sdir)
    tasks = _interleave_by_category(
        select_tasks(
            manifest,
            limit=limit,
            pilot=pilot,
            pilot_per_cat=pilot_per_cat,
            pilot_stratified=pilot_stratified,
            pilot_multirule=pilot_multirule,
            pmap=pmap,
        )
    )
    if task_ids_filter:
        allowed_ids = set(task_ids_filter)
        tasks = [t for t in tasks if t["id"] in allowed_ids]
    n_runs = runs if runs is not None else (1 if (pilot or pilot_stratified > 0 or pilot_multirule > 0) else 3)
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    raw_pool = UnifiedProviderPool(
        per_account_total=10,
        per_model_limits={"deepseek-v4.1-flash": 3, "qwen-3.8-flash-next": 5},
    )
    trials_dir = sdir / trials_subdir
    trials_dir.mkdir(parents=True, exist_ok=True)
    pool: Any = _PromptCachingPool(raw_pool, trials_dir / "_prompt_cache")
    shared_a1_dir = trials_dir / "_shared_a1"
    if force and shared_a1_dir.exists():
        import shutil
        shutil.rmtree(shared_a1_dir, ignore_errors=True)
    shared_a1_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[dict[str, Any], dict[str, Any], Path, str, str, int]] = []
    prewarm_keys: dict[tuple[str, str, int, str], tuple[str, dict[str, Any], dict[str, Any], Path, str, int]] = {}
    for arm in active_arms:
        a1_group = "spec" if arm in ("spec-before-edit", "refactorseal-no-rule-fb", "refactorseal") else "nospec"
        for run_idx in range(n_runs):
            for task in tasks:
                pcase = pmap[task["id"]]
                tar = sources_dir / task["tarFile"]
                assert tar.is_file(), f"Missing tar {tar}"
                assert context.file_hash(tar) == task["archiveSHA256"], f"Hash mismatch for {task['id']}"
                for m in active_models:
                    out_f = trials_dir / m / f"r{run_idx}" / task["id"] / f"{arm}.json"
                    if force or not out_f.is_file():
                        jobs.append((task, pcase, tar, m, arm, run_idx))
                        a1_cache = _shared_a1_cache_path(shared_a1_dir, a1_group, m, run_idx, task["id"], temperature)
                        a1_ok = False
                        if a1_cache.is_file():
                            cached_a1 = json.loads(a1_cache.read_text(encoding="utf-8"))
                            a1_ok = abs(float(cached_a1.get("temperature", 0.2)) - float(temperature)) < 1e-9
                        if not a1_ok:
                            prewarm_keys[(a1_group, m, run_idx, task["id"])] = (a1_group, task, pcase, tar, m, run_idx)

    print(
        f"Scheduled {len(jobs)} Study 2 trials (dir={sdir.name}, tasks={len(tasks)}, runs={n_runs}, "
        f"pilot={pilot or pilot_stratified > 0 or pilot_multirule > 0}, regime={test_regime}, temp={temperature}, workers={workers}, "
        f"prewarmA1={len(prewarm_keys)}) across {len(pool.slots)} llm-gateway accounts...",
        flush=True,
    )

    if prewarm_keys:
        with ThreadPoolExecutor(max_workers=workers) as pex:
            pfuts = [
                pex.submit(_prewarm_shared_a1, a1_grp, task, pcase, tar, m, r_idx, pool, shared_a1_dir, temperature)
                for a1_grp, task, pcase, tar, m, r_idx in prewarm_keys.values()
            ]
            pdone = 0
            for pfut in as_completed(pfuts):
                pfut.result()
                pdone += 1
                if pdone % 15 == 0 or pdone == len(pfuts):
                    print(f"[prewarmA1 {pdone}/{len(pfuts)}] cached", flush=True)

    def _run_job(job: tuple[dict[str, Any], dict[str, Any], Path, str, str, int]) -> tuple[str, int, str, str, bool, bool]:
        task, pcase, tar, m, arm, r_idx = job
        out_f = trials_dir / m / f"r{r_idx}" / task["id"] / f"{arm}.json"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        res = run_single_trial(
            pool,
            m,
            task,
            arm,
            pcase,
            tar,
            run_idx=r_idx,
            temperature=temperature,
            test_regime=test_regime,
            shared_a1_dir=shared_a1_dir,
        )
        context.atomic_json(out_f, res)
        return m, r_idx, task["id"], arm, res["truePass"], bool(res.get("silentRegression"))

    arm_run_stats: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            m, r_idx, tid, arm, ok, sr = fut.result()
            done += 1
            st = arm_run_stats[(m, arm)]
            st[0] += 1
            if ok:
                st[1] += 1
            if sr:
                st[2] += 1
            if done % 10 == 0 or not ok or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {m} r{r_idx} {tid} {arm} -> pass={ok} sr={sr}", flush=True)
            if done % 20 == 0 or done == len(jobs):
                parts = [
                    f"{k[0]}/{k[1]}={v[1]}/{v[0]}(SR={v[2]})"
                    for k, v in sorted(arm_run_stats.items())
                ]
                print(f"[progress {done}/{len(jobs)}] " + " | ".join(parts), flush=True)

    cmd_summarize(
        limit=limit,
        pilot=pilot,
        pilot_per_cat=pilot_per_cat,
        pilot_stratified=pilot_stratified,
        pilot_multirule=pilot_multirule,
        runs=n_runs,
        arms_filter=list(active_arms),
        models=list(active_models),
        trials_subdir=trials_subdir,
        study_dir=sdir,
    )


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "truePass": sum(1 for r in rows if r["truePass"]),
        "passRatePct": round(100.0 * sum(1 for r in rows if r["truePass"]) / n, 2),
        "structPass": sum(1 for r in rows if (r.get("final") or {}).get("structure")),
        "devPytestOk": sum(1 for r in rows if (r.get("final") or {}).get("devPytestOk")),
        "evalAgrees": sum(1 for r in rows if (r.get("final") or {}).get("evalAgrees")),
        "firstTryPass": sum(1 for r in rows if r["firstTryPass"]),
        "silentRegressions": sum(1 for r in rows if r["silentRegression"]),
        "silentRatePct": round(100.0 * sum(1 for r in rows if r["silentRegression"]) / n, 2),
        "overfitToXf": sum(1 for r in rows if r["overfitToXf"]),
        "invalidEdits": sum(r["invalidEdits"] for r in rows),
        "formatRepairs": sum(r["formatRepairs"] for r in rows),
        "meanAttempts": round(sum(r["attemptsUsed"] for r in rows) / n, 3),
        "meanTotalS": round(sum(r["timing"]["totalS"] for r in rows) / n, 2),
    }


def cmd_summarize(
    limit: int = 0,
    pilot: bool = False,
    pilot_per_cat: int = 8,
    pilot_stratified: int = 0,
    pilot_multirule: int = 0,
    runs: int | None = None,
    arms_filter: list[str] | None = None,
    models: list[str] | None = None,
    trials_subdir: str = "trials",
    study_dir: Path | str | None = None,
) -> None:
    sdir = _resolve_study_dir(study_dir)
    manifest, pmap = _load_benchmark(sdir)
    tasks = select_tasks(
        manifest,
        limit=limit,
        pilot=pilot,
        pilot_per_cat=pilot_per_cat,
        pilot_stratified=pilot_stratified,
        pilot_multirule=pilot_multirule,
        pmap=pmap,
    )
    n_runs = runs if runs is not None else (1 if (pilot or pilot_stratified > 0 or pilot_multirule > 0) else 3)
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    trials_dir = sdir / trials_subdir
    present_cats = [c for c in oracle.STUDY2_CATEGORIES if any(t["category"] == c for t in tasks)] or list(oracle.STUDY2_CATEGORIES)

    summary: dict[str, Any] = {"pilot": bool(pilot or pilot_stratified > 0 or pilot_multirule > 0), "runs": n_runs, "taskCount": len(tasks), "models": {}}
    for m in active_models:
        disp = API_MODEL_TO_DISPLAY.get(m, m)
        m_stats: dict[str, Any] = {"overall": {}, "byCategory": {}, "byTestRegime": {}, "byCoverageBin": {}, "byOrigin": {}}
        for arm in active_arms:
            rows: list[dict[str, Any]] = []
            for r_idx in range(n_runs):
                for t in tasks:
                    p = trials_dir / m / f"r{r_idx}" / t["id"] / f"{arm}.json"
                    if p.is_file():
                        rows.append(json.loads(p.read_text(encoding="utf-8")))
            if not rows:
                continue
            m_stats["overall"][arm] = _agg(rows)
            for cat in present_cats:
                m_stats["byCategory"].setdefault(cat, {})[arm] = _agg([r for r in rows if r["category"] == cat])
            for reg in sorted({str(r.get("testRegime") or "full") for r in rows}):
                m_stats["byTestRegime"].setdefault(reg, {})[arm] = _agg([r for r in rows if (r.get("testRegime") or "full") == reg])
            for cbin in ("<50%", "50-75%", "75-90%", ">=90%"):
                m_stats["byCoverageBin"].setdefault(cbin, {})[arm] = _agg([r for r in rows if r["coverageBin"] == cbin])
            origins = sorted({r["origin"] for r in rows})
            for orig in origins:
                m_stats["byOrigin"].setdefault(orig, {})[arm] = _agg([r for r in rows if r["origin"] == orig])
        summary["models"][disp] = m_stats

    out_name = "pilot-summary.json" if (pilot or pilot_stratified > 0 or pilot_multirule > 0) else "summary.json"
    context.atomic_json(sdir / out_name, summary)
    print(json.dumps(summary, indent=2))


def _split_multi_arg(vals: list[str] | None) -> list[str] | None:
    if not vals:
        return None
    out: list[str] = []
    for item in vals:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out or None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("run", "summarize"))
    ap.add_argument("--study-dir", default=None)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pilot-per-cat", type=int, default=8)
    ap.add_argument("--pilot-stratified", type=int, default=0)
    ap.add_argument("--pilot-multirule", type=int, default=0)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trials-subdir", default="trials")
    ap.add_argument("--test-regime", choices=("cohort", "smoke", "full"), default="cohort")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--task-ids", nargs="*")
    args = ap.parse_args()
    arms_parsed = _split_multi_arg(args.arms)
    models_parsed = _split_multi_arg(args.models)
    task_ids_parsed = _split_multi_arg(args.task_ids)
    if args.action == "run":
        cmd_run(
            workers=args.workers,
            limit=args.limit,
            pilot=args.pilot,
            pilot_per_cat=args.pilot_per_cat,
            pilot_stratified=args.pilot_stratified,
            pilot_multirule=args.pilot_multirule,
            runs=args.runs,
            arms_filter=arms_parsed,
            models=models_parsed,
            force=args.force,
            trials_subdir=args.trials_subdir,
            test_regime=args.test_regime,
            study_dir=args.study_dir,
            temperature=args.temperature,
            task_ids_filter=task_ids_parsed,
        )
    else:
        cmd_summarize(
            limit=args.limit,
            pilot=args.pilot,
            pilot_per_cat=args.pilot_per_cat,
            pilot_stratified=args.pilot_stratified,
            pilot_multirule=args.pilot_multirule,
            runs=args.runs,
            arms_filter=arms_parsed,
            models=models_parsed,
            trials_subdir=args.trials_subdir,
            study_dir=args.study_dir,
        )


if __name__ == "__main__":
    main()
