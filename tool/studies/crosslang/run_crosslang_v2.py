"""Unified 4-arm cross-language refactoring runner (Study 3: Python, JS/TS, Java, Go).

Arms:
  - ordinary: neutral instruction + source only (B1)
  - spec-before-edit: upfront normalized Agile-SOFL behavior contract (A1)
  - diff-check-only: coverage-guided differential checking B3 + raw feedback
  - refactorseal: upfront behavior contract + spec-guided inputs + 4-part rule-level feedback (Ours)

Shared across all arms:
  - UnifiedProviderPool (6 llm-gateway accounts, default temperature=0.0, B=4 attempts)
  - Unified AST/compiler syntax + M_t(e) structural quality validation
  - Strict zero-leakage assertions: canonical(X_f) & canonical(O_eval) == empty
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tool.studies.crosslang.build_crosslang_real import _load_study2_exclusions  # noqa: E402
from tool.studies.crosslang.runtime_harness import (  # noqa: E402
    assert_disjoint,
    canonical_key,
    check_structure_polyglot,
    ensure_go_harness,
    ensure_java_harness,
    execute_inputs_on_source,
    open_prober,
    outcomes_equal,
    synthesize_polyglot_spec_inputs,
)
from tool.shared.provider_pool import API_MODEL_TO_DISPLAY, UnifiedProviderPool  # noqa: E402
from tool.method.polyglot_ast import extract_polyglot_rules  # noqa: E402
from tool.method.rule_feedback import format_raw_feedback, format_rule_level_feedback  # noqa: E402
from tool.method.spec_input_synthesizer import coverage_guided_diff_inputs  # noqa: E402

try:
    from tool.method.rule_feedback import format_rollback_delta_feedback  # noqa: E402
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
    "spec-before-edit",
    "diff-check-only",
    "refactorseal",
)

_V3_RESULTS_DIR = REPO_ROOT / "metrics" / "crosslang-v3"
_V2_RESULTS_DIR = REPO_ROOT / "metrics" / "crosslang-v2"
RESULTS_DIR = _V3_RESULTS_DIR if (_V3_RESULTS_DIR / "manifest.json").is_file() else _V2_RESULTS_DIR
MANIFEST_PATH = RESULTS_DIR / "manifest.json"
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\r?\n(.*?)```", re.DOTALL)


def _resolve_study_dir(study_dir: Path | str | None) -> Path:
    if study_dir is None:
        return RESULTS_DIR
    p = Path(study_dir)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _decode_json_code(raw_answer: str) -> str | None:
    """Extract updated source code from {"code": "..."} JSON or fenced block."""
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        return None
    decoder = json.JSONDecoder()
    for txt in [m.group(1) for m in _FENCE_RE.finditer(raw_answer)] + [raw_answer]:
        for idx, ch in enumerate(txt):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(txt, idx)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("code"), str) and obj["code"].strip():
                return obj["code"].strip() + "\n"
    return None


def _extract_candidate_source_with_repair(
    raw_answer: str,
    task: dict[str, Any],
    pool: UnifiedProviderPool,
    api_model: str,
    temperature: float,
) -> tuple[str | None, int, int, int, str]:
    """Parse candidate source from LLM output, running at most 1 format-repair call if invalid."""
    code = _decode_json_code(raw_answer)
    if code is not None:
        return code, 0, 0, 0, ""

    repair_prompt = (
        f"Your previous response for refactoring `{task['entry']}` ({task['language']}) did not contain a valid JSON "
        f'object of the exact form {{"code": "<complete updated source file>"}}.\n'
        "Reformat your previous solution into ONLY that single JSON object with no extra text.\n\n"
        "Previous response:\n"
        + raw_answer[:6000]
    )
    resp = pool.ask(model=api_model, prompt=repair_prompt, temperature=temperature, max_tokens=6500)
    repaired = _decode_json_code(resp.text)
    if repaired is not None:
        return repaired, 1, resp.prompt_tokens, resp.completion_tokens, ""
    return (
        None,
        1,
        resp.prompt_tokens,
        resp.completion_tokens,
        'Response did not contain valid JSON {"code": "..."}.',
    )


def _structural_guidance(task: dict[str, Any]) -> str:
    kind = task.get("refactorKind", "")
    entry = task.get("entry", "target")
    if kind == "guard_clauses":
        return (
            "Flatten ALL deepest nested `if`-blocks (including inside loops or secondary branches) into "
            "early-return or early-`continue` guard clauses so the maximum `if`-nesting depth across the entire "
            "function strictly decreases."
        )
    if kind == "extract_helper":
        return (
            f"Preserve the extracted local helper function/method and call it from `{entry}`, keeping "
            "caller branch/statement count reduced while fixing behavioral mismatches."
        )
    if kind == "consolidate_dispatch":
        return (
            "Preserve the consolidated dispatch table / switch / match structure with reduced if-else chains "
            "while fixing behavioral mismatches."
        )
    return "Preserve the requested refactoring structure while fixing behavioral mismatches."


def _build_edit_prompt(
    task: dict[str, Any],
    current_source: str,
    feedback: str,
    contract_text: str | None,
    ordinary_obs: list[dict[str, Any]],
) -> str:
    parts = [
        task["instruction"],
        f"Language: {task['language']} | Target entry symbol: `{task['entry']}` | Origin repo: `{task['repo']}` ({task['path']}).",
        "Keep the exact entry function name, parameter signature, return type, and all externally observable return values and exception semantics identical.",
        "Respond with ONLY one JSON object of this exact form:\n"
        '{"code": "<complete updated self-contained source file>"}',
    ]
    if feedback:
        parts.append("Previous attempt feedback (fix all remaining issues):\n" + feedback)
    parts.append(f"=== Current source ({task['language']}) ===\n{current_source}")
    if contract_text is not None:
        parts.append(contract_text)
    return "\n\n".join(parts)


def _evaluate_against_suite(
    task: dict[str, Any],
    candidate_source: str,
    expected_obs: list[dict[str, Any]],
) -> dict[str, Any]:
    inputs = [r["input"] for r in expected_obs]
    def _is_infra_timeout(row: dict[str, Any]) -> bool:
        if row.get("ok"):
            return False
        out_val = row.get("outcome")
        out_exc = out_val.get("exception") if isinstance(out_val, dict) else out_val
        err_s = str(row.get("error") or out_exc or "").lower()
        return "timeout" in err_s or "timed out" in err_s or "worker eof" in err_s

    last_exc: Exception | None = None
    actual_rows: list[dict[str, Any]] = []
    for _try in range(2):
        try:
            actual_rows = execute_inputs_on_source(task, candidate_source, inputs, instrument=False)
            last_exc = None
            if actual_rows and (
                all(not row.get("ok") for row in actual_rows)
                or any(_is_infra_timeout(row) for row in actual_rows)
            ):
                err_msg = str(actual_rows[0].get("error") or actual_rows[0].get("outcome") or "").lower()
                if ("timeout" in err_msg or "timed out" in err_msg or any(_is_infra_timeout(row) for row in actual_rows)) and _try == 0:
                    continue
            break
        except Exception as exc:
            last_exc = exc
            if ("timeout" in str(exc).lower() or "timed out" in str(exc).lower()) and _try == 0:
                continue
            break
    if last_exc is not None:
        return {
            "answerCheck": "unavailable",
            "mismatches": [],
            "routed": False,
            "execError": f"{type(last_exc).__name__}: {last_exc}",
        }

    if actual_rows and (
        all(not row.get("ok") for row in actual_rows)
        or any(_is_infra_timeout(row) for row in actual_rows)
    ):
        first_err = next((r for r in actual_rows if not r.get("ok")), actual_rows[0])
        return {
            "answerCheck": "unavailable",
            "mismatches": [],
            "routed": False,
            "execError": str(first_err.get("error") or first_err.get("outcome") or "ExecutionError"),
        }

    mismatches: list[dict[str, Any]] = []
    for orig, act in zip(expected_obs, actual_rows, strict=True):
        act_outcome = act.get("outcome") if act.get("ok") else (
            act.get("outcome") if isinstance(act.get("outcome"), dict) else {"exception": str(act.get("error") or "RuntimeError")}
        )
        if not act.get("ok") or not outcomes_equal(orig["outcome"], act_outcome):
            mismatches.append({
                "input": orig["input"],
                "expected": orig["outcome"],
                "actual": act_outcome,
                "returnLine": orig.get("returnLine"),
                "ruleLines": orig.get("ruleLines", []),
            })
    return {
        "answerCheck": "changed" if mismatches else "agrees",
        "mismatches": mismatches,
        "routed": True,
    }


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


_A1_CACHE_GUARD = threading.Lock()
_A1_INFLIGHT: dict[Path, threading.Event] = {}


def _shared_a1_cache_path(
    shared_a1_dir: Path,
    a1_group: str,
    api_model: str,
    run_idx: int,
    task_id: str,
    temperature: float,
) -> Path:
    base = shared_a1_dir / f"temp_{float(temperature):g}"
    return base / a1_group / api_model / f"r{run_idx}" / f"{task_id}.json"


def _get_or_create_shared_a1(
    cache_path: Path,
    pool: UnifiedProviderPool,
    api_model: str,
    prompt: str,
    task: dict[str, Any],
    temperature: float,
) -> dict[str, Any]:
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
            t_rep = time.perf_counter()
            cand_code, rep_cnt, rep_pt, rep_ct, rep_err = _extract_candidate_source_with_repair(
                resp.text, task, pool, api_model, temperature
            )
            if rep_cnt > 0:
                edit_s += time.perf_counter() - t_rep
            payload = {
                "temperature": float(temperature),
                "candCode": cand_code,
                "repCnt": int(rep_cnt),
                "repErr": str(rep_err or ""),
                "promptTokens": int(resp.prompt_tokens) + int(rep_pt),
                "completionTokens": int(resp.completion_tokens) + int(rep_ct),
                "agentEditS": round(edit_s, 4),
            }
            _atomic_write_json(cache_path, payload)
            return payload
        finally:
            with _A1_CACHE_GUARD:
                done_ev = _A1_INFLIGHT.pop(cache_path, None)
                if done_ev is not None:
                    done_ev.set()


def _prewarm_shared_a1(
    a1_group: str,
    task: dict[str, Any],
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
    contract_text = task["contractText"] if a1_group == "spec" else None
    prompt = _build_edit_prompt(task, task["source"], "", contract_text, task["ordinaryObs"])
    _get_or_create_shared_a1(cache_p, pool, api_model, prompt, task, temperature)
    return a1_group, api_model, run_idx, task["id"]


def run_single_trial(
    pool: UnifiedProviderPool,
    model: str,
    task: dict[str, Any],
    arm: str,
    run_idx: int = 0,
    temperature: float = 0.0,
    max_attempts: int = 4,
    shared_a1_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one complete refactoring trial under the unified 4-arm protocol."""
    assert arm in ARMS, f"Unknown arm {arm}"
    api_model = pool.resolve_model(model)
    display_model = API_MODEL_TO_DISPLAY.get(api_model, api_model)

    ordinary_obs = task["ordinaryObs"]
    eval_obs = task["evalObs"]
    assert_disjoint(
        [r["input"] for r in ordinary_obs + task["b3ExtraObs"] + task["rsExtraObs"]],
        [r["input"] for r in eval_obs],
        label=f"trial:{task['id']}",
    )

    use_spec_upfront = arm in ("spec-before-edit", "refactorseal")
    use_checker = arm in ("diff-check-only", "refactorseal")
    use_rule_fb = arm == "refactorseal"
    a1_group = "spec" if use_spec_upfront else "nospec"

    if arm == "diff-check-only":
        check_suite = ordinary_obs + task["b3ExtraObs"]
        input_synth_ms = float(task["b3SynthMs"])
    elif arm == "refactorseal":
        check_suite = ordinary_obs + task["rsExtraObs"]
        input_synth_ms = float(task["rsSynthMs"])
    else:
        check_suite = ordinary_obs
        input_synth_ms = 0.0

    spec_recovery_ms = float(task["specRecoveryMs"]) if (use_spec_upfront or use_rule_fb) else 0.0
    contract_text = task["contractText"] if use_spec_upfront else None

    prompt_tokens = 0
    completion_tokens = 0
    agent_edit_s = 0.0
    check_s = 0.0
    format_repairs = 0
    invalid_edits = 0

    current_source = task["source"]
    best_valid_source: str | None = None
    best_valid_evidence: dict[str, Any] | None = None
    best_valid_check_agrees = False
    best_mismatches = 10**9
    best_struct_source: str | None = None
    best_struct_evidence: dict[str, Any] | None = None
    best_struct_mismatches = 10**9
    prev_struct_ok_mismatches: int | None = None
    stagnant_count = 0
    rollback_round = 0
    rolled_back_final_clean = False
    feedback = ""
    last_behavioral_fb = ""
    first_eval: dict[str, Any] | None = None
    attempts_log: list[dict[str, Any]] = []
    ordinary_keys = {canonical_key(r["input"]) for r in ordinary_obs}
    last_tested_source: str | None = None
    last_tests_ok: bool | None = None
    last_checker_source: str | None = None
    last_checker_agrees: bool | None = None
    last_eval_source: str | None = None
    last_eval_cmp: dict[str, Any] | None = None

    fb_task = {
        "entry": task["entry"],
        "target": task["entry"],
        "source": task["path"],
        "destination": task["path"],
    }

    def _format_public_check_failures(mismatches: list[dict[str, Any]], exec_err: str | None = None) -> str:
        if exec_err:
            return f"Candidate execution error: {exec_err}"
        lines = []
        for mm in mismatches[:3]:
            inp_s = json.dumps(mm.get("input"), ensure_ascii=False, sort_keys=True, default=str)
            exp_s = json.dumps(mm.get("expected"), ensure_ascii=False, sort_keys=True, default=str)
            act_s = json.dumps(mm.get("actual"), ensure_ascii=False, sort_keys=True, default=str)
            lines.append(f"Input {inp_s}: expected {exp_s}; observed {act_s}.")
        if len(mismatches) > 3:
            lines.append(f"... and {len(mismatches) - 3} additional public check mismatch(es) omitted.")
        return "\n".join(lines)

    def _build_fb(ev: dict[str, Any], cand_src: str, stag_round: int) -> str:
        if use_rule_fb:
            fb = format_rule_level_feedback(
                fb_task,
                ev,
                task["normalizedSpec"],
                max_mismatches=3,
                candidate_source=cand_src,
                language=task["language"],
                refactor_kind=task["refactorKind"],
                original_source=task["source"],
                stagnant_round=stag_round,
            )
        else:
            ev_use = _rotate_evidence_mismatches(ev, stag_round)
            fb = format_raw_feedback(
                fb_task,
                ev_use,
                candidate_source=cand_src,
                language=task["language"],
                refactor_kind=task["refactorKind"],
            )
        guidance = _structural_guidance(task)
        if not ev.get("structure"):
            fb += f"\nStructural guidance: {guidance}"
        elif ev.get("tests") and ev.get("answerCheck") == "changed":
            fb += f"\nStructural requirement while fixing: {guidance}"
        return fb

    for attempt_idx in range(max_attempts):
        rolled_back_final_clean = False
        prompt = _build_edit_prompt(task, current_source, feedback, contract_text, ordinary_obs)
        if attempt_idx == 0 and shared_a1_dir is not None:
            cache_p = _shared_a1_cache_path(shared_a1_dir, a1_group, api_model, run_idx, task["id"], temperature)
            a1 = _get_or_create_shared_a1(cache_p, pool, api_model, prompt, task, temperature)
            cand_code = a1.get("candCode")
            rep_cnt = int(a1.get("repCnt", 0))
            rep_err = str(a1.get("repErr") or "")
            agent_edit_s += float(a1.get("agentEditS", 0.0))
            format_repairs += rep_cnt
            prompt_tokens += int(a1.get("promptTokens", 0))
            completion_tokens += int(a1.get("completionTokens", 0))
        else:
            t_llm = time.perf_counter()
            resp = pool.ask(model=api_model, prompt=prompt, temperature=temperature, max_tokens=6500)
            agent_edit_s += time.perf_counter() - t_llm
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens

            t_rep = time.perf_counter()
            cand_code, rep_cnt, rep_pt, rep_ct, rep_err = _extract_candidate_source_with_repair(
                resp.text, task, pool, api_model, temperature
            )
            if rep_cnt > 0:
                agent_edit_s += time.perf_counter() - t_rep
            format_repairs += rep_cnt
            prompt_tokens += rep_pt
            completion_tokens += rep_ct

        if cand_code is None:
            invalid_edits += 1
            feedback = f"Your edit response could not be parsed ({rep_err}). Return valid JSON {{\"code\": \"...\"}}."
            if last_behavioral_fb:
                feedback += "\n\nRemaining issues to fix:\n" + last_behavioral_fb
            attempts_log.append({"attempt": attempt_idx + 1, "editReceived": False, "error": rep_err})
            continue

        current_source = cand_code
        t_chk = time.perf_counter()
        struct_ok, struct_reason = check_structure_polyglot(
            task["language"], task["source"], current_source, task["entry"], task["refactorKind"]
        )
        evidence: dict[str, Any] = {
            "structure": struct_ok,
            "structureReason": struct_reason,
            "tests": False,
            "projectReport": "" if struct_ok else f"Structural/syntax check failed ({struct_reason}).",
        }
        if struct_ok:
            if use_checker:
                evidence.update(_evaluate_against_suite(task, current_source, check_suite))
                if evidence.get("execError"):
                    pt_ok = False
                    evidence["projectReport"] = f"Candidate execution error: {evidence['execError']}"
                else:
                    pub_mms = [mm for mm in evidence.get("mismatches", []) if canonical_key(mm.get("input")) in ordinary_keys]
                    pt_ok = len(pub_mms) == 0
                    if not pt_ok:
                        evidence["projectReport"] = _format_public_check_failures(pub_mms)
                evidence["tests"] = pt_ok
                last_checker_source = current_source
                last_checker_agrees = (
                    evidence.get("answerCheck") == "agrees" and bool(evidence.get("routed", True))
                )
            else:
                pt_cmp = _evaluate_against_suite(task, current_source, ordinary_obs)
                pt_ok = pt_cmp.get("answerCheck") == "agrees" and not pt_cmp.get("execError")
                evidence["tests"] = pt_ok
                if not pt_ok:
                    evidence["projectReport"] = _format_public_check_failures(
                        list(pt_cmp.get("mismatches", [])),
                        exec_err=pt_cmp.get("execError"),
                    )
                evidence["answerCheck"] = "skipped"
                evidence["mismatches"] = []
                evidence["routed"] = pt_cmp.get("routed", True)
            last_tested_source = current_source
            last_tests_ok = evidence["tests"]
        else:
            last_tested_source = current_source
            last_tests_ok = False
            if use_checker:
                evidence.update({"answerCheck": "skipped", "mismatches": []})
                last_checker_source = current_source
                last_checker_agrees = False
        check_s += time.perf_counter() - t_chk

        if attempt_idx == 0:
            eval_cmp_first = _evaluate_against_suite(task, current_source, eval_obs)
            last_eval_source = current_source
            last_eval_cmp = eval_cmp_first
            first_eval = {
                "structure": struct_ok,
                "tests": evidence["tests"],
                "evalAgrees": struct_ok and evidence["tests"] and eval_cmp_first.get("answerCheck") == "agrees",
                "mismatches": len(eval_cmp_first.get("mismatches", [])),
            }

        arm_accepted = bool(
            struct_ok
            and evidence["tests"]
            and (not use_checker or evidence.get("answerCheck") == "agrees")
        )
        attempts_log.append({
            "attempt": attempt_idx + 1,
            "editReceived": True,
            "structure": struct_ok,
            "structureReason": struct_reason,
            "tests": evidence["tests"],
            "answerCheck": evidence.get("answerCheck", "skipped"),
            "mismatches": len(evidence.get("mismatches", [])),
            "armAccepted": arm_accepted,
        })
        if arm_accepted:
            break

        if struct_ok and evidence["tests"] and use_checker and evidence.get("answerCheck") != "unavailable":
            cur_mis = len(evidence.get("mismatches", []))
            if prev_struct_ok_mismatches is not None and cur_mis >= prev_struct_ok_mismatches:
                stagnant_count += 1
            else:
                stagnant_count = 0
            prev_struct_ok_mismatches = cur_mis

        last_behavioral_fb = _build_fb(evidence, current_source, stagnant_count)

        if not struct_ok:
            if best_valid_source is not None:
                rollback_round += 1
                current_source = best_valid_source
                last_tested_source = best_valid_source
                last_tests_ok = True
                last_checker_source = best_valid_source
                last_checker_agrees = best_valid_check_agrees
                rolled_back_final_clean = (best_mismatches == 0 and best_valid_check_agrees)
                if attempt_idx + 1 < max_attempts and best_valid_evidence is not None:
                    next_fb = _build_fb(best_valid_evidence, best_valid_source, stagnant_count + rollback_round)
                    last_behavioral_fb = format_rollback_delta_feedback(
                        f"best structurally valid refactoring (best mismatches: {best_mismatches})",
                        f"Last edit broke structure ({struct_reason}).",
                        next_fb,
                    )
            elif best_struct_source is not None:
                rollback_round += 1
                current_source = best_struct_source
                last_tested_source = best_struct_source
                last_tests_ok = False
                last_checker_source = best_struct_source
                last_checker_agrees = False
                if attempt_idx + 1 < max_attempts and best_struct_evidence is not None:
                    next_fb = _build_fb(best_struct_evidence, best_struct_source, stagnant_count + rollback_round)
                    last_behavioral_fb = format_rollback_delta_feedback(
                        f"best structurally valid attempt (best mismatches: {best_struct_mismatches})",
                        f"Last edit broke structure ({struct_reason}).",
                        next_fb,
                    )
            elif attempt_idx + 1 < max_attempts and struct_reason in (
                "noop_edit",
                "syntax_error",
                "parse_exception",
                "missing_entry",
                "param_count_changed",
            ):
                current_source = task["source"]
        elif evidence["tests"] and evidence.get("answerCheck") == "changed":
            n_mis = len(evidence.get("mismatches", []))
            if best_valid_source is None or n_mis < best_mismatches:
                best_mismatches = n_mis
                best_valid_source = current_source
                best_valid_evidence = dict(evidence)
                best_valid_check_agrees = False
            else:
                rollback_round += 1
                current_source = best_valid_source
                last_tested_source = best_valid_source
                last_tests_ok = True
                last_checker_source = best_valid_source
                last_checker_agrees = best_valid_check_agrees
                rolled_back_final_clean = (best_mismatches == 0 and best_valid_check_agrees)
                if attempt_idx + 1 < max_attempts and best_valid_evidence is not None:
                    next_fb = _build_fb(best_valid_evidence, best_valid_source, stagnant_count + rollback_round)
                    last_behavioral_fb = format_rollback_delta_feedback(
                        f"best structurally valid refactoring (best mismatches: {best_mismatches})",
                        f"Last edit did not reduce behavioral mismatches ({n_mis} vs best {best_mismatches}).",
                        next_fb,
                    )
        elif struct_ok and evidence["tests"] and (not use_checker or evidence.get("answerCheck") == "agrees"):
            best_mismatches = 0
            best_valid_source = current_source
            best_valid_evidence = dict(evidence)
            best_valid_check_agrees = True
        elif struct_ok:
            # Includes tests failing OR checker returning "unavailable"
            n_mis = len(evidence.get("mismatches", [])) if (use_checker and evidence.get("answerCheck") != "unavailable") else 10**6
            if best_valid_source is not None:
                rollback_round += 1
                current_source = best_valid_source
                last_tested_source = best_valid_source
                last_tests_ok = True
                last_checker_source = best_valid_source
                last_checker_agrees = best_valid_check_agrees
                rolled_back_final_clean = (best_mismatches == 0 and best_valid_check_agrees)
                if attempt_idx + 1 < max_attempts and best_valid_evidence is not None:
                    why_msg = (
                        f"Last edit failed differential execution ({evidence.get('execError') or 'unavailable'})."
                        if evidence.get("answerCheck") == "unavailable"
                        else "Last edit broke public tests."
                    )
                    next_fb = _build_fb(best_valid_evidence, best_valid_source, stagnant_count + rollback_round)
                    last_behavioral_fb = format_rollback_delta_feedback(
                        f"best test-passing refactoring (best mismatches: {best_mismatches})",
                        why_msg,
                        next_fb,
                    )
            else:
                if best_struct_source is None or n_mis < best_struct_mismatches:
                    best_struct_mismatches = n_mis
                    best_struct_source = current_source
                    best_struct_evidence = dict(evidence)
                else:
                    rollback_round += 1
                    current_source = best_struct_source
                    last_tested_source = best_struct_source
                    last_tests_ok = False
                    last_checker_source = best_struct_source
                    last_checker_agrees = False
                    if attempt_idx + 1 < max_attempts and best_struct_evidence is not None:
                        next_fb = _build_fb(best_struct_evidence, best_struct_source, stagnant_count + rollback_round)
                        last_behavioral_fb = format_rollback_delta_feedback(
                            f"best structurally valid attempt (best mismatches: {best_struct_mismatches})",
                            f"Last edit did not reduce mismatches ({n_mis} vs best {best_struct_mismatches}).",
                            next_fb,
                        )
        feedback = last_behavioral_fb

    # Independent final evaluation on O_eval
    final_struct, final_struct_reason = check_structure_polyglot(
        task["language"], task["source"], current_source, task["entry"], task["refactorKind"]
    )
    if not final_struct:
        final_tests = False
    elif last_tested_source == current_source and last_tests_ok is not None:
        final_tests = last_tests_ok
    else:
        pt_fin = _evaluate_against_suite(task, current_source, ordinary_obs)
        final_tests = bool(pt_fin.get("answerCheck") == "agrees" and not pt_fin.get("execError"))
    if last_eval_source == current_source and last_eval_cmp is not None:
        final_eval_cmp = last_eval_cmp
    else:
        final_eval_cmp = _evaluate_against_suite(task, current_source, eval_obs)
    final_eval_agrees = bool(final_eval_cmp.get("answerCheck") == "agrees")

    any_edit_applied = any(a.get("editReceived") for a in attempts_log)
    if not use_checker:
        final_check_agrees = True
    elif not any_edit_applied:
        final_check_agrees = False
    elif rolled_back_final_clean:
        final_check_agrees = True
    elif last_checker_source == current_source and last_checker_agrees is not None:
        final_check_agrees = bool(last_checker_agrees)
    elif final_struct and final_tests:
        chk_fin = _evaluate_against_suite(task, current_source, check_suite)
        final_check_agrees = (chk_fin.get("answerCheck") == "agrees" and bool(chk_fin.get("routed", True)))
    else:
        final_check_agrees = False

    true_pass = bool(final_struct and final_tests and final_eval_agrees)
    first_try_pass = bool(first_eval and first_eval["structure"] and first_eval["tests"] and first_eval["evalAgrees"])
    silent_regression = bool(final_struct and final_tests and not final_eval_agrees)
    overfit_to_xf = bool(use_checker and final_struct and final_tests and final_check_agrees and not final_eval_agrees)
    overfit_after_beh_fb = bool(
        overfit_to_xf
        and any(a.get("editReceived") and int(a.get("mismatches", 0)) > 0 for a in attempts_log[:-1])
    )

    return {
        "task": task["id"],
        "language": task["language"],
        "group": task["group"],
        "repo": task["repo"],
        "origin": task["origin"],
        "refactorKind": task["refactorKind"],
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
            "tests": final_tests,
            "evalAgrees": final_eval_agrees,
            "evalMismatches": len(final_eval_cmp.get("mismatches", [])),
            "answerCheck": final_eval_cmp.get("answerCheck"),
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
        "attempts": attempts_log,
    }


def _preflight_one_task(task: dict[str, Any]) -> dict[str, Any]:
    tid = task["id"]
    ordinary = task["ordinaryObs"]
    b3_obs = task["b3ExtraObs"]
    rs_obs = task["rsExtraObs"]
    eval_obs = task["evalObs"]

    assert 2 <= len(ordinary) <= 5, f"{tid}: ordinary count={len(ordinary)}"
    assert 16 <= len(eval_obs) <= 24, f"{tid}: eval count={len(eval_obs)}"
    assert len(b3_obs) <= 24, f"{tid}: b3 count={len(b3_obs)}"
    assert 4 <= len(rs_obs) <= 24, f"{tid}: rs count={len(rs_obs)} (requires >= 4)"

    _, study2_funcs_path, study2_funcs_entry = _load_study2_exclusions()
    assert (task["repo"], task["path"], task["entry"]) not in study2_funcs_path, f"{tid}: Study 2 path overlap"
    assert (task["repo"], task["entry"]) not in study2_funcs_entry, f"{tid}: Study 2 entry overlap"
    assert (task["repo"], task["entry"].split(".")[-1]) not in study2_funcs_entry, f"{tid}: Study 2 short entry overlap"

    assert_disjoint([r["input"] for r in ordinary + b3_obs], [r["input"] for r in eval_obs], label=f"{tid}:B3_vs_Oeval")
    assert_disjoint([r["input"] for r in ordinary + rs_obs], [r["input"] for r in eval_obs], label=f"{tid}:RS_vs_Oeval")

    # Verify AST metrics & category-to-AST alignment
    ast_info = extract_polyglot_rules(task["language"], task["source"], entry_name=task["entry"])
    assert ast_info["decisionCount"] >= 5 or (
        ast_info["cyclomaticComplexity"] >= 6 and ast_info["decisionCount"] >= 4
    ), f"{tid}: low complexity (dec={ast_info['decisionCount']}, cc={ast_info['cyclomaticComplexity']})"
    if task["refactorKind"] == "guard_clauses":
        assert int(task["metrics"].get("ifNestingDepth", 0)) >= 2 and int(task["metrics"].get("ifCount", 0)) >= 2, (
            f"{tid}: guard_clauses needs ifNestingDepth >= 2 and ifCount >= 2"
        )
    elif task["refactorKind"] == "extract_helper":
        assert (
            (ast_info["decisionCount"] >= 5 or (ast_info["cyclomaticComplexity"] >= 6 and ast_info["decisionCount"] >= 4))
            and task["lineCount"] >= 18
            and int(task["metrics"].get("stmtCount", 0)) >= 8
        ), f"{tid}: extract_helper needs complexity floor, lines>=18, and stmtCount>=8"
    elif task["refactorKind"] == "consolidate_dispatch":
        assert (
            ast_info["decisionCount"] >= 4
            and int(task["metrics"].get("ifCount", 0)) >= 3
            and not bool(task["metrics"].get("hasSwitchOrMap", False))
        ), f"{tid}: consolidate_dispatch needs dec>=4, ifCount>=3, and not hasSwitchOrMap"

    target_lines = {int(r["line"]) for r in task["normalizedSpec"]["rules"] if isinstance(r.get("line"), int)}
    eval_cov_lines = set().union(*(set(r.get("ruleLines", [])) for r in eval_obs))
    eval_cov_pct = round(100.0 * len(eval_cov_lines & target_lines) / len(target_lines), 2) if target_lines else 100.0
    min_eval_cov = 50.0
    assert eval_cov_pct >= min_eval_cov, f"{tid}: evalRuleCoveragePct={eval_cov_pct} < {min_eval_cov}"

    # Verify M_t(e) rejects no-op edit
    noop_ok, noop_reason = check_structure_polyglot(
        task["language"], task["source"], task["source"], task["entry"], task["refactorKind"]
    )
    assert not noop_ok, f"{tid}: noop unexpectedly passed M_t(e)"

    # Verify native execution on ALL inputs (uninstrumented + instrumented)
    all_obs = ordinary + b3_obs + rs_obs + eval_obs
    all_inputs = [r["input"] for r in all_obs]
    uninst = execute_inputs_on_source(task, task["source"], all_inputs, instrument=False)
    for exp_row, act_row in zip(all_obs, uninst, strict=True):
        assert act_row["ok"], f"{tid}: uninstrumented execution error: {act_row}"
        assert outcomes_equal(exp_row["outcome"], act_row["outcome"]), (
            f"{tid}: outcome mismatch for {exp_row['input']}: {exp_row['outcome']} != {act_row['outcome']}"
        )

    # Verify feedback formatters work cleanly
    fb_task = {"entry": task["entry"], "target": task["entry"], "source": task["path"], "destination": task["path"]}
    rule_fb = ""
    raw_fb = ""
    for cand_row in (rs_obs + ordinary + eval_obs):
        syn_ev = {
            "structure": True,
            "tests": True,
            "routed": True,
            "answerCheck": "changed",
            "mismatches": [{
                "input": cand_row["input"],
                "expected": cand_row["outcome"],
                "actual": {"value": "__synthetic__"},
                "returnLine": cand_row.get("returnLine"),
                "ruleLines": cand_row.get("ruleLines", []),
            }],
        }
        raw_fb = format_raw_feedback(fb_task, syn_ev)
        rule_fb = format_rule_level_feedback(fb_task, syn_ev, task["normalizedSpec"])
        if "Rule #" in rule_fb:
            break
    assert raw_fb and "Rule #" in rule_fb, f"{tid}: rule_fb missing Rule #: {rule_fb[:160]}"

    return {
        "id": tid,
        "language": task["language"],
        "group": task["group"],
        "repo": task["repo"],
        "origin": task["origin"],
        "refactorKind": task["refactorKind"],
        "ordinaryCount": len(ordinary),
        "b3Count": len(b3_obs),
        "rsCount": len(rs_obs),
        "evalCount": len(eval_obs),
        "rulesCount": len(task["normalizedSpec"]["rules"]),
        "ruleCoveragePct": task["synthStats"]["rule_coverage_pct"],
        "evalRuleCoveragePct": eval_cov_pct,
        "noopRejectedReason": noop_reason,
    }


def cmd_preflight(workers: int = 6, limit: int = 0, study_dir: Path | str | None = None) -> None:
    """Pure offline verification of all 120 tasks (0 LLM calls, 0 leakage)."""
    t0 = time.monotonic()
    ensure_java_harness()
    ensure_go_harness()

    sdir = _resolve_study_dir(study_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"][:limit] if limit > 0 else manifest["tasks"]

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_preflight_one_task, t): t["id"] for t in tasks}
        for idx, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[preflight] verified {idx}/{len(tasks)} tasks...", flush=True)

    results.sort(key=lambda r: r["id"])
    by_group: dict[str, dict[str, Any]] = {}
    for grp in ("python", "jsts", "java", "go"):
        sub = [r for r in results if r["group"] == grp]
        by_group[grp] = {
            "count": len(sub),
            "meanOrdinary": round(sum(r["ordinaryCount"] for r in sub) / len(sub), 2) if sub else 0,
            "meanB3": round(sum(r["b3Count"] for r in sub) / len(sub), 2) if sub else 0,
            "meanRS": round(sum(r["rsCount"] for r in sub) / len(sub), 2) if sub else 0,
            "meanEval": round(sum(r["evalCount"] for r in sub) / len(sub), 2) if sub else 0,
            "meanRuleCoveragePct": round(sum(r["ruleCoveragePct"] for r in sub) / len(sub), 2) if sub else 0,
            "meanEvalRuleCoveragePct": round(sum(r["evalRuleCoveragePct"] for r in sub) / len(sub), 2) if sub else 0,
        }

    report = {
        "llmCallsUsed": 0,
        "zeroLeakageVerified": True,
        "verifiedTasks": len(results),
        "elapsedSeconds": round(time.monotonic() - t0, 2),
        "byGroup": by_group,
        "tasks": results,
    }
    _atomic_write_json(sdir / "preflight.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))


def _select_tasks(manifest: dict[str, Any], limit: int = 0, pilot: bool = False) -> list[dict[str, Any]]:
    tasks = list(manifest["tasks"])
    if pilot:
        selected: list[dict[str, Any]] = []
        for grp in ("python", "jsts", "java", "go"):
            grp_tasks = [t for t in tasks if t["group"] == grp]
            by_kind: list[dict[str, Any]] = []
            for _round in range(2):
                for kind in ("guard_clauses", "extract_helper", "consolidate_dispatch"):
                    match = next((t for t in grp_tasks if t["refactorKind"] == kind and t not in by_kind), None)
                    if match:
                        by_kind.append(match)
            for t in grp_tasks:
                if len(by_kind) >= 6:
                    break
                if t not in by_kind:
                    by_kind.append(t)
            selected.extend(by_kind[:6])
        return selected
    return tasks[:limit] if limit > 0 else tasks


def _row_rule_lines(row: dict[str, Any]) -> list[int]:
    raw = row.get("ruleLines") if row.get("ruleLines") is not None else row.get("covered_lines")
    return sorted({int(x) for x in (raw or ()) if isinstance(x, int)})


def _trim_ordinary_obs_if_overcovered(
    ordinary_obs: list[dict[str, Any]],
    target_lines: set[int],
) -> list[dict[str, Any]]:
    """Trim excess nominal seeds ONLY if ordinaryObs covers >50% of spec rules (keeping >=2)."""
    if not target_lines or len(ordinary_obs) <= 2:
        return list(ordinary_obs)
    full_cov = set().union(*(set(_row_rule_lines(r)) for r in ordinary_obs))
    if len(full_cov & target_lines) / len(target_lines) <= 0.50:
        return list(ordinary_obs)

    import itertools

    def _is_exc(r: dict[str, Any]) -> bool:
        out = r.get("outcome")
        return isinstance(out, dict) and ("exception" in out)

    best_under_50: tuple[tuple[int, int, float], list[dict[str, Any]]] | None = None
    best_min_cov: tuple[tuple[int, float, int], list[dict[str, Any]]] | None = None
    n = len(ordinary_obs)
    for k in range(n - 1, 1, -1):
        for idxs in itertools.combinations(range(n), k):
            sub = [ordinary_obs[i] for i in idxs]
            cov = set().union(*(set(_row_rule_lines(r)) for r in sub))
            ratio = len(cov & target_lines) / len(target_lines)
            non_exc = sum(1 for r in sub if not _is_exc(r))
            if ratio <= 0.50:
                score = (k, non_exc, -ratio)
                if best_under_50 is None or score > best_under_50[0]:
                    best_under_50 = (score, sub)
            if k == 2:
                score_min = (non_exc, -ratio, -k)
                if best_min_cov is None or score_min > best_min_cov[0]:
                    best_min_cov = (score_min, sub)
    if best_under_50 is not None:
        return best_under_50[1]
    return best_min_cov[1] if best_min_cov is not None else list(ordinary_obs[:2])


def _cap_rs_exceptions(rs_obs: list[dict[str, Any]], max_exc_ratio: float = 0.20) -> list[dict[str, Any]]:
    """Ensure crash/exception ratio in rsExtraObs stays <= 20% whenever >=4 normal rows exist."""
    if len(rs_obs) <= 4:
        return rs_obs
    normal = [r for r in rs_obs if not (isinstance(r.get("outcome"), dict) and "exception" in r["outcome"])]
    exc = [r for r in rs_obs if isinstance(r.get("outcome"), dict) and "exception" in r["outcome"]]
    if not exc or (len(exc) / len(rs_obs)) <= max_exc_ratio:
        return rs_obs
    max_exc = max(0, int((max_exc_ratio * len(normal)) / max(1e-9, 1.0 - max_exc_ratio)))
    if len(normal) + min(len(exc), max_exc) < 4:
        return rs_obs
    kept_exc: list[dict[str, Any]] = []
    seen_exc: set[str] = set()
    for r in exc:
        ename = str((r.get("outcome") or {}).get("exception") or "")
        if ename not in seen_exc and len(kept_exc) < max_exc:
            seen_exc.add(ename)
            kept_exc.append(r)
    for r in exc:
        if len(kept_exc) >= max_exc:
            break
        if r not in kept_exc:
            kept_exc.append(r)
    kept_set = {canonical_key(r["input"]) for r in normal + kept_exc}
    return [r for r in rs_obs if canonical_key(r["input"]) in kept_set]


def _refresh_b3_one(task: dict[str, Any]) -> tuple[str, list[dict[str, Any]], float, dict[str, Any]]:
    ordinary_inputs = [r["input"] for r in task["ordinaryObs"]]
    eval_inputs = [r["input"] for r in task["evalObs"]]
    with open_prober(task, instrument=True) as prober:
        t_b3 = time.perf_counter()
        b3_res = coverage_guided_diff_inputs(
            seed_inputs=ordinary_inputs,
            probe_fn=prober.probe_one,
            exclude_inputs=eval_inputs,
            max_keep=20,
            rng_seed=2027,
        )
        b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
        b3_obs = []
        for inp in b3_res["check_inputs"]:
            row = prober.probe_one(inp)
            if row.get("ok"):
                b3_obs.append({
                    "input": inp,
                    "outcome": row["outcome"],
                    "returnLine": row.get("returnLine"),
                    "ruleLines": _row_rule_lines(row),
                })
    assert_disjoint([r["input"] for r in task["ordinaryObs"] + b3_obs], eval_inputs, label=f"refresh_b3:{task['id']}")
    return task["id"], b3_obs, b3_ms, b3_res["stats"]


def _refresh_v3_one(task: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(task)
    target_lines = {int(r["line"]) for r in updated["normalizedSpec"]["rules"] if isinstance(r.get("line"), int)}
    updated["ordinaryObs"] = _trim_ordinary_obs_if_overcovered(updated["ordinaryObs"], target_lines)
    ordinary_inputs = [r["input"] for r in updated["ordinaryObs"]]
    eval_inputs = [r["input"] for r in updated["evalObs"]]

    with open_prober(updated, instrument=True) as prober:
        t_b3 = time.perf_counter()
        b3_res = coverage_guided_diff_inputs(
            seed_inputs=ordinary_inputs,
            probe_fn=prober.probe_one,
            exclude_inputs=eval_inputs,
            max_keep=24,
            rng_seed=2027,
        )
        b3_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)
        b3_obs = []
        for inp in b3_res["check_inputs"]:
            row = prober.probe_one(inp)
            if row.get("ok"):
                b3_obs.append({
                    "input": inp,
                    "outcome": row["outcome"],
                    "returnLine": row.get("returnLine"),
                    "ruleLines": _row_rule_lines(row),
                })

        t_rs = time.perf_counter()
        rs_res = synthesize_polyglot_spec_inputs(
            task=updated,
            normalized_spec=updated["normalizedSpec"],
            seed_inputs=ordinary_inputs,
            probe_fn=prober.probe_one,
            exclude_inputs=eval_inputs,
            max_keep=24,
        )
        rs_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
        rs_obs = []
        for inp in rs_res["check_inputs"]:
            row = prober.probe_one(inp)
            if row.get("ok"):
                rs_obs.append({
                    "input": inp,
                    "outcome": row["outcome"],
                    "returnLine": row.get("returnLine"),
                    "ruleLines": _row_rule_lines(row),
                })
        rs_obs = _cap_rs_exceptions(rs_obs, max_exc_ratio=0.20)

    if b3_obs:
        updated["b3ExtraObs"] = b3_obs
        updated["b3SynthMs"] = b3_ms
        updated["b3Stats"] = b3_res["stats"]
    if len(rs_obs) >= 4:
        updated["rsExtraObs"] = rs_obs
        updated["rsSynthMs"] = rs_ms
        updated["synthStats"] = rs_res["stats"]
        updated["rsStats"] = {
            **rs_res["stats"],
            "count": len(rs_obs),
            "crashPct": round(
                100.0 * sum(1 for r in rs_obs if isinstance(r.get("outcome"), dict) and "exception" in r["outcome"]) / len(rs_obs),
                2,
            ),
        }

    assert_disjoint([r["input"] for r in updated["ordinaryObs"] + updated["b3ExtraObs"]], eval_inputs, label=f"v3_b3:{updated['id']}")
    assert_disjoint([r["input"] for r in updated["ordinaryObs"] + updated["rsExtraObs"]], eval_inputs, label=f"v3_rs:{updated['id']}")
    return updated


def cmd_build_v3(workers: int = 8, study_dir: Path | str | None = None) -> None:
    """Build metrics/crosslang-v3/ from crosslang-v2 (0 LLM calls, preserves crosslang-v2/)."""
    t0 = time.monotonic()
    ensure_java_harness()
    ensure_go_harness()

    src_manifest = json.loads((_V2_RESULTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    out_dir = _resolve_study_dir(study_dir) if study_dir is not None else _V3_RESULTS_DIR
    if out_dir.resolve() == _V2_RESULTS_DIR.resolve():
        raise ValueError("Refusing to overwrite crosslang-v2; specify crosslang-v3.")
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = list(src_manifest["tasks"])
    refreshed: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_refresh_v3_one, t): t["id"] for t in tasks}
        for idx, fut in enumerate(as_completed(futs), 1):
            t_new = fut.result()
            refreshed[t_new["id"]] = t_new
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[build-v3 {idx}/{len(tasks)}] {t_new['id']}", flush=True)

    ordered = [refreshed[t["id"]] for t in tasks]
    new_manifest = dict(src_manifest)
    new_manifest["benchmark"] = "crosslang-v3"
    new_manifest["sourceBenchmark"] = "crosslang-v2"
    new_manifest["tasks"] = ordered
    _atomic_write_json(out_dir / "manifest.json", new_manifest)
    print(f"[build-v3] Wrote {len(ordered)} tasks to {out_dir / 'manifest.json'} in {time.monotonic() - t0:.1f}s", flush=True)
    cmd_preflight(workers=workers, study_dir=out_dir)


def cmd_refresh_b3(workers: int = 8, study_dir: Path | str | None = None) -> None:
    sdir = _resolve_study_dir(study_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    ensure_java_harness()
    ensure_go_harness()
    updates: dict[str, tuple[list[dict[str, Any]], float, dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_refresh_b3_one, t): t["id"] for t in tasks}
        for idx, fut in enumerate(as_completed(futs), 1):
            tid, b3_obs, b3_ms, b3_stats = fut.result()
            updates[tid] = (b3_obs, b3_ms, b3_stats)
            if idx % 30 == 0 or idx == len(tasks):
                print(f"[refresh-b3 {idx}/{len(tasks)}] {tid} count={len(b3_obs)}", flush=True)
    for t in tasks:
        b3_obs, b3_ms, b3_stats = updates[t["id"]]
        if b3_obs:
            t["b3ExtraObs"] = b3_obs
            t["b3SynthMs"] = b3_ms
            t["b3Stats"] = b3_stats
    _atomic_write_json(sdir / "manifest.json", manifest)
    b3_avg = round(sum(len(t["b3ExtraObs"]) for t in tasks) / len(tasks), 2)
    rs_avg = round(sum(len(t["rsExtraObs"]) for t in tasks) / len(tasks), 2)
    print(f"DONE refresh-b3: n={len(tasks)} b3_avg={b3_avg} rs_avg={rs_avg}", flush=True)


def cmd_run(
    workers: int = 16,
    limit: int = 0,
    pilot: bool = False,
    arms_filter: list[str] | None = None,
    models: list[str] | None = None,
    force: bool = False,
    trials_subdir: str = "trials",
    study_dir: Path | str | None = None,
    temperature: float = 0.0,
) -> None:
    sdir = _resolve_study_dir(study_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    tasks = _select_tasks(manifest, limit=limit, pilot=pilot)
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    pool = UnifiedProviderPool()
    trials_dir = sdir / trials_subdir
    trials_dir.mkdir(parents=True, exist_ok=True)
    shared_a1_dir = trials_dir / "_shared_a1"
    if force and shared_a1_dir.exists():
        import shutil
        shutil.rmtree(shared_a1_dir, ignore_errors=True)
    shared_a1_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[dict[str, Any], str, str]] = []
    prewarm_keys: dict[tuple[str, str, str], tuple[str, dict[str, Any], str]] = {}
    for task in tasks:
        for m in active_models:
            for arm in active_arms:
                out_f = trials_dir / m / task["id"] / f"{arm}.json"
                if force or not out_f.is_file():
                    jobs.append((task, m, arm))
                    a1_grp = "spec" if arm in ("spec-before-edit", "refactorseal") else "nospec"
                    a1_cache = _shared_a1_cache_path(shared_a1_dir, a1_grp, m, 0, task["id"], temperature)
                    a1_ok = False
                    if a1_cache.is_file():
                        cached_a1 = json.loads(a1_cache.read_text(encoding="utf-8"))
                        a1_ok = abs(float(cached_a1.get("temperature", 0.2)) - float(temperature)) < 1e-9
                    if not a1_ok:
                        prewarm_keys[(a1_grp, m, task["id"])] = (a1_grp, task, m)

    print(
        f"Scheduled {len(jobs)} crosslang trials (dir={sdir.name}, temp={temperature}, prewarmA1={len(prewarm_keys)}) across {len(pool.slots)} llm-gateway accounts...",
        flush=True,
    )

    if prewarm_keys:
        with ThreadPoolExecutor(max_workers=workers) as pex:
            pfuts = [
                pex.submit(_prewarm_shared_a1, a1_grp, task, m, 0, pool, shared_a1_dir, temperature)
                for a1_grp, task, m in prewarm_keys.values()
            ]
            pdone = 0
            for pfut in as_completed(pfuts):
                pfut.result()
                pdone += 1
                if pdone % 20 == 0 or pdone == len(pfuts):
                    print(f"[prewarmA1 {pdone}/{len(pfuts)}] cached", flush=True)

    def _run_job(job: tuple[dict[str, Any], str, str]) -> tuple[str, str, str, bool]:
        task, m, arm = job
        out_f = trials_dir / m / task["id"] / f"{arm}.json"
        res = run_single_trial(
            pool, m, task, arm, run_idx=0, temperature=temperature, max_attempts=4, shared_a1_dir=shared_a1_dir
        )
        _atomic_write_json(out_f, res)
        return m, task["id"], arm, res["truePass"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            m, tid, arm, ok = fut.result()
            done += 1
            if done % 20 == 0 or not ok:
                print(f"[{done}/{len(jobs)}] {m} {tid} {arm} -> pass={ok}", flush=True)

    cmd_summarize(
        limit=limit,
        pilot=pilot,
        arms_filter=list(active_arms),
        models=list(active_models),
        trials_subdir=trials_subdir,
        study_dir=sdir,
    )


def cmd_summarize(
    limit: int = 0,
    pilot: bool = False,
    arms_filter: list[str] | None = None,
    models: list[str] | None = None,
    trials_subdir: str = "trials",
    study_dir: Path | str | None = None,
) -> None:
    sdir = _resolve_study_dir(study_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    tasks = _select_tasks(manifest, limit=limit, pilot=pilot)
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    trials_dir = sdir / trials_subdir

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "truePass": sum(1 for r in rows if r["truePass"]),
            "passRatePct": round(100.0 * sum(1 for r in rows if r["truePass"]) / n, 2),
            "firstTryPass": sum(1 for r in rows if r["firstTryPass"]),
            "silentRegressions": sum(1 for r in rows if r["silentRegression"]),
            "overfitToXf": sum(1 for r in rows if r["overfitToXf"]),
            "invalidEdits": sum(r["invalidEdits"] for r in rows),
            "formatRepairs": sum(r["formatRepairs"] for r in rows),
            "meanAttempts": round(sum(r["attemptsUsed"] for r in rows) / n, 3),
            "meanTotalS": round(sum(r["timing"]["totalS"] for r in rows) / n, 2),
        }

    summary: dict[str, Any] = {"models": {}}
    for m in active_models:
        disp = API_MODEL_TO_DISPLAY.get(m, m)
        m_stats: dict[str, Any] = {"overall": {}, "byGroup": {}}
        for arm in active_arms:
            rows = []
            for t in tasks:
                p = trials_dir / m / t["id"] / f"{arm}.json"
                if p.is_file():
                    rows.append(json.loads(p.read_text(encoding="utf-8")))
            if rows:
                m_stats["overall"][arm] = _agg(rows)
                for grp in ("python", "jsts", "java", "go"):
                    m_stats["byGroup"].setdefault(grp, {})[arm] = _agg([r for r in rows if r["group"] == grp])
        summary["models"][disp] = m_stats

    _atomic_write_json(sdir / "summary.json", summary)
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
    ap.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=("preflight", "refresh-b3", "build-v3", "refresh-v3", "run", "summarize"),
    )
    ap.add_argument("--study-dir", default=None)
    ap.add_argument("--build-v3", action="store_true")
    ap.add_argument("--refresh-v3", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trials-subdir", default="trials")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    arms_parsed = _split_multi_arg(args.arms)
    models_parsed = _split_multi_arg(args.models)
    action = "build-v3" if (args.build_v3 or args.refresh_v3) else args.action
    if action == "preflight":
        cmd_preflight(workers=min(args.workers, 8), limit=args.limit, study_dir=args.study_dir)
    elif action == "refresh-b3":
        cmd_refresh_b3(workers=min(args.workers, 8), study_dir=args.study_dir)
    elif action in ("build-v3", "refresh-v3"):
        cmd_build_v3(workers=min(args.workers, 8), study_dir=args.study_dir)
    elif action == "run":
        cmd_run(
            workers=args.workers,
            limit=args.limit,
            pilot=args.pilot,
            arms_filter=arms_parsed,
            models=models_parsed,
            force=args.force,
            trials_subdir=args.trials_subdir,
            study_dir=args.study_dir,
            temperature=args.temperature,
        )
    else:
        cmd_summarize(
            limit=args.limit,
            pilot=args.pilot,
            arms_filter=arms_parsed,
            models=models_parsed,
            trials_subdir=args.trials_subdir,
            study_dir=args.study_dir,
        )


if __name__ == "__main__":
    main()
