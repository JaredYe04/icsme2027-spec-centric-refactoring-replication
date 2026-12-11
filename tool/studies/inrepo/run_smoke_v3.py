"""Unified 6-arm Python repository refactoring runner (v3) with zero-leakage oracle.

Implements:
- B1: ordinary (source + neutral prompt + project tests)
- B2: testgen-loop (Choi et al. pre-edit LLM regression tests + project tests)
- A1: spec-before-edit (normalized Agile-SOFL contract + project tests)
- B3: diff-check-only (blind seed mutation ONLY; raw counterexample feedback)
- A2: refactorseal-no-rule-fb (upfront spec + spec-guided inputs; raw feedback)
- Ours: refactorseal (upfront spec + spec-guided inputs; 4-part rule-level feedback)

Shared across all arms:
- UnifiedProviderPool (6 llm-gateway accounts, temperature=0.2)
- Unified AST-anchored edit harness (ast_edit_harness.apply_edits_with_repair)
- Strict zero-leakage enforcement: canonical(X_f) & canonical(O_eval) == empty
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import subprocess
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
try:
    import run_spec_effect as v1
except ImportError:
    class _LegacyV1Stub:
        ModelPool = object
        ServiceError = RuntimeError
    v1 = _LegacyV1Stub  # Legacy v1 runner excluded from replication package
import run_spec_effect_v2 as v2
from arm_testgen_loop import (
    PRE_REG_TEST_REL,
    generate_and_filter_regression_tests,
    run_augmented_project_tests,
)
from tool.shared.provider_pool import API_MODEL_TO_DISPLAY, UnifiedProviderPool
from tool.method.ast_edit_harness import apply_edits_with_repair
from tool.method.rule_feedback import format_raw_feedback, format_rule_level_feedback
from tool.method.spec_input_synthesizer import (
    assert_disjoint,
    canonical_key,
    coverage_guided_diff_inputs,
    naive_diff_inputs,
    synthesize_spec_guided_inputs,
)
from tool.method.spec_normalizer import (
    extract_ordered_rules,
    format_behavior_contract,
    normalize_rules,
)

ARMS: tuple[str, ...] = (
    "ordinary",
    "testgen-loop",
    "spec-before-edit",
    "diff-check-only",
    "refactorseal-no-rule-fb",
    "refactorseal",
)

OUTPUT_DIR = context.RESULTS / "smoke-v3"


_PERSISTENT_WORKER_CODE = r"""
import contextlib, io, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import project_context as pc

task = json.loads(sys.stdin.readline())
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = pc.probe_in_project(task, Path.cwd(), [req["input"]])
        print(json.dumps({"ok": True, "row": rows[0]}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
"""


class PersistentProber:
    """Long-lived isolated subprocess for fast probing inside a single checkout."""

    def __init__(self, task: dict[str, Any], folder: Path, timeout_s: float = 2.5):
        self.task = task
        self.folder = folder
        self.timeout_s = timeout_s
        self.cache: dict[str, dict[str, Any]] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._warmed = False
        self._ever_warmed = False
        self.timeout_count = 0
        self._start()

    def _start(self) -> None:
        self._queue = queue.Queue()
        self._warmed = False
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _PERSISTENT_WORKER_CODE, str(INREPO_DIR)],
            cwd=self.folder,
            env=context.safe_environment(self.folder),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        stdout = self._proc.stdout

        def _reader() -> None:
            try:
                for line in stdout:
                    self._queue.put(line)
            finally:
                self._queue.put(None)

        threading.Thread(target=_reader, daemon=True).start()
        self._proc.stdin.write(json.dumps(self.task) + "\n")
        self._proc.stdin.flush()

    def probe_one(self, candidate: Any, *, use_cache: bool = True) -> dict[str, Any]:
        key = canonical_key(candidate)
        if use_cache and key in self.cache:
            return self.cache[key]
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._proc is not None and self._proc.stdin is not None
        wait_s = (
            max(self.timeout_s, 15.0)
            if not self._ever_warmed
            else (max(self.timeout_s, 5.0) if not self._warmed else self.timeout_s)
        )
        try:
            self._proc.stdin.write(json.dumps({"input": candidate}) + "\n")
            self._proc.stdin.flush()
            out_line = self._queue.get(timeout=wait_s)
            if not out_line:
                raise RuntimeError("Worker EOF")
            self._warmed = True
            self._ever_warmed = True
            resp = json.loads(out_line)
        except queue.Empty:
            self.timeout_count += 1
            self.close()
            self._start()
            res = {"ok": False, "covered_lines": set(), "error": "ProbeTimeout"}
            self.cache[key] = res
            return res
        except Exception as exc:
            self.close()
            self._start()
            res = {"ok": False, "covered_lines": set(), "error": str(exc)}
            self.cache[key] = res
            return res

        if not resp.get("ok"):
            res = {"ok": False, "covered_lines": set(), "error": resp.get("error", "probe failed")}
        else:
            row = resp["row"]
            res = {
                "ok": bool(row.get("caller")),
                "covered_lines": set(row.get("ruleLines") or ()),
                "returnLine": row.get("returnLine"),
                "exception": (row.get("outcome") or {}).get("exception"),
                "row": row,
            }
        self.cache[key] = res
        return res

    def close(self) -> None:
        if self._proc is not None:
            pid = self._proc.pid
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                if os.name == "nt" and pid:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                else:
                    self._proc.terminate()
                    self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> PersistentProber:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _source_files(task: dict[str, Any], folder: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for rel in v2.editable_paths(task):
        p = folder / rel
        if p.is_file():
            files[rel] = context.text(p)
    return files


def _build_independent_eval_suite(
    task: dict[str, Any],
    folder: Path,
    source_text: str,
    prober: PersistentProber,
    ordinary_inputs: list[Any],
    target_total: int = 16,
) -> list[dict[str, Any]]:
    """Construct an independent evaluation suite strictly disjoint from ordinary inputs.

    Combines task['undisclosed'] with additional independent perturbations seeded
    from undisclosed inputs (never shared with B3/Ours synthesis).
    """
    ord_keys = {canonical_key(x) for x in ordinary_inputs}
    eval_inputs: list[Any] = []
    seen: set[str] = set(ord_keys)

    for item in task.get("undisclosed", []):
        k = canonical_key(item)
        if k not in seen:
            seen.add(k)
            eval_inputs.append(item)

    # Expand with independent mutations seeded from undisclosed inputs (separate seed space)
    extra_cands = naive_diff_inputs(
        list(task.get("undisclosed", [])) or list(ordinary_inputs),
        exclude_inputs=ordinary_inputs + eval_inputs,
        max_count=max(24, target_total * 2),
    )
    for cand in extra_cands:
        if len(eval_inputs) >= target_total:
            break
        k = canonical_key(cand)
        if k in seen:
            continue
        res = prober.probe_one(cand)
        if res.get("ok"):
            seen.add(k)
            eval_inputs.append(cand)

    observations: list[dict[str, Any]] = []
    for inp in eval_inputs:
        res = prober.probe_one(inp)
        if res.get("ok") and "row" in res:
            observations.append(res["row"])
    return observations


def prepare_task_manifest(
    task: dict[str, Any],
    tar: Path,
    llm_pool: UnifiedProviderPool | None = None,
    assist_model: str | None = None,
) -> dict[str, Any]:
    """Run offline preflight + spec normalization + disjoint X_f / O_eval synthesis."""
    with context.checkout(tar) as folder:
        passed, out = v2.public_tests_v2(task, folder, timeout=240)
        if not passed:
            raise RuntimeError(f"Original tests failed for {task['id']}:\n{out}")

        source_text = context.text(folder / task["source"])
        t0 = time.perf_counter()
        raw_spec = extract_ordered_rules(source_text, task["entry"])
        norm_spec = normalize_rules(raw_spec)
        spec_recovery_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        contract_text = format_behavior_contract(norm_spec)

        ordinary_inputs = list(task["ordinary"])
        with PersistentProber(task, folder) as prober:
            ordinary_obs: list[dict[str, Any]] = []
            for inp in ordinary_inputs:
                res = prober.probe_one(inp)
                if not res.get("ok"):
                    raise RuntimeError(f"Ordinary input missed caller for {task['id']}: {res}")
                ordinary_obs.append(res["row"])

            # Build independent O_eval first so X_f synthesis strictly excludes it
            eval_obs = _build_independent_eval_suite(
                task, folder, source_text, prober, ordinary_inputs, target_total=16
            )
            eval_inputs = [row["input"] for row in eval_obs]

            # B3 coverage-guided differential fuzzing (NO AST / spec / O_eval access; same budget max_keep=28)
            t_b3 = time.perf_counter()
            b3_res = coverage_guided_diff_inputs(
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=eval_inputs,
                max_keep=28,
            )
            b3_extra_obs = [prober.probe_one(c)["row"] for c in b3_res["check_inputs"]]
            b3_synth_ms = round((time.perf_counter() - t_b3) * 1000.0, 2)

            # RefactorSeal / A2 spec-guided inputs
            t_rs = time.perf_counter()
            synth_res = synthesize_spec_guided_inputs(
                source_text=source_text,
                entry_name=task["entry"],
                normalized_spec=norm_spec,
                seed_inputs=ordinary_inputs,
                probe_fn=prober.probe_one,
                exclude_inputs=eval_inputs,
                llm_pool=llm_pool,
                model=assist_model,
                max_keep=28,
            )
            rs_synth_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            rs_extra_obs = [prober.probe_one(c)["row"] for c in synth_res["check_inputs"]]

        # Verify reference refactoring satisfies structural & behavioral checks
        orig_files = _source_files(task, folder)
        if task.get("origin") == "historical":
            history = context.DATA / task["repo"].replace("/", "__")
            context.reference(task, folder, history)
        else:
            context.reference(task, folder, None)
        ref_struct = v2.check_structure_v2(task, folder, orig_files)
        ref_tests, _ = v2.public_tests_v2(task, folder, timeout=240)
        if not (ref_struct and ref_tests):
            raise RuntimeError(f"Reference failed struct/tests for {task['id']}: {ref_struct}, {ref_tests}")

        # Filter any candidate input that disagrees on the official reference refactoring (non-deterministic)
        def _keep_ref_agreeing(obs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if not obs_list:
                return []
            ans = v2.compare_answers_v2(task, folder, obs_list, structure_ok=ref_struct, timeout=90)
            bad = {canonical_key(m["input"]) for m in ans.get("mismatches", [])}
            return [r for r in obs_list if canonical_key(r["input"]) not in bad]

        eval_obs = _keep_ref_agreeing(eval_obs)
        b3_extra_obs = _keep_ref_agreeing(b3_extra_obs)
        rs_extra_obs = _keep_ref_agreeing(rs_extra_obs)

    # Hard zero-leakage assertions
    eval_inp_final = [r["input"] for r in eval_obs]
    assert_disjoint(
        [r["input"] for r in ordinary_obs + b3_extra_obs],
        eval_inp_final,
        label=f"{task['id']}:B3_vs_Oeval",
    )
    assert_disjoint(
        [r["input"] for r in ordinary_obs + rs_extra_obs],
        eval_inp_final,
        label=f"{task['id']}:RS_vs_Oeval",
    )

    return {
        "id": task["id"],
        "archiveSHA256": context.file_hash(tar),
        "specRecoveryMs": spec_recovery_ms,
        "b3SynthMs": b3_synth_ms,
        "rsSynthMs": rs_synth_ms,
        "synthStats": synth_res["stats"],
        "normalizedSpec": norm_spec,
        "contractText": contract_text,
        "ordinaryObs": ordinary_obs,
        "b3ExtraObs": b3_extra_obs,
        "rsExtraObs": rs_extra_obs,
        "evalObs": eval_obs,
    }


def _build_edit_prompt(
    task: dict[str, Any],
    folder: Path,
    feedback: str,
    contract_text: str | None,
    ordinary_obs: list[dict[str, Any]],
) -> str:
    instruction = v2.sanitize_instruction(task)
    parts = [
        instruction,
        f"Target entry symbol: '{task['entry']}' in '{task['source']}'; "
        f"target destination symbol: '{task['target']}' in '{task['destination']}'.",
        "Edit only the listed source files. Keep all externally observable behavior and exception semantics identical.",
        "Respond with ONLY one JSON object of this exact form:\n"
        f'{{"edits": [{{"path": "{task["source"]}", "symbol": "{task["entry"]}", "action": "replace", "code": "complete def/method code"}}]}}'
        '\nAllowed actions: "replace", "insert_after", "insert_before", "add_import". '
        "Prefer symbol-level edits using the exact qualified symbol name (e.g. 'ClassName.method'). "
        'For module-level constants or partial edits where symbol replacement does not apply, you may use {"path": "...", "before": "exact text", "after": "replacement"}.',
    ]
    if contract_text is not None:
        cases = [{"input": r["input"], "requiredOutcome": r["outcome"]} for r in ordinary_obs]
        parts.append(
            contract_text
            + "\n\nRequired outcomes on sample project inputs:\n"
            + json.dumps(cases, ensure_ascii=False)
        )
    if feedback:
        parts.append("Previous attempt feedback (fix all remaining issues):\n" + feedback)
    for rel in v2.editable_paths(task):
        p = folder / rel
        content = context.text(p) if p.is_file() else "(new file)"
        parts.append(f"=== {rel} ===\n{content}")
    return "\n\n".join(parts)


def run_single_trial(
    pool: UnifiedProviderPool,
    model: str,
    task: dict[str, Any],
    arm: str,
    manifest: dict[str, Any],
    tar: Path,
    run_idx: int = 0,
    temperature: float = 0.2,
    max_attempts: int = 4,
) -> dict[str, Any]:
    """Execute one complete refactoring trial under the unified 6-arm protocol."""
    assert arm in ARMS, f"Unknown arm {arm}"
    api_model = pool.resolve_model(model)
    display_model = API_MODEL_TO_DISPLAY.get(api_model, api_model)

    eval_obs = manifest["evalObs"]
    ordinary_obs = manifest["ordinaryObs"]
    assert_disjoint(
        [r["input"] for r in ordinary_obs + manifest["b3ExtraObs"] + manifest["rsExtraObs"]],
        [r["input"] for r in eval_obs],
        label=f"trial:{task['id']}",
    )

    use_spec_upfront = arm in ("spec-before-edit", "refactorseal-no-rule-fb", "refactorseal")
    use_checker = arm in ("diff-check-only", "refactorseal-no-rule-fb", "refactorseal")
    use_rule_fb = arm == "refactorseal"
    if arm == "diff-check-only":
        check_suite = ordinary_obs + manifest["b3ExtraObs"]
        input_synth_ms = manifest["b3SynthMs"]
    elif arm in ("refactorseal-no-rule-fb", "refactorseal"):
        check_suite = ordinary_obs + manifest["rsExtraObs"]
        input_synth_ms = manifest["rsSynthMs"]
    else:
        check_suite = ordinary_obs
        input_synth_ms = 0.0

    spec_recovery_ms = manifest["specRecoveryMs"] if use_spec_upfront or use_rule_fb else 0.0
    contract_text = manifest["contractText"] if use_spec_upfront else None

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
    last_public_tests_ok: bool | None = None

    with context.checkout(tar) as folder:
        original_files = _source_files(task, folder)

        # B2 pre-edit regression test generation on unmodified checkout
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

        allowed = list(v2.editable_paths(task))

        for attempt_idx in range(max_attempts):
            prompt = _build_edit_prompt(task, folder, feedback, contract_text, ordinary_obs)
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
            struct_ok = bool(v2.check_structure_v2(task, folder, original_files) and changed)

            if arm == "testgen-loop" and extra_test_rel:
                tests_ok, test_report = run_augmented_project_tests(
                    task, folder, extra_test_rel, extra_test_src, timeout=240
                )
                if tests_ok:
                    last_public_tests_ok = True
                else:
                    last_public_tests_ok = None
            else:
                tests_ok, test_report = v2.public_tests_v2(task, folder, timeout=240)
                last_public_tests_ok = tests_ok

            evidence: dict[str, Any] = {
                "structure": struct_ok,
                "tests": tests_ok,
                "projectReport": "" if tests_ok else test_report,
                "changedSource": changed,
            }
            if use_checker:
                evidence.update(v2.compare_answers_v2(task, folder, check_suite, structure_ok=struct_ok, timeout=60))
            check_s += time.perf_counter() - t_chk

            if attempt_idx == 0:
                eval_cmp_first = v2.compare_answers_v2(task, folder, eval_obs, structure_ok=struct_ok, timeout=60)
                first_eval = {
                    "structure": struct_ok,
                    "tests": tests_ok,
                    "evalAgrees": eval_cmp_first.get("answerCheck") == "agrees" and bool(eval_cmp_first.get("routed", True)),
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
                    "tests": tests_ok,
                    "answerCheck": evidence.get("answerCheck", "skipped"),
                    "mismatches": len(evidence.get("mismatches", [])),
                    "armAccepted": arm_accepted,
                }
            )
            if arm_accepted:
                break

            if use_rule_fb:
                last_behavioral_fb = format_rule_level_feedback(task, evidence, manifest["normalizedSpec"])
            else:
                last_behavioral_fb = format_raw_feedback(task, evidence)
            feedback = last_behavioral_fb

        # Final independent evaluation against O_eval (strictly isolated)
        final_files = _source_files(task, folder)
        final_changed = final_files != original_files
        final_struct = bool(v2.check_structure_v2(task, folder, original_files) and final_changed)
        if last_public_tests_ok is not None:
            final_tests = last_public_tests_ok
        else:
            final_tests, _ = v2.public_tests_v2(task, folder, timeout=240)
        final_eval_cmp = v2.compare_answers_v2(task, folder, eval_obs, structure_ok=final_struct, timeout=60)
        final_eval_agrees = (
            final_eval_cmp.get("answerCheck") == "agrees" and bool(final_eval_cmp.get("routed", True))
        )
        final_check_agrees = True
        if use_checker and attempts_log and attempts_log[-1].get("editReceived"):
            final_check_agrees = attempts_log[-1].get("answerCheck") == "agrees"

    true_pass = bool(final_struct and final_tests and final_eval_agrees)
    first_try_pass = bool(
        first_eval and first_eval["structure"] and first_eval["tests"] and first_eval["evalAgrees"]
    )
    silent_regression = bool(final_struct and final_tests and not final_eval_agrees)
    overfit_to_xf = bool(use_checker and final_struct and final_tests and final_check_agrees and not final_eval_agrees)

    return {
        "task": task["id"],
        "repo": task["repo"],
        "model": api_model,
        "displayModel": display_model,
        "arm": arm,
        "runIdx": run_idx,
        "temperature": temperature,
        "truePass": true_pass,
        "firstTryPass": first_try_pass,
        "silentRegression": silent_regression,
        "overfitToXf": overfit_to_xf,
        "final": {
            "structure": final_struct,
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
        "b2Stats": b2_meta if b2_meta else None,
        "attempts": attempts_log,
    }


def cmd_preflight(workers: int = 6, limit: int = 0) -> None:
    roster = v2.gap_tasks()
    if limit > 0:
        roster = roster[:limit]
    cache_dir = OUTPUT_DIR / "preflight-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool = UnifiedProviderPool()

    def _one(task: dict[str, Any]) -> dict[str, Any]:
        tar = v2.task_tar(task)
        sha = context.file_hash(tar)
        cf = cache_dir / f"{task['id']}.json"
        if cf.is_file():
            cached = json.loads(cf.read_text(encoding="utf-8"))
            if cached.get("archiveSHA256") == sha:
                assert_disjoint(
                    [r["input"] for r in cached["ordinaryObs"] + cached["rsExtraObs"] + cached["b3ExtraObs"]],
                    [r["input"] for r in cached["evalObs"]],
                    label=f"cached:{task['id']}",
                )
                return cached
        manifest = prepare_task_manifest(task, tar, llm_pool=pool, assist_model="qwen-3.8-flash-next")
        context.atomic_json(cf, manifest)
        st = manifest["synthStats"]
        print(
            f"[preflight] {task['id']}: rules={len(manifest['normalizedSpec']['rules'])}, "
            f"cov={st['rule_coverage_pct']}%, rs={len(manifest['rsExtraObs'])}(bnd={st['boundary']},cnf={st['conflict']},llm={st['model_assisted']}), "
            f"b3={len(manifest['b3ExtraObs'])}, eval={len(manifest['evalObs'])}",
            flush=True,
        )
        return manifest

    with ThreadPoolExecutor(max_workers=workers) as ex:
        cases = list(ex.map(_one, roster))
    context.atomic_json(OUTPUT_DIR / "preflight.json", {"cases": cases})
    print(f"Smoke v3 preflight ready: {len(cases)} tasks, 0 leakage verified.")


def cmd_run(workers: int = 18, limit: int = 0, arms_filter: list[str] | None = None, models: list[str] | None = None) -> None:
    preflight = json.loads((OUTPUT_DIR / "preflight.json").read_text(encoding="utf-8"))
    roster = {t["id"]: t for t in v2.gap_tasks()}
    cases = preflight["cases"][:limit] if limit > 0 else preflight["cases"]
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    pool = UnifiedProviderPool()
    trials_dir = OUTPUT_DIR / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[dict[str, Any], dict[str, Any], Path, str, str]] = []
    for case in cases:
        task = roster[case["id"]]
        tar = v2.task_tar(task)
        for m in active_models:
            for arm in active_arms:
                out_f = trials_dir / m / task["id"] / f"{arm}.json"
                if not out_f.is_file():
                    jobs.append((task, case, tar, m, arm))

    print(f"Scheduled {len(jobs)} smoke trials across {len(pool.slots)} llm-gateway accounts...", flush=True)

    def _run_job(job: tuple[dict[str, Any], dict[str, Any], Path, str, str]) -> tuple[str, str, str, bool]:
        task, case, tar, m, arm = job
        out_f = trials_dir / m / task["id"] / f"{arm}.json"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        res = run_single_trial(pool, m, task, arm, case, tar, run_idx=0, temperature=0.2)
        context.atomic_json(out_f, res)
        return m, task["id"], arm, res["truePass"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_job, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            m, tid, arm, ok = fut.result()
            done += 1
            if done % 20 == 0 or not ok:
                print(f"[{done}/{len(jobs)}] {m} {tid} {arm} -> pass={ok}", flush=True)

    cmd_summarize(limit=limit, arms_filter=list(active_arms), models=list(active_models))


def cmd_summarize(limit: int = 0, arms_filter: list[str] | None = None, models: list[str] | None = None) -> None:
    preflight = json.loads((OUTPUT_DIR / "preflight.json").read_text(encoding="utf-8"))
    cases = preflight["cases"][:limit] if limit > 0 else preflight["cases"]
    active_arms = tuple(arms_filter) if arms_filter else ARMS
    active_models = tuple(models) if models else ("deepseek-v4.1-flash", "qwen-3.8-flash-next")
    trials_dir = OUTPUT_DIR / "trials"

    summary: dict[str, Any] = {"models": {}}
    for m in active_models:
        disp = API_MODEL_TO_DISPLAY.get(m, m)
        m_stats: dict[str, Any] = {}
        for arm in active_arms:
            rows = []
            for c in cases:
                p = trials_dir / m / c["id"] / f"{arm}.json"
                if p.is_file():
                    rows.append(json.loads(p.read_text(encoding="utf-8")))
            n = len(rows)
            if n == 0:
                continue
            m_stats[arm] = {
                "n": n,
                "truePass": sum(1 for r in rows if r["truePass"]),
                "firstTryPass": sum(1 for r in rows if r["firstTryPass"]),
                "silentRegressions": sum(1 for r in rows if r["silentRegression"]),
                "overfitToXf": sum(1 for r in rows if r["overfitToXf"]),
                "invalidEdits": sum(r["invalidEdits"] for r in rows),
                "formatRepairs": sum(r["formatRepairs"] for r in rows),
                "meanAttempts": round(sum(r["attemptsUsed"] for r in rows) / n, 3),
                "meanTotalS": round(sum(r["timing"]["totalS"] for r in rows) / n, 2),
            }
        summary["models"][disp] = m_stats

    context.atomic_json(OUTPUT_DIR / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("preflight", "run", "summarize"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()
    if args.action == "preflight":
        cmd_preflight(workers=min(args.workers, 8), limit=args.limit)
    elif args.action == "run":
        cmd_run(workers=args.workers, limit=args.limit, arms_filter=args.arms, models=args.models)
    else:
        cmd_summarize(limit=args.limit, arms_filter=args.arms, models=args.models)


if __name__ == "__main__":
    main()
