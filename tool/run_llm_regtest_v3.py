"""External SOTA baseline: LLM-generated pre-refactoring regression tests (Choi et al., 2024 style)
evaluated on the exact same 47 original Python repository tasks at T=0 with B=4 attempts.

Protocol:
1. Before refactoring, prompt the model (T=0) to write standalone pytest regression tests targeting
   boundary conditions and edge cases of the target function on the unmodified baseline repository.
2. Execute the generated pytest file on the unmodified baseline repository; keep only tests that
   pass on the original code (removing invalid/hallucinated tests via AST per-function filtering).
3. Run the identical refactoring loop (B=4, T=0): after each candidate edit, check structure,
   run native project tests, and run the baseline-validated LLM regression tests; return failures
   to the model for revision.
4. Score the final edit on the exact same disjoint held-out behavioral checks as spec-effect-v3.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import project_context as context
from run_project_context import accepted, prompt_for
import run_spec_effect as v1
import run_spec_effect_v2 as v2
import run_spec_effect_v3 as v3

OUTPUT = v3.OUTPUT
ARM_NAME = "llm-regtest"


def extract_python_code(text):
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", text)
    return (m.group(1) if m else text).strip()


def run_pytest_file(folder, test_file, timeout=25):
    env = context.python_env(folder) if hasattr(context, "python_env") else None
    cmd = [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "--no-header", "--tb=short", str(test_file)]
    try:
        proc = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=timeout, env=env)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out[:1500]
    except subprocess.TimeoutExpired:
        return False, "pytest timed out"
    except Exception as exc:
        return False, str(exc)


def filter_passing_tests(folder, code, test_path):
    """Write generated pytest code; if whole file fails on unmodified baseline, keep only individually passing test_* functions."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0, ""

    test_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if not test_funcs:
        return 0, ""

    try:
        test_path.write_text(code, encoding="utf-8")
    except OSError:
        return 0, ""
    ok, _ = run_pytest_file(folder, test_path, timeout=20)
    if ok:
        return len(test_funcs), code

    # Filter individually passing test_* functions using distinct temp filenames (Windows file-lock safe)
    lines = code.splitlines(keepends=True)
    header_nodes = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))]
    header = "".join("".join(lines[n.lineno - 1 : n.end_lineno]) + "\n" for n in header_nodes)
    kept = []
    for idx, fn in enumerate(test_funcs[:12]):
        fn_src = "".join(lines[fn.lineno - 1 : fn.end_lineno]) + "\n"
        candidate = header + "\n" + fn_src
        probe_path = folder / f"_llm_probe_{idx}.py"
        try:
            probe_path.write_text(candidate, encoding="utf-8")
            f_ok, _ = run_pytest_file(folder, probe_path, timeout=12)
            if f_ok:
                kept.append(fn_src)
        except OSError:
            pass
        finally:
            try:
                probe_path.unlink(missing_ok=True)
            except OSError:
                pass
    if not kept:
        try:
            test_path.unlink(missing_ok=True)
        except OSError:
            pass
        return 0, ""
    final_code = header + "\n" + "\n".join(kept)
    try:
        test_path.write_text(final_code, encoding="utf-8")
    except OSError:
        return 0, ""
    ok2, _ = run_pytest_file(folder, test_path, timeout=20)
    if not ok2:
        try:
            test_path.unlink(missing_ok=True)
        except OSError:
            pass
        return 0, ""
    return len(kept), final_code


def build_regtest_prompt(task, folder):
    src_path = folder / task["source"]
    src_text = src_path.read_text(encoding="utf-8", errors="ignore")[:9000]
    call_info = json.dumps(task.get("pythonCall", {}), ensure_ascii=False)
    return (
        f"You are writing pre-refactoring regression tests for function `{task['target']}` "
        f"(entry `{task['entry']}`) in `{task['source']}`.\n"
        f"Target import/call metadata: {call_info}\n\n"
        "Write a concise, self-contained pytest file containing 6-10 `test_*` functions that cover "
        "normal branches, boundary conditions, and fallback/default behavior of the original implementation.\n"
        "Output ONLY valid Python code inside a single ```python ... ``` block. Do not modify repository files.\n\n"
        f"Original file (`{task['source']}`):\n```python\n{src_text}\n```"
    )


def trial_llm_regtest(client, model, task, verified, tar):
    started = time.monotonic()
    clean_task = {**task, "instruction": v2.sanitize_instruction(task)}
    ordinary = verified["expected"][: len(task["ordinary"])]
    held = verified["expected"][len(task["ordinary"]) :]
    held_eval = held + verified.get("heldExtra", [])

    first = None
    first_files = None
    attempts = []
    feedback = ""
    last_behavioral = ""
    regtest_gen_sec = 0.0
    valid_regtests = 0

    with context.checkout(tar) as folder:
        original = v1.source_files(task, folder)
        # Stage 1: Generate and baseline-validate LLM regression tests (Choi et al., 2024)
        t_gen = time.monotonic()
        gen_resp = client.ask(model, build_regtest_prompt(task, folder))
        regtest_code = extract_python_code(gen_resp)
        regtest_path = folder / "_llm_regtest_suite.py"
        valid_regtests, valid_code = filter_passing_tests(folder, regtest_code, regtest_path)
        regtest_gen_sec = round(time.monotonic() - t_gen, 3)

        # Stage 2: Standard refactoring loop (B=4) gated by project tests + LLM regression tests
        for attempt in range(4):
            answer = client.ask(model, prompt_for(clean_task, folder, feedback, ()))
            try:
                v2.apply_edits_v2(task, folder, answer)
            except (ValueError, TypeError, KeyError) as error:
                feedback = (
                    f"The edit response could not be applied ({error}). "
                    'Return ONLY a valid JSON object {"edits": [{"path": "...", "before": "...", "after": "..."}]} '
                    "where each 'before' string matches a unique, exact substring of the current file."
                )
                if last_behavioral:
                    feedback += "\nRemaining issues to fix:\n" + last_behavioral
                attempts.append({"editReceived": False})
                continue

            evidence = v2.grade_v2(task, folder, ordinary, False, original, test_timeout=120)
            current = v1.source_files(task, folder)
            evidence["changedSource"] = current != original
            evidence["structure"] &= evidence["changedSource"]

            reg_ok, reg_report = (True, "")
            if valid_regtests > 0 and regtest_path.is_file():
                reg_ok, reg_report = run_pytest_file(folder, regtest_path, timeout=45)
            evidence["llmRegtestPass"] = reg_ok
            evidence["llmRegtestReport"] = reg_report

            attempts.append({"editReceived": True, **evidence})
            if attempt == 0:
                first = {**evidence, **v2.compare_answers_v2(task, folder, held_eval, structure_ok=evidence["structure"])}
                first_files = current

            if accepted(evidence) and reg_ok:
                break

            parts = []
            if not evidence["structure"]:
                parts.append("Structural requirement not satisfied (target helper/edit missing or not routed).")
            if not evidence["tests"]:
                parts.append("Project tests failed:\n" + (evidence.get("projectReport") or "")[:700])
            if not reg_ok:
                parts.append("Pre-refactoring regression tests failed:\n" + reg_report[:800])
            last_behavioral = "\n\n".join(parts)
            feedback = last_behavioral

        # Clean up temporary regression test file before final disjoint held-out grading
        if regtest_path.is_file():
            regtest_path.unlink(missing_ok=True)

        final = v2.grade_v2(task, folder, held_eval, True, original, test_timeout=120)
        final_files = v1.source_files(task, folder)
        final["changedSource"] = final_files != original
        final["structure"] &= final["changedSource"]

        return {
            "task": task["id"],
            "model": model,
            "arm": ARM_NAME,
            "temperature": 0,
            "validRegtests": valid_regtests,
            "regtestGenSeconds": regtest_gen_sec,
            "first": first,
            "final": final,
            "completed": bool(accepted(final)),
            "attempts": attempts,
            "seconds": round(time.monotonic() - started, 3),
            "firstFiles": first_files,
            "finalFiles": final_files,
        }


def main():
    prepared = v3.load_prepared()
    config = v3.load_env_config(v2.OUTPUT / "launch-config.json")
    client = v3.DeterministicPool(config)
    trials_dir = OUTPUT / "trials"

    jobs = []
    for model in ("deepseek", "qwen"):
        for task, verified, tar in prepared:
            out_path = trials_dir / model / task["id"] / f"{ARM_NAME}.json"
            if not out_path.is_file():
                jobs.append((model, task, verified, tar, out_path))

    print(f"Prepared {len(prepared)} tasks; running {len(jobs)} llm-regtest jobs at T=0...")

    def run_one(job):
        model, task, verified, tar, out_path = job
        res = trial_llm_regtest(client, model, task, verified, tar)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[DONE] {model:8s} {task['id']:45s} valid_tests={res['validRegtests']:2d} "
            f"pass={str(res['completed']):5s} att={len(res['attempts'])} sec={res['seconds']:.1f}",
            flush=True,
        )
        return res

    with ThreadPoolExecutor(max_workers=18) as ex:
        list(ex.map(run_one, jobs))

    # Summarize llm-regtest alongside the 4 existing arms
    summary = {"temperature": 0, "models": {}}
    for model in ("deepseek", "qwen"):
        first_c = final_c = test_c = silent_c = valid_suites = total_tests = 0
        tot_att = tot_sec = tot_gen = 0.0
        for task, _, _ in prepared:
            d = v1.load_json(trials_dir / model / task["id"] / f"{ARM_NAME}.json")
            fin = d.get("final") or {}
            if d.get("first") and accepted(d["first"]):
                first_c += 1
            if d["completed"]:
                final_c += 1
            if fin.get("tests"):
                test_c += 1
                if fin.get("answerCheck") == "changed":
                    silent_c += 1
            if d.get("validRegtests", 0) > 0:
                valid_suites += 1
                total_tests += d["validRegtests"]
            tot_att += len(d.get("attempts") or [])
            tot_sec += d.get("seconds", 0.0)
            tot_gen += d.get("regtestGenSeconds", 0.0)
        n = len(prepared)
        summary["models"][model] = {
            "first": first_c,
            "final": final_c,
            "testPassed": test_c,
            "silentRegressions": silent_c,
            "total": n,
            "validSuites": valid_suites,
            "meanValidTests": round(total_tests / n, 2),
            "meanAttempts": round(tot_att / n, 2),
            "meanSeconds": round(tot_sec / n, 1),
            "meanGenSeconds": round(tot_gen / n, 1),
        }
    out_summary = OUTPUT / "summary-llm-regtest.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== LLM-REGTEST (CHOI ET AL. 2024) SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
