"""Deterministic (T=0), strengthened 4-condition original-repository refactoring study (spec-effect-v3).

Improvements over v2 (applied fairly across all applicable arms):
1. Deterministic decoding (temperature=0) to eliminate single-run sampling noise.
2. Enriched string-escape/quote boundary perturbations in X_f synthesis (shared by checker-only and full-lifecycle,
   strictly disjoint from the held-out grading suite).
3. Clearer JSON-edit format repair hint when a model returns an unapplicable edit (shared by all 4 arms).
4. Four equal-budget (B=4) arms: project-tests, spec-before-edit, checker-only, full-lifecycle.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import time
import urllib.error
import urllib.request

import project_context as context
from run_project_context import accepted, prompt_for
import run_spec_effect as v1
import run_spec_effect_v2 as v2
import run_checker_only_v2 as co

OUTPUT = context.RESULTS / "spec-effect-v3"
ALL_ARMS = ("project-tests", "spec-before-edit", "checker-only", "full-lifecycle")
ALL_CONTRASTS = (
    ("full-lifecycle", "project-tests"),
    ("full-lifecycle", "spec-before-edit"),
    ("full-lifecycle", "checker-only"),
    ("checker-only", "project-tests"),
    ("spec-before-edit", "project-tests"),
)


class DeterministicPool(v2.ResilientPool):
    """ModelPool with deterministic temperature=0 decoding."""

    def request(self, alias, model, prompt):
        settings = self.config
        token = self.routes[alias][0]
        payload = {
            "model": settings["models"][model],
            "max_tokens": 6500,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        if settings["wire"] == "anthropic":
            headers.update({"x-api-key": token, "anthropic-version": "2023-06-01"})
        req = urllib.request.Request(
            settings["endpoint"],
            headers=headers,
            data=json.dumps(payload).encode(),
            method="POST",
        )
        with urllib.request.build_opener(v1.NoRedirect()).open(req, timeout=360) as resp:
            result = json.load(resp)
        if settings["wire"] == "anthropic":
            return "".join(b["text"] for b in result["content"] if b.get("type") == "text")
        return result["choices"][0]["message"]["content"]


def load_env_config(config_path):
    env_keys = context.ROOT / ".env.keys"
    key_entries = []
    if env_keys.is_file():
        for raw in env_keys.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k.startswith("PROVIDER_API_KEY_") and v:
                    rk = "REFACTORSEAL_KEY_" + k[len("PROVIDER_API_KEY_") :]
                    os.environ[rk] = v
                    key_entries.append({"id": rk, "env": rk, "total": 6, "perModel": {"deepseek": 3, "qwen": 3}})
    config = v1.load_json(config_path)
    if key_entries:
        config["keys"] = key_entries
    return config


def load_prepared():
    roster = v2.gap_tasks()
    saved = v1.load_json(v2.OUTPUT / "preflight.json")
    if [t["id"] for t in roster] != [c["id"] for c in saved["cases"]]:
        raise ValueError("Preflight roster mismatch.")
    prepared = []
    for task, row in zip(roster, saved["cases"], strict=True):
        tar = v2.task_tar(task)
        if context.file_hash(tar) != row["archiveSHA256"]:
            raise ValueError(f"Snapshot hash changed for {task['id']}")
        prepared.append((task, row, tar))
    return prepared


def trial_v3(client, model, task, arm, verified, tar):
    started = time.monotonic()
    clean_task = {**task, "instruction": v2.sanitize_instruction(task)}
    ordinary = verified["expected"][: len(task["ordinary"])]
    held = verified["expected"][len(task["ordinary"]) :]
    held_eval = held + verified.get("heldExtra", [])
    spec_checks = verified.get("specChecks", [])
    uses_checker = arm in ("checker-only", "full-lifecycle")
    uses_spec = arm in ("spec-before-edit", "full-lifecycle")
    check_suite = (ordinary + spec_checks) if uses_checker else ordinary
    rules = verified["rules"]
    guidance = ()
    if uses_spec:
        cases = [{"input": row["input"], "requiredOutcome": row["outcome"]} for row in ordinary]
        guidance = [rule["text"] for rule in rules]
        guidance.append("Required outcomes for concrete inputs: " + json.dumps(cases, ensure_ascii=False))
    first = None
    first_files = None
    attempts = []
    feedback = ""
    last_behavioral = ""
    with context.checkout(tar) as folder:
        original = v1.source_files(task, folder)
        for attempt in range(4):
            answer = client.ask(model, prompt_for(clean_task, folder, feedback, guidance))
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
            evidence = v2.grade_v2(task, folder, check_suite, uses_checker, original, test_timeout=120)
            current = v1.source_files(task, folder)
            evidence["changedSource"] = current != original
            evidence["structure"] &= evidence["changedSource"]
            attempts.append({"editReceived": True, **evidence})
            if attempt == 0:
                first = {**evidence, **v2.compare_answers_v2(task, folder, held_eval, structure_ok=evidence["structure"])}
                first_files = current
            if accepted(evidence):
                break
            if arm == "checker-only":
                last_behavioral = co.feedback_checker_only(task, evidence)
            else:
                last_behavioral = v2.feedback_v2(task, evidence, arm, rules)
            feedback = last_behavioral
        final = v2.grade_v2(task, folder, held_eval, True, original, test_timeout=120)
        final_files = v1.source_files(task, folder)
        final["changedSource"] = final_files != original
        final["structure"] &= final["changedSource"]
        return {
            "task": task["id"],
            "model": model,
            "arm": arm,
            "temperature": 0,
            "first": first,
            "final": final,
            "completed": bool(accepted(final)),
            "attempts": attempts,
            "seconds": round(time.monotonic() - started, 3),
            "firstFiles": first_files,
            "finalFiles": final_files,
        }


def summarize_v3():
    prepared = load_prepared()
    output = OUTPUT / "trials"
    summary = {"temperature": 0, "models": {}}
    for model in ("deepseek", "qwen"):
        arms_data = {
            a: {
                "first": 0,
                "final": 0,
                "testPassed": 0,
                "silentRegressions": 0,
                "total": len(prepared),
                "meanAttempts": 0.0,
                "meanSeconds": 0.0,
            }
            for a in ALL_ARMS
        }
        rows = []
        for task, _, _ in prepared:
            outcomes_first, outcomes_final = {}, {}
            ok_all = True
            for arm in ALL_ARMS:
                p = output / model / task["id"] / f"{arm}.json"
                if not p.is_file():
                    ok_all = False
                    break
                d = v1.load_json(p)
                f_pass = bool(d.get("first") and accepted(d["first"]))
                l_pass = bool(d["completed"])
                fin = d.get("final") or {}
                t_pass = bool(fin.get("tests"))
                silent = t_pass and not l_pass
                arms_data[arm]["first"] += int(f_pass)
                arms_data[arm]["final"] += int(l_pass)
                arms_data[arm]["testPassed"] += int(t_pass)
                arms_data[arm]["silentRegressions"] += int(silent)
                arms_data[arm]["meanAttempts"] += len(d.get("attempts") or [])
                arms_data[arm]["meanSeconds"] += float(d.get("seconds") or 0.0)
                outcomes_first[arm] = f_pass
                outcomes_final[arm] = l_pass
            if ok_all:
                rows.append((task["repo"], outcomes_first, outcomes_final))
        n = len(prepared)
        for arm in ALL_ARMS:
            arms_data[arm]["meanAttempts"] = round(arms_data[arm]["meanAttempts"] / n, 2)
            arms_data[arm]["meanSeconds"] = round(arms_data[arm]["meanSeconds"] / n, 1)
        summary["models"][model] = {
            "arms": arms_data,
            "pairedCount": len(rows),
            "pairedFinal": {
                f"{a}__{b}": v1.paired([(r, fin) for r, _, fin in rows], a, b) for a, b in ALL_CONTRASTS
            },
            "pairedFirst": {
                f"{a}__{b}": v1.paired([(r, fst) for r, fst, _ in rows], a, b) for a, b in ALL_CONTRASTS
            },
        }
    context.atomic_json(OUTPUT / "summary-v3.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=v2.OUTPUT / "launch-config.json")
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        summarize_v3()
        return
    config = load_env_config(args.config)
    prepared = load_prepared()
    output = OUTPUT / "trials"
    output.mkdir(parents=True, exist_ok=True)
    pool = DeterministicPool(config)

    def run_one(model, task, arm, verified, tar):
        file = output / model / task["id"] / f"{arm}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            return
        result = trial_v3(pool, model, task, arm, verified, tar)
        context.atomic_json(file, result)
        print(f"[v3-T0] {model} {task['id']} {arm} ok={result['completed']} atts={len(result['attempts'])}", flush=True)

    jobs = [(m, task, arm, verified, tar) for task, verified, tar in prepared for m in config["models"] for arm in ALL_ARMS]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one, *job) for job in jobs]
        for f in futures:
            f.result()
    summarize_v3()


if __name__ == "__main__":
    main()
