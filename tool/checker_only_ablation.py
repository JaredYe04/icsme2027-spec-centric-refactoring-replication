"""Run the fair checker-only ablation arm on the frozen 47-task spec-effect-v2 benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import project_context as context
from run_project_context import accepted, prompt_for
import run_spec_effect as v1
import run_spec_effect_v2 as v2

ARM = "checker-only"
ALL_ARMS = ("project-tests", "spec-before-edit", "checker-only", "full-lifecycle")
ALL_CONTRASTS = (
    ("full-lifecycle", "project-tests"),
    ("full-lifecycle", "spec-before-edit"),
    ("full-lifecycle", "checker-only"),
    ("checker-only", "project-tests"),
    ("spec-before-edit", "project-tests"),
)


def feedback_checker_only(task, evidence):
    """Return structural, project-test, and counterexample I/O feedback without rule attribution."""
    descriptions = []
    if not evidence["structure"]:
        descriptions.append(
            f"Ensure helper '{task['target']}' is defined in '{task['destination']}' and called by "
            f"'{task['entry']}' in '{task['source']}'."
        )
    if not evidence["tests"]:
        descriptions.append("Project tests failed:\n" + evidence["projectReport"])
    if evidence.get("routed") is False:
        descriptions.append(
            f"'{task['entry']}' in '{task['source']}' did not reach '{task['target']}' in '{task['destination']}'."
        )
    if evidence.get("answerCheck") == "unavailable":
        descriptions.append(
            "The project caller could not execute or timed out (check for infinite loops or missing imports)."
        )
    if evidence.get("mismatches"):
        descriptions.extend(
            f"Input {json.dumps(item['input'])} should yield {json.dumps(item['expected'])}; "
            f"observed {json.dumps(item['actual'])}."
            for item in evidence["mismatches"]
        )
    return "\n".join(descriptions)


def trial_checker_only(client, model, task, verified, tar):
    started = time.monotonic()
    clean_task = {**task, "instruction": v2.sanitize_instruction(task)}
    ordinary = verified["expected"][: len(task["ordinary"])]
    held = verified["expected"][len(task["ordinary"]) :]
    held_eval = held + verified.get("heldExtra", [])
    spec_checks = verified.get("specChecks", [])
    check_suite = ordinary + spec_checks
    guidance = ()  # No upfront behavior specification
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
                feedback = f"The edit response was invalid ({error})."
                if last_behavioral:
                    feedback += "\nRemaining issues to fix:\n" + last_behavioral
                attempts.append({"editReceived": False})
                continue
            evidence = v2.grade_v2(task, folder, check_suite, True, original, test_timeout=120)
            current = v1.source_files(task, folder)
            evidence["changedSource"] = current != original
            evidence["structure"] &= evidence["changedSource"]
            attempts.append({"editReceived": True, **evidence})
            if attempt == 0:
                first = {**evidence, **v2.compare_answers_v2(task, folder, held_eval, structure_ok=evidence["structure"])}
                first_files = current
            if accepted(evidence):
                break
            last_behavioral = feedback_checker_only(task, evidence)
            feedback = last_behavioral
        final = v2.grade_v2(task, folder, held_eval, True, original, test_timeout=120)
        final_files = v1.source_files(task, folder)
        final["changedSource"] = final_files != original
        final["structure"] &= final["changedSource"]
        return {
            "task": task["id"],
            "model": model,
            "arm": ARM,
            "first": first,
            "final": final,
            "completed": bool(accepted(final)),
            "attempts": attempts,
            "seconds": round(time.monotonic() - started, 3),
            "firstFiles": first_files,
            "finalFiles": final_files,
        }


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


def summarize_4arms():
    prepared = load_prepared()
    output = v2.OUTPUT / "trials"
    identity = v1.load_json(output / "study.json")
    summary = {"models": {}}
    for model in identity["models"]:
        arms_data = {
            a: {"first": 0, "final": 0, "testPassed": 0, "silentRegressions": 0, "total": len(prepared), "meanAttempts": 0.0, "meanSeconds": 0.0}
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
        for arm in ALL_ARMS:
            n = len(prepared)
            arms_data[arm]["meanAttempts"] = round(arms_data[arm]["meanAttempts"] / n, 2)
            arms_data[arm]["meanSeconds"] = round(arms_data[arm]["meanSeconds"] / n, 1)
        summary["models"][model] = {
            "arms": arms_data,
            "pairedCount": len(rows),
            "pairedFinal": {
                f"{a}__{b}": v1.paired([(r, fin) for r, _, fin in rows], a, b)
                for a, b in ALL_CONTRASTS
            },
        }
    context.atomic_json(v2.OUTPUT / "summary-4arms.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=v2.OUTPUT / "launch-config.json")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        summarize_4arms()
        return
    env_keys = context.ROOT / ".env.keys"
    key_entries = []
    if env_keys.is_file():
        for raw in env_keys.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                os.environ.setdefault(k, v)
                if k.startswith("PROVIDER_API_KEY_") and v:
                    rk = "REFACTORSEAL_KEY_" + k[len("PROVIDER_API_KEY_"):]
                    os.environ[rk] = v
                    key_entries.append({"id": rk, "env": rk, "total": 6, "perModel": {"deepseek": 3, "qwen": 3}})
    config = v1.load_json(args.config)
    if key_entries:
        config["keys"] = key_entries
    prepared = load_prepared()
    output = v2.OUTPUT / "trials"
    pool = v2.ResilientPool(config)

    def run_one(model, task, verified, tar):
        file = output / model / task["id"] / f"{ARM}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            return
        result = trial_checker_only(pool, model, task, verified, tar)
        context.atomic_json(file, result)
        print(f"[checker-only] {model} {task['id']} completed={result['completed']} atts={len(result['attempts'])}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one, m, *row) for row in prepared for m in config["models"]]
        for f in futures:
            f.result()
    summarize_4arms()


if __name__ == "__main__":
    main()
