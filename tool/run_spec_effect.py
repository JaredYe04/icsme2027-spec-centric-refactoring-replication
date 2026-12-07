"""Compare giving specifications before edits and using them to guide revisions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import project_context as context
from run_project_context import NoRedirect, accepted, apply_edits, editable_paths, feedback_for
from run_project_context import prompt_for


ROSTER = Path(__file__).with_name("spec_effect_tasks.json")
OUTPUT = context.RESULTS / "spec-effect-v1"
ARMS = ("project-tests", "spec-before-edit", "full-lifecycle")
CONTRASTS = ((ARMS[2], ARMS[0]), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]))


def load_json(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def fingerprint():
    checksum = hashlib.sha256()
    for file in (ROSTER, Path(__file__), Path(context.__file__),
                 Path(__file__).with_name("run_project_context.py")):
        checksum.update(file.read_bytes())
    return checksum.hexdigest()


def environment():
    from importlib.metadata import distributions
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": sorted([d.metadata["Name"], d.version] for d in distributions())}


def tasks():
    design = load_json(ROSTER)
    result = design["tasks"]
    source_counts = Counter(task["origin"] for task in result)
    if (design["protocol"], design["maxRevisions"]) != ("project-spec-effect-v1", 3):
        raise ValueError("Wrong protocol or revision limit.")
    if (len(result) < 40 or source_counts["historical"] < 15
            or len({task["repo"] for task in result}) < 12):
        raise ValueError("The roster needs at least 40 tasks, 15 upstream changes and 12 projects.")
    ids = set()
    histories = set()
    for task in result:
        name = task["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in ids:
            raise ValueError("Invalid or duplicate task identifier.")
        ids.add(name)
        if task["origin"] == "historical":
            origin = (task["repo"], task["history"], task["entry"])
            if origin in histories:
                raise ValueError(f"Duplicate upstream task: {name}")
            histories.add(origin)
        inputs = {json.dumps(item, sort_keys=True) for item in task["ordinary"]}
        held = {json.dumps(item, sort_keys=True) for item in task["undisclosed"]}
        if not inputs or not held or inputs & held or not task.get("autoRules"):
            raise ValueError(f"Missing independent checks or original rules: {name}")
    return result


def preflight(workers):
    roster = tasks()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        checked = list(executor.map(context.preflight_task, roster))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    context.atomic_json(OUTPUT / "preflight.json", {"fingerprint": fingerprint(),
                        "environment": environment(), "cases": checked})
    print(f"{len(checked)} tasks passed offline qualification.")


def ready():
    roster = tasks()
    saved = load_json(OUTPUT / "preflight.json")
    if saved["fingerprint"] != fingerprint() or saved["environment"] != environment():
        raise ValueError("Re-run offline preflight after protocol or environment changes.")
    if [task["id"] for task in roster] != [row["id"] for row in saved["cases"]]:
        raise ValueError("Preflight does not cover the selected tasks.")
    prepared = []
    for task, row in zip(roster, saved["cases"], strict=True):
        archive = context.archive(task)[1]
        if context.file_hash(archive) != row["archiveSHA256"]:
            raise ValueError(f"The verified snapshot changed for {task['id']}.")
        prepared.append((task, row, archive))
    return prepared


class ServiceError(Exception):
    pass


class ModelPool:
    """Track both key-wide and per-key, per-model limits."""

    def __init__(self, config):
        endpoint = urllib.parse.urlsplit(config["endpoint"])
        if (endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
                or (endpoint.scheme != "https" and endpoint.hostname not in ("localhost", "127.0.0.1"))):
            raise ValueError("Use an HTTPS endpoint without credentials or a local test endpoint.")
        if config["wire"] not in ("anthropic", "openai-chat"):
            raise ValueError("Supported API formats are anthropic and openai-chat.")
        self.config = config
        self.condition = threading.Condition()
        self.routes = {}
        self.active = Counter()
        self.disabled = set()
        secrets = set()
        for account in config["keys"]:
            alias = account["id"]
            env_name = account["env"]
            if not re.fullmatch(r"REFACTORSEAL_KEY_[A-Z0-9_]+", env_name):
                raise ValueError("Secret environment names must begin with REFACTORSEAL_KEY_.")
            token = os.environ.get(env_name, "").strip()
            limits = account["perModel"]
            if not token or alias in self.routes or token in secrets:
                raise ValueError("Every key needs a distinct label and secret environment variable.")
            if (not limits or set(limits) - set(config["models"])
                    or any(type(n) is not int or n <= 0 for n in limits.values())
                    or type(account["total"]) is not int or account["total"] <= 0):
                raise ValueError(f"Invalid concurrency settings for {alias}.")
            self.routes[alias] = (token, account["total"], limits)
            secrets.add(token)
        if any(not any(model in limits for _, _, limits in self.routes.values())
               for model in config["models"]):
            raise ValueError("Each model needs at least one configured key.")

    def acquire(self, model):
        with self.condition:
            while True:
                available = [(alias, total, limits[model]) for alias, (_, total, limits)
                             in self.routes.items() if model in limits
                             and (alias, None) not in self.disabled
                             and (alias, model) not in self.disabled]
                if not available:
                    raise ServiceError(f"No available key for {model}; completed trials are preserved.")
                for alias, total, limit in available:
                    if self.active[alias] < total and self.active[alias, model] < limit:
                        self.active[alias] += 1
                        self.active[alias, model] += 1
                        return alias
                self.condition.wait()

    def request(self, alias, model, prompt):
        settings = self.config
        token = self.routes[alias][0]
        payload = {"model": settings["models"][model], "max_tokens": 6500,
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        if settings["wire"] == "anthropic":
            headers.update({"x-api-key": token, "anthropic-version": "2023-06-01"})
        request = urllib.request.Request(settings["endpoint"], headers=headers,
                                         data=json.dumps(payload).encode(), method="POST")
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=360) as response:
            result = json.load(response)
        if settings["wire"] == "anthropic":
            return "".join(block["text"] for block in result["content"] if block["type"] == "text")
        return result["choices"][0]["message"]["content"]

    def ask(self, model, prompt):
        while True:
            alias = self.acquire(model)
            disable = None
            try:
                for attempt in range(3):
                    try:
                        answer = self.request(alias, model, prompt)
                        if not isinstance(answer, str) or not answer:
                            raise ValueError("Empty model answer.")
                        return answer
                    except urllib.error.HTTPError as error:
                        if error.code in (401, 402):
                            disable = (alias, None)
                            break
                        if error.code not in (408, 429, 500, 502, 503, 504):
                            raise ServiceError(f"{alias} / {model}: HTTP {error.code}.") from None
                    except (OSError, ValueError, KeyError, IndexError, TypeError):
                        pass
                    if attempt < 2:
                        time.sleep(5 * (attempt + 1))
                if disable is None:
                    disable = (alias, model)
            finally:
                with self.condition:
                    if disable:
                        self.disabled.add(disable)
                    self.active[alias] -= 1
                    self.active[alias, model] -= 1
                    self.condition.notify_all()


def final_evidence(task, folder, project_checks, held):
    return {**project_checks, **context.compare_answers(task, folder, held)}


def source_files(task, folder):
    return {name: context.text(folder / name) for name in editable_paths(task)
            if (folder / name).is_file()}


def trial(client, model, task, arm, verified, archive):
    started = time.monotonic()
    ordinary = verified["expected"][:len(task["ordinary"])]
    held = verified["expected"][len(task["ordinary"]):]
    rules = verified["rules"]
    guidance = ()
    if arm != ARMS[0]:
        cases = [{"input": row["input"], "requiredOutcome": row["outcome"]} for row in ordinary]
        guidance = [rule["text"] for rule in rules]
        guidance.append("Required outcomes for concrete inputs: " + json.dumps(cases, ensure_ascii=False))
    first = None
    first_files = None
    attempts = []
    feedback = ""
    with context.checkout(archive) as folder:
        original = source_files(task, folder)
        for attempt in range(4):
            answer = client.ask(model, prompt_for(task, folder, feedback, guidance))
            try:
                apply_edits(task, folder, answer)
            except (ValueError, TypeError, KeyError) as error:
                feedback = f"The edit response was invalid. {error}"
                attempts.append({"editReceived": False})
                continue
            evidence = context.grade(task, folder, ordinary, arm == ARMS[2])
            current = source_files(task, folder)
            evidence["changedSource"] = current != original
            evidence["structure"] &= evidence["changedSource"]
            attempts.append({"editReceived": True, **evidence})
            if attempt == 0:
                first = final_evidence(task, folder, evidence, held)
                first_files = current
            if accepted(evidence):
                break
            feedback = feedback_for(task, evidence,
                                    "full-lifecycle" if arm == ARMS[2] else "project-tests", rules)
        final = context.grade(task, folder, held, True)
        final_files = source_files(task, folder)
        final["changedSource"] = final_files != original
        final["structure"] &= final["changedSource"]
        return {"task": task["id"], "model": model, "arm": arm, "first": first, "final": final,
                "completed": bool(accepted(final)), "attempts": attempts,
                "seconds": round(time.monotonic() - started, 3),
                "firstFiles": first_files, "finalFiles": final_files}


def execute(config, workers):
    prepared = ready()
    models = config["models"]
    if not models or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in models):
        raise ValueError("Model aliases must be nonempty and use letters, numbers, - or _.")
    output = OUTPUT / "trials"
    output.mkdir(exist_ok=True)
    lock = output / ".running"
    with lock.open("x"):
        pass
    try:
        identity = {field: config[field] for field in ("wire", "endpoint", "models")}
        identity["fingerprint"] = fingerprint()
        note = output / "study.json"
        if note.exists() and load_json(note) != identity:
            raise ValueError("Existing results use another frozen design or model deployment.")
        context.atomic_json(note, identity)
        pool = ModelPool(config)

        def run_task(model, number, task, verified, archive):
            for shift in range(len(ARMS)):
                arm = ARMS[(number + shift) % len(ARMS)]
                file = output / model / task["id"] / (arm + ".json")
                file.parent.mkdir(parents=True, exist_ok=True)
                if file.exists():
                    saved = load_json(file)
                    if (saved["task"], saved["model"], saved["arm"]) != (task["id"], model, arm):
                        raise ValueError("The saved trial does not match its task, model and group.")
                    continue
                try:
                    result = trial(pool, model, task, arm, verified, archive)
                except ServiceError as error:
                    blocked = file.with_suffix(".service.json")
                    context.atomic_json(blocked, {"model": model, "task": task["id"], "arm": arm,
                                                  "problem": str(error)})
                    raise
                context.atomic_json(file, result)
                print(model, task["id"], arm, result["completed"], flush=True)

        errors = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_task, model, number, *row)
                       for number, row in enumerate(prepared) for model in models]
            for future in futures:
                try:
                    future.result()
                except ServiceError as error:
                    errors.append(str(error))
        if errors:
            raise ServiceError("\n".join(dict.fromkeys(errors)))
    finally:
        lock.unlink()


def paired(rows, later, earlier, seed=1956):
    by_repo = {}
    gains = losses = 0
    for repo, outcomes in rows:
        difference = int(outcomes[later]) - int(outcomes[earlier])
        gains += difference == 1
        losses += difference == -1
        by_repo.setdefault(repo, []).append(difference)
    clusters = list(by_repo.values())
    sample = random.Random(seed)
    bounds = []
    if clusters:
        for _ in range(5000):
            draw = sample.choices(clusters, k=len(clusters))
            bounds.append(sum(map(sum, draw)) / sum(map(len, draw)))
    bounds.sort()
    n = gains + losses
    return {"tasks": len(rows), "projects": len(clusters), "gains": gains, "losses": losses,
            "net": (gains-losses)/len(rows) if rows else None,
            "exactPairedP": min(1, 2 * sum(math.comb(n, k) for k in range(min(gains, losses)+1)) / 2**n),
            "projectBootstrap95": [bounds[124], bounds[4874]] if bounds else None}


def summarize():
    root = OUTPUT / "trials"
    identity = load_json(root / "study.json")
    if identity["fingerprint"] != fingerprint():
        raise ValueError("The saved study belongs to another frozen design.")
    for model in identity["models"]:
        records = []
        for task in tasks():
            paths = {arm: root / model / task["id"] / (arm + ".json") for arm in ARMS}
            if all(path.exists() for path in paths.values()):
                records.append((task, {arm: load_json(path) for arm, path in paths.items()}))
        print(model, f"{len(records)}/{len(tasks())} complete three-group comparisons")
        for moment in ("first", "final"):
            strata = {"all": records, **{name: [(t, r) for t, r in records if t["origin"] == name]
                                         for name in ("historical", "repository-derived")},
                      "test-gap": [(t, r) for t, r in records if t["stratum"] == "gap"],
                      "test-catches": [(t, r) for t, r in records if t["stratum"] == "ordinary"]}
            for group, subset in strata.items():
                outcomes = [(task["repo"], {arm: bool(row[moment] and accepted(row[moment]))
                                            for arm, row in trials.items()})
                            for task, trials in subset]
                print(moment, group, "successes", json.dumps({
                    arm: sum(values[arm] for _, values in outcomes) for arm in ARMS
                }))
                for later, earlier in CONTRASTS:
                    print(moment, group, later, "vs", earlier,
                          json.dumps(paired(outcomes, later, earlier)))
            print(moment, "outcomes", json.dumps({
                arm: Counter(outcome(trials[arm][moment]) for _, trials in records)
                for arm in ARMS
            }))
        print("cost", json.dumps({
            arm: {"meanSeconds": sum(r[arm]["seconds"] for _, r in records) / len(records),
                  "meanRevisions": sum(len(r[arm]["attempts"])-1 for _, r in records) / len(records)}
            for arm in ARMS
        } if records else {}))


def outcome(evidence):
    if evidence is None:
        return "invalid-edit"
    status = "tests-pass/" if evidence["tests"] else "tests-fail/"
    return status + evidence["answerCheck"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "ready", "run", "summarize"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.action == "preflight":
        preflight(args.workers)
    elif args.action == "ready":
        print(f"{len(ready())} prepared tasks are ready. No model requests were made.")
    elif args.action == "run":
        if not args.config:
            parser.error("run requires --config")
        execute(load_json(args.config), args.workers)
    else:
        summarize()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ServiceError) as error:
        sys.exit(str(error))
