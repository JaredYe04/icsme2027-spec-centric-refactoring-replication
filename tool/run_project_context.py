"""Run the project-context comparison with provider-api keys from .env.keys, five workers per key."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

import project_context as context


ENDPOINT = "https://api.provider.example/v1/chat/completions"
MODELS = {"deepseek-v3.2": "DeepSeek", "qwen3.5-plus": "Qwen"}
ARMS = ("project-tests", "failing-inputs", "source-rules", "full-lifecycle")
FROZEN = context.RESULTS / "context-preflight.json"
FORMAL_FROZEN = context.RESULTS / "formal-preflight.json"
MAX_WORKERS = 5
FORMAL_QUOTAS = {("historical", "gap"): 40, ("historical", "ordinary"): 24,
                 ("repository-derived", "gap"): 24, ("repository-derived", "ordinary"): 8}


class ProviderUnavailable(Exception):
    pass


class KeyRetired(ProviderUnavailable):
    def __init__(self, name, code):
        self.name = name
        self.code = code
        super().__init__(f"provider-api key {name} retired after HTTP {code}.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, url):
        return None


KEYS_FILE = context.ROOT / ".env.keys"
RETRYABLE = (408, 500, 502, 503, 504)
RETIRE_CODES = (401, 402, 429)


def load_provider-api_keys():
    accounts = []
    if KEYS_FILE.is_file():
        for raw in KEYS_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if not value:
                continue
            if name.startswith("PROVIDER_API_KEY_"):
                accounts.append((name[len("PROVIDER_API_KEY_"):], value))
    env_key = os.environ.get("PROVIDER_API_RUN_KEY", "").strip()
    if env_key and not any(item[1] == env_key for item in accounts):
        accounts.append(("env", env_key))
    if not accounts:
        raise ValueError(
            "No provider-api keys found. Add PROVIDER_API_KEY_NAME=... lines to the repo-root .env.keys file."
        )
    return accounts


class provider-api:
    def __init__(self, key, name="key"):
        if not key:
            raise ValueError("A provider-api key is required.")
        self.key = key
        self.name = name
        self.stopped = threading.Event()
        self.retire_code = None

    def retire(self, code):
        self.retire_code = code
        if not self.stopped.is_set():
            self.stopped.set()
            print(
                f"provider-api key {self.name} retired after HTTP {code}; remaining keys continue.",
                flush=True,
            )

    def ask(self, model, prompt, max_tokens=6500):
        payload = {"model": model, "max_tokens": max_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        request = urllib.request.Request(
            ENDPOINT, method="POST", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                     "x-api-key": self.key, "Authorization": f"Bearer {self.key}"},
        )
        opener = urllib.request.build_opener(NoRedirect())
        for attempt in range(3):
            if self.stopped.is_set():
                raise KeyRetired(self.name, self.retire_code or 429)
            try:
                with opener.open(request, timeout=360) as stream:
                    response = json.load(stream)
                if response.get("type") == "error" or "content" not in response:
                    break
                return "".join(block["text"] for block in response["content"] if block.get("type") == "text")
            except urllib.error.HTTPError as error:
                if error.code in RETIRE_CODES or error.code not in RETRYABLE or attempt == 2:
                    self.retire(error.code)
                    raise KeyRetired(self.name, error.code) from None
            except (OSError, ValueError):
                if attempt == 2:
                    break
            if self.stopped.wait(5 * (attempt + 1)):
                raise KeyRetired(self.name, self.retire_code or 429)
        self.retire("unusable-response")
        raise KeyRetired(self.name, self.retire_code or "unusable-response")


class KeyPool:
    def __init__(self, accounts):
        if not accounts:
            raise ValueError("At least one provider-api key is required.")
        self.accounts = [provider-api(key, name=name) for name, key in accounts]
        self.slots = {account.name: threading.Semaphore(MAX_WORKERS) for account in self.accounts}

    def live(self):
        return [account for account in self.accounts if not account.stopped.is_set()]

    def acquire(self):
        while True:
            live = self.live()
            if not live:
                raise ProviderUnavailable(
                    "All provider-api keys were retired after HTTP 429 or 402. Completed trials were kept."
                )
            for account in live:
                if self.slots[account.name].acquire(timeout=0.05):
                    if account.stopped.is_set():
                        self.slots[account.name].release()
                        continue
                    return account
            time.sleep(0.05)

    def ask(self, model, prompt, max_tokens=6500):
        while True:
            account = self.acquire()
            try:
                return account.ask(model, prompt, max_tokens)
            except KeyRetired:
                if not self.live():
                    raise ProviderUnavailable(
                        "All provider-api keys were retired after HTTP 429 or 402. Completed trials were kept."
                    )
            finally:
                self.slots[account.name].release()

    def smoke(self):
        ready = []
        for account in list(self.accounts):
            failed = False
            for model in MODELS:
                try:
                    check = account.ask(model, "Reply with OK.", max_tokens=64)
                except KeyRetired as error:
                    print(f"{account.name}: unavailable ({error.code})", flush=True)
                    failed = True
                    break
                if not re.search(r"\bOK\b", check, re.IGNORECASE):
                    account.retire("unexpected-smoke")
                    print(f"{account.name}: unexpected smoke-test response from {model}", flush=True)
                    failed = True
                    break
                print(f"{account.name} {model}: responds on provider-api", flush=True)
            if not failed:
                ready.append(account)
        if not ready:
            raise ProviderUnavailable("No provider-api key passed the smoke test.")
        print(f"{len(ready)} key(s) ready, {MAX_WORKERS} lanes each.", flush=True)
        return ready


def digest(files):
    checksum = hashlib.sha256()
    for file in files:
        checksum.update(file.read_bytes())
    return checksum.hexdigest()


def fingerprint(manifest=context.TASKS):
    script = Path(__file__)
    return digest([manifest, script.with_name("project_context.py"), script])


def load_design(manifest):
    if not manifest.is_file():
        raise ValueError("The 96-task formal roster has not been prepared. No provider-api call was made.")
    design = context.load_tasks(manifest)
    tasks = design["tasks"]
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("A task identifier appears more than once.")
    if manifest == context.FORMAL_TASKS:
        if design.get("protocol") != "formal-project-context-four-way-v1":
            raise ValueError("The formal roster must use the agreed four-setting protocol.")
        if Counter((task["origin"], task["stratum"]) for task in tasks) != FORMAL_QUOTAS:
            raise ValueError("The formal roster must meet the agreed 64 historical / 32 new-task quotas.")
        if design.get("maxRevisions") != 3 or design.get("concurrency") != MAX_WORKERS:
            raise ValueError("All settings must have one initial submission and three possible revisions.")
        repos = Counter(task["repo"] for task in tasks)
        if len(repos) < 12 or max(repos.values()) > 8:
            raise ValueError("The formal roster needs at least 12 repositories and at most 8 tasks per repository.")
        if max(Counter((task["repo"], task["history"]) for task in tasks
                       if task["origin"] == "historical").values()) > 2:
            raise ValueError("At most two historical tasks may use the same upstream commit.")
        for task in tasks:
            if not task.get("autoRules"):
                raise ValueError(f"Task {task['id']} has no executable source-rule extractor.")
            if not task.get("structure") or not task.get("mutation"):
                raise ValueError(f"Task {task['id']} needs a structural requirement and a deliberate error to test coverage.")
            ordinary = {json.dumps(item, sort_keys=True) for item in task["ordinary"]}
            final = {json.dumps(item, sort_keys=True) for item in task["undisclosed"]}
            witness = json.dumps(task["witness"], sort_keys=True)
            if not ordinary or not final or ordinary & final or witness not in ordinary:
                raise ValueError(f"Task {task['id']} must keep its editing and final cases separate.")
    return design


def freeze(manifest=context.TASKS, frozen=FROZEN):
    design = load_design(manifest)
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(design["tasks"]))) as pool:
        verified = list(pool.map(context.preflight_task, design["tasks"]))
    context.atomic_json(frozen, {"fingerprint": fingerprint(manifest), "protocol": design["protocol"],
                                 "tasks": verified})
    for item in verified:
        coverage = "missed" if item["unseenChange"] else "caught"
        print(f"{item['id']}: {item['inputs']} inputs; reference passed; project tests {coverage} the deliberate change")
    print(f"Validated {len(verified)} tasks with no provider-api requests.")


def qualify_candidates(manifest):
    tasks = load_design(manifest)["tasks"]

    def check(task):
        try:
            context.preflight_task(task)
            return {"id": task["id"], "repo": task["repo"], "origin": task["origin"],
                    "stratum": task["stratum"], "eligible": True}
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            return {"id": task["id"], "repo": task["repo"], "origin": task["origin"],
                    "stratum": task["stratum"], "eligible": False, "reason": str(error)}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        records = list(pool.map(check, tasks))
    context.RESULTS.mkdir(parents=True, exist_ok=True)
    context.atomic_json(context.RESULTS / "qualification-report.json", {"results": records})
    for record in records:
        print(f"{record['id']}: {'eligible' if record['eligible'] else record['reason']}")
    print(f"{sum(record['eligible'] for record in records)}/{len(records)} candidates qualified offline.")


def prompt_for(task, folder, feedback, initial_rules=()):
    parts = [
        task["instruction"],
        "Edit only the listed source files. Keep all public behavior. "
        "Send one JSON object of this exact form: "
        '{"edits":[{"path":"one of the listed paths","before":"exact text copied from the file","after":"replacement"}]}. '
        'For a new file, use null for "before". Make small replacements. Return only the JSON object.',
    ]
    if initial_rules:
        parts.append("Behavior rules recovered from the original code:\n" + "\n".join(initial_rules))
    if feedback:
        parts.append("Previous attempt:\n" + feedback)
    for name in editable_paths(task):
        path = folder / name
        current = context.text(path) if path.exists() else "(new file)"
        parts.append(f"=== {name} ===\n{current}")
    return "\n\n".join(parts)


def editable_paths(task):
    return dict.fromkeys([task["source"], task["destination"], *task.get("additionalEditable", [])])


def apply_edits(task, folder, answer):
    allowed = editable_paths(task)
    changes = {}
    answer = answer.strip()
    if answer.startswith(chr(96) * 3):
        answer = "\n".join(answer.splitlines()[1:-1])
    operations = json.loads(answer)["edits"]
    if not isinstance(operations, list) or not 1 <= len(operations) <= 30:
        raise ValueError("Return a nonempty JSON list of at most 30 edits.")
    for operation in operations:
        name, before, after = (operation[field] for field in ("path", "before", "after"))
        if name not in allowed or not isinstance(after, str):
            raise ValueError("Use only the listed source files and string replacements.")
        file = (folder / name).resolve()
        if not file.is_relative_to(folder):
            raise ValueError("Edit path must remain inside the project.")
        old = changes.get(file, context.text(file) if file.exists() else None)
        if before is None and old is None:
            changes[file] = after
        elif isinstance(before, str) and before and old is not None and old.count(before) == 1:
            changes[file] = old.replace(before, after, 1)
        else:
            raise ValueError("Use an exact, unique text segment as the replacement anchor.")
    for file, value in changes.items():
        file.write_text(value, encoding="utf-8")


def accepted(evidence):
    return (evidence["tests"] and evidence["structure"]
            and evidence.get("answerCheck", "agrees") == "agrees"
            and evidence.get("routed", True))


def rules_for(task, mismatches):
    explanations = set()
    for item in mismatches:
        value = item["input"]
        if task["id"] == "werkzeug-etags":
            if item["expected"].get("value", {}).get("star"):
                explanations.add("A standalone wildcard selects the wildcard outcome.")
            elif value is None or value == "":
                explanations.add("An empty or missing ETag header returns an empty collection.")
            else:
                explanations.add(task["rule"])
        elif task["id"] == "click-infer-type":
            if isinstance(value, list) and value and isinstance(value[0], list):
                explanations.add(task["rule"])
            elif value is None or value == []:
                explanations.add("A missing or empty default falls through to Click's string type.")
            else:
                explanations.add("Infer the type of a scalar default, or the type of the first element of a nonempty sequence.")
        else:
            explanations.add(task["rule"])
    return sorted(explanations)


def feedback_for(task, evidence, arm, source_rules=()):
    descriptions = []
    if not evidence["structure"]:
        descriptions.append("The original caller and the required extracted decision must both be in place.")
    if not evidence["tests"]:
        descriptions.append("Project tests failed:\n" + evidence["projectReport"])
    if arm != ARMS[0]:
        if evidence.get("routed") is False:
            descriptions.append("The original public caller did not reach the extracted decision.")
        if evidence.get("answerCheck") == "unavailable":
            descriptions.append("The project caller could not execute.")
        if evidence.get("mismatches"):
            descriptions.extend(
                f"Input {json.dumps(item['input'])} should yield {json.dumps(item['expected'])}; "
                f"observed {json.dumps(item['actual'])}." for item in evidence["mismatches"]
            )
            if arm in ARMS[2:]:
                if task.get("autoRules"):
                    locations = {line for item in evidence["mismatches"] for line in item["ruleLines"]}
                    descriptions.extend(rule["text"] for rule in source_rules if rule["line"] in locations)
                else:
                    descriptions.extend(rules_for(task, evidence["mismatches"]))
    return "\n".join(descriptions)


def trial(client, model, task, arm, archive, expected, max_revisions, record_file,
          source_rules=(), study_hash=None):
    started = time.monotonic()
    request_seconds = 0.0
    ordinary = expected[:len(task["ordinary"])]
    first_final = None
    history = []
    feedback = ""
    with context.checkout(archive) as folder:
        for attempt in range(max_revisions + 1):
            initial_rules = [rule["text"] for rule in source_rules] if arm == ARMS[3] else ()
            prompt = prompt_for(task, folder, feedback, initial_rules)
            requested = time.monotonic()
            answer = client.ask(model, prompt)
            request_seconds += time.monotonic() - requested
            try:
                apply_edits(task, folder, answer)
            except (ValueError, TypeError, KeyError) as error:
                feedback = f"The edit response was invalid. {error}"
                history.append({"editReceived": False})
                continue
            evidence = context.grade(task, folder, ordinary, arm != ARMS[0])
            history.append({"editReceived": True, **evidence})
            if attempt == 0:
                first_final = {**evidence, **context.compare_answers(task, folder, expected)}
            if accepted(evidence):
                break
            feedback = feedback_for(task, evidence, arm, source_rules)
        final = context.grade(task, folder, expected, True)
        record = {
            "task": task["id"], "model": model, "label": MODELS[model], "arm": arm,
            "protocolFingerprint": study_hash or fingerprint(), "history": history, "final": final,
            "firstFinal": first_final,
            "completed": bool(accepted(final)),
            "elapsedSeconds": round(time.monotonic() - started, 3),
            "requestSeconds": round(request_seconds, 3),
            "finalFiles": {name: context.text(folder / name) for name in editable_paths(task)
                           if (folder / name).exists()},
        }
        context.atomic_json(record_file, record)
        print(f"{model} {task['id']} {arm} {'passes' if record['completed'] else 'incomplete'}", flush=True)


def read_frozen(manifest=context.TASKS, frozen=FROZEN):
    design = load_design(manifest)
    if design["concurrency"] != MAX_WORKERS:
        raise ValueError("The frozen comparison uses five concurrent lanes.")
    if not frozen.is_file():
        raise ValueError("Run the offline preflight before entering a key.")
    verified = json.loads(context.text(frozen))
    if verified["fingerprint"] != fingerprint(manifest):
        raise ValueError("The protocol changed; run the local preflight before starting.")
    if [entry["id"] for entry in verified["tasks"]] != [task["id"] for task in design["tasks"]]:
        raise ValueError("The preflight roster does not match the frozen design.")
    expected = {entry["id"]: entry for entry in verified["tasks"]}
    archives = {task["id"]: context.archive(task)[1] for task in design["tasks"]}
    for entry in verified["tasks"]:
        if context.file_hash(archives[entry["id"]]) != entry["archiveSHA256"]:
            raise ValueError("The verified project snapshot changed.")
    return design, expected, archives


def execute(pool, models, manifest=context.TASKS, frozen=FROZEN):
    design, expected, archives = read_frozen(manifest, frozen)
    directories = context.RESULTS / ("formal-v1" if manifest == context.FORMAL_TASKS else "context-v1")
    study_hash = fingerprint(manifest)
    directories.mkdir(exist_ok=True)
    workers = MAX_WORKERS * max(1, len(pool.live()))
    for model in models:
        jobs = []
        for number, task in enumerate(design["tasks"]):
            for shift in range(len(ARMS)):
                arm = ARMS[(number + shift) % len(ARMS)]
                file = directories / f"{model}-{task['id']}-{arm}.json"
                if file.exists():
                    cache = json.loads(context.text(file))
                    if (cache["protocolFingerprint"], cache["model"], cache["task"], cache["arm"]) != (
                            study_hash, model, task["id"], arm):
                        raise ValueError("A saved trial does not match the current protocol.")
                    continue
                jobs.append((task, arm, file))
        # One worker owns all four settings for a task, so the order rotates by task.
        def run_task(task_id):
            for task, arm, file in jobs:
                if task["id"] == task_id:
                    if not pool.live():
                        raise ProviderUnavailable(
                            "All provider-api keys were retired after HTTP 429 or 402. Completed trials were kept."
                        )
                    verified = expected[task_id]
                    trial(pool, model, task, arm, archives[task_id], verified["expected"],
                          design["maxRevisions"], file, verified["rules"], study_hash)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_task, group) for group in dict.fromkeys(task["id"] for task, _, _ in jobs)]
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException:
                    for pending in futures:
                        pending.cancel()
                    raise


CONTRASTS = ((ARMS[3], ARMS[1]), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[3], ARMS[2]))


def pair_summary(tasks, rows, added, before):
    gains, losses, by_repository = [], [], {}
    for task in tasks:
        task_id = task["id"]
        difference = int(rows[task_id, added]["completed"]) - int(rows[task_id, before]["completed"])
        if difference == 1:
            gains.append(task_id)
        elif difference == -1:
            losses.append(task_id)
        by_repository.setdefault(task["repo"], []).append(difference)
    groups = list(by_repository.values())
    uncertainty = None
    if len(groups) >= 2:
        rng = random.Random(2027)
        scores = []
        for _ in range(10_000):
            draw = rng.choices(groups, k=len(groups))
            scores.append(sum(sum(group) for group in draw) / sum(len(group) for group in draw))
        scores.sort()
        uncertainty = [scores[249], scores[9749]]
    return {"added": added, "comparison": before, "gained": gains, "lost": losses,
            "pairedNet": len(gains) - len(losses), "repositoryBootstrap95": uncertainty}


def repeated_summary(tasks, rows):
    paired = [task for task in tasks if all((task["id"], arm) in rows for arm in ARMS)]
    output = {"pairedTasks": len(paired), "scheduledTasks": len(tasks), "settings": {}}
    for arm in ARMS:
        trials = [rows[task["id"], arm] for task in paired]
        output["settings"][arm] = {
            "completed": sum(trial["completed"] for trial in trials),
            "initialCompleted": sum(bool(row["firstFinal"] and accepted(row["firstFinal"])) for row in trials),
            "completedAfterRevision": sum(row["completed"] and len(row["history"]) > 1 for row in trials),
            "changedAnswers": sum(row["final"]["answerCheck"] == "changed" for row in trials),
            "unavailableAnswers": sum(row["final"]["answerCheck"] == "unavailable" for row in trials),
            "editSubmissions": sum(len(row["history"]) for row in trials),
            "elapsedSeconds": round(sum(row.get("elapsedSeconds", 0) for row in trials), 3),
            "requestSeconds": round(sum(row.get("requestSeconds", 0) for row in trials), 3),
        }
    output["pairs"] = [pair_summary(paired, rows, added, before) for added, before in CONTRASTS]
    return output


def summarize(manifest=context.TASKS):
    design = load_design(manifest)
    folders = context.RESULTS / ("formal-v1" if manifest == context.FORMAL_TASKS else "context-v1")
    outcomes = {}
    for model in MODELS:
        rows = {}
        for task in design["tasks"]:
            for arm in ARMS:
                file = folders / f"{model}-{task['id']}-{arm}.json"
                if file.exists():
                    row = json.loads(context.text(file))
                    if row["protocolFingerprint"] != fingerprint(manifest):
                        raise ValueError("A saved trial uses a different protocol.")
                    rows[task["id"], arm] = row
        tasks = design["tasks"]
        outcomes[model] = {"all": repeated_summary(tasks, rows)}
        for field in ("stratum", "origin"):
            for value in sorted({task[field] for task in tasks if field in task}):
                outcomes[model][value] = repeated_summary([task for task in tasks if task.get(field) == value], rows)
    print(json.dumps(outcomes, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("qualify", "preflight", "start", "summarize", "check-key", "ready"))
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    if args.action == "qualify":
        if not args.candidates or args.formal:
            parser.error("qualify requires --candidates and runs offline")
        qualify_candidates(args.candidates)
        return
    if args.candidates:
        parser.error("--candidates is only used by the offline qualify command")
    manifest = context.FORMAL_TASKS if args.formal else context.TASKS
    frozen = FORMAL_FROZEN if args.formal else FROZEN
    if args.action == "preflight":
        freeze(manifest, frozen)
    elif args.action == "summarize":
        summarize(manifest)
    elif args.action == "ready":
        try:
            design, _, _ = read_frozen(manifest, frozen)
        except ValueError as error:
            parser.exit(3, str(error) + "\n")
        print(f"{len(design['tasks'])} verified project-context tasks are ready.")
    else:
        if not args.formal:
            parser.exit(3, "The development tasks may only be used offline.\n")
        try:
            read_frozen(manifest, frozen)
        except ValueError as error:
            parser.exit(3, str(error) + "\n")
        try:
            pool = KeyPool(load_provider-api_keys())
            print(f"Loaded {len(pool.accounts)} provider-api key(s) from .env.keys.", flush=True)
            if args.action == "check-key":
                pool.smoke()
            else:
                execute(pool, MODELS, manifest, frozen)
        except (ProviderUnavailable, ValueError) as error:
            parser.exit(3, str(error) + "\n")


if __name__ == "__main__":
    main()
