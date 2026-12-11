"""Check historical extraction tasks through their original project callers."""

import ast
import contextlib
import hashlib
import importlib
import io
import json
import re
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
TASKS = Path(__file__).with_name("context_tasks.json")
FORMAL_TASKS = Path(__file__).with_name("formal_context_tasks.json")
DATA = ROOT / "research" / "formal-results" / "context-history"
RESULTS = ROOT / "metrics" / "repo-study"
RESULT = "__REFACTORSEAL_CONTEXT__"


def load_tasks(manifest=TASKS):
    return json.loads(manifest.read_text(encoding="utf-8"))


def text(file):
    return file.read_text(encoding="utf-8")


def change(file, before, after):
    content = text(file)
    if content.count(before) != 1:
        raise ValueError(f"Expected one unambiguous edit in {file.name}.")
    file.write_text(content.replace(before, after, 1), encoding="utf-8")


def definition(text_value, name):
    *owners, member = name.split(".")
    node = ast.parse(text_value)
    for owner in owners:
        node = next(item for item in node.body if isinstance(item, ast.ClassDef) and item.name == owner)
    return next(item for item in reversed(node.body) if isinstance(item, ast.FunctionDef) and item.name == member)


def replace_body(file, name, body):
    source = text(file)
    node = definition(source, name)
    doc = ast.get_docstring(node)
    first = node.body[1] if doc is not None else node.body[0]
    lines = source.splitlines(keepends=True)
    lines[first.lineno - 1:node.end_lineno] = [body + "\n"]
    file.write_text("".join(lines), encoding="utf-8")


def reference(task, checkout, history):
    source = checkout / task["source"]
    destination = checkout / task["destination"]
    if task.get("origin") == "historical":
        for name in dict.fromkeys([task["source"], task["destination"], *task.get("additionalEditable", [])]):
            target = checkout / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git(history, "show", task["history"] + ":" + name))
    elif task.get("origin") == "repository-derived":
        for item in task["referenceEdits"]:
            target = checkout / item["path"]
            if item["before"] is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(item["after"], encoding="utf-8")
            else:
                change(target, item["before"], item["after"])
    elif task["id"] == "click-infer-type":
        source.write_bytes(git(history, "show", task["history"] + ":" + task["source"]))
    elif task["id"] == "werkzeug-etags":
        destination.write_bytes(git(history, "show", task["history"] + ":" + task["destination"]))
        replace_body(source, task["entry"], "    return ds.ETags.from_header(value)")
    else:
        destination.write_text(
            "def select_platform(system):\n"
            "    match system:\n"
            "        case 'Darwin' | 'iOS' | 'Android' | 'Linux' | 'Emscripten':\n"
            "            return system\n"
            "        case _:\n"
            "            return 'generic'\n", encoding="utf-8")
        replace_body(source, task["entry"],
                     "    from ._platform_dispatch import select_platform\n\n"
                     "    handlers = {'Darwin': mac_platforms, 'iOS': ios_platforms,\n"
                     "                'Android': android_platforms, 'Linux': _linux_platforms,\n"
                     "                'Emscripten': _emscripten_platforms, 'generic': _generic_platforms}\n"
                     "    return handlers[select_platform(platform.system())]()")


def mutate(task, checkout):
    target = checkout / task["destination"]
    if "mutation" in task:
        for item in task["mutation"]:
            change(checkout / item["path"], item["before"], item["after"])
    elif task["id"] == "click-infer-type":
        change(target, "return tuple(map(type, item))",
               "return tuple(int if isinstance(part, int) else type(part) for part in item)")
    elif task["id"] == "werkzeug-etags":
        change(target, "[Ww]/", "W/")
    else:
        change(target, "    match system:", "    if system.islower():\n        system = system.capitalize()\n    match system:")


def git(history, *arguments):
    return subprocess.check_output(["git", "-C", str(history), *arguments], timeout=120)


def archive(task):
    RESULTS.mkdir(parents=True, exist_ok=True)
    repo = task["repo"].replace("/", "__")
    history = DATA / repo
    if not history.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", "--depth=1", "--quiet",
                        "https://github.com/" + task["repo"] + ".git", str(history)], check=True, timeout=240)
    revision = task["revision"]
    archives = RESULTS / "sources"
    archives.mkdir(exist_ok=True)
    output = archives / (task["id"] + "-" + revision + ".tar")
    pin = task["history"] + "^" if task.get("history") else revision
    available = subprocess.run(["git", "-C", str(history), "cat-file", "-e", pin],
                               capture_output=True, timeout=30)
    if available.returncode:
        git(history, "fetch", "--quiet", "--depth=2", "origin", task.get("history") or revision)
    if git(history, "rev-parse", pin).decode().strip() != revision:
        raise ValueError(f"The historical edit does not follow the pinned revision for {task['id']}.")
    if not output.exists():
        temporary = output.with_suffix(".tmp")
        with temporary.open("wb") as target:
            subprocess.run(["git", "-C", str(history), "archive", revision], stdout=target, check=True, timeout=120)
        temporary.replace(output)
    return history, output


def file_hash(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compat_pytest_config(folder):
    """Adapt old pytest config so current Pytest can still collect project tests."""
    setup = folder / "setup.cfg"
    if setup.is_file():
        text_value = text(setup)
        if re.search(r"(?m)^\[pytest\]", text_value) and not re.search(r"(?m)^\[tool:pytest\]", text_value):
            setup.write_text(re.sub(r"(?m)^\[pytest\]", "[tool:pytest]", text_value), encoding="utf-8")
    hook = "def pytest_collect_file(path, parent)"
    replacement = (
        "def pytest_collect_file(file_path, parent):\n"
        "    return None\n"
        "def _refactorseal_unused_collect_file(path, parent)"
    )
    for conftest in [folder / "conftest.py", *folder.glob("tests/**/conftest.py")]:
        if not conftest.is_file():
            continue
        source = text(conftest)
        if hook not in source:
            continue
        # Keep fixtures, but disable the pre-pytest-7 collect hook that cannot load.
        conftest.write_text(source.replace(hook, replacement, 1), encoding="utf-8")


@contextlib.contextmanager
def checkout(archive_file):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=RESULTS, ignore_cleanup_errors=True) as work:
        folder = Path(work).resolve()
        with tarfile.open(archive_file) as source:
            source.extractall(folder, filter="data")
        compat_pytest_config(folder)
        yield folder


def safe_environment(folder):
    variables = {name: value for name, value in os.environ.items()
                 if not any(part in name.upper() for part in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    paths = [str(folder / "src"), str(folder)]
    if (folder / "lib").is_dir():
        paths.insert(1, str(folder / "lib"))
    variables["PYTHONPATH"] = os.pathsep.join(paths)
    variables["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    variables["PYTHONDONTWRITEBYTECODE"] = "1"
    variables["PYTHONUTF8"] = "1"
    return variables


def public_tests(task, folder):
    try:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
             "-W", "ignore::pytest.PytestRemovedIn10Warning",
             "--basetemp", str(folder / ".refactorseal-pytest"), "--tb=short", *task["tests"]],
            cwd=folder, env=safe_environment(folder), encoding="utf-8", errors="replace",
            capture_output=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "The project test command exceeded 120 seconds."
    return run.returncode == 0, (run.stdout + run.stderr)[-2800:]


class ProbeUnavailable(Exception):
    pass


def observe(task, value):
    if isinstance(task, dict):
        if task.get("observeAdapter") == "study2":
            import study2_oracle
            return study2_oracle.observe_study2(task, value)
        if "jinjaTemplate" in task:
            from jinja2 import Environment

            return Environment().from_string(task["jinjaTemplate"]).render(**value["context"])
        member = importlib.import_module(task["pythonCall"]["module"])
        for part in task["pythonCall"]["member"].split("."):
            member = getattr(member, part)
        if "construct" in task["pythonCall"]:
            options = value.get("construct", {})
            member = member(*options.get("args", []), **options.get("kwargs", {}))
            member = getattr(member, task["pythonCall"]["construct"])
        outcome = member(*value["args"], **value.get("kwargs", {}))
        if task["pythonCall"].get("representation") == "string":
            outcome = str(outcome)
        try:
            return json.loads(json.dumps(outcome, sort_keys=True, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ProbeUnavailable("No stable observation is defined for the returned value.") from error
    if task == "werkzeug-etags":
        from werkzeug.http import parse_etags
        tags = parse_etags(value)
        strong = sorted(tags.as_set())
        return {"star": tags.star_tag, "strong": strong, "all": sorted(tags.as_set(include_weak=True))}
    if task == "click-infer-type":
        import click

        def describe(param_type):
            return [param_type.name, [describe(part) for part in getattr(param_type, "types", [])]]

        option = click.Option(["--value"], default=value)
        return describe(option.type)
    from packaging import tags

    names = ("mac_platforms", "ios_platforms", "android_platforms",
             "_linux_platforms", "_emscripten_platforms", "_generic_platforms")
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("packaging.tags.platform.system", return_value=value))
        for name in names:
            stack.enter_context(patch.object(tags, name, side_effect=lambda *a, n=name, **k: iter((n,))))
        return list(tags.platform_tags())


def probe_in_project(task, folder, inputs):
    source = (folder / task["source"]).resolve()
    destination = (folder / task["destination"]).resolve()
    observations = []
    qualified = task.get("autoRules", False)
    entry = (source, task["entry"])
    target = (destination, task["target"])
    for value in inputs:
        seen = set()
        executed_lines = set()
        original_return = None

        def trace(frame, event, _argument):
            nonlocal original_return
            name = frame.f_code.co_qualname if qualified else frame.f_code.co_name
            if name not in (task["entry"], task["target"]):
                return
            location = (Path(frame.f_code.co_filename).resolve(), name)
            if event == "call":
                seen.add(location)
            if event == "return" and location == entry:
                original_return = frame.f_lineno

        sys.setprofile(trace)

        entry_name = task["entry"]

        def trace_rule_lines(frame, event, _argument):
            if event == "line":
                executed_lines.add(frame.f_lineno)
                return trace_rule_lines
            if event == "call":
                if (frame.f_code.co_qualname == entry_name and
                        Path(frame.f_code.co_filename).resolve() == source):
                    return trace_rule_lines
                return None
            return trace_rule_lines

        if qualified:
            sys.settrace(trace_rule_lines)
        try:
            outcome = {"value": observe(task if qualified or "pythonCall" in task else task["id"], value)}
        except (ImportError, AttributeError, SyntaxError, ProbeUnavailable):
            raise
        except Exception as error:
            if type(error).__name__ == "ProbeUnavailable":
                raise
            outcome = {"exception": type(error).__name__, "message": str(error)}
        finally:
            if qualified:
                sys.settrace(None)
            sys.setprofile(None)
        observations.append({
            "input": value,
            "outcome": outcome,
            "caller": entry in seen,
            "destination": target in seen,
            "returnLine": original_return,
            "ruleLines": sorted(executed_lines),
        })
    return observations


def probe(task, folder, inputs):
    data = json.dumps({"task": task, "inputs": inputs})
    run = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--probe"], input=data, cwd=folder,
        env=safe_environment(folder), capture_output=True, encoding="utf-8", errors="replace", timeout=120,
    )
    lines = [line[len(RESULT):] for line in run.stdout.splitlines() if line.startswith(RESULT)]
    if run.returncode or len(lines) != 1:
        raise RuntimeError("Project caller did not execute. " + (run.stdout + run.stderr)[-600:])
    return json.loads(lines[0])


def check_structure(task, folder):
    try:
        origin = definition(text(folder / task["source"]), task["entry"])
        target_source = text(folder / task["destination"])
        if task.get("autoRules"):
            targets = [definition(target_source, task["target"])]
        else:
            targets = [node for node in ast.walk(ast.parse(target_source))
                       if isinstance(node, ast.FunctionDef) and node.name == task["target"]]
    except (FileNotFoundError, SyntaxError, StopIteration):
        return False
    if not targets:
        return False
    if "structure" in task:
        expected = task["structure"]
        before = expected.get("unchangedCallerAst")
        requires = expected.get("requiredTargetSyntax", [])
        target_syntax = {
            type(node).__name__ for candidate in targets for node in ast.walk(candidate)
        }
        conditions = {ast.unparse(node.test) for candidate in targets for node in candidate.body
                      if isinstance(node, ast.If)}
        forbidden = set(expected.get("forbiddenCallerSyntax", []))
        origin_syntax = {type(node).__name__ for node in ast.walk(origin)}
        return (before is None or ast.dump(origin, include_attributes=False) != before) and all(
            name in target_syntax for name in requires) and forbidden.isdisjoint(origin_syntax) and set(
            expected.get("requiredConditions", [])).issubset(conditions)
    if task["id"] == "click-infer-type":
        return not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id == "isinstance" and node.args
                       and isinstance(node.args[0], ast.Name) and node.args[0].id == "default"
                       for node in ast.walk(origin))
    return not any(isinstance(node, (ast.If, ast.Match, ast.For, ast.While)) for node in ast.walk(origin))


def grade(task, folder, expected, include_answers):
    structure = check_structure(task, folder)
    tests_ok, output = public_tests(task, folder)
    evidence = {"structure": structure, "tests": tests_ok, "projectReport": output if not tests_ok else ""}
    if not include_answers:
        return evidence
    return {**evidence, **compare_answers(task, folder, expected)}


def compare_answers(task, folder, expected):
    try:
        actual = probe(task, folder, [row["input"] for row in expected])
    except (RuntimeError, subprocess.TimeoutExpired):
        return {"answerCheck": "unavailable", "mismatches": [], "routed": None}
    mismatches = [{"input": original["input"], "expected": original["outcome"], "actual": edited["outcome"],
                   "returnLine": original["returnLine"], "ruleLines": original["ruleLines"]}
                  for original, edited in zip(expected, actual, strict=True)
                  if original["outcome"] != edited["outcome"]]
    return {"answerCheck": "changed" if mismatches else "agrees",
            "mismatches": mismatches, "routed": all(row["caller"] and row["destination"] for row in actual)}


def extract_rules(task, folder):
    if not task.get("autoRules"):
        return [{"line": None, "text": task["rule"]}]
    source = text(folder / task["source"])
    decision = definition(source, task["entry"])
    rules = []
    statements = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Raise)
    for node in ast.walk(decision):
        if isinstance(node, ast.If):
            condition = ast.unparse(node.test)
            for branch, test in ((node.body, condition), (node.orelse, f"not ({condition})")):
                rules.extend({"line": line.lineno, "text": f"Under {test}, {ast.unparse(line)}"}
                             for line in branch if isinstance(line, statements))
        elif isinstance(node, ast.Match):
            for case in node.cases:
                guard = " if " + ast.unparse(case.guard) if case.guard else ""
                rules.extend({"line": line.lineno, "text":
                              f"When {ast.unparse(node.subject)} matches {ast.unparse(case.pattern)}{guard}, {ast.unparse(line)}"}
                             for line in case.body if isinstance(line, statements))
        elif isinstance(node, ast.ExceptHandler) and node.type:
            rules.extend({"line": line.lineno, "text": f"When {ast.unparse(node.type)} is raised, {ast.unparse(line)}"}
                         for line in node.body if isinstance(line, (ast.Return, ast.Raise)))
        elif isinstance(node, ast.Try):
            rules.extend({"line": line.lineno, "text": "Try " + ast.unparse(line)}
                         for line in node.body if isinstance(line, statements))
    rules.extend({"line": line.lineno, "text": "After earlier conditions, " + ast.unparse(line)}
                 for line in decision.body if isinstance(line, (ast.Return, ast.Raise)))
    if len(rules) < 2 or len(rules) > 24 or any(len(rule["text"]) > 400 for rule in rules):
        raise ValueError(f"Could not recover a compact set of ordered decisions for {task['id']}.")
    return sorted(rules, key=lambda rule: rule["line"])


def preflight_task(task):
    history, tar = archive(task)
    inputs = task["ordinary"] + task["undisclosed"]
    with checkout(tar) as folder:
        passed, output = public_tests(task, folder)
        if not passed:
            raise RuntimeError(f"Original project tests failed for {task['id']}.\n{output}")
        original = probe(task, folder, inputs)
        if not all(row["caller"] for row in original):
            raise RuntimeError(f"An input missed the original caller for {task['id']}.")
        rules = extract_rules(task, folder)
        reference(task, folder, history)
        positive = grade(task, folder, original, True)
        if not all((positive["structure"], positive["tests"], positive["routed"], not positive["mismatches"])):
            raise RuntimeError(f"Reference edit did not pass for {task['id']}: {positive}")
        has_gap = task.get("stratum", "gap") == "gap"
        mutate(task, folder)
        negative = grade(task, folder, original, True)
        inputs_changed = [row["input"] for row in negative.get("mismatches", [])]
        if not all((negative["structure"], negative["tests"] == has_gap, negative["routed"],
                    task["witness"] in inputs_changed,
                    any(value in inputs_changed for value in task["undisclosed"]))):
            raise RuntimeError(f"The deliberate error did not confirm the assigned test coverage for {task['id']}: {negative}")
        if has_gap:
            covered = {rule["line"] for rule in rules}
            if task.get("autoRules") and not any(
                row["input"] == task["witness"] and row["returnLine"] in covered for row in original
            ):
                raise RuntimeError(f"The source-rule extractor must explain the witness for {task['id']}.")
    return {"id": task["id"], "inputs": len(inputs), "archiveSHA256": file_hash(tar),
            "reference": True, "unseenChange": has_gap, "rules": rules, "expected": original}


def atomic_json(file, data):
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(io.StringIO()):
        records = probe_in_project(request["task"], Path.cwd(), request["inputs"])
    print(RESULT + json.dumps(records))
