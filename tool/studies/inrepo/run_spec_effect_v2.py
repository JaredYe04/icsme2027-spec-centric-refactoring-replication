"""Fixed-judge, nested-spec, equal-budget original-repository refactoring study (spec-effect-v2)."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

_INREPO_DIR = str(Path(__file__).resolve().parent)
if _INREPO_DIR not in sys.path:
    sys.path.insert(0, _INREPO_DIR)

import project_context as context
try:
    import run_patch_review as patch_review
except ImportError:
    patch_review = None  # Legacy v2-only runner excluded from replication package
try:
    from run_project_context import accepted, apply_edits, editable_paths, feedback_for, prompt_for
except ImportError:
    accepted = apply_edits = editable_paths = feedback_for = prompt_for = None  # Legacy v2-only helpers
try:
    import run_spec_effect as v1
except ImportError:
    class _LegacyV1Stub:
        ModelPool = object
        ServiceError = RuntimeError
    v1 = _LegacyV1Stub  # Legacy v1 runner excluded from replication package

ROSTER = Path(__file__).with_name("spec_effect_tasks.json")
OUTPUT = context.RESULTS / "spec-effect-v2"
ARMS = ("project-tests", "spec-before-edit", "full-lifecycle")
CONTRASTS = ((ARMS[2], ARMS[0]), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]))


def call_names(node):
    names = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Call):
            if isinstance(item.func, ast.Name):
                names.add(item.func.id)
            elif isinstance(item.func, ast.Attribute):
                names.add(item.func.attr)
    return names


def defined_functions(source):
    tree = ast.parse(source)
    funcs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
    return funcs


def decision_weight(node):
    return sum(
        isinstance(x, (ast.If, ast.IfExp, ast.Match, ast.For, ast.While, ast.Try))
        or (isinstance(x, ast.Dict) and len(x.keys) >= 2)
        for x in ast.walk(node)
    )


def check_structure_v2(task, folder_or_files, original_files=None):
    """Verify requested structural placement without rejecting valid equivalent syntax or caller guards."""
    def get_text(rel):
        if isinstance(folder_or_files, dict):
            if rel not in folder_or_files:
                raise FileNotFoundError(rel)
            return folder_or_files[rel]
        return context.text(folder_or_files / rel)

    try:
        origin = context.definition(get_text(task["source"]), task["entry"])
        target_source = get_text(task["destination"])
        target_tree = ast.parse(target_source)
    except (FileNotFoundError, SyntaxError, StopIteration):
        return False

    target_name = task["target"]
    target_short = target_name.split(".")[-1]
    exact_required = target_short in task["instruction"] or target_name in task["instruction"]
    funcs = defined_functions(target_source)

    target_node = None
    try:
        target_node = context.definition(target_source, target_name)
    except StopIteration:
        if not exact_required:
            orig_calls = call_names(origin)
            before_names = set()
            if original_files and task["destination"] in original_files:
                try:
                    before_names = set(defined_functions(original_files[task["destination"]]))
                except SyntaxError:
                    before_names = set()
            for fname, fnode in funcs.items():
                if fname in orig_calls and (fname not in before_names or task["source"] != task["destination"]):
                    target_node = fnode
                    break
        if target_node is None:
            assigned = {
                node.targets[0].id
                for node in ast.walk(target_tree)
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            }
            if target_short not in assigned:
                return False

    if target_name != task["entry"] or task["source"] != task["destination"]:
        used_names = call_names(origin) | {n.id for n in ast.walk(origin) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(origin) if isinstance(n, ast.Attribute)
        }
        helper_short = target_node.name if target_node is not None else target_short
        if helper_short not in used_names:
            return False
        if target_node is not None and decision_weight(target_node) == 0 and len(ast.unparse(target_node)) < 40:
            return False

    if task["id"] == "click-infer-type":
        if any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance" and node.args
            and isinstance(node.args[0], ast.Name) and node.args[0].id == "default"
            for node in ast.walk(origin)
        ):
            return False

    return True


def _run_with_tree_kill(cmd, *, cwd, env, timeout, input_text=None):
    """Run subprocess with full Windows process-tree termination on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = proc.communicate(input=input_text, timeout=timeout)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=10)
            except Exception:
                proc.kill()
        else:
            proc.kill()
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        raise


def public_tests_v2(task, folder, timeout=240):
    try:
        rc, stdout, stderr = _run_with_tree_kill(
            [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
             "-W", "ignore::pytest.PytestRemovedIn10Warning",
             "--basetemp", str(folder / ".refactorseal-pytest"), "--tb=short", *task["tests"]],
            cwd=folder, env=context.safe_environment(folder), timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"The project test command exceeded {timeout} seconds."
    return rc == 0, (stdout + stderr)[-2800:]


def probe_v2(task, folder, inputs, timeout=45):
    data = json.dumps({"task": task, "inputs": inputs})
    rc, stdout, stderr = _run_with_tree_kill(
        [sys.executable, str(Path(context.__file__).resolve()), "--probe"],
        cwd=folder, env=context.safe_environment(folder), timeout=timeout, input_text=data,
    )
    lines = [line[len(context.RESULT):] for line in stdout.splitlines() if line.startswith(context.RESULT)]
    if rc or len(lines) != 1:
        raise RuntimeError("Project caller did not execute. " + (stdout + stderr)[-600:])
    return json.loads(lines[0])


_GENERIC_RUNTIME_EXC_CLASSES = frozenset({"TypeError", "AttributeError"})


def _explicit_raise_types_in_folder(folder, rel_source: str | None) -> set[str]:
    """Extract explicit AST ``raise`` exception type names from ``folder / rel_source`` if present."""
    if not folder or not rel_source:
        return set()
    try:
        src_path = Path(folder) / rel_source
        if not src_path.is_file():
            return set()
        tree = ast.parse(src_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, TypeError, ValueError):
        return set()
    exc_types: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise) or node.exc is None:
            continue
        exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        if isinstance(exc, ast.Name):
            exc_types.add(exc.id)
        elif isinstance(exc, ast.Attribute):
            exc_types.add(exc.attr)
    return exc_types


def _outcomes_match_v2(
    expected_outcome,
    actual_outcome,
    *,
    explicit_exc_types=frozenset(),
    strict_exc_message=False,
) -> bool:
    """Compare outcomes while ignoring raw CPython wording changes on generic runtime errors."""
    if expected_outcome == actual_outcome:
        return True
    if strict_exc_message:
        return False
    if not (
        isinstance(expected_outcome, dict)
        and isinstance(actual_outcome, dict)
        and "exception" in expected_outcome
        and "exception" in actual_outcome
    ):
        return False
    exp_exc = str(expected_outcome.get("exception") or "")
    act_exc = str(actual_outcome.get("exception") or "")
    if not exp_exc or exp_exc != act_exc:
        return False
    return exp_exc in _GENERIC_RUNTIME_EXC_CLASSES and exp_exc not in explicit_exc_types


def compare_answers_v2(
    task,
    folder,
    expected,
    structure_ok=True,
    timeout=45,
    explicit_exc_types: set[str] | tuple[str, ...] | None = None,
    strict_exc_message: bool = False,
):
    """Check observed behavior and allow same-file class/nested helpers verified structurally."""
    try:
        actual = probe_v2(task, folder, [row["input"] for row in expected], timeout=timeout)
    except (RuntimeError, subprocess.TimeoutExpired):
        return {"answerCheck": "unavailable", "mismatches": [], "routed": None}
    resolved_explicit = (
        set(explicit_exc_types)
        if explicit_exc_types is not None
        else _explicit_raise_types_in_folder(folder, task.get("source"))
    )
    mismatches = [
        {
            "input": original["input"],
            "expected": original["outcome"],
            "actual": edited["outcome"],
            "returnLine": original.get("returnLine"),
            "ruleLines": original.get("ruleLines", []),
        }
        for original, edited in zip(expected, actual, strict=True)
        if not _outcomes_match_v2(
            original["outcome"],
            edited["outcome"],
            explicit_exc_types=resolved_explicit,
            strict_exc_message=strict_exc_message,
        )
    ]
    all_caller = all(row["caller"] for row, orig in zip(actual, expected, strict=True) if orig.get("caller", True))
    any_dest = any(row["destination"] for row in actual)
    same_file_verified = (
        structure_ok
        and (
            task["source"] == task["destination"]
            or task.get("category") in ("relocate_shared_module", "decompose_multistage")
        )
    )
    routed = all_caller and (any_dest or same_file_verified or task["entry"] == task["target"])
    return {
        "answerCheck": "changed" if mismatches else "agrees",
        "mismatches": mismatches,
        "routed": routed,
    }


def grade_v2(task, folder, expected, include_answers, original_files=None, test_timeout=180):
    structure = check_structure_v2(task, folder, original_files)
    tests_ok, output = public_tests_v2(task, folder, timeout=test_timeout)
    evidence = {"structure": structure, "tests": tests_ok, "projectReport": output if not tests_ok else ""}
    if not include_answers:
        return evidence
    return {**evidence, **compare_answers_v2(task, folder, expected, structure_ok=structure)}


def extract_nested_rules(task, folder):
    """Recover nested control-flow rules in source order via specification_for."""
    source = context.text(folder / task["source"])
    node = context.definition(source, task["entry"])
    raw = patch_review.specification_for(node)
    if not raw:
        return context.extract_rules(task, folder)
    rules = []
    for item in raw:
        cond = " and ".join(item["when"])
        prefix = cond[0].upper() + cond[1:] if cond.lower().startswith("when ") else f"When {cond}"
        rules.append({"line": item["line"], "text": f"{prefix}, {item['action']}"})
    return rules


def sanitize_instruction(task):
    """Keep architectural refactoring goal without leaking edge-case hints or forcing copy-paste."""
    instr = task["instruction"].strip()
    parts = re.split(r"(?<=[.!?])\s+", instr)
    kept = []
    for p in parts:
        if re.match(r"^(Preserve|Ensure)\b", p, re.I):
            continue
        p = re.sub(r",?\s+and\s+(?:preserve|ensure|keep)\s+.*$", ".", p, flags=re.I)
        p = re.sub(r",?\s+(?:preserving|ensuring|keeping)\s+.*$", ".", p, flags=re.I)
        p = re.sub(r",?\s+including\s+.*$", ".", p, flags=re.I)
        p = re.sub(r"\s+so\s+that\s+.*$", ".", p, flags=re.I)
        p = re.sub(r"\.\s*\.+$", ".", p).strip()
        if p and p != ".":
            kept.append(p)
    if not kept:
        kept = [re.sub(r",?\s+including\s+.*$", ".", parts[0], flags=re.I)]
    base = " ".join(kept).strip()
    if re.match(r"^(?:In\s+[\w.]+,\s+)?(?:Extract|Move)\b", base, re.I) and not re.search(
        r"\b(table|flatten|simplify|guard)\b", base, re.I
    ):
        base += (
            f" Simplify {task['entry']} by rewriting nested or chained conditional branches inside "
            f"{task['target']} into flat guard clauses or an explicit structured rule table."
        )
    if not re.search(r"\b(preserve|keep)\b", base, re.I):
        base += " Keep all existing public behavior."
    return base


def _ast_literals(source_text, entry_name):
    """Collect scalar constants and comparison thresholds from entry function AST."""
    strs, nums, bool_none = [], [], []
    try:
        tree = ast.parse(source_text)
        node = context.definition(source_text, entry_name)
    except (SyntaxError, StopIteration):
        tree = ast.parse(source_text)
        node = tree
    for scope in (node, tree):
        for item in ast.walk(scope):
            if isinstance(item, ast.Constant):
                v = item.value
                if isinstance(v, str) and len(v) <= 24 and v not in strs:
                    strs.append(v)
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    for delta in (0, -1, 1):
                        cand = v + delta if isinstance(v, int) else round(v + delta, 3)
                        if cand not in nums:
                            nums.append(cand)
                    if -v not in nums:
                        nums.append(-v)
                elif v is None or isinstance(v, bool):
                    if v not in bool_none:
                        bool_none.append(v)
            if len(strs) >= 18 and len(nums) >= 18:
                break
    return strs[:18], nums[:18], bool_none[:3]


def _mutate_scalar(val, strs, nums):
    """Yield type-preserving domain and AST-boundary perturbations around a leaf scalar."""
    out = []
    if isinstance(val, str):
        out.extend(["", " ", val.swapcase(), "\t" + val + "\t", " " + val + " "])
        if "\n" in val:
            out.extend([val.replace("\n", "\r\n"), val.rstrip("\n")])
        if " " in val:
            out.append(val.replace(" ", "\t"))
        if "." in val:
            out.append(val.replace(".", "\t."))
        for tok in strs:
            if tok and tok != val:
                out.append(tok)
                if len(val) <= 20:
                    out.append(val + tok)
                    out.append(tok + val)
        out.extend([val.upper(), val.lower()])
    elif isinstance(val, bool):
        out.append(not val)
    elif isinstance(val, int):
        for cand in [0, -1, 1, val - 1, val + 1, -val, *nums]:
            if cand != val and cand not in out:
                out.append(cand)
    elif isinstance(val, float):
        for cand in [0.0, -1.0, val - 1.0, val + 1.0, -val, *nums]:
            if float(cand) != val and float(cand) not in out:
                out.append(float(cand))
    elif val is None:
        for tok in strs[:4]:
            if tok:
                out.append(tok)
    return out


def _replace_at(obj, path, new_val):
    if not path:
        return new_val
    head, *tail = path
    if isinstance(obj, list):
        copy = list(obj)
        copy[head] = _replace_at(copy[head], tail, new_val)
        return copy
    if isinstance(obj, dict):
        copy = dict(obj)
        copy[head] = _replace_at(copy[head], tail, new_val)
        return copy
    return obj


def _leaf_paths(obj, prefix=()):
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _leaf_paths(item, (*prefix, idx))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaf_paths(v, (*prefix, k))
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        yield prefix, obj


def _probe_resilient(task, folder, items):
    """Probe candidates in batches; isolate single-input failures instead of dropping whole batch."""
    results = []
    for start in range(0, len(items), 12):
        chunk = items[start:start + 12]
        try:
            results.extend(probe_v2(task, folder, chunk, timeout=60))
        except (RuntimeError, subprocess.TimeoutExpired):
            if len(chunk) == 1:
                continue
            for item in chunk:
                try:
                    results.extend(probe_v2(task, folder, [item], timeout=30))
                except (RuntimeError, subprocess.TimeoutExpired):
                    continue
    return results


def synthesize_spec_checks(task, folder, ordinary_observations, max_keep=24):
    """Build branch-covering checks from unmodified AST & ordinary inputs, split into disjoint Oracle vs Held sets."""
    source_text = context.text(folder / task["source"])
    strs, nums, bool_none = _ast_literals(source_text, task["entry"])
    seen_json = {json.dumps(item, sort_keys=True) for item in task["ordinary"]}
    streams = []
    for base in task["ordinary"]:
        for path, leaf in _leaf_paths(base):
            muts = _mutate_scalar(leaf, strs, nums)
            if isinstance(leaf, str) and None in bool_none:
                muts.append(None)
            if muts:
                streams.append((base, path, iter(muts)))
    candidates = []
    while streams and len(candidates) < 72:
        next_streams = []
        for base, path, it in streams:
            repl = next(it, KeyError)
            if repl is KeyError:
                continue
            next_streams.append((base, path, it))
            try:
                cand = _replace_at(base, path, repl)
                key = json.dumps(cand, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError):
                continue
            if key not in seen_json:
                seen_json.add(key)
                candidates.append(cand)
                if len(candidates) >= 72:
                    break
        streams = next_streams
    if not candidates:
        return [], []
    probed = _probe_resilient(task, folder, candidates)
    covered_sigs = {
        (tuple(row["ruleLines"]), row["returnLine"], row["outcome"].get("exception"))
        for row in ordinary_observations
    }
    selected, fallback = [], []
    for row in probed:
        if not row.get("caller"):
            continue
        sig = (tuple(row["ruleLines"]), row["returnLine"], row["outcome"].get("exception"))
        if sig not in covered_sigs:
            covered_sigs.add(sig)
            selected.append(row)
        else:
            fallback.append(row)
        if len(selected) >= max_keep:
            break
    while len(selected) < max_keep and fallback:
        selected.append(fallback.pop(0))
    oracle_checks = selected[0::2][:12]
    held_keys = {json.dumps(item, sort_keys=True) for item in task["undisclosed"]}
    held_extra = [
        row for row in selected[1::2]
        if json.dumps(row["input"], sort_keys=True) not in held_keys
    ][:12]
    return oracle_checks, held_extra


def task_tar(task):
    tar = context.RESULTS / "sources" / (task["id"] + "-" + task["revision"] + ".tar")
    if tar.is_file():
        return tar
    return context.archive(task)[1]


def gap_tasks():
    return [t for t in v1.tasks() if t.get("stratum", "gap") == "gap"]


def fingerprint_v2():
    checksum = hashlib.sha256()
    for file in (ROSTER, Path(__file__), Path(context.__file__), Path(patch_review.__file__)):
        checksum.update(file.read_bytes())
    return checksum.hexdigest()


def preflight_v2(workers=4):
    roster = gap_tasks()
    cache_dir = OUTPUT / "preflight-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint_v2()

    def check_one(task):
        tar = task_tar(task)
        tar_sha = context.file_hash(tar)
        cached = cache_dir / f"{task['id']}.json"
        if cached.is_file():
            try:
                old_row = v1.load_json(cached)
                if old_row.get("fingerprint") == fp and old_row.get("archiveSHA256") == tar_sha:
                    row = old_row["case"]
                    print(f"[preflight-cached] {task['id']}: ord={len(task['ordinary'])}, held={len(task['undisclosed'])}+{len(row.get('heldExtra', []))}, specChecks={len(row['specChecks'])}, rules={len(row['rules'])}", flush=True)
                    return row
            except (ValueError, KeyError, OSError):
                pass
        inputs = task["ordinary"] + task["undisclosed"]
        with context.checkout(tar) as folder:
            passed, output = public_tests_v2(task, folder, timeout=240)
            if not passed:
                raise RuntimeError(f"Original tests failed for {task['id']}.\n{output}")
            original = probe_v2(task, folder, inputs, timeout=90)
            if not all(row["caller"] for row in original):
                raise RuntimeError(f"Input missed original caller for {task['id']}")
            rules = extract_nested_rules(task, folder)
            ord_count = len(task["ordinary"])
            spec_checks, held_extra = synthesize_spec_checks(task, folder, original[:ord_count])
            if spec_checks:
                spec_checks = probe_v2(task, folder, [r["input"] for r in spec_checks], timeout=90)
            if held_extra:
                held_extra = probe_v2(task, folder, [r["input"] for r in held_extra], timeout=90)
            orig_files = {name: context.text(folder / name) for name in editable_paths(task) if (folder / name).is_file()}
            if task.get("origin") == "historical":
                history = context.DATA / task["repo"].replace("/", "__")
                context.reference(task, folder, history)
            else:
                context.reference(task, folder, None)
            ref_struct = check_structure_v2(task, folder, orig_files)
            ref_tests, _ = public_tests_v2(task, folder, timeout=240)
            ref_ans = compare_answers_v2(task, folder, original, structure_ok=ref_struct, timeout=90)
            if not (ref_struct and ref_tests and ref_ans["routed"] and not ref_ans["mismatches"]):
                raise RuntimeError(f"Reference failed v2 preflight for {task['id']}: struct={ref_struct}, tests={ref_tests}, ans={ref_ans}")
            if spec_checks:
                sc_ans = compare_answers_v2(task, folder, spec_checks, structure_ok=ref_struct, timeout=90)
                bad = {json.dumps(m["input"], sort_keys=True) for m in sc_ans["mismatches"]}
                if bad:
                    spec_checks = [row for row in spec_checks if json.dumps(row["input"], sort_keys=True) not in bad]
            if held_extra:
                he_ans = compare_answers_v2(task, folder, held_extra, structure_ok=ref_struct, timeout=90)
                bad_h = {json.dumps(m["input"], sort_keys=True) for m in he_ans["mismatches"]}
                if bad_h:
                    held_extra = [row for row in held_extra if json.dumps(row["input"], sort_keys=True) not in bad_h]
        row = {
            "id": task["id"],
            "inputs": len(inputs),
            "archiveSHA256": tar_sha,
            "rules": rules,
            "expected": original,
            "specChecks": spec_checks,
            "heldExtra": held_extra,
        }
        context.atomic_json(cached, {"fingerprint": fp, "archiveSHA256": tar_sha, "case": row})
        print(f"[preflight] {task['id']}: ord={ord_count}, held={len(task['undisclosed'])}+{len(held_extra)}, specChecks={len(spec_checks)}, rules={len(rules)}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        cases = list(ex.map(check_one, roster))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    context.atomic_json(OUTPUT / "preflight.json", {
        "fingerprint": fp,
        "environment": v1.environment(),
        "cases": cases,
    })
    print(f"spec-effect-v2 preflight passed for all {len(cases)} gap tasks.")


def ready_v2():
    roster = gap_tasks()
    saved = v1.load_json(OUTPUT / "preflight.json")
    if saved["fingerprint"] != fingerprint_v2() or saved["environment"] != v1.environment():
        raise ValueError("Re-run preflight after protocol or environment changes.")
    if [t["id"] for t in roster] != [c["id"] for c in saved["cases"]]:
        raise ValueError("Preflight roster mismatch.")
    prepared = []
    for task, row in zip(roster, saved["cases"], strict=True):
        tar = task_tar(task)
        if context.file_hash(tar) != row["archiveSHA256"]:
            raise ValueError(f"Snapshot hash changed for {task['id']}")
        prepared.append((task, row, tar))
    return prepared


def feedback_v2(task, evidence, arm, source_rules):
    descriptions = []
    if not evidence["structure"]:
        descriptions.append(
            f"Ensure helper '{task['target']}' is defined in '{task['destination']}' and called by "
            f"'{task['entry']}' in '{task['source']}'."
        )
    if not evidence["tests"]:
        descriptions.append("Project tests failed:\n" + evidence["projectReport"])
    if arm == ARMS[2]:
        if evidence.get("routed") is False:
            descriptions.append(f"'{task['entry']}' in '{task['source']}' did not reach '{task['target']}' in '{task['destination']}'.")
        if evidence.get("answerCheck") == "unavailable":
            descriptions.append("The project caller could not execute or timed out (check for infinite loops or missing imports).")
        if evidence.get("mismatches"):
            descriptions.extend(
                f"Input {json.dumps(item['input'])} should yield {json.dumps(item['expected'])}; "
                f"observed {json.dumps(item['actual'])}."
                for item in evidence["mismatches"]
            )
            locations = {line for item in evidence["mismatches"] for line in item.get("ruleLines", [])}
            descriptions.extend(rule["text"] for rule in source_rules if rule["line"] in locations)
    return "\n".join(descriptions)


def _replace_tolerant(old, before, after):
    if old.count(before) == 1:
        return old.replace(before, after, 1)
    old_lines = old.splitlines(keepends=True)
    b_lines = before.splitlines()
    if not b_lines:
        raise ValueError("Use an exact, unique text segment as the replacement anchor.")
    b_norm = [ln.rstrip() for ln in b_lines]
    n = len(b_norm)
    matches = [
        idx for idx in range(len(old_lines) - n + 1)
        if [ln.rstrip("\r\n").rstrip() for ln in old_lines[idx:idx + n]] == b_norm
    ]
    if len(matches) != 1:
        b_strip = [ln.strip() for ln in b_lines]
        matches = [
            idx for idx in range(len(old_lines) - n + 1)
            if [ln.strip() for ln in old_lines[idx:idx + n]] == b_strip
        ]
    if len(matches) != 1:
        raise ValueError("Use an exact, unique text segment as the replacement anchor.")
    pos = matches[0]
    newline = "\r\n" if "\r\n" in old else "\n"
    rep = after if (after.endswith("\n") or not old_lines[pos + n - 1].endswith("\n")) else (after + newline)
    return "".join(old_lines[:pos]) + rep + "".join(old_lines[pos + n:])


def _extract_edits_json(answer):
    text_ans = answer.strip()
    if text_ans.startswith(chr(96) * 3):
        lines = text_ans.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith(chr(96) * 3):
            text_ans = "\n".join(lines[1:-1])
        else:
            text_ans = "\n".join(lines[1:])
    try:
        parsed = json.loads(text_ans)
        if isinstance(parsed, dict) and "edits" in parsed:
            return parsed["edits"]
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for idx, ch in enumerate(answer):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(answer, idx)
        except ValueError:
            continue
        if isinstance(obj, dict) and "edits" in obj:
            return obj["edits"]
    raise ValueError("Return a valid JSON object containing an 'edits' list.")


def apply_edits_v2(task, folder, answer):
    allowed = editable_paths(task)
    changes = {}
    operations = _extract_edits_json(answer)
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
        elif isinstance(before, str) and before and old is not None:
            changes[file] = _replace_tolerant(old, before, after)
        else:
            raise ValueError("Use an exact, unique text segment as the replacement anchor.")
    for file, value in changes.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(value, encoding="utf-8")


def trial_v2(client, model, task, arm, verified, tar):
    started = time.monotonic()
    clean_task = {**task, "instruction": sanitize_instruction(task)}
    ordinary = verified["expected"][:len(task["ordinary"])]
    held = verified["expected"][len(task["ordinary"]):]
    held_eval = held + verified.get("heldExtra", [])
    spec_checks = verified.get("specChecks", [])
    check_suite = (ordinary + spec_checks) if arm == ARMS[2] else ordinary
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
    last_behavioral = ""
    with context.checkout(tar) as folder:
        original = v1.source_files(task, folder)
        for attempt in range(4):
            answer = client.ask(model, prompt_for(clean_task, folder, feedback, guidance))
            try:
                apply_edits_v2(task, folder, answer)
            except (ValueError, TypeError, KeyError) as error:
                feedback = f"The edit response was invalid ({error})."
                if last_behavioral:
                    feedback += "\nRemaining issues to fix:\n" + last_behavioral
                attempts.append({"editReceived": False})
                continue
            evidence = grade_v2(task, folder, check_suite, arm == ARMS[2], original, test_timeout=120)
            current = v1.source_files(task, folder)
            evidence["changedSource"] = current != original
            evidence["structure"] &= evidence["changedSource"]
            attempts.append({"editReceived": True, **evidence})
            if attempt == 0:
                first = {**evidence, **compare_answers_v2(task, folder, held_eval, structure_ok=evidence["structure"])}
                first_files = current
            if accepted(evidence):
                break
            last_behavioral = feedback_v2(task, evidence, arm, rules)
            feedback = last_behavioral
        final = grade_v2(task, folder, held_eval, True, original, test_timeout=120)
        final_files = v1.source_files(task, folder)
        final["changedSource"] = final_files != original
        final["structure"] &= final["changedSource"]
        return {
            "task": task["id"], "model": model, "arm": arm,
            "first": first, "final": final, "completed": bool(accepted(final)),
            "attempts": attempts, "seconds": round(time.monotonic() - started, 3),
            "firstFiles": first_files, "finalFiles": final_files,
        }


class ResilientPool(v1.ModelPool):
    """Key pool that rotates on transient 429/5xx bursts instead of retiring keys prematurely."""

    def ask(self, model, prompt):
        import urllib.error

        transient_failures = 0
        while True:
            alias = self.acquire(model)
            disable = None
            try:
                for attempt in range(4):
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
                            raise v1.ServiceError(f"{alias} / {model}: HTTP {error.code}.") from None
                    except (OSError, ValueError, KeyError, IndexError, TypeError):
                        pass
                    time.sleep(min(30, 3 * (attempt + 1)) + random.random() * 2)
                transient_failures += 1
                if disable is None and transient_failures >= 12:
                    disable = (alias, model)
            finally:
                with self.condition:
                    if disable:
                        self.disabled.add(disable)
                    self.active[alias] -= 1
                    self.active[alias, model] -= 1
                    self.condition.notify_all()


def run_v2(config, workers, limit_tasks=0):
    prepared = ready_v2()
    if limit_tasks > 0:
        prepared = prepared[:limit_tasks]
    models = config["models"]
    output = OUTPUT / "trials"
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    with lock.open("x"):
        pass
    try:
        identity = {field: config[field] for field in ("wire", "endpoint", "models")}
        identity["fingerprint"] = fingerprint_v2()
        note = output / "study.json"
        if note.exists() and v1.load_json(note) != identity:
            raise ValueError("Existing v2 results use a different frozen design or model config.")
        context.atomic_json(note, identity)
        pool = ResilientPool(config)

        def run_task(model, number, task, verified, tar):
            for shift in range(len(ARMS)):
                arm = ARMS[(number + shift) % len(ARMS)]
                file = output / model / task["id"] / (arm + ".json")
                file.parent.mkdir(parents=True, exist_ok=True)
                if file.exists():
                    continue
                try:
                    result = trial_v2(pool, model, task, arm, verified, tar)
                except v1.ServiceError as error:
                    context.atomic_json(file.with_suffix(".service.json"), {"model": model, "task": task["id"], "arm": arm, "problem": str(error)})
                    raise
                context.atomic_json(file, result)
                print(model, task["id"], arm, result["completed"], flush=True)

        errors = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_task, m, i, *row) for i, row in enumerate(prepared) for m in models]
            for f in futures:
                try:
                    f.result()
                except v1.ServiceError as err:
                    errors.append(str(err))
        if errors:
            raise v1.ServiceError("\n".join(dict.fromkeys(errors)))
    finally:
        lock.unlink()


def summarize_v2():
    prepared = ready_v2()
    output = OUTPUT / "trials"
    identity = v1.load_json(output / "study.json")
    summary = {"models": {}}
    for model in identity["models"]:
        arms_data = {a: {"first": 0, "final": 0, "testPassed": 0, "silentRegressions": 0, "total": len(prepared)} for a in ARMS}
        rows = []
        for task, _, _ in prepared:
            outcomes_first, outcomes_final = {}, {}
            ok_all = True
            for arm in ARMS:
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
                outcomes_first[arm] = f_pass
                outcomes_final[arm] = l_pass
            if ok_all:
                rows.append((task["repo"], outcomes_first, outcomes_final))
        summary["models"][model] = {
            "arms": arms_data,
            "pairedCount": len(rows),
            "pairedFinal": {
                f"{a}__{b}": v1.paired([(r, fin) for r, _, fin in rows], a, b)
                for a, b in CONTRASTS
            },
        }
    context.atomic_json(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("preflight", "ready", "run", "summarize"))
    p.add_argument("--config", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit-tasks", type=int, default=0)
    args = p.parse_args()
    if args.action == "preflight":
        preflight_v2(workers=6)
    elif args.action == "ready":
        print("Ready:", len(ready_v2()), "gap tasks, fingerprint=", fingerprint_v2())
    elif args.action == "run":
        run_v2(v1.load_json(args.config), args.workers, limit_tasks=args.limit_tasks)
    elif args.action == "summarize":
        summarize_v2()


if __name__ == "__main__":
    main()
