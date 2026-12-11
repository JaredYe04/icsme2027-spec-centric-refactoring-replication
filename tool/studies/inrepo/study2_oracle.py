"""Study 2 structural oracle, AST complexity metrics, and independent 3-layer eval builder.

Provides:
- ``compute_ast_metrics``: cyclomatic complexity, explicit branch count, conditional
  branch count, max control-flow nesting depth, decision nodes, and statement count.
- ``check_structure_study2``: deterministic structural verifier ``M_t(e) -> (ok, reason)``
  for ``flatten_nested_conditionals``, ``consolidate_dispatch``,
  ``extract_decompose_helper``, and backwards-compatible legacy tasks.
- ``observe_study2``: clean modular call/observation adapter used by
  ``project_context.observe`` for Study 2 OSS and RefactorBench targets.
- ``build_independent_eval_oracle``: 3-layer zero-leakage ``O_eval`` constructor
  (Hypothesis high-budget + independent AST-branch/precedence/exception-edge probe +
  historical/reference cases), strictly independent of ``spec_input_synthesizer.py``.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib
import inspect
import json
import math
import random
import re
import types
from pathlib import Path
import sys
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hypothesis import Phase, Verbosity, given, seed as hypothesis_seed, settings, strategies as st

try:
    from tool.studies.inrepo import project_context as context
except ImportError:
    import project_context as context  # type: ignore[no-redef]

try:
    from tool.method.spec_input_synthesizer import canonical_key
except ImportError:
    from spec_input_synthesizer import canonical_key  # type: ignore[no-redef]

try:
    from tool.method.spec_normalizer import (
        extract_callable_signature,
        locate_entry_node,
    )
except ImportError:
    from spec_normalizer import (  # type: ignore[no-redef]
        extract_callable_signature,
        locate_entry_node,
    )

STUDY2_CATEGORIES: tuple[str, ...] = (
    "flatten_nested_conditionals",
    "consolidate_dispatch",
    "extract_decision_helper",
    "extract_decompose_helper",
    "relocate_shared_module",
    "decompose_multistage",
    "declarative_rule_table",
    "normalize_guard_algebra",
)

STUDY2_V3_CATEGORIES: tuple[str, ...] = (
    "consolidate_dispatch",
    "relocate_shared_module",
    "decompose_multistage",
)

STUDY2_V4_CATEGORIES: tuple[str, ...] = (
    "consolidate_dispatch",
    "declarative_rule_table",
    "normalize_guard_algebra",
)

STUDY2_V5_CATEGORIES: tuple[str, ...] = (
    "consolidate_dispatch",
    "flatten_nested_conditionals",
    "extract_decision_helper",
)

_COMPLEXITY_SKIP_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _walk_without_nested_defs(root: ast.AST) -> list[ast.AST]:
    """Traverse AST nodes inside a callable without descending into inner defs/classes."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = [root]
    while stack:
        cur = stack.pop()
        out.append(cur)
        for child in ast.iter_child_nodes(cur):
            if child is not root and isinstance(child, _COMPLEXITY_SKIP_TYPES):
                continue
            stack.append(child)
    return out


def max_nesting_depth(stmts: list[ast.stmt], depth: int = 0) -> int:
    """Compute max control-flow block nesting depth; ``elif`` chains stay at same depth."""
    best = depth
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            cur: ast.If = stmt
            while True:
                best = max(best, max_nesting_depth(cur.body, depth + 1))
                if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                    cur = cur.orelse[0]
                elif cur.orelse:
                    best = max(best, max_nesting_depth(cur.orelse, depth + 1))
                    break
                else:
                    break
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            best = max(best, max_nesting_depth(stmt.body, depth + 1))
            if getattr(stmt, "orelse", None):
                best = max(best, max_nesting_depth(stmt.orelse, depth + 1))
        elif isinstance(stmt, ast.Try):
            best = max(best, max_nesting_depth(stmt.body, depth + 1))
            for handler in stmt.handlers:
                best = max(best, max_nesting_depth(handler.body, depth + 1))
            best = max(best, max_nesting_depth(stmt.orelse, depth + 1))
            best = max(best, max_nesting_depth(stmt.finalbody, depth + 1))
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                best = max(best, max_nesting_depth(case.body, depth + 1))
    return best


def max_if_nesting_depth(stmts: list[ast.stmt], depth: int = 0) -> int:
    """Compute max nesting depth of ``if``/``match``/``try`` blocks without counting outer loops."""
    best = depth
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            cur: ast.If = stmt
            while True:
                best = max(best, max_if_nesting_depth(cur.body, depth + 1))
                if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                    cur = cur.orelse[0]
                elif cur.orelse:
                    best = max(best, max_if_nesting_depth(cur.orelse, depth + 1))
                    break
                else:
                    break
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            best = max(best, max_if_nesting_depth(stmt.body, depth))
            if getattr(stmt, "orelse", None):
                best = max(best, max_if_nesting_depth(stmt.orelse, depth))
        elif isinstance(stmt, ast.Try):
            best = max(best, max_if_nesting_depth(stmt.body, depth + 1))
            for handler in stmt.handlers:
                best = max(best, max_if_nesting_depth(handler.body, depth + 1))
            best = max(best, max_if_nesting_depth(stmt.orelse, depth + 1))
            best = max(best, max_if_nesting_depth(stmt.finalbody, depth + 1))
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                best = max(best, max_if_nesting_depth(case.body, depth + 1))
    return best


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def compute_ast_metrics(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, int]:
    """Compute structural complexity metrics for a single callable AST node."""
    nodes = _walk_without_nested_defs(fn_node)
    cc = 1
    explicit_branches = 0
    conditional_branches = 0
    decision_nodes = 0
    stmt_count = 0
    return_raise = 0
    lookup_or_mapping = 0

    body_stmts = fn_node.body[1:] if fn_node.body and _is_docstring_stmt(fn_node.body[0]) else fn_node.body
    doc_node = fn_node.body[0] if fn_node.body and _is_docstring_stmt(fn_node.body[0]) else None

    for child in nodes:
        if child is fn_node or child is doc_node:
            continue
        if isinstance(child, ast.stmt):
            stmt_count += 1
        if isinstance(child, ast.If):
            cc += 1
            explicit_branches += 1
            conditional_branches += 1
            decision_nodes += 1
        elif isinstance(child, ast.IfExp):
            cc += 1
            explicit_branches += 1
            conditional_branches += 1
            decision_nodes += 1
        elif isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
            cc += 1
            decision_nodes += 1
        elif isinstance(child, ast.Try):
            decision_nodes += 1
        elif isinstance(child, ast.ExceptHandler):
            cc += 1
            explicit_branches += 1
            decision_nodes += 1
        elif isinstance(child, ast.Match):
            cases = len(child.cases)
            cc += cases
            explicit_branches += cases
            conditional_branches += cases
            decision_nodes += 1 + cases
        elif isinstance(child, ast.BoolOp):
            cc += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            cc += len(child.ifs)
        if isinstance(child, (ast.Return, ast.Raise)):
            return_raise += 1
        if isinstance(child, ast.Dict) and len(child.keys) >= 2:
            lookup_or_mapping += 1
        elif isinstance(child, ast.Subscript):
            lookup_or_mapping += 1
        elif isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "get":
            lookup_or_mapping += 1

    return {
        "cyclomaticComplexity": cc,
        "explicitBranches": explicit_branches,
        "conditionalBranches": conditional_branches,
        "maxNestingDepth": max_nesting_depth(body_stmts),
        "ifNestingDepth": max_if_nesting_depth(body_stmts),
        "decisionNodes": decision_nodes,
        "statementCount": stmt_count,
        "returnRaiseCount": return_raise,
        "lookupOrMappingCount": lookup_or_mapping,
    }


def _call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Call):
            if isinstance(item.func, ast.Name):
                names.add(item.func.id)
            elif isinstance(item.func, ast.Attribute):
                names.add(item.func.attr)
    return names


def _defined_functions(source: str) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = ast.parse(source)
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
    return funcs


def _signature_tuple(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[Any, ...]:
    a = fn_node.args
    return (
        type(fn_node).__name__,
        tuple(x.arg for x in a.posonlyargs),
        tuple(x.arg for x in a.args),
        a.vararg.arg if a.vararg else None,
        tuple(x.arg for x in a.kwonlyargs),
        a.kwarg.arg if a.kwarg else None,
        tuple(ast.dump(d, include_attributes=False) for d in a.defaults),
        tuple(ast.dump(d, include_attributes=False) if d is not None else None for d in a.kw_defaults),
    )


def check_signature_preserved(
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[bool, str]:
    """Check that callable parameter names, varargs, and defaults are preserved."""
    if _signature_tuple(before_fn) == _signature_tuple(after_fn):
        return True, "Signature preserved."
    return False, (
        f"Signature of '{before_fn.name}' changed "
        "(parameter names, vararg/kwarg, or defaults must remain identical)."
    )


def _read_from(folder_or_files: Path | dict[str, str], rel_path: str) -> str:
    if isinstance(folder_or_files, dict):
        if rel_path not in folder_or_files:
            raise FileNotFoundError(rel_path)
        return folder_or_files[rel_path]
    p = folder_or_files / rel_path
    if not p.is_file():
        raise FileNotFoundError(rel_path)
    return context.text(p)


def _has_source_changes(
    task: dict[str, Any],
    folder_or_files: Path | dict[str, str],
    original_files: dict[str, str] | None,
) -> bool:
    if not original_files:
        return True
    paths = dict.fromkeys(
        [task["source"], task["destination"], *task.get("additionalEditable", [])]
    )
    for rel in paths:
        try:
            cur = _read_from(folder_or_files, rel)
        except FileNotFoundError:
            if rel in original_files:
                return True
            continue
        if original_files.get(rel) != cur:
            return True
    return False


def _legacy_structure_check(
    task: dict[str, Any],
    folder_or_files: Path | dict[str, str],
    original_files: dict[str, str] | None,
) -> tuple[bool, str]:
    if not _has_source_changes(task, folder_or_files, original_files):
        return False, "No source changes detected (no-op edit rejected)."
    try:
        origin, _ = locate_entry_node(_read_from(folder_or_files, task["source"]), task["entry"])
        dest_src = _read_from(folder_or_files, task["destination"])
        ast.parse(dest_src)
    except (FileNotFoundError, SyntaxError, ValueError) as exc:
        return False, f"Legacy structure parse failure: {exc}"

    target_name = task["target"]
    target_short = target_name.split(".")[-1]
    exact_required = target_short in task.get("instruction", "") or target_name in task.get("instruction", "")
    funcs = _defined_functions(dest_src)
    target_node = None
    try:
        target_node, _ = locate_entry_node(dest_src, target_name)
    except ValueError:
        if not exact_required:
            orig_calls = _call_names(origin)
            before_names = set()
            if original_files and task["destination"] in original_files:
                try:
                    before_names = set(_defined_functions(original_files[task["destination"]]))
                except SyntaxError:
                    before_names = set()
            for fname, fnode in funcs.items():
                if fname in orig_calls and (fname not in before_names or task["source"] != task["destination"]):
                    target_node = fnode
                    break
        if target_node is None:
            return False, f"Target '{target_name}' not found in '{task['destination']}'."

    if target_name != task["entry"] or task["source"] != task["destination"]:
        helper_short = target_node.name
        if helper_short not in _call_names(origin):
            return False, f"Caller '{task['entry']}' does not invoke helper '{helper_short}'."
        hm = compute_ast_metrics(target_node)
        if hm["statementCount"] < 2 and hm["decisionNodes"] == 0:
            return False, f"Helper '{helper_short}' is a trivial pass-through stub."
    return True, "Legacy structural requirements satisfied."


def _check_flatten_nested(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Entry '{task['entry']}' body is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    depth_before = bm["maxNestingDepth"]
    depth_after = am["maxNestingDepth"]
    if_depth_before = bm["ifNestingDepth"]
    if_depth_after = am["ifNestingDepth"]

    extra_helpers = _changed_or_nested_helpers(
        task, original_files, after_fn, after_dest_src, before_fn=before_fn
    )
    extra_metrics = [compute_ast_metrics(h) for h in extra_helpers]

    if if_depth_before >= 2:
        improved_depth = (if_depth_after <= if_depth_before - 1) and not any(
            m["ifNestingDepth"] >= if_depth_before for m in extra_metrics
        )
        req_msg = (
            f"require strict reduction in ifNestingDepth (<= {if_depth_before - 1}) "
            f"without hiding nesting >= {if_depth_before} in helpers"
        )
    else:
        improved_depth = (depth_after < depth_before) and not any(
            m["maxNestingDepth"] >= depth_before for m in extra_metrics
        )
        req_msg = "require strict reduction in maxNestingDepth"

    if not improved_depth:
        return False, (
            f"Nesting depth was not strictly reduced "
            f"(maxNestingDepth {depth_before}->{depth_after}, "
            f"ifNestingDepth {if_depth_before}->{if_depth_after}; {req_msg})."
        )

    combined_stmts = am["statementCount"] + sum(m["statementCount"] for m in extra_metrics)
    combined_ret_raise = am["returnRaiseCount"] + sum(m["returnRaiseCount"] for m in extra_metrics)
    if combined_stmts < 2 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry body appears truncated or deleted decision logic."

    # Prevent branch truncation when flattening conditionals
    combined_decisions = am["decisionNodes"] + sum(m["decisionNodes"] for m in extra_metrics)
    min_decisions = max(2, math.ceil(0.75 * bm["decisionNodes"])) if bm["decisionNodes"] >= 2 else bm["decisionNodes"]
    if combined_decisions < min_decisions:
        return False, (
            f"Decision logic dropped excessively (before={bm['decisionNodes']}, after_combined={combined_decisions}, "
            f"need >= {min_decisions}); preserve full conditional logic while flattening."
        )
    return True, (
        f"Nesting depth reduced (max {depth_before}->{depth_after}, "
        f"if {if_depth_before}->{if_depth_after})."
    )


def _has_dispatch_construct(
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    extra_helpers: list[ast.FunctionDef | ast.AsyncFunctionDef],
    extra_metrics: list[dict[str, int]],
    after_dest_src: str,
) -> bool:
    """Return True if entry or helpers use a lookup/mapping/table/dispatch construct."""
    am = compute_ast_metrics(after_fn)
    if am["lookupOrMappingCount"] >= 1 or any(m["lookupOrMappingCount"] >= 1 for m in extra_metrics):
        return True
    if extra_helpers:
        return True
    local_nodes: list[ast.AST] = [after_fn, *extra_helpers]
    for root in local_nodes:
        for node in _walk_without_nested_defs(root):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.Match, ast.DictComp)):
                return True
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("getattr", "next"):
                    return True
                if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    return True
    has_container, _ = _has_declarative_rule_table_construct(after_fn, extra_helpers, after_dest_src)
    if has_container:
        return True
    # Also detect module/class-level dicts with >=2 keys or structured tuples/lists with >=2 entries
    try:
        dest_tree = ast.parse(after_dest_src)
    except SyntaxError:
        return False
    ref_names: set[str] = set()
    for root in local_nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Name):
                ref_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                ref_names.add(node.attr)
    containers: list[ast.stmt] = list(dest_tree.body)
    for stmt in dest_tree.body:
        if isinstance(stmt, ast.ClassDef):
            containers.extend(stmt.body)
    for stmt in containers:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            assigned: set[str] = set()
            for tgt in targets:
                for node in ast.walk(tgt):
                    if isinstance(node, ast.Name):
                        assigned.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        assigned.add(node.attr)
            val = stmt.value
            if val is not None and (assigned & ref_names):
                for sub in ast.walk(val):
                    if isinstance(sub, ast.Dict) and len(sub.keys) >= 2:
                        return True
                    if isinstance(sub, (ast.List, ast.Tuple)) and len(sub.elts) >= 2:
                        if any(isinstance(e, (ast.Tuple, ast.Dict, ast.Lambda, ast.Call)) for e in sub.elts):
                            return True
    return False


def _check_consolidate_dispatch(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Entry '{task['entry']}' body is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    extra_helpers = _changed_or_nested_helpers(
        task, original_files, after_fn, after_dest_src, before_fn=before_fn
    )
    extra_metrics = [compute_ast_metrics(h) for h in extra_helpers]

    if_before = bm["conditionalBranches"]
    if_after_entry = am["conditionalBranches"]
    if_after_total = if_after_entry + sum(m["conditionalBranches"] for m in extra_metrics)
    has_dispatch_structure = _has_dispatch_construct(after_fn, extra_helpers, extra_metrics, after_dest_src)

    if if_after_entry <= 1 and not has_dispatch_structure:
        return False, (
            "Branches were removed without introducing a dispatch table, mapping lookup, loop, or helper."
        )

    req_entry = max(0, if_before - 2) if if_before >= 3 else max(0, if_before - 1)
    req_total = max(0, if_before - 1)
    sufficient = (if_after_entry <= req_entry) and (if_after_total <= req_total) and has_dispatch_structure
    if not sufficient:
        return False, (
            f"Explicit conditional branches not sufficiently consolidated "
            f"(before={if_before}, entry_after={if_after_entry} [need<={req_entry}], "
            f"after_total={if_after_total} [need<={req_total}] with a dispatch table, mapping lookup, loop, or helper)."
        )

    combined_stmts = am["statementCount"] + sum(m["statementCount"] for m in extra_metrics)
    combined_ret_raise = am["returnRaiseCount"] + sum(m["returnRaiseCount"] for m in extra_metrics)
    if combined_stmts < 1 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry body appears truncated or deleted decision logic."

    if combined_stmts < 2 and not has_dispatch_structure:
        return False, "Entry body appears truncated without dispatch lookup structure."
    return True, f"Conditional branches consolidated from {if_before} to entry={if_after_entry} (total={if_after_total})."


def _resolve_helper_node(
    task: dict[str, Any],
    after_entry: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
    original_files: dict[str, str] | None,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef | None, str]:
    target_name = task["target"]
    target_short = target_name.split(".")[-1]
    same_file = task["source"] == task["destination"]
    same_symbol = same_file and (target_name == task["entry"] or target_short == after_entry.name)
    exact_required = (not same_symbol) and bool(task.get("exactTargetName"))

    if not same_symbol:
        try:
            node, _ = locate_entry_node(after_dest_src, target_name)
            if not (same_file and node.name == after_entry.name and node.lineno == after_entry.lineno):
                return node, ""
        except ValueError:
            if exact_required:
                return None, f"Required helper '{target_name}' not found in '{task['destination']}'."

    funcs = _defined_functions(after_dest_src)
    before_names: set[str] = set()
    if original_files and task["destination"] in original_files:
        try:
            before_names = set(_defined_functions(original_files[task["destination"]]))
        except SyntaxError:
            before_names = set()
    caller_calls = _call_names(after_entry)
    for fname, fnode in funcs.items():
        if same_file and fname == after_entry.name:
            continue
        if fname in caller_calls and (fname not in before_names or not same_file):
            return fnode, ""
    return None, f"Extracted helper '{target_name}' not found in '{task['destination']}'."


def _check_extract_decompose(
    task: dict[str, Any],
    folder_or_files: Path | dict[str, str],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    rb_mode = task.get("rbStructuralMode")
    if rb_mode == "split":
        # Split tasks replace monolithic entry with two named destination functions
        split_targets = task.get("splitTargets") or []
        dest_funcs = _defined_functions(after_dest_src)
        missing = [t for t in split_targets if t not in dest_funcs]
        if missing:
            return False, f"Split target function(s) missing in '{task['destination']}': {missing}."
        for t in split_targets:
            hm = compute_ast_metrics(dest_funcs[t])
            if hm["statementCount"] < 2 or hm["decisionNodes"] < 1:
                return False, f"Split target '{t}' is trivial (decisions={hm['decisionNodes']}, stmts={hm['statementCount']})."
        return True, f"Split targets {split_targets} verified in '{task['destination']}'."

    if rb_mode == "move":
        # Cross-file move: target must exist in destination, be non-trivial, and be imported/used in source
        try:
            helper_node, _ = locate_entry_node(after_dest_src, task["target"])
        except ValueError:
            return False, f"Moved symbol '{task['target']}' not found in '{task['destination']}'."
        hm = compute_ast_metrics(helper_node)
        if hm["statementCount"] < 2:
            return False, f"Moved symbol '{task['target']}' is trivial."
        after_src = _read_from(folder_or_files, task["source"])
        short = task["target"].split(".")[-1]
        if short not in after_src:
            return False, f"Source '{task['source']}' no longer references moved '{short}'."
        return True, f"Symbol '{task['target']}' moved to '{task['destination']}' and referenced."

    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Caller '{task['entry']}' is unchanged."
    if not task.get("allowSignatureChange"):
        sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
        if not sig_ok:
            return False, sig_msg

    helper_node, err_msg = _resolve_helper_node(task, after_fn, after_dest_src, original_files)
    if helper_node is None:
        return False, err_msg

    helper_short = helper_node.name
    if helper_short not in _call_names(after_fn):
        return False, f"Caller '{task['entry']}' does not invoke helper '{helper_short}' (dead helper rejected)."

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    hm = compute_ast_metrics(helper_node)
    min_helper_decisions = 2 if bm["decisionNodes"] >= 4 else 1
    if hm["statementCount"] < 2 or hm["decisionNodes"] < min_helper_decisions:
        return False, (
            f"Helper '{helper_short}' is trivial and must encapsulate real branching logic "
            f"(decisions={hm['decisionNodes']}, statements={hm['statementCount']}; require decisions >= {min_helper_decisions})."
        )

    if task["source"] == task["destination"] and am["statementCount"] <= 1 and am["decisionNodes"] == 0:
        return False, (
            f"Caller '{task['entry']}' became a 1-line pass-through wrapper around '{helper_short}'; "
            "decompose a focused sub-responsibility rather than copying the whole body."
        )

    before_d, after_d = bm["decisionNodes"], am["decisionNodes"]
    before_s, after_s = bm["statementCount"], am["statementCount"]
    branch_drop = before_d - after_d
    stmt_drop = before_s - after_s
    branch_drop_pct = branch_drop / max(1, before_d)

    min_branch_drop = 2 if before_d >= 4 else 1
    meaningful_drop = branch_drop >= min_branch_drop or (branch_drop >= 1 and branch_drop_pct >= 0.25)
    if not meaningful_drop:
        return False, (
            f"Caller '{task['entry']}' decision complexity did not drop sufficiently "
            f"(decisions {before_d}->{after_d}, statements {before_s}->{after_s}; "
            f"need >=25% drop or >={min_branch_drop} decision nodes)."
        )

    return True, (
        f"Helper '{helper_short}' extracted cleanly; caller decisions {before_d}->{after_d}, "
        f"statements {before_s}->{after_s}."
    )


def _imports_module_stem(source_text: str, dest_rel: str) -> bool:
    """Return True if ``source_text`` imports from ``dest_rel``'s module stem."""
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return False
    dest_stem = Path(dest_rel).stem
    dest_mod = dest_rel.removeprefix("src/").removeprefix("lib/").removesuffix(".py").replace("/", ".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == dest_stem or name.endswith(f".{dest_stem}") or name == dest_mod:
                    return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == dest_stem or mod.endswith(f".{dest_stem}") or mod == dest_mod:
                return True
            if node.level > 0 and not mod:
                for alias in node.names:
                    if alias.name == dest_stem:
                        return True
    return False


def _reachable_dest_helpers(
    root_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    dest_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    exclude_names: set[str],
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Collect functions in ``dest_funcs`` transitively called from ``root_fn``."""
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    visited: set[str] = set(exclude_names)
    queue: list[ast.AST] = [root_fn]
    while queue:
        cur = queue.pop(0)
        for cname in sorted(_call_names(cur)):
            if cname in visited:
                continue
            fn = dest_funcs.get(cname)
            if fn is not None:
                visited.add(cname)
                found.append(fn)
                queue.append(fn)
    return found


def _check_relocate_shared_module(
    task: dict[str, Any],
    after_source_src: str,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if task["source"] == task["destination"]:
        return False, "Cross-module relocation requires destination != source."
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Caller '{task['entry']}' in '{task['source']}' is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    if not _imports_module_stem(after_source_src, task["destination"]):
        return False, (
            f"Source '{task['source']}' does not import relocated helper from sibling module '{task['destination']}'."
        )

    dest_funcs = _defined_functions(after_dest_src)
    if not dest_funcs:
        return False, f"Relocation target module '{task['destination']}' defines no functions."

    caller_calls = _call_names(after_fn)
    reloc_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    target_short = task["target"].split(".")[-1]
    if target_short in dest_funcs and target_short in caller_calls:
        reloc_fn = dest_funcs[target_short]
    else:
        for fname in sorted(dest_funcs):
            if fname in caller_calls:
                reloc_fn = dest_funcs[fname]
                break
    if reloc_fn is None:
        return False, (
            f"Entry '{task['entry']}' does not invoke any relocated function defined in '{task['destination']}'."
        )

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    before_d, after_d = bm["decisionNodes"], am["decisionNodes"]
    caller_drop = before_d - after_d
    caller_drop_req = min(3, max(1, math.ceil(before_d * 0.4)))
    if not (caller_drop >= caller_drop_req or after_d <= int(before_d * 0.6)):
        return False, (
            f"Caller '{task['entry']}' still retains too much decision logic "
            f"(decisions {before_d}->{after_d}; must delegate >=40% or >=3 decisions to '{task['destination']}')."
        )

    reloc_subhelpers = _reachable_dest_helpers(reloc_fn, dest_funcs, {reloc_fn.name})
    dest_group = [reloc_fn] + reloc_subhelpers
    dest_metrics = [compute_ast_metrics(fn) for fn in dest_group]
    dest_decisions = sum(m["decisionNodes"] for m in dest_metrics)
    dest_lookups = sum(m["lookupOrMappingCount"] for m in dest_metrics)
    dest_stmts = sum(m["statementCount"] for m in dest_metrics)
    dest_branches = sum(m["conditionalBranches"] for m in dest_metrics)

    if dest_decisions < 2 and dest_lookups < 1 and dest_stmts < 4:
        return False, (
            f"Relocated function '{reloc_fn.name}' in '{task['destination']}' is trivial "
            f"(decisions={dest_decisions}, lookups={dest_lookups}, statements={dest_stmts})."
        )

    # Reject verbatim copy-paste across files: body AST must differ AND achieve concrete restructuring
    same_body = [ast.dump(s, include_attributes=False) for s in reloc_fn.body] == [
        ast.dump(s, include_attributes=False) for s in before_fn.body
    ]
    rm = dest_metrics[0]
    has_struct_gain = (
        dest_branches <= bm["conditionalBranches"] - 2
        or dest_lookups > bm["lookupOrMappingCount"]
        or rm["maxNestingDepth"] < bm["maxNestingDepth"]
        or len(dest_group) >= 2
    )
    if same_body or not has_struct_gain:
        return False, (
            f"Relocated logic in '{task['destination']}' copies the original structure without simplifying it "
            "(consolidate branches by >=2, introduce a lookup/table, flatten nesting, or decompose into >=2 helpers)."
        )

    return True, (
        f"Relocated '{reloc_fn.name}' to '{task['destination']}' cleanly; caller decisions {before_d}->{after_d}, "
        f"relocated helpers={len(dest_group)}, dest branches={dest_branches}."
    )


def _check_decompose_multistage(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Caller '{task['entry']}' is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    dest_funcs = _defined_functions(after_dest_src)
    before_names: set[str] = set()
    if original_files and task["destination"] in original_files:
        try:
            before_names = set(_defined_functions(original_files[task["destination"]]))
        except SyntaxError:
            before_names = set()

    entry_short = after_fn.name
    candidate_dest_funcs = {
        fname: fnode
        for fname, fnode in dest_funcs.items()
        if fname != entry_short and (fname not in before_names or task["source"] != task["destination"])
    }
    reachable_new = _reachable_dest_helpers(after_fn, candidate_dest_funcs, {entry_short})
    nontrivial_helpers: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, int]]] = []
    for hnode in reachable_new:
        hm = compute_ast_metrics(hnode)
        if hm["statementCount"] >= 3 or hm["decisionNodes"] >= 2:
            nontrivial_helpers.append((hnode, hm))

    if len(nontrivial_helpers) < 2:
        return False, (
            f"Multi-stage decomposition requires >=2 non-trivial newly extracted helpers invoked by '{task['entry']}' "
            f"(found {len(nontrivial_helpers)}: {[h.name for h, _ in nontrivial_helpers]}; each needs stmts>=3 or decisions>=2)."
        )
    if not any(hm["decisionNodes"] >= 1 for _, hm in nontrivial_helpers):
        return False, "Extracted multi-stage helpers must encapsulate real branching/decision logic (at least one helper needs decisions>=1)."

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    before_d, after_d = bm["decisionNodes"], am["decisionNodes"]
    req_max_d = min(before_d - 3, math.ceil(before_d * 0.6))
    if before_d >= 5 and after_d > req_max_d:
        return False, (
            f"Caller '{task['entry']}' decision complexity did not drop sufficiently "
            f"(decisions {before_d}->{after_d}; require <= {req_max_d}, i.e. >=40% and >=3 reduction)."
        )

    depth_dropped = (am["maxNestingDepth"] < bm["maxNestingDepth"]) or (am["ifNestingDepth"] < bm["ifNestingDepth"])
    if not depth_dropped and bm["maxNestingDepth"] >= 2:
        return False, (
            f"Caller '{task['entry']}' nesting depth did not decrease "
            f"(max {bm['maxNestingDepth']}->{am['maxNestingDepth']}, if {bm['ifNestingDepth']}->{am['ifNestingDepth']})."
        )

    combined_stmts = am["statementCount"] + sum(hm["statementCount"] for _, hm in nontrivial_helpers)
    combined_ret_raise = am["returnRaiseCount"] + sum(hm["returnRaiseCount"] for _, hm in nontrivial_helpers)
    if combined_stmts < 4 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry or helper logic appears truncated."

    helper_names = [h.name for h, _ in nontrivial_helpers]
    return True, (
        f"Multi-stage decomposition into {len(helper_names)} helpers {helper_names} verified; "
        f"caller decisions {before_d}->{after_d}, depth {bm['maxNestingDepth']}->{am['maxNestingDepth']}."
    )


def _nested_function_dumps(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None,
) -> dict[str, set[str]]:
    dumps: dict[str, set[str]] = {}
    if fn_node is None:
        return dumps
    for node in ast.walk(fn_node):
        if node is not fn_node and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dumps.setdefault(node.name, set()).add(ast.dump(node, include_attributes=False))
    return dumps


def _changed_or_nested_helpers(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None,
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Collect newly added/modified nested defs inside ``after_fn`` plus new/modified reachable helpers."""
    if before_fn is None and original_files and task.get("source") in original_files:
        try:
            before_fn, _ = locate_entry_node(original_files[task["source"]], task["entry"])
        except (SyntaxError, ValueError):
            before_fn = None

    before_nested = _nested_function_dumps(before_fn)
    all_after_nested = [
        node
        for node in ast.walk(after_fn)
        if node is not after_fn and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    nested: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    untouched_nested_ids: set[int] = set()
    for node in all_after_nested:
        dump_str = ast.dump(node, include_attributes=False)
        if dump_str in before_nested.get(node.name, set()):
            untouched_nested_ids.add(id(node))
        else:
            nested.append(node)

    before_dumps: dict[str, str] = {}
    if original_files and task["destination"] in original_files:
        try:
            for fname, fnode in _defined_functions(original_files[task["destination"]]).items():
                before_dumps[fname] = ast.dump(fnode, include_attributes=False)
        except SyntaxError:
            before_dumps = {}
    dest_funcs = _defined_functions(after_dest_src)
    reachable = _reachable_dest_helpers(after_fn, dest_funcs, {after_fn.name})
    changed_reachable = [
        h
        for h in reachable
        if id(h) not in untouched_nested_ids
        and (h.name not in before_dumps or ast.dump(h, include_attributes=False) != before_dumps[h.name])
    ]
    seen_ids: set[int] = set()
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in nested + changed_reachable:
        if id(node) not in seen_ids:
            seen_ids.add(id(node))
            out.append(node)
    return out


def _is_rule_table_container(node: ast.AST, callable_names: set[str]) -> bool:
    if isinstance(node, ast.Dict):
        return len(node.keys) >= 3
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
        structured = 0
        for elt in node.elts:
            if isinstance(elt, (ast.Tuple, ast.Dict, ast.Lambda, ast.Call)):
                structured += 1
            elif isinstance(elt, ast.Name) and elt.id in callable_names:
                structured += 1
        return structured >= 2
    return False


def _has_declarative_rule_table_construct(
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    helpers: list[ast.FunctionDef | ast.AsyncFunctionDef],
    after_dest_src: str,
) -> tuple[bool, bool]:
    """Return ``(has_rule_container, has_rule_evaluator)`` across ``after_fn``, helpers, and referenced globals."""
    dest_tree = ast.parse(after_dest_src)
    callable_names = set(_defined_functions(after_dest_src))
    for stmt in dest_tree.body:
        if isinstance(stmt, ast.ClassDef):
            callable_names.add(stmt.name)

    local_nodes: list[ast.AST] = [after_fn, *helpers]
    ref_names: set[str] = set()
    for root in local_nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Name):
                ref_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                ref_names.add(node.attr)

    has_container = False
    for root in local_nodes:
        for node in ast.walk(root):
            if _is_rule_table_container(node, callable_names):
                has_container = True
                break
        if has_container:
            break

    if not has_container:
        for stmt in dest_tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                assigned_names: set[str] = set()
                for tgt in targets:
                    for node in ast.walk(tgt):
                        if isinstance(node, ast.Name):
                            assigned_names.add(node.id)
                        elif isinstance(node, ast.Attribute):
                            assigned_names.add(node.attr)
                val = stmt.value
                if val is not None and (assigned_names & ref_names):
                    if _is_rule_table_container(val, callable_names):
                        has_container = True
                        break
                    if any(_is_rule_table_container(sub, callable_names) for sub in ast.walk(val)):
                        has_container = True
                        break

    eval_calls = {"next", "any", "all", "map", "filter"}
    has_evaluator = False
    for root in local_nodes:
        for node in ast.walk(root):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension, ast.Subscript)):
                has_evaluator = True
                break
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in eval_calls:
                    has_evaluator = True
                    break
                if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    has_evaluator = True
                    break
        if has_evaluator:
            break

    return has_container, has_evaluator


def _check_declarative_rule_table(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Entry '{task['entry']}' body is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    extra_helpers = _changed_or_nested_helpers(task, original_files, after_fn, after_dest_src)
    extra_metrics = [compute_ast_metrics(h) for h in extra_helpers]

    if_before = bm["conditionalBranches"]
    if_after_entry = am["conditionalBranches"]
    if_after_total = if_after_entry + sum(m["conditionalBranches"] for m in extra_metrics)
    req_entry_max = min(if_before - 2, max(3, math.ceil(0.65 * if_before)))
    req_total_max = if_before - 1
    if if_after_entry > req_entry_max or if_after_total > req_total_max:
        return False, (
            f"Declarative rule table must reduce imperative branching "
            f"(before={if_before}, entry_after={if_after_entry} [need<={req_entry_max}], "
            f"after_total={if_after_total} [need<={req_total_max}])."
        )

    has_container, has_evaluator = _has_declarative_rule_table_construct(after_fn, extra_helpers, after_dest_src)
    if not has_container or not has_evaluator:
        missing = []
        if not has_container:
            missing.append("a >=3-entry declarative rule table/sequence/dict")
        if not has_evaluator:
            missing.append("a rule loop/comprehension/lookup evaluator")
        return False, f"Missing declarative rule-table structure: need {' and '.join(missing)}."

    combined_stmts = am["statementCount"] + sum(m["statementCount"] for m in extra_metrics)
    combined_ret_raise = am["returnRaiseCount"] + sum(m["returnRaiseCount"] for m in extra_metrics)
    if combined_stmts < 2 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry body appears truncated or deleted decision logic."

    return True, (
        f"Declarative rule table verified; imperative branches reduced from {if_before} to {if_after_total}."
    )


def _check_normalize_guard_algebra(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Entry '{task['entry']}' body is unchanged."
    sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
    if not sig_ok:
        return False, sig_msg

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    extra_helpers = _changed_or_nested_helpers(task, original_files, after_fn, after_dest_src)
    extra_metrics = [compute_ast_metrics(h) for h in extra_helpers]

    if_depth_before = bm["ifNestingDepth"]
    if_depth_after = am["ifNestingDepth"]
    if if_depth_before >= 2:
        depth_req = if_depth_after <= 2 and if_depth_after < if_depth_before
    else:
        depth_req = am["maxNestingDepth"] < bm["maxNestingDepth"]
    helper_deep = any(m["ifNestingDepth"] > 2 for m in extra_metrics)
    if not depth_req or helper_deep:
        return False, (
            f"Guard normalization nesting target unmet "
            f"(ifNestingDepth {if_depth_before}->{if_depth_after}, maxNestingDepth {bm['maxNestingDepth']}->{am['maxNestingDepth']}; "
            f"require ifNestingDepth<=2 and strictly reduced without hiding nesting in helpers)."
        )

    if_before = bm["conditionalBranches"]
    dn_before = bm["decisionNodes"]
    if_after_total = am["conditionalBranches"] + sum(m["conditionalBranches"] for m in extra_metrics)
    dn_after_total = am["decisionNodes"] + sum(m["decisionNodes"] for m in extra_metrics)
    simplified = (
        (if_depth_before >= 3 and if_depth_after <= if_depth_before - 2)
        or (if_after_total <= if_before - 1)
        or (dn_after_total <= dn_before - 1)
        or (am["maxNestingDepth"] < bm["maxNestingDepth"])
    )
    if if_after_total > if_before or not simplified:
        return False, (
            f"Guard algebra was not simplified "
            f"(branches {if_before}->{if_after_total} [need<={if_before}], "
            f"ifDepth {if_depth_before}->{if_depth_after}, decisions {dn_before}->{dn_after_total}; "
            "avoid branch bloat and flatten nesting cleanly or simplify conditions)."
        )

    combined_stmts = am["statementCount"] + sum(m["statementCount"] for m in extra_metrics)
    combined_ret_raise = am["returnRaiseCount"] + sum(m["returnRaiseCount"] for m in extra_metrics)
    if combined_stmts < 2 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry body appears truncated or deleted decision logic."

    return True, (
        f"Guard algebra normalized; ifDepth {if_depth_before}->{if_depth_after}, "
        f"branches {if_before}->{if_after_total}, decisions {dn_before}->{dn_after_total}."
    )


def _check_extract_decision_helper(
    task: dict[str, Any],
    original_files: dict[str, str] | None,
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_dest_src: str,
) -> tuple[bool, str]:
    if before_fn is None:
        return False, f"Original entry '{task['entry']}' unavailable for comparison."
    if ast.dump(before_fn, include_attributes=False) == ast.dump(after_fn, include_attributes=False):
        return False, f"Caller '{task['entry']}' is unchanged."
    if not task.get("allowSignatureChange"):
        sig_ok, sig_msg = check_signature_preserved(before_fn, after_fn)
        if not sig_ok:
            return False, sig_msg

    bm = compute_ast_metrics(before_fn)
    am = compute_ast_metrics(after_fn)
    caller_calls = _call_names(after_fn)
    extra_helpers = _changed_or_nested_helpers(
        task, original_files, after_fn, after_dest_src, before_fn=before_fn
    )
    invoked_new = [h for h in extra_helpers if h.name in caller_calls]
    if not invoked_new:
        return False, (
            f"Caller '{task['entry']}' does not invoke any newly extracted/modified decision helper "
            "(define a cohesive helper and call it from the entry function)."
        )

    # Also include transitive newly added/modified helpers called via invoked_new
    invoked_ids = {id(h) for h in invoked_new}
    helper_call_closure = set()
    for h in invoked_new:
        helper_call_closure.update(_call_names(h))
    for h in extra_helpers:
        if id(h) not in invoked_ids and h.name in helper_call_closure:
            invoked_new.append(h)
            invoked_ids.add(id(h))

    extra_metrics = [compute_ast_metrics(h) for h in invoked_new]
    if not any(m["decisionNodes"] >= 2 and m["statementCount"] >= 2 for m in extra_metrics):
        best_dn = max((m["decisionNodes"] for m in extra_metrics), default=0)
        return False, (
            f"Extracted helper(s) {[h.name for h in invoked_new]} are trivial "
            f"(max decisionNodes={best_dn}; require at least one helper with decisionNodes >= 2 and statementCount >= 2)."
        )

    if task["source"] == task["destination"] and am["statementCount"] <= 1 and am["decisionNodes"] == 0:
        return False, (
            f"Caller '{task['entry']}' became a 1-line pass-through wrapper around "
            f"'{invoked_new[0].name}'; keep orchestration logic in '{task['entry']}' and extract a focused sub-decision."
        )

    dn_before = bm["decisionNodes"]
    dn_after = am["decisionNodes"]
    req_entry_max = max(0, dn_before - 2)
    if dn_after > req_entry_max:
        return False, (
            f"Caller '{task['entry']}' own decision complexity did not drop by >=2 "
            f"(decisionNodes {dn_before}->{dn_after}; need <= {req_entry_max})."
        )

    combined_decisions = dn_after + sum(m["decisionNodes"] for m in extra_metrics)
    min_combined = math.ceil(0.80 * dn_before) if dn_before >= 2 else dn_before
    if combined_decisions < min_combined:
        return False, (
            f"Decision logic dropped excessively across caller + helpers "
            f"(before={dn_before}, after_combined={combined_decisions}; need >= {min_combined})."
        )

    combined_stmts = am["statementCount"] + sum(m["statementCount"] for m in extra_metrics)
    combined_ret_raise = am["returnRaiseCount"] + sum(m["returnRaiseCount"] for m in extra_metrics)
    if combined_stmts < 2 or (bm["returnRaiseCount"] > 0 and combined_ret_raise == 0):
        return False, "Entry or helper logic appears truncated."

    return True, (
        f"Decision helper(s) {[h.name for h in invoked_new]} extracted cleanly; "
        f"entry decisionNodes {dn_before}->{dn_after}, combined={combined_decisions}."
    )


def check_structure_study2(
    task: dict[str, Any],
    folder_or_files: Path | dict[str, str],
    original_files: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Deterministic structural verifier ``M_t(e)`` returning ``(ok, diagnostic_reason)``."""
    category = task.get("category")
    if category not in STUDY2_CATEGORIES:
        return _legacy_structure_check(task, folder_or_files, original_files)

    if not _has_source_changes(task, folder_or_files, original_files):
        return False, "No source changes detected (no-op edit rejected)."

    try:
        after_dest_src = _read_from(folder_or_files, task["destination"])
        ast.parse(after_dest_src)
    except (FileNotFoundError, SyntaxError) as exc:
        return False, f"Destination '{task['destination']}' invalid: {exc}"

    before_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    if original_files and task["source"] in original_files:
        try:
            before_fn, _ = locate_entry_node(original_files[task["source"]], task["entry"])
        except (SyntaxError, ValueError):
            before_fn = None

    rb_mode = task.get("rbStructuralMode")
    if category == "extract_decompose_helper" and rb_mode in ("move", "split"):
        return _check_extract_decompose(
            task, folder_or_files, original_files, before_fn, before_fn, after_dest_src  # type: ignore[arg-type]
        )

    try:
        after_source_src = _read_from(folder_or_files, task["source"])
        after_fn, _ = locate_entry_node(after_source_src, task["entry"])
    except (FileNotFoundError, SyntaxError, ValueError) as exc:
        return False, f"Entry '{task['entry']}' in '{task['source']}' invalid: {exc}"

    if category == "flatten_nested_conditionals":
        return _check_flatten_nested(task, original_files, before_fn, after_fn, after_dest_src)
    if category == "consolidate_dispatch":
        return _check_consolidate_dispatch(task, original_files, before_fn, after_fn, after_dest_src)
    if category == "extract_decision_helper":
        return _check_extract_decision_helper(task, original_files, before_fn, after_fn, after_dest_src)
    if category == "relocate_shared_module":
        return _check_relocate_shared_module(task, after_source_src, before_fn, after_fn, after_dest_src)
    if category == "decompose_multistage":
        return _check_decompose_multistage(task, original_files, before_fn, after_fn, after_dest_src)
    if category == "declarative_rule_table":
        return _check_declarative_rule_table(task, original_files, before_fn, after_fn, after_dest_src)
    if category == "normalize_guard_algebra":
        return _check_normalize_guard_algebra(task, original_files, before_fn, after_fn, after_dest_src)
    return _check_extract_decompose(task, folder_or_files, original_files, before_fn, after_fn, after_dest_src)


# ---------------------------------------------------------------------------
# Modular project observation adapter (imported by project_context.observe)
# ---------------------------------------------------------------------------


_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]{6,}>")


def _strip_mem_addrs(text: str) -> str:
    return _ADDR_RE.sub(">", text) if " at 0x" in text else text


def _normalize_study2_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, str):
        return _strip_mem_addrs(val)
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            raise ValueError("Non-finite float")
        return val
    if isinstance(val, bytes):
        return {"__bytes__": val.hex()}
    if isinstance(val, (list, tuple)):
        return [_normalize_study2_value(x) for x in val]
    if isinstance(val, (set, frozenset)):
        items = [_normalize_study2_value(x) for x in val]
        return {"__set__": sorted(items, key=lambda x: repr(x))}
    if isinstance(val, dict):
        return {
            (k if isinstance(k, str) else f"__key__:{k!r}"): _normalize_study2_value(v)
            for k, v in sorted(val.items(), key=lambda kv: repr(kv[0]))
        }
    if isinstance(val, types.GeneratorType):
        return [_normalize_study2_value(x) for x in val]
    rep = repr(val)
    if re.search(r"at 0x[0-9a-fA-F]+>", rep):
        raise TypeError(f"Pointer-dependent repr for {type(val).__name__}")
    return {"__repr__": rep}


def _json_safe_value(value: Any, representation: str | None = None) -> Any:
    if isinstance(value, types.GeneratorType):
        value = list(value)
    if representation == "string":
        value = str(value)
    elif representation == "sorted_list":
        value = sorted(list(value), key=lambda x: repr(x))
    elif representation == "list":
        value = list(value)
    elif representation == "bool":
        value = bool(value)
    if isinstance(value, str):
        value = _strip_mem_addrs(value)
    try:
        return json.loads(json.dumps(_normalize_study2_value(value) if not isinstance(value, (type(None), bool, int, float, str)) else value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError):
        pass
    try:
        normalized = _normalize_study2_value(value)
        return json.loads(json.dumps(normalized, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise context.ProbeUnavailable(
            f"No stable JSON observation for returned value of type {type(value).__name__}."
        ) from exc


def _setup_environment_for_call(call_spec: dict[str, Any]) -> None:
    if call_spec.get("djangoSetup"):
        from django.conf import settings
        if not settings.configured:
            settings.configure(USE_I18N=True, USE_TZ=False, SECRET_KEY="study2-preflight")


def _decode_typed_input(obj: Any) -> Any:
    """Recursively decode JSON-safe ``{"__bytes__": hex}`` markers into ``bytes``."""
    if isinstance(obj, dict):
        if len(obj) == 1 and "__bytes__" in obj and isinstance(obj["__bytes__"], str):
            return bytes.fromhex(obj["__bytes__"])
        return {k: _decode_typed_input(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_typed_input(x) for x in obj]
    return obj


def observe_study2(task: dict[str, Any], value: Any) -> Any:
    """Execute a Study 2 ``pythonCall`` specification and return a JSON-safe outcome."""
    call_spec = task["pythonCall"]
    _setup_environment_for_call(call_spec)

    target = importlib.import_module(call_spec["module"])
    for part in call_spec["member"].split("."):
        target = getattr(target, part)

    decoded = _decode_typed_input(value)
    args = list(decoded.get("args", [])) if isinstance(decoded, dict) else [decoded]
    kwargs = dict(decoded.get("kwargs", {})) if isinstance(decoded, dict) else {}

    if "construct" in call_spec:
        c_opts = decoded.get("construct", {}) if isinstance(decoded, dict) else {}
        inst = target(*c_opts.get("args", []), **c_opts.get("kwargs", {}))
        fn = getattr(inst, call_spec["construct"])
    else:
        inst = None
        fn = target

    if inspect.iscoroutinefunction(fn):
        import asyncio
        outcome = asyncio.run(fn(*args, **kwargs))
    else:
        outcome = fn(*args, **kwargs)

    if call_spec.get("returnMutatedArg") is not None:
        idx = int(call_spec["returnMutatedArg"])
        outcome = args[idx]
    elif call_spec.get("returnInstanceAttr"):
        outcome = getattr(inst, call_spec["returnInstanceAttr"])

    return _json_safe_value(outcome, call_spec.get("representation"))


# ---------------------------------------------------------------------------
# Independent 3-layer zero-leakage O_eval constructor (NO spec_input_synthesizer)
# ---------------------------------------------------------------------------


def _eval_strategy_for_scalar(val: Any) -> st.SearchStrategy[Any]:
    chars = st.characters(min_codepoint=32, max_codepoint=126)
    if val is None:
        return st.one_of(st.none(), st.just(""), st.just(0), st.just(False), st.just([]))
    if isinstance(val, bool):
        return st.booleans()
    if isinstance(val, int):
        return st.one_of(
            st.sampled_from([-1000, -100, -10, -2, -1, 0, 1, 2, 10, 100, 1000, val - 1, val + 1, -val]),
            st.integers(min_value=-50000, max_value=50000),
        )
    if isinstance(val, float):
        return st.one_of(
            st.sampled_from([-100.0, -1.0, -0.5, 0.0, 0.5, 1.0, 100.0, val - 0.5, val + 0.5, -val]),
            st.floats(min_value=-10000.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        )
    if isinstance(val, str):
        seeds = [
            "", " ", "  ", "\t", "\n", "\r\n", "0", "-1", "true", "false", "none", "null",
            val, val.upper(), val.lower(), val.swapcase(), f" {val} ", f"{val}\n", f"{val}/",
            f"/{val}", f"{val}.py", f"{val}:1", f"{val}=1",
        ]
        return st.one_of(st.sampled_from(list(dict.fromkeys(seeds))), st.text(alphabet=chars, max_size=28))
    return st.just(copy.deepcopy(val))


def _eval_strategy_for_value(val: Any, depth: int = 0) -> st.SearchStrategy[Any]:
    if val is None or isinstance(val, (bool, int, float, str)) or depth >= 3:
        return _eval_strategy_for_scalar(val)
    if isinstance(val, list):
        if not val:
            return st.one_of(
                st.just([]),
                st.lists(st.integers(-20, 20), min_size=1, max_size=4),
                st.lists(st.text(alphabet=st.characters(min_codepoint=33, max_codepoint=122), max_size=8), min_size=1, max_size=4),
            )
        elem = st.one_of(*[_eval_strategy_for_value(x, depth + 1) for x in val[:3]])
        return st.lists(elem, min_size=0, max_size=max(5, len(val) + 2))
    if isinstance(val, dict):
        if not val:
            return st.one_of(
                st.just({}),
                st.dictionaries(st.text(alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=6), st.integers(-5, 5), max_size=3),
            )
        fixed = {k: _eval_strategy_for_value(v, depth + 1) for k, v in list(val.items())[:8]}
        v_strat = st.one_of(*[_eval_strategy_for_value(v, depth + 1) for v in list(val.values())[:3]])
        return st.one_of(
            st.fixed_dictionaries(fixed),
            st.dictionaries(st.text(alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=8), v_strat, min_size=0, max_size=4),
        )
    return st.just(copy.deepcopy(val))


def _eval_strategy_for_envelope(seed_obj: Any) -> st.SearchStrategy[Any]:
    if isinstance(seed_obj, dict) and any(k in seed_obj for k in ("args", "kwargs", "construct", "context")):
        fields: dict[str, st.SearchStrategy[Any]] = {}
        for k, v in seed_obj.items():
            if k == "args" and isinstance(v, list):
                fields[k] = st.just([]) if not v else st.tuples(*[_eval_strategy_for_value(a) for a in v]).map(list)
            elif k in ("kwargs", "context") and isinstance(v, dict):
                fields[k] = st.fixed_dictionaries({kk: _eval_strategy_for_value(vv) for kk, vv in v.items()})
            elif k == "construct" and isinstance(v, dict):
                fields[k] = _eval_strategy_for_envelope(v)
            else:
                fields[k] = _eval_strategy_for_value(v)
        return st.fixed_dictionaries(fields)
    if isinstance(seed_obj, list):
        return st.tuples(*[_eval_strategy_for_value(a) for a in seed_obj]).map(list)
    return _eval_strategy_for_value(seed_obj)


def _hypothesis_eval_draws(seeds: list[Any], budget: int = 96, rng_seed: int = 9001) -> list[Any]:
    if not seeds or budget <= 0:
        return []
    strats = [_eval_strategy_for_envelope(s) for s in seeds[:6]]
    combined = st.one_of(*strats) if len(strats) > 1 else strats[0]
    draws: list[Any] = []

    @settings(
        max_examples=budget,
        database=None,
        phases=[Phase.generate],
        verbosity=Verbosity.quiet,
        deadline=None,
    )
    @hypothesis_seed(rng_seed)
    @given(combined)
    def _collect(item: Any) -> None:
        draws.append(item)

    _collect()
    return draws


def _ast_branch_precedence_candidates(
    source_text: str,
    entry_name: str,
    seeds: list[Any],
) -> list[Any]:
    """Independently harvest AST comparison/membership/precedence/exception constants and perturb seeds."""
    try:
        fn_node, _ = locate_entry_node(source_text, entry_name)
    except ValueError:
        return []

    str_lits: list[str] = ["", " ", "\t", "\n"]
    num_lits: list[int | float] = [0, -1, 1, 2, -2]
    type_lits: list[Any] = [None, True, False, [], {}]

    for node in _walk_without_nested_defs(fn_node):
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, str) and len(v) <= 32:
                for cand in (v, v.upper(), v.lower(), f" {v}", f"{v} ", f"{v}x"):
                    if cand not in str_lits:
                        str_lits.append(cand)
            elif isinstance(v, int) and not isinstance(v, bool):
                for delta in (0, -1, 1, -2, 2):
                    if v + delta not in num_lits:
                        num_lits.append(v + delta)
                if -v not in num_lits:
                    num_lits.append(-v)
            elif isinstance(v, float):
                for cand in (v, v - 0.1, v + 0.1, -v, 0.0):
                    if cand not in num_lits:
                        num_lits.append(cand)
        elif isinstance(node, ast.Compare):
            # Precedence/boundary values on comparisons
            for comp in node.comparators:
                if isinstance(comp, ast.Constant) and isinstance(comp.value, (int, float)) and not isinstance(comp.value, bool):
                    val = comp.value
                    for d in (-1, 0, 1):
                        cand = val + d
                        if cand not in num_lits:
                            num_lits.append(cand)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("startswith", "endswith", "split", "strip", "lstrip", "rstrip"):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    tok = node.args[0].value
                    for cand in (tok, f"{tok}a", f"a{tok}", tok * 2):
                        if cand not in str_lits:
                            str_lits.append(cand)

    # Generate independent perturbations over scalar leaves of seeds
    out: list[Any] = []
    str_lits = str_lits[:24]
    num_lits = num_lits[:24]

    def _walk_replace(obj: Any, path: tuple[Any, ...]) -> list[tuple[tuple[Any, ...], Any]]:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return [(path, obj)]
        res: list[tuple[tuple[Any, ...], Any]] = []
        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                res.extend(_walk_replace(item, (*path, idx)))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                res.extend(_walk_replace(v, (*path, k)))
        return res

    def _set_at(root: Any, path: tuple[Any, ...], new_val: Any) -> Any:
        if not path:
            return copy.deepcopy(new_val)
        cloned = copy.deepcopy(root)
        cur = cloned
        for step in path[:-1]:
            cur = cur[step]
        cur[path[-1]] = copy.deepcopy(new_val)
        return cloned

    for seed_item in seeds:
        for path, val in _walk_replace(seed_item, ()):
            if isinstance(val, str):
                repls = str_lits + ["invalid_edge_token", "\\n", "\u00e9"]
            elif isinstance(val, bool):
                repls = [not val]
            elif isinstance(val, (int, float)):
                repls = num_lits
            elif val is None:
                repls = type_lits + str_lits[:4] + num_lits[:4]
            else:
                repls = []
            for repl in repls:
                out.append(_set_at(seed_item, path, repl))
            # Exception-edge perturbations: wrong type or empty container
            if path and path[-1] != "construct":
                for edge in (None, "", [], {}):
                    out.append(_set_at(seed_item, path, edge))

    # Deterministic multi-parameter precedence combinations (2- and 3-leaf perturbations)
    rng = random.Random(202702)
    for seed_item in seeds[:4]:
        leaves = _walk_replace(seed_item, ())
        if len(leaves) >= 2:
            for _ in range(48):
                cand = copy.deepcopy(seed_item)
                k = 3 if (len(leaves) >= 3 and rng.random() < 0.35) else 2
                for p, v in rng.sample(leaves, k=k):
                    if isinstance(v, str) and str_lits:
                        cand = _set_at(cand, p, rng.choice(str_lits))
                    elif isinstance(v, (int, float)) and not isinstance(v, bool) and num_lits:
                        cand = _set_at(cand, p, rng.choice(num_lits))
                    elif isinstance(v, bool):
                        cand = _set_at(cand, p, not v)
                out.append(cand)
    return out


def build_independent_eval_oracle(
    task: dict[str, Any],
    source_text: str,
    probe_fn: Callable[[Any], dict[str, Any]],
    ordinary_inputs: list[Any],
    exclude_inputs: list[Any] = (),
    native_covered_lines: set[int] | None = None,
    target_total: int = 32,
    reject_fn: Callable[[dict[str, Any]], bool] | None = None,
    require_deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Build 3-layer zero-leakage ``O_eval`` strictly disjoint from ``ordinary_inputs`` and ``exclude_inputs``.

    Layer 1: Hypothesis high-budget property draws over parameter/envelope domains.
    Layer 2: Independent AST-branch / precedence / exception-edge probes targeting
             branches missed by native project tests (never calls ``spec_input_synthesizer``).
    Layer 3: Historical/reference undisclosed/witness regression cases where available.
    """
    forbidden_keys = {canonical_key(x) for x in ordinary_inputs} | {canonical_key(x) for x in exclude_inputs}
    seen_keys = set(forbidden_keys)
    native_lines = set(native_covered_lines or ())
    fn_node, _ = locate_entry_node(source_text, task["entry"])
    fn_line_set = set(range(fn_node.lineno, getattr(fn_node, "end_lineno", fn_node.lineno) + 1))
    uncovered_by_native = fn_line_set - native_lines

    selected_rows: list[dict[str, Any]] = []
    covered_eval_lines: set[int] = set()
    seen_sigs: set[tuple[Any, ...]] = set()
    fallback_rows: list[dict[str, Any]] = []
    probe_attempts = [0]
    max_probe_attempts = 180

    def _try_probe(inp: Any, layer: str, force_keep: bool = False) -> bool:
        import time as _time

        if not force_keep and probe_attempts[0] >= max_probe_attempts:
            return False
        key = canonical_key(inp)
        if key in seen_keys:
            return False
        probe_attempts[0] += 1
        t0 = _time.perf_counter()
        res = probe_fn(inp)
        elapsed = _time.perf_counter() - t0
        if not res.get("ok") or "row" not in res:
            return False
        if not force_keep and elapsed > 0.25:
            return False
        if reject_fn is not None and reject_fn(res["row"]):
            seen_keys.add(key)
            return False
        if require_deterministic:
            try:
                res2 = probe_fn(inp, use_cache=False)
            except TypeError:
                res2 = probe_fn(inp)
            if not res2.get("ok") or "row" not in res2 or res2["row"].get("outcome") != res["row"].get("outcome"):
                seen_keys.add(key)
                return False
        row = dict(res["row"])
        row["evalLayer"] = layer
        seen_keys.add(key)

        lines = {int(x) for x in row.get("ruleLines") or () if isinstance(x, int)}
        exc = (row.get("outcome") or {}).get("exception")
        sig = (tuple(sorted(lines)), row.get("returnLine"), exc)
        hits_uncovered = bool(lines & uncovered_by_native - covered_eval_lines)
        novel_line = bool((lines & fn_line_set) - covered_eval_lines)
        novel_sig = sig not in seen_sigs

        if force_keep or hits_uncovered or novel_line or novel_sig:
            selected_rows.append(row)
            covered_eval_lines.update(lines)
            seen_sigs.add(sig)
        else:
            fallback_rows.append(row)
        return True

    # Layer 3 first (priority): historical / reference oracle inputs if present
    hist_seeds: list[Any] = []
    for item in [*task.get("undisclosed", []), *([task["witness"]] if "witness" in task else [])]:
        hist_seeds.append(item)
        _try_probe(item, layer="historical_reference", force_keep=True)

    seed_base = hist_seeds or list(ordinary_inputs)

    # Layer 2: Independent AST-branch / precedence / exception-edge probes
    ast_cands = _ast_branch_precedence_candidates(source_text, task["entry"], seed_base)
    for cand in ast_cands[:200]:
        if len(selected_rows) >= target_total + 6:
            break
        _try_probe(cand, layer="ast_branch_edge", force_keep=False)

    # Layer 1: Hypothesis high-budget domain/boundary draws
    hyp_cands = _hypothesis_eval_draws(seed_base, budget=160, rng_seed=9001)
    for cand in hyp_cands:
        if len(selected_rows) >= target_total + 6:
            break
        _try_probe(cand, layer="hypothesis_domain", force_keep=False)

    if len(selected_rows) + len(fallback_rows) < target_total:
        extra_hyp = _hypothesis_eval_draws(seed_base, budget=120, rng_seed=9002)
        for cand in extra_hyp:
            if len(selected_rows) + len(fallback_rows) >= target_total + 4:
                break
            _try_probe(cand, layer="hypothesis_domain", force_keep=False)

    # Fill up to target_total cleanly
    while len(selected_rows) < target_total and fallback_rows:
        selected_rows.append(fallback_rows.pop(0))

    # Deduplicate canonically and preserve order up to target_total
    final_rows: list[dict[str, Any]] = []
    final_keys: set[str] = set()
    for row in selected_rows:
        k = canonical_key(row["input"])
        if k in forbidden_keys or k in final_keys:
            continue
        final_keys.add(k)
        final_rows.append(row)
        if len(final_rows) >= target_total:
            break
    return final_rows
