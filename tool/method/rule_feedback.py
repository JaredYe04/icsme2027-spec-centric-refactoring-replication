"""Feedback formatters for differential checking vs Agile-SOFL rule-level guidance.

Provides two strictly separated feedback builders:
- ``format_raw_feedback``: used by ``B3 Differential Checking Only`` and
  ``A2 RefactorSeal w/o Rule Feedback``. Reports structural/test failures and
  raw ``(input, expected, actual)`` mismatches only, with zero rule numbers,
  zero guard conditions, zero precedence notes, and zero anti-overfitting
  instructions.
- ``format_rule_level_feedback``: used by ``RefactorSeal (Ours)``. Maps each
  mismatch trace (``returnLine`` / ``ruleLines``) to its violated Agile-SOFL
  ``Rule #i`` and neighboring priority rules, formatting all four mandatory
  feedback elements with clean prompt-bloat caps.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from tool.method.polyglot_ast.extract_py import _wrap_disjunction

DEFAULT_MAX_MISMATCHES = 3
MAX_REPORT_CHARS = 2000
_RULE_NUM_RE = re.compile(r"(\d+)")
_UNDER_TEXT_RE = re.compile(r"^(?:Under|When)\s+(.+?),\s*(.+)$")
_DEFAULT_GUARD_ALIASES = frozenset({"default", "else", "fallback", "", "<default/fallback>"})
_LOOP_GUARD_RE = re.compile(r"(?:^|&&\s*|and\s+)(?:for|while)(?=\s|\()")


def _clip_tail(text: str, limit: int = MAX_REPORT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return "... [truncated]\n" + text[-limit:]


def _format_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _format_outcome(outcome: Any) -> str:
    if isinstance(outcome, dict):
        if "exception" in outcome:
            msg = outcome.get("message", "")
            exc_name = outcome["exception"]
            return f"exception {exc_name}({msg!r})" if msg else f"exception {exc_name}"
        if "value" in outcome and len(outcome) == 1:
            return f"return {_format_json(outcome['value'])}"
    return _format_json(outcome)


def _format_common_failures(task: dict[str, Any], evidence: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if evidence.get("structure") is False:
        reason = str(evidence.get("structureReason") or "").strip()
        target = task.get("target", "<target>")
        destination = task.get("destination", "<destination>")
        entry = task.get("entry", "<entry>")
        source = task.get("source", "<source>")
        if reason:
            hint = ""
            low = reason.lower()
            if "unchanged" in low or "no source changes" in low or "noop" in low:
                hint = " Apply a concrete structural refactoring edit; do NOT return unmodified code."
            elif "nested if-blocks" in low or "nesting depth" in low:
                hint = (
                    " Flatten ALL nested blocks using early return/continue guards, De Morgan combined boolean conditions, "
                    "or a helper so max nesting depth strictly decreases and if-nesting depth drops to <= 1."
                )
            elif "sufficiently consolidated" in low:
                m_req = re.search(r"required\s*<=(\d+)", reason)
                req_txt = (
                    f"to <= {m_req.group(1)}"
                    if m_req
                    else "by at least 2 branches (or >=1 with a dict/tuple lookup table, loop, or helper)"
                )
                hint = f" Replace conditional branches with a dict/tuple lookup table, loop, or helper so explicit if/elif branch count drops {req_txt}."
            elif "also simplify control flow" in low or "cut-and-paste" in low:
                hint = (
                    " Besides extracting the helper, simplify control flow (reduce caller nesting depth, "
                    "reduce total explicit if/elif branches across caller+helper by >=1, or introduce a dispatch lookup/flat guards)."
                )
            elif "pass-through wrapper" in low:
                hint = " Keep orchestration/preprocessing or half the branching inside the entry function and extract ONLY a cohesive sub-decision into the helper."
            elif "not found" in low or "does not invoke" in low:
                hint = " Define the extracted helper in the destination file and call it directly from the entry function."
            lines.append(f"Structural check failed: {reason}{hint}")
        elif entry == target and source == destination:
            lines.append(
                f"Structural check failed: '{entry}' in '{source}' did not apply the requested internal refactoring "
                f"(or removed required control-flow structure). Refactor '{entry}' as instructed while preserving behavior."
            )
        else:
            lines.append(
                f"Structural check failed: ensure helper '{target}' is defined in '{destination}' and called by '{entry}' in '{source}'."
            )
    if evidence.get("tests") is False:
        report = _clip_tail(str(evidence.get("projectReport") or "").strip())
        if report:
            lines.append("Project tests failed:\n" + report)
        else:
            lines.append("Project tests failed.")
    if evidence.get("routed") is False:
        entry = task.get("entry", "<entry>")
        source = task.get("source", "<source>")
        target = task.get("target", "<target>")
        destination = task.get("destination", "<destination>")
        lines.append(f"'{entry}' in '{source}' did not reach '{target}' in '{destination}'.")
    if evidence.get("answerCheck") == "unavailable":
        lines.append(
            "The project caller could not execute or timed out (check for infinite loops or missing imports)."
        )
    return lines


def format_raw_feedback(
    task: dict[str, Any],
    evidence: dict[str, Any],
    *,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    candidate_files: dict[str, str] | None = None,
    candidate_source: str | None = None,
    language: str = "python",
    refactor_kind: str = "",
    include_structural_localization: bool = True,
) -> str:
    """Format structural/test failures and raw mismatches without rule guidance."""
    lines = _format_common_failures(task, evidence)
    if include_structural_localization:
        lines.extend(
            _localize_structural_failure(
                task,
                evidence,
                candidate_files=candidate_files,
                candidate_source=candidate_source,
                language=language or str(task.get("language") or "python"),
                refactor_kind=refactor_kind or str(task.get("category") or task.get("refactorKind") or ""),
            )
        )
    # Strict structural-first gating (100% symmetric with format_rule_level_feedback).
    if evidence.get("structure") is False:
        return "\n".join(lines)
    mismatches = list(evidence.get("mismatches") or [])
    if mismatches:
        shown = mismatches[: max(1, max_mismatches)]
        for item in shown:
            inp = _format_json(item.get("input"))
            exp = _format_outcome(item.get("expected"))
            act = _format_outcome(item.get("actual"))
            lines.append(f"Input {inp}: expected {exp}; observed {act}.")
        omitted = len(mismatches) - len(shown)
        if omitted > 0:
            lines.append(f"... and {omitted} additional mismatch(es) omitted.")
    return "\n".join(lines)


def _extract_rule_number(raw_rule: dict[str, Any], fallback: int) -> int:
    for key in ("ruleNumber", "rule_number", "index", "id", "ruleId", "priority"):
        val = raw_rule.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, str):
            match = _RULE_NUM_RE.search(val)
            if match:
                return int(match.group(1))
    return fallback


def _extract_line_set(raw_rule: dict[str, Any]) -> tuple[set[int], set[int]]:
    all_lines: set[int] = set()
    ret_lines: set[int] = set()

    for key in ("ruleLines", "lines", "lineNumbers", "guard_lines", "effect_lines"):
        vals = raw_rule.get(key)
        if isinstance(vals, (list, tuple, set)):
            all_lines.update(int(x) for x in vals if isinstance(x, int))

    for key in ("span", "lineSpan"):
        span = raw_rule.get(key)
        if isinstance(span, (list, tuple)) and len(span) == 2:
            start, end = int(span[0]), int(span[1])
            all_lines.update(range(start, end + 1))
        elif isinstance(span, dict) and "start" in span and "end" in span:
            all_lines.update(range(int(span["start"]), int(span["end"]) + 1))

    for key in ("line", "lineno"):
        val = raw_rule.get(key)
        if isinstance(val, int):
            all_lines.add(val)
            ret_lines.add(val)

    for key in ("returnLine", "returnLines", "return_lines"):
        val = raw_rule.get(key)
        if isinstance(val, int):
            all_lines.add(val)
            ret_lines.add(val)
        elif isinstance(val, (list, tuple, set)):
            for x in val:
                if isinstance(x, int):
                    all_lines.add(x)
                    ret_lines.add(x)

    return all_lines, ret_lines


def _join_and_guards(guards: list[Any] | tuple[Any, ...]) -> str:
    cleaned = [str(g).strip() for g in guards if str(g).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    return " and ".join(_wrap_disjunction(g) for g in cleaned)


def _normalize_guard_str(guard: str) -> str:
    stripped = guard.strip()
    if stripped.lower() in _DEFAULT_GUARD_ALIASES:
        return "<default/fallback>"
    return stripped


def _has_loop_guard(raw_rule: dict[str, Any], guard: str) -> bool:
    candidates: list[str] = [guard]
    for key in ("guards", "own_guards"):
        vals = raw_rule.get(key)
        if isinstance(vals, (list, tuple)):
            candidates.extend(str(v).strip() for v in vals if str(v).strip())
        elif isinstance(vals, str) and vals.strip():
            candidates.append(vals.strip())
    return any(bool(_LOOP_GUARD_RE.search(cand)) for cand in candidates)


def _extract_guard_and_outcome(raw_rule: dict[str, Any]) -> tuple[str, str]:
    guard: str | None = None
    saw_guard_key = False
    own_guards = raw_rule.get("own_guards")
    if isinstance(own_guards, (list, tuple)):
        saw_guard_key = True
        joined = _join_and_guards(own_guards)
        if joined:
            guard = joined
    if guard is None and raw_rule.get("is_default"):
        guard = "<default/fallback>"
    if guard is None:
        guards = raw_rule.get("guards")
        if isinstance(guards, (list, tuple)):
            saw_guard_key = True
            joined = _join_and_guards(guards)
            if joined:
                guard = joined
        elif isinstance(guards, str):
            saw_guard_key = True
            if guards.strip():
                guard = guards.strip()
    if guard is None:
        for key in ("guard", "condition", "when", "predicate", "if"):
            if key in raw_rule:
                val = raw_rule.get(key)
                if isinstance(val, str):
                    saw_guard_key = True
                    if val.strip():
                        guard = val.strip()
                    break

    outcome = None
    for key in ("outcome", "requiredOutcome", "effect", "postcondition", "then", "return", "action"):
        val = raw_rule.get(key)
        if val is not None and str(val).strip():
            outcome = _format_outcome(val) if isinstance(val, dict) else str(val).strip()
            break

    text = str(raw_rule.get("text") or "").strip()
    if text and (guard is None or outcome is None):
        match = _UNDER_TEXT_RE.match(text)
        if match:
            guard = guard or match.group(1).strip()
            outcome = outcome or match.group(2).strip()
        elif outcome is None:
            outcome = text

    if guard is not None:
        final_guard = _normalize_guard_str(guard)
    elif saw_guard_key:
        final_guard = "<default/fallback>"
    else:
        final_guard = "<unspecified guard>"

    return final_guard, outcome or "<see expected outcome>"


def _normalize_rules(normalized_spec: Any) -> list[dict[str, Any]]:
    if normalized_spec is None:
        raw_rules: list[Any] = []
    elif isinstance(normalized_spec, dict):
        raw_rules = list(
            normalized_spec.get("rules")
            or normalized_spec.get("branches")
            or normalized_spec.get("clauses")
            or []
        )
    elif isinstance(normalized_spec, (list, tuple)):
        raw_rules = list(normalized_spec)
    else:
        raw_rules = []

    norm: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_rules):
        if not isinstance(item, dict):
            continue
        rule_num = _extract_rule_number(item, idx + 1)
        priority_raw = item.get("priority", idx + 1)
        priority = int(priority_raw) if isinstance(priority_raw, (int, float)) else (idx + 1)
        all_lines, ret_lines = _extract_line_set(item)
        guard, outcome = _extract_guard_and_outcome(item)
        precedence = str(item.get("precedence") or "").strip()
        rule_kind = str(item.get("rule_kind") or item.get("kind") or "").strip().lower()
        cfg_kind = str(item.get("cfg_kind") or "").strip().lower()
        if not cfg_kind:
            if _has_loop_guard(item, guard):
                cfg_kind = "loop_branch"
            elif rule_kind in ("branch_effect", "sequential_check"):
                cfg_kind = rule_kind
            else:
                cfg_kind = "mutex_branch"
        is_default = bool(item.get("is_default")) or guard == "<default/fallback>"
        is_declarative = bool(
            rule_kind not in ("assign", "effect")
            and guard != "<unspecified guard>"
            and outcome != "<see expected outcome>"
        )
        norm.append(
            {
                "rule_num": rule_num,
                "priority": priority,
                "order": idx,
                "lines": all_lines,
                "return_lines": ret_lines,
                "guard": guard,
                "outcome": outcome,
                "precedence": precedence,
                "kind": rule_kind,
                "cfg_kind": cfg_kind,
                "cfg_chain_id": item.get("cfg_chain_id"),
                "is_default": is_default,
                "is_declarative": is_declarative,
            }
        )
    norm.sort(key=lambda r: (r["priority"], r["order"], r["rule_num"]))
    return norm


def _outcome_matches_expected(rule_outcome: str, expected: Any) -> int:
    """Return 1 when ``rule_outcome`` closely matches ``expected`` (for same-line tie-breaking)."""
    out = rule_outcome.strip()
    if not out or expected is None:
        return 0
    if isinstance(expected, dict):
        if "exception" in expected:
            exc_name = str(expected.get("exception") or "").strip()
            if exc_name and re.search(rf"\b{re.escape(exc_name)}\b", out):
                return 1
            return 0
        if "value" in expected:
            val = expected["value"]
            expr = out[len("return ") :].strip() if out.startswith("return ") else out
            candidates = {repr(val), _format_json(val)}
            if isinstance(val, str):
                candidates.update({f"'{val}'", f'"{val}"'})
            elif isinstance(val, bool):
                candidates.add("true" if val else "false")
            elif val is None:
                candidates.update({"None", "null", "nil", "undefined"})
            return 1 if expr in candidates else 0
    return 0


def _match_rule_index(mismatch: dict[str, Any], norm_rules: list[dict[str, Any]]) -> int | None:
    if not norm_rules:
        return None

    for key in ("ruleNumber", "rule_number", "ruleIndex", "ruleId"):
        explicit = mismatch.get(key)
        if explicit is not None:
            target_num = (
                explicit
                if isinstance(explicit, int)
                else int(_RULE_NUM_RE.search(str(explicit)).group(1))
                if _RULE_NUM_RE.search(str(explicit))
                else None
            )
            if target_num is not None:
                for pos, rule in enumerate(norm_rules):
                    if rule["rule_num"] == target_num:
                        return pos

    ret_line = mismatch.get("returnLine")
    ret_int = ret_line if isinstance(ret_line, int) else None
    trace_lines = {int(ln) for ln in (mismatch.get("ruleLines") or []) if isinstance(ln, int)}

    best_pos: int | None = None
    best_score: tuple[int, ...] = (0, 0, 0, -(10**6), 0, 0, -1, -(10**6), 0)
    for pos, rule in enumerate(norm_rules):
        ret_exact = 1 if (ret_int is not None and ret_int in rule["return_lines"]) else 0
        span_ret = 1 if (ret_int is not None and ret_int in rule["lines"]) else 0
        overlap = trace_lines & rule["lines"]
        overlap_count = len(overlap)
        latest_line = max(overlap) if overlap else -1
        if ret_exact == 0 and span_ret == 0 and overlap_count == 0:
            continue
        is_nondefault = 1 if rule["guard"] != "<default/fallback>" and (ret_exact or overlap_count) else 0
        in_rule_return = 1 if (ret_exact or span_ret) else 0
        narrow_span = -len(rule["lines"]) if rule["lines"] else -(10**6)
        outcome_match = _outcome_matches_expected(rule["outcome"], mismatch.get("expected"))
        score = (
            is_nondefault,
            ret_exact,
            span_ret,
            narrow_span if in_rule_return else 0,
            outcome_match,
            overlap_count,
            latest_line,
            narrow_span,
            -pos,
        )
        if score > best_score:
            best_score = score
            best_pos = pos
    return best_pos


def _clip_guard(guard: str, limit: int = 90) -> str:
    return guard if len(guard) <= limit else guard[: limit - 3] + "..."


def _mutex_neighbors(pos: int, norm_rules: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return contiguous mutually-exclusive predecessors/successors for ``norm_rules[pos]``."""
    rule = norm_rules[pos]
    chain_id = rule.get("cfg_chain_id")
    if chain_id is not None:
        higher = [
            r
            for r in norm_rules[:pos]
            if r.get("cfg_chain_id") == chain_id and r.get("cfg_kind") == "mutex_branch"
        ]
        lower = [
            r
            for r in norm_rules[pos + 1 :]
            if r.get("cfg_chain_id") == chain_id and r.get("cfg_kind") == "mutex_branch"
        ]
        return higher, lower

    higher: list[dict[str, Any]] = []
    for idx in range(pos - 1, -1, -1):
        cand = norm_rules[idx]
        if cand.get("cfg_kind") != "mutex_branch":
            break
        higher.append(cand)
    higher.reverse()

    lower: list[dict[str, Any]] = []
    for idx in range(pos + 1, len(norm_rules)):
        cand = norm_rules[idx]
        if cand.get("cfg_kind") != "mutex_branch":
            break
        lower.append(cand)
    return higher, lower


def _format_precedence_constraint(pos: int, norm_rules: list[dict[str, Any]]) -> str:
    if len(norm_rules) <= 1:
        return ""
    rule = norm_rules[pos]
    cfg_kind = rule.get("cfg_kind") or "mutex_branch"
    parts: list[str] = [rule["precedence"]] if rule["precedence"] else []

    if cfg_kind == "loop_branch":
        parts.append(
            "[LOOP_BRANCH] Branch evaluated per iteration inside loop; "
            "do not treat as a mutually exclusive if/elif branch with outside rules"
        )
        return "; ".join(parts) + "."

    if cfg_kind == "branch_effect":
        parts.append(
            "[SEQUENTIAL_CHECK] Additive branch effect (sequential check executed conditionally "
            "alongside other matching branches; do not treat as mutually exclusive with unrelated prior checks "
            "or convert into mutually exclusive if/elif)"
        )
        return "; ".join(parts) + "."

    if cfg_kind == "sequential_check":
        parts.append(
            "[SEQUENTIAL_CHECK] Sequential check executed conditionally; "
            "do not treat as mutually exclusive with unrelated prior checks"
        )
        return "; ".join(parts) + "."

    higher, lower = _mutex_neighbors(pos, norm_rules)
    if not higher and not lower:
        parts.append(
            "[SEQUENTIAL_CHECK] Sequential check executed conditionally; "
            "do not treat as mutually exclusive with unrelated prior checks"
        )
        return "; ".join(parts) + "."

    if higher:
        prev = higher[-1]
        parts.append(
            f"[MUTEX_ELIF] Applies only after higher-priority Rule #{prev['rule_num']} "
            f"(guard: {_clip_guard(prev['guard'])}) does not match (evaluated only after earlier elif guards fail)"
        )
    elif lower:
        parts.append("[MUTEX_ELIF] Highest-priority rule in chain (evaluated before all subsequent rules)")

    if lower:
        nxt = lower[0]
        parts.append(
            f"must take precedence over lower-priority Rule #{nxt['rule_num']} (guard: {_clip_guard(nxt['guard'])})"
        )
    elif higher:
        parts.append("lowest-priority / fallback rule")

    return "; ".join(parts) + "." if parts else ""


def _select_diverse_mismatches(
    mismatches: list[dict[str, Any]],
    norm_rules: list[dict[str, Any]],
    limit: int,
    rotation_offset: int = 0,
) -> list[tuple[dict[str, Any], int | None]]:
    ordered = list(mismatches)
    if rotation_offset > 0 and len(ordered) > limit:
        shift = rotation_offset % len(ordered)
        ordered = ordered[shift:] + ordered[:shift]
    mapped = [(item, _match_rule_index(item, norm_rules)) for item in ordered]
    selected: list[tuple[dict[str, Any], int | None]] = []
    seen_indices: set[int] = set()
    seen_rules: set[int | None] = set()

    for idx, pair in enumerate(mapped):
        if len(selected) >= limit:
            break
        _, rule_pos = pair
        if rule_pos not in seen_rules:
            selected.append(pair)
            seen_indices.add(idx)
            seen_rules.add(rule_pos)

    for idx, pair in enumerate(mapped):
        if len(selected) >= limit:
            break
        if idx not in seen_indices:
            selected.append(pair)
    return selected


def _extract_original_branch_snippet(
    original_source: str | None,
    item: dict[str, Any],
    max_lines: int = 3,
) -> str:
    """Return a concise original-code slice for the executed branch of a mismatch."""
    if not original_source:
        return ""
    src_lines = original_source.splitlines()
    n_lines = len(src_lines)
    ret_line = item.get("returnLine")
    ret_int = ret_line if isinstance(ret_line, int) and 1 <= ret_line <= n_lines else None
    rule_lines = sorted(
        {
            int(ln)
            for ln in (item.get("ruleLines") or [])
            if isinstance(ln, int) and 1 <= ln <= n_lines
        }
    )
    picked: list[int] = []
    if ret_int is not None:
        nearby = [ln for ln in rule_lines if 0 < (ret_int - ln) <= 12]
        if nearby:
            for ln in nearby[-(max_lines - 1) :]:
                if src_lines[ln - 1].strip():
                    picked.append(ln)
        if ret_int not in picked and src_lines[ret_int - 1].strip():
            picked.append(ret_int)
    elif rule_lines:
        for ln in rule_lines[-max_lines:]:
            if src_lines[ln - 1].strip():
                picked.append(ln)
    if not picked:
        return ""
    parts = [f"L{ln}: {src_lines[ln - 1].strip()}" for ln in picked[:max_lines]]
    snippet = " | ".join(parts)
    return snippet if len(snippet) <= 190 else snippet[:187] + "..."


def _describe_mismatch_delta(expected: Any, actual: Any) -> str:
    exp_exc = isinstance(expected, dict) and ("exception" in expected)
    act_exc = isinstance(actual, dict) and ("exception" in actual)
    if exp_exc and not act_exc:
        return "missing expected exception"
    if not exp_exc and act_exc:
        return "unexpected exception raised instead of normal return"
    if exp_exc and act_exc:
        if expected.get("exception") != actual.get("exception"):
            return f"wrong exception type (expected {expected.get('exception')}, got {actual.get('exception')})"
        return "wrong exception message"
    return ""


def _py_find_entry_node(tree: ast.AST, entry_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    parts = [p.strip() for p in str(entry_name).split(".") if p.strip()]
    if not parts:
        return None
    body: list[ast.stmt] = getattr(tree, "body", [])
    cur_cls: ast.ClassDef | None = None
    for depth, name in enumerate(parts):
        if depth < len(parts) - 1:
            cur_cls = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == name), None)
            if cur_cls is None:
                return None
            body = cur_cls.body
        else:
            fn = next(
                (n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name),
                None,
            )
            if fn is not None:
                return fn
    if len(parts) == 1:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == parts[0]:
                return node
    return None


def _py_unparse_clip(node: ast.AST, limit: int = 56) -> str:
    try:
        txt = ast.unparse(node).replace("\n", " ").strip()
    except Exception:
        txt = "<expr>"
    return txt if len(txt) <= limit else txt[: limit - 3] + "..."


def _py_nesting_chains(
    stmts: list[ast.stmt],
    prefix: tuple[str, ...] = (),
) -> list[tuple[int, int, tuple[str, ...]]]:
    """Return ``(max_depth, if_depth, chain_labels)`` for control-flow paths in ``stmts``."""
    chains: list[tuple[int, int, tuple[str, ...]]] = []
    cur_if = sum(1 for lbl in prefix if ": if " in lbl or ": elif " in lbl or ": try" in lbl or ": match " in lbl)
    if prefix:
        chains.append((len(prefix), cur_if, prefix))

    for st in stmts:
        if isinstance(st, ast.If):
            cur: ast.If = st
            is_elif = False
            while True:
                tag = "elif" if is_elif else "if"
                lbl = f"L{cur.lineno}: {tag} {_py_unparse_clip(cur.test, 46)}"
                chains.extend(_py_nesting_chains(cur.body, prefix + (lbl,)))
                if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                    cur = cur.orelse[0]
                    is_elif = True
                elif cur.orelse:
                    ol_line = getattr(cur.orelse[0], "lineno", cur.lineno)
                    chains.extend(_py_nesting_chains(cur.orelse, prefix + (f"L{ol_line}: else",)))
                    break
                else:
                    break
        elif isinstance(st, (ast.For, ast.AsyncFor)):
            lbl = f"L{st.lineno}: for {_py_unparse_clip(st.target, 28)} in ..."
            chains.extend(_py_nesting_chains(st.body, prefix + (lbl,)))
        elif isinstance(st, ast.While):
            lbl = f"L{st.lineno}: while {_py_unparse_clip(st.test, 42)}"
            chains.extend(_py_nesting_chains(st.body, prefix + (lbl,)))
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            lbl = f"L{st.lineno}: with ..."
            chains.extend(_py_nesting_chains(st.body, prefix + (lbl,)))
        elif isinstance(st, ast.Try):
            chains.extend(_py_nesting_chains(st.body, prefix + (f"L{st.lineno}: try",)))
            for h in st.handlers:
                chains.extend(_py_nesting_chains(h.body, prefix + (f"L{h.lineno}: except",)))
        elif isinstance(st, ast.Match):
            for c in st.cases:
                ln = c.body[0].lineno if c.body else st.lineno
                chains.extend(_py_nesting_chains(c.body, prefix + (f"L{ln}: match case",)))
    return chains


def _localize_python_structural(
    task: dict[str, Any],
    reason: str,
    candidate_src: str,
    refactor_kind: str,
) -> list[str]:
    low = reason.lower()
    entry = str(task.get("entry") or "<entry>")
    target = str(task.get("target") or "<target>")
    dest = str(task.get("destination") or "<destination>")
    is_noop = "no source changes" in low or "unchanged" in low or "noop" in low
    prefix: list[str] = []
    if is_noop:
        prefix.append(
            f"Action required: your last edit left '{entry}' unchanged. Apply a concrete refactoring edit now:"
        )

    try:
        tree = ast.parse(candidate_src)
    except SyntaxError:
        return prefix
    fn_node = _py_find_entry_node(tree, entry)
    if fn_node is None:
        return prefix

    chain_cap = 2 if is_noop else 6
    branch_cap = 4 if is_noop else 8

    if (
        "declarative rule table" in low
        or "rule-table" in low
        or refactor_kind == "declarative_rule_table"
    ):
        m_rt = re.search(
            r"before=(\d+),\s*entry_after=(\d+)\s*\[need<=(\d+)\],\s*after_total=(\d+)\s*\[need<=(\d+)\]",
            reason,
        )
        if m_rt:
            rt_target = (
                f"before={m_rt.group(1)}; entry_after={m_rt.group(2)} (need<={m_rt.group(3)}), "
                f"after_total={m_rt.group(4)} (need<={m_rt.group(5)})"
            )
        else:
            rt_target = (
                "reduce entry `if`/`elif` count to <= min(before - 2, max(3, ceil(0.65*before))) "
                "and total across entry + helpers to <= before - 1"
            )
        out = prefix + [
            f"Structural Localization (declarative rule-table refactoring of '{entry}'; {rt_target}):"
        ]
        if "missing declarative rule-table" in low:
            out.append(
                f"  - Container/evaluator missing: define a >=3-entry rule list/tuple/dict (e.g., ordered (predicate, handler/value) rules) "
                f"and evaluate it via a loop, comprehension, `next`, or lookup rather than imperative `if/elif` blocks."
            )
        else:
            out.append(
                f"  Fix hint: Replace imperative `if/elif` chains inside '{entry}' (and helpers) with an ordered rule table/mapping evaluated by a compact loop/lookup, "
                f"preserving exact rule precedence and exceptions."
            )
        return out

    if (
        "guard normalization" in low
        or "guard algebra" in low
        or refactor_kind == "normalize_guard_algebra"
    ):
        chains = _py_nesting_chains(fn_node.body)
        out = prefix + [
            f"Structural Localization (guard algebra normalization of '{entry}'):"
        ]
        m_dep = re.search(r"ifNestingDepth\s+(\d+)->(\d+)", reason)
        if m_dep:
            out.append(
                f"  - Nesting: current ifNestingDepth {m_dep.group(1)}->{m_dep.group(2)}; "
                "require ifNestingDepth <= 2 and strictly reduced (outer `for`/`try` loops do not penalize ifNestingDepth)."
            )
        m_alg = re.search(
            r"branches\s+(\d+)->(\d+)\s*\[need<=(\d+)\],\s*ifDepth\s+(\d+)->(\d+),\s*decisions\s+(\d+)->(\d+)",
            reason,
        )
        if m_alg:
            out.append(
                f"  - Simplification: branches {m_alg.group(1)}->{m_alg.group(2)} (no bloat, need <= {m_alg.group(3)}), "
                f"ifDepth {m_alg.group(4)}->{m_alg.group(5)}, decisions {m_alg.group(6)}->{m_alg.group(7)}."
            )
        if chains:
            deepest = sorted(chains, key=lambda c: (-c[1], -c[0]))[:3]
            for d_max, d_if, lbls in deepest:
                out.append("  - Chain: " + " -> ".join(lbls) + f" [max={d_max}, if={d_if}]")
        out.append(
            f"  Fix hint: Flatten nested `if` blocks to ifNestingDepth <= 2 with early-return guards without increasing "
            f"total branches across '{entry}' + helpers (and simplify conditions or drop nesting by >= 2 where applicable)."
        )
        return out

    if (
        "nesting depth" in low
        or "ifnestingdepth" in low
        or refactor_kind in ("guard_clauses", "flatten_nested_conditionals")
    ):
        chains = _py_nesting_chains(fn_node.body)
        if chains:
            if_focused = "ifnestingdepth" in low or refactor_kind == "guard_clauses"
            peak = max(c[1] for c in chains) if if_focused else max(c[0] for c in chains)
            deepest = [c for c in chains if (c[1] if if_focused else c[0]) == peak]
            if not if_focused:
                peak_if = max(c[1] for c in chains)
                if peak_if >= 2:
                    deepest.extend(c for c in chains if c[1] == peak_if and c not in deepest)
            deepest.sort(key=(lambda c: (-c[1], -c[0])) if if_focused else (lambda c: (-c[0], -c[1])))
            unique: list[tuple[int, int, tuple[str, ...]]] = []
            seen_labels: set[tuple[str, ...]] = set()
            for item in deepest:
                if item[2] not in seen_labels:
                    seen_labels.add(item[2])
                    unique.append(item)
                if len(unique) >= chain_cap:
                    break
            depth_kind = "if-depth" if if_focused else "max-depth"
            out = prefix + [
                f"Structural Localization (ALL {len(unique)} peak nesting chain(s) in '{entry}', {depth_kind}={peak}):"
            ]
            for d_max, d_if, lbls in unique:
                out.append("  - " + " -> ".join(lbls) + f" [max={d_max}, if={d_if}]")
            out.append(
                f"  Fix hint: Flatten EVERY peak chain listed above via early `return`/`continue` guards, negated/simplified boolean conditions, "
                f"or by extracting an inner loop/conditional block into a small helper OUTSIDE '{entry}' "
                f"(note: an `if` inside `else:` adds +1 if-nesting depth) so max or if-nesting depth strictly drops (nested if-depth <= 1)."
            )
            return out

    if "sufficiently consolidated" in low or "branches not consolidated" in low or refactor_kind == "consolidate_dispatch":
        branches: list[str] = []
        stack: list[ast.AST] = list(fn_node.body)
        visited: set[int] = set()
        while stack:
            node = stack.pop(0)
            if id(node) in visited:
                continue
            visited.add(id(node))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.If):
                branches.append(f"L{node.lineno}: if {_py_unparse_clip(node.test, 48)}")
            elif isinstance(node, ast.IfExp):
                branches.append(f"L{node.lineno}: ternary {_py_unparse_clip(node.test, 42)}")
            stack = list(ast.iter_child_nodes(node)) + stack
        m_cd = re.search(r"before=(\d+),\s*after=(\d+)(?:,\s*required\s*<=(\d+))?", reason)
        if m_cd and m_cd.group(3):
            target_desc = f"reduce explicit `if`/`elif` branch count to <= {m_cd.group(3)} (currently {m_cd.group(2)})"
        elif m_cd:
            b0 = int(m_cd.group(1))
            target_desc = (
                f"reduce explicit `if`/`elif` count to <= {max(0, b0 - 2)} "
                f"(or <= {max(0, b0 - 1)} using a dict/lookup table, loop, or helper)"
            )
        else:
            target_desc = "reduce explicit `if`/`elif` branch count by >= 2"
        if branches or prefix:
            shown = branches[:branch_cap]
            extra = f" (+{len(branches) - len(shown)} more)" if len(branches) > len(shown) else ""
            out = prefix + [
                f"Structural Localization ({len(branches)} explicit conditional branch(es) remain in '{entry}'; {target_desc}):"
            ]
            if shown:
                out.append("  - " + " | ".join(shown) + extra)
            out.append(
                f"  Fix hint: Each `if` and `elif` counts as 1 branch. Replace value/predicate chains with a dict/tuple lookup table, "
                f"data loop, or top-level/class-level helper OUTSIDE '{entry}' (never nested inside '{entry}')."
            )
            return out

    if (
        "sibling module" in low
        or "relocat" in low
        or "copies the original structure" in low
        or refactor_kind == "relocate_shared_module"
    ):
        dest_stem = dest.rsplit("/", 1)[-1].removesuffix(".py")
        target_short = target.split(".")[-1] if target not in ("", "<target>") else "_relocated_helper"
        out = prefix + [
            f"Structural Localization (cross-module relocation '{entry}' in '{source}' -> '{target_short}' in '{dest}'):"
        ]
        if "import" in low or "invoke any relocated function" in low:
            out.append(
                f"  Fix hint: Create sibling module '{dest}' (via {{\"path\": \"{dest}\", \"action\": \"create\", \"code\": \"...\"}}) "
                f"defining '{target_short}(...)', import 'from .{dest_stem} import {target_short}' in '{source}', "
                f"and delegate to '{target_short}(...)' from '{entry}'."
            )
        elif "copies the original structure" in low:
            out.append(
                f"  Fix hint: Inside '{dest}', simplify '{target_short}' structurally (consolidate conditional branches >=2 "
                "into a lookup table/mapping/loop, flatten nesting depth >=1, or split into >=2 cohesive helpers) rather than verbatim copy-paste."
            )
        else:
            out.append(
                f"  Fix hint: Delegate >=40% (>=3) decision nodes out of '{entry}' in '{source}' into a simplified '{target_short}' inside '{dest}'."
            )
        return out

    if (
        "multi-stage" in low
        or ">=2 non-trivial" in low
        or refactor_kind == "decompose_multistage"
    ):
        out = prefix + [
            f"Structural Localization (multi-stage decomposition of '{entry}' in '{dest}'):"
        ]
        out.append(
            f"  Fix hint: Extract at least TWO cohesive, non-trivial named helper functions/methods OUTSIDE '{entry}' in '{dest}' "
            f"(each >=3 statements or >=2 decision nodes, at least one containing conditional branching) and invoke them cleanly from '{entry}' "
            f"so '{entry}' reduces decision nodes by >=40% (>=3) AND strictly reduces nesting depth by >=1."
        )
        return out

    if (
        "helper" in low
        or "pass-through" in low
        or "caller complexity" in low
        or "simplify control flow" in low
        or "not found" in low
        or "decision logic" in low
        or refactor_kind in ("extract_helper", "extract_decompose_helper")
    ):
        fn_lines = max(1, (getattr(fn_node, "end_lineno", fn_node.lineno) or fn_node.lineno) - fn_node.lineno + 1)
        max_subblock_lines = max(2, int(fn_lines * 0.75))
        blocks: list[tuple[int, int, int, str]] = []
        for st in fn_node.body:
            if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)):
                end_ln = getattr(st, "end_lineno", st.lineno) or st.lineno
                span = end_ln - st.lineno + 1
                if span >= max_subblock_lines:
                    continue
                decs = sum(
                    isinstance(x, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.Match))
                    for x in ast.walk(st)
                )
                blocks.append((decs, span, st.lineno, f"L{st.lineno}..L{end_ln}"))
        blocks.sort(reverse=True)
        out = prefix + [
            f"Structural Localization (helper decomposition for '{entry}' -> '{target}' in '{dest}'):"
        ]
        if blocks:
            best = ", ".join(f"{b[3]} ({b[0]} decision(s), {b[1]} line(s))" for b in blocks[:2])
            out.append(f"  - Candidate focused sub-block(s) inside '{entry}' (<75% of body): {best}.")
        m_ex = re.search(r"branches before=(\d+),\s*after=(\d+);\s*stmts before=(\d+),\s*after=(\d+)", reason)
        if m_ex:
            b0, s0 = int(m_ex.group(1)), int(m_ex.group(3))
            out.append(
                f"  - Exact target for '{entry}': caller branches <= {max(0, b0 - 2)} OR caller stmts <= {int(s0 * 0.8)}."
            )
        entry_short = entry.split(".")[-1]
        if target not in ("", "<target>") and "." in target:
            cls_name, helper_short = target.rsplit(".", 1)
            if helper_short != entry_short:
                out.append(
                    f"  Fix hint: Define method 'def {helper_short}(self, ...):' INSIDE 'class {cls_name}' in '{dest}' "
                    f"(via {{\"path\": \"{dest}\", \"symbol\": \"{entry}\", \"action\": \"insert_before\", \"code\": \"def {helper_short}(self, ...): ...\"}}) "
                    f"AND update '{entry}' (via \"replace\") to call 'self.{helper_short}(...)' while keeping remaining steps in '{entry}'."
                )
            else:
                out.append(
                    f"  Fix hint: Define the extracted helper OUTSIDE '{entry}' (NEVER nested inside '{entry}') and call it from '{entry}'."
                )
        elif target not in ("", "<target>") and target.split(".")[-1] != entry_short:
            helper_short = target.split(".")[-1]
            out.append(
                f"  Fix hint: Define top-level 'def {helper_short}(...):' in '{dest}' "
                f"(via {{\"path\": \"{dest}\", \"symbol\": \"{entry}\", \"action\": \"insert_before\", \"code\": \"def {helper_short}(...): ...\"}}) "
                f"AND update '{entry}' (via \"replace\") to call '{helper_short}(...)' while keeping remaining steps in '{entry}' (NOT a 1-line wrapper)."
            )
        else:
            out.append(
                f"  Fix hint: Define the extracted helper at module/class scope OUTSIDE '{entry}' (NEVER nested inside '{entry}', "
                f"because nested `def` still counts toward caller stmts/branches) and keep non-trivial control flow cleanly split."
            )
        return out

    return prefix


def _brace_block_opens(lines: list[str], idx: int, after_lead: str) -> bool:
    rem_opens = after_lead.count("{")
    rem_closes = after_lead.count("}")
    if rem_opens > rem_closes:
        return True
    if rem_opens == 0 and idx + 1 < len(lines):
        nxt = lines[idx + 1].strip()
        if nxt.startswith("{"):
            return True
    return False


def _localize_brace_lang_structural(
    task: dict[str, Any],
    reason: str,
    candidate_src: str,
    refactor_kind: str,
) -> list[str]:
    low = reason.lower()
    entry = str(task.get("entry") or "<entry>")
    prefix: list[str] = []
    if "noop" in low or "unchanged" in low:
        prefix.append(
            f"CRITICAL: Your previous edit left '{entry}' unchanged (no-op rejected). "
            f"You MUST modify '{entry}' using the concrete structural target below:"
        )

    lines = candidate_src.splitlines()
    short = entry.split(".")[-1]
    start_idx = 0
    fn_pat = re.compile(rf"\b{re.escape(short)}\s*\(")
    for idx, ln in enumerate(lines):
        if (fn_pat.search(ln) and "{" in ln) or (fn_pat.search(ln) and idx + 1 < len(lines) and "{" in lines[idx + 1]):
            start_idx = idx
            break

    brace_depth = 0
    entered = False
    if_stack: list[tuple[int, str]] = []  # (brace_level_at_open, label)
    all_ifs: list[str] = []
    best_chains: list[list[str]] = []
    block_stack: list[tuple[int, int, str]] = []  # (brace_level_at_open, start_line, label)
    top_blocks: list[tuple[int, int, str]] = []  # (lines_span, start_line, desc)

    for idx in range(start_idx, len(lines)):
        ln = lines[idx]
        lineno = idx + 1
        stripped = ln.strip()
        lead_match = re.match(r"^(\s*\}+)(.*)$", stripped)
        if lead_match:
            lead_closes = lead_match.group(1).count("}")
            brace_depth -= lead_closes
            while if_stack and brace_depth <= if_stack[-1][0]:
                if_stack.pop()
            while block_stack and brace_depth <= block_stack[-1][0]:
                _, b_start, b_lbl = block_stack.pop()
                top_blocks.append((lineno - b_start + 1, b_start, f"L{b_start}..L{lineno} ({b_lbl})"))
            after_lead = lead_match.group(2).strip()
        else:
            after_lead = stripped

        opens = ln.count("{")
        rem_opens = after_lead.count("{")
        rem_closes = after_lead.count("}")
        if opens > 0:
            entered = True

        block_opens = _brace_block_opens(lines, idx, after_lead)
        if entered and brace_depth == 1 and block_opens:
            blk_m = re.match(r"^(if|for|while|switch|try)\b", after_lead)
            if blk_m:
                block_stack.append((brace_depth, lineno, after_lead[:48]))

        else_if_m = re.match(r"^else\s+if\s*\(?(.*)", after_lead)
        plain_if_m = re.match(r"^if\s*\(?(.*)", after_lead) if not else_if_m else None
        plain_else_m = re.match(r"^else\b", after_lead) if not else_if_m else None

        if entered and (else_if_m or plain_if_m):
            all_ifs.append(f"L{lineno}: {after_lead[:56]}")
            if plain_if_m and block_opens:
                if_stack.append((brace_depth, f"L{lineno}: {after_lead[:52]}"))
                if len(if_stack) >= 2:
                    best_chains.append([item[1] for item in if_stack])
            elif else_if_m and block_opens:
                # Sibling else-if shares the same enclosing level; replace same-level entry if present
                while if_stack and if_stack[-1][0] >= brace_depth:
                    if_stack.pop()
                if_stack.append((brace_depth, f"L{lineno}: {after_lead[:52]}"))
                if len(if_stack) >= 2:
                    best_chains.append([item[1] for item in if_stack])
        elif entered and plain_else_m and block_opens:
            while if_stack and if_stack[-1][0] >= brace_depth:
                if_stack.pop()
            if_stack.append((brace_depth, f"L{lineno}: else {{...}}"))

        brace_depth += rem_opens - rem_closes
        while if_stack and brace_depth <= if_stack[-1][0]:
            if_stack.pop()
        while block_stack and brace_depth <= block_stack[-1][0]:
            _, b_start, b_lbl = block_stack.pop()
            top_blocks.append((lineno - b_start + 1, b_start, f"L{b_start}..L{lineno} ({b_lbl})"))
        if entered and brace_depth <= 0 and idx > start_idx:
            break

    if "ifnestingdepth" in low or "nesting depth" in low or refactor_kind == "guard_clauses":
        if best_chains:
            peak_len = max(len(ch) for ch in best_chains)
            unique_chains: list[list[str]] = []
            seen_ch: set[tuple[str, ...]] = set()
            for ch in sorted(best_chains, key=len, reverse=True):
                key = tuple(ch)
                if key not in seen_ch and len(ch) >= max(2, peak_len - 1):
                    seen_ch.add(key)
                    unique_chains.append(ch)
                if len(unique_chains) >= 6:
                    break
            out = prefix + [f"Structural Localization (ALL {len(unique_chains)} nested `if` chain(s) inside '{entry}'):"]
            for ch in unique_chains:
                out.append("  - " + " -> ".join(ch) + f" [if-depth {len(ch)}]")
            out.append(
                "  Fix hint: Flatten ALL listed chains using early-return / `continue` guard clauses or an extracted top-level helper "
                "(including `if` nested inside `else { ... }`) so `ifNestingDepth` strictly drops."
            )
            return out
        if all_ifs or prefix:
            out = prefix + [f"Structural Localization (conditional branches inside '{entry}'):"]
            if all_ifs:
                out.append("  - " + " | ".join(all_ifs[:8]))
            out.append("  Fix hint: Flatten nested conditional blocks via early-return / `continue` guard clauses so `ifNestingDepth` strictly drops.")
            return out
    if "consolidated" in low or "ifcount" in low or refactor_kind == "consolidate_dispatch":
        m_cd = re.search(r"ifCount before=(\d+),\s*after=(\d+)", reason)
        if m_cd:
            b0, a0 = int(m_cd.group(1)), int(m_cd.group(2))
            tgt = f"target: ifCount <= {max(0, b0 - 2)} (or <= {max(0, b0 - 1)} with switch/map/lookup/helper; currently {a0})"
        else:
            tgt = "target: explicit `if` count drops by >= 2 (or >= 1 with switch/map/lookup/helper)"
        if all_ifs or prefix:
            out = prefix + [f"Structural Localization ({len(all_ifs)} conditional branch(es) remain in '{entry}'; {tgt}):"]
            if all_ifs:
                out.append("  - " + " | ".join(all_ifs[:8]))
            out.append(
                f"  Fix hint: Consolidate branches into a switch/map/table/lookup or a named top-level/class helper OUTSIDE '{entry}'."
            )
            return out
    if "helper" in low or "caller complexity" in low or refactor_kind == "extract_helper":
        out = prefix + [f"Structural Localization (extract helper from '{entry}'):"]
        if top_blocks:
            top_blocks.sort(reverse=True)
            out.append("  - Candidate cohesive block(s) inside caller: " + ", ".join(b[2] for b in top_blocks[:2]))
        m_ex = re.search(r"branches before=(\d+),\s*after=(\d+);\s*stmts before=(\d+),\s*after=(\d+)", reason)
        if m_ex:
            b0, s0 = int(m_ex.group(1)), int(m_ex.group(3))
            out.append(
                f"  - Exact target for '{entry}': caller branches <= {max(0, b0 - 2)} OR caller stmts <= {int(s0 * 0.8)}."
            )
        out.append(
            f"  Fix hint: Define a NEW named helper function/method at top-level/module/class scope OUTSIDE '{entry}' "
            f"(NEVER nested inside '{entry}', and NEVER an anonymous closure/lambda) encapsulating one cohesive block (from {len(all_ifs)} branch(es)) "
            f"and call it directly from '{entry}' so caller stmts drop >= 20% or branches drop >= 2."
        )
        return out
    return prefix


def _localize_structural_failure(
    task: dict[str, Any],
    evidence: dict[str, Any],
    candidate_files: dict[str, str] | None,
    candidate_source: str | None,
    language: str,
    refactor_kind: str,
) -> list[str]:
    if evidence.get("structure") is not False:
        return []
    reason = str(evidence.get("structureReason") or "").strip()
    src = candidate_source
    if src is None and candidate_files:
        src = candidate_files.get(str(task.get("source") or ""))
    if not src:
        return []
    lang = str(language or "python").strip().lower()
    if lang in ("python", "py"):
        return _localize_python_structural(task, reason, src, refactor_kind)
    return _localize_brace_lang_structural(task, reason, src, refactor_kind)


def _infer_failure_mode_tag(item: dict[str, Any], rule: dict[str, Any] | None) -> str:
    """Classify a behavioral mismatch into a concise CFG failure-mode tag."""
    if rule is None or rule.get("guard") == "<default/fallback>":
        return "MISSING_CASE"
    ret_line = item.get("returnLine")
    ret_int = ret_line if isinstance(ret_line, int) else None
    trace_lines = {int(ln) for ln in (item.get("ruleLines") or []) if isinstance(ln, int)}
    rule_lines: set[int] = rule.get("lines") or set()
    ret_lines: set[int] = rule.get("return_lines") or set()

    if rule.get("kind") == "branch_effect" or rule.get("cfg_kind") == "branch_effect":
        if rule_lines and not (trace_lines & rule_lines) and (ret_int is None or ret_int not in rule_lines):
            return "NOT_ENTERED"
        return "WRONG_EFFECT_ORDER"

    if ret_int is not None and ret_lines:
        if ret_int in ret_lines:
            return "WRONG_BRANCH_GUARD"
        if not (ret_lines & trace_lines):
            return "NOT_ENTERED"
    if rule_lines and not (trace_lines & rule_lines) and (ret_int is None or ret_int not in rule_lines):
        return "NOT_ENTERED"
    return "WRONG_BRANCH_GUARD"


def format_rollback_delta_feedback(
    kept_summary: str,
    rejected_reason: str,
    next_feedback: str,
) -> str:
    """Format a 3-part rollback delta prompt section after discarding a regressive edit."""
    kept_txt = str(kept_summary or "").strip() or "Restored previous best structurally valid candidate."
    rejected_txt = str(rejected_reason or "").strip() or "Last attempt regressed verification checks."
    next_txt = str(next_feedback or "").strip() or "No remaining behavioral mismatches reported."
    return (
        f"[Kept Best State]\n{kept_txt}\n\n"
        f"[Why Last Attempt Was Rejected]\n{rejected_txt}\n\n"
        f"[Remaining Behavioral Fixes Needed]\n{next_txt}"
    )


def format_rule_level_feedback(
    task: dict[str, Any],
    evidence: dict[str, Any],
    normalized_spec: Any,
    *,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    candidate_files: dict[str, str] | None = None,
    candidate_source: str | None = None,
    language: str = "python",
    refactor_kind: str = "",
    include_structural_localization: bool = True,
    original_source: str | None = None,
    stagnant_round: int = 0,
) -> str:
    """Format structural diagnostics and Agile-SOFL rule-attributed feedback."""
    lines = _format_common_failures(task, evidence)
    if include_structural_localization:
        lines.extend(
            _localize_structural_failure(
                task,
                evidence,
                candidate_files=candidate_files,
                candidate_source=candidate_source,
                language=language or str(task.get("language") or "python"),
                refactor_kind=refactor_kind or str(task.get("category") or task.get("refactorKind") or ""),
            )
        )
    # Strict structural-first gating: resolve structural defects without behavioral distraction first.
    if evidence.get("structure") is False:
        return "\n".join(lines)

    mismatches = list(evidence.get("mismatches") or [])
    if not mismatches:
        return "\n".join(lines)

    norm_rules = _normalize_rules(normalized_spec)
    # Collapse repeated identical runtime exceptions across checks to keep root-cause focus crisp.
    uniform_exc_sig: tuple[str, str] | None = None
    exc_sigs = []
    for item in mismatches:
        act_obj = item.get("actual")
        if isinstance(act_obj, dict) and act_obj.get("exception"):
            exc_sigs.append((str(act_obj.get("exception") or ""), str(act_obj.get("message") or "")))
    if len(mismatches) >= 2 and len(exc_sigs) == len(mismatches) and len(set(exc_sigs)) == 1:
        uniform_exc_sig = exc_sigs[0]
        exc_cls, exc_msg = uniform_exc_sig
        exc_desc = f"{exc_cls}({exc_msg!r})" if exc_msg else exc_cls
        lines.append(
            f"Runtime error root cause: all {len(mismatches)} checked inputs raised {exc_desc}. "
            "Fix this runtime error cleanly before tuning branch conditions."
        )

    limit = 1 if (evidence.get("structure") is False or uniform_exc_sig is not None) else max(1, max_mismatches)
    rot = (stagnant_round * limit) if stagnant_round > 0 else 0
    selected = _select_diverse_mismatches(mismatches, norm_rules, limit, rotation_offset=rot)

    if stagnant_round > 0:
        lines.append(
            f"Mismatch count has remained stagnant ({len(mismatches)} failing check(s)); "
            "compare every guard, operator, exception type/message, and boundary condition against the original branch lines below."
        )

    for idx, (item, rule_pos) in enumerate(selected, start=1):
        inp_str = _format_json(item.get("input"))
        exp_str = _format_outcome(item.get("expected"))
        act_str = _format_outcome(item.get("actual"))
        delta_note = _describe_mismatch_delta(item.get("expected"), item.get("actual"))
        delta_part = f" | Delta: {delta_note}" if delta_note else ""
        orig_slice = _extract_original_branch_snippet(original_source, item)
        orig_line = f"\n  Original branch: {orig_slice}" if orig_slice else ""

        if (
            rule_pos is not None
            and norm_rules[rule_pos].get("is_declarative", True)
            and norm_rules[rule_pos].get("guard") != "<default/fallback>"
        ):
            rule = norm_rules[rule_pos]
            mode_tag = _infer_failure_mode_tag(item, rule)
            rule_label = f"Rule #{rule['rule_num']}"
            guard_str = rule["guard"]
            req_str = rule["outcome"]
            prec_str = _format_precedence_constraint(rule_pos, norm_rules)
            prec_part = f" | Precedence: {prec_str}" if prec_str else ""
            lines.append(
                f"Behavioral mismatch {idx} (Violated Agile-SOFL {rule_label} [{mode_tag}]):\n"
                f"  Input: {inp_str} | Expected: {exp_str} | Observed: {act_str}{delta_part}\n"
                f"  Violated {rule_label} ({guard_str} -> {req_str}){prec_part}{orig_line}"
            )
        else:
            mode_tag = _infer_failure_mode_tag(item, norm_rules[rule_pos] if rule_pos is not None else None)
            lines.append(
                f"Behavioral mismatch {idx}: Input {inp_str} -> expected {exp_str}; observed {act_str}. "
                f"[{mode_tag}]{delta_part}{orig_line}"
            )

    omitted = len(mismatches) - len(selected)
    if omitted > 0:
        lines.append(f"... and {omitted} additional failing input(s) omitted.")
    lines.append(
        "Anti-overfitting directive: Patch ONLY your current structurally-valid refactored code "
        "(keeping any extracted helpers, cross-module delegation, or dispatch tables intact) to fix the general conditional/precedence logic "
        "for the violated rule(s) above; do NOT hardcode input values, add single-value special cases, or revert to unrefactored code."
    )
    return "\n".join(lines)
