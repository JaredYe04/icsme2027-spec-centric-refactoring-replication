"""AST-based ordered guarded rule extractor and normalizer for Python callables.

Recovers ordered guarded behavior rules from Python source text without executing
untrusted code, simplifies guard predicates, prunes noisy intermediate
assignments, tags boundary operators/exceptions, and formats a concise
Behavior Contract for refactoring prompts and specification-guided probing.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from tool.method.polyglot_ast.extract_py import _wrap_disjunction


def _join_and_guards(guards: list[str] | tuple[str, ...]) -> str:
    """Join guard clauses with ``and``, parenthesizing any top-level disjunction."""
    cleaned = [str(g).strip() for g in guards if str(g).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    return " and ".join(_wrap_disjunction(g) for g in cleaned)

BOUNDARY_OPERATORS: tuple[str, ...] = (
    "<",
    "<=",
    ">",
    ">=",
    "==",
    "!=",
    "in",
    "startswith",
    "endswith",
    "isinstance",
)

_CMPOP_MAP: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.In: "in",
    ast.NotIn: "in",
}

_EDGE_TAG_PATTERNS: tuple[tuple[str, str], ...] = (
    ("none_check", "None"),
    ("empty_str", '""'),
    ("empty_str", "''"),
    ("empty_list", "[]"),
    ("empty_dict", "{}"),
    ("len_check", "len("),
)


class _DoubleNotSimplifier(ast.NodeTransformer):
    """Recursively eliminate double boolean negations ``not (not x)``."""

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.UnaryOp):
            if isinstance(node.operand.op, ast.Not):
                return self.visit(node.operand.operand)
        return node


def _is_overload_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _find_in_body(
    body: list[ast.stmt],
    name: str,
    want_callable: bool,
) -> ast.AST | None:
    matches: list[ast.AST] = []
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == name:
            if not _is_overload_stub(stmt):
                matches.append(stmt)
        elif not want_callable and isinstance(stmt, ast.ClassDef) and stmt.name == name:
            matches.append(stmt)
    if matches:
        return matches[-1]
    return None


def locate_entry_node(
    source_text: str,
    entry_name: str,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, bool]:
    """Locate ``Func``, ``Class.method``, or ``Outer.Inner.method`` AST node.

    Returns ``(fn_node, is_bound_method)``.
    """
    tree = ast.parse(source_text)
    parts = [part for part in entry_name.split(".") if part]
    if not parts:
        raise ValueError("entry_name must be a non-empty identifier path")

    current_body: list[ast.stmt] = tree.body
    parent_is_class = False
    for idx, part in enumerate(parts):
        is_last = idx == len(parts) - 1
        found = _find_in_body(current_body, part, want_callable=is_last)
        if found is None and is_last:
            # Allow intermediate function scopes if named identically
            found = _find_in_body(current_body, part, want_callable=False)
        if found is None:
            raise ValueError(f"Callable entry {entry_name!r} not found in source")
        if is_last:
            if not isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raise ValueError(f"Entry {entry_name!r} is not a function or method")
            is_static = any(
                (isinstance(d, ast.Name) and d.id == "staticmethod")
                or (isinstance(d, ast.Attribute) and d.attr == "staticmethod")
                for d in found.decorator_list
            )
            return found, (parent_is_class and not is_static)
        if not isinstance(found, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            raise ValueError(f"Intermediate scope {part!r} in {entry_name!r} has no body")
        parent_is_class = isinstance(found, ast.ClassDef)
        current_body = found.body

    raise ValueError(f"Callable entry {entry_name!r} not found in source")


def extract_callable_signature(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    is_bound_method: bool,
) -> dict[str, Any]:
    """Extract parameter names, defaults, and annotations from a function AST node."""
    pos_args = list(fn_node.args.posonlyargs) + list(fn_node.args.args)
    if is_bound_method and pos_args and pos_args[0].arg in ("self", "cls"):
        pos_args = pos_args[1:]

    kw_args = list(fn_node.args.kwonlyargs)
    all_args = pos_args + kw_args

    defaults_map: dict[str, Any] = {}
    num_pos_defaults = len(fn_node.args.defaults)
    if num_pos_defaults > 0:
        for arg_node, default_node in zip(pos_args[-num_pos_defaults:], fn_node.args.defaults):
            defaults_map[arg_node.arg] = _safe_literal_eval(default_node)
    for arg_node, default_node in zip(kw_args, fn_node.args.kw_defaults):
        if default_node is not None:
            defaults_map[arg_node.arg] = _safe_literal_eval(default_node)

    annotations: dict[str, str] = {}
    for arg_node in all_args:
        if arg_node.annotation is not None:
            annotations[arg_node.arg] = ast.unparse(arg_node.annotation)

    return {
        "params": [a.arg for a in all_args],
        "defaults": defaults_map,
        "annotations": annotations,
    }


def _safe_literal_eval(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return ast.unparse(node)


def _expr_to_str(node: ast.AST | None) -> str:
    if node is None:
        return "None"
    return ast.unparse(node)


def _detect_boolops(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    found: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.BoolOp):
            op_name = "and" if isinstance(child.op, ast.And) else "or"
            if op_name not in found:
                found.append(op_name)
    return found


def _collect_names(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    names: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id not in names:
            names.append(child.id)
    return names


def _always_terminates(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.If):
            if stmt.orelse and _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                return True
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            if _always_terminates(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if _always_terminates(stmt.finalbody):
                return True
            if _always_terminates(stmt.body) and all(_always_terminates(h.body) for h in stmt.handlers):
                return True
        elif isinstance(stmt, ast.Match):
            if stmt.cases:
                last_pat = stmt.cases[-1].pattern
                is_wild = (
                    isinstance(last_pat, ast.MatchAs)
                    and last_pat.pattern is None
                    and stmt.cases[-1].guard is None
                )
                if is_wild and all(_always_terminates(c.body) for c in stmt.cases):
                    return True
    return False


def _fallthrough_guards(if_stmt: ast.If) -> tuple[str, ...] | None:
    """Return negated guards for statements following an early-exiting ``if``."""
    if not _always_terminates(if_stmt.body):
        return None
    neg_cond = f"not ({_expr_to_str(if_stmt.test)})"
    if not if_stmt.orelse:
        return (neg_cond,)
    if len(if_stmt.orelse) == 1 and isinstance(if_stmt.orelse[0], ast.If):
        sub = _fallthrough_guards(if_stmt.orelse[0])
        if sub is not None:
            return (neg_cond,) + sub
        return None
    if not _always_terminates(if_stmt.orelse):
        return (neg_cond,)
    return None


def _extract_raise_info(exc_node: ast.AST | None) -> tuple[str, str]:
    if exc_node is None:
        return ("Exception", "re-raise")
    detail = _expr_to_str(exc_node)
    if isinstance(exc_node, ast.Call):
        exc_type = _expr_to_str(exc_node.func)
    elif isinstance(exc_node, ast.Name):
        exc_type = exc_node.id
    elif isinstance(exc_node, ast.Attribute):
        exc_type = detail
    else:
        exc_type = detail
    return (exc_type, detail)


def _match_case_guard(subject: ast.AST, pattern: ast.pattern) -> tuple[str | None, bool]:
    subj_str = _expr_to_str(subject)
    if isinstance(pattern, ast.MatchAs):
        if pattern.pattern is None:
            return (None, True)
        return _match_case_guard(subject, pattern.pattern)
    if isinstance(pattern, ast.MatchValue):
        return (f"{subj_str} == {_expr_to_str(pattern.value)}", False)
    if isinstance(pattern, ast.MatchSingleton):
        return (f"{subj_str} is {pattern.value!r}", False)
    if isinstance(pattern, ast.MatchOr):
        parts: list[str] = []
        for sub_pat in pattern.patterns:
            sub_guard, sub_wild = _match_case_guard(subject, sub_pat)
            if sub_wild:
                return (None, True)
            if sub_guard:
                parts.append(sub_guard)
        return (" or ".join(parts) if parts else None, False)
    return (f"match({subj_str}, {ast.unparse(pattern)})", False)


def _emit_ifexp_rules(
    expr: ast.AST,
    guards: tuple[str, ...],
    own_guards: tuple[str, ...],
    lineno: int,
    kind: str,
    target: str | None,
    out_rules: list[dict[str, Any]],
    chain_id: int | None = None,
) -> None:
    """Recursively decompose ternary ``IfExp`` expressions into guarded branches."""
    if isinstance(expr, ast.IfExp):
        cond_str = _expr_to_str(expr.test)
        _emit_ifexp_rules(
            expr.body,
            guards + (cond_str,),
            own_guards + (cond_str,),
            lineno,
            kind,
            target,
            out_rules,
            chain_id=chain_id,
        )
        _emit_ifexp_rules(
            expr.orelse,
            guards + (f"not ({cond_str})",),
            own_guards,
            lineno,
            kind,
            target,
            out_rules,
            chain_id=chain_id,
        )
        return

    val_str = _expr_to_str(expr)
    bare_var = expr.id if isinstance(expr, ast.Name) else None
    outcome = f"return {val_str}" if kind == "return" else f"{target} = {val_str}"
    out_rules.append(
        {
            "line": lineno,
            "guards": list(guards),
            "own_guards": list(own_guards),
            "kind": kind,
            "target": target,
            "value_expr": val_str,
            "bare_return_var": bare_var if kind == "return" else None,
            "exception_type": None,
            "outcome": outcome,
            "used_names": _collect_names(expr),
            "is_else": False,
            "cfg_chain_id": chain_id,
        }
    )


def _traverse_if(
    stmt: ast.If,
    guards: tuple[str, ...],
    own_guards: tuple[str, ...],
    out_rules: list[dict[str, Any]],
    chain_id: int | None = None,
    chain_gen: list[int] | None = None,
) -> None:
    cond_str = _expr_to_str(stmt.test)
    _traverse_block(
        stmt.body,
        guards + (cond_str,),
        own_guards + (cond_str,),
        out_rules,
        is_else=False,
        chain_id=chain_id,
        chain_gen=chain_gen,
    )
    if not stmt.orelse:
        return
    neg_cond = f"not ({cond_str})"
    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
        _traverse_if(
            stmt.orelse[0],
            guards + (neg_cond,),
            own_guards,
            out_rules,
            chain_id=chain_id,
            chain_gen=chain_gen,
        )
    else:
        _traverse_block(
            stmt.orelse,
            guards + (neg_cond,),
            own_guards,
            out_rules,
            is_else=True,
            chain_id=chain_id,
            chain_gen=chain_gen,
        )


def _traverse_block(
    stmts: list[ast.stmt],
    guards: tuple[str, ...],
    own_guards: tuple[str, ...],
    out_rules: list[dict[str, Any]],
    is_else: bool = False,
    chain_id: int | None = None,
    chain_gen: list[int] | None = None,
) -> None:
    cur_guards = guards
    cur_own = own_guards
    cur_is_else = is_else
    active_chain_id = chain_id
    if chain_gen is None:
        chain_gen = [0]

    for idx, stmt in enumerate(stmts):
        # Skip docstring at start of function/block
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue

        if isinstance(stmt, ast.If):
            if active_chain_id is None:
                chain_gen[0] += 1
                active_chain_id = chain_gen[0]
            _traverse_if(
                stmt,
                cur_guards,
                cur_own,
                out_rules,
                chain_id=active_chain_id,
                chain_gen=chain_gen,
            )
            fallthrough = _fallthrough_guards(stmt)
            if fallthrough is not None:
                cur_guards = cur_guards + fallthrough
                cur_is_else = True
            elif stmt.orelse and _always_terminates(stmt.body) and _always_terminates(stmt.orelse):
                break
            else:
                active_chain_id = None
            continue

        if isinstance(stmt, ast.Match):
            chain_gen[0] += 1
            match_chain_id = chain_gen[0]
            neg_prev: list[str] = []
            for case in stmt.cases:
                pat_cond, is_wild = _match_case_guard(stmt.subject, case.pattern)
                case_guards = cur_guards + tuple(neg_prev)
                case_own = cur_own
                if pat_cond:
                    case_guards = case_guards + (pat_cond,)
                    case_own = case_own + (pat_cond,)
                if case.guard is not None:
                    g_str = _expr_to_str(case.guard)
                    case_guards = case_guards + (g_str,)
                    case_own = case_own + (g_str,)
                _traverse_block(
                    case.body,
                    case_guards,
                    case_own,
                    out_rules,
                    is_else=(is_wild and case.guard is None),
                    chain_id=match_chain_id,
                    chain_gen=chain_gen,
                )
                if pat_cond and not is_wild:
                    neg_prev.append(f"not ({pat_cond})")
            active_chain_id = None
            continue

        if isinstance(stmt, ast.Try):
            _traverse_block(
                stmt.body,
                cur_guards,
                cur_own,
                out_rules,
                is_else=cur_is_else,
                chain_id=None,
                chain_gen=chain_gen,
            )
            for handler in stmt.handlers:
                exc_name = _expr_to_str(handler.type) if handler.type is not None else "Exception"
                exc_guard = f"except {exc_name}"
                _traverse_block(
                    handler.body,
                    cur_guards + (exc_guard,),
                    cur_own + (exc_guard,),
                    out_rules,
                    is_else=False,
                    chain_id=None,
                    chain_gen=chain_gen,
                )
            if stmt.orelse:
                _traverse_block(
                    stmt.orelse,
                    cur_guards + ("try_else",),
                    cur_own,
                    out_rules,
                    is_else=False,
                    chain_id=None,
                    chain_gen=chain_gen,
                )
            if stmt.finalbody:
                _traverse_block(
                    stmt.finalbody,
                    cur_guards + ("finally",),
                    cur_own,
                    out_rules,
                    is_else=False,
                    chain_id=None,
                    chain_gen=chain_gen,
                )
            active_chain_id = None
            continue

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            iter_str = _expr_to_str(stmt.iter)
            loop_guard = f"for {_expr_to_str(stmt.target)} in {iter_str}"
            _traverse_block(
                stmt.body,
                cur_guards + (loop_guard,),
                cur_own + (loop_guard,),
                out_rules,
                is_else=False,
                chain_id=None,
                chain_gen=chain_gen,
            )
            if stmt.orelse:
                else_guard = f"loop_else({iter_str})"
                _traverse_block(
                    stmt.orelse,
                    cur_guards + (else_guard,),
                    cur_own,
                    out_rules,
                    is_else=True,
                    chain_id=None,
                    chain_gen=chain_gen,
                )
            active_chain_id = None
            continue

        if isinstance(stmt, ast.While):
            test_str = _expr_to_str(stmt.test)
            loop_guard = f"while {test_str}"
            _traverse_block(
                stmt.body,
                cur_guards + (loop_guard,),
                cur_own + (loop_guard,),
                out_rules,
                is_else=False,
                chain_id=None,
                chain_gen=chain_gen,
            )
            if stmt.orelse:
                _traverse_block(
                    stmt.orelse,
                    cur_guards + (f"not ({test_str})",),
                    cur_own,
                    out_rules,
                    is_else=True,
                    chain_id=None,
                    chain_gen=chain_gen,
                )
            active_chain_id = None
            continue

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            ctx_guard = "with " + ", ".join(_expr_to_str(item.context_expr) for item in stmt.items)
            _traverse_block(
                stmt.body,
                cur_guards + (ctx_guard,),
                cur_own + (ctx_guard,),
                out_rules,
                is_else=cur_is_else,
                chain_id=None,
                chain_gen=chain_gen,
            )
            active_chain_id = None
            continue

        if isinstance(stmt, ast.Return):
            if isinstance(stmt.value, ast.IfExp):
                if active_chain_id is None:
                    chain_gen[0] += 1
                    ifexp_chain_id = chain_gen[0]
                else:
                    ifexp_chain_id = active_chain_id
                _emit_ifexp_rules(
                    stmt.value,
                    cur_guards,
                    cur_own,
                    stmt.lineno,
                    kind="return",
                    target=None,
                    out_rules=out_rules,
                    chain_id=ifexp_chain_id,
                )
            else:
                val_str = _expr_to_str(stmt.value)
                bare_var = stmt.value.id if isinstance(stmt.value, ast.Name) else None
                out_rules.append(
                    {
                        "line": stmt.lineno,
                        "guards": list(cur_guards),
                        "own_guards": list(cur_own),
                        "kind": "return",
                        "target": None,
                        "value_expr": val_str,
                        "bare_return_var": bare_var,
                        "exception_type": None,
                        "outcome": f"return {val_str}",
                        "used_names": _collect_names(stmt.value),
                        "is_else": cur_is_else,
                        "cfg_chain_id": active_chain_id,
                    }
                )
            active_chain_id = None
            continue

        if isinstance(stmt, ast.Raise):
            exc_type, exc_detail = _extract_raise_info(stmt.exc)
            bare_var = stmt.exc.id if isinstance(stmt.exc, ast.Name) else None
            out_rules.append(
                {
                    "line": stmt.lineno,
                    "guards": list(cur_guards),
                    "own_guards": list(cur_own),
                    "kind": "raise",
                    "target": None,
                    "value_expr": exc_detail,
                    "bare_return_var": bare_var,
                    "exception_type": exc_type,
                    "outcome": f"raises {exc_detail}",
                    "used_names": _collect_names(stmt.exc),
                    "is_else": cur_is_else,
                    "cfg_chain_id": active_chain_id,
                }
            )
            active_chain_id = None
            continue

        active_chain_id = None

        if isinstance(stmt, ast.Assign):
            target_str = ", ".join(_expr_to_str(t) for t in stmt.targets)
            if isinstance(stmt.value, ast.IfExp):
                _emit_ifexp_rules(
                    stmt.value,
                    cur_guards,
                    cur_own,
                    stmt.lineno,
                    kind="assign",
                    target=target_str,
                    out_rules=out_rules,
                )
            else:
                val_str = _expr_to_str(stmt.value)
                out_rules.append(
                    {
                        "line": stmt.lineno,
                        "guards": list(cur_guards),
                        "own_guards": list(cur_own),
                        "kind": "assign",
                        "target": target_str,
                        "value_expr": val_str,
                        "bare_return_var": None,
                        "exception_type": None,
                        "outcome": f"{target_str} = {val_str}",
                        "used_names": _collect_names(stmt.value),
                        "is_else": cur_is_else,
                    }
                )
            continue

        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target_str = _expr_to_str(stmt.target)
            if isinstance(stmt.value, ast.IfExp):
                _emit_ifexp_rules(
                    stmt.value,
                    cur_guards,
                    cur_own,
                    stmt.lineno,
                    kind="assign",
                    target=target_str,
                    out_rules=out_rules,
                )
            else:
                val_str = _expr_to_str(stmt.value)
                out_rules.append(
                    {
                        "line": stmt.lineno,
                        "guards": list(cur_guards),
                        "own_guards": list(cur_own),
                        "kind": "assign",
                        "target": target_str,
                        "value_expr": val_str,
                        "bare_return_var": None,
                        "exception_type": None,
                        "outcome": f"{target_str} = {val_str}",
                        "used_names": _collect_names(stmt.value),
                        "is_else": cur_is_else,
                    }
                )
            continue

        if isinstance(stmt, ast.AugAssign):
            target_str = _expr_to_str(stmt.target)
            val_str = _expr_to_str(stmt.value)
            op_str = _augop_symbol(stmt.op)
            out_rules.append(
                {
                    "line": stmt.lineno,
                    "guards": list(cur_guards),
                    "own_guards": list(cur_own),
                    "kind": "assign",
                    "target": target_str,
                    "value_expr": val_str,
                    "bare_return_var": None,
                    "exception_type": None,
                    "outcome": f"{target_str} {op_str}= {val_str}",
                    "used_names": _collect_names(stmt.value),
                    "is_else": cur_is_else,
                }
            )
            continue

        if (
            cur_guards
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr
            in (
                "append",
                "extend",
                "insert",
                "update",
                "add",
                "remove",
                "pop",
                "clear",
                "setdefault",
                "discard",
            )
        ):
            recv_names = _collect_names(stmt.value.func.value)
            target_str = recv_names[0] if recv_names else _expr_to_str(stmt.value.func.value)
            out_rules.append(
                {
                    "line": stmt.lineno,
                    "guards": list(cur_guards),
                    "own_guards": list(cur_own),
                    "kind": "effect",
                    "target": target_str,
                    "value_expr": _expr_to_str(stmt.value),
                    "bare_return_var": None,
                    "exception_type": None,
                    "outcome": _expr_to_str(stmt.value),
                    "used_names": _collect_names(stmt.value),
                    "is_else": cur_is_else,
                }
            )


def _augop_symbol(op: ast.operator) -> str:
    symbols = {
        ast.Add: "+",
        ast.Sub: "-",
        ast.Mult: "*",
        ast.Div: "/",
        ast.FloorDiv: "//",
        ast.Mod: "%",
        ast.BitOr: "|",
        ast.BitAnd: "&",
        ast.BitXor: "^",
    }
    return symbols.get(type(op), "?")


def extract_ordered_rules(source_text: str, entry_name: str) -> dict[str, Any]:
    """Extract ordered guarded rules from ``entry_name`` in ``source_text`` via AST."""
    fn_node, is_bound_method = locate_entry_node(source_text, entry_name)
    sig = extract_callable_signature(fn_node, is_bound_method)
    raw_rules: list[dict[str, Any]] = []
    _traverse_block(fn_node.body, (), (), raw_rules, is_else=False)
    return {
        "entry_name": entry_name,
        "params": sig["params"],
        "defaults": sig["defaults"],
        "annotations": sig["annotations"],
        "line_range": [fn_node.lineno, getattr(fn_node, "end_lineno", fn_node.lineno)],
        "rules": raw_rules,
    }


def _strip_outer_parens(text: str) -> str:
    s = text.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def simplify_guard_expr(expr_str: str) -> str:
    """Simplify double negations ``not (not cond)`` and strip redundant parens."""
    cleaned = expr_str.strip()
    if not cleaned:
        return cleaned
    try:
        parsed = ast.parse(cleaned, mode="eval")
        simplified = _DoubleNotSimplifier().visit(parsed)
        ast.fix_missing_locations(simplified)
        return ast.unparse(simplified.body)
    except SyntaxError:
        # Handle pseudo-guards such as "except ValueError" or "not ((x))"
        pattern = re.compile(r"^not\s*\(\s*not\s*\((.+)\)\s*\)$")
        prev = None
        cur = _strip_outer_parens(cleaned)
        while prev != cur:
            prev = cur
            match = pattern.match(cur)
            if match:
                cur = _strip_outer_parens(match.group(1))
        return cur


def _extract_tags_for_expr(expr_str: str, tags: list[str], bool_ops: list[str], edge_guards: list[str]) -> None:
    for edge_name, marker in _EDGE_TAG_PATTERNS:
        if marker in expr_str and edge_name not in edge_guards:
            edge_guards.append(edge_name)
    try:
        node = ast.parse(expr_str, mode="eval").body
    except SyntaxError:
        for op in BOUNDARY_OPERATORS:
            if op in expr_str and op not in tags:
                tags.append(op)
        return

    for child in ast.walk(node):
        if isinstance(child, ast.Compare):
            for op in child.ops:
                tag = _CMPOP_MAP.get(type(op))
                if tag and tag not in tags:
                    tags.append(tag)
        elif isinstance(child, ast.Call):
            if isinstance(child.func, ast.Attribute) and child.func.attr in ("startswith", "endswith"):
                if child.func.attr not in tags:
                    tags.append(child.func.attr)
            elif isinstance(child.func, ast.Name) and child.func.id == "isinstance":
                if "isinstance" not in tags:
                    tags.append("isinstance")
                if "type_check" not in edge_guards:
                    edge_guards.append("type_check")
        elif isinstance(child, ast.BoolOp):
            op_name = "and" if isinstance(child.op, ast.And) else "or"
            if op_name not in bool_ops:
                bool_ops.append(op_name)


def _infer_bare_var_from_rule(rule: dict[str, Any]) -> str | None:
    if rule.get("bare_return_var"):
        return str(rule["bare_return_var"])
    kind = rule.get("kind")
    outcome = str(rule.get("outcome", "")).strip()
    if kind == "return" and outcome.startswith("return "):
        expr = outcome[len("return "):].strip()
        if expr.isidentifier():
            return expr
    elif kind == "raise" and outcome.startswith("raises "):
        expr = outcome[len("raises "):].strip()
        if expr.isidentifier():
            return expr
    return None


def _base_var_name(target: Any) -> str:
    s = str(target or "").strip()
    if not s:
        return ""
    for sep in (".", "["):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    return s


def _keep_assignment_rule(
    idx: int,
    rule: dict[str, Any],
    all_rules: list[dict[str, Any]],
) -> bool:
    """Keep assignments/effects targeting state returned/used later without a separate branch outcome."""
    base_target = _base_var_name(rule.get("target"))
    if not base_target or not base_target.isidentifier():
        return False

    # Keep guarded state effects/mutations on accumulator containers or self
    is_effect_or_mutation = rule.get("kind") == "effect" or "." in str(rule.get("target", "")) or "[" in str(rule.get("target", ""))
    if base_target == "self" and rule.get("simplified_guards"):
        return True

    # Look for a later return/raise referencing the variable (directly or inside an expression like "".join(buf))
    returned_later = any(
        later.get("kind") in ("return", "raise")
        and (
            _infer_bare_var_from_rule(later) == base_target
            or base_target in (later.get("used_names") or ())
        )
        for later in all_rules[idx + 1 :]
    )
    if not returned_later:
        if is_effect_or_mutation and rule.get("simplified_guards"):
            return any(
                base_target in (later.get("used_names") or ())
                for later in all_rules[idx + 1 :]
            )
        return False

    # If the exact same guard branch already has an explicit outcome (other than returning/raising target),
    # treat this assignment as a noisy intermediate computation.
    branch_key = tuple(rule.get("simplified_guards", ()))
    has_other_explicit_outcome = any(
        other_idx != idx
        and tuple(other.get("simplified_guards", ())) == branch_key
        and other.get("kind") in ("return", "raise")
        and _infer_bare_var_from_rule(other) != base_target
        and base_target not in (other.get("used_names") or ())
        for other_idx, other in enumerate(all_rules)
    )
    return not has_other_explicit_outcome


def _is_pure_negated_guard(expr_str: str) -> bool:
    try:
        node = ast.parse(expr_str, mode="eval").body
        return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    except SyntaxError:
        return expr_str.startswith("not ")


def _inline_simple_var_in_outcome(outcome: str, var_name: str, val_expr: str) -> str:
    """Substitute bare identifier ``var_name`` with ``val_expr`` inside a return/raise outcome."""
    if not var_name or not val_expr:
        return outcome
    for prefix in ("return ", "raises "):
        if outcome.startswith(prefix):
            expr_body = outcome[len(prefix) :].strip()
            try:
                val_node = ast.parse(val_expr, mode="eval").body
                out_tree = ast.parse(expr_body, mode="eval")
            except SyntaxError:
                pattern = re.compile(rf"(?<!\.)\b{re.escape(var_name)}\b(?!\s*=)")
                return prefix + pattern.sub(val_expr, expr_body)

            replaced = False

            class _VarInliner(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    nonlocal replaced
                    if node.id == var_name and isinstance(node.ctx, ast.Load):
                        replaced = True
                        return ast.copy_location(ast.parse(ast.unparse(val_node), mode="eval").body, node)
                    return node

            new_tree = _VarInliner().visit(out_tree)
            if replaced:
                ast.fix_missing_locations(new_tree)
                return prefix + ast.unparse(new_tree.body)
            return outcome
    return outcome


def normalize_rules(raw_rules: list[dict[str, Any]] | dict[str, Any], max_rules: int = 24) -> dict[str, Any]:
    """Normalize raw extracted rules into prioritized, tagged declarative contract rules."""
    if isinstance(raw_rules, dict):
        rules_list = list(raw_rules.get("rules", []))
    else:
        rules_list = list(raw_rules)

    # First pass: simplify guard expressions and preserve order
    prepped: list[dict[str, Any]] = []
    for raw in rules_list:
        raw_guards = raw.get("guards", ())
        simplified_guards: list[str] = []
        for g in raw_guards:
            sg = simplify_guard_expr(str(g))
            if sg and sg not in simplified_guards:
                simplified_guards.append(sg)

        raw_own = raw.get("own_guards")
        if raw_own is None:
            own_guards = [g for g in simplified_guards if not _is_pure_negated_guard(g)]
        else:
            own_guards = []
            for g in raw_own:
                sg = simplify_guard_expr(str(g))
                if sg and sg not in own_guards:
                    own_guards.append(sg)

        copied = dict(raw)
        copied["simplified_guards"] = simplified_guards
        copied["simplified_own_guards"] = own_guards
        prepped.append(copied)

    # Second pass (a): inline short simple-identifier bindings (e.g. `msg = '...'` -> `raises TypeError('...')`)
    # under identical simplified_guards before pruning assign/effect noise.
    for idx, rule in enumerate(prepped):
        if rule.get("kind") != "assign":
            continue
        var = str(rule.get("target") or "").strip()
        val_expr = str(rule.get("value_expr") or "").strip()
        if (
            not var.isidentifier()
            or not val_expr
            or len(val_expr) > 80
            or "\n" in val_expr
            or var in (rule.get("used_names") or ())
        ):
            continue
        guards_i = tuple(rule.get("simplified_guards") or ())
        for later in prepped[idx + 1 :]:
            if later.get("kind") in ("assign", "effect") and _base_var_name(later.get("target")) == var:
                break
            if later.get("kind") in ("return", "raise") and tuple(later.get("simplified_guards") or ()) == guards_i:
                outcome_s = str(later.get("outcome") or "")
                new_outcome = _inline_simple_var_in_outcome(outcome_s, var, val_expr)
                if new_outcome != outcome_s:
                    later["outcome"] = new_outcome
                    used = set(later.get("used_names") or ())
                    used.discard(var)
                    used.update(rule.get("used_names") or ())
                    later["used_names"] = list(used)

    # Second pass (a2): project non-loop if/elif/else return-variable assignments (e.g. `singular = ...` -> `return _match_case(..., singular)`)
    if prepped and prepped[-1].get("kind") == "return":
        final_ret = prepped[-1]
        final_outcome = str(final_ret.get("outcome") or "")
        for var in list(final_ret.get("used_names") or ()):
            if not str(var).isidentifier():
                continue
            loop_or_aug = any(
                _base_var_name(r.get("target")) == var
                and (
                    any(str(g).startswith(("for ", "while ")) for g in (r.get("simplified_guards") or ()))
                    or "+=" in str(r.get("outcome") or "")
                    or "-=" in str(r.get("outcome") or "")
                )
                for r in prepped[:-1]
            )
            if loop_or_aug:
                continue
            branch_idxs = [
                idx
                for idx, r in enumerate(prepped[:-1])
                if r.get("kind") == "assign"
                and str(r.get("target") or "").strip() == var
                and r.get("simplified_guards")
                and str(r.get("value_expr") or "").strip()
                and len(str(r.get("value_expr") or "").strip()) <= 80
                and "\n" not in str(r.get("value_expr") or "")
                and not any(str(g).startswith(("for ", "while ")) for g in (r.get("simplified_guards") or ()))
            ]
            if len(branch_idxs) < 2:
                continue
            # Only project when branch_assigns sits immediately before the final return with no
            # intervening return/raise/loop or guarded check after the dispatch chain, and final_ret
            # introduces no new guards after branch_idxs[0].
            if any(
                any(str(g).startswith(("for ", "while ")) for g in (r.get("simplified_guards") or ()))
                for r in prepped[branch_idxs[0] : -1]
            ):
                continue
            if prepped[branch_idxs[-1] + 1 : -1]:
                continue
            prefix_guards = set(prepped[branch_idxs[0]].get("simplified_guards") or ())
            if not set(final_ret.get("simplified_guards") or ()).issubset(prefix_guards):
                continue
            branch_assigns = [prepped[idx] for idx in branch_idxs]
            has_else_assign = any(bool(r.get("is_else")) for r in branch_assigns)
            init_assigns = [
                r
                for r in prepped[:-1]
                if r.get("kind") == "assign"
                and str(r.get("target") or "").strip() == var
                and not r.get("simplified_guards")
                and str(r.get("value_expr") or "").strip()
                and len(str(r.get("value_expr") or "").strip()) <= 80
            ]
            for r in branch_assigns:
                projected = _inline_simple_var_in_outcome(final_outcome, var, str(r["value_expr"]).strip())
                r["kind"] = "return"
                r["outcome"] = projected
                r["target"] = None
            if has_else_assign:
                prepped.pop()
            elif init_assigns and not final_ret.get("simplified_guards"):
                final_ret["outcome"] = _inline_simple_var_in_outcome(
                    final_outcome, var, str(init_assigns[-1]["value_expr"]).strip()
                )
            break

    # Collect tags across ALL extracted rules (including loop/internal guards) so invariant summaries stay informative
    all_tags: list[str] = []
    for rule in prepped:
        tmp_tags: list[str] = []
        tmp_bools: list[str] = []
        tmp_edges: list[str] = []
        for g in rule["simplified_guards"]:
            _extract_tags_for_expr(g, tmp_tags, tmp_bools, tmp_edges)
        outcome_s = str(rule.get("outcome", "")).strip()
        if rule.get("kind") == "raise":
            exc_type = rule.get("exception_type") or outcome_s.replace("raises ", "").split("(", 1)[0].strip() or "Exception"
            exc_tag = f"raises {exc_type}"
            if exc_tag not in tmp_tags:
                tmp_tags.append(exc_tag)
        else:
            _extract_tags_for_expr(outcome_s, tmp_tags, tmp_bools, tmp_edges)
        for t in tmp_tags:
            if t not in all_tags:
                all_tags.append(t)

    # Second pass (b): keep pure declarative return/raise rules; for single-exit functions
    # (<= 1 return/raise) or accumulator updates/effects (<= 2 return/raise rules with `effect` or `+=`/`-=`/...),
    # retain concise guarded branch effects as declarative `branch_effect` rules.
    ret_raise_rules = [r for r in prepped if r.get("kind") in ("return", "raise")]
    has_return = any(r.get("kind") == "return" for r in prepped)
    has_ret_or_raise = bool(ret_raise_rules)
    single_exit = len(ret_raise_rules) <= 1
    allow_accum_effects = len(ret_raise_rules) <= 2
    seen_effect_keys: set[tuple[tuple[str, ...], str]] = set()
    filtered: list[dict[str, Any]] = []
    for idx, rule in enumerate(prepped):
        kind = rule.get("kind")
        if kind in ("assign", "effect"):
            s_guards = rule.get("simplified_guards") or ()
            has_loop_guard = any(str(g).startswith(("while ", "for ")) for g in s_guards)
            if has_loop_guard or not s_guards:
                continue
            target_s = str(rule.get("target") or "").strip()
            outcome_s = str(rule.get("outcome") or "").strip()
            own_g = tuple(str(g) for g in (rule.get("simplified_own_guards") or ()))
            is_accum_update = kind == "effect" or any(
                op in outcome_s for op in ("+=", "-=", "*=", "|=", "&=", "^=")
            )
            if has_ret_or_raise:
                if (
                    (single_exit or (allow_accum_effects and is_accum_update))
                    and own_g
                    and outcome_s
                    and len(outcome_s) <= 90
                    and "\n" not in outcome_s
                ):
                    eff_key = (own_g, target_s)
                    if eff_key not in seen_effect_keys:
                        seen_effect_keys.add(eff_key)
                        copied_eff = dict(rule)
                        copied_eff["kind"] = "branch_effect"
                        filtered.append(copied_eff)
                continue
            # Void mutator (zero return rules): allow only guarded self.<attr> mutations
            if has_return or _base_var_name(target_s) != "self":
                continue
        filtered.append(rule)

    # Third pass: tag boundary operators, exceptions, bool_ops, edge guards on kept declarative rules
    normalized: list[dict[str, Any]] = []
    for rule in filtered:
        tags: list[str] = []
        bool_ops: list[str] = []
        edge_guards: list[str] = []
        for g in rule["simplified_guards"]:
            _extract_tags_for_expr(g, tags, bool_ops, edge_guards)
        outcome = str(rule.get("outcome", "")).strip()
        if rule.get("kind") == "raise":
            exc_type = rule.get("exception_type") or outcome.replace("raises ", "").split("(", 1)[0].strip() or "Exception"
            exc_tag = f"raises {exc_type}"
            if exc_tag not in tags:
                tags.append(exc_tag)
        else:
            _extract_tags_for_expr(outcome, tags, bool_ops, edge_guards)

        for t in tags:
            if t not in all_tags:
                all_tags.append(t)

        normalized.append(
            {
                "priority": 0,
                "label": "",
                "is_default": False,
                "line": rule.get("line"),
                "kind": rule.get("kind", "return"),
                "guards": rule["simplified_guards"],
                "own_guards": rule["simplified_own_guards"],
                "outcome": outcome,
                "exception_type": rule.get("exception_type"),
                "tags": tags,
                "bool_ops": bool_ops,
                "edge_guards": edge_guards,
                "is_else": bool(rule.get("is_else", False)),
                "cfg_chain_id": rule.get("cfg_chain_id"),
            }
        )

    # Cap at max_rules while retaining final fallback rule if present
    truncated = False
    if max_rules > 0 and len(normalized) > max_rules:
        truncated = True
        if max_rules == 1:
            normalized = normalized[:1]
        else:
            normalized = normalized[: max_rules - 1] + [normalized[-1]]

    # Assign 1-based priorities and identify Default/fallback rule
    for idx, rule in enumerate(normalized):
        priority = idx + 1
        is_last = idx == len(normalized) - 1
        is_default = bool(
            is_last
            and (
                len(rule["guards"]) == 0
                or rule["is_else"]
                or len(rule["own_guards"]) == 0
            )
        )
        rule["priority"] = priority
        rule["is_default"] = is_default
        rule["label"] = "Default" if is_default else f"Rule {priority}"

    return {
        "rules": normalized,
        "rule_count": len(normalized),
        "has_default": any(r["is_default"] for r in normalized),
        "truncated": truncated,
        "tags_summary": all_tags,
    }


def format_behavior_contract(spec: dict[str, Any], refactor_kind: str = "") -> str:
    """Render a concise, implementation-agnostic Behavioral Contract checklist."""
    all_rules = spec.get("rules", [])
    rules = [r for r in all_rules if r.get("kind") != "branch_effect"] or all_rules
    tags_summary = [str(t) for t in (spec.get("tags_summary") or ()) if str(t).strip()]
    is_dispatch = refactor_kind in ("consolidate_dispatch", "declarative_rule_table")
    if is_dispatch:
        lines = [
            "Behavioral Contract (Dispatch Rule Table — implement using a dict/tuple lookup table, mapping, or helper loop rather than an if/elif chain; preserve every rule outcome and priority order below):"
        ]
    else:
        lines = [
            "Behavioral Contract (implement the full structural refactoring requested above; "
            "do NOT mirror as if/elif branches; preserve every externally visible rule outcome and evaluation precedence below):"
        ]

    ident_counts: dict[str, int] = {}
    for rule in rules:
        if rule.get("is_default"):
            continue
        own_g = rule.get("own_guards") or []
        g_txt = _join_and_guards(own_g if own_g else (rule.get("guards") or ()))
        if g_txt.isidentifier():
            ident_counts[g_txt] = ident_counts.get(g_txt, 0) + 1
    shadowed_idents = {name for name, cnt in ident_counts.items() if cnt >= 2}

    if len(rules) <= 1:
        tags_text = ", ".join(tags_summary[:10]) if tags_summary else "exact input-output & boundary semantics"
        lines.append(f"- Observable Invariant Summary: preserve {tags_text} across all inputs and edge cases.")
        if rules:
            last_rule = rules[-1]
            own_guards = last_rule.get("own_guards") or []
            guards = own_guards if own_guards else (last_rule.get("guards") or [])
            outcome = last_rule.get("outcome", "")
            guard_text = _join_and_guards(guards)
            if guard_text:
                lines.append(f"- Final outcome (when {guard_text}): {outcome}")
            else:
                lines.append(f"- Final outcome: {outcome}")
        else:
            lines.append("- Final outcome: preserve exact return values and raised exceptions.")
        return "\n".join(lines)

    max_display = 10
    omitted_count = 0
    display_rules = list(rules)
    if len(display_rules) > max_display:
        omitted_count = len(display_rules) - max_display
        display_rules = display_rules[: max_display - 1] + [display_rules[-1]]

    shadow_stage_counts: dict[str, int] = {}
    for pos, rule in enumerate(display_rules):
        if omitted_count > 0 and pos == len(display_rules) - 1:
            lines.append(f"... (+{omitted_count} additional intermediate rules omitted; preserve all observable outcomes).")
        own_guards = rule.get("own_guards") or []
        guards = own_guards if (own_guards or rule.get("is_default")) else (rule.get("guards") or [])
        outcome = rule.get("outcome", "")
        guard_text = _join_and_guards(guards) or "<unconditional>"

        if rule.get("is_default"):
            if guards:
                lines.append(f"- Default [{guard_text}] => {outcome}")
            else:
                lines.append(f"- Default => {outcome}")
        else:
            idx_num = rule.get("priority") or (pos + 1)
            if guard_text in shadowed_idents:
                shadow_stage_counts[guard_text] = shadow_stage_counts.get(guard_text, 0) + 1
                stage_num = shadow_stage_counts[guard_text]
                rendered_guard = f"{guard_text} (stage #{stage_num}; local var '{guard_text}' updated sequentially)"
            else:
                rendered_guard = guard_text
            lines.append(f"- {idx_num}. [{rendered_guard}] => {outcome}")

    if shadowed_idents:
        names_txt = ", ".join(f"'{name}'" for name in sorted(shadowed_idents))
        tags_text = ", ".join(tags_summary[:10]) if tags_summary else "exact input-output & boundary semantics"
        lines.append(
            f"- Shadowed local assignment note: {names_txt} updated sequentially across branches; "
            f"evaluate each rule against its preceding assignment (preserve {tags_text})."
        )

    if is_dispatch and len(rules) > 1:
        lines.append(
            "- Refactoring note: Replace repeated conditional checks with a dict/tuple rule table, "
            "mapping lookup, or helper loop preserving this exact precedence."
        )

    return "\n".join(lines)


def format_invariant_brief(spec: dict[str, Any]) -> str:
    """Render a compact 3-4 line post-refactoring semantic verification checklist."""
    rules = list(spec.get("rules") or ())
    tags_summary = [str(t) for t in (spec.get("tags_summary") or ()) if str(t).strip()]
    lines = [
        "Post-Refactoring Semantic Check (apply the requested structural refactoring first; do NOT return unmodified code; then verify these invariants hold):"
    ]
    edge_tags = [t for t in tags_summary if not t.startswith("raises ")]
    exc_tags = [t for t in tags_summary if t.startswith("raises ")]

    if edge_tags:
        lines.append("- Boundary & predicate checks to preserve: " + ", ".join(edge_tags[:8]) + ".")
    else:
        lines.append("- Boundary & predicate checks to preserve: exact input-type, None/empty, and comparison boundaries.")

    outcome_parts: list[str] = list(exc_tags[:3])
    if rules and rules[-1].get("is_default"):
        outcome_parts.append(f"default => {rules[-1].get('outcome', '')}")
    if outcome_parts:
        lines.append("- Observable exceptions & fallback outcomes: " + "; ".join(outcome_parts) + ".")
    else:
        lines.append("- Observable exceptions & fallback outcomes: preserve all exact return values and raised exceptions.")

    if len(rules) >= 3:
        lines.append(
            "- Rule-precedence invariant: preserve first-match order across overlapping conditions while refactoring control flow cleanly (do NOT mirror nested if/elif chains)."
        )
    return "\n".join(lines)
