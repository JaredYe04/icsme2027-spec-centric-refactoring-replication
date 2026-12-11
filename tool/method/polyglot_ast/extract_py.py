"""Python AST rule and complexity extractor for polyglot_ast."""

from __future__ import annotations

import ast
from typing import Any


def _is_outer_parenthesized(expr: str) -> bool:
    """Return True if ``expr`` is wrapped by a single matching outer ``(...)`` pair."""
    s = expr.strip()
    if not (s.startswith("(") and s.endswith(")")):
        return False
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(s):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(s) - 1:
                return False
    return depth == 0


def _has_top_level_disjunction(expr: str) -> bool:
    """Return True if ``expr`` has a top-level ``||`` or ``or`` outside quotes/brackets."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    n = len(expr)
    idx = 0
    while idx < n:
        ch = expr[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            idx += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif depth == 0:
            if expr.startswith("||", idx):
                return True
            if expr.startswith("or", idx):
                prev_ch = expr[idx - 1] if idx > 0 else ""
                next_ch = expr[idx + 2] if idx + 2 < n else ""
                if (
                    (not prev_ch or (not prev_ch.isalnum() and prev_ch not in ("_", ".")))
                    and (not next_ch or (not next_ch.isalnum() and next_ch != "_"))
                ):
                    return True
        idx += 1
    return False


def _wrap_disjunction(cond: str) -> str:
    """Parenthesize a guard containing top-level ``or``/``||`` without double-wrapping."""
    s = cond.strip()
    if _has_top_level_disjunction(s) and not _is_outer_parenthesized(s):
        return f"({s})"
    return s


def _negate(cond: str) -> str:
    return f"!({cond})"


def _join_guards(guards: list[str]) -> str:
    if not guards:
        return "default"
    if len(guards) == 1:
        return guards[0]
    return " && ".join(_wrap_disjunction(g) for g in guards)


def _find_entry_node(tree: ast.Module, entry_name: str) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Locate a function or Class.method AST node inside a Python module."""
    funcs: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    funcs.append((f"{node.name}.{member.name}", member))

    if not funcs:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs.append((node.name, node))

    if not funcs:
        raise ValueError("No function or method found in Python source.")

    if not entry_name:
        return funcs[0]

    for qualified, fn_node in funcs:
        if qualified == entry_name or fn_node.name == entry_name:
            return qualified, fn_node

    raise ValueError(f"Entry '{entry_name}' not found in Python source.")


def _bool_short_circuits(expr: ast.AST | None) -> int:
    if expr is None:
        return 0
    extra = 0
    for sub in ast.walk(expr):
        if isinstance(sub, ast.BoolOp) and len(sub.values) > 1:
            extra += len(sub.values) - 1
    return extra


class _PyMethodAnalyzer:
    """Walks a Python function AST to compute complexity, depth, and guarded rules."""

    def __init__(self) -> None:
        self.decisions = 0
        self.bool_branches = 0
        self.max_depth = 0
        self.rules: list[dict[str, Any]] = []

    def analyze(self, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
        self._walk_stmts(fn_node.body, guards=[], depth=0)
        return {
            "decisions": self.decisions,
            "complexity": 1 + self.decisions + self.bool_branches,
            "maxNestingDepth": self.max_depth,
            "rules": self.rules,
        }

    def _enter_depth(self, depth: int) -> None:
        if depth > self.max_depth:
            self.max_depth = depth

    def _emit(self, guards: list[str], action: str, line: int) -> None:
        self.rules.append({"when": _join_guards(guards), "action": action, "line": line})

    def _scan_expr_ternaries(self, expr: ast.AST | None, guards: list[str], depth: int) -> None:
        if expr is None:
            return
        for node in ast.walk(expr):
            if isinstance(node, ast.IfExp):
                self.decisions += 1
                self.bool_branches += _bool_short_circuits(node.test)
                self._enter_depth(depth + 1)
                cond = ast.unparse(node.test)
                self._emit([*guards, cond], ast.unparse(node.body), node.lineno)
                self._emit([*guards, _negate(cond)], ast.unparse(node.orelse), node.lineno)

    def _walk_branch_stmts(
        self,
        stmts: list[ast.stmt],
        guards: list[str],
        depth: int,
    ) -> None:
        before = len(self.rules)
        self._walk_stmts(stmts, guards, depth)
        if len(self.rules) == before and stmts:
            first = stmts[0]
            self._emit(guards, ast.unparse(first), first.lineno)

    def _walk_stmts(self, stmts: list[ast.stmt], guards: list[str], depth: int) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                self._walk_if(stmt, guards, depth, is_elif=False)
            elif isinstance(stmt, ast.Match):
                self._walk_match(stmt, guards, depth)
            elif isinstance(stmt, ast.Try):
                self._walk_try(stmt, guards, depth)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                self._walk_for(stmt, guards, depth)
            elif isinstance(stmt, ast.While):
                self._walk_while(stmt, guards, depth)
            elif isinstance(stmt, ast.With):
                self._enter_depth(depth + 1)
                self._walk_stmts(stmt.body, guards, depth + 1)
            elif isinstance(stmt, ast.Return):
                if isinstance(stmt.value, ast.IfExp):
                    self.decisions += 1
                    self.bool_branches += _bool_short_circuits(stmt.value.test)
                    self._enter_depth(depth + 1)
                    cond = ast.unparse(stmt.value.test)
                    self._emit([*guards, cond], f"return {ast.unparse(stmt.value.body)}", stmt.lineno)
                    self._emit(
                        [*guards, _negate(cond)],
                        f"return {ast.unparse(stmt.value.orelse)}",
                        stmt.lineno,
                    )
                else:
                    self._scan_expr_ternaries(stmt.value, guards, depth)
                    self._emit(guards, ast.unparse(stmt), stmt.lineno)
            elif isinstance(stmt, ast.Raise):
                self._emit(guards, ast.unparse(stmt), stmt.lineno)
            elif isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)):
                value = getattr(stmt, "value", None)
                self._scan_expr_ternaries(value, guards, depth)

    def _walk_if(
        self,
        stmt: ast.If,
        guards: list[str],
        depth: int,
        is_elif: bool,
    ) -> None:
        self.decisions += 1
        self.bool_branches += _bool_short_circuits(stmt.test)
        next_depth = depth if is_elif else depth + 1
        self._enter_depth(next_depth)

        cond = ast.unparse(stmt.test)
        self._walk_branch_stmts(stmt.body, [*guards, cond], next_depth)

        if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
            self._walk_if(stmt.orelse[0], [*guards, _negate(cond)], next_depth, is_elif=True)
        elif stmt.orelse:
            self._walk_branch_stmts(stmt.orelse, [*guards, _negate(cond)], next_depth)

    def _walk_match(self, stmt: ast.Match, guards: list[str], depth: int) -> None:
        next_depth = depth + 1
        self._enter_depth(next_depth)
        subject = ast.unparse(stmt.subject)
        for case in stmt.cases:
            is_wildcard = isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None and case.pattern.name is None
            if not is_wildcard or case.guard is not None:
                self.decisions += 1
            self.bool_branches += _bool_short_circuits(case.guard)
            pattern_str = "_" if is_wildcard else ast.unparse(case.pattern)
            case_guard = f"match {subject} case {pattern_str}"
            if case.guard is not None:
                case_guard += f" if {ast.unparse(case.guard)}"
            self._walk_branch_stmts(case.body, [*guards, case_guard], next_depth)

    def _walk_try(self, stmt: ast.Try, guards: list[str], depth: int) -> None:
        next_depth = depth + 1
        self._enter_depth(next_depth)
        self._walk_stmts(stmt.body, [*guards, "try"], next_depth)
        for handler in stmt.handlers:
            self.decisions += 1
            exc_type = ast.unparse(handler.type) if handler.type is not None else "Exception"
            self._walk_branch_stmts(handler.body, [*guards, f"except {exc_type}"], next_depth)
        if stmt.orelse:
            self._walk_branch_stmts(stmt.orelse, [*guards, "try-else"], next_depth)
        if stmt.finalbody:
            self._walk_stmts(stmt.finalbody, [*guards, "finally"], next_depth)

    def _walk_for(
        self,
        stmt: ast.For | ast.AsyncFor,
        guards: list[str],
        depth: int,
    ) -> None:
        self.decisions += 1
        next_depth = depth + 1
        self._enter_depth(next_depth)
        loop_guard = f"for {ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}"
        self._walk_branch_stmts(stmt.body, [*guards, loop_guard], next_depth)
        if stmt.orelse:
            self._walk_branch_stmts(stmt.orelse, [*guards, f"after {loop_guard}"], next_depth)

    def _walk_while(self, stmt: ast.While, guards: list[str], depth: int) -> None:
        self.decisions += 1
        self.bool_branches += _bool_short_circuits(stmt.test)
        next_depth = depth + 1
        self._enter_depth(next_depth)
        loop_guard = f"while {ast.unparse(stmt.test)}"
        self._walk_branch_stmts(stmt.body, [*guards, loop_guard], next_depth)
        if stmt.orelse:
            self._walk_branch_stmts(stmt.orelse, [*guards, _negate(loop_guard)], next_depth)


def extract_python_rules(source_text: str, entry_name: str = "") -> dict[str, Any]:
    """Extract cyclomatic complexity, decision count, nesting depth, and rules from Python source."""
    tree = ast.parse(source_text)
    resolved_entry, fn_node = _find_entry_node(tree, entry_name)
    metrics = _PyMethodAnalyzer().analyze(fn_node)
    return {
        "entry": resolved_entry,
        "cyclomaticComplexity": metrics["complexity"],
        "decisionCount": metrics["decisions"],
        "maxNestingDepth": metrics["maxNestingDepth"],
        "rules": metrics["rules"],
    }
