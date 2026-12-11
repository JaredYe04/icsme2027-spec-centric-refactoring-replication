"""Unified AST-anchored edit executor shared across all experimental arms.

Accepts LLM responses containing ``{"edits": [...]}`` JSON (inside or outside
markdown fences), executes symbol-level AST edits (``replace``, ``insert_after``,
``insert_before``, ``add_import``) or tolerant anchor replacements, validates
every modified Python file with ``ast.parse`` before writing to disk, and
optionally runs at most one deterministic format-repair LLM call.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
import json
from pathlib import Path
import re
import textwrap
from typing import Any

MAX_EDITS_PER_RESPONSE = 50
VALID_SYMBOL_ACTIONS = frozenset({"replace", "insert_after", "insert_before", "add_import", "create"})
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\r?\n(.*?)```", re.DOTALL)
_ENCODING_RE = re.compile(r"^#.*coding[:=]\s*[-\w.]+")


class EditValidationError(ValueError):
    """Raised when an edit response fails JSON, symbol, anchor, or AST checks."""


def _normalize_rel_path(rel_path: str) -> str:
    return Path(rel_path).as_posix().lstrip("./")


def _detect_newline(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _split_nonempty_trimmed_lines(code: str) -> list[str]:
    lines = code.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _normalize_block_indentation(code: str, target_indent: str) -> list[str]:
    """Normalize ``code`` to match ``target_indent`` while preserving inner indent."""
    lines = _split_nonempty_trimmed_lines(code)
    if not lines:
        raise EditValidationError("Edit 'code' must be a non-empty string.")
    first_indent = _leading_ws(lines[0])
    if target_indent and first_indent == target_indent:
        min_indent = min(len(_leading_ws(ln)) for ln in lines if ln.strip())
        if min_indent < len(target_indent):
            return [ln if ln.strip() else "" for ln in lines]
    dedented = textwrap.dedent("\n".join(lines))
    return [(target_indent + ln if ln.strip() else "") for ln in dedented.splitlines()]


def _decode_edits_from_text(text: str) -> list[dict[str, Any]] | None:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, idx)
        except ValueError:
            continue
        if isinstance(obj, dict) and "edits" in obj:
            edits = obj["edits"]
            if not isinstance(edits, list):
                raise EditValidationError("JSON field 'edits' must be a list.")
            return edits
    return None


def extract_edits_json(raw_answer: str) -> list[dict[str, Any]]:
    """Extract and validate the ``edits`` list from an LLM response."""
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise EditValidationError("Empty response; expected JSON object containing 'edits'.")

    edits: list[dict[str, Any]] | None = None
    for match in _FENCE_RE.finditer(raw_answer):
        edits = _decode_edits_from_text(match.group(1))
        if edits is not None:
            break
    if edits is None:
        edits = _decode_edits_from_text(raw_answer)
    if edits is None:
        raise EditValidationError("Response does not contain a valid JSON object with an 'edits' list.")
    if not (1 <= len(edits) <= MAX_EDITS_PER_RESPONSE):
        raise EditValidationError(f"'edits' must contain 1..{MAX_EDITS_PER_RESPONSE} items; got {len(edits)}.")
    for idx, item in enumerate(edits):
        if not isinstance(item, dict):
            raise EditValidationError(f"Edit item #{idx} must be a JSON object.")
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            raise EditValidationError(f"Edit item #{idx} is missing a non-empty string 'path'.")
    return edits


def _replace_tolerant(old: str, before: str, after: str, rel_path: str = "<file>") -> str:
    """Replace a unique ``before`` anchor using exact, rstrip, or strip matching."""
    if not isinstance(before, str) or not before:
        raise EditValidationError(f"Anchor 'before' in '{rel_path}' must be a non-empty string.")
    if old.count(before) == 1:
        return old.replace(before, after, 1)

    old_lines = old.splitlines(keepends=True)
    b_lines = before.splitlines()
    if not b_lines:
        raise EditValidationError(f"Anchor 'before' in '{rel_path}' must contain at least one line.")
    n = len(b_lines)

    b_rstrip = [ln.rstrip() for ln in b_lines]
    matches = [
        idx
        for idx in range(len(old_lines) - n + 1)
        if [ln.rstrip("\r\n").rstrip() for ln in old_lines[idx : idx + n]] == b_rstrip
    ]
    if len(matches) != 1:
        b_strip = [ln.strip() for ln in b_lines]
        matches = [
            idx
            for idx in range(len(old_lines) - n + 1)
            if [ln.strip() for ln in old_lines[idx : idx + n]] == b_strip
        ]
    if len(matches) != 1:
        raise EditValidationError(
            f"Anchor 'before' in '{rel_path}' matched {len(matches)} spans (expected exactly 1)."
        )

    pos = matches[0]
    newline = _detect_newline(old)
    rep = after if (after.endswith("\n") or not old_lines[pos + n - 1].endswith("\n")) else (after + newline)
    return "".join(old_lines[:pos]) + rep + "".join(old_lines[pos + n :])


def _list_qualified_symbols(tree: ast.Module) -> list[str]:
    """List top-level functions/classes and Class.method qualified symbol names."""
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(node.name)
        elif isinstance(node, ast.ClassDef):
            symbols.append(node.name)
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(f"{node.name}.{member.name}")
    return symbols


def _is_overload_stub(node: ast.AST) -> bool:
    for dec in getattr(node, "decorator_list", ()):
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _find_symbol_node(tree: ast.Module, symbol: str, rel_path: str) -> ast.AST:
    """Resolve ``FuncName``, ``ClassName.method``, or unique unqualified method name."""
    parts = [part.strip() for part in symbol.split(".") if part.strip()]
    if not parts or ".".join(parts) != symbol.strip():
        raise EditValidationError(f"Invalid symbol specifier '{symbol}' for '{rel_path}'.")

    container: list[ast.stmt] = tree.body
    def_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    for depth, name in enumerate(parts):
        is_last = depth == len(parts) - 1
        target_types = def_types if is_last else (ast.ClassDef,)
        matches = [node for node in container if isinstance(node, target_types) and node.name == name]
        if len(matches) > 1:
            non_overload = [node for node in matches if not _is_overload_stub(node)]
            if non_overload:
                matches = non_overload
        if not matches and len(parts) == 1:
            # Fallback: resolve unique method name inside any class in this module
            cls_matches: list[ast.AST] = []
            for top in tree.body:
                if isinstance(top, ast.ClassDef):
                    for member in top.body:
                        if isinstance(member, def_types) and member.name == name:
                            cls_matches.append(member)
            if len(cls_matches) > 1:
                non_overload_cls = [node for node in cls_matches if not _is_overload_stub(node)]
                if non_overload_cls:
                    cls_matches = non_overload_cls
            if len(cls_matches) == 1:
                return cls_matches[0]
            if len(cls_matches) > 1:
                raise EditValidationError(
                    f"Method '{symbol}' appears in multiple classes in '{rel_path}'; use 'ClassName.{symbol}'."
                )
        if not matches:
            available = _list_qualified_symbols(tree) if depth == 0 else [
                node.name for node in container if isinstance(node, def_types)
            ]
            raise EditValidationError(
                f"Symbol '{symbol}' not found in '{rel_path}' (available: {available})."
            )
        if len(matches) > 1:
            raise EditValidationError(
                f"Symbol '{symbol}' is ambiguous in '{rel_path}' ({len(matches)} definitions); use anchor mode."
            )
        node = matches[0]
        if is_last:
            return node
        container = node.body  # type: ignore[attr-defined]
    raise EditValidationError(f"Symbol '{symbol}' not found in '{rel_path}'.")


def _node_line_span(node: ast.AST) -> tuple[int, int]:
    """Return 1-based inclusive ``(start_line, end_line)`` including decorators."""
    decorators = getattr(node, "decorator_list", [])
    lineno = getattr(node, "lineno", 1)
    start_line = min([getattr(d, "lineno", lineno) for d in decorators] + [lineno])
    end_line = getattr(node, "end_lineno", None) or lineno
    return start_line, end_line


def _parse_python_or_raise(text: str, rel_path: str, phase: str) -> ast.Module:
    try:
        return ast.parse(text)
    except SyntaxError as exc:
        raise EditValidationError(
            f"Python syntax error ({phase}) in '{rel_path}' at line {exc.lineno}, col {exc.offset}: {exc.msg}"
        ) from exc


def _existing_imports(tree: ast.Module) -> tuple[set[tuple[str, str | None]], set[tuple[str | None, int, str, str | None]]]:
    direct: set[tuple[str, str | None]] = set()
    from_imp: set[tuple[str | None, int, str, str | None]] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                direct.add((alias.name, alias.asname))
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                from_imp.add((stmt.module, stmt.level, alias.name, alias.asname))
    return direct, from_imp


def _is_import_covered(
    stmt: ast.stmt,
    direct: set[tuple[str, str | None]],
    from_imp: set[tuple[str | None, int, str, str | None]],
) -> bool:
    if isinstance(stmt, ast.Import):
        return all((alias.name, alias.asname) in direct for alias in stmt.names)
    if isinstance(stmt, ast.ImportFrom):
        if (stmt.module, stmt.level, "*", None) in from_imp:
            return True
        return all((stmt.module, stmt.level, alias.name, alias.asname) in from_imp for alias in stmt.names)
    return False


def _header_insert_line_index(source_lines: list[str], tree: ast.Module, future_only: bool) -> int:
    """Return 0-based line index where new import lines should be inserted."""
    idx = 0
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        idx = 1

    last_end_line = body[idx - 1].end_lineno if idx > 0 else 0
    for stmt in body[idx:]:
        is_future = isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
        is_import = isinstance(stmt, (ast.Import, ast.ImportFrom))
        if future_only:
            if is_future:
                last_end_line = stmt.end_lineno or stmt.lineno
                continue
            break
        if is_import:
            last_end_line = stmt.end_lineno or stmt.lineno
            continue
        break

    if last_end_line:
        return last_end_line

    # No docstring and no header imports: skip shebang / encoding comments.
    line_idx = 0
    while line_idx < len(source_lines) and line_idx < 2:
        stripped = source_lines[line_idx].strip()
        if stripped.startswith("#!") or _ENCODING_RE.match(stripped):
            line_idx += 1
            continue
        break
    return line_idx


def _insert_lines_at(
    source_lines: list[str],
    insert_at: int,
    new_lines: list[str],
    newline: str,
) -> list[str]:
    if not new_lines:
        return source_lines
    formatted = [ln + newline for ln in new_lines]
    before = list(source_lines[:insert_at])
    after = list(source_lines[insert_at:])

    if before and not before[-1].endswith(("\n", "\r\n")):
        before[-1] = before[-1] + newline
    return before + formatted + after


def _apply_add_import(source: str, code: str, rel_path: str) -> str:
    """Insert missing import statements after module docstring and existing imports."""
    clean_code = textwrap.dedent("\n".join(_split_nonempty_trimmed_lines(code)))
    if not clean_code:
        raise EditValidationError(f"'add_import' in '{rel_path}' requires non-empty import code.")
    import_tree = _parse_python_or_raise(clean_code, rel_path, "add_import snippet")
    if not import_tree.body or not all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in import_tree.body):
        raise EditValidationError(f"'add_import' in '{rel_path}' must contain only import statements.")

    mod_tree = _parse_python_or_raise(source, rel_path, "existing file")
    direct, from_imp = _existing_imports(mod_tree)
    future_stmts: list[str] = []
    regular_stmts: list[str] = []

    for stmt in import_tree.body:
        if _is_import_covered(stmt, direct, from_imp):
            continue
        segment = ast.get_source_segment(clean_code, stmt) or ast.unparse(stmt)
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            future_stmts.append(segment)
        else:
            regular_stmts.append(segment)

    if not future_stmts and not regular_stmts:
        return source

    newline = _detect_newline(source)
    updated = source

    if future_stmts:
        mod_tree = _parse_python_or_raise(updated, rel_path, "existing file")
        lines = updated.splitlines(keepends=True)
        insert_idx = _header_insert_line_index(lines, mod_tree, future_only=True)
        lines_to_add = [ln for stmt_txt in future_stmts for ln in stmt_txt.splitlines()]
        lines = _insert_lines_at(lines, insert_idx, lines_to_add, newline)
        updated = "".join(lines)

    if regular_stmts:
        mod_tree = _parse_python_or_raise(updated, rel_path, "existing file")
        lines = updated.splitlines(keepends=True)
        insert_idx = _header_insert_line_index(lines, mod_tree, future_only=False)
        lines_to_add = [ln for stmt_txt in regular_stmts for ln in stmt_txt.splitlines()]
        has_following_code = insert_idx < len(lines) and lines[insert_idx].strip() != ""
        need_blank_after = has_following_code and not (insert_idx > 0 and lines[insert_idx - 1].strip() == "")
        # Add blank separator only when inserting right above non-import body code.
        if need_blank_after and _is_non_import_at_line(mod_tree, insert_idx + 1):
            lines_to_add.append("")
        lines = _insert_lines_at(lines, insert_idx, lines_to_add, newline)
        updated = "".join(lines)

    return updated


def _is_non_import_at_line(tree: ast.Module, one_based_line: int) -> bool:
    for stmt in tree.body:
        if stmt.lineno == one_based_line:
            return not isinstance(stmt, (ast.Import, ast.ImportFrom))
    return False


def _apply_symbol_edit(source: str, edit: dict[str, Any], rel_path: str) -> str:
    """Apply a symbol-anchored AST edit (replace, insert_after, insert_before, add_import)."""
    action = edit.get("action", "replace")
    if action not in VALID_SYMBOL_ACTIONS:
        raise EditValidationError(
            f"Unsupported action '{action}' for '{rel_path}'. Expected one of {sorted(VALID_SYMBOL_ACTIONS)}."
        )
    code = edit.get("code")
    if not isinstance(code, str) or not code.strip():
        raise EditValidationError(f"Symbol edit ({action}) in '{rel_path}' requires non-empty string 'code'.")

    if action == "add_import":
        return _apply_add_import(source, code, rel_path)

    symbol = edit.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise EditValidationError(f"Symbol edit ({action}) in '{rel_path}' requires non-empty 'symbol'.")

    tree = _parse_python_or_raise(source, rel_path, "existing file")
    newline = _detect_newline(source)
    source_lines = source.splitlines(keepends=True)
    try:
        node = _find_symbol_node(tree, symbol, rel_path)
    except EditValidationError:
        if action != "replace":
            raise
        # Auto-insert new helper symbol ONLY when 'code' actually defines the named symbol
        parts = [p.strip() for p in symbol.split(".") if p.strip()]
        try:
            snippet_tree = ast.parse(textwrap.dedent("\n".join(_split_nonempty_trimmed_lines(code))))
            defined_names = {
                n.name for n in snippet_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
        except SyntaxError:
            defined_names = set()
        if not parts or parts[-1] not in defined_names:
            raise
        if len(parts) == 1:
            norm_lines = _normalize_block_indentation(code, "")
            prefix = list(source_lines)
            if prefix and not prefix[-1].endswith(("\n", "\r\n")):
                prefix[-1] = prefix[-1] + newline
            return "".join(prefix) + newline + newline.join(norm_lines) + newline
        if len(parts) == 2:
            cls_node = _find_symbol_node(tree, parts[0], rel_path)
            _, cls_end = _node_line_span(cls_node)
            cls_indent = _leading_ws(source_lines[cls_node.lineno - 1]) + "    "
            norm_lines = _normalize_block_indentation(code, cls_indent)
            before_slice = list(source_lines[:cls_end])
            if before_slice and not before_slice[-1].endswith(("\n", "\r\n")):
                before_slice[-1] = before_slice[-1] + newline
            formatted = [newline] + [ln + newline for ln in norm_lines]
            return "".join(before_slice + formatted + source_lines[cls_end:])
        raise

    start_line, end_line = _node_line_span(node)

    target_indent = _leading_ws(source_lines[start_line - 1])
    norm_lines = _normalize_block_indentation(code, target_indent)

    if action == "replace":
        had_trailing_nl = source_lines[end_line - 1].endswith(("\n", "\r\n"))
        formatted = [ln + newline for ln in norm_lines[:-1]]
        last_line = norm_lines[-1] + (newline if had_trailing_nl else "")
        formatted.append(last_line)
        return "".join(source_lines[: start_line - 1] + formatted + source_lines[end_line:])

    if action == "insert_before":
        formatted = [ln + newline for ln in norm_lines]
        if not norm_lines[-1].lstrip().startswith("@"):
            formatted.append(newline)
        return "".join(source_lines[: start_line - 1] + formatted + source_lines[start_line - 1 :])

    # action == "insert_after"
    before_slice = list(source_lines[:end_line])
    if before_slice and not before_slice[-1].endswith(("\n", "\r\n")):
        before_slice[-1] = before_slice[-1] + newline
    after_slice = source_lines[end_line:]
    formatted = [newline] + [ln + newline for ln in norm_lines]
    if not after_slice and not source.endswith(("\n", "\r\n")):
        formatted[-1] = norm_lines[-1]
    return "".join(before_slice + formatted + after_slice)


def _apply_single_edit(current_text: str | None, edit: dict[str, Any], rel_path: str) -> str:
    action = edit.get("action")
    if action == "create" or (current_text is None and isinstance(edit.get("code"), str)):
        code = edit.get("code")
        if not isinstance(code, str) or not code.strip():
            raise EditValidationError(f"Create edit in '{rel_path}' requires non-empty string 'code'.")
        if current_text is not None and action == "create":
            # Allow overwriting or updating if already staged within same response
            pass
        norm_lines = _normalize_block_indentation(code, "")
        return "\n".join(norm_lines) + "\n"

    is_symbol_mode = "symbol" in edit or action == "add_import"
    if is_symbol_mode:
        if current_text is None:
            raise EditValidationError(f"Cannot apply symbol edit to non-existent file '{rel_path}'.")
        return _apply_symbol_edit(current_text, edit, rel_path)

    if "before" in edit and "after" in edit:
        before = edit["before"]
        after = edit["after"]
        if not isinstance(after, str):
            raise EditValidationError(f"Anchor edit in '{rel_path}' requires string 'after'.")
        if before in (None, "") and current_text is None:
            return after if after.endswith("\n") else (after + "\n")
        if current_text is None:
            raise EditValidationError(f"Target file '{rel_path}' does not exist for anchor replacement.")
        return _replace_tolerant(current_text, before, after, rel_path=rel_path)

    raise EditValidationError(
        f"Edit for '{rel_path}' must use either symbol mode ('symbol'/'action'/'code') or anchor mode ('before'/'after')."
    )


def apply_structured_edits(
    allowed_paths: Iterable[str] | None,
    folder: str | Path,
    raw_answer: str,
) -> list[str]:
    """Parse, apply in-memory, AST-validate, and atomically write structured edits."""
    root = Path(folder).resolve()
    allowed_norm = {_normalize_rel_path(p) for p in allowed_paths} if allowed_paths is not None else None
    operations = extract_edits_json(raw_answer)

    pending: dict[Path, str] = {}
    changed_rel: list[str] = []

    for edit in operations:
        rel_raw = edit["path"]
        rel_norm = _normalize_rel_path(rel_raw)
        if allowed_norm is not None and rel_norm not in allowed_norm:
            raise EditValidationError(
                f"Path '{rel_raw}' is outside allowed paths: {sorted(allowed_norm)}."
            )
        target_path = (root / rel_norm).resolve()
        if not target_path.is_relative_to(root):
            raise EditValidationError(f"Path '{rel_raw}' escapes project root.")

        current_text = pending.get(target_path)
        if current_text is None and target_path.exists():
            current_text = target_path.read_text(encoding="utf-8")

        new_text = _apply_single_edit(current_text, edit, rel_norm)
        pending[target_path] = new_text
        if rel_norm not in changed_rel:
            changed_rel.append(rel_norm)

    # Pre-flight AST validation across every modified Python file before disk writes.
    for path, new_text in pending.items():
        if path.suffix == ".py":
            rel_norm = path.relative_to(root).as_posix()
            _parse_python_or_raise(new_text, rel_norm, "post-edit validation")

    for path, new_text in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new_text, encoding="utf-8")

    return changed_rel


def _collect_available_symbols_hint(allowed_paths: Iterable[str] | None, folder: str | Path) -> str:
    if allowed_paths is None:
        return ""
    root = Path(folder).resolve()
    hints: list[str] = []
    for rel in sorted({_normalize_rel_path(p) for p in allowed_paths}):
        p = (root / rel).resolve()
        if p.suffix == ".py" and p.is_file():
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
                syms = _list_qualified_symbols(tree)
                if syms:
                    hints.append(f"  - {rel}: {syms}")
            except SyntaxError:
                pass
    return ("\nAvailable qualified symbols:\n" + "\n".join(hints)) if hints else ""


def _build_repair_prompt(
    allowed_paths: Iterable[str] | None,
    folder: str | Path,
    raw_answer: str,
    error_msg: str,
) -> str:
    allowed_list = sorted({_normalize_rel_path(p) for p in allowed_paths}) if allowed_paths is not None else []
    sym_hint = _collect_available_symbols_hint(allowed_paths, folder)
    clipped_answer = raw_answer[-6000:] if len(raw_answer) > 6000 else raw_answer
    return (
        "Your previous response could not be applied cleanly.\n"
        f"Validation error: {error_msg}\n"
        f"Allowed relative file paths: {json.dumps(allowed_list)}"
        f"{sym_hint}\n\n"
        "Fix ONLY the JSON formatting, symbol/anchor targeting, or Python syntax of your previous edit output, "
        "preserving your intended code changes. Prefer symbol-level edits using the exact qualified symbol name "
        "(e.g. 'ClassName.method'). Return ONLY a valid JSON object of the form:\n"
        '{"edits": [{"path": "...", "symbol": "...", "action": "replace|insert_after|insert_before|add_import|create", "code": "..."}]}\n'
        'To create a new file, use {"path": "...", "action": "create", "code": "...complete module..."} '
        'or anchor fallback {"edits": [{"path": "...", "before": "...", "after": "..."}]}.\n\n'
        "Previous output:\n"
        f"{clipped_answer}"
    )


def apply_edits_with_repair(
    allowed_paths: Iterable[str] | None,
    folder: str | Path,
    raw_answer: str,
    llm_pool: Any = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Apply structured edits, performing at most one deterministic format-repair LLM call."""
    try:
        changed = apply_structured_edits(allowed_paths, folder, raw_answer)
        return {
            "applied": True,
            "formatRepairs": 0,
            "error": None,
            "changedPaths": changed,
        }
    except EditValidationError as first_err:
        if llm_pool is None or model is None:
            return {
                "applied": False,
                "formatRepairs": 0,
                "error": str(first_err),
                "changedPaths": [],
            }

        repair_prompt = _build_repair_prompt(allowed_paths, folder, raw_answer, str(first_err))
        repair_system = (
            "You are a strict JSON and Python syntax repair formatter. "
            "Output only valid JSON matching the required edits schema without commentary."
        )
        try:
            resp = llm_pool.ask(
                model=model,
                prompt=repair_prompt,
                system=repair_system,
                temperature=temperature,
            )
            repaired_text = resp.text if hasattr(resp, "text") else str(resp)
            changed = apply_structured_edits(allowed_paths, folder, repaired_text)
            return {
                "applied": True,
                "formatRepairs": 1,
                "error": None,
                "changedPaths": changed,
            }
        except Exception as repair_err:
            return {
                "applied": False,
                "formatRepairs": 1,
                "error": str(repair_err),
                "changedPaths": [],
            }
