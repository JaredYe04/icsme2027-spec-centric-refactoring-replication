"""B2 baseline (Test-Generation Loop, Choi et al. style) for Python repo tasks.

Before editing, the active LLM generates up to 10 focused pytest unit tests for
the target entry symbol from a neutral prompt (no recovered behavior spec).
Tests are executed against the unmodified original checkout, and any failing
or errored test functions are pruned via AST rewriting so 0% false positives
survive into candidate verification.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

try:
    from tool.studies.inrepo import project_context as context
except ImportError:
    import project_context as context  # type: ignore[no-redef]


PRE_REG_TEST_REL = "tests/test_refactorseal_pre_reg.py"

_SYSTEM_PROMPT = (
    "You are writing concise pytest unit tests for an existing Python function or method. "
    "Return only valid Python source code with no explanation."
)


def _extract_python_code(raw_text: str) -> str:
    """Strip markdown code fences from an LLM response if present."""
    stripped = raw_text.strip()
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return max(fenced, key=len).strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        return "\n".join(lines[1:-1]).strip()
    return stripped


def _base_test_name(raw_name: str) -> str:
    """Normalize a pytest node/junit name like 'test_edge[case0]' -> 'test_edge'."""
    name = raw_name.split("::")[-1].strip()
    if "[" in name:
        name = name.split("[", 1)[0]
    return name


def _is_test_function(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")


def _is_test_class(node: ast.AST) -> bool:
    return isinstance(node, ast.ClassDef) and node.name.startswith("Test")


def _should_keep_test(
    fn_name: str,
    passing_names: set[str],
    non_passing_names: set[str],
    class_name: str | None = None,
) -> bool:
    candidates = {fn_name}
    if class_name:
        candidates.add(f"{class_name}::{fn_name}")
        candidates.add(f"{class_name}.{fn_name}")
    has_pass = any(cand in passing_names for cand in candidates)
    has_fail = any(cand in non_passing_names for cand in candidates)
    return has_pass and not has_fail


def filter_passing_test_functions(
    source: str,
    passing_names: set[str],
    non_passing_names: set[str] | None = None,
) -> tuple[str, int, int]:
    """AST-prune test functions that did not strictly pass on original code.

    Preserves imports, helpers, constants, and module docstrings. Returns
    ``(filtered_source, generated_count, kept_count)``.
    """
    tree = ast.parse(source)
    norm_passing = {_base_test_name(n) for n in passing_names} | set(passing_names)
    norm_non_passing = {_base_test_name(n) for n in (non_passing_names or set())} | set(
        non_passing_names or set()
    )

    generated_count = 0
    kept_count = 0
    new_body: list[ast.stmt] = []

    for stmt in tree.body:
        if _is_test_function(stmt):
            generated_count += 1
            if _should_keep_test(stmt.name, norm_passing, norm_non_passing):
                new_body.append(stmt)
                kept_count += 1
        elif _is_test_class(stmt):
            kept_methods: list[ast.stmt] = []
            for member in stmt.body:
                if _is_test_function(member):
                    generated_count += 1
                    if _should_keep_test(member.name, norm_passing, norm_non_passing, stmt.name):
                        kept_methods.append(member)
                        kept_count += 1
                else:
                    kept_methods.append(member)
            if any(_is_test_function(m) for m in kept_methods):
                stmt.body = kept_methods
                new_body.append(stmt)
        else:
            new_body.append(stmt)

    if kept_count == 0:
        return "", generated_count, 0

    tree.body = new_body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n", generated_count, kept_count


def _parse_junit_xml(xml_path: Path) -> tuple[set[str], set[str]]:
    """Return (passing_names, non_passing_names) from a pytest JUnit XML report."""
    passing: set[str] = set()
    non_passing: set[str] = set()
    if not xml_path.is_file():
        return passing, non_passing
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return passing, non_passing

    for tc in root.iter("testcase"):
        raw_name = tc.attrib.get("name", "")
        if not raw_name:
            continue
        base_name = _base_test_name(raw_name)
        classname = tc.attrib.get("classname", "")
        cls_short = classname.rsplit(".", 1)[-1] if classname else ""
        failed_or_skipped = any(
            tc.find(tag) is not None for tag in ("failure", "error", "skipped")
        )
        target = non_passing if failed_or_skipped else passing
        target.add(base_name)
        if cls_short and cls_short.startswith("Test"):
            target.add(f"{cls_short}::{base_name}")
    return passing, non_passing


def _parse_pytest_verbose_output(output: str) -> tuple[set[str], set[str]]:
    """Fallback parser for `pytest -v` output lines when JUnit XML is absent."""
    passing: set[str] = set()
    non_passing: set[str] = set()
    pattern = re.compile(r"^\S+::([^\s]+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
    for line in output.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        node_part, status = match.group(1), match.group(2)
        base = _base_test_name(node_part)
        if status == "PASSED":
            passing.add(base)
            passing.add(node_part)
        else:
            non_passing.add(base)
            non_passing.add(node_part)
    return passing, non_passing


def _build_neutral_prompt(task: dict[str, Any], source_snippet: str) -> str:
    """Build a spec-free neutral prompt asking for up to 10 pytest unit tests."""
    source_path = task.get("source", "")
    entry = task["entry"]
    module_hint = source_path.replace("/", ".").removesuffix(".py")
    if module_hint.startswith("src."):
        module_hint = module_hint[len("src.") :]

    return (
        f"Target file: {source_path}\n"
        f"Target entry symbol: {entry}\n"
        f"Importable module path hint: {module_hint}\n\n"
        "Write a standalone pytest test file with up to 10 focused top-level unit test "
        "functions (`def test_...():`) exercising edge cases, boundary inputs, exceptions, "
        f"and default branches of `{entry}`.\n"
        "Rules:\n"
        "- Import the symbol under test from the project package directly.\n"
        "- Do not use custom external fixtures, monkeypatching of private internals, or @pytest.mark.parametrize.\n"
        "- Each `test_*` function must be self-contained and deterministic.\n"
        "- Output ONLY valid Python pytest code.\n\n"
        f"Unmodified source code:\n```python\n{source_snippet}\n```"
    )


def _extract_tokens(response: Any) -> tuple[int, int]:
    if isinstance(response, dict):
        return int(response.get("prompt_tokens", 0) or 0), int(response.get("completion_tokens", 0) or 0)
    pt = int(getattr(response, "prompt_tokens", 0) or 0)
    ct = int(getattr(response, "completion_tokens", 0) or 0)
    return pt, ct


def _extract_text(response: Any) -> str:
    if isinstance(response, dict):
        return str(response.get("text", ""))
    return str(getattr(response, "text", ""))


def _run_pytest(folder: Path, args: list[str], timeout: int = 120) -> tuple[int, str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-W",
        "ignore::pytest.PytestRemovedIn10Warning",
        "--basetemp",
        str(folder / ".refactorseal-pytest"),
        *args,
    ]
    try:
        from run_spec_effect_v2 import _run_with_tree_kill

        rc, stdout, stderr = _run_with_tree_kill(
            cmd,
            cwd=folder,
            env=context.safe_environment(folder),
            timeout=timeout,
        )
        return rc, stdout + stderr
    except subprocess.TimeoutExpired:
        return 124, f"The pytest command exceeded {timeout} seconds."


def _write_checkout_file(folder: Path, rel_path: str, content: str) -> Path:
    root = Path(folder).resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Test path escapes checkout root: {rel_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def generate_and_filter_regression_tests(
    llm_pool: Any,
    model: str,
    task: dict[str, Any],
    folder: Path | str,
    source_snippet: str,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Generate regression tests once before editing and retain only passing ones."""
    checkout_dir = Path(folder).resolve()
    start = time.monotonic()

    prompt = _build_neutral_prompt(task, source_snippet)
    response = llm_pool.ask(
        model=model,
        prompt=prompt,
        system=_SYSTEM_PROMPT,
        temperature=temperature,
    )
    tokens = _extract_tokens(response)
    code = _extract_python_code(_extract_text(response))

    try:
        ast.parse(code)
    except SyntaxError:
        return {
            "testFileRel": PRE_REG_TEST_REL,
            "testSource": "",
            "generatedCount": 0,
            "keptCount": 0,
            "tokens": tokens,
            "synthTimeS": round(time.monotonic() - start, 3),
        }

    test_path = _write_checkout_file(checkout_dir, PRE_REG_TEST_REL, code + "\n")

    with tempfile.TemporaryDirectory(prefix=".refactorseal-xml-", dir=checkout_dir) as tmp_dir:
        xml_path = Path(tmp_dir) / "junit.xml"
        _, output = _run_pytest(
            checkout_dir,
            ["-v", "--tb=short", f"--junit-xml={xml_path}", PRE_REG_TEST_REL],
            timeout=120,
        )
        passing, non_passing = _parse_junit_xml(xml_path)

    if not passing and not non_passing:
        passing, non_passing = _parse_pytest_verbose_output(output)

    filtered_source, generated_count, kept_count = filter_passing_test_functions(
        code, passing, non_passing
    )

    if kept_count > 0:
        test_path.write_text(filtered_source, encoding="utf-8")
    elif test_path.exists():
        test_path.unlink()

    return {
        "testFileRel": PRE_REG_TEST_REL,
        "testSource": filtered_source,
        "generatedCount": generated_count,
        "keptCount": kept_count,
        "tokens": tokens,
        "synthTimeS": round(time.monotonic() - start, 3),
    }


def run_augmented_project_tests(
    task: dict[str, Any],
    folder: Path | str,
    extra_test_rel: str,
    extra_test_source: str,
    timeout: int = 120,
) -> tuple[bool, str]:
    """Write extra regression tests into candidate checkout and run project + extra tests."""
    checkout_dir = Path(folder).resolve()
    targets = list(task.get("tests", []))

    if extra_test_source and extra_test_source.strip():
        _write_checkout_file(checkout_dir, extra_test_rel, extra_test_source)
        if extra_test_rel not in targets:
            targets.append(extra_test_rel)

    if not targets:
        return True, ""

    returncode, output = _run_pytest(
        checkout_dir,
        ["-q", "--tb=short", *targets],
        timeout=timeout,
    )
    return returncode == 0, output[-2800:]


def run_generated_tests_only(
    folder: Path | str,
    extra_test_rel: str,
    extra_test_source: str,
    timeout: int = 120,
) -> tuple[bool, str]:
    """Execute ONLY the pre-edit generated regression test file (under smoke/legacy regime)."""
    checkout_dir = Path(folder).resolve()
    if not extra_test_source or not extra_test_source.strip():
        return True, ""
    target = _write_checkout_file(checkout_dir, extra_test_rel, extra_test_source)
    try:
        returncode, output = _run_pytest(
            checkout_dir,
            ["-q", "--tb=short", extra_test_rel],
            timeout=timeout,
        )
        return returncode == 0, output[-2800:]
    finally:
        if target.exists():
            target.unlink()
