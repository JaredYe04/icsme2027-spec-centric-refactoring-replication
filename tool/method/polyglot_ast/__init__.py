"""Unified polyglot AST analyzer for Python, JS/TS, Java, and Go."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

from .extract_java import extract_java_rules
from .extract_py import extract_python_rules

_HERE = Path(__file__).resolve().parent
_JSTS_SCRIPT = _HERE / "extract_jsts.mjs"
_GO_SRC = _HERE / "extract_go.go"
_GO_BIN = _HERE / ("extract_go.exe" if os.name == "nt" else "extract_go")
_GO_BUILD_LOCK = threading.Lock()

_LANG_ALIASES = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "typescript": "typescript",
    "java": "java",
    "go": "go",
    "golang": "go",
}


def canonical_language(language: str) -> str:
    """Normalize language names and file extensions to canonical identifiers."""
    key = str(language).strip().lower().lstrip(".")
    if key not in _LANG_ALIASES:
        raise ValueError(f"Unsupported language for polyglot AST extraction: {language!r}")
    return _LANG_ALIASES[key]


def _resolve_node_exe() -> str:
    node = shutil.which("node")
    if node:
        return node
    repo_root = _HERE.parents[2]
    for candidate in sorted((repo_root / "research" / ".tools").glob("node-*/node.exe")):
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Could not locate Node.js executable.")


def _resolve_go_exe() -> str:
    go = shutil.which("go")
    if go:
        return go
    for candidate in (Path("C:/Program Files/Go/bin/go.exe"), Path("/usr/local/go/bin/go")):
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Could not locate Go executable.")


def _ensure_go_binary() -> str:
    go_exe = _resolve_go_exe()
    with _GO_BUILD_LOCK:
        stale = (
            not _GO_BIN.is_file()
            or _GO_SRC.stat().st_mtime > _GO_BIN.stat().st_mtime
        )
        if stale:
            subprocess.run(
                [go_exe, "build", "-o", str(_GO_BIN), str(_GO_SRC)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
    return str(_GO_BIN)


def _run_cli_extractor(cmd: list[str], source_text: str, tool_name: str) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        input=source_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{tool_name} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    data = json.loads(proc.stdout)
    return {
        "entry": data["entry"],
        "cyclomaticComplexity": int(data["complexity"]),
        "decisionCount": int(data["decisions"]),
        "maxNestingDepth": int(data.get("maxNestingDepth", 0)),
        "rules": data.get("rules", []),
    }


def _extract_jsts_rules(language: str, source_text: str, entry_name: str = "") -> dict[str, Any]:
    node_exe = _resolve_node_exe()
    cmd = [node_exe, str(_JSTS_SCRIPT), "--lang", language]
    if entry_name:
        cmd.extend(["--entry", entry_name])
    return _run_cli_extractor(cmd, source_text, "extract_jsts.mjs")


def _extract_go_rules(source_text: str, entry_name: str = "") -> dict[str, Any]:
    go_bin = _ensure_go_binary()
    cmd = [go_bin]
    if entry_name:
        cmd.extend(["-entry", entry_name])
    return _run_cli_extractor(cmd, source_text, "extract_go")


def extract_polyglot_rules(
    language: str,
    source_text: str,
    entry_name: str = "",
) -> dict[str, Any]:
    """Extract unified AST metrics and guarded rules across Python, JS/TS, Java, and Go.

    Returns:
        {
            "language": str,
            "entry": str,
            "cyclomaticComplexity": int,
            "decisionCount": int,
            "maxNestingDepth": int,
            "rules": [{"when": str, "action": str, "line": int}],
        }
    """
    lang = canonical_language(language)
    if lang == "python":
        result = extract_python_rules(source_text, entry_name=entry_name)
    elif lang in ("javascript", "typescript"):
        result = _extract_jsts_rules(lang, source_text, entry_name=entry_name)
    elif lang == "java":
        result = extract_java_rules(source_text, entry_name=entry_name)
    elif lang == "go":
        result = _extract_go_rules(source_text, entry_name=entry_name)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported language: {language!r}")

    return {
        "language": lang,
        "entry": str(result["entry"]),
        "cyclomaticComplexity": int(result["cyclomaticComplexity"]),
        "decisionCount": int(result["decisionCount"]),
        "maxNestingDepth": int(result["maxNestingDepth"]),
        "rules": list(result["rules"]),
    }


__all__ = ["canonical_language", "extract_polyglot_rules"]
