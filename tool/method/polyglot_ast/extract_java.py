"""Python wrapper for ExtractJava.java (auto-compiles ExtractJava.class once if stale)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

_HERE = Path(__file__).resolve().parent
_JAVA_SRC = _HERE / "ExtractJava.java"
_JAVA_CLASS = _HERE / "ExtractJava.class"
_BUILD_LOCK = threading.Lock()


def _resolve_jdk_tools() -> tuple[str, str]:
    """Resolve matching javac and java executables from the same JDK (>=17/21)."""
    candidates: list[Path] = []
    javac_on_path = shutil.which("javac")
    if javac_on_path:
        candidates.append(Path(javac_on_path))

    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        suffix = ".exe" if os.name == "nt" else ""
        candidates.append(Path(java_home) / "bin" / f"javac{suffix}")

    if os.name == "nt":
        for jdk_dir in sorted(Path("C:/Program Files/Java").glob("jdk-*"), reverse=True):
            candidates.append(jdk_dir / "bin" / "javac.exe")

    for javac_path in candidates:
        if not javac_path.is_file():
            continue
        java_name = "java.exe" if os.name == "nt" else "java"
        java_path = javac_path.with_name(java_name)
        if java_path.is_file():
            return str(javac_path), str(java_path)

    raise RuntimeError("Could not locate JDK javac/java executables.")


def ensure_compiled() -> tuple[str, str]:
    """Compile ExtractJava.java if ExtractJava.class is missing or older than source."""
    javac_exe, java_exe = _resolve_jdk_tools()
    with _BUILD_LOCK:
        stale = (
            not _JAVA_CLASS.is_file()
            or _JAVA_SRC.stat().st_mtime > _JAVA_CLASS.stat().st_mtime
        )
        if stale:
            subprocess.run(
                [javac_exe, "-encoding", "UTF-8", "-d", str(_HERE), str(_JAVA_SRC)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
    return javac_exe, java_exe


def extract_java_rules(source_text: str, entry_name: str = "") -> dict[str, Any]:
    """Run ExtractJava against Java source text and return normalized AST metrics/rules."""
    _, java_exe = ensure_compiled()
    cmd = [java_exe, "-cp", str(_HERE), "ExtractJava"]
    if entry_name:
        cmd.extend(["--entry", entry_name])

    proc = subprocess.run(
        cmd,
        input=source_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ExtractJava failed: {proc.stderr.strip() or proc.stdout.strip()}")

    data = json.loads(proc.stdout)
    return {
        "entry": data["entry"],
        "cyclomaticComplexity": int(data["complexity"]),
        "decisionCount": int(data["decisions"]),
        "maxNestingDepth": int(data.get("maxNestingDepth", 0)),
        "rules": data.get("rules", []),
    }
