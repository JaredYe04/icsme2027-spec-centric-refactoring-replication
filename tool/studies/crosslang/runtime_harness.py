"""Unified native execution, coverage tracing, AST/structure validation, and
spec-guided input synthesis for Study 3 (Python, JS/TS, Java, Go).
"""

from __future__ import annotations

import ast
import base64
import copy
import json
import math
from pathlib import Path
import queue
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tool.method.polyglot_ast import (  # noqa: E402
    _resolve_go_exe,
    _resolve_node_exe,
    canonical_language,
    extract_polyglot_rules,
)
from tool.method.polyglot_ast.extract_java import _resolve_jdk_tools  # noqa: E402
from tool.method.spec_input_synthesizer import (  # noqa: E402
    _Z3_LOCK,
    _as_arith_z3,
    _ast_to_z3,
    _atomic_numeric_comparisons,
    _guard_expr_to_z3,
    _solve_z3_constraints,
    assert_disjoint,
    canonical_key,
    coverage_guided_diff_inputs,
    extract_explicit_raise_info,
    is_unintended_builtin_crash,
    naive_diff_inputs,
)

HERE = Path(__file__).resolve().parent
JSTS_HARNESS = HERE / "harness_jsts.mjs"
JAVA_HARNESS_SRC = HERE / "JavaHarness.java"
JAVA_HARNESS_CLASS = HERE / "JavaHarness.class"
GO_HARNESS_SRC = HERE / "go_harness.go"
GO_HARNESS_BIN = HERE / ("go_harness.exe" if sys.platform == "win32" else "go_harness")

_BUILD_LOCK = threading.Lock()


def ensure_java_harness() -> tuple[str, str]:
    """Ensure JavaHarness.class is compiled with JDK 21 and return (javac, java)."""
    javac_exe, java_exe = _resolve_jdk_tools()
    with _BUILD_LOCK:
        stale = (
            not JAVA_HARNESS_CLASS.is_file()
            or JAVA_HARNESS_SRC.stat().st_mtime > JAVA_HARNESS_CLASS.stat().st_mtime
        )
        if stale:
            subprocess.run(
                [javac_exe, "-encoding", "UTF-8", "-d", str(HERE), str(JAVA_HARNESS_SRC)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
    return javac_exe, java_exe


def ensure_go_harness() -> tuple[str, str]:
    """Ensure go_harness binary is built and return (go_exe, bin_path)."""
    go_exe = _resolve_go_exe()
    with _BUILD_LOCK:
        stale = (
            not GO_HARNESS_BIN.is_file()
            or GO_HARNESS_SRC.stat().st_mtime > GO_HARNESS_BIN.stat().st_mtime
        )
        if stale:
            subprocess.run(
                [go_exe, "build", "-o", str(GO_HARNESS_BIN), str(GO_HARNESS_SRC)],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
    return go_exe, str(GO_HARNESS_BIN)


# ---------------------------------------------------------------------------
# Outcome normalization & comparison
# ---------------------------------------------------------------------------

def outcomes_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True iff two normalized execution outcomes are identical."""
    return canonical_key(a) == canonical_key(b)


def _normalize_py_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return {"__float__": "NaN"}
        if math.isinf(val):
            return {"__float__": "Infinity" if val > 0 else "-Infinity"}
        return val
    if isinstance(val, bytes):
        return {"__bytes__": val.hex()}
    if isinstance(val, tuple):
        return {"__tuple__": [_normalize_py_value(x) for x in val]}
    if isinstance(val, list):
        return [_normalize_py_value(x) for x in val]
    if isinstance(val, set):
        return {"__set__": sorted((_normalize_py_value(x) for x in val), key=canonical_key)}
    if isinstance(val, dict):
        return {
            str(k): _normalize_py_value(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    return {"__repr__": repr(val)}


# ---------------------------------------------------------------------------
# Persistent & Batch Native Probers (Python, JS/TS, Java, Go)
# ---------------------------------------------------------------------------

_PY_WORKER_CODE = r"""
import json, math, sys

init = json.loads(sys.stdin.readline())
src = init["source"]
entry = init["entry"]
instrument = bool(init.get("instrument", True))

ns = {}
try:
    code_obj = compile(src, "<target>", "exec")
    exec(code_obj, ns)
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
    sys.exit(0)

parts = entry.split(".")
fn = ns
try:
    for p in parts:
        fn = fn[p] if isinstance(fn, dict) else getattr(fn, p)
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"MissingEntry: {exc}"}), flush=True)
    sys.exit(0)

def norm(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if math.isnan(v): return {"__float__": "NaN"}
        if math.isinf(v): return {"__float__": "Infinity" if v > 0 else "-Infinity"}
        return v
    if isinstance(v, bytes):
        return {"__bytes__": v.hex()}
    if isinstance(v, tuple):
        return {"__tuple__": [norm(x) for x in v]}
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, set):
        return {"__set__": sorted((norm(x) for x in v), key=lambda z: json.dumps(z, sort_keys=True))}
    if isinstance(v, dict):
        return {str(k): norm(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return {"__repr__": repr(v)}

print(json.dumps({"ok": True, "ready": True}), flush=True)

STEP_LIMIT = 200000

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    inp = req["input"]
    args = inp if isinstance(inp, list) else [inp]
    covered = set()
    ret_line = None
    steps = 0

    def tracer(frame, event, arg):
        global steps, ret_line
        if frame.f_code.co_filename != "<target>":
            return None
        steps += 1
        if steps > STEP_LIMIT:
            raise RuntimeError("StepLimitExceeded")
        if event == "line":
            covered.add(frame.f_lineno)
        elif event == "return":
            ret_line = frame.f_lineno
        return tracer

    try:
        if instrument:
            sys.settrace(tracer)
        val = fn(*args)
        sys.settrace(None)
        print(json.dumps({
            "ok": True,
            "outcome": {"value": norm(val)},
            "covered_lines": sorted(covered),
            "returnLine": ret_line,
        }), flush=True)
    except Exception as exc:
        sys.settrace(None)
        ename = type(exc).__name__
        fatal = ename in ("NameError", "SyntaxError", "ImportError") or (ename == "RuntimeError" and str(exc) == "StepLimitExceeded")
        out = {
            "ok": not fatal,
            "outcome": {"exception": ename},
            "covered_lines": sorted(covered),
            "returnLine": ret_line,
        }
        if fatal:
            out["error"] = f"{ename}: {exc}"
        print(json.dumps(out), flush=True)
"""


class _LineWorker:
    """Base line-oriented persistent subprocess wrapper with timeout safety."""

    def __init__(self, cmd: list[str], cwd: Path | None = None, timeout_s: float = 8.0):
        self.timeout_s = timeout_s
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._q: queue.Queue[str | None] = queue.Queue()
        assert self._proc.stdout is not None
        stdout = self._proc.stdout

        def _reader() -> None:
            try:
                for ln in stdout:
                    self._q.put(ln)
            finally:
                self._q.put(None)

        threading.Thread(target=_reader, daemon=True).start()

    def send_recv(self, line: str, wait_s: float | None = None) -> str:
        assert self._proc.stdin is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp = self._q.get(timeout=wait_s or self.timeout_s)
        if resp is None:
            err = ""
            if self._proc.stderr is not None:
                try:
                    err = self._proc.stderr.read()
                except Exception:
                    pass
            raise RuntimeError(f"Worker EOF: {err[:400]}")
        return resp

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
                except Exception:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=1)
                    except Exception:
                        pass
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None


def _normalize_probe_row(res: dict[str, Any]) -> dict[str, Any]:
    """Normalize raw worker JSON into consistent coverage and outcome metadata."""
    cov_lines = {int(x) for x in (res.get("covered_lines") or res.get("ruleLines") or ())}
    return {
        "ok": bool(res.get("ok")),
        "outcome": res.get("outcome", {"exception": "Error"}),
        "covered_lines": cov_lines,
        "ruleLines": sorted(cov_lines),
        "returnLine": res.get("returnLine"),
        "error": res.get("error"),
    }


class PersistentPyProber:
    """Persistent Python worker with sys.settrace coverage."""

    def __init__(self, source: str, entry: str, instrument: bool = True, timeout_s: float = 6.0):
        self.source = source
        self.entry = entry
        self.instrument = instrument
        self.timeout_s = timeout_s
        self.cache: dict[str, dict[str, Any]] = {}
        self._worker: _LineWorker | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        self._worker = _LineWorker([sys.executable, "-u", "-c", _PY_WORKER_CODE], timeout_s=self.timeout_s)
        ack = json.loads(
            self._worker.send_recv(
                json.dumps({"source": self.source, "entry": self.entry, "instrument": self.instrument}),
                wait_s=5.0,
            )
        )
        if not ack.get("ok"):
            raise RuntimeError(f"Python worker init failed: {ack.get('error')}")

    def probe_one(self, inp: Any) -> dict[str, Any]:
        key = canonical_key(inp)
        if key in self.cache:
            return self.cache[key]
        try:
            assert self._worker is not None
            raw = self._worker.send_recv(json.dumps({"input": inp}))
            res = json.loads(raw)
        except Exception as exc:
            self._start()
            res = {"ok": False, "outcome": {"exception": "Timeout"}, "covered_lines": [], "error": str(exc)}
        row = _normalize_probe_row(res)
        self.cache[key] = row
        return row

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __enter__(self) -> PersistentPyProber:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


class PersistentJsTsProber:
    """Persistent Node/TypeScript worker with AST line-coverage tracing."""

    def __init__(self, language: str, source: str, entry: str, instrument: bool = True, timeout_s: float = 8.0):
        self.language = canonical_language(language)
        self.source = source
        self.entry = entry
        self.instrument = instrument
        self.timeout_s = timeout_s
        self.cache: dict[str, dict[str, Any]] = {}
        self._worker: _LineWorker | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        node_exe = _resolve_node_exe()
        self._worker = _LineWorker([node_exe, str(JSTS_HARNESS), "--mode", "worker"], timeout_s=self.timeout_s)
        ack = json.loads(
            self._worker.send_recv(
                json.dumps({
                    "init": {
                        "lang": self.language,
                        "source": self.source,
                        "entry": self.entry,
                        "instrument": self.instrument,
                    }
                }),
                wait_s=8.0,
            )
        )
        if not ack.get("ok"):
            raise RuntimeError(f"JS/TS worker init failed: {ack.get('error')}")

    def probe_one(self, inp: Any) -> dict[str, Any]:
        key = canonical_key(inp)
        if key in self.cache:
            return self.cache[key]
        res: dict[str, Any] | None = None
        for _attempt in range(2):
            try:
                assert self._worker is not None
                res = json.loads(self._worker.send_recv(json.dumps({"input": inp})))
                break
            except Exception as exc:
                self._start()
                res = {"ok": False, "outcome": {"exception": "Timeout"}, "covered_lines": [], "error": str(exc)}
        assert res is not None
        row = _normalize_probe_row(res)
        self.cache[key] = row
        return row

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __enter__(self) -> PersistentJsTsProber:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _instrument_java_source(source: str) -> str:
    _, java_exe = ensure_java_harness()
    proc = subprocess.run(
        [java_exe, "-cp", str(HERE), "JavaHarness", "--mode", "instrument"],
        input=source,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)["source"]


def _java_decode_expr(jtype: str, idx: int) -> str:
    if jtype == "boolean":
        return f'Boolean.parseBoolean(cols[{idx}])'
    if jtype == "Boolean":
        return f'("NULL".equals(cols[{idx}]) ? null : Boolean.valueOf(cols[{idx}]))'
    if jtype == "int":
        return f'Integer.parseInt(cols[{idx}])'
    if jtype == "Integer":
        return f'("NULL".equals(cols[{idx}]) ? null : Integer.valueOf(cols[{idx}]))'
    if jtype == "long":
        return f'Long.parseLong(cols[{idx}])'
    if jtype == "Long":
        return f'("NULL".equals(cols[{idx}]) ? null : Long.valueOf(cols[{idx}]))'
    if jtype == "double":
        return f'Double.parseDouble(cols[{idx}])'
    if jtype == "Double":
        return f'("NULL".equals(cols[{idx}]) ? null : Double.valueOf(cols[{idx}]))'
    if jtype == "float":
        return f'Float.parseFloat(cols[{idx}])'
    if jtype == "short":
        return f'Short.parseShort(cols[{idx}])'
    if jtype == "byte":
        return f'Byte.parseByte(cols[{idx}])'
    if jtype == "char":
        return f'decodeChar(cols[{idx}])'
    if jtype in ("String", "CharSequence"):
        return f'decodeStr(cols[{idx}])'
    if jtype == "char[]":
        return f'decodeChars(cols[{idx}])'
    if jtype == "byte[]":
        return f'decodeBytes(cols[{idx}])'
    if jtype == "int[]":
        return f'decodeInts(cols[{idx}])'
    if jtype == "long[]":
        return f'decodeLongs(cols[{idx}])'
    if jtype == "double[]":
        return f'decodeDoubles(cols[{idx}])'
    if jtype == "boolean[]":
        return f'decodeBools(cols[{idx}])'
    if jtype == "String[]":
        return f'decodeStrs(cols[{idx}])'
    raise ValueError(f"Unsupported Java parameter type: {jtype}")


def _encode_java_arg(val: Any, jtype: str) -> str:
    if jtype in ("boolean", "Boolean"):
        if jtype == "Boolean" and val is None:
            return "NULL"
        return "true" if bool(val) else "false"
    if jtype in ("int", "long", "short", "byte", "Integer", "Long"):
        if jtype in ("Integer", "Long") and val is None:
            return "NULL"
        return str(int(val))
    if jtype in ("double", "float", "Double"):
        if jtype == "Double" and val is None:
            return "NULL"
        return str(float(val))
    if jtype == "char":
        s = str(val) if val is not None else ""
        ch = s[0] if s else "\0"
        return "B64:" + base64.b64encode(ch.encode("utf-8")).decode("ascii")
    if jtype in ("String", "CharSequence"):
        if val is None:
            return "NULL"
        return "B64:" + base64.b64encode(str(val).encode("utf-8")).decode("ascii")
    if jtype == "char[]":
        if val is None:
            return "NULL"
        s = "".join(str(x) for x in val) if isinstance(val, list) else str(val)
        return "B64:" + base64.b64encode(s.encode("utf-8")).decode("ascii")
    if jtype == "byte[]":
        if val is None:
            return "NULL"
        if isinstance(val, list):
            raw = bytes(int(x) & 0xFF for x in val)
        else:
            raw = str(val).encode("utf-8")
        return "B64:" + base64.b64encode(raw).decode("ascii")
    if jtype == "int[]":
        if val is None:
            return "NULL"
        arr = [str(int(x)) for x in (val if isinstance(val, list) else [val])]
        return "ARR:" + ",".join(arr)
    if jtype == "long[]":
        if val is None:
            return "NULL"
        arr = [str(int(x)) for x in (val if isinstance(val, list) else [val])]
        return "LARR:" + ",".join(arr)
    if jtype == "double[]":
        if val is None:
            return "NULL"
        arr = [str(float(x)) for x in (val if isinstance(val, list) else [val])]
        return "DARR:" + ",".join(arr)
    if jtype == "boolean[]":
        if val is None:
            return "NULL"
        arr = ["true" if bool(x) else "false" for x in (val if isinstance(val, list) else [val])]
        return "BARR:" + ",".join(arr)
    if jtype == "String[]":
        if val is None:
            return "NULL"
        items = [
            "NULL" if x is None else ("B64:" + base64.b64encode(str(x).encode("utf-8")).decode("ascii"))
            for x in (val if isinstance(val, list) else [val])
        ]
        return "SARR:" + ",".join(items)
    raise ValueError(f"Unsupported Java arg type: {jtype}")


def _build_java_driver_source(entry_short: str, params_meta: list[dict[str, Any]], return_type: str) -> str:
    arg_exprs = ", ".join(_java_decode_expr(pm["javaType"], i) for i, pm in enumerate(params_meta))
    ret_ser = "valJson(res)"
    if return_type == "char":
        ret_ser = "jsonStr(String.valueOf(res))"
    elif return_type == "char[]":
        ret_ser = "res == null ? \"null\" : jsonStr(new String(res))"
    elif return_type == "byte[]":
        ret_ser = "bytesJson(res)"
    elif return_type == "int[]":
        ret_ser = "intsJson(res)"
    elif return_type == "long[]":
        ret_ser = "longsJson(res)"
    elif return_type == "double[]":
        ret_ser = "doublesJson(res)"
    elif return_type == "boolean[]":
        ret_ser = "boolsJson(res)"
    elif return_type == "String[]":
        ret_ser = "strsJson(res)"

    return "\n".join([
        "import java.io.*;",
        "import java.nio.charset.StandardCharsets;",
        "import java.util.*;",
        "",
        "class __Cov {",
        "    static final Set<Integer> lines = new TreeSet<>();",
        "    static int retLine = -1;",
        "    static void reset() { lines.clear(); retLine = -1; }",
        "    static void h(int l) { lines.add(l); }",
        "    static void r(int l) { retLine = l; }",
        "}",
        "",
        "public class Driver {",
        "    private static String decodeStr(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        if (s.startsWith("B64:")) return new String(Base64.getDecoder().decode(s.substring(4)), StandardCharsets.UTF_8);',
        "        return s;",
        "    }",
        "    private static char decodeChar(String s) {",
        "        String d = decodeStr(s);",
        "        return (d == null || d.isEmpty()) ? '\\0' : d.charAt(0);",
        "    }",
        "    private static char[] decodeChars(String s) {",
        "        String d = decodeStr(s);",
        "        return d == null ? null : d.toCharArray();",
        "    }",
        "    private static byte[] decodeBytes(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        if (s.startsWith("B64:")) return Base64.getDecoder().decode(s.substring(4));',
        "        return s.getBytes(StandardCharsets.UTF_8);",
        "    }",
        "    private static int[] decodeInts(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        String body = s.startsWith("ARR:") ? s.substring(4) : s;',
        "        if (body.isEmpty()) return new int[0];",
        '        String[] parts = body.split(",", -1);',
        "        int[] out = new int[parts.length];",
        "        for (int i = 0; i < parts.length; i++) out[i] = Integer.parseInt(parts[i]);",
        "        return out;",
        "    }",
        "    private static long[] decodeLongs(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        String body = s.startsWith("LARR:") ? s.substring(5) : s;',
        "        if (body.isEmpty()) return new long[0];",
        '        String[] parts = body.split(",", -1);',
        "        long[] out = new long[parts.length];",
        "        for (int i = 0; i < parts.length; i++) out[i] = Long.parseLong(parts[i]);",
        "        return out;",
        "    }",
        "    private static double[] decodeDoubles(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        String body = s.startsWith("DARR:") ? s.substring(5) : s;',
        "        if (body.isEmpty()) return new double[0];",
        '        String[] parts = body.split(",", -1);',
        "        double[] out = new double[parts.length];",
        "        for (int i = 0; i < parts.length; i++) out[i] = Double.parseDouble(parts[i]);",
        "        return out;",
        "    }",
        "    private static boolean[] decodeBools(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        String body = s.startsWith("BARR:") ? s.substring(5) : s;',
        "        if (body.isEmpty()) return new boolean[0];",
        '        String[] parts = body.split(",", -1);',
        "        boolean[] out = new boolean[parts.length];",
        "        for (int i = 0; i < parts.length; i++) out[i] = Boolean.parseBoolean(parts[i]);",
        "        return out;",
        "    }",
        "    private static String[] decodeStrs(String s) {",
        '        if ("NULL".equals(s)) return null;',
        '        String body = s.startsWith("SARR:") ? s.substring(5) : s;',
        "        if (body.isEmpty()) return new String[0];",
        '        String[] parts = body.split(",", -1);',
        "        String[] out = new String[parts.length];",
        "        for (int i = 0; i < parts.length; i++) out[i] = decodeStr(parts[i]);",
        "        return out;",
        "    }",
        "    private static String valJson(Object v) {",
        '        if (v == null) return "null";',
        "        if (v instanceof Boolean || v instanceof Integer || v instanceof Long || v instanceof Short || v instanceof Byte) return String.valueOf(v);",
        "        if (v instanceof Double d) {",
        '            if (d.isNaN()) return "{\\"__float\\":\\"NaN\\"}";',
        '            if (d.isInfinite()) return d > 0 ? "{\\"__float\\":\\"Infinity\\"}" : "{\\"__float\\":\\"-Infinity\\"}";',
        "            return String.valueOf(d);",
        "        }",
        "        if (v instanceof Float f) {",
        '            if (f.isNaN()) return "{\\"__float\\":\\"NaN\\"}";',
        '            if (f.isInfinite()) return f > 0 ? "{\\"__float\\":\\"Infinity\\"}" : "{\\"__float\\":\\"-Infinity\\"}";',
        "            return String.valueOf(f);",
        "        }",
        "        return jsonStr(String.valueOf(v));",
        "    }",
        "    private static String intsJson(int[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append(arr[i]); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String longsJson(long[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append(arr[i]); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String doublesJson(double[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append(valJson(arr[i])); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String boolsJson(boolean[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append(arr[i]); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String bytesJson(byte[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append((int) arr[i]); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String strsJson(String[] arr) {",
        '        if (arr == null) return "null";',
        '        StringBuilder sb = new StringBuilder("[");',
        '        for (int i = 0; i < arr.length; i++) { if (i > 0) sb.append(","); sb.append(arr[i] == null ? "null" : jsonStr(arr[i])); }',
        '        return sb.append("]").toString();',
        "    }",
        "    private static String jsonStr(String value) {",
        '        if (value == null) return "null";',
        "        StringBuilder sb = new StringBuilder(value.length() + 4);",
        "        sb.append('\"');",
        "        for (int i = 0; i < value.length(); i++) {",
        "            char ch = value.charAt(i);",
        "            switch (ch) {",
        '                case \'"\' -> sb.append("\\\\\\"");',
        '                case \'\\\\\' -> sb.append("\\\\\\\\");',
        '                case \'\\b\' -> sb.append("\\\\b");',
        '                case \'\\f\' -> sb.append("\\\\f");',
        '                case \'\\n\' -> sb.append("\\\\n");',
        '                case \'\\r\' -> sb.append("\\\\r");',
        '                case \'\\t\' -> sb.append("\\\\t");',
        "                default -> { if (ch < 0x20) sb.append(String.format(\"\\\\u%04x\", (int) ch)); else sb.append(ch); }",
        "            }",
        "        }",
        "        return sb.append('\"').toString();",
        "    }",
        "    public static void main(String[] args) throws Exception {",
        "        BufferedReader br = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));",
        "        String line;",
        "        while ((line = br.readLine()) != null) {",
        "            if (line.isEmpty()) continue;",
        '            String[] cols = line.split("\\t", -1);',
        "            __Cov.reset();",
        "            String outcomeJson;",
        "            try {",
        f"                var res = Solution.{entry_short}({arg_exprs});",
        f'                outcomeJson = "{{\\"value\\":" + ({ret_ser}) + "}}";',
        "            } catch (Throwable t) {",
        '                outcomeJson = "{\\"exception\\":" + jsonStr(t.getClass().getSimpleName()) + "}";',
        "            }",
        '            StringBuilder cov = new StringBuilder("[");',
        "            boolean first = true;",
        "            for (int ln : __Cov.lines) { if (!first) cov.append(','); first = false; cov.append(ln); }",
        '            cov.append("]");',
        '            String retField = __Cov.retLine >= 0 ? String.valueOf(__Cov.retLine) : "null";',
        '            System.out.println("{\\"ok\\":true,\\"outcome\\":" + outcomeJson + ",\\"covered_lines\\":" + cov + ",\\"returnLine\\":" + retField + "}");',
        "            System.out.flush();",
        "        }",
        "    }",
        "}",
    ])


class PersistentJavaProber:
    """Persistent JDK 21 worker with AST line-coverage tracing."""

    def __init__(
        self,
        source: str,
        entry: str,
        params: list[dict[str, Any]],
        return_type: str,
        instrument: bool = True,
        timeout_s: float = 12.0,
    ):
        self.source = source
        self.entry = entry
        self.short_entry = entry.split(".")[-1]
        self.params = params
        self.return_type = return_type
        self.instrument = instrument
        self.timeout_s = timeout_s
        self.cache: dict[str, dict[str, Any]] = {}
        self._tmp = tempfile.TemporaryDirectory(prefix="xlang_java_", ignore_cleanup_errors=True)
        self._dir = Path(self._tmp.name)
        self._worker: _LineWorker | None = None
        self._compile_and_start()

    def _compile_and_start(self) -> None:
        javac_exe, java_exe = ensure_java_harness()
        sol_src = _instrument_java_source(self.source) if self.instrument else self.source
        (self._dir / "Solution.java").write_text(sol_src, encoding="utf-8")
        driver_src = _build_java_driver_source(self.short_entry, self.params, self.return_type)
        (self._dir / "Driver.java").write_text(driver_src, encoding="utf-8")
        subprocess.run(
            [javac_exe, "-encoding", "UTF-8", "-d", str(self._dir), str(self._dir / "Solution.java"), str(self._dir / "Driver.java")],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self._java_exe = java_exe
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None:
            self._worker.close()
        self._worker = _LineWorker([self._java_exe, "-cp", str(self._dir), "Driver"], timeout_s=self.timeout_s)

    def probe_one(self, inp: Any) -> dict[str, Any]:
        key = canonical_key(inp)
        if key in self.cache:
            return self.cache[key]
        args = inp if isinstance(inp, list) else [inp]
        res: dict[str, Any] | None = None
        for _attempt in range(2):
            try:
                encoded = "\t".join(_encode_java_arg(v, pm["javaType"]) for v, pm in zip(args, self.params, strict=True))
                assert self._worker is not None
                res = json.loads(self._worker.send_recv(encoded))
                break
            except Exception as exc:
                self._start_worker()
                res = {"ok": False, "outcome": {"exception": "Timeout"}, "covered_lines": [], "error": str(exc)}
        assert res is not None
        row = _normalize_probe_row(res)
        self.cache[key] = row
        return row

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._tmp.cleanup()

    def __enter__(self) -> PersistentJavaProber:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _instrument_go_source(source: str) -> str:
    _, go_bin = ensure_go_harness()
    proc = subprocess.run(
        [go_bin, "-mode", "instrument"],
        input=json.dumps({"source": source}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)["source"]


def _build_go_main_source(
    entry: str,
    params_meta: list[dict[str, Any]],
    return_type: str,
    has_error: bool,
    instrument: bool,
) -> str:
    unmarshal_lines: list[str] = []
    call_args: list[str] = []
    for idx, pm in enumerate(params_meta):
        gt = pm["goType"]
        vname = f"a{idx}"
        call_args.append(vname)
        if gt == "[]byte":
            unmarshal_lines.append(
                f'        var {vname}Str string\n'
                f'        if err := json.Unmarshal(req.Args[{idx}], &{vname}Str); err != nil {{\n'
                f'            var {vname}Ints []byte\n'
                f'            _ = json.Unmarshal(req.Args[{idx}], &{vname}Ints)\n'
                f'            {vname}Str = string({vname}Ints)\n'
                f'        }}\n'
                f'        {vname} := []byte({vname}Str)'
            )
        elif gt in ("byte", "rune"):
            unmarshal_lines.append(
                f'        var {vname}Int int\n'
                f'        if err := json.Unmarshal(req.Args[{idx}], &{vname}Int); err != nil {{\n'
                f'            var {vname}Str string\n'
                f'            _ = json.Unmarshal(req.Args[{idx}], &{vname}Str)\n'
                f'            if len({vname}Str) > 0 {{ {vname}Int = int({vname}Str[0]) }}\n'
                f'        }}\n'
                f'        {vname} := {gt}({vname}Int)'
            )
        else:
            unmarshal_lines.append(
                f'        var {vname} {gt}\n'
                f'        if err := json.Unmarshal(req.Args[{idx}], &{vname}); err != nil {{\n'
                f'            emitErr("BadArgType")\n'
                f'            continue\n'
                f'        }}'
            )

    args_str = ", ".join(call_args)
    if has_error:
        call_block = f"val, err := {entry}({args_str})\n            if err != nil {{ return map[string]any{{\"exception\": \"error\"}} }}\n            return map[string]any{{\"value\": normVal(val)}}"
    else:
        call_block = f"val := {entry}({args_str})\n            return map[string]any{{\"value\": normVal(val)}}"

    cov_reset = "__covLines = map[int]bool{}; __covRetLine = 0" if instrument else ""
    cov_collect = (
        "cov := make([]int, 0, len(__covLines))\n"
        "        for k := range __covLines { cov = append(cov, k) }\n"
        "        sort.Ints(cov)\n"
        "        var retPtr *int\n"
        "        if __covRetLine > 0 { v := __covRetLine; retPtr = &v }"
        if instrument
        else "cov := []int{}\n        var retPtr *int"
    )

    ret_norm = """func normVal(v any) any {
    switch x := v.(type) {
    case float64:
        if math.IsNaN(x) { return map[string]string{"__float__": "NaN"} }
        if math.IsInf(x, 1) { return map[string]string{"__float__": "Infinity"} }
        if math.IsInf(x, -1) { return map[string]string{"__float__": "-Infinity"} }
        return x
    case []byte:
        return string(x)
    case byte:
        return int(x)
    case rune:
        return int(x)
    default:
        return x
    }
}"""
    # Avoid unused math import if not needed; actually import math and sort unconditionally since we use them in normVal & cov!
    return "\n".join([
        "package main",
        "",
        "import (",
        '    "bufio"',
        '    "encoding/json"',
        '    "fmt"',
        '    "math"',
        '    "os"',
        '    "sort"',
        ")",
        "",
        ret_norm,
        "",
        "func emitErr(name string) {",
        '    row, _ := json.Marshal(map[string]any{"ok": false, "outcome": map[string]any{"exception": name}, "covered_lines": []int{}, "error": name})',
        "    fmt.Println(string(row))",
        "}",
        "",
        "func main() {",
        "    scanner := bufio.NewScanner(os.Stdin)",
        "    scanner.Buffer(make([]byte, 1024*1024), 8*1024*1024)",
        "    for scanner.Scan() {",
        "        line := scanner.Text()",
        '        if line == "" { continue }',
        "        var req struct { Args []json.RawMessage `json:\"args\"` }",
        "        if err := json.Unmarshal([]byte(line), &req); err != nil {",
        '            emitErr("BadJSON")',
        "            continue",
        "        }",
        f"        if len(req.Args) != {len(params_meta)} {{",
        '            emitErr("ArgCount")',
        "            continue",
        "        }",
        *unmarshal_lines,
        f"        {cov_reset}",
        "        outcome := func() (res map[string]any) {",
        "            defer func() {",
        "                if r := recover(); r != nil {",
        '                    res = map[string]any{"exception": "panic"}',
        "                }",
        "            }()",
        f"            {call_block}",
        "        }()",
        f"        {cov_collect}",
        '        row, _ := json.Marshal(map[string]any{"ok": true, "outcome": outcome, "covered_lines": cov, "returnLine": retPtr})',
        "        fmt.Println(string(row))",
        "    }",
        "    _ = math.NaN",
        "    _ = sort.Ints",
        "}",
    ])


class PersistentGoProber:
    """Persistent compiled Go worker with AST line-coverage tracing."""

    def __init__(
        self,
        source: str,
        entry: str,
        params: list[dict[str, Any]],
        return_type: str,
        has_error: bool = False,
        instrument: bool = True,
        timeout_s: float = 12.0,
    ):
        self.source = source
        self.entry = entry
        self.params = params
        self.return_type = return_type
        self.has_error = has_error
        self.instrument = instrument
        self.timeout_s = timeout_s
        self.cache: dict[str, dict[str, Any]] = {}
        self._tmp = tempfile.TemporaryDirectory(prefix="xlang_go_", ignore_cleanup_errors=True)
        self._dir = Path(self._tmp.name)
        self._bin_path = self._dir / ("runner.exe" if sys.platform == "win32" else "runner")
        self._worker: _LineWorker | None = None
        self._build_and_start()

    def _build_and_start(self) -> None:
        go_exe = _resolve_go_exe()
        (self._dir / "go.mod").write_text("module target\n\ngo 1.24\n", encoding="utf-8")
        target_src = _instrument_go_source(self.source) if self.instrument else self.source
        target_src = re.sub(r"(?m)^package\s+\w+", "package main", target_src, count=1)
        (self._dir / "target.go").write_text(target_src, encoding="utf-8")
        (self._dir / "main.go").write_text(
            _build_go_main_source(self.entry, self.params, self.return_type, self.has_error, self.instrument),
            encoding="utf-8",
        )
        subprocess.run(
            [go_exe, "build", "-o", str(self._bin_path), "."],
            cwd=str(self._dir),
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None:
            self._worker.close()
        self._worker = _LineWorker([str(self._bin_path)], cwd=self._dir, timeout_s=self.timeout_s)

    def probe_one(self, inp: Any) -> dict[str, Any]:
        key = canonical_key(inp)
        if key in self.cache:
            return self.cache[key]
        args = inp if isinstance(inp, list) else [inp]
        try:
            assert self._worker is not None
            res = json.loads(self._worker.send_recv(json.dumps({"args": args})))
        except Exception as exc:
            self._start_worker()
            res = {"ok": False, "outcome": {"exception": "Timeout"}, "covered_lines": [], "error": str(exc)}
        row = _normalize_probe_row(res)
        self.cache[key] = row
        return row

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._tmp.cleanup()

    def __enter__(self) -> PersistentGoProber:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def open_prober(task: dict[str, Any], source: str | None = None, instrument: bool = True) -> Any:
    """Create the appropriate persistent native prober for a task's language."""
    lang = canonical_language(task["language"])
    src = source if source is not None else task["source"]
    if lang == "python":
        return PersistentPyProber(src, task["entry"], instrument=instrument)
    if lang in ("javascript", "typescript"):
        return PersistentJsTsProber(lang, src, task["entry"], instrument=instrument)
    if lang == "java":
        return PersistentJavaProber(
            src,
            task["entry"],
            task["params"],
            task["returnType"],
            instrument=instrument,
        )
    if lang == "go":
        return PersistentGoProber(
            src,
            task["entry"],
            task["params"],
            task["returnType"],
            has_error=bool(task.get("hasError", False)),
            instrument=instrument,
        )
    raise ValueError(f"Unsupported language: {lang}")


def execute_inputs_on_source(
    task: dict[str, Any],
    source: str,
    inputs: list[Any],
    instrument: bool = False,
) -> list[dict[str, Any]]:
    """Run all ``inputs`` natively on ``source`` and return structured execution rows."""
    with open_prober(task, source=source, instrument=instrument) as prober:
        rows: list[dict[str, Any]] = []
        for inp in inputs:
            res = prober.probe_one(inp)
            cov_sorted = sorted(res.get("covered_lines") or res.get("ruleLines") or ())
            rows.append({
                "input": inp,
                "ok": bool(res["ok"]),
                "outcome": res["outcome"],
                "covered_lines": cov_sorted,
                "ruleLines": cov_sorted,
                "returnLine": res.get("returnLine"),
            })
        return rows


# ---------------------------------------------------------------------------
# Polyglot Spec Normalization & Spec-Guided Input Synthesis
# ---------------------------------------------------------------------------

def _is_observable_polyglot_action(action: str) -> bool:
    s = action.strip()
    if not s:
        return False
    return bool(
        re.match(r"^(?:return\b|returns\b|throw\b|raises?\b|panic\s*\(|defer\s)", s)
        or s.startswith("=>")
    )


def _strip_polyglot_neg_chain(when: str) -> str:
    """Drop redundant leading negated clauses !(...) && ... when long, keeping the own guard readable."""
    s = when.strip()
    while len(s) > 105 and s.startswith("!("):
        depth = 0
        end_idx = -1
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
        if end_idx < 0:
            break
        rest = s[end_idx + 1 :].strip()
        if rest.startswith("&&"):
            s = rest[2:].strip()
        elif rest.startswith("and "):
            s = rest[4:].strip()
        else:
            break
    if len(s) > 120:
        s = s[:117].rstrip() + "..."
    return s


def build_polyglot_spec(language: str, source: str, entry: str) -> tuple[dict[str, Any], str]:
    """Extract and format a concise non-anchoring Agile-SOFL behavior contract from polyglot AST."""
    raw = extract_polyglot_rules(language, source, entry_name=entry)
    numbered_rules: list[dict[str, Any]] = []
    for idx, rule in enumerate(raw.get("rules", []), start=1):
        when = str(rule.get("when") or "default").strip()
        action = str(rule.get("action") or "").strip()
        line = int(rule.get("line") or 1)
        numbered_rules.append({
            "ruleNumber": idx,
            "priority": idx,
            "when": when,
            "action": action,
            "line": line,
        })

    normalized = {
        "entry": raw["entry"],
        "language": raw["language"],
        "cyclomaticComplexity": raw["cyclomaticComplexity"],
        "decisionCount": raw["decisionCount"],
        "maxNestingDepth": raw["maxNestingDepth"],
        "rules": numbered_rules,
    }

    lang_norm = canonical_language(language)
    if lang_norm == "python":
        try:
            from tool.method.spec_normalizer import (
                extract_ordered_rules,
                format_behavior_contract,
                normalize_rules,
            )

            py_raw = extract_ordered_rules(source, entry)
            py_spec = normalize_rules(py_raw)
            return normalized, format_behavior_contract(py_spec)
        except Exception:
            pass

    header = (
        "Behavioral Contract (implement the full structural refactoring requested above; "
        "preserve every externally visible rule outcome and evaluation precedence below without keeping the legacy control-flow structure):"
    )
    contract_lines = [header]

    display_rules: list[dict[str, Any]] = []
    for r in numbered_rules:
        when = r["when"]
        action = r["action"]
        if not _is_observable_polyglot_action(action):
            continue
        if re.search(r"(?:^|&&\s*|\band\s+)(?:for|while|do-while)\b", when):
            continue
        display_rules.append({
            "when": "default" if when == "default" else _strip_polyglot_neg_chain(when),
            "action": action,
        })

    if len(display_rules) <= 1:
        contract_lines.append(
            "- Observable Invariant Summary: preserve exact return values, exceptions, and boundary semantics across all inputs and edge cases."
        )
        if display_rules:
            last_r = display_rules[-1]
            if last_r["when"] != "default":
                contract_lines.append(f"- Final outcome (when {last_r['when']}): {last_r['action']}")
            else:
                contract_lines.append(f"- Final outcome: {last_r['action']}")
        elif numbered_rules:
            contract_lines.append(f"- Final outcome: {numbered_rules[-1]['action']}")
        else:
            contract_lines.append("- Final outcome: preserve exact return values and raised exceptions.")
        return normalized, "\n".join(contract_lines)

    max_display = 10
    omitted = 0
    shown = list(display_rules)
    if len(shown) > max_display:
        omitted = len(shown) - max_display
        shown = shown[: max_display - 1] + [shown[-1]]

    for pos, r in enumerate(shown, start=1):
        if omitted > 0 and pos == len(shown):
            contract_lines.append(
                f"... (+{omitted} additional intermediate rules omitted; preserve all observable outcomes)."
            )
        is_last = pos == len(shown)
        if r["when"] == "default" and is_last:
            contract_lines.append(f"- Default => {r['action']}")
        elif is_last and omitted > 0 and len(shown) == max_display:
            contract_lines.append(f"- Final Rule [{r['when']}] => {r['action']}")
        else:
            contract_lines.append(f"- Rule {pos} [{r['when']}] => {r['action']}")

    return normalized, "\n".join(contract_lines)


def _normalize_guard_to_py(guard: str) -> str:
    s = guard.strip()
    if not s or s == "default":
        return ""
    if s.startswith(("for ", "while ", "do-while ", "try", "finally", "catch ", "except ", "switch(")):
        return ""
    s = s.replace("&&", " and ").replace("||", " or ")
    s = s.replace("===", "==").replace("!==", "!=")
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = re.sub(r"\b(?:null|undefined|nil)\b", "None", s)
    s = re.sub(r"!\s*\(", "not (", s)
    s = re.sub(r"!([A-Za-z_]\w*(?:\.[A-Za-z_]\w*\([^)]*\))?)", r"not \1", s)
    s = re.sub(r"([A-Za-z_]\w*)\.equals\(([^)]+)\)", r"\1 == \2", s)
    s = re.sub(r"([A-Za-z_]\w*)\.startsWith\(([^)]+)\)", r"\1.startswith(\2)", s)
    s = re.sub(r"([A-Za-z_]\w*)\.endsWith\(([^)]+)\)", r"\1.endswith(\2)", s)
    s = re.sub(r"([A-Za-z_]\w*)\.(?:contains|includes)\(([^)]+)\)", r"\2 in \1", s)
    s = re.sub(r"strings\.HasPrefix\(\s*([A-Za-z_]\w*)\s*,\s*([^)]+)\)", r"\1.startswith(\2)", s)
    s = re.sub(r"strings\.HasSuffix\(\s*([A-Za-z_]\w*)\s*,\s*([^)]+)\)", r"\1.endswith(\2)", s)
    s = re.sub(r"strings\.Contains\(\s*([A-Za-z_]\w*)\s*,\s*([^)]+)\)", r"\2 in \1", s)
    s = re.sub(r"([A-Za-z_]\w*)\.length(?:\(\))?", r"len(\1)", s)
    return s


def _split_top_level_and(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_quote: str | None = None
    i = 0
    start = 0
    while i < len(expr):
        ch = expr[i]
        if in_quote:
            if ch == "\\" and i + 1 < len(expr):
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif depth == 0 and expr[i : i + 5] == " and ":
            parts.append(expr[start:i].strip())
            start = i + 5
            i += 5
            continue
        i += 1
    tail = expr[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_literals(rules: list[dict[str, Any]], source_text: str) -> tuple[list[int | float], list[str], bool]:
    ast_nums: list[int | float] = []
    strs: list[str] = []
    sees_null = False
    texts = [source_text] + [r.get("when", "") for r in rules] + [r.get("action", "") for r in rules]
    for txt in texts:
        if any(tok in txt for tok in ("None", "null", "undefined")):
            sees_null = True
        for m in re.finditer(r"(?<![A-Za-z_0-9.])0[xX]([0-9a-fA-F]+)\b", txt):
            hval = int(m.group(1), 16)
            if hval <= 1_000_000_000:
                for cand in (hval, hval - 1, hval + 1):
                    if cand not in ast_nums:
                        ast_nums.append(cand)
        for m in re.finditer(r"\b(\d+)\s*<<\s*(\d+)\b", txt):
            base_n, shift_n = int(m.group(1)), int(m.group(2))
            if 0 <= shift_n <= 28 and 0 < base_n <= 1024:
                sval = base_n << shift_n
                for cand in (sval, sval - 1, sval + 1, sval + 100_000):
                    if cand <= 1_000_000_000 and cand not in ast_nums:
                        ast_nums.append(cand)
        for m in re.finditer(r"(?<![A-Za-z_0-9.])(-?\d+(?:\.\d+)?)\b", txt):
            raw = m.group(1)
            val: int | float = float(raw) if "." in raw else int(raw)
            if abs(val) > 1_000_000_000:
                continue
            for cand in (val, val - 1, val + 1):
                if cand not in ast_nums:
                    ast_nums.append(cand)
        for m in re.finditer(r'"([^"\\]*(?:\\.[^"\\]*)*)"|\'([^\'\\]*(?:\\.[^\'\\]*)*)\'', txt):
            lit = m.group(1) if m.group(1) is not None else m.group(2)
            try:
                decoded = bytes(lit, "utf-8").decode("unicode_escape")
            except Exception:
                decoded = lit
            if len(decoded) <= 48 and decoded not in strs:
                strs.append(decoded)
    nums: list[int | float] = list(ast_nums)
    for d in (0, 1, -1):
        if d not in nums:
            nums.append(d)
    # Synthesize combined multi-character & adjacent literal strings for parser/encoder rules
    single_chars = [s for s in strs if len(s) == 1]
    if len(single_chars) >= 2:
        joined = "".join(single_chars)[:24]
        if joined not in strs:
            strs.insert(0, joined)
        for s1 in single_chars[:6]:
            for s2 in single_chars[:6]:
                comb = s1 + s2
                if comb not in strs:
                    strs.append(comb)
    return nums, strs, sees_null


def _coerce_arg_for_param(val: Any, pmeta: dict[str, Any], language: str) -> Any:
    ptype = pmeta["type"]
    jtype = pmeta.get("javaType", "")
    gtype = pmeta.get("goType", "")
    if ptype == "bool":
        return None if (jtype == "Boolean" and val is None) else bool(val)
    if ptype == "int":
        if jtype in ("Integer", "Long") and val is None:
            return None
        iv = int(val) if isinstance(val, (int, float, bool)) else 0
        if jtype == "char" or gtype in ("byte",):
            return max(0, min(127, iv))
        if jtype == "byte":
            return max(-128, min(127, iv))
        return iv
    if ptype == "float":
        if jtype == "Double" and val is None:
            return None
        return float(val) if isinstance(val, (int, float, bool)) else 0.0
    if ptype == "str":
        if val is None and language in ("python", "javascript", "typescript", "java") and jtype != "char":
            return None
        s = "" if val is None else str(val)
        if jtype == "char":
            return s[:1] if s else "a"
        return s
    if ptype == "list_int":
        if isinstance(val, list):
            return [int(x) if isinstance(x, (int, float, bool)) else 0 for x in val]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return [int(val)]
        return []
    if ptype == "list_str":
        if isinstance(val, list):
            return [str(x) if x is not None else "" for x in val]
        if isinstance(val, str):
            return [val] if val else []
        return []
    if ptype == "list":
        return val if isinstance(val, list) else [val]
    if ptype == "dict":
        return val if isinstance(val, dict) else {}
    return val


def _dedupe_values(items: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for x in items:
        k = canonical_key(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def _values_for_param(
    pmeta: dict[str, Any],
    nums: list[int | float],
    strs: list[str],
    sees_null: bool,
    language: str,
    seed_vals: list[Any] | None = None,
) -> list[Any]:
    ptype = pmeta["type"]
    jtype = pmeta.get("javaType", "")
    if ptype == "bool":
        vals_b: list[Any] = [False, True]
        if sees_null and jtype == "Boolean":
            vals_b.append(None)
        return vals_b
    if ptype == "int":
        base: list[Any] = [int(v) for v in nums if isinstance(v, (int, float))] + [-1, 0, 1, 2, 10, 100]
        if jtype == "char":
            return [0, 32, 48, 65, 97, 122]
        if sees_null and jtype in ("Integer", "Long"):
            base.append(None)
        return _dedupe_values(base)
    if ptype == "float":
        vals_f: list[Any] = [float(v) for v in nums] + [-1.0, 0.0, 0.5, 1.0, 2.5, 100.0]
        if sees_null and jtype == "Double":
            vals_f.append(None)
        return _dedupe_values(vals_f)
    if ptype == "str":
        if jtype == "char":
            chars = [s[0] for s in strs if s] + [" ", "a", "Z", "0", "_", "-"]
            return _dedupe_values(chars)
        unit_combos = [f"{n}{s}" for n in (1, 10) for s in strs[:8] if s and len(s) <= 5]
        prefix_combos = [f"{s1}{s2}" for s1 in strs[:6] for s2 in strs[:6] if s1 and s2 and len(s1) + len(s2) <= 16]
        single_lits = [s for s in strs if len(s) == 1][:4]
        delim_combos = [f"{s1}foo bar{s2}" for s1 in single_lits for s2 in single_lits]
        generic_formats = [
            "", " ", "a", "abc", "0", "1", "123456789", "-9223372036854775808",
            "9223372036854775807", "1.25", "-0.5", "1e+5", ".5",
            "true", "false", "a/b", "foo_bar", "  x  ",
            "a\\b\\nc\\td", "a\\'b # c", "https://user:pass@[::1]:8080/a/b?x=1#y",
            "https://example.com:8443/path%20here", "%zz", "%2e%2e/%2f",
            "2020-01-01T00:00:00+00:00", "2020-01-01T00:00:00+0000", "2020-01-01T00:00:00+0200",
            "bytes=0-10", "bytes=-5", "bytes=bad", "a b, c. d",
        ]
        cands: list[Any] = _dedupe_values(
            strs
            + unit_combos
            + delim_combos
            + prefix_combos[:18]
            + generic_formats
            + [f"{s}_x" for s in strs[:5] if s]
            + [s.upper() for s in strs[:5] if s]
            + [s.swapcase() for s in strs[:5] if s]
        )
        if sees_null and language in ("python", "javascript", "typescript", "java"):
            cands.append(None)
        return cands
    if ptype == "list_int":
        cands_li: list[Any] = [[], [0], [1], [-1, 0, 1], [1, 2, 3]]
        pos_bytes = [int(n) for n in nums if isinstance(n, (int, float)) and 0 <= int(n) <= 255]
        if jtype == "byte[]":
            signed_bytes = [b - 256 if b > 127 else b for b in pos_bytes]
            if signed_bytes:
                cands_li.insert(0, (signed_bytes + [0, 0, 0, 0])[:8])
                for b in signed_bytes[:6]:
                    cands_li.append([b, 0, 1, 2, 3, 4, 5, 6])
        elif pos_bytes:
            cands_li.insert(0, (pos_bytes + [0, 0, 0, 0])[:8])
        for n in nums[:6]:
            if isinstance(n, (int, float)):
                cands_li.append([int(n)])
        return _dedupe_values(cands_li)
    if ptype == "list_str":
        cands_ls: list[Any] = [[], [""], ["a"], ["a", "b"], ["["]]
        for s in strs[:6]:
            cands_ls.append([s])
        if len(strs) >= 2:
            cands_ls.append([strs[0], strs[1]])
        return _dedupe_values(cands_ls)
    if ptype == "list":
        return [[], [0], [1, 2], ["a", "b"], [None]]
    if ptype == "dict":
        return [{}, {"a": 1}, {"key": "value"}]
    # "any" / union: prioritize AST-extracted string/domain literals before [False, True, 0, 1, -1]
    raw_t = str(pmeta.get("tsType") or pmeta.get("rawType") or ptype or "").lower()
    str_seeds = [v for v in (seed_vals or ()) if isinstance(v, str)]
    is_str_or_union = (
        "str" in raw_t
        or "|" in raw_t
        or "'" in raw_t
        or '"' in raw_t
        or bool(strs)
        or bool(str_seeds)
    )
    ast_nums = [n for n in nums if n not in (0, 1, -1)]
    generic_tail: list[Any] = [
        False, True, 0, 1, -1, 2, "", "a", "0", "true", [], ["a"], ["a", "b"],
        [None], [1.5], ["1"], ["inf"], [{}], ["--opt", "val"], {}, {"a": 1},
    ]
    out: list[Any] = []
    if is_str_or_union:
        out.extend(strs[:12])
        out.extend(str_seeds[:4])
        out.extend(["", " ", "a", "__rs_unmatched__"])
        out.extend(ast_nums[:6])
        out.extend(generic_tail)
    else:
        out.extend(ast_nums[:8])
        out.extend(generic_tail)
        out.extend(strs[:10])
    out.extend(nums[:8])
    if sees_null and language != "go":
        out.append(None)
    return _dedupe_values(out)


def _z3_witnesses_for_task(
    guard_lists: list[list[str]],
    params_meta: list[dict[str, Any]],
    baseline: list[Any],
    language: str,
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Return (boundary_witnesses, conflict_witnesses) using Z3."""
    params = [p["name"] for p in params_meta]
    param_set = set(params)
    z3_types = {
        p["name"]: (
            p["type"] if p["type"] in ("int", "float", "bool", "str") else "any"
        )
        for p in params_meta
    }
    boundary: list[list[Any]] = []
    conflicts: list[list[Any]] = []

    with _Z3_LOCK:
        for guards in guard_lists:
            vars_env: dict[str, Any] = {}
            len_vars: dict[str, Any] = {}
            z_guards = [
                zg
                for g in guards
                if (zg := _guard_expr_to_z3(g, param_set, z3_types, vars_env, len_vars)) is not None
            ]
            if z_guards:
                sol = _solve_z3_constraints(z_guards, params, baseline, z3_types, vars_env, len_vars)
                if sol is not None:
                    boundary.append([_coerce_arg_for_param(v, pm, language) for v, pm in zip(sol, params_meta)])
            for g in guards:
                for lhs_ast, rhs_ast in _atomic_numeric_comparisons(g):
                    vars_b: dict[str, Any] = {}
                    len_b: dict[str, Any] = {}
                    z_base = [
                        zg
                        for gg in guards
                        if (zg := _guard_expr_to_z3(gg, param_set, z3_types, vars_b, len_b)) is not None
                    ]
                    lhs_z3 = _as_arith_z3(_ast_to_z3(lhs_ast, param_set, z3_types, vars_b, len_b))
                    rhs_z3 = _as_arith_z3(_ast_to_z3(rhs_ast, param_set, z3_types, vars_b, len_b))
                    if lhs_z3 is None or rhs_z3 is None:
                        continue
                    for offset in (-1, 0, 1):
                        sol_b = _solve_z3_constraints(
                            z_base + [lhs_z3 == rhs_z3 + offset],
                            params,
                            baseline,
                            z3_types,
                            vars_b,
                            len_b,
                        )
                        if sol_b is not None:
                            boundary.append([_coerce_arg_for_param(v, pm, language) for v, pm in zip(sol_b, params_meta)])

        for i in range(len(guard_lists)):
            for j in range(i + 1, len(guard_lists)):
                combined = guard_lists[i] + guard_lists[j]
                vars_c: dict[str, Any] = {}
                len_c: dict[str, Any] = {}
                z_both = [
                    zg
                    for g in combined
                    if (zg := _guard_expr_to_z3(g, param_set, z3_types, vars_c, len_c)) is not None
                ]
                if z_both:
                    sol_c = _solve_z3_constraints(z_both, params, baseline, z3_types, vars_c, len_c)
                    if sol_c is not None:
                        conflicts.append([_coerce_arg_for_param(v, pm, language) for v, pm in zip(sol_c, params_meta)])

    return boundary, conflicts


def _extra_spec_perturbations(
    params_meta: list[dict[str, Any]],
    seed_inputs: list[Any],
    nums: list[int | float],
    strs: list[str],
    language: str,
) -> list[list[Any]]:
    """Generate deterministic typed boundary/perturbation probes beyond seed literals."""
    rng = random.Random(4242)
    extra_per_param: list[list[Any]] = []
    for pm in params_meta:
        pt = pm["type"]
        jt = pm.get("javaType", "")
        if pt == "int":
            if jt == "char":
                extra_per_param.append([c for c in range(33, 127, 3)])
            elif jt == "byte":
                extra_per_param.append([-128, -64, -1, 0, 1, 16, 32, 64, 96, 127])
            else:
                vals_i = [n + off for n in nums[:6] if isinstance(n, int) for off in (-2, -1, 1, 2)]
                vals_i.extend([-999, -17, -3, 3, 4, 8, 12, 16, 20, 31, 63, 127, 256, 512, 1024, 4096])
                extra_per_param.append(_dedupe_values(vals_i))
        elif pt == "float":
            extra_per_param.append([-100.0, -2.5, -0.25, 0.0, 0.125, 1.0, 3.5, 12.5, 50.0, 1000.0])
        elif pt == "str":
            if jt == "char":
                extra_per_param.append(list("0123456789abcdefABCDEFxyzXYZ!@#$%^&*()_+-=/\\:;,.<>"))
            else:
                base_s = [s for s in strs[:8] if s]
                derived = (
                    [f"{s}!" for s in base_s]
                    + [f" {s} " for s in base_s]
                    + [f"{s}:{s}" for s in base_s]
                    + [
                        "", " ", "\t\r\n", "0000", "4111111111111111", "79927398713",
                        "0123456789", "abcDEF", "a/b/c/d", "foo-bar-baz", "k1=v1&k2=v2",
                        "http://127.0.0.1:8080/x", "https://[::1]/a", "+01:00", "-05:30",
                    ]
                )
                extra_per_param.append(_dedupe_values(derived))
        elif pt == "list_int":
            extra_per_param.append([[], [0, 1], [-1, -2], [10, 20, 30, 40], [1, 1, 2, 3, 5, 8], [127, -128, 0, 1]])
        elif pt == "list_str":
            extra_per_param.append([[], ["x"], ["x", "y", "z"], ["1", "2", "3"], ["", " ", "a"]])
        elif pt == "list":
            extra_per_param.append([[], [True, True, True, True], [False, False, False, False], [1, 2, 3]])
        elif pt == "dict":
            extra_per_param.append([{}, {"x": 1}, {"k": "v", "n": 2}, {"a": True, "b": False}])
        elif pt == "bool":
            extra_per_param.append([False, True])
        else:
            any_extra: list[Any] = []
            if strs:
                any_extra.extend(strs[:6])
            any_extra.extend([-5, 0, 1, 3, 17, 2.5, "", " ", "xyz", "42", False, True, [], ["x"], {}])
            extra_per_param.append(_dedupe_values(any_extra))

    out: list[list[Any]] = []
    base = list(seed_inputs[0]) if seed_inputs and isinstance(seed_inputs[0], list) and len(seed_inputs[0]) == len(params_meta) else [
        _coerce_arg_for_param(0, pm, language) for pm in params_meta
    ]
    for idx, vals in enumerate(extra_per_param):
        for v in vals:
            row = list(base)
            row[idx] = copy.deepcopy(v)
            out.append(row)
    for _ in range(120):
        out.append([copy.deepcopy(rng.choice(vals)) for vals in extra_per_param])
    return out


def _fb_covered_lines(fb: dict[str, Any]) -> set[int]:
    raw = fb.get("covered_lines") or fb.get("ruleLines") or ()
    return {int(x) for x in raw if isinstance(x, int)}


def _is_unintended_polyglot_crash(
    fb: dict[str, Any],
    language: str,
    source_text: str,
    explicit_raise_lines: set[int],
    explicit_exc_types: set[str],
) -> bool:
    """Return True for undeclared runtime/type-confusion crashes in polyglot probes."""
    out = fb.get("outcome")
    if not isinstance(out, dict) or not out.get("exception"):
        return False
    exc_name = str(out.get("exception") or "")
    if language == "python":
        return is_unintended_builtin_crash(
            {"outcome": out, "returnLine": fb.get("returnLine")},
            explicit_raise_lines,
            explicit_exc_types,
        )
    if language in ("javascript", "typescript"):
        return exc_name in ("TypeError", "ReferenceError") and exc_name not in source_text
    if language == "java":
        return (
            exc_name
            in (
                "NullPointerException",
                "ClassCastException",
                "ArrayIndexOutOfBoundsException",
                "StringIndexOutOfBoundsException",
                "NumberFormatException",
            )
            and exc_name not in source_text
        )
    if language == "go":
        return exc_name == "panic" and "panic(" not in source_text
    return False


def synthesize_polyglot_spec_inputs(
    task: dict[str, Any],
    normalized_spec: dict[str, Any],
    seed_inputs: list[Any],
    probe_fn: Callable[[Any], dict[str, Any]],
    exclude_inputs: list[Any] = (),
    max_keep: int = 24,
    reject_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Synthesize spec-guided check inputs (RefactorSeal) strictly disjoint from O_eval and seeds."""
    lang = canonical_language(task["language"])
    source_text = str(task.get("source") or "")
    params_meta = task["params"]
    rules = normalized_spec.get("rules", [])
    target_lines = {int(r["line"]) for r in rules if isinstance(r.get("line"), int)}

    guard_lists: list[list[str]] = []
    for r in rules:
        py_g = _normalize_guard_to_py(r.get("when", ""))
        if py_g:
            clauses = _split_top_level_and(py_g)
            if clauses:
                guard_lists.append(clauses)

    nums, strs, sees_null = _extract_literals(rules, source_text)
    base_seed = list(seed_inputs[0]) if seed_inputs and isinstance(seed_inputs[0], list) else [
        _coerce_arg_for_param(0, pm, lang) for pm in params_meta
    ]

    z3_boundary, z3_conflicts = _z3_witnesses_for_task(guard_lists, params_meta, base_seed, lang)

    seed_vals_per_param = [
        [s[idx] for s in seed_inputs if isinstance(s, list) and idx < len(s)]
        for idx in range(len(params_meta))
    ]
    # Literal & boundary probes across all seed baselines
    per_param_vals = [
        _values_for_param(pm, nums, strs, sees_null, lang, seed_vals=seed_vals_per_param[idx])
        for idx, pm in enumerate(params_meta)
    ]
    lit_cands: list[list[Any]] = []
    for s in seed_inputs[:3]:
        if not isinstance(s, list) or len(s) != len(params_meta):
            continue
        for idx in range(len(params_meta)):
            for val in per_param_vals[idx]:
                row = list(s)
                row[idx] = val
                lit_cands.append(row)

    # Conflict string & multi-parameter cross combinations
    conflict_cands: list[list[Any]] = list(z3_conflicts)
    if len(params_meta) >= 2:
        for v0 in per_param_vals[0][:6]:
            for v1 in per_param_vals[1][:6]:
                row = list(base_seed)
                row[0] = v0
                row[1] = v1
                conflict_cands.append(row)
    if len(strs) >= 2:
        combos = []
        for i, s1 in enumerate(strs[:6]):
            for s2 in strs[i + 1 : 6]:
                if s1 and s2:
                    combos.extend([s1 + s2, s2 + s1, f"{s1}_{s2}"])
        for idx, pm in enumerate(params_meta):
            if pm["type"] in ("str", "any") and pm.get("javaType", "") != "char":
                for cstr in combos:
                    row = list(base_seed)
                    row[idx] = cstr
                    conflict_cands.append(row)

    explicit_raise_lines, explicit_exc_types = (
        extract_explicit_raise_info(source_text, str(task.get("entry") or ""))
        if lang == "python"
        else (set(), set())
    )

    forbidden_keys = {canonical_key(x) for x in seed_inputs} | {canonical_key(x) for x in exclude_inputs}
    seen_keys = set(forbidden_keys)
    covered_lines: set[int] = set()
    for s in seed_inputs:
        fb = probe_fn(s)
        if fb["ok"]:
            covered_lines |= _fb_covered_lines(fb)

    pool: list[dict[str, Any]] = []

    def _register(cands: list[list[Any]], kind: str, cap: int = 96) -> None:
        checked = 0
        for row in cands:
            if checked >= cap:
                break
            k = canonical_key(row)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            checked += 1
            fb = probe_fn(row)
            if not fb.get("ok"):
                continue
            if _is_unintended_polyglot_crash(fb, lang, source_text, explicit_raise_lines, explicit_exc_types):
                continue
            if reject_fn is not None and reject_fn(fb):
                continue
            fb_lines = _fb_covered_lines(fb)
            covered_lines.update(fb_lines)
            out_dict = fb.get("outcome") or {}
            exc_name = out_dict.get("exception") if isinstance(out_dict, dict) else None
            sig = (fb.get("returnLine"), exc_name)
            out_key = canonical_key(out_dict) if isinstance(out_dict, dict) else None
            pool.append(
                {
                    "input": row,
                    "kind": kind,
                    "lines": fb_lines,
                    "sig": sig,
                    "outcome_key": out_key,
                    "is_exc": bool(exc_name),
                    "key": k,
                }
            )

    _register(conflict_cands, "conflict", cap=72)
    _register(z3_boundary + lit_cands, "boundary", cap=112)
    if len(pool) < max_keep:
        _register(_extra_spec_perturbations(params_meta, seed_inputs, nums, strs, lang), "boundary", cap=120)

    # Greedy selection maximizing distinct rule lines + outcomes + conflicts while capping exceptions at <= 20%
    max_exc_total = max_keep // 5 if max_keep > 0 else 0
    max_exc_per_sig = 1 if max_exc_total <= 2 else 2
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    cov_sel: set[int] = set()
    seen_sigs: set[tuple[Any, Any]] = set()
    seen_outcomes: set[str] = set()
    exc_total = 0
    exc_by_sig: dict[tuple[Any, Any], int] = {}
    remaining = list(pool)

    def _can_pick(item: dict[str, Any]) -> bool:
        if not item["is_exc"]:
            return True
        return exc_total < max_exc_total and exc_by_sig.get(item["sig"], 0) < max_exc_per_sig

    def _commit(item: dict[str, Any]) -> None:
        nonlocal exc_total
        selected.append(item)
        selected_keys.add(item["key"])
        cov_sel.update(item["lines"])
        seen_sigs.add(item["sig"])
        if item["outcome_key"] is not None:
            seen_outcomes.add(item["outcome_key"])
        if item["is_exc"]:
            exc_total += 1
            exc_by_sig[item["sig"]] = exc_by_sig.get(item["sig"], 0) + 1

    while len(selected) < max_keep and remaining:
        best_idx = -1
        best_score = (0, 0, 0, 0, 0, 0)
        for idx, item in enumerate(remaining):
            if not _can_pick(item):
                continue
            gain = len((item["lines"] & target_lines) - cov_sel)
            sig_gain = 1 if item["sig"] not in seen_sigs else 0
            out_gain = (
                1
                if (not item["is_exc"] and item["outcome_key"] is not None and item["outcome_key"] not in seen_outcomes)
                else 0
            )
            line_gain = len(item["lines"] - cov_sel)
            prio = 1 if item["kind"] == "conflict" else 0
            non_exc_prio = 0 if item["is_exc"] else 1
            score = (gain, sig_gain, out_gain, line_gain, prio, non_exc_prio)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0 or max(best_score[:4]) == 0:
            break
        _commit(remaining.pop(best_idx))

    # Fill remaining slots prioritizing non-exception discriminating rows, strictly respecting <= 20% exc cap
    non_exc_rem = [it for it in remaining if not it["is_exc"]]
    non_exc_rem.sort(
        key=lambda it: (
            0 if it["kind"] == "conflict" else 1,
            0 if (it["outcome_key"] is not None and it["outcome_key"] not in seen_outcomes) else 1,
        )
    )
    for item in non_exc_rem:
        if len(selected) >= max_keep:
            break
        if item["key"] not in selected_keys:
            _commit(item)

    if len(selected) < max_keep:
        exc_rem = [it for it in remaining if it["is_exc"]]
        exc_rem.sort(key=lambda it: 0 if it["kind"] == "conflict" else 1)
        for item in exc_rem:
            if len(selected) >= max_keep:
                break
            if item["key"] not in selected_keys and _can_pick(item):
                _commit(item)

    check_inputs = [it["input"] for it in selected]
    assert_disjoint(check_inputs, exclude_inputs, label="polyglot_spec:exclude")
    assert_disjoint(check_inputs, seed_inputs, label="polyglot_spec:seed")

    counts = {"boundary": 0, "conflict": 0}
    for it in selected:
        counts[it["kind"]] = counts.get(it["kind"], 0) + 1
    cov_pct = round(100.0 * len(covered_lines & target_lines) / len(target_lines), 2) if target_lines else 100.0

    return {
        "check_inputs": check_inputs,
        "stats": {
            "boundary": counts["boundary"],
            "conflict": counts["conflict"],
            "model_assisted": 0,
            "rule_coverage_pct": cov_pct,
        },
    }


# ---------------------------------------------------------------------------
# Seed & Independent O_eval Suite Construction
# ---------------------------------------------------------------------------

def generate_nominal_ordinary_candidates(
    params_meta: list[dict[str, Any]],
    language: str,
    rng_seed: int = 101,
) -> list[list[Any]]:
    """Generate strictly typical nominal/happy-path inputs (NO null/empty/zero/negative corners)."""
    rng = random.Random(rng_seed)
    per_param: list[list[Any]] = []
    for pm in params_meta:
        pt = pm["type"]
        jt = pm.get("javaType", "")
        gt = pm.get("goType", "")
        if pt == "bool":
            per_param.append([True, False])
        elif pt == "int":
            if jt == "char":
                per_param.append([48, 49, 57, 65, 97, 98, 102, 120])
            elif jt == "byte":
                per_param.append([1, 2, 4, 10, 48, 65])
            else:
                per_param.append([1, 2, 3, 4, 5, 10, 25, 42])
        elif pt == "float":
            per_param.append([0.5, 0.75, 1.5, 2.5, 10.5, 3.25])
        elif pt == "str":
            if jt == "char":
                per_param.append(["a", "b", "f", "0", "1", "9", "A", "Z"])
            elif gt == "[]byte":
                per_param.append(["alpha", "12345", "hello world", "42", "sample-1"])
            else:
                per_param.append([
                    "alpha", "hello", "sample", "user_name", "item-1", "12345",
                    "42", "10MB", "v1.2.3", "https://example.com/a", "foo/bar",
                ])
        elif pt == "list_int":
            per_param.append([[1, 2, 3, 4], [48, 49, 50, 51, 52], [10, 20, 30]])
        elif pt == "list_str":
            per_param.append([["alpha", "beta"], ["one", "two", "three"], ["10", "20"]])
        elif pt == "list":
            if jt == "boolean[]":
                per_param.append([
                    [True, False, True, False, True, True, False, False],
                    [False, True, True, False, False, True, False, True],
                    [True, True, False, True, True, False, True, False],
                ])
            else:
                per_param.append([[1, 2, 3, 4], ["alpha", "beta"]])
        elif pt == "dict":
            per_param.append([{"name": "alpha", "value": 1}, {"key": "sample"}, {"a": 1, "b": 2}])
        else:
            per_param.append([2, 5, 10, 2.5, "alpha", "hello", "12345", "true", "false", True, False, [1, 2], ["alpha", "beta"], ["one", "two", "three"], ["foo", "bar"], {"key": "sample"}])

    cands: list[list[Any]] = []
    max_len = max(len(v) for v in per_param)
    for idx in range(max_len):
        cands.append([copy.deepcopy(vals[idx % len(vals)]) for vals in per_param])
    base = [vals[0] for vals in per_param]
    for p_idx, vals in enumerate(per_param):
        for v in vals:
            row = list(base)
            row[p_idx] = copy.deepcopy(v)
            cands.append(row)
    for _ in range(140):
        cands.append([copy.deepcopy(rng.choice(vals)) for vals in per_param])

    deduped: list[list[Any]] = []
    seen: set[str] = set()
    for c in cands:
        k = canonical_key(c)
        if k not in seen:
            seen.add(k)
            deduped.append(c)
    return deduped


def generate_typed_seed_candidates(params_meta: list[dict[str, Any]], language: str, rng_seed: int = 101) -> list[list[Any]]:
    """Generate diverse corner/boundary/type-valid input tuples WITHOUT inspecting source AST."""
    rng = random.Random(rng_seed)
    per_param: list[list[Any]] = []
    for pm in params_meta:
        pt = pm["type"]
        jt = pm.get("javaType", "")
        if pt == "bool":
            per_param.append([False, True])
        elif pt == "int":
            if jt == "char":
                per_param.append([0, 32, 48, 65, 90, 97, 122, 95])
            elif jt == "byte":
                per_param.append([0, 1, -1, -128, 127, 10, 65])
            else:
                per_param.append([0, 1, -1, -2, 2, 5, 10, -10, 42, 100, -100, 999])
        elif pt == "float":
            per_param.append([0.0, 1.0, -1.0, 0.5, -0.5, 2.5, 10.0, -3.5, 100.0])
        elif pt == "str":
            if jt == "char":
                per_param.append([" ", "\t", "0", "a", "Z", "_", "/", "-"])
            else:
                vals: list[Any] = [
                    "", " ", "\t", "\n", "a", "0", "1", "-1", "true", "false",
                    "null", "undefined", "None", "a/b", "foo_bar", "  x  ",
                    "A_B", "v1.2.3", "https://example.com/a", "foo=bar", "127.0.0.1",
                ]
                if language in ("python", "javascript", "typescript", "java"):
                    vals.append(None)
                per_param.append(vals)
        elif pt == "list_int":
            per_param.append([[], [0], [-1], [1], [0, 0], [-1, 0, 1], [1, 2, 3]])
        elif pt == "list_str":
            per_param.append([[], [""], [" "], ["a"], ["a", ""], ["foo", "bar", "baz"]])
        elif pt == "list":
            per_param.append([[], [0], [None], [1, 2], ["", "a"]])
        elif pt == "dict":
            per_param.append([{}, {"": ""}, {"a": 0}, {"x": None}, {"name": "test", "value": 1}])
        else:
            vals_any: list[Any] = [0, 1, -1, 0.0, 2.5, "", " ", "0", "true", "false", False, True, [], [""], {}]
            if language != "go":
                vals_any.append(None)
            per_param.append(vals_any)

    cands: list[list[Any]] = []
    # Diagonal & single-axis sweep
    max_len = max(len(v) for v in per_param)
    for idx in range(max_len):
        cands.append([copy.deepcopy(vals[idx % len(vals)]) for vals in per_param])
    base = [vals[0] for vals in per_param]
    for p_idx, vals in enumerate(per_param):
        for v in vals:
            row = list(base)
            row[p_idx] = copy.deepcopy(v)
            cands.append(row)
    # Deterministic random combinations
    for _ in range(120):
        cands.append([copy.deepcopy(rng.choice(vals)) for vals in per_param])

    deduped: list[list[Any]] = []
    seen: set[str] = set()
    for c in cands:
        k = canonical_key(c)
        if k not in seen:
            seen.add(k)
            deduped.append(c)
    return deduped


def build_independent_eval_inputs(
    params_meta: list[dict[str, Any]],
    language: str,
    ordinary_inputs: list[list[Any]],
    prober: Any,
    target_count: int = 20,
    rng_seed: int = 99991,
    source_text: str = "",
    rules: list[dict[str, Any]] | None = None,
    exclude_inputs: list[Any] | None = None,
) -> list[list[Any]]:
    """Independently synthesize 16-24 corner/boundary/diverse O_eval inputs disjoint from ordinary and exclude_inputs."""
    rng = random.Random(rng_seed)
    ord_keys = {canonical_key(x) for x in ordinary_inputs}
    excl_list = list(exclude_inputs or [])
    seen = ord_keys | {canonical_key(x) for x in excl_list}

    rules_list = list(rules or [])
    target_lines = {int(r["line"]) for r in rules_list if isinstance(r.get("line"), int)}
    nums, strs, sees_null = _extract_literals(rules_list, source_text) if source_text else ([0, 1, -1], [], False)

    # Independent pools emphasizing boundary/empty/null/negative/domain-literal combinations
    ind_pool = generate_typed_seed_candidates(params_meta, language, rng_seed=rng_seed)
    mut_pool = naive_diff_inputs(ordinary_inputs, exclude_inputs=list(ordinary_inputs) + excl_list, max_count=64)
    seed_vals_per_param = [
        [s[idx] for s in ordinary_inputs if isinstance(s, list) and idx < len(s)]
        for idx in range(len(params_meta))
    ]
    per_param_lit_vals = [
        _values_for_param(pm, nums, strs, sees_null, language, seed_vals=seed_vals_per_param[idx])
        for idx, pm in enumerate(params_meta)
    ]

    raw_cands: list[Any] = []
    # Domain-literal single-axis, diagonal, & pairwise combinations across parameters
    base_zero = [_coerce_arg_for_param(0, pm, language) for pm in params_meta]
    alt_bases = [list(base_zero)]
    if ordinary_inputs and isinstance(ordinary_inputs[0], list) and len(ordinary_inputs[0]) == len(params_meta):
        alt_bases.append(list(ordinary_inputs[0]))
    if len(params_meta) >= 2:
        alt_bases.append([vals[min(1, len(vals) - 1)] for vals in per_param_lit_vals])

    for base_row in alt_bases:
        for idx, vals in enumerate(per_param_lit_vals):
            for v in vals:
                row = list(base_row)
                row[idx] = v
                raw_cands.append(row)

    # Pairwise cross combinations for multi-param functions (hits nested multi-param guards!)
    if len(params_meta) >= 2:
        cap_i = 28 if len(params_meta) == 2 else 14
        for i in range(len(params_meta)):
            for j in range(i + 1, len(params_meta)):
                for vi in per_param_lit_vals[i][:cap_i]:
                    for vj in per_param_lit_vals[j][:cap_i]:
                        for base_t in alt_bases[:2]:
                            row = list(base_t)
                            row[i] = vi
                            row[j] = vj
                            raw_cands.append(row)
        # Length/index aware combinations when pairing string/list params with int params
        seq_idxs = [i for i, pm in enumerate(params_meta) if pm["type"] in ("str", "list_int", "list_str", "list")]
        int_idxs = [i for i, pm in enumerate(params_meta) if pm["type"] == "int" and pm.get("javaType", "") != "char"]
        for si in seq_idxs:
            for sv in per_param_lit_vals[si][:32]:
                if isinstance(sv, (str, list)):
                    slen = len(sv)
                    for ii in int_idxs:
                        for iv in {0, 1, 2, 3, max(0, slen - 2), max(0, slen - 1), slen, slen + 1, max(0, slen // 2)}:
                            for base_t in alt_bases[:2]:
                                row = list(base_t)
                                row[si] = sv
                                row[ii] = iv
                                raw_cands.append(row)

    for c in ind_pool + mut_pool:
        if isinstance(c, list) and len(c) == len(params_meta):
            coerced = [_coerce_arg_for_param(v, pm, language) for v, pm in zip(c, params_meta)]
            raw_cands.append(coerced)

    for _ in range(220):
        if len(raw_cands) >= 520:
            break
        if per_param_lit_vals and rng.random() < 0.7:
            raw_cands.append([copy.deepcopy(rng.choice(vals)) for vals in per_param_lit_vals])
            continue
        row = []
        for pm in params_meta:
            pt = pm["type"]
            jt = pm.get("javaType", "")
            if pt == "bool":
                row.append(rng.choice([False, True]))
            elif pt == "int":
                if jt == "char":
                    row.append(rng.choice([0, 9, 32, 45, 48, 57, 65, 90, 97, 122]))
                else:
                    row.append(rng.choice([-1000, -100, -7, -2, -1, 0, 1, 2, 3, 7, 15, 64, 255, 1024]))
            elif pt == "float":
                row.append(rng.choice([-12.5, -1.0, -0.5, 0.0, 0.25, 1.0, 1.5, 3.14, 99.9]))
            elif pt == "str":
                s = rng.choice(["", " ", "\t", "\n", "0", "-1", "x", "ab", "foo", "BAR", "true", "false", "a/b/c", "k=v", "  hello  ", "pre_fix", "x-y-z"])
                row.append((s[:1] or " ") if jt == "char" else s)
            elif pt == "list_int":
                row.append(rng.choice([[], [0], [-1], [2], [0, 0], [-5, 10], [1, 2, 3, 4]]))
            elif pt == "list_str":
                row.append(rng.choice([[], [""], ["x"], ["x", "y"], ["one", "two", "three"]]))
            elif pt == "list":
                if jt == "boolean[]":
                    row.append(rng.choice([[], [True], [False], [True, False, True, False], [False, False, True, True]]))
                else:
                    row.append(rng.choice([[], [0], [None], [1], ["x", "y"]]))
            elif pt == "dict":
                row.append(rng.choice([{}, {"": 0}, {"k": "v"}, {"a": 1, "b": 2}]))
            else:
                row.append(rng.choice([False, True, -3, -1, 0, 1, 7, 1.5, "", " ", "xyz", "0", [], {}]))
        raw_cands.append(row)

    lang = canonical_language(language)
    explicit_raise_lines, explicit_exc_types = (
        extract_explicit_raise_info(source_text, "")
        if (source_text and lang == "python")
        else (set(), set())
    )
    valid_records: list[dict[str, Any]] = []
    for cand in raw_cands:
        k = canonical_key(cand)
        if k in seen:
            continue
        seen.add(k)
        r1 = prober.probe_one(cand)
        if not r1.get("ok"):
            continue
        if source_text and _is_unintended_polyglot_crash(r1, lang, source_text, explicit_raise_lines, explicit_exc_types):
            continue
        out_dict = r1.get("outcome")
        is_exc = isinstance(out_dict, dict) and bool(out_dict.get("exception"))
        valid_records.append({
            "input": cand,
            "outcome_key": canonical_key(out_dict),
            "ret_line": r1.get("returnLine"),
            "lines": _fb_covered_lines(r1),
            "is_exc": is_exc,
        })
        if len(valid_records) >= 360:
            break

    # Prioritize distinct spec rule lines covered, distinct return lines, and distinct outcomes
    # while capping exception rows at <= 20% unless non-exception candidates cannot fill target_count.
    max_exc_eval = target_count // 5 if target_count > 0 else 0
    exc_eval_count = 0
    selected: list[list[Any]] = []
    seen_outcomes: set[str] = set()
    seen_rets: set[Any] = set()
    cov_target_lines: set[int] = set()
    cov_lines: set[int] = set()
    remaining = list(valid_records)

    while len(selected) < target_count and remaining:
        has_non_exc = any(not rec["is_exc"] for rec in remaining)
        best_idx = -1
        best_score = (-1, -1, -1, -1, -1)
        for idx, rec in enumerate(remaining):
            if rec["is_exc"] and exc_eval_count >= max_exc_eval and has_non_exc:
                continue
            target_gain = len((rec["lines"] & target_lines) - cov_target_lines) if target_lines else 0
            ret_gain = 1 if (rec["ret_line"] is not None and rec["ret_line"] not in seen_rets) else 0
            out_gain = 1 if rec["outcome_key"] not in seen_outcomes else 0
            line_gain = len(rec["lines"] - cov_lines)
            non_exc_prio = 0 if rec["is_exc"] else 1
            score = (target_gain, ret_gain, out_gain, line_gain, non_exc_prio)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            best_idx = 0
        chosen = remaining.pop(best_idx)
        selected.append(chosen["input"])
        if chosen["is_exc"]:
            exc_eval_count += 1
        if chosen["ret_line"] is not None:
            seen_rets.add(chosen["ret_line"])
        seen_outcomes.add(chosen["outcome_key"])
        cov_target_lines.update(chosen["lines"] & target_lines)
        cov_lines.update(chosen["lines"])

    assert_disjoint(selected, ordinary_inputs, label="build_independent_eval_inputs")
    return selected


# ---------------------------------------------------------------------------
# Structural Quality Check M_t(e) per Language
# ---------------------------------------------------------------------------

def compute_python_if_nesting_depth(fn_node: ast.AST) -> int:
    """Compute max nested `if` statement depth (ignoring loops, match/switch, try, and ternary expressions)."""
    max_d = 0

    def _walk_stmts(stmts: list[ast.stmt], depth: int) -> None:
        for st in stmts:
            if isinstance(st, ast.If):
                _walk_if(st, depth, is_elif=False)
            elif isinstance(st, ast.Match):
                for case in st.cases:
                    _walk_stmts(case.body, depth)
            elif isinstance(st, ast.Try):
                _walk_stmts(st.body, depth)
                for h in st.handlers:
                    _walk_stmts(h.body, depth)
                _walk_stmts(st.orelse, depth)
                _walk_stmts(st.finalbody, depth)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _walk_stmts(st.body, depth)
                orelse = getattr(st, "orelse", None)
                if orelse:
                    _walk_stmts(orelse, depth)

    def _walk_if(stmt: ast.If, depth: int, is_elif: bool) -> None:
        nonlocal max_d
        nd = depth if is_elif else depth + 1
        max_d = max(max_d, nd)
        _walk_stmts(stmt.body, nd)
        if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
            _walk_if(stmt.orelse[0], nd, is_elif=True)
        elif stmt.orelse:
            _walk_stmts(stmt.orelse, nd)

    body = getattr(fn_node, "body", None)
    if isinstance(body, list):
        _walk_stmts(body, 0)
    return max_d


def _check_python_structure(before: str, after: str, entry: str, refactor_kind: str) -> tuple[bool, str]:
    try:
        tree_b = ast.parse(before)
        tree_a = ast.parse(after)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    def _collect_funcs(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
        out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[node.name] = node
            elif isinstance(node, ast.ClassDef):
                for mem in node.body:
                    if isinstance(mem, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        out[f"{node.name}.{mem.name}"] = mem
        return out

    fb = _collect_funcs(tree_b)
    fa = _collect_funcs(tree_a)
    if entry not in fb or entry not in fa:
        return False, "missing_entry"

    fn_b, fn_a = fb[entry], fa[entry]
    args_b = len(fn_b.args.posonlyargs) + len(fn_b.args.args)
    args_a = len(fn_a.args.posonlyargs) + len(fn_a.args.args)
    if args_b != args_a:
        return False, "param_count_changed"

    # Strip docstrings & compare AST dumps to ensure non-trivial code change
    def _strip_doc(fn: ast.AST) -> str:
        c = copy.deepcopy(fn)
        for node in ast.walk(c):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body:
                first = body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    body.pop(0)
        return ast.dump(c, include_attributes=False)

    if _strip_doc(fn_b) == _strip_doc(fn_a) and _strip_doc(tree_b) == _strip_doc(tree_a):
        return False, "noop_edit"

    def _py_metrics(fn: ast.AST, full_src: str) -> dict[str, Any]:
        info = extract_polyglot_rules("python", full_src, entry_name=entry)
        if_cnt = sum(1 for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp)))
        stmt_cnt = sum(
            1 for n in ast.walk(fn)
            if isinstance(n, ast.stmt) and n is not fn
        )
        has_lookup = any(
            isinstance(n, ast.Match) or (isinstance(n, ast.Dict) and len(n.keys) >= 2)
            for n in ast.walk(fn)
        )
        return {
            "decisions": info["decisionCount"],
            "maxNestingDepth": info["maxNestingDepth"],
            "ifNestingDepth": compute_python_if_nesting_depth(fn),
            "ifCount": if_cnt,
            "stmtCount": stmt_cnt,
            "hasLookup": has_lookup,
        }

    mb = _py_metrics(fn_b, before)
    ma = _py_metrics(fn_a, after)

    calls: set[str] = set()
    for node in ast.walk(fn_a):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    nested = {
        n.name for n in fn_a.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name != entry
    }
    other_top = {name.split(".")[-1] for name in fa if name != entry}
    before_other = {name.split(".")[-1] for name in fb if name != entry}
    new_helpers = (nested | (other_top - before_other) | (other_top if len(fa) > len(fb) else set())) & calls

    if refactor_kind == "guard_clauses":
        if ma["ifNestingDepth"] >= mb["ifNestingDepth"]:
            return False, f"ifNestingDepth did not decrease (before={mb['ifNestingDepth']}, after={ma['ifNestingDepth']})"
    elif refactor_kind == "consolidate_dispatch":
        consolidated = (
            ma["ifCount"] <= mb["ifCount"] - 2
            or ((ma["hasLookup"] or bool(new_helpers)) and ma["ifCount"] < mb["ifCount"])
        )
        if not consolidated:
            return False, f"conditional branches not consolidated (ifCount before={mb['ifCount']}, after={ma['ifCount']})"
    elif refactor_kind == "extract_helper":
        if not new_helpers:
            return False, "missing_extracted_helper_call"
        reduced = ma["stmtCount"] <= int(mb["stmtCount"] * 0.8) or ma["decisions"] <= mb["decisions"] - 2
        if not reduced:
            return (
                False,
                f"caller complexity not reduced (branches before={mb['decisions']}, after={ma['decisions']}; "
                f"stmts before={mb['stmtCount']}, after={ma['stmtCount']})",
            )

    return True, "ok"


def check_structure_polyglot(
    language: str,
    before: str,
    after: str,
    entry: str,
    refactor_kind: str,
) -> tuple[bool, str]:
    """Verify syntax/compile validity, preserved signature, non-trivial edit, and refactoring kind."""
    lang = canonical_language(language)
    if lang == "python":
        return _check_python_structure(before, after, entry, refactor_kind)
    def _run_struct_subproc(cmd: list[str], stdin_data: str, label: str) -> tuple[bool, str]:
        for attempt in range(2):
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                if attempt == 0:
                    continue
                return False, f"{label}_structure_error: timeout after 60s"
            if proc.returncode != 0:
                return False, f"{label}_structure_error: {proc.stderr.strip()}"
            try:
                res = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                return False, f"{label}_structure_error: invalid json ({exc})"
            return bool(res.get("ok")), str(res.get("reason", "unknown"))
        return False, f"{label}_structure_error: unreachable"

    if lang in ("javascript", "typescript"):
        node_exe = _resolve_node_exe()
        return _run_struct_subproc(
            [node_exe, str(JSTS_HARNESS), "--mode", "structure"],
            json.dumps({
                "lang": lang,
                "before": before,
                "after": after,
                "entry": entry,
                "refactorKind": refactor_kind,
            }),
            "jsts",
        )
    if lang == "java":
        _, java_exe = ensure_java_harness()
        payload = "\t".join([
            base64.b64encode(before.encode("utf-8")).decode("ascii"),
            base64.b64encode(after.encode("utf-8")).decode("ascii"),
            entry,
            refactor_kind,
        ])
        return _run_struct_subproc(
            [java_exe, "-cp", str(HERE), "JavaHarness", "--mode", "structure"],
            payload,
            "java",
        )
    if lang == "go":
        _, go_bin = ensure_go_harness()
        return _run_struct_subproc(
            [go_bin, "-mode", "structure"],
            json.dumps({
                "before": before,
                "after": after,
                "entry": entry,
                "refactorKind": refactor_kind,
            }),
            "go",
        )
    raise ValueError(f"Unsupported language: {lang}")


__all__ = [
    "PersistentGoProber",
    "PersistentJavaProber",
    "PersistentJsTsProber",
    "PersistentPyProber",
    "assert_disjoint",
    "build_independent_eval_inputs",
    "build_polyglot_spec",
    "canonical_key",
    "check_structure_polyglot",
    "compute_python_if_nesting_depth",
    "ensure_go_harness",
    "ensure_java_harness",
    "execute_inputs_on_source",
    "generate_nominal_ordinary_candidates",
    "generate_typed_seed_candidates",
    "open_prober",
    "outcomes_equal",
    "synthesize_polyglot_spec_inputs",
]
