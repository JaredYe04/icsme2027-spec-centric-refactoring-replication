"""Standalone zero-LLM 4-language checker validation across 128 paired edits.

Runs deterministic polyglot AST extraction (tool/method/polyglot_ast/)
and Z3/spec-guided check input synthesis + native runtime comparison
(python, node, javac/java, go) across Python, JS/TS, Java, and Go.

Outputs:
    metrics/study1-checker-validation.json
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tool.studies.prevalence.polyglot_validation_pairs import (  # noqa: E402
    load_polyglot_validation_pairs,
)
from tool.method.polyglot_ast import (  # noqa: E402
    _resolve_go_exe,
    _resolve_node_exe,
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
    canonical_key,
)

OUT_PATH = REPO_ROOT / "metrics" / "study1-checker-validation.json"


# ---------------------------------------------------------------------------
# Deterministic Polyglot Guard Normalizer & Spec-Guided Input Synthesizer
# ---------------------------------------------------------------------------

def _normalize_guard_to_py(guard: str) -> str:
    """Translate JS/TS/Java/Go guard expressions into Python-like syntax for AST/Z3 parsing."""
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
    """Split a guard string on ` and ` while respecting parentheses."""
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


def _extract_literals_from_rules(
    rules: list[dict[str, Any]],
    source_text: str,
) -> tuple[list[int | float], list[str], bool]:
    """Extract numeric literals, string literals, and null-sensitivity from AST rules + source."""
    nums: list[int | float] = [0, 1, -1]
    strs: list[str] = []
    sees_null = False

    texts = [source_text] + [r.get("when", "") for r in rules] + [r.get("action", "") for r in rules]
    for txt in texts:
        if any(tok in txt for tok in ("None", "null", "undefined")):
            sees_null = True
        for m in re.finditer(r"(?<![A-Za-z_0-9.])(-?\d+(?:\.\d+)?)\b", txt):
            raw = m.group(1)
            val: int | float = float(raw) if "." in raw else int(raw)
            if abs(val) > 1_000_000_000:
                continue
            for cand in (val - 1, val, val + 1):
                if cand not in nums:
                    nums.append(cand)
        for m in re.finditer(r'"([^"\\]*(?:\\.[^"\\]*)*)"|\'([^\'\\]*(?:\\.[^\'\\]*)*)\'', txt):
            lit = m.group(1) if m.group(1) is not None else m.group(2)
            try:
                decoded = bytes(lit, "utf-8").decode("unicode_escape")
            except Exception:
                decoded = lit
            if len(decoded) <= 64 and decoded not in strs:
                strs.append(decoded)
    return nums, strs, sees_null


def _z3_witnesses_from_guards(
    guard_lists: list[list[str]],
    params: list[str],
    param_types: dict[str, str],
    baseline: list[Any],
) -> list[list[Any]]:
    """Synthesize exact Z3 boundary & pairwise rule-order conflict witnesses."""
    witnesses: list[list[Any]] = []
    param_set = set(params)

    for guards in guard_lists:
        vars_env: dict[str, Any] = {}
        len_vars: dict[str, Any] = {}
        z3_guards = [
            zg
            for g in guards
            if (zg := _guard_expr_to_z3(g, param_set, param_types, vars_env, len_vars)) is not None
        ]
        if z3_guards:
            sol = _solve_z3_constraints(z3_guards, params, baseline, param_types, vars_env, len_vars)
            if sol is not None:
                witnesses.append(sol)
        for g in guards:
            for lhs_ast, rhs_ast in _atomic_numeric_comparisons(g):
                vars_b: dict[str, Any] = {}
                len_b: dict[str, Any] = {}
                z_base = [
                    zg
                    for gg in guards
                    if (zg := _guard_expr_to_z3(gg, param_set, param_types, vars_b, len_b)) is not None
                ]
                lhs_z3 = _as_arith_z3(_ast_to_z3(lhs_ast, param_set, param_types, vars_b, len_b))
                rhs_z3 = _as_arith_z3(_ast_to_z3(rhs_ast, param_set, param_types, vars_b, len_b))
                if lhs_z3 is None or rhs_z3 is None:
                    continue
                for offset in (-1, 0, 1):
                    sol_b = _solve_z3_constraints(
                        z_base + [lhs_z3 == rhs_z3 + offset],
                        params,
                        baseline,
                        param_types,
                        vars_b,
                        len_b,
                    )
                    if sol_b is not None:
                        witnesses.append(sol_b)

    for i in range(len(guard_lists)):
        for j in range(i + 1, len(guard_lists)):
            combined = guard_lists[i] + guard_lists[j]
            vars_c: dict[str, Any] = {}
            len_c: dict[str, Any] = {}
            z_both = [
                zg
                for g in combined
                if (zg := _guard_expr_to_z3(g, param_set, param_types, vars_c, len_c)) is not None
            ]
            if z_both:
                sol_c = _solve_z3_constraints(z_both, params, baseline, param_types, vars_c, len_c)
                if sol_c is not None:
                    witnesses.append(sol_c)
    return witnesses


def synthesize_polyglot_check_inputs(
    pair: dict[str, Any],
    before_ast: dict[str, Any],
) -> list[list[Any]]:
    """Deterministically synthesize spec-guided check inputs (ZERO LLM calls)."""
    params_meta = pair["params"]
    params = [p["name"] for p in params_meta]
    param_types = {p["name"]: p["type"] for p in params_meta}
    rules = before_ast.get("rules", [])

    guard_lists: list[list[str]] = []
    for r in rules:
        py_guard = _normalize_guard_to_py(r.get("when", ""))
        if not py_guard:
            continue
        clauses = _split_top_level_and(py_guard)
        if clauses:
            guard_lists.append(clauses)

    nums, strs, sees_null = _extract_literals_from_rules(rules, pair["before"])
    defaults_map = {"int": 0, "float": 0.0, "bool": False, "str": "", "any": 0}
    baseline = [defaults_map.get(p["type"], 0) for p in params_meta]

    candidates: list[list[Any]] = [list(baseline)]
    with _Z3_LOCK:
        candidates.extend(_z3_witnesses_from_guards(guard_lists, params, param_types, baseline))

    conflict_strings: list[str] = []
    if len(strs) >= 2:
        for i, s1 in enumerate(strs[:10]):
            for s2 in strs[i + 1 : 10]:
                if s1 and s2:
                    conflict_strings.extend([s1 + s2, s2 + s1, f"{s1}_{s2}"])
    all_str_probes = list(
        dict.fromkeys(
            strs
            + conflict_strings
            + ["", " ", "a", "1", "true", "false", "__other__", "unmatched_probe"]
            + [f"{s}_x" for s in strs[:6] if s]
            + [s.upper() for s in strs[:6] if s]
            + [s.swapcase() for s in strs[:6] if s]
        )
    )
    all_num_probes = list(dict.fromkeys(nums + [-999, -1, 0, 1, 2, 10, 100, 999999]))

    baselines = [list(baseline)]
    if len(params_meta) >= 2:
        alt = [
            True
            if p["type"] in ("bool", "any")
            else (1 if p["type"] == "int" else (strs[0] if (p["type"] == "str" and strs) else "a"))
            for p in params_meta
        ]
        if alt != baseline:
            baselines.append(alt)

    for base in baselines:
        for idx, pmeta in enumerate(params_meta):
            ptype = pmeta["type"]
            vals: list[Any] = []
            if ptype == "int":
                vals.extend(int(v) for v in all_num_probes if isinstance(v, (int, float)))
            elif ptype == "float":
                vals.extend(float(v) for v in all_num_probes)
            elif ptype == "bool":
                vals.extend([False, True])
            elif ptype == "str":
                vals.extend(all_str_probes)
                if sees_null and pair["language"] in ("python", "javascript", "typescript", "java"):
                    vals.append(None)
            else:
                vals.extend([False, True, 0, 1, -1, 2, "1", "0", "", "off", "warn", "error", None])
                vals.extend(all_num_probes[:10])
                vals.extend(all_str_probes[:12])

            for v in vals:
                row = list(base)
                row[idx] = v
                candidates.append(row)

    deduped: list[list[Any]] = []
    seen: set[str] = set()
    for row in candidates:
        key = canonical_key(row)
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    return deduped[:96]


# ---------------------------------------------------------------------------
# Batched Native Runtime Differential Executors (Python, Node JS/TS, Java, Go)
# ---------------------------------------------------------------------------

def _execute_python_batch(items: list[tuple[dict[str, Any], list[list[Any]]]]) -> dict[str, list[dict[str, Any]]]:
    runner = r"""
import json, sys
items = json.load(sys.stdin)
def run_side(src, entry, inputs):
    ns = {}
    exec(compile(src, "<side>", "exec"), ns)
    fn = ns[entry]
    out = []
    for args in inputs:
        try:
            out.append({"ok": True, "val": fn(*args)})
        except Exception as exc:
            out.append({"ok": False, "err": type(exc).__name__})
    return out
results = {}
for item in items:
    b = run_side(item["before"], item["entry"], item["inputs"])
    a = run_side(item["after"], item["entry"], item["inputs"])
    results[item["id"]] = [{"input": inp, "before": rb, "after": ra} for inp, rb, ra in zip(item["inputs"], b, a)]
print(json.dumps(results))
"""
    payload = [
        {"id": p["id"], "before": p["before"], "after": p["after"], "entry": p["entry"], "inputs": inps}
        for p, inps in items
    ]
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)


def _execute_jsts_batch(items: list[tuple[dict[str, Any], list[list[Any]]]]) -> dict[str, list[dict[str, Any]]]:
    node_exe = _resolve_node_exe()
    extract_jsts_path = (REPO_ROOT / "tool" / "method" / "polyglot_ast" / "extract_jsts.mjs").as_uri()
    runner = f"""
import fs from 'node:fs';
import vm from 'node:vm';
import {{ loadTypeScriptCompiler }} from '{extract_jsts_path}';
const ts = loadTypeScriptCompiler();
const items = JSON.parse(fs.readFileSync(0, 'utf8'));

function transpileIfTs(code, lang) {{
  if (lang !== 'typescript') return code;
  const out = ts.transpileModule(code, {{
    compilerOptions: {{
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    }},
  }});
  return out.outputText;
}}

function runSide(src, lang, entry, inputs) {{
  const js = transpileIfTs(src, lang);
  const exportsObj = {{}};
  const moduleObj = {{ exports: exportsObj }};
  const ctx = vm.createContext({{ exports: exportsObj, module: moduleObj, Error, RangeError, TypeError }});
  vm.runInContext(js, ctx, {{ timeout: 500 }});
  const fn = ctx[entry] || (moduleObj.exports && moduleObj.exports[entry]);
  if (typeof fn !== 'function') throw new Error('Missing entry: ' + entry);
  return inputs.map((args) => {{
    try {{
      return {{ ok: true, val: fn(...args) }};
    }} catch (err) {{
      return {{ ok: false, err: err && err.name ? err.name : 'Error' }};
    }}
  }});
}}

const results = {{}};
for (const item of items) {{
  const b = runSide(item.before, item.language, item.entry, item.inputs);
  const a = runSide(item.after, item.language, item.entry, item.inputs);
  results[item.id] = item.inputs.map((inp, idx) => ({{ input: inp, before: b[idx], after: a[idx] }}));
}}
process.stdout.write(JSON.stringify(results));
"""
    payload = [
        {
            "id": p["id"],
            "language": p["language"],
            "before": p["before"],
            "after": p["after"],
            "entry": p["entry"],
            "inputs": inps,
        }
        for p, inps in items
    ]
    proc = subprocess.run(
        [node_exe, "--input-type=module", "-e", runner],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)


def _java_literal(val: Any, ptype: str) -> str:
    if ptype == "bool":
        return "true" if val else "false"
    if ptype == "int":
        return str(int(val))
    if ptype == "float":
        return str(float(val))
    if val is None:
        return "null"
    escaped = (
        str(val)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _execute_java_batch(items: list[tuple[dict[str, Any], list[list[Any]]]]) -> dict[str, list[dict[str, Any]]]:
    javac_exe, java_exe = _resolve_jdk_tools()

    with tempfile.TemporaryDirectory(prefix="chk_java_batch_") as tmp:
        tmp_dir = Path(tmp)
        source_files: list[str] = []
        helper_methods: list[str] = []
        main_calls: list[str] = []

        for pair_idx, (pair, inputs) in enumerate(items):
            b_pkg = f"p{pair_idx}_b"
            a_pkg = f"p{pair_idx}_a"
            (tmp_dir / b_pkg).mkdir()
            (tmp_dir / a_pkg).mkdir()
            b_file = tmp_dir / b_pkg / "Impl.java"
            a_file = tmp_dir / a_pkg / "Impl.java"
            b_file.write_text(f"package {b_pkg};\n" + pair["before"], encoding="utf-8")
            a_file.write_text(f"package {a_pkg};\n" + pair["after"], encoding="utf-8")
            source_files.extend([str(b_file), str(a_file)])

            entry = pair["entry"]
            params_meta = pair["params"]
            cases_lines: list[str] = []
            for case_idx, args in enumerate(inputs):
                lit_args = ", ".join(_java_literal(v, pm["type"]) for v, pm in zip(args, params_meta, strict=True))
                cases_lines.append(
                    f'        runCase("{pair["id"]}", {case_idx}, () -> String.valueOf({b_pkg}.Impl.{entry}({lit_args})), '
                    f'() -> String.valueOf({a_pkg}.Impl.{entry}({lit_args})));'
                )
            helper_methods.append(f"    private static void runPair{pair_idx}() {{\n" + "\n".join(cases_lines) + "\n    }")
            main_calls.append(f"        runPair{pair_idx}();")

        driver_file = tmp_dir / "Driver.java"
        driver_src = "\n".join([
            "import java.nio.charset.StandardCharsets;",
            "import java.util.Base64;",
            "import java.util.function.Supplier;",
            "public class Driver {",
            "    private static String invoke(Supplier<String> fn) {",
            "        try {",
            '            return "OK:" + fn.get();',
            "        } catch (Throwable t) {",
            '            return "ERR:" + t.getClass().getSimpleName();',
            "        }",
            "    }",
            "    private static String b64(String s) {",
            "        return Base64.getEncoder().encodeToString(s.getBytes(StandardCharsets.UTF_8));",
            "    }",
            "    private static void runCase(String pid, int idx, Supplier<String> b, Supplier<String> a) {",
            '        System.out.println(pid + "\\t" + idx + "\\t" + b64(invoke(b)) + "\\t" + b64(invoke(a)));',
            "    }",
            *helper_methods,
            "    public static void main(String[] args) {",
            *main_calls,
            "    }",
            "}",
        ])
        driver_file.write_text(driver_src, encoding="utf-8")
        source_files.append(str(driver_file))

        subprocess.run(
            [javac_exe, "-encoding", "UTF-8", *source_files, "-d", str(tmp_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        run_proc = subprocess.run(
            [java_exe, "-cp", str(tmp_dir), "Driver"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )

    inputs_by_id = {p["id"]: inps for p, inps in items}
    results: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p, _ in items}
    for line in run_proc.stdout.splitlines():
        pid, idx_s, rb_b64, ra_b64 = line.split("\t", 3)
        rb = base64.b64decode(rb_b64).decode("utf-8")
        ra = base64.b64decode(ra_b64).decode("utf-8")
        inp = inputs_by_id[pid][int(idx_s)]
        results[pid].append({
            "input": inp,
            "before": {"ok": True, "val": rb[3:]} if rb.startswith("OK:") else {"ok": False, "err": rb[4:]},
            "after": {"ok": True, "val": ra[3:]} if ra.startswith("OK:") else {"ok": False, "err": ra[4:]},
        })
    return results


def _go_literal(val: Any, ptype: str) -> str:
    if ptype == "bool":
        return "true" if val else "false"
    if ptype == "int":
        return str(int(val))
    if ptype == "float":
        return str(float(val))
    return json.dumps("" if val is None else str(val))


def _execute_go_batch(items: list[tuple[dict[str, Any], list[list[Any]]]]) -> dict[str, list[dict[str, Any]]]:
    go_exe = _resolve_go_exe()

    with tempfile.TemporaryDirectory(prefix="chk_go_batch_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "go.mod").write_text("module checkbatch\n\ngo 1.21\n", encoding="utf-8")

        imports: list[str] = ['    "encoding/json"', '    "fmt"']
        helper_funcs: list[str] = []
        main_calls: list[str] = []

        for pair_idx, (pair, inputs) in enumerate(items):
            b_pkg = f"p{pair_idx}b"
            a_pkg = f"p{pair_idx}a"
            (tmp_dir / b_pkg).mkdir()
            (tmp_dir / a_pkg).mkdir()
            b_src = re.sub(r"(?m)^package\s+\w+", f"package {b_pkg}", pair["before"], count=1)
            a_src = re.sub(r"(?m)^package\s+\w+", f"package {a_pkg}", pair["after"], count=1)
            (tmp_dir / b_pkg / "impl.go").write_text(b_src, encoding="utf-8")
            (tmp_dir / a_pkg / "impl.go").write_text(a_src, encoding="utf-8")
            imports.extend([f'    "checkbatch/{b_pkg}"', f'    "checkbatch/{a_pkg}"'])

            entry = pair["entry"]
            params_meta = pair["params"]
            calls_lines: list[str] = []
            for case_idx, args in enumerate(inputs):
                lit_args = ", ".join(_go_literal(v, pm["type"]) for v, pm in zip(args, params_meta, strict=True))
                calls_lines.append(
                    f'    runCase("{pair["id"]}", {case_idx}, func() any {{ return {b_pkg}.{entry}({lit_args}) }}, '
                    f'func() any {{ return {a_pkg}.{entry}({lit_args}) }})'
                )
            helper_funcs.append(f"func runPair{pair_idx}() {{\n" + "\n".join(calls_lines) + "\n}")
            main_calls.append(f"    runPair{pair_idx}()")

        main_src = "\n".join([
            "package main",
            "",
            "import (",
            *sorted(set(imports)),
            ")",
            "",
            "type Outcome struct {",
            '    Ok  bool   `json:"ok"`',
            '    Val any    `json:"val,omitempty"`',
            '    Err string `json:"err,omitempty"`',
            "}",
            "",
            "func invoke(fn func() any) (out Outcome) {",
            "    defer func() {",
            "        if r := recover(); r != nil {",
            '            out = Outcome{Ok: false, Err: fmt.Sprint(r)}',
            "        }",
            "    }()",
            "    return Outcome{Ok: true, Val: fn()}",
            "}",
            "",
            "func runCase(pid string, idx int, b func() any, a func() any) {",
            '    row, _ := json.Marshal(map[string]any{"pid": pid, "idx": idx, "before": invoke(b), "after": invoke(a)})',
            "    fmt.Println(string(row))",
            "}",
            "",
            *helper_funcs,
            "",
            "func main() {",
            *main_calls,
            "}",
        ])
        (tmp_dir / "main.go").write_text(main_src, encoding="utf-8")

        bin_path = tmp_dir / ("checkbatch.exe" if sys.platform == "win32" else "checkbatch")
        subprocess.run(
            [go_exe, "build", "-o", str(bin_path), "."],
            cwd=tmp_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        proc = subprocess.run(
            [str(bin_path)],
            cwd=tmp_dir,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )

    inputs_by_id = {p["id"]: inps for p, inps in items}
    results: dict[str, list[dict[str, Any]]] = {p["id"]: [] for p, _ in items}
    for line in proc.stdout.splitlines():
        item = json.loads(line)
        pid = item["pid"]
        inp = inputs_by_id[pid][int(item["idx"])]
        b_raw, a_raw = item["before"], item["after"]
        results[pid].append({
            "input": inp,
            "before": {"ok": True, "val": b_raw.get("val")} if b_raw["ok"] else {"ok": False, "err": "panic"},
            "after": {"ok": True, "val": a_raw.get("val")} if a_raw["ok"] else {"ok": False, "err": "panic"},
        })
    return results


def _outcomes_equal(b: dict[str, Any], a: dict[str, Any]) -> bool:
    if b["ok"] != a["ok"]:
        return False
    if not b["ok"]:
        return b.get("err") == a.get("err")
    return canonical_key(b.get("val")) == canonical_key(a.get("val"))


# ---------------------------------------------------------------------------
# Checker Evaluation & Metrics
# ---------------------------------------------------------------------------

def _prepare_pair_ast_and_inputs(pair: dict[str, Any]) -> dict[str, Any]:
    before_ast = extract_polyglot_rules(pair["language"], pair["before"], entry_name=pair["entry"])
    after_ast = extract_polyglot_rules(pair["language"], pair["after"], entry_name=pair["entry"])
    check_inputs = synthesize_polyglot_check_inputs(pair, before_ast)
    return {
        "pair": pair,
        "before_ast": before_ast,
        "after_ast": after_ast,
        "check_inputs": check_inputs,
    }


def _score_pair(prepared: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
    pair = prepared["pair"]
    mismatches = [obs for obs in observations if not _outcomes_equal(obs["before"], obs["after"])]
    predicted_buggy = len(mismatches) > 0
    actual_buggy = pair["label"] == "buggy"

    return {
        "id": pair["id"],
        "language": pair["language"],
        "group": pair["group"],
        "source_repo": pair["source_repo"],
        "entry": pair["entry"],
        "label": pair["label"],
        "edit_kind": pair["edit_kind"],
        "beforeDecisions": prepared["before_ast"]["decisionCount"],
        "afterDecisions": prepared["after_ast"]["decisionCount"],
        "beforeRuleCount": len(prepared["before_ast"]["rules"]),
        "synthesizedInputCount": len(prepared["check_inputs"]),
        "predicted": "mismatch" if predicted_buggy else "equivalent",
        "actual_buggy": actual_buggy,
        "predicted_buggy": predicted_buggy,
        "mismatchCount": len(mismatches),
        "firstWitness": mismatches[0] if mismatches else None,
    }


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in records if r["actual_buggy"] and r["predicted_buggy"])
    tn = sum(1 for r in records if (not r["actual_buggy"]) and (not r["predicted_buggy"]))
    fp = sum(1 for r in records if (not r["actual_buggy"]) and r["predicted_buggy"])
    fn = sum(1 for r in records if r["actual_buggy"] and (not r["predicted_buggy"]))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "totalPairs": len(records),
        "safePairs": tn + fp,
        "buggyPairs": tp + fn,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "falsePositiveRatePct": round(100.0 * fpr, 2),
        "zeroFalsePositives": fp == 0,
    }


def main() -> None:
    started = time.monotonic()
    pairs = load_polyglot_validation_pairs()

    # Warm up Go & Java extractor binaries once before parallel extraction
    extract_polyglot_rules("java", pairs[-33]["before"], pairs[-33]["entry"])
    extract_polyglot_rules("go", pairs[-1]["before"], pairs[-1]["entry"])

    print(f"[1/3] Extracting polyglot AST rules & synthesizing check inputs for {len(pairs)} pairs...", flush=True)
    by_group_pairs: dict[str, list[dict[str, Any]]] = {"python": [], "jsts": [], "java": [], "go": []}
    for p in pairs:
        by_group_pairs[p["group"]].append(p)

    by_group: dict[str, list[dict[str, Any]]] = {}
    prepared_list: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for grp, grp_pairs in by_group_pairs.items():
            t_ast = time.monotonic()
            grp_prepared = list(pool.map(_prepare_pair_ast_and_inputs, grp_pairs))
            by_group[grp] = grp_prepared
            prepared_list.extend(grp_prepared)
            print(f"  - {grp} AST+synth: {len(grp_prepared)} pairs in {time.monotonic() - t_ast:.2f}s", flush=True)

    print("[2/3] Executing native runtime differential checks (python, node, javac/java, go)...", flush=True)
    executors = {
        "python": _execute_python_batch,
        "jsts": _execute_jsts_batch,
        "java": _execute_java_batch,
        "go": _execute_go_batch,
    }
    observations_by_id: dict[str, list[dict[str, Any]]] = {}
    for grp, grp_items in by_group.items():
        t_g = time.monotonic()
        obs_map = executors[grp]([(it["pair"], it["check_inputs"]) for it in grp_items])
        observations_by_id.update(obs_map)
        print(f"  - {grp}: {len(grp_items)} pairs executed in {time.monotonic() - t_g:.2f}s", flush=True)

    print("[3/3] Scoring confusion matrices...", flush=True)
    results = [_score_pair(it, observations_by_id[it["pair"]["id"]]) for it in prepared_list]

    by_language = {
        grp: _compute_metrics([r for r in results if r["group"] == grp])
        for grp in ("python", "jsts", "java", "go")
    }
    overall = _compute_metrics(results)
    elapsed_s = round(time.monotonic() - started, 2)

    report = {
        "llmCallsUsed": 0,
        "deterministicZeroLlm": True,
        "elapsedSeconds": elapsed_s,
        "overall": overall,
        "byLanguage": by_language,
        "pairs": results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary_print = {
        "llmCallsUsed": report["llmCallsUsed"],
        "elapsedSeconds": report["elapsedSeconds"],
        "overall": overall,
        "byLanguage": by_language,
    }
    print(json.dumps(summary_print, indent=2), flush=True)


if __name__ == "__main__":
    main()
