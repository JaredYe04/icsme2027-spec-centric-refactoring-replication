"""Curated 128-pair polyglot refactoring validation suite (32 each for Python, JS/TS, Java, Go).

Each pair is grounded in real OSS decision functions from our 26-repo/oss-src corpus
and pairs an original function (`before`) against either:
  - `label="safe"`: a behavior-preserving refactoring (guard flattening, disjoint branch
    reordering, helper extraction, dispatch table / switch conversion, De Morgan rewrite)
  - `label="buggy"`: a single-defect semantic mutation (off-by-one, negated guard,
    swapped overlapping rule order, wrong default, missing exception/panic, dropped arm,
    loose coercion)
"""

from __future__ import annotations

from typing import Any


def _pair(
    pid: str,
    language: str,
    source_repo: str,
    entry: str,
    params: list[tuple[str, str]],
    return_type: str,
    label: str,
    edit_kind: str,
    before: str,
    after: str,
) -> dict[str, Any]:
    group = "jsts" if language in ("javascript", "typescript") else language
    return {
        "id": pid,
        "language": language,
        "group": group,
        "source_repo": source_repo,
        "entry": entry,
        "params": [{"name": n, "type": t} for n, t in params],
        "return_type": return_type,
        "label": label,
        "edit_kind": edit_kind,
        "before": before.strip() + "\n",
        "after": after.strip() + "\n",
    }


def _python_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    # --- 16 Safe Python refactorings ---
    pairs.append(_pair(
        "py_safe_01", "python", "pypa/packaging", "select_platform", [("system", "str")], "str",
        "safe", "dispatch_table",
        """
def select_platform(system: str) -> str:
    if system == "Darwin":
        return "mac_platforms"
    elif system == "iOS":
        return "ios_platforms"
    elif system == "Android":
        return "android_platforms"
    elif system == "Linux":
        return "_linux_platforms"
    elif system == "Emscripten":
        return "_emscripten_platforms"
    return "_generic_platforms"
""",
        """
def select_platform(system: str) -> str:
    handlers = {
        "Darwin": "mac_platforms",
        "iOS": "ios_platforms",
        "Android": "android_platforms",
        "Linux": "_linux_platforms",
        "Emscripten": "_emscripten_platforms",
    }
    return handlers.get(system, "_generic_platforms")
""",
    ))

    pairs.append(_pair(
        "py_safe_02", "python", "pallets/werkzeug", "classify_cache", [("directive", "str"), ("max_age", "int")], "str",
        "safe", "guard_flattening",
        """
def classify_cache(directive: str, max_age: int) -> str:
    if directive == "no-store":
        return "bypass"
    else:
        if directive == "public":
            if max_age > 0:
                return "shared"
            else:
                return "revalidate"
        else:
            return "private"
""",
        """
def classify_cache(directive: str, max_age: int) -> str:
    if directive == "no-store":
        return "bypass"
    if directive != "public":
        return "private"
    if max_age > 0:
        return "shared"
    return "revalidate"
""",
    ))

    pairs.append(_pair(
        "py_safe_03", "python", "pallets/click", "infer_param_kind", [("default_val", "str")], "str",
        "safe", "helper_extraction",
        """
def infer_param_kind(default_val: str) -> str:
    if default_val == "":
        return "empty"
    if default_val == "true" or default_val == "false":
        return "bool"
    if default_val.isdigit():
        return "int"
    return "string"
""",
        """
def _classify_token(token: str) -> str:
    if token == "":
        return "empty"
    if token in ("true", "false"):
        return "bool"
    if token.isdigit():
        return "int"
    return "string"

def infer_param_kind(default_val: str) -> str:
    return _classify_token(default_val)
""",
    ))

    pairs.append(_pair(
        "py_safe_04", "python", "encode/httpx", "default_port", [("scheme", "str")], "int",
        "safe", "branch_reordering",
        """
def default_port(scheme: str) -> int:
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    if scheme == "ws":
        return 80
    if scheme == "wss":
        return 443
    return -1
""",
        """
def default_port(scheme: str) -> int:
    if scheme == "wss":
        return 443
    if scheme == "ws":
        return 80
    if scheme == "https":
        return 443
    if scheme == "http":
        return 80
    return -1
""",
    ))

    pairs.append(_pair(
        "py_safe_05", "python", "pallets/jinja", "compile_op", [("key", "str")], "str",
        "safe", "dispatch_table",
        """
def compile_op(key: str) -> str:
    if key == "eq":
        return "=="
    elif key == "ne":
        return "!="
    elif key == "gt":
        return ">"
    elif key == "gteq":
        return ">="
    elif key == "lt":
        return "<"
    elif key == "lteq":
        return "<="
    return "unmatched"
""",
        """
def compile_op(key: str) -> str:
    match key:
        case "eq":
            return "=="
        case "ne":
            return "!="
        case "gt":
            return ">"
        case "gteq":
            return ">="
        case "lt":
            return "<"
        case "lteq":
            return "<="
        case _:
            return "unmatched"
""",
    ))

    pairs.append(_pair(
        "py_safe_06", "python", "Kludex/starlette", "status_family", [("code", "int")], "str",
        "safe", "branch_reordering",
        """
def status_family(code: int) -> str:
    if 100 <= code < 200:
        return "info"
    if 200 <= code < 300:
        return "success"
    if 300 <= code < 400:
        return "redirect"
    if 400 <= code < 500:
        return "client_error"
    if 500 <= code < 600:
        return "server_error"
    return "unknown"
""",
        """
def status_family(code: int) -> str:
    if 500 <= code < 600:
        return "server_error"
    if 400 <= code < 500:
        return "client_error"
    if 300 <= code < 400:
        return "redirect"
    if 200 <= code < 300:
        return "success"
    if 100 <= code < 200:
        return "info"
    return "unknown"
""",
    ))

    pairs.append(_pair(
        "py_safe_07", "python", "Textualize/rich", "resolve_color_depth", [("no_color", "bool"), ("force", "bool"), ("term", "str")], "int",
        "safe", "demorgan_rewrite",
        """
def resolve_color_depth(no_color: bool, force: bool, term: str) -> int:
    if no_color and not force:
        return 1
    if not (term == "dumb" or term == ""):
        if term == "xterm-256color":
            return 256
        return 16
    return 1
""",
        """
def resolve_color_depth(no_color: bool, force: bool, term: str) -> int:
    if no_color and not force:
        return 1
    if term != "dumb" and term != "":
        return 256 if term == "xterm-256color" else 16
    return 1
""",
    ))

    pairs.append(_pair(
        "py_safe_08", "python", "mahmoud/boltons", "ordinal_suffix", [("n", "int")], "str",
        "safe", "helper_extraction",
        """
def ordinal_suffix(n: int) -> str:
    rem100 = abs(n) % 100
    if 11 <= rem100 <= 13:
        return "th"
    rem10 = abs(n) % 10
    if rem10 == 1:
        return "st"
    if rem10 == 2:
        return "nd"
    if rem10 == 3:
        return "rd"
    return "th"
""",
        """
def _suffix_for_digit(d: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(d, "th")

def ordinal_suffix(n: int) -> str:
    val = abs(n)
    if 11 <= val % 100 <= 13:
        return "th"
    return _suffix_for_digit(val % 10)
""",
    ))

    pairs.append(_pair(
        "py_safe_09", "python", "arrow-py/arrow", "slavic_plural_slot", [("delta", "int")], "str",
        "safe", "helper_extraction",
        """
def slavic_plural_slot(delta: int) -> str:
    d = abs(delta)
    if d % 10 == 1 and d % 100 != 11:
        return "singular"
    elif 2 <= d % 10 <= 4 and (d % 100 < 10 or d % 100 >= 20):
        return "dual"
    return "plural"
""",
        """
def _is_singular(d: int) -> bool:
    return d % 10 == 1 and d % 100 != 11

def _is_dual(d: int) -> bool:
    return 2 <= d % 10 <= 4 and not (10 <= d % 100 < 20)

def slavic_plural_slot(delta: int) -> str:
    d = abs(delta)
    if _is_singular(d):
        return "singular"
    if _is_dual(d):
        return "dual"
    return "plural"
""",
    ))

    pairs.append(_pair(
        "py_safe_10", "python", "python-attrs/attrs", "cmp_symbol", [("op", "str")], "str",
        "safe", "dispatch_table",
        """
def cmp_symbol(op: str) -> str:
    table = {"eq": "==", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
    return table.get(op, "unmatched")
""",
        """
def cmp_symbol(op: str) -> str:
    if op == "eq":
        return "=="
    if op == "lt":
        return "<"
    if op == "le":
        return "<="
    if op == "gt":
        return ">"
    if op == "ge":
        return ">="
    return "unmatched"
""",
    ))

    pairs.append(_pair(
        "py_safe_11", "python", "psf/requests", "is_redirect_status", [("status", "int"), ("has_location", "bool")], "bool",
        "safe", "guard_flattening",
        """
def is_redirect_status(status: int, has_location: bool) -> bool:
    if has_location:
        if status in (301, 302, 303, 307, 308):
            return True
        else:
            return False
    else:
        return False
""",
        """
def is_redirect_status(status: int, has_location: bool) -> bool:
    if not has_location:
        return False
    if status in (301, 302, 303, 307, 308):
        return True
    return False
""",
    ))

    pairs.append(_pair(
        "py_safe_12", "python", "marshmallow-code/marshmallow", "field_error_msg", [("code", "str")], "str",
        "safe", "dispatch_table",
        """
def field_error_msg(code: str) -> str:
    messages = {
        "required": "Missing data for required field.",
        "null": "Field may not be null.",
        "validator_failed": "Invalid value.",
    }
    return messages.get(code, "unmatched")
""",
        """
def field_error_msg(code: str) -> str:
    match code:
        case "required":
            return "Missing data for required field."
        case "null":
            return "Field may not be null."
        case "validator_failed":
            return "Invalid value."
        case _:
            return "unmatched"
""",
    ))

    pairs.append(_pair(
        "py_safe_13", "python", "lepture/mistune", "heading_level", [("line", "str")], "int",
        "safe", "branch_reordering",
        """
def heading_level(line: str) -> int:
    if line.startswith("### "):
        return 3
    if line.startswith("## "):
        return 2
    if line.startswith("# "):
        return 1
    return 0
""",
        """
def heading_level(line: str) -> int:
    if line.startswith("# "):
        return 1
    if line.startswith("## "):
        return 2
    if line.startswith("### "):
        return 3
    return 0
""",
    ))

    pairs.append(_pair(
        "py_safe_14", "python", "andialbrecht/sqlparse", "classify_sql_token", [("token", "str")], "str",
        "safe", "helper_extraction",
        """
def classify_sql_token(token: str) -> str:
    upper = token.upper()
    if upper in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        return "DML"
    if upper in ("CREATE", "ALTER", "DROP"):
        return "DDL"
    return "OTHER"
""",
        """
def _token_group(upper: str) -> str:
    if upper in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        return "DML"
    return "DDL" if upper in ("CREATE", "ALTER", "DROP") else "OTHER"

def classify_sql_token(token: str) -> str:
    return _token_group(token.upper())
""",
    ))

    pairs.append(_pair(
        "py_safe_15", "python", "pypa/packaging", "normalize_epoch", [("epoch", "int"), ("strict", "bool")], "int",
        "safe", "guard_flattening",
        """
def normalize_epoch(epoch: int, strict: bool) -> int:
    if epoch < 0:
        if strict:
            raise ValueError("negative epoch")
        return 0
    if epoch > 99:
        return 99
    return epoch
""",
        """
def normalize_epoch(epoch: int, strict: bool) -> int:
    if epoch < 0 and strict:
        raise ValueError("negative epoch")
    if epoch < 0:
        return 0
    return 99 if epoch > 99 else epoch
""",
    ))

    pairs.append(_pair(
        "py_safe_16", "python", "encode/httpcore", "validate_port", [("port", "int")], "int",
        "safe", "demorgan_rewrite",
        """
def validate_port(port: int) -> int:
    if not (1 <= port <= 65535):
        raise ValueError("invalid port")
    if port < 1024:
        return 1
    return 2
""",
        """
def _in_port_range(port: int) -> bool:
    return port >= 1 and port <= 65535

def validate_port(port: int) -> int:
    if not _in_port_range(port):
        raise ValueError("invalid port")
    return 1 if port < 1024 else 2
""",
    ))

    # --- 16 Buggy Python mutations ---
    pairs.append(_pair(
        "py_bug_01", "python", "pypa/packaging", "normalize_epoch", [("epoch", "int"), ("strict", "bool")], "int",
        "buggy", "off_by_one",
        """
def normalize_epoch(epoch: int, strict: bool) -> int:
    if epoch < 0:
        raise ValueError("negative epoch")
    if epoch > 99:
        return 99
    return epoch
""",
        """
def normalize_epoch(epoch: int, strict: bool) -> int:
    if epoch <= 0:
        raise ValueError("negative epoch")
    if epoch > 99:
        return 99
    return epoch
""",
    ))

    pairs.append(_pair(
        "py_bug_02", "python", "encode/httpx", "retry_tier", [("status", "int")], "str",
        "buggy", "off_by_one",
        """
def retry_tier(status: int) -> str:
    if status >= 500:
        return "retry_server"
    if status == 429:
        return "retry_rate"
    return "no_retry"
""",
        """
def retry_tier(status: int) -> str:
    if status > 500:
        return "retry_server"
    if status == 429:
        return "retry_rate"
    return "no_retry"
""",
    ))

    pairs.append(_pair(
        "py_bug_03", "python", "pallets/werkzeug", "classify_cache", [("directive", "str"), ("max_age", "int")], "str",
        "buggy", "negated_guard",
        """
def classify_cache(directive: str, max_age: int) -> str:
    if directive == "no-store":
        return "bypass"
    if directive == "public" and max_age > 0:
        return "shared"
    return "private"
""",
        """
def classify_cache(directive: str, max_age: int) -> str:
    if directive == "no-store":
        return "bypass"
    if directive == "public" and not (max_age > 0):
        return "shared"
    return "private"
""",
    ))

    pairs.append(_pair(
        "py_bug_04", "python", "pallets/click", "format_flag", [("name", "str"), ("negated", "bool")], "str",
        "buggy", "negated_guard",
        """
def format_flag(name: str, negated: bool) -> str:
    if name == "":
        return ""
    if negated:
        return "--no-" + name
    return "--" + name
""",
        """
def format_flag(name: str, negated: bool) -> str:
    if name == "":
        return ""
    if not negated:
        return "--no-" + name
    return "--" + name
""",
    ))

    pairs.append(_pair(
        "py_bug_05", "python", "Kludex/starlette", "grade_latency", [("ms", "int")], "str",
        "buggy", "swapped_rule_order",
        """
def grade_latency(ms: int) -> str:
    if ms >= 1000:
        return "critical"
    if ms >= 200:
        return "slow"
    return "fast"
""",
        """
def grade_latency(ms: int) -> str:
    if ms >= 200:
        return "slow"
    if ms >= 1000:
        return "critical"
    return "fast"
""",
    ))

    pairs.append(_pair(
        "py_bug_06", "python", "encode/httpx", "scheme_security", [("url", "str")], "str",
        "buggy", "swapped_rule_order",
        """
def scheme_security(url: str) -> str:
    if url.startswith("https"):
        return "tls"
    if url.startswith("http"):
        return "plain"
    return "other"
""",
        """
def scheme_security(url: str) -> str:
    if url.startswith("http"):
        return "plain"
    if url.startswith("https"):
        return "tls"
    return "other"
""",
    ))

    pairs.append(_pair(
        "py_bug_07", "python", "python-attrs/attrs", "type_tag", [("val", "any")], "str",
        "buggy", "swapped_rule_order",
        """
def type_tag(val) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    return "other"
""",
        """
def type_tag(val) -> str:
    if isinstance(val, int):
        return "int"
    if isinstance(val, bool):
        return "bool"
    return "other"
""",
    ))

    pairs.append(_pair(
        "py_bug_08", "python", "Textualize/rich", "log_severity", [("msg", "str")], "str",
        "buggy", "swapped_rule_order",
        """
def log_severity(msg: str) -> str:
    if "fatal_err" in msg:
        return "fatal"
    if "err" in msg:
        return "error"
    return "info"
""",
        """
def log_severity(msg: str) -> str:
    if "err" in msg:
        return "error"
    if "fatal_err" in msg:
        return "fatal"
    return "info"
""",
    ))

    pairs.append(_pair(
        "py_bug_09", "python", "pallets/jinja", "compile_op", [("key", "str")], "str",
        "buggy", "wrong_default",
        """
def compile_op(key: str) -> str:
    table = {"eq": "==", "ne": "!=", "gt": ">", "lt": "<"}
    return table.get(key, "unmatched")
""",
        """
def compile_op(key: str) -> str:
    table = {"eq": "==", "ne": "!=", "gt": ">", "lt": "<"}
    return table.get(key, "unknown")
""",
    ))

    pairs.append(_pair(
        "py_bug_10", "python", "pypa/packaging", "select_platform", [("system", "str")], "str",
        "buggy", "wrong_default",
        """
def select_platform(system: str) -> str:
    if system == "Darwin":
        return "mac_platforms"
    if system == "Linux":
        return "_linux_platforms"
    return "_generic_platforms"
""",
        """
def select_platform(system: str) -> str:
    if system == "Darwin":
        return "mac_platforms"
    if system == "Linux":
        return "_linux_platforms"
    return "_linux_platforms"
""",
    ))

    pairs.append(_pair(
        "py_bug_11", "python", "encode/httpx", "validate_port", [("port", "int")], "int",
        "buggy", "missing_exception",
        """
def validate_port(port: int) -> int:
    if port < 1 or port > 65535:
        raise ValueError("port out of range")
    if port < 1024:
        return 1
    return 2
""",
        """
def validate_port(port: int) -> int:
    if port < 1 or port > 65535:
        return 0
    if port < 1024:
        return 1
    return 2
""",
    ))

    pairs.append(_pair(
        "py_bug_12", "python", "Kludex/starlette", "require_header", [("value", "str")], "str",
        "buggy", "missing_exception",
        """
def require_header(value: str) -> str:
    if value is None:
        raise TypeError("header missing")
    if value == "":
        return "empty"
    return value
""",
        """
def require_header(value: str) -> str:
    if value is None:
        return "empty"
    if value == "":
        return "empty"
    return value
""",
    ))

    pairs.append(_pair(
        "py_bug_13", "python", "python-attrs/attrs", "cmp_symbol", [("op", "str")], "str",
        "buggy", "dropped_branch",
        """
def cmp_symbol(op: str) -> str:
    if op == "eq":
        return "=="
    if op == "lt":
        return "<"
    if op == "le":
        return "<="
    if op == "gt":
        return ">"
    return "unmatched"
""",
        """
def cmp_symbol(op: str) -> str:
    if op == "eq":
        return "=="
    if op == "lt":
        return "<"
    if op == "gt":
        return ">"
    return "unmatched"
""",
    ))

    pairs.append(_pair(
        "py_bug_14", "python", "mahmoud/boltons", "ordinal_suffix", [("n", "int")], "str",
        "buggy", "dropped_branch",
        """
def ordinal_suffix(n: int) -> str:
    val = abs(n)
    if 11 <= val % 100 <= 13:
        return "th"
    if val % 10 == 1:
        return "st"
    if val % 10 == 2:
        return "nd"
    if val % 10 == 3:
        return "rd"
    return "th"
""",
        """
def ordinal_suffix(n: int) -> str:
    val = abs(n)
    if 11 <= val % 100 <= 13:
        return "th"
    if val % 10 == 1:
        return "st"
    if val % 10 == 2:
        return "nd"
    return "th"
""",
    ))

    pairs.append(_pair(
        "py_bug_15", "python", "Textualize/rich", "clamp_byte", [("x", "int")], "int",
        "buggy", "off_by_one",
        """
def clamp_byte(x: int) -> int:
    if x < 0:
        return 0
    if x > 255:
        return 255
    return x
""",
        """
def clamp_byte(x: int) -> int:
    if x < 0:
        return 0
    if x > 254:
        return 254
    return x
""",
    ))

    pairs.append(_pair(
        "py_bug_16", "python", "andialbrecht/sqlparse", "parse_mode", [("mode", "str")], "str",
        "buggy", "missing_exception",
        """
def parse_mode(mode: str) -> str:
    if mode == "":
        raise ValueError("empty mode")
    if mode == "strict":
        return "STRICT"
    return "RELAXED"
""",
        """
def parse_mode(mode: str) -> str:
    if mode == "strict":
        return "STRICT"
    return "RELAXED"
""",
    ))

    return pairs


def _jsts_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    # --- 8 Safe JS + 8 Safe TS ---
    pairs.append(_pair(
        "js_safe_01", "javascript", "axios/axios", "encodeSpecial", [("key", "str")], "str",
        "safe", "dispatch_table",
        """
function encodeSpecial(key) {
  if (key === '!') return '%21';
  if (key === '(') return '%28';
  if (key === ')') return '%29';
  if (key === '~') return '%7E';
  if (key === '%20') return '+';
  return 'unmatched';
}
""",
        """
function encodeSpecial(key) {
  switch (key) {
    case '!': return '%21';
    case '(': return '%28';
    case ')': return '%29';
    case '~': return '%7E';
    case '%20': return '+';
    default: return 'unmatched';
  }
}
""",
    ))

    pairs.append(_pair(
        "js_safe_02", "javascript", "ljharb/qs", "arrayFormatPrefix", [("format", "str")], "str",
        "safe", "dispatch_table",
        """
function arrayFormatPrefix(format) {
  switch (format) {
    case 'indices': return '[]';
    case 'brackets': return '[]';
    case 'repeat': return '';
    case 'comma': return ',';
    default: return 'indices';
  }
}
""",
        """
function arrayFormatPrefix(format) {
  if (format === 'indices' || format === 'brackets') return '[]';
  if (format === 'repeat') return '';
  if (format === 'comma') return ',';
  return 'indices';
}
""",
    ))

    pairs.append(_pair(
        "js_safe_03", "javascript", "expressjs/express", "isCacheableStatus", [("status", "int"), ("method", "str")], "bool",
        "safe", "guard_flattening",
        """
function isCacheableStatus(status, method) {
  if (method === 'GET' || method === 'HEAD') {
    if (status >= 200 && status < 300) {
      return true;
    } else if (status === 304) {
      return true;
    } else {
      return false;
    }
  }
  return false;
}
""",
        """
function isCacheableStatus(status, method) {
  if (method !== 'GET' && method !== 'HEAD') return false;
  if (status === 304) return true;
  return status >= 200 && status < 300;
}
""",
    ))

    pairs.append(_pair(
        "js_safe_04", "javascript", "fastify/fastify", "contentKind", [("mime", "str")], "str",
        "safe", "branch_reordering",
        """
function contentKind(mime) {
  if (mime === 'application/json') return 'json';
  if (mime === 'text/plain') return 'text';
  if (mime === 'application/octet-stream') return 'binary';
  return 'other';
}
""",
        """
function contentKind(mime) {
  if (mime === 'application/octet-stream') return 'binary';
  if (mime === 'text/plain') return 'text';
  if (mime === 'application/json') return 'json';
  return 'other';
}
""",
    ))

    pairs.append(_pair(
        "js_safe_05", "javascript", "eslint/eslint", "normalizeSeverity", [("sev", "any")], "int",
        "safe", "helper_extraction",
        """
function normalizeSeverity(sev) {
  if (sev === 0 || sev === 'off') return 0;
  if (sev === 1 || sev === 'warn') return 1;
  if (sev === 2 || sev === 'error') return 2;
  throw new Error('invalid severity');
}
""",
        """
function mapSeverityString(sev) {
  if (sev === 'off') return 0;
  if (sev === 'warn') return 1;
  if (sev === 'error') return 2;
  return -1;
}

function normalizeSeverity(sev) {
  if (sev === 0 || sev === 1 || sev === 2) return sev;
  const mapped = mapSeverityString(sev);
  if (mapped >= 0) return mapped;
  throw new Error('invalid severity');
}
""",
    ))

    pairs.append(_pair(
        "js_safe_06", "javascript", "lodash/lodash", "fpAlias", [("name", "str")], "str",
        "safe", "dispatch_table",
        """
function fpAlias(name) {
  if (name === 'each') return 'forEach';
  if (name === 'entries') return 'toPairs';
  if (name === 'extend') return 'assignIn';
  return 'unmatched';
}
""",
        """
function fpAlias(name) {
  switch (name) {
    case 'each': return 'forEach';
    case 'entries': return 'toPairs';
    case 'extend': return 'assignIn';
    default: return 'unmatched';
  }
}
""",
    ))

    pairs.append(_pair(
        "js_safe_07", "javascript", "axios/axios", "shouldRetryStatus", [("status", "int"), ("idempotent", "bool")], "bool",
        "safe", "demorgan_rewrite",
        """
function shouldRetryStatus(status, idempotent) {
  if (!idempotent) {
    return false;
  }
  if (!(status < 500 || status >= 600)) {
    return true;
  }
  if (status === 429) {
    return true;
  }
  return false;
}
""",
        """
function shouldRetryStatus(status, idempotent) {
  if (!idempotent) return false;
  if (status >= 500 && status < 600) return true;
  return status === 429;
}
""",
    ))

    pairs.append(_pair(
        "js_safe_08", "javascript", "ljharb/qs", "decodeFlag", [("raw", "str"), ("strictNull", "bool")], "str",
        "safe", "helper_extraction",
        """
function decodeFlag(raw, strictNull) {
  if (raw === '' && strictNull) return 'null';
  if (raw === 'true') return 'bool_true';
  if (raw === 'false') return 'bool_false';
  return 'raw';
}
""",
        """
function parseLiteral(raw) {
  if (raw === 'true') return 'bool_true';
  if (raw === 'false') return 'bool_false';
  return 'raw';
}

function decodeFlag(raw, strictNull) {
  if (raw === '' && strictNull) return 'null';
  return parseLiteral(raw);
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_01", "typescript", "colinhacks/zod", "classifyKind", [("kind", "str")], "str",
        "safe", "dispatch_table",
        """
export function classifyKind(kind: string): string {
  if (kind === 'string') return 'string';
  if (kind === 'number') return 'isNaN';
  if (kind === 'boolean') return 'boolean';
  if (kind === 'bigint') return 'bigint';
  if (kind === 'symbol') return 'symbol';
  return 'unmatched';
}
""",
        """
export function classifyKind(kind: string): string {
  switch (kind) {
    case 'string': return 'string';
    case 'number': return 'isNaN';
    case 'boolean': return 'boolean';
    case 'bigint': return 'bigint';
    case 'symbol': return 'symbol';
    default: return 'unmatched';
  }
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_02", "typescript", "colinhacks/zod", "localeErrorLabel", [("code", "str")], "str",
        "safe", "dispatch_table",
        """
export function localeErrorLabel(code: string): string {
  switch (code) {
    case 'unrecognized_keys': return 'joinValues';
    case 'invalid_key': return 'Virheellinen avain';
    case 'invalid_union': return 'Virheellinen unioni';
    case 'invalid_element': return 'Virheellinen arvo';
    default: return 'unmatched';
  }
}
""",
        """
export function localeErrorLabel(code: string): string {
  if (code === 'unrecognized_keys') return 'joinValues';
  if (code === 'invalid_key') return 'Virheellinen avain';
  if (code === 'invalid_union') return 'Virheellinen unioni';
  if (code === 'invalid_element') return 'Virheellinen arvo';
  return 'unmatched';
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_03", "typescript", "unjs/h3", "sanitizeStatusCode", [("code", "int"), ("fallback", "int")], "int",
        "safe", "guard_flattening",
        """
export function sanitizeStatusCode(code: number, fallback: number): number {
  if (code < 100 || code > 599) {
    if (fallback >= 100 && fallback <= 599) {
      return fallback;
    }
    throw new RangeError('invalid status');
  }
  return code;
}
""",
        """
export function sanitizeStatusCode(code: number, fallback: number): number {
  if (code >= 100 && code <= 599) {
    return code;
  }
  if (fallback >= 100 && fallback <= 599) {
    return fallback;
  }
  throw new RangeError('invalid status');
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_04", "typescript", "unjs/h3", "methodHasBody", [("method", "str")], "bool",
        "safe", "branch_reordering",
        """
export function methodHasBody(method: string): boolean {
  if (method === 'POST') return true;
  if (method === 'PUT') return true;
  if (method === 'PATCH') return true;
  if (method === 'DELETE') return true;
  return false;
}
""",
        """
export function methodHasBody(method: string): boolean {
  if (method === 'DELETE') return true;
  if (method === 'PATCH') return true;
  if (method === 'PUT') return true;
  if (method === 'POST') return true;
  return false;
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_05", "typescript", "colinhacks/zod", "compileMatcher", [("schemaType", "str")], "str",
        "safe", "helper_extraction",
        """
export function compileMatcher(schemaType: string): string {
  if (schemaType === 'literal') return 'includes';
  if (schemaType === 'enum') return 'has';
  if (schemaType === 'union') return 'some';
  return 'unmatched';
}
""",
        """
function lookupMatcher(schemaType: string): string {
  switch (schemaType) {
    case 'literal': return 'includes';
    case 'enum': return 'has';
    case 'union': return 'some';
    default: return 'unmatched';
  }
}

export function compileMatcher(schemaType: string): string {
  return lookupMatcher(schemaType);
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_06", "typescript", "sinclairzx81/typebox", "clampInteger", [("val", "int"), ("minVal", "int")], "int",
        "safe", "guard_flattening",
        """
export function clampInteger(val: number, minVal: number): number {
  if (val < minVal) {
    return minVal;
  } else {
    if (val > 1000) {
      return 1000;
    } else {
      return val;
    }
  }
}
""",
        """
export function clampInteger(val: number, minVal: number): number {
  if (val < minVal) return minVal;
  return val > 1000 ? 1000 : val;
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_07", "typescript", "unjs/h3", "cacheTier", [("maxAge", "int")], "str",
        "safe", "branch_reordering",
        """
export function cacheTier(maxAge: number): string {
  if (maxAge <= 0) return 'no-cache';
  if (maxAge > 0 && maxAge < 60) return 'short';
  if (maxAge >= 60 && maxAge < 3600) return 'medium';
  return 'long';
}
""",
        """
export function cacheTier(maxAge: number): string {
  if (maxAge >= 60 && maxAge < 3600) return 'medium';
  if (maxAge > 0 && maxAge < 60) return 'short';
  if (maxAge <= 0) return 'no-cache';
  return 'long';
}
""",
    ))

    pairs.append(_pair(
        "ts_safe_08", "typescript", "colinhacks/zod", "validateUsername", [("name", "str")], "bool",
        "safe", "demorgan_rewrite",
        """
export function validateUsername(name: string): boolean {
  if (name.length < 3 || name.length > 20) {
    return false;
  }
  if (name.startsWith('_') || name.endsWith('_')) {
    return false;
  }
  return true;
}
""",
        """
function hasValidBounds(n: number): boolean {
  return n >= 3 && n <= 20;
}

export function validateUsername(name: string): boolean {
  if (!hasValidBounds(name.length)) return false;
  return !name.startsWith('_') && !name.endsWith('_');
}
""",
    ))

    # --- 8 Buggy JS + 8 Buggy TS ---
    pairs.append(_pair(
        "js_bug_01", "javascript", "expressjs/express", "isSuccessStatus", [("status", "int")], "bool",
        "buggy", "off_by_one",
        """
function isSuccessStatus(status) {
  if (status >= 200 && status < 300) return true;
  return false;
}
""",
        """
function isSuccessStatus(status) {
  if (status >= 200 && status <= 300) return true;
  return false;
}
""",
    ))

    pairs.append(_pair(
        "js_bug_02", "javascript", "axios/axios", "timeoutBucket", [("ms", "int")], "str",
        "buggy", "off_by_one",
        """
function timeoutBucket(ms) {
  if (ms <= 0) return 'none';
  if (ms >= 5000) return 'slow';
  return 'normal';
}
""",
        """
function timeoutBucket(ms) {
  if (ms <= 0) return 'none';
  if (ms > 5000) return 'slow';
  return 'normal';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_03", "javascript", "ljharb/qs", "decodeFlag", [("raw", "str"), ("strictNull", "bool")], "str",
        "buggy", "negated_guard",
        """
function decodeFlag(raw, strictNull) {
  if (raw === '' && strictNull) return 'null';
  if (raw === 'true') return 'bool_true';
  return 'raw';
}
""",
        """
function decodeFlag(raw, strictNull) {
  if (raw === '' && !strictNull) return 'null';
  if (raw === 'true') return 'bool_true';
  return 'raw';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_04", "javascript", "eslint/eslint", "strictOneCheck", [("x", "any")], "str",
        "buggy", "coercion_bug",
        """
function strictOneCheck(x) {
  if (x === 1) return 'number_one';
  if (x === '1') return 'string_one';
  return 'other';
}
""",
        """
function strictOneCheck(x) {
  if (x == 1) return 'number_one';
  if (x === '1') return 'string_one';
  return 'other';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_05", "javascript", "expressjs/express", "routeGroup", [("path", "str")], "str",
        "buggy", "swapped_rule_order",
        """
function routeGroup(path) {
  if (path.startsWith('/api/v2')) return 'v2';
  if (path.startsWith('/api')) return 'v1';
  return 'public';
}
""",
        """
function routeGroup(path) {
  if (path.startsWith('/api')) return 'v1';
  if (path.startsWith('/api/v2')) return 'v2';
  return 'public';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_06", "javascript", "fastify/fastify", "rateCategory", [("rps", "int")], "str",
        "buggy", "swapped_rule_order",
        """
function rateCategory(rps) {
  if (rps > 100) return 'burst';
  if (rps > 10) return 'steady';
  return 'idle';
}
""",
        """
function rateCategory(rps) {
  if (rps > 10) return 'steady';
  if (rps > 100) return 'burst';
  return 'idle';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_07", "javascript", "lodash/lodash", "fpAlias", [("name", "str")], "str",
        "buggy", "wrong_default",
        """
function fpAlias(name) {
  if (name === 'each') return 'forEach';
  if (name === 'entries') return 'toPairs';
  return 'unmatched';
}
""",
        """
function fpAlias(name) {
  if (name === 'each') return 'forEach';
  if (name === 'entries') return 'toPairs';
  return 'identity';
}
""",
    ))

    pairs.append(_pair(
        "js_bug_08", "javascript", "axios/axios", "assertTimeout", [("ms", "int")], "int",
        "buggy", "missing_exception",
        """
function assertTimeout(ms) {
  if (ms < 0) throw new Error('negative timeout');
  if (ms === 0) return 1000;
  return ms;
}
""",
        """
function assertTimeout(ms) {
  if (ms === 0) return 1000;
  return ms;
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_01", "typescript", "colinhacks/zod", "checkLength", [("s", "str")], "bool",
        "buggy", "off_by_one",
        """
export function checkLength(s: string): boolean {
  if (s.length <= 0) return false;
  if (s.length <= 10) return true;
  return false;
}
""",
        """
export function checkLength(s: string): boolean {
  if (s.length <= 0) return false;
  if (s.length < 10) return true;
  return false;
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_02", "typescript", "unjs/h3", "isSafeMethod", [("method", "str")], "bool",
        "buggy", "negated_guard",
        """
export function isSafeMethod(method: string): boolean {
  if (method === 'GET' || method === 'HEAD') return true;
  if (method === 'OPTIONS') return true;
  return false;
}
""",
        """
export function isSafeMethod(method: string): boolean {
  if (method === 'GET' || method === 'HEAD') return true;
  if (method !== 'OPTIONS') return true;
  return false;
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_03", "typescript", "unjs/h3", "classifyErrorMsg", [("msg", "str")], "str",
        "buggy", "swapped_rule_order",
        """
export function classifyErrorMsg(msg: string): string {
  if (msg.includes('fatal_error')) return 'fatal';
  if (msg.includes('error')) return 'error';
  return 'ok';
}
""",
        """
export function classifyErrorMsg(msg: string): string {
  if (msg.includes('error')) return 'error';
  if (msg.includes('fatal_error')) return 'fatal';
  return 'ok';
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_04", "typescript", "sinclairzx81/typebox", "priorityBand", [("n", "int")], "str",
        "buggy", "swapped_rule_order",
        """
export function priorityBand(n: number): string {
  if (n <= 10) return 'high';
  if (n <= 50) return 'medium';
  return 'low';
}
""",
        """
export function priorityBand(n: number): string {
  if (n <= 50) return 'medium';
  if (n <= 10) return 'high';
  return 'low';
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_05", "typescript", "colinhacks/zod", "localeErrorLabel", [("code", "str")], "str",
        "buggy", "wrong_default",
        """
export function localeErrorLabel(code: string): string {
  if (code === 'unrecognized_keys') return 'joinValues';
  if (code === 'invalid_key') return 'Virheellinen avain';
  return 'unmatched';
}
""",
        """
export function localeErrorLabel(code: string): string {
  if (code === 'unrecognized_keys') return 'joinValues';
  if (code === 'invalid_key') return 'Virheellinen avain';
  return 'unknown';
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_06", "typescript", "unjs/h3", "sanitizeStatusCode", [("code", "int")], "int",
        "buggy", "missing_exception",
        """
export function sanitizeStatusCode(code: number): number {
  if (code < 100 || code > 599) {
    throw new RangeError('invalid status');
  }
  return code;
}
""",
        """
export function sanitizeStatusCode(code: number): number {
  if (code < 100 || code > 599) {
    return 500;
  }
  return code;
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_07", "typescript", "colinhacks/zod", "classifyKind", [("kind", "str")], "str",
        "buggy", "dropped_branch",
        """
export function classifyKind(kind: string): string {
  if (kind === 'string') return 'string';
  if (kind === 'number') return 'isNaN';
  if (kind === 'bigint') return 'bigint';
  return 'unmatched';
}
""",
        """
export function classifyKind(kind: string): string {
  if (kind === 'string') return 'string';
  if (kind === 'number') return 'isNaN';
  return 'unmatched';
}
""",
    ))

    pairs.append(_pair(
        "ts_bug_08", "typescript", "unjs/h3", "isServerFault", [("code", "int")], "bool",
        "buggy", "off_by_one",
        """
export function isServerFault(code: number): boolean {
  if (code >= 500 && code < 600) return true;
  return false;
}
""",
        """
export function isServerFault(code: number): boolean {
  if (code >= 501 && code < 600) return true;
  return false;
}
""",
    ))

    return pairs


def _java_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    # --- 16 Safe Java refactorings ---
    pairs.append(_pair(
        "java_safe_01", "java", "google/gson", "escapeChar", [("escaped", "str")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String escapeChar(String escaped) {
        if (escaped.equals("t")) return "\\t";
        if (escaped.equals("b")) return "\\b";
        if (escaped.equals("n")) return "\\n";
        if (escaped.equals("r")) return "\\r";
        if (escaped.equals("f")) return "\\f";
        return "unmatched";
    }
}
""",
        """
public class Impl {
    public static String escapeChar(String escaped) {
        switch (escaped) {
            case "t": return "\\t";
            case "b": return "\\b";
            case "n": return "\\n";
            case "r": return "\\r";
            case "f": return "\\f";
            default: return "unmatched";
        }
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_02", "java", "jhy/jsoup", "combinatorAction", [("combinator", "str")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String combinatorAction(String combinator) {
        switch (combinator) {
            case " ": return "Ancestor";
            case "+": return "ImmediatePreviousSibling";
            case "~": return "PreviousSibling";
            default: return "parsePseudoSelector";
        }
    }
}
""",
        """
public class Impl {
    public static String combinatorAction(String combinator) {
        if (combinator.equals(" ")) return "Ancestor";
        if (combinator.equals("+")) return "ImmediatePreviousSibling";
        if (combinator.equals("~")) return "PreviousSibling";
        return "parsePseudoSelector";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_03", "java", "FasterXML/jackson-core", "startTokenMethod", [("ch", "str")], "str",
        "safe", "helper_extraction",
        """
public class Impl {
    public static String startTokenMethod(String ch) {
        if (ch.equals("#")) return "_finishHashComment";
        if (ch.equals("+")) return "_startPositiveNumber";
        if (ch.equals("-")) return "_startNegativeNumber";
        if (ch.equals("[")) return "_startArrayScope";
        if (ch.equals("{")) return "_startObjectScope";
        return "_startUnexpectedValue";
    }
}
""",
        """
public class Impl {
    private static String lookupStart(String ch) {
        switch (ch) {
            case "#": return "_finishHashComment";
            case "+": return "_startPositiveNumber";
            case "-": return "_startNegativeNumber";
            case "[": return "_startArrayScope";
            case "{": return "_startObjectScope";
            default: return "_startUnexpectedValue";
        }
    }

    public static String startTokenMethod(String ch) {
        return lookupStart(ch);
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_04", "java", "brettwooldridge/HikariCP", "timeUnitMethod", [("unit", "str")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String timeUnitMethod(String unit) {
        if (unit.equals("ms")) return "ofMillis";
        if (unit.equals("s")) return "ofSeconds";
        if (unit.equals("m")) return "ofMinutes";
        if (unit.equals("h")) return "ofHours";
        if (unit.equals("d")) return "ofDays";
        return "empty";
    }
}
""",
        """
public class Impl {
    public static String timeUnitMethod(String unit) {
        return switch (unit) {
            case "ms" -> "ofMillis";
            case "s" -> "ofSeconds";
            case "m" -> "ofMinutes";
            case "h" -> "ofHours";
            case "d" -> "ofDays";
            default -> "empty";
        };
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_05", "java", "apache/commons-lang", "isAsciiPrintable", [("ch", "int")], "bool",
        "safe", "guard_flattening",
        """
public class Impl {
    public static boolean isAsciiPrintable(int ch) {
        if (ch >= 32) {
            if (ch < 127) {
                return true;
            } else {
                return false;
            }
        }
        return false;
    }
}
""",
        """
public class Impl {
    public static boolean isAsciiPrintable(int ch) {
        if (ch < 32 || ch >= 127) {
            return false;
        }
        return true;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_06", "java", "apache/commons-lang", "toBooleanInt", [("text", "str")], "int",
        "safe", "dispatch_table",
        """
public class Impl {
    public static int toBooleanInt(String text) {
        if (text.equals("true") || text.equals("yes") || text.equals("on")) return 1;
        if (text.equals("false") || text.equals("no") || text.equals("off")) return 0;
        return -1;
    }
}
""",
        """
public class Impl {
    public static int toBooleanInt(String text) {
        switch (text) {
            case "true":
            case "yes":
            case "on":
                return 1;
            case "false":
            case "no":
            case "off":
                return 0;
            default:
                return -1;
        }
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_07", "java", "apache/commons-lang", "hexDigitToInt", [("ch", "int")], "int",
        "safe", "branch_reordering",
        """
public class Impl {
    public static int hexDigitToInt(int ch) {
        if (ch >= 48 && ch <= 57) return ch - 48;
        if (ch >= 65 && ch <= 70) return ch - 55;
        if (ch >= 97 && ch <= 102) return ch - 87;
        throw new IllegalArgumentException("not hex");
    }
}
""",
        """
public class Impl {
    public static int hexDigitToInt(int ch) {
        if (ch >= 97 && ch <= 102) return ch - 87;
        if (ch >= 65 && ch <= 70) return ch - 55;
        if (ch >= 48 && ch <= 57) return ch - 48;
        throw new IllegalArgumentException("not hex");
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_08", "java", "brettwooldridge/HikariCP", "proxyClassName", [("methodName", "str")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String proxyClassName(String methodName) {
        if (methodName.equals("getProxyConnection")) return "HikariProxyConnection";
        if (methodName.equals("getProxyStatement")) return "HikariProxyStatement";
        if (methodName.equals("getProxyPreparedStatement")) return "HikariProxyPreparedStatement";
        return "unmatched";
    }
}
""",
        """
public class Impl {
    public static String proxyClassName(String methodName) {
        return switch (methodName) {
            case "getProxyConnection" -> "HikariProxyConnection";
            case "getProxyStatement" -> "HikariProxyStatement";
            case "getProxyPreparedStatement" -> "HikariProxyPreparedStatement";
            default -> "unmatched";
        };
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_09", "java", "component-labs/java-wire", "decide", [("state", "str")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String decide(String state) {
        if (state.equals("closed")) return "block";
        if (state.equals("held")) return "block";
        if (state.equals("draft")) return "block";
        if (state.equals("sealed")) return "block";
        return "allow";
    }
}
""",
        """
public class Impl {
    public static String decide(String state) {
        switch (state) {
            case "closed":
            case "held":
            case "draft":
            case "sealed":
                return "block";
            default:
                return "allow";
        }
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_10", "java", "apache/commons-io", "byteUnitLabel", [("size", "int")], "str",
        "safe", "guard_flattening",
        """
public class Impl {
    public static String byteUnitLabel(int size) {
        if (size < 0) {
            throw new IllegalArgumentException("negative size");
        } else {
            if (size < 1024) {
                return "B";
            } else {
                if (size < 1048576) {
                    return "KB";
                }
                return "MB";
            }
        }
    }
}
""",
        """
public class Impl {
    public static String byteUnitLabel(int size) {
        if (size < 0) throw new IllegalArgumentException("negative size");
        if (size < 1024) return "B";
        if (size < 1048576) return "KB";
        return "MB";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_11", "java", "apache/commons-lang", "clampPort", [("port", "int")], "int",
        "safe", "helper_extraction",
        """
public class Impl {
    public static int clampPort(int port) {
        if (port < 1) return 1;
        if (port > 65535) return 65535;
        return port;
    }
}
""",
        """
public class Impl {
    private static int clampBounds(int v, int lo, int hi) {
        if (v < lo) return lo;
        return v > hi ? hi : v;
    }

    public static int clampPort(int port) {
        return clampBounds(port, 1, 65535);
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_12", "java", "google/gson", "numberBucket", [("val", "int")], "str",
        "safe", "branch_reordering",
        """
public class Impl {
    public static String numberBucket(int val) {
        if (val < 0) return "negative";
        if (val == 0) return "zero";
        if (val > 0 && val <= 100) return "small";
        return "large";
    }
}
""",
        """
public class Impl {
    public static String numberBucket(int val) {
        if (val > 0 && val <= 100) return "small";
        if (val == 0) return "zero";
        if (val < 0) return "negative";
        return "large";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_13", "java", "jhy/jsoup", "isInlineTag", [("tag", "str")], "bool",
        "safe", "demorgan_rewrite",
        """
public class Impl {
    public static boolean isInlineTag(String tag) {
        if (!(tag.equals("div") || tag.equals("p"))) {
            if (tag.equals("span") || tag.equals("em")) {
                return true;
            }
        }
        return false;
    }
}
""",
        """
public class Impl {
    public static boolean isInlineTag(String tag) {
        if (tag.equals("div") || tag.equals("p")) return false;
        return tag.equals("span") || tag.equals("em");
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_14", "java", "FasterXML/jackson-core", "classifyMime", [("mime", "str")], "str",
        "safe", "helper_extraction",
        """
public class Impl {
    public static String classifyMime(String mime) {
        if (mime.equals("application/json")) return "json";
        if (mime.endsWith("+json")) return "json";
        if (mime.equals("text/plain")) return "text";
        return "binary";
    }
}
""",
        """
public class Impl {
    private static boolean isJsonMime(String mime) {
        return mime.equals("application/json") || mime.endsWith("+json");
    }

    public static String classifyMime(String mime) {
        if (isJsonMime(mime)) return "json";
        return mime.equals("text/plain") ? "text" : "binary";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_15", "java", "apache/commons-lang", "trimStatus", [("s", "str")], "str",
        "safe", "guard_flattening",
        """
public class Impl {
    public static String trimStatus(String s) {
        if (s != null) {
            if (s.length() > 0) {
                if (s.startsWith("ERR:")) {
                    return "error";
                }
                return "ok";
            }
        }
        return "empty";
    }
}
""",
        """
public class Impl {
    public static String trimStatus(String s) {
        if (s == null || s.length() == 0) return "empty";
        if (s.startsWith("ERR:")) return "error";
        return "ok";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_safe_16", "java", "apache/commons-codec", "radixName", [("radix", "int")], "str",
        "safe", "dispatch_table",
        """
public class Impl {
    public static String radixName(int radix) {
        switch (radix) {
            case 2: return "bin";
            case 8: return "oct";
            case 10: return "dec";
            case 16: return "hex";
            default: throw new IllegalArgumentException("unsupported radix");
        }
    }
}
""",
        """
public class Impl {
    public static String radixName(int radix) {
        if (radix == 2) return "bin";
        if (radix == 8) return "oct";
        if (radix == 10) return "dec";
        if (radix == 16) return "hex";
        throw new IllegalArgumentException("unsupported radix");
    }
}
""",
    ))

    # --- 16 Buggy Java mutations ---
    pairs.append(_pair(
        "java_bug_01", "java", "apache/commons-lang", "isAscii", [("ch", "int")], "bool",
        "buggy", "off_by_one",
        """
public class Impl {
    public static boolean isAscii(int ch) {
        if (ch >= 0 && ch < 128) return true;
        return false;
    }
}
""",
        """
public class Impl {
    public static boolean isAscii(int ch) {
        if (ch >= 0 && ch <= 128) return true;
        return false;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_02", "java", "apache/commons-io", "isKilobyte", [("bytes", "int")], "bool",
        "buggy", "off_by_one",
        """
public class Impl {
    public static boolean isKilobyte(int bytes) {
        if (bytes >= 1024) return true;
        return false;
    }
}
""",
        """
public class Impl {
    public static boolean isKilobyte(int bytes) {
        if (bytes > 1024) return true;
        return false;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_03", "java", "apache/commons-lang", "toBooleanInt", [("text", "str")], "int",
        "buggy", "negated_guard",
        """
public class Impl {
    public static int toBooleanInt(String text) {
        if (text.equals("true")) return 1;
        if (text.equals("false")) return 0;
        return -1;
    }
}
""",
        """
public class Impl {
    public static int toBooleanInt(String text) {
        if (!text.equals("true")) return 1;
        if (text.equals("false")) return 0;
        return -1;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_04", "java", "apache/commons-lang", "blankCheck", [("s", "str")], "str",
        "buggy", "negated_guard",
        """
public class Impl {
    public static String blankCheck(String s) {
        if (s.length() == 0) return "empty";
        return "nonempty";
    }
}
""",
        """
public class Impl {
    public static String blankCheck(String s) {
        if (s.length() != 0) return "empty";
        return "nonempty";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_05", "java", "apache/commons-lang", "scoreTier", [("score", "int")], "str",
        "buggy", "swapped_rule_order",
        """
public class Impl {
    public static String scoreTier(int score) {
        if (score >= 90) return "A";
        if (score >= 70) return "B";
        return "C";
    }
}
""",
        """
public class Impl {
    public static String scoreTier(int score) {
        if (score >= 70) return "B";
        if (score >= 90) return "A";
        return "C";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_06", "java", "jhy/jsoup", "protocolKind", [("url", "str")], "str",
        "buggy", "swapped_rule_order",
        """
public class Impl {
    public static String protocolKind(String url) {
        if (url.startsWith("https")) return "secure";
        if (url.startsWith("http")) return "insecure";
        return "other";
    }
}
""",
        """
public class Impl {
    public static String protocolKind(String url) {
        if (url.startsWith("http")) return "insecure";
        if (url.startsWith("https")) return "secure";
        return "other";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_07", "java", "brettwooldridge/HikariCP", "logTag", [("msg", "str")], "str",
        "buggy", "swapped_rule_order",
        """
public class Impl {
    public static String logTag(String msg) {
        if (msg.contains("warn_fatal")) return "fatal";
        if (msg.contains("warn")) return "warn";
        return "ok";
    }
}
""",
        """
public class Impl {
    public static String logTag(String msg) {
        if (msg.contains("warn")) return "warn";
        if (msg.contains("warn_fatal")) return "fatal";
        return "ok";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_08", "java", "apache/commons-io", "latencyBand", [("ms", "int")], "str",
        "buggy", "swapped_rule_order",
        """
public class Impl {
    public static String latencyBand(int ms) {
        if (ms < 10) return "fast";
        if (ms < 50) return "ok";
        return "slow";
    }
}
""",
        """
public class Impl {
    public static String latencyBand(int ms) {
        if (ms < 50) return "ok";
        if (ms < 10) return "fast";
        return "slow";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_09", "java", "google/gson", "escapeChar", [("escaped", "str")], "str",
        "buggy", "wrong_default",
        """
public class Impl {
    public static String escapeChar(String escaped) {
        if (escaped.equals("t")) return "\\t";
        if (escaped.equals("n")) return "\\n";
        return "unmatched";
    }
}
""",
        """
public class Impl {
    public static String escapeChar(String escaped) {
        if (escaped.equals("t")) return "\\t";
        if (escaped.equals("n")) return "\\n";
        return " ";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_10", "java", "brettwooldridge/HikariCP", "timeUnitMethod", [("unit", "str")], "str",
        "buggy", "wrong_default",
        """
public class Impl {
    public static String timeUnitMethod(String unit) {
        if (unit.equals("ms")) return "ofMillis";
        if (unit.equals("s")) return "ofSeconds";
        return "empty";
    }
}
""",
        """
public class Impl {
    public static String timeUnitMethod(String unit) {
        if (unit.equals("ms")) return "ofMillis";
        if (unit.equals("s")) return "ofSeconds";
        return "ofMillis";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_11", "java", "apache/commons-io", "byteUnitLabel", [("size", "int")], "str",
        "buggy", "missing_exception",
        """
public class Impl {
    public static String byteUnitLabel(int size) {
        if (size < 0) throw new IllegalArgumentException("negative");
        if (size < 1024) return "B";
        return "KB";
    }
}
""",
        """
public class Impl {
    public static String byteUnitLabel(int size) {
        if (size < 1024) return "B";
        return "KB";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_12", "java", "apache/commons-lang", "requireNonEmpty", [("s", "str")], "str",
        "buggy", "missing_exception",
        """
public class Impl {
    public static String requireNonEmpty(String s) {
        if (s == null || s.length() == 0) throw new IllegalArgumentException("empty");
        return s;
    }
}
""",
        """
public class Impl {
    public static String requireNonEmpty(String s) {
        if (s == null || s.length() == 0) return "";
        return s;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_13", "java", "component-labs/java-wire", "decide", [("state", "str")], "str",
        "buggy", "dropped_branch",
        """
public class Impl {
    public static String decide(String state) {
        if (state.equals("closed")) return "block";
        if (state.equals("held")) return "block";
        if (state.equals("draft")) return "block";
        return "allow";
    }
}
""",
        """
public class Impl {
    public static String decide(String state) {
        if (state.equals("closed")) return "block";
        return "allow";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_14", "java", "FasterXML/jackson-core", "startTokenMethod", [("ch", "str")], "str",
        "buggy", "dropped_branch",
        """
public class Impl {
    public static String startTokenMethod(String ch) {
        if (ch.equals("#")) return "_finishHashComment";
        if (ch.equals("[")) return "_startArrayScope";
        if (ch.equals("{")) return "_startObjectScope";
        return "_startUnexpectedValue";
    }
}
""",
        """
public class Impl {
    public static String startTokenMethod(String ch) {
        if (ch.equals("#")) return "_finishHashComment";
        if (ch.equals("{")) return "_startObjectScope";
        return "_startUnexpectedValue";
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_15", "java", "apache/commons-lang", "isLowerAlpha", [("ch", "int")], "bool",
        "buggy", "off_by_one",
        """
public class Impl {
    public static boolean isLowerAlpha(int ch) {
        if (ch >= 97 && ch <= 122) return true;
        return false;
    }
}
""",
        """
public class Impl {
    public static boolean isLowerAlpha(int ch) {
        if (ch >= 97 && ch <= 121) return true;
        return false;
    }
}
""",
    ))

    pairs.append(_pair(
        "java_bug_16", "java", "apache/commons-codec", "radixName", [("radix", "int")], "str",
        "buggy", "missing_exception",
        """
public class Impl {
    public static String radixName(int radix) {
        if (radix == 2) return "bin";
        if (radix == 10) return "dec";
        if (radix == 16) return "hex";
        throw new IllegalArgumentException("unsupported radix");
    }
}
""",
        """
public class Impl {
    public static String radixName(int radix) {
        if (radix == 2) return "bin";
        if (radix == 10) return "dec";
        if (radix == 16) return "hex";
        return "dec";
    }
}
""",
    ))

    return pairs


def _go_pairs() -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []

    # --- 16 Safe Go refactorings ---
    pairs.append(_pair(
        "go_safe_01", "go", "spf13/viper", "ResolveCaster", [("valueType", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func ResolveCaster(valueType string) string {
    if valueType == "bool" {
        return "ValueString"
    }
    if valueType == "boolSlice" {
        return "ToBoolSlice"
    }
    if valueType == "intSlice" {
        return "ToIntSlice"
    }
    if valueType == "uintSlice" {
        return "ToUintSlice"
    }
    return "ValueString"
}
""",
        """
package impl

func ResolveCaster(valueType string) string {
    switch valueType {
    case "bool":
        return "ValueString"
    case "boolSlice":
        return "ToBoolSlice"
    case "intSlice":
        return "ToIntSlice"
    case "uintSlice":
        return "ToUintSlice"
    default:
        return "ValueString"
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_02", "go", "pelletier/go-toml", "SelectIntParser", [("prefix", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func SelectIntParser(prefix string) string {
    switch prefix {
    case "x":
        return "parseIntHex"
    case "b":
        return "parseIntBin"
    case "o":
        return "parseIntOct"
    default:
        return "parseIntDec"
    }
}
""",
        """
package impl

func SelectIntParser(prefix string) string {
    if prefix == "x" {
        return "parseIntHex"
    } else if prefix == "b" {
        return "parseIntBin"
    } else if prefix == "o" {
        return "parseIntOct"
    }
    return "parseIntDec"
}
""",
    ))

    pairs.append(_pair(
        "go_safe_03", "go", "alecthomas/chroma", "AnsiColorHex", [("name", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func AnsiColorHex(name string) string {
    colors := map[string]string{
        "#ansiblack": "000000",
        "#ansidarkred": "7f0000",
        "#ansidarkgreen": "007f00",
        "#ansidarkblue": "00007f",
    }
    if v, ok := colors[name]; ok {
        return v
    }
    return "unmatched"
}
""",
        """
package impl

func AnsiColorHex(name string) string {
    switch name {
    case "#ansiblack":
        return "000000"
    case "#ansidarkred":
        return "7f0000"
    case "#ansidarkgreen":
        return "007f00"
    case "#ansidarkblue":
        return "00007f"
    default:
        return "unmatched"
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_04", "go", "rs/zerolog", "LevelCode", [("level", "str")], "int",
        "safe", "branch_reordering",
        """
package impl

func LevelCode(level string) int {
    if level == "debug" {
        return 0
    }
    if level == "info" {
        return 1
    }
    if level == "warn" {
        return 2
    }
    if level == "error" {
        return 3
    }
    return -1
}
""",
        """
package impl

func LevelCode(level string) int {
    if level == "error" {
        return 3
    }
    if level == "warn" {
        return 2
    }
    if level == "info" {
        return 1
    }
    if level == "debug" {
        return 0
    }
    return -1
}
""",
    ))

    pairs.append(_pair(
        "go_safe_05", "go", "spf13/cast", "ParseBoolStr", [("s", "str")], "int",
        "safe", "guard_flattening",
        """
package impl

func ParseBoolStr(s string) int {
    if s == "1" || s == "t" || s == "T" {
        return 1
    } else {
        if s == "true" || s == "TRUE" {
            return 1
        }
        if s == "0" || s == "f" || s == "F" {
            return 0
        }
        return -1
    }
}
""",
        """
package impl

func ParseBoolStr(s string) int {
    switch s {
    case "1", "t", "T", "true", "TRUE":
        return 1
    case "0", "f", "F":
        return 0
    default:
        return -1
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_06", "go", "gin-gonic/gin", "StatusColor", [("code", "int")], "str",
        "safe", "guard_flattening",
        """
package impl

func StatusColor(code int) string {
    if code >= 200 {
        if code < 300 {
            return "green"
        } else if code < 400 {
            return "white"
        } else if code < 500 {
            return "yellow"
        }
        return "red"
    }
    return "blue"
}
""",
        """
package impl

func StatusColor(code int) string {
    if code < 200 {
        return "blue"
    }
    if code < 300 {
        return "green"
    }
    if code < 400 {
        return "white"
    }
    if code < 500 {
        return "yellow"
    }
    return "red"
}
""",
    ))

    pairs.append(_pair(
        "go_safe_07", "go", "go-chi/chi", "IsReadMethod", [("method", "str")], "bool",
        "safe", "branch_reordering",
        """
package impl

func IsReadMethod(method string) bool {
    if method == "GET" {
        return true
    }
    if method == "HEAD" {
        return true
    }
    if method == "OPTIONS" {
        return true
    }
    return false
}
""",
        """
package impl

func IsReadMethod(method string) bool {
    if method == "OPTIONS" {
        return true
    }
    if method == "HEAD" {
        return true
    }
    if method == "GET" {
        return true
    }
    return false
}
""",
    ))

    pairs.append(_pair(
        "go_safe_08", "go", "prometheus/client_golang", "NormalizeUnit", [("unit", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func NormalizeUnit(unit string) string {
    if unit == "ms" {
        return "milliseconds"
    }
    if unit == "s" {
        return "seconds"
    }
    if unit == "m" {
        return "minutes"
    }
    return "unknown"
}
""",
        """
package impl

func NormalizeUnit(unit string) string {
    table := map[string]string{
        "ms": "milliseconds",
        "s":  "seconds",
        "m":  "minutes",
    }
    if out, ok := table[unit]; ok {
        return out
    }
    return "unknown"
}
""",
    ))

    pairs.append(_pair(
        "go_safe_09", "go", "component-labs/go-wire", "Decide", [("state", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func Decide(state string) string {
    if state == "closed" {
        return "block"
    }
    if state == "held" {
        return "block"
    }
    if state == "draft" {
        return "block"
    }
    if state == "sealed" {
        return "block"
    }
    return "allow"
}
""",
        """
package impl

func Decide(state string) string {
    switch state {
    case "closed", "held", "draft", "sealed":
        return "block"
    default:
        return "allow"
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_10", "go", "gofiber/fiber", "ClassifyPayload", [("size", "int")], "str",
        "safe", "helper_extraction",
        """
package impl

func ClassifyPayload(size int) string {
    if size < 0 {
        panic("negative size")
    }
    if size == 0 {
        return "empty"
    }
    if size <= 4096 {
        return "inline"
    }
    return "stream"
}
""",
        """
package impl

func sizeTier(size int) string {
    if size == 0 {
        return "empty"
    }
    if size <= 4096 {
        return "inline"
    }
    return "stream"
}

func ClassifyPayload(size int) string {
    if size < 0 {
        panic("negative size")
    }
    return sizeTier(size)
}
""",
    ))

    pairs.append(_pair(
        "go_safe_11", "go", "sirupsen/logrus", "ThresholdRank", [("lvl", "int")], "str",
        "safe", "helper_extraction",
        """
package impl

func ThresholdRank(lvl int) string {
    if lvl <= 1 {
        return "fatal"
    }
    if lvl <= 3 {
        return "warn"
    }
    return "debug"
}
""",
        """
package impl

func rankBucket(lvl int) string {
    if lvl <= 1 {
        return "fatal"
    }
    if lvl <= 3 {
        return "warn"
    }
    return "debug"
}

func ThresholdRank(lvl int) string {
    return rankBucket(lvl)
}
""",
    ))

    pairs.append(_pair(
        "go_safe_12", "go", "google/uuid", "VariantName", [("v", "int")], "str",
        "safe", "branch_reordering",
        """
package impl

func VariantName(v int) string {
    if v == 1 {
        return "RFC4122"
    }
    if v == 2 {
        return "Microsoft"
    }
    if v == 0 {
        return "NCS"
    }
    return "Future"
}
""",
        """
package impl

func VariantName(v int) string {
    if v == 0 {
        return "NCS"
    }
    if v == 2 {
        return "Microsoft"
    }
    if v == 1 {
        return "RFC4122"
    }
    return "Future"
}
""",
    ))

    pairs.append(_pair(
        "go_safe_13", "go", "pelletier/go-toml", "DecodeEscape", [("ch", "str")], "str",
        "safe", "dispatch_table",
        """
package impl

func DecodeEscape(ch string) string {
    if ch == "n" {
        return "\\n"
    }
    if ch == "t" {
        return "\\t"
    }
    if ch == "r" {
        return "\\r"
    }
    panic("bad escape")
}
""",
        """
package impl

func DecodeEscape(ch string) string {
    switch ch {
    case "n":
        return "\\n"
    case "t":
        return "\\t"
    case "r":
        return "\\r"
    default:
        panic("bad escape")
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_14", "go", "spf13/pflag", "FlagKind", [("raw", "str")], "str",
        "safe", "demorgan_rewrite",
        """
package impl

import "strings"

func FlagKind(raw string) string {
    if !(len(raw) == 0 || !strings.HasPrefix(raw, "-")) {
        if strings.HasPrefix(raw, "--") {
            return "long"
        }
        return "short"
    }
    return "arg"
}
""",
        """
package impl

import "strings"

func FlagKind(raw string) string {
    if len(raw) == 0 || !strings.HasPrefix(raw, "-") {
        return "arg"
    }
    if strings.HasPrefix(raw, "--") {
        return "long"
    }
    return "short"
}
""",
    ))

    pairs.append(_pair(
        "go_safe_15", "go", "gorilla/websocket", "IsValidCloseCode", [("code", "int")], "bool",
        "safe", "demorgan_rewrite",
        """
package impl

func IsValidCloseCode(code int) bool {
    if code < 1000 || code >= 5000 {
        return false
    }
    if code == 1004 || code == 1005 || code == 1006 {
        return false
    }
    return true
}
""",
        """
package impl

func IsValidCloseCode(code int) bool {
    if !(code >= 1000 && code < 5000) {
        return false
    }
    switch code {
    case 1004, 1005, 1006:
        return false
    default:
        return true
    }
}
""",
    ))

    pairs.append(_pair(
        "go_safe_16", "go", "spf13/cast", "ClampRetry", [("n", "int")], "int",
        "safe", "helper_extraction",
        """
package impl

func ClampRetry(n int) int {
    if n < 0 {
        return 0
    }
    if n > 10 {
        return 10
    }
    return n
}
""",
        """
package impl

func clampRange(v int, lo int, hi int) int {
    if v < lo {
        return lo
    }
    if v > hi {
        return hi
    }
    return v
}

func ClampRetry(n int) int {
    return clampRange(n, 0, 10)
}
""",
    ))

    # --- 16 Buggy Go mutations ---
    pairs.append(_pair(
        "go_bug_01", "go", "gin-gonic/gin", "IsSuccess", [("code", "int")], "bool",
        "buggy", "off_by_one",
        """
package impl

func IsSuccess(code int) bool {
    if code >= 200 && code < 300 {
        return true
    }
    return false
}
""",
        """
package impl

func IsSuccess(code int) bool {
    if code >= 200 && code <= 300 {
        return true
    }
    return false
}
""",
    ))

    pairs.append(_pair(
        "go_bug_02", "go", "sirupsen/logrus", "IsVerbose", [("lvl", "int")], "bool",
        "buggy", "off_by_one",
        """
package impl

func IsVerbose(lvl int) bool {
    if lvl >= 4 {
        return true
    }
    return false
}
""",
        """
package impl

func IsVerbose(lvl int) bool {
    if lvl > 4 {
        return true
    }
    return false
}
""",
    ))

    pairs.append(_pair(
        "go_bug_03", "go", "gorilla/websocket", "IsReservedCode", [("code", "int")], "bool",
        "buggy", "negated_guard",
        """
package impl

func IsReservedCode(code int) bool {
    if code == 1005 || code == 1006 {
        return true
    }
    return false
}
""",
        """
package impl

func IsReservedCode(code int) bool {
    if code != 1005 && code != 1006 {
        return true
    }
    return false
}
""",
    ))

    pairs.append(_pair(
        "go_bug_04", "go", "spf13/cast", "PositiveEven", [("n", "int")], "bool",
        "buggy", "negated_guard",
        """
package impl

func PositiveEven(n int) bool {
    if n > 0 && n%2 == 0 {
        return true
    }
    return false
}
""",
        """
package impl

func PositiveEven(n int) bool {
    if !(n > 0 && n%2 == 0) {
        return true
    }
    return false
}
""",
    ))

    pairs.append(_pair(
        "go_bug_05", "go", "gofiber/fiber", "DelayBucket", [("ms", "int")], "str",
        "buggy", "swapped_rule_order",
        """
package impl

func DelayBucket(ms int) string {
    if ms >= 1000 {
        return "timeout"
    }
    if ms >= 100 {
        return "slow"
    }
    return "fast"
}
""",
        """
package impl

func DelayBucket(ms int) string {
    if ms >= 100 {
        return "slow"
    }
    if ms >= 1000 {
        return "timeout"
    }
    return "fast"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_06", "go", "go-chi/chi", "RouteScope", [("p", "str")], "str",
        "buggy", "swapped_rule_order",
        """
package impl

import "strings"

func RouteScope(p string) string {
    if strings.HasPrefix(p, "/api/admin") {
        return "admin"
    }
    if strings.HasPrefix(p, "/api") {
        return "api"
    }
    return "public"
}
""",
        """
package impl

import "strings"

func RouteScope(p string) string {
    if strings.HasPrefix(p, "/api") {
        return "api"
    }
    if strings.HasPrefix(p, "/api/admin") {
        return "admin"
    }
    return "public"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_07", "go", "rs/zerolog", "ClassifyMsg", [("s", "str")], "str",
        "buggy", "swapped_rule_order",
        """
package impl

import "strings"

func ClassifyMsg(s string) string {
    if strings.Contains(s, "err_timeout") {
        return "timeout"
    }
    if strings.Contains(s, "err") {
        return "error"
    }
    return "ok"
}
""",
        """
package impl

import "strings"

func ClassifyMsg(s string) string {
    if strings.Contains(s, "err") {
        return "error"
    }
    if strings.Contains(s, "err_timeout") {
        return "timeout"
    }
    return "ok"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_08", "go", "spf13/cast", "RateTier", [("n", "int")], "str",
        "buggy", "swapped_rule_order",
        """
package impl

func RateTier(n int) string {
    if n <= 0 {
        return "none"
    }
    if n <= 50 {
        return "low"
    }
    return "high"
}
""",
        """
package impl

func RateTier(n int) string {
    if n <= 50 {
        return "low"
    }
    if n <= 0 {
        return "none"
    }
    return "high"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_09", "go", "spf13/viper", "ResolveCaster", [("valueType", "str")], "str",
        "buggy", "wrong_default",
        """
package impl

func ResolveCaster(valueType string) string {
    if valueType == "bool" {
        return "ValueString"
    }
    if valueType == "intSlice" {
        return "ToIntSlice"
    }
    return "ValueString"
}
""",
        """
package impl

func ResolveCaster(valueType string) string {
    if valueType == "bool" {
        return "ValueString"
    }
    if valueType == "intSlice" {
        return "ToIntSlice"
    }
    return ""
}
""",
    ))

    pairs.append(_pair(
        "go_bug_10", "go", "pelletier/go-toml", "SelectIntParser", [("prefix", "str")], "str",
        "buggy", "wrong_default",
        """
package impl

func SelectIntParser(prefix string) string {
    if prefix == "x" {
        return "parseIntHex"
    }
    if prefix == "b" {
        return "parseIntBin"
    }
    return "parseIntDec"
}
""",
        """
package impl

func SelectIntParser(prefix string) string {
    if prefix == "x" {
        return "parseIntHex"
    }
    if prefix == "b" {
        return "parseIntBin"
    }
    return "parseIntHex"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_11", "go", "gin-gonic/gin", "MustPort", [("port", "int")], "int",
        "buggy", "missing_exception",
        """
package impl

func MustPort(port int) int {
    if port <= 0 || port > 65535 {
        panic("invalid port")
    }
    return port
}
""",
        """
package impl

func MustPort(port int) int {
    if port <= 0 || port > 65535 {
        return 80
    }
    return port
}
""",
    ))

    pairs.append(_pair(
        "go_bug_12", "go", "spf13/viper", "MustKey", [("key", "str")], "str",
        "buggy", "missing_exception",
        """
package impl

func MustKey(key string) string {
    if key == "" {
        panic("empty key")
    }
    return key
}
""",
        """
package impl

func MustKey(key string) string {
    return key
}
""",
    ))

    pairs.append(_pair(
        "go_bug_13", "go", "component-labs/go-wire", "Decide", [("state", "str")], "str",
        "buggy", "dropped_branch",
        """
package impl

func Decide(state string) string {
    if state == "closed" {
        return "block"
    }
    if state == "held" {
        return "block"
    }
    if state == "draft" {
        return "block"
    }
    return "allow"
}
""",
        """
package impl

func Decide(state string) string {
    if state == "closed" {
        return "block"
    }
    return "allow"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_14", "go", "alecthomas/chroma", "AnsiColorHex", [("name", "str")], "str",
        "buggy", "dropped_branch",
        """
package impl

func AnsiColorHex(name string) string {
    if name == "#ansiblack" {
        return "000000"
    }
    if name == "#ansidarkred" {
        return "7f0000"
    }
    if name == "#ansidarkgreen" {
        return "007f00"
    }
    return "unmatched"
}
""",
        """
package impl

func AnsiColorHex(name string) string {
    if name == "#ansiblack" {
        return "000000"
    }
    if name == "#ansidarkgreen" {
        return "007f00"
    }
    return "unmatched"
}
""",
    ))

    pairs.append(_pair(
        "go_bug_15", "go", "gofiber/fiber", "ClampLimit", [("limit", "int")], "int",
        "buggy", "off_by_one",
        """
package impl

func ClampLimit(limit int) int {
    if limit < 0 {
        return 0
    }
    if limit > 100 {
        return 100
    }
    return limit
}
""",
        """
package impl

func ClampLimit(limit int) int {
    if limit < 0 {
        return 0
    }
    if limit > 99 {
        return 99
    }
    return limit
}
""",
    ))

    pairs.append(_pair(
        "go_bug_16", "go", "gofiber/fiber", "CheckPositiveLimit", [("limit", "int")], "int",
        "buggy", "missing_exception",
        """
package impl

func CheckPositiveLimit(limit int) int {
    if limit < 0 {
        panic("negative limit")
    }
    if limit == 0 {
        return 1
    }
    return limit
}
""",
        """
package impl

func CheckPositiveLimit(limit int) int {
    if limit == 0 {
        return 1
    }
    return limit
}
""",
    ))

    return pairs


def load_polyglot_validation_pairs() -> list[dict[str, Any]]:
    """Return all 128 curated validation pairs (32 each for Python, JS/TS, Java, Go)."""
    return _python_pairs() + _jsts_pairs() + _java_pairs() + _go_pairs()
