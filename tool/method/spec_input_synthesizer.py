"""Input synthesizers for differential checking (B3) and spec-guided checking (A2/RefactorSeal).

Separates blind/coverage-guided differential fuzzing (``naive_diff_inputs`` and
``coverage_guided_diff_inputs`` for B3, strictly isolated from source AST/spec)
from specification-guided boundary, Z3, rule-order conflict, and LLM-assisted
uncovered-rule synthesis (``synthesize_spec_guided_inputs`` for A2 and Ours).
"""

from __future__ import annotations

import ast
import copy
import json
import math
import random
import re
import threading
import time
from typing import Any, Callable

from hypothesis import Phase, Verbosity, given, seed as hypothesis_seed, settings, strategies as st
import z3

_Z3_LOCK = threading.Lock()

try:
    from tool.method.spec_normalizer import (
        extract_callable_signature,
        locate_entry_node,
        simplify_guard_expr,
    )
except ModuleNotFoundError:
    from spec_normalizer import (
        extract_callable_signature,
        locate_entry_node,
        simplify_guard_expr,
    )


def _normalize_for_key(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return f"__float__:{value!r}"
        return value
    if isinstance(value, list):
        return [_normalize_for_key(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_normalize_for_key(v) for v in value]}
    if isinstance(value, set):
        normed = [_normalize_for_key(v) for v in value]
        return {"__set__": sorted(normed, key=lambda x: repr(x))}
    if isinstance(value, dict):
        return {
            (k if isinstance(k, str) else f"__key__:{k!r}"): _normalize_for_key(v)
            for k, v in sorted(value.items(), key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
        }
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    return f"__repr__:{repr(value)}"


def canonical_key(value: Any) -> str:
    """Return a deterministic canonical JSON key with normalized repr fallback."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError):
        normalized = _normalize_for_key(value)
        try:
            return json.dumps(
                normalized,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError, OverflowError):
            return f"repr:{repr(normalized)}"


def assert_disjoint(
    check_inputs: list[Any] | tuple[Any, ...],
    eval_inputs: list[Any] | tuple[Any, ...],
    label: str = "",
) -> None:
    """Raise ``AssertionError`` if ``check_inputs`` and ``eval_inputs`` share any canonical input."""
    eval_keys = {canonical_key(item) for item in eval_inputs}
    overlaps = [canonical_key(item) for item in check_inputs if canonical_key(item) in eval_keys]
    if overlaps:
        ctx = f" ({label})" if label else ""
        raise AssertionError(
            f"Disjointness violation{ctx}: {len(overlaps)} overlapping input(s), e.g. {overlaps[0]}"
        )


_BUILTIN_CRASH_HINTS: tuple[str, ...] = (
    "not supported between instances of",
    "argument must be",
    "argument 2 must be",
    "cannot be interpreted as an integer",
    "object is not",
    "could not convert string to float",
    "unsupported operand type",
    "can only concatenate",
    "must be str, not",
    "must be real number",
    "has no attribute",
    "missing 1 required",
    "takes no keyword",
)


def extract_explicit_raise_info(source_text: str, entry_name: str = "") -> tuple[set[int], set[str]]:
    """Collect explicit AST ``raise`` line numbers and exception type names from ``source_text``."""
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return set(), set()

    raise_lines: set[int] = set()
    exc_types: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Raise):
            continue
        if isinstance(node.lineno, int):
            raise_lines.add(node.lineno)
        end_ln = getattr(node, "end_lineno", None)
        if isinstance(end_ln, int) and isinstance(node.lineno, int):
            raise_lines.update(range(node.lineno, end_ln + 1))
        exc = node.exc
        if isinstance(exc, ast.Call):
            exc = exc.func
        if isinstance(exc, ast.Name):
            exc_types.add(exc.id)
        elif isinstance(exc, ast.Attribute):
            exc_types.add(exc.attr)
    return raise_lines, exc_types


def is_unintended_builtin_crash(
    row: dict[str, Any],
    explicit_raise_lines: set[int],
    explicit_exc_types: set[str],
) -> bool:
    """Return True for unintended CPython builtin type-confusion crashes outside explicit raises."""
    if not isinstance(row, dict):
        return False
    out = row.get("outcome")
    if not isinstance(out, dict) or "exception" not in out:
        return False
    ret_line = row.get("returnLine")
    if isinstance(ret_line, int) and ret_line in explicit_raise_lines:
        return False
    exc_name = str(out.get("exception") or "")
    msg = str(out.get("message") or "").lower()
    if exc_name in ("TypeError", "AttributeError") and exc_name not in explicit_exc_types:
        return True
    if any(hint in msg for hint in _BUILTIN_CRASH_HINTS):
        return True
    return False


def deterministic_probe(
    probe_fn: Callable[[Any], Any] | None,
    cand: Any,
) -> dict[str, Any]:
    """Execute ``cand`` twice via ``probe_fn`` and reject non-deterministic outcomes."""
    fb1 = _run_probe_detailed(probe_fn, cand)
    if probe_fn is None or not fb1.get("ok"):
        return fb1
    fb2 = _run_probe_detailed(probe_fn, cand, use_cache=False)
    if not fb2.get("ok"):
        return {**fb1, "ok": False, "non_deterministic": True}
    if fb1.get("outcome_key") is not None and fb2.get("outcome_key") != fb1.get("outcome_key"):
        return {**fb1, "ok": False, "non_deterministic": True}
    row1 = fb1.get("row")
    row2 = fb2.get("row")
    if isinstance(row1, dict) and isinstance(row2, dict) and "outcome" in row1 and row1.get("outcome") != row2.get("outcome"):
        return {**fb1, "ok": False, "non_deterministic": True}
    return fb1


# ---------------------------------------------------------------------------
# B3: Blind & Coverage-Guided Differential Fuzzers (NO source_text / AST / spec)
# ---------------------------------------------------------------------------


_ENVELOPE_WRAPPER_PREFIXES: frozenset[tuple[Any, ...]] = frozenset(
    {
        (),
        ("args",),
        ("kwargs",),
        ("construct",),
        ("construct", "args"),
        ("construct", "kwargs"),
        ("context",),
    }
)


def _mutate_scalar(value: Any) -> list[Any]:
    """Generate generic type-preserving mutations for a single scalar leaf."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return [0, 1, -1, value + 1, value - 1, -value]
    if isinstance(value, float):
        return [0.0, 1.0, -1.0, value + 1.0, value - 1.0, -value]
    if isinstance(value, str):
        out = ["", " ", value + " ", " " + value, value.upper(), value.lower()]
        if value:
            out.extend([value[:-1], value + "a"])
        return out
    return []


def _replace_at_path(root: Any, path: tuple[Any, ...], new_val: Any) -> Any:
    if not path:
        return copy.deepcopy(new_val)
    cloned = copy.deepcopy(root)
    cur = cloned
    for step in path[:-1]:
        cur = cur[step]
    last = path[-1]
    if isinstance(cur, tuple):
        return None
    cur[last] = copy.deepcopy(new_val)
    return cloned


def _collect_leaf_paths(
    node: Any,
    prefix: tuple[Any, ...] = (),
    *,
    include_none: bool = False,
    include_empty_dicts: bool = False,
) -> list[tuple[tuple[Any, ...], Any]]:
    """Collect mutable leaf paths across scalars, nested containers, and call envelopes."""
    if node is None:
        return [(prefix, None)] if include_none else []
    if isinstance(node, bool) or isinstance(node, (int, float, str)):
        return [(prefix, node)]
    if isinstance(node, list):
        if not node:
            if prefix in _ENVELOPE_WRAPPER_PREFIXES and prefix != ():
                return []
            return [(prefix, node)]
        paths: list[tuple[tuple[Any, ...], Any]] = []
        for idx, elem in enumerate(node):
            paths.extend(
                _collect_leaf_paths(
                    elem,
                    prefix + (idx,),
                    include_none=include_none,
                    include_empty_dicts=include_empty_dicts,
                )
            )
        return paths
    if isinstance(node, dict):
        if not node:
            if include_empty_dicts and prefix not in _ENVELOPE_WRAPPER_PREFIXES:
                return [(prefix, node)]
            return []
        paths = []
        for key, val in node.items():
            # Preserve call-spec wrapper keys ("args", "kwargs", "construct", "context") as structure
            paths.extend(
                _collect_leaf_paths(
                    val,
                    prefix + (key,),
                    include_none=include_none,
                    include_empty_dicts=include_empty_dicts,
                )
            )
        return paths
    return []


def _collect_non_envelope_dicts(
    node: Any,
    prefix: tuple[Any, ...] = (),
) -> list[tuple[tuple[Any, ...], dict[Any, Any]]]:
    """Collect non-envelope dict objects (e.g. header/mapping arguments inside args/kwargs/context)."""
    found: list[tuple[tuple[Any, ...], dict[Any, Any]]] = []
    if isinstance(node, dict):
        if prefix not in _ENVELOPE_WRAPPER_PREFIXES:
            found.append((prefix, node))
        for key, val in node.items():
            found.extend(_collect_non_envelope_dicts(val, prefix + (key,)))
    elif isinstance(node, list):
        for idx, elem in enumerate(node):
            found.extend(_collect_non_envelope_dicts(elem, prefix + (idx,)))
    return found


def _collect_non_envelope_lists(
    node: Any,
    prefix: tuple[Any, ...] = (),
) -> list[tuple[tuple[Any, ...], list[Any]]]:
    """Collect non-envelope non-empty list objects across args, kwargs, construct, and context."""
    found: list[tuple[tuple[Any, ...], list[Any]]] = []
    if isinstance(node, list):
        if node and prefix not in _ENVELOPE_WRAPPER_PREFIXES:
            found.append((prefix, node))
        for idx, elem in enumerate(node):
            found.extend(_collect_non_envelope_lists(elem, prefix + (idx,)))
    elif isinstance(node, dict):
        for key, val in node.items():
            found.extend(_collect_non_envelope_lists(val, prefix + (key,)))
    return found


def naive_diff_inputs(
    seed_inputs: list[Any],
    exclude_inputs: list[Any] = (),
    max_count: int = 24,
) -> list[Any]:
    """Generate blind type-preserving leaf perturbations strictly for B3.

    Does NOT inspect ``source_text``, AST constants, or specification rules.
    """
    if max_count <= 0:
        return []

    forbidden = {canonical_key(x) for x in seed_inputs} | {canonical_key(x) for x in exclude_inputs}
    accepted: list[Any] = []
    seen = set(forbidden)

    def _try_add(candidate: Any) -> bool:
        key = canonical_key(candidate)
        if key in seen:
            return False
        seen.add(key)
        accepted.append(candidate)
        return len(accepted) >= max_count

    # Pass 1: single-leaf deterministic generic mutations
    for seed in seed_inputs:
        for path, leaf_val in _collect_leaf_paths(seed):
            mutations = _mutate_scalar(leaf_val)
            if isinstance(leaf_val, list) and not leaf_val:
                mutations = [[0], [""]]
            for mut in mutations:
                cand = _replace_at_path(seed, path, mut)
                if cand is not None and _try_add(cand):
                    return accepted

    # Pass 2: generic multi-leaf perturbations with fixed RNG
    rng = random.Random(42)
    for _ in range(max_count * 4):
        if len(accepted) >= max_count or not seed_inputs:
            break
        base = copy.deepcopy(rng.choice(seed_inputs))
        paths = _collect_leaf_paths(base)
        if not paths:
            continue
        k = min(len(paths), rng.randint(1, min(3, len(paths))))
        for path, leaf_val in rng.sample(paths, k=k):
            muts = _mutate_scalar(leaf_val)
            if muts:
                cand = _replace_at_path(base, path, rng.choice(muts))
                if cand is not None:
                    base = cand
        _try_add(base)

    return accepted


def _has_unhashable_arg(candidate: Any) -> bool:
    if isinstance(candidate, dict):
        vals = list(candidate.get("args") or ()) + list((candidate.get("kwargs") or {}).values())
        return any(isinstance(v, (list, dict, set)) for v in vals)
    if isinstance(candidate, (list, tuple)):
        return any(isinstance(v, (list, dict, set)) for v in candidate)
    return isinstance(candidate, (list, dict, set))


def _run_probe_detailed(
    probe_fn: Callable[[Any], Any] | None,
    candidate: Any,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Execute ``probe_fn`` and extract coverage, outcome signature, exception info, and latency."""
    if probe_fn is None:
        return {
            "ok": True,
            "covered_lines": set(),
            "return_line": None,
            "exception": None,
            "exc_sig": None,
            "outcome_key": None,
            "is_exc": False,
            "elapsed": 0.0,
            "is_temp_path": False,
        }
    has_unhash = _has_unhashable_arg(candidate)
    t0 = time.perf_counter()
    try:
        if not use_cache:
            try:
                res = probe_fn(candidate, use_cache=False)
            except TypeError:
                res = probe_fn(candidate)
        else:
            res = probe_fn(candidate)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        ename = type(exc).__name__
        emsg = str(exc)[:24]
        return {
            "ok": False,
            "covered_lines": set(),
            "return_line": None,
            "exception": ename,
            "exc_sig": (ename, emsg, has_unhash),
            "outcome_key": None,
            "is_exc": True,
            "elapsed": elapsed,
            "is_temp_path": False,
        }
    elapsed = time.perf_counter() - t0

    if isinstance(res, dict):
        ok = bool(res.get("ok", True)) and not bool(res.get("error") and res.get("ok") is not True)
        row = res.get("row") if isinstance(res.get("row"), dict) else {}
        raw_lines = (
            res.get("covered_lines")
            or res.get("lines")
            or res.get("executed_lines")
            or row.get("ruleLines")
            or ()
        )
        lines = {int(x) for x in raw_lines if isinstance(x, int)}
        ret_line = res.get("returnLine") or res.get("return_line") or row.get("returnLine")
        if not isinstance(ret_line, int):
            ret_line = None
        exc_name: str | None = None
        exc_sig: tuple[str, str, bool] | None = None
        outcome = row.get("outcome") if isinstance(row.get("outcome"), dict) else res.get("outcome")
        if isinstance(outcome, dict) and outcome.get("exception"):
            exc_name = str(outcome["exception"])
            exc_sig = (exc_name, str(outcome.get("message") or "")[:24], has_unhash)
        elif isinstance(res.get("error"), str) and res["error"]:
            exc_name = res["error"].split(":", 1)[0].strip()
            exc_sig = (exc_name, res["error"][:24], has_unhash)
        outcome_key = canonical_key(outcome) if outcome is not None else None
        low_ok = (outcome_key or "").lower()
        is_temp_path = any(tok in low_ok for tok in ("candidate-", "refactorseal-", "preflight-"))
        return {
            "ok": ok,
            "covered_lines": lines,
            "return_line": ret_line,
            "exception": exc_name,
            "exc_sig": exc_sig,
            "outcome_key": outcome_key,
            "is_exc": bool(exc_name),
            "elapsed": elapsed,
            "is_temp_path": is_temp_path,
            "row": row,
        }
    if isinstance(res, (set, list, tuple)):
        lines = {int(x) for x in res if isinstance(x, int)}
        return {"ok": True, "covered_lines": lines, "return_line": None, "exception": None, "exc_sig": None, "outcome_key": None, "is_exc": False, "elapsed": elapsed, "is_temp_path": False}
    if isinstance(res, bool):
        return {"ok": res, "covered_lines": set(), "return_line": None, "exception": None, "exc_sig": None, "outcome_key": None, "is_exc": False, "elapsed": elapsed, "is_temp_path": False}
    return {"ok": True, "covered_lines": set(), "return_line": None, "exception": None, "exc_sig": None, "outcome_key": None, "is_exc": False, "elapsed": elapsed, "is_temp_path": False}


def _strategy_for_value(value: Any, depth: int = 0) -> st.SearchStrategy[Any]:
    """Infer a type-preserving Hypothesis strategy strictly from an example value."""
    printable = st.characters(min_codepoint=32, max_codepoint=126)
    str_strat = st.one_of(
        st.sampled_from(["", " ", "  ", "\n", "\r\n", "\t", "a", "0", "true", "false", "\\", '"', "'"]),
        st.text(alphabet=printable, max_size=24),
    )
    if value is None:
        return st.one_of(
            st.none(),
            st.integers(min_value=-10, max_value=10),
            st.booleans(),
            st.text(alphabet=printable, max_size=12),
            st.just([]),
            st.just({}),
        )
    if isinstance(value, bool):
        return st.booleans()
    if isinstance(value, int):
        return st.one_of(
            st.sampled_from([0, 1, -1, 2, -2, 10, -10, 100, value - 1, value, value + 1]),
            st.integers(min_value=-10000, max_value=10000),
        )
    if isinstance(value, float):
        return st.one_of(
            st.sampled_from([0.0, 1.0, -1.0, 0.5, -0.5, value - 1.0, value, value + 1.0]),
            st.floats(min_value=-10000.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
        )
    if isinstance(value, str):
        seed_variants = [value, value.strip(), value.swapcase(), value.upper(), value.lower()]
        if value:
            seed_variants.extend([f" {value}", f"{value} ", f"{value}\n", f"{value}\t"])
        return st.one_of(st.sampled_from(list(dict.fromkeys(seed_variants))), str_strat)
    if depth >= 3:
        return st.just(copy.deepcopy(value))
    if isinstance(value, list):
        if not value:
            return st.one_of(
                st.just([]),
                st.lists(st.integers(-10, 10), max_size=4),
                st.lists(st.text(alphabet=printable, max_size=10), max_size=4),
            )
        elem_strat = st.one_of(*[_strategy_for_value(v, depth + 1) for v in value[:3]])
        return st.lists(elem_strat, min_size=0, max_size=max(4, len(value) + 2))
    if isinstance(value, dict):
        if not value:
            return st.one_of(
                st.just({}),
                st.dictionaries(st.text(alphabet=printable, min_size=1, max_size=8), st.integers(-5, 5), max_size=3),
            )
        fixed = {k: _strategy_for_value(v, depth + 1) for k, v in list(value.items())[:8]}
        val_strat = st.one_of(*[_strategy_for_value(v, depth + 1) for v in list(value.values())[:3]])
        return st.one_of(
            st.fixed_dictionaries(fixed),
            st.dictionaries(st.text(alphabet=printable, min_size=1, max_size=12), val_strat, min_size=0, max_size=4),
        )
    return st.just(copy.deepcopy(value))


def _strategy_for_envelope_seed(seed: Any) -> st.SearchStrategy[Any]:
    """Build a Hypothesis strategy preserving outer ``construct``/``kwargs``/``context``/``args``."""
    if isinstance(seed, dict) and any(k in seed for k in ("args", "kwargs", "construct", "context")):
        fields: dict[str, st.SearchStrategy[Any]] = {}
        for key, val in seed.items():
            if key == "args" and isinstance(val, list):
                if not val:
                    fields[key] = st.just([])
                else:
                    fields[key] = st.tuples(*[_strategy_for_value(v) for v in val]).map(list)
            elif key in ("kwargs", "context") and isinstance(val, dict):
                fields[key] = st.fixed_dictionaries({k: _strategy_for_value(v) for k, v in val.items()})
            elif key == "construct" and isinstance(val, dict):
                fields[key] = _strategy_for_envelope_seed(val)
            else:
                fields[key] = _strategy_for_value(val)
        return st.fixed_dictionaries(fields)
    if isinstance(seed, list):
        return st.tuples(*[_strategy_for_value(v) for v in seed]).map(list)
    if isinstance(seed, tuple):
        return st.tuples(*[_strategy_for_value(v) for v in seed])
    return _strategy_for_value(seed)


def _hypothesis_candidates_from_seeds(
    seed_inputs: list[Any],
    max_examples: int,
    rng_seed: int,
) -> list[Any]:
    """Draw deterministic type-valid candidates from Hypothesis strategies seeded by ``seed_inputs``."""
    if not seed_inputs or max_examples <= 0:
        return []
    strats = [_strategy_for_envelope_seed(s) for s in seed_inputs[:8]]
    combined = st.one_of(*strats) if len(strats) > 1 else strats[0]
    collected: list[Any] = []

    @settings(
        max_examples=max_examples,
        database=None,
        phases=[Phase.generate],
        verbosity=Verbosity.quiet,
        deadline=None,
    )
    @hypothesis_seed(rng_seed)
    @given(combined)
    def _draw(item: Any) -> None:
        collected.append(item)

    _draw()
    return collected


def _blind_leaf_mutations(leaf_val: Any) -> list[Any]:
    """Blind type-preserving and container-edge mutations (no AST/spec knowledge)."""
    if leaf_val is None:
        return [0, 1, -1, "", "a", False, True, [], {}]
    if isinstance(leaf_val, bool):
        return [not leaf_val]
    if isinstance(leaf_val, int):
        return [0, 1, -1, 2, -2, 10, -10, leaf_val + 1, leaf_val - 1, -leaf_val]
    if isinstance(leaf_val, float):
        return [0.0, 1.0, -1.0, 0.5, -0.5, leaf_val + 1.0, leaf_val - 1.0, -leaf_val]
    if isinstance(leaf_val, str):
        muts = [
            "",
            " ",
            "\n",
            "\r\n",
            "\t",
            leaf_val.swapcase(),
            leaf_val.upper(),
            leaf_val.lower(),
            f" {leaf_val}",
            f"{leaf_val} ",
            f"{leaf_val}\n",
            f"{leaf_val}\t",
        ]
        if leaf_val:
            muts.extend([leaf_val[:-1], leaf_val[1:], leaf_val + "a", f"'{leaf_val}'", f'"{leaf_val}"'])
        return list(dict.fromkeys(muts))
    if isinstance(leaf_val, list):
        return [[0], [""], [None]]
    if isinstance(leaf_val, dict):
        return [{"a": 1}, {"": ""}]
    return []


def coverage_guided_diff_inputs(
    seed_inputs: list[Any],
    probe_fn: Callable[[Any], Any] | None,
    exclude_inputs: list[Any] = (),
    max_keep: int = 28,
    rng_seed: int = 2027,
) -> dict[str, Any]:
    """Coverage-guided differential fuzzer for fair strong baseline ``B3``.

    Strictly isolated from ``source_text``, AST, Z3, and specification rules:
    only observes ``seed_inputs`` and execution feedback (``ok``, ``covered_lines``,
    ``returnLine``, ``outcome``) from ``probe_fn``.
    """
    if max_keep <= 0 or not seed_inputs:
        assert_disjoint([], exclude_inputs, label="coverage_guided_diff_inputs:exclude")
        assert_disjoint([], seed_inputs, label="coverage_guided_diff_inputs:seed")
        return {
            "check_inputs": [],
            "stats": {
                "generated": 0,
                "probed": 0,
                "valid": 0,
                "novel_signatures": 0,
                "covered_lines_count": 0,
            },
        }

    max_probes = 128
    forbidden_keys = {canonical_key(x) for x in seed_inputs} | {canonical_key(x) for x in exclude_inputs}
    seen_keys = set(forbidden_keys)

    seen_sigs: set[tuple[Any, ...]] = set()
    all_covered_lines: set[int] = set()
    corpus: list[Any] = list(seed_inputs)
    novel_corpus: list[Any] = []

    for seed in seed_inputs:
        fb = _run_probe_detailed(probe_fn, seed)
        if fb["ok"]:
            sig = (tuple(sorted(fb["covered_lines"])), fb["return_line"], fb["exception"])
            seen_sigs.add(sig)
            all_covered_lines |= fb["covered_lines"]

    valid_records: list[dict[str, Any]] = []
    probed_count = 0
    generated_count = 0

    def _evaluate_candidate(cand: Any) -> bool:
        nonlocal probed_count, generated_count
        if probed_count >= max_probes:
            return False
        key = canonical_key(cand)
        if key in seen_keys:
            return True
        seen_keys.add(key)
        generated_count += 1
        fb = _run_probe_detailed(probe_fn, cand)
        probed_count += 1
        if not fb["ok"]:
            return probed_count < max_probes
        lines: set[int] = fb["covered_lines"]
        sig = (tuple(sorted(lines)), fb["return_line"], fb["exception"])
        is_novel_sig = sig not in seen_sigs
        new_lines_gain = len(lines - all_covered_lines)
        if is_novel_sig or new_lines_gain > 0:
            seen_sigs.add(sig)
            all_covered_lines.update(lines)
            corpus.append(cand)
            novel_corpus.append(cand)
        valid_records.append(
            {
                "input": cand,
                "covered_lines": lines,
                "sig": sig,
                "key": key,
                "novel_sig": is_novel_sig,
            }
        )
        return probed_count < max_probes

    # Phase 1: Blind single-leaf mutations over seeds (preserving outer envelopes)
    for seed in seed_inputs:
        if probed_count >= max_probes:
            break
        for path, leaf_val in _collect_leaf_paths(seed, include_none=True, include_empty_dicts=True):
            for mut in _blind_leaf_mutations(leaf_val):
                cand = _replace_at_path(seed, path, mut)
                if cand is not None and not _evaluate_candidate(cand):
                    break
            if probed_count >= max_probes:
                break

    # Phase 2: Hypothesis property-based inputs preserving seed envelopes
    hyp_budget = min(48, max(24, max_probes - probed_count))
    for cand in _hypothesis_candidates_from_seeds(seed_inputs, max_examples=hyp_budget, rng_seed=rng_seed):
        if not _evaluate_candidate(cand):
            break

    # Phase 3: Coverage-guided evolutionary mutation loop on novel-coverage parents
    rng = random.Random(rng_seed)
    stall_iters = 0
    while probed_count < max_probes and stall_iters < 64:
        parent_pool = novel_corpus if (novel_corpus and rng.random() < 0.7) else corpus
        base = copy.deepcopy(rng.choice(parent_pool))
        paths = _collect_leaf_paths(base, include_none=True, include_empty_dicts=True)
        if not paths:
            stall_iters += 1
            continue
        k = rng.randint(1, min(3, len(paths)))
        mutated = False
        for path, leaf_val in rng.sample(paths, k=k):
            muts = _blind_leaf_mutations(leaf_val)
            if muts:
                cand = _replace_at_path(base, path, rng.choice(muts))
                if cand is not None:
                    base = cand
                    mutated = True
        if not mutated:
            stall_iters += 1
            continue
        prev_probed = probed_count
        keep_going = _evaluate_candidate(base)
        stall_iters = 0 if probed_count > prev_probed else stall_iters + 1
        if not keep_going:
            break

    # Prioritize novel coverage lines & novel execution signatures up to max_keep
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    selected_lines: set[int] = set()
    selected_sigs: set[tuple[Any, ...]] = set()
    remaining = list(valid_records)

    while len(selected) < max_keep and remaining:
        best_idx = -1
        best_score = (0, 0, 0)
        for idx, rec in enumerate(remaining):
            line_gain = len(rec["covered_lines"] - selected_lines)
            sig_gain = 1 if rec["sig"] not in selected_sigs else 0
            novel_bonus = 1 if rec["novel_sig"] else 0
            score = (line_gain, sig_gain, novel_bonus)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0 or (best_score[0] == 0 and best_score[1] == 0):
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        selected_keys.add(chosen["key"])
        selected_lines.update(chosen["covered_lines"])
        selected_sigs.add(chosen["sig"])

    for rec in remaining:
        if len(selected) >= max_keep:
            break
        if rec["key"] not in selected_keys:
            selected.append(rec)
            selected_keys.add(rec["key"])
            selected_lines.update(rec["covered_lines"])
            selected_sigs.add(rec["sig"])

    check_inputs = [rec["input"] for rec in selected]
    assert_disjoint(check_inputs, exclude_inputs, label="coverage_guided_diff_inputs:exclude")
    assert_disjoint(check_inputs, seed_inputs, label="coverage_guided_diff_inputs:seed")

    return {
        "check_inputs": check_inputs,
        "stats": {
            "generated": generated_count,
            "probed": probed_count,
            "valid": len(valid_records),
            "novel_signatures": len(selected_sigs),
            "covered_lines_count": len(selected_lines),
        },
    }


def blind_random_diff_inputs(
    seed_inputs: list[Any],
    probe_fn: Callable[[Any], Any] | None,
    exclude_inputs: list[Any] = (),
    max_keep: int = 32,
    rng_seed: int = 2027,
    reject_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Fair black-box differential baseline combining seed perturbations and Hypothesis.

    Strictly isolated from ``source_text``, AST, Z3, and execution-trace coverage
    loops: probes candidate inputs for determinism and filters unintended builtin
    crashes when ``reject_fn`` is provided.
    """
    if max_keep <= 0 or not seed_inputs:
        assert_disjoint([], exclude_inputs, label="blind_random_diff_inputs:exclude")
        assert_disjoint([], seed_inputs, label="blind_random_diff_inputs:seed")
        return {"check_inputs": [], "stats": {"generated": 0, "probed": 0, "valid": 0}}

    forbidden_keys = {canonical_key(x) for x in seed_inputs} | {canonical_key(x) for x in exclude_inputs}
    seen_keys = set(forbidden_keys)

    candidates: list[Any] = []
    for cand in naive_diff_inputs(seed_inputs, exclude_inputs=exclude_inputs, max_count=max_keep * 2):
        key = canonical_key(cand)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(cand)
    for cand in _hypothesis_candidates_from_seeds(seed_inputs, max_examples=max_keep * 3, rng_seed=rng_seed):
        key = canonical_key(cand)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(cand)

    max_probes = min(len(candidates), max_keep * 3)
    kept: list[Any] = []
    probed = 0
    valid = 0
    for cand in candidates[:max_probes]:
        if len(kept) >= max_keep:
            break
        fb = deterministic_probe(probe_fn, cand)
        probed += 1
        if not fb["ok"] or fb.get("is_temp_path"):
            continue
        if reject_fn is not None and fb.get("row") and reject_fn(fb["row"]):
            continue
        valid += 1
        kept.append(cand)

    assert_disjoint(kept, exclude_inputs, label="blind_random_diff_inputs:exclude")
    assert_disjoint(kept, seed_inputs, label="blind_random_diff_inputs:seed")
    return {
        "check_inputs": kept,
        "stats": {
            "generated": len(candidates),
            "probed": probed,
            "valid": valid,
        },
    }


# ---------------------------------------------------------------------------
# A2 / Ours: Spec-guided + Z3 + Conflict + Model-Assisted Synthesizer
# ---------------------------------------------------------------------------


def _infer_input_shape(
    seed_inputs: list[Any],
    params: list[str],
    annotations: dict[str, str],
) -> tuple[str, bool]:
    """Infer primary envelope kind across ALL ``seed_inputs``."""
    if not seed_inputs:
        return ("arg_list", False)
    has_kwargs = any(isinstance(s, dict) and "kwargs" in s for s in seed_inputs)
    if any(isinstance(s, dict) and ("args" in s or "construct" in s or "kwargs" in s) for s in seed_inputs):
        return ("call_dict", has_kwargs)
    if any(isinstance(s, dict) and "context" in s for s in seed_inputs):
        return ("context_dict", False)
    if len(params) == 1:
        if any(not isinstance(s, (list, tuple)) for s in seed_inputs):
            return ("scalar", False)
        p0 = params[0]
        ann = annotations.get(p0, "")
        if "list" in ann.lower() or "sequence" in ann.lower():
            return ("scalar", False)
        if all(isinstance(s, (list, tuple)) and len(s) == 1 for s in seed_inputs):
            return ("arg_list", False)
        return ("scalar", False)
    return ("arg_list", False)


def _template_signature(seed: Any) -> tuple[Any, ...]:
    """Structural envelope key for deduplicating representative seed templates."""
    if isinstance(seed, dict):
        if "context" in seed and "args" not in seed and "construct" not in seed:
            ctx = seed.get("context") if isinstance(seed.get("context"), dict) else {}
            return ("context_dict", tuple(sorted(seed.keys())), tuple(sorted(ctx.keys())))
        if "args" in seed or "construct" in seed or "kwargs" in seed:
            args = seed.get("args") if isinstance(seed.get("args"), list) else []
            kwargs = seed.get("kwargs") if isinstance(seed.get("kwargs"), dict) else {}
            return (
                "call_dict",
                tuple(sorted(seed.keys())),
                canonical_key(seed.get("construct")) if "construct" in seed else None,
                canonical_key(kwargs) if "kwargs" in seed else None,
                len(args),
            )
        return ("dict", tuple(sorted(seed.keys())))
    if isinstance(seed, list):
        return ("list", len(seed))
    if isinstance(seed, tuple):
        return ("tuple", len(seed))
    return ("scalar", type(seed).__name__)


def _build_seed_templates(
    seed_inputs: list[Any],
    params: list[str],
    shape: str,
) -> list[Any]:
    """Scan ALL ``seed_inputs`` to collect distinct outer envelope templates.

    Preserves ``construct``, ``context``, ``kwargs``, and ``args`` layouts.
    If any seed carries ``kwargs``, includes both base templates (without
    ``kwargs``) and ``kwargs``-carrying templates.
    """
    if not seed_inputs:
        if shape == "call_dict":
            return [{"args": [_default_for_type("any") for _ in params]}]
        if shape == "scalar" and len(params) == 1:
            return [_default_for_type("any")]
        return [[_default_for_type("any") for _ in params]]

    templates: list[Any] = []
    seen_sigs: set[tuple[Any, ...]] = set()
    any_has_kwargs = False

    for seed in seed_inputs:
        if isinstance(seed, dict) and seed.get("kwargs"):
            any_has_kwargs = True
        sig = _template_signature(seed)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            templates.append(copy.deepcopy(seed))

    if any_has_kwargs:
        base_additions: list[Any] = []
        for tmpl in templates:
            if isinstance(tmpl, dict) and tmpl.get("kwargs"):
                base = copy.deepcopy(tmpl)
                base.pop("kwargs", None)
                if "args" not in base and "construct" not in base and "context" not in base:
                    base["args"] = []
                bsig = _template_signature(base)
                if bsig not in seen_sigs:
                    seen_sigs.add(bsig)
                    base_additions.append(base)
        templates.extend(base_additions)

    return templates[:10]


def _format_with_template(
    values: list[Any],
    template_seed: Any,
    params: list[str],
    param_types: dict[str, str],
    kwonly_params: set[str] | frozenset[str] = frozenset(),
    baseline_values: list[Any] | None = None,
) -> Any:
    """Populate positional/Z3/conflict ``values`` into ``template_seed``.

    Preserves ``template_seed``'s ``construct``, ``context``, and existing
    ``kwargs`` entries (e.g. ``name='headers'`` or ``validate=True``).
    When a call dict template uses purely keyword arguments (``args == []`` and
    non-empty ``kwargs``), updates populated keyword arguments from ``values``.
    """
    if isinstance(template_seed, dict):
        out = copy.deepcopy(template_seed)
        if "context" in out and isinstance(out["context"], dict) and "args" not in out:
            for idx, pname in enumerate(params):
                if idx < len(values) and pname in out["context"]:
                    out["context"][pname] = copy.deepcopy(values[idx])
            return out

        if "args" in out or "construct" in out or "kwargs" in out:
            orig_args = list(out.get("args", [])) if isinstance(out.get("args"), list) else []
            orig_kwargs = dict(out.get("kwargs", {})) if isinstance(out.get("kwargs"), dict) else {}

            if orig_args:
                new_args = [
                    copy.deepcopy(values[i]) if i < len(values) else copy.deepcopy(orig_args[i])
                    for i in range(len(orig_args))
                ]
                if len(values) > len(orig_args):
                    extra_kwargs: dict[str, Any] = {}
                    for i in range(len(orig_args), min(len(values), len(params))):
                        pname = params[i]
                        differs_from_base = (
                            baseline_values is not None
                            and i < len(baseline_values)
                            and canonical_key(values[i]) != canonical_key(baseline_values[i])
                        )
                        if pname in orig_kwargs:
                            if differs_from_base:
                                extra_kwargs[pname] = copy.deepcopy(values[i])
                            continue
                        if pname in kwonly_params or (orig_kwargs and differs_from_base):
                            extra_kwargs[pname] = copy.deepcopy(values[i])
                        elif not orig_kwargs and "construct" not in out and not extra_kwargs:
                            new_args.append(copy.deepcopy(values[i]))
                    if extra_kwargs:
                        out.setdefault("kwargs", {})
                        if isinstance(out["kwargs"], dict):
                            out["kwargs"].update(extra_kwargs)
                out["args"] = new_args
            elif "construct" in out or orig_kwargs:
                out["args"] = []
                if orig_kwargs and isinstance(out.get("kwargs"), dict):
                    for idx, pname in enumerate(params):
                        if idx >= len(values):
                            break
                        if pname in orig_kwargs:
                            out["kwargs"][pname] = copy.deepcopy(values[idx])
                        elif (
                            baseline_values is not None
                            and idx < len(baseline_values)
                            and canonical_key(values[idx]) != canonical_key(baseline_values[idx])
                        ):
                            out["kwargs"][pname] = copy.deepcopy(values[idx])
            else:
                out["args"] = [copy.deepcopy(v) for v in values]

            if "kwargs" in out and isinstance(out["kwargs"], dict) and orig_args:
                # Preserve all existing kwargs entries when positional args are present
                for key, val in orig_kwargs.items():
                    out["kwargs"].setdefault(key, copy.deepcopy(val))
            return out

    if isinstance(template_seed, tuple):
        return tuple(copy.deepcopy(v) for v in values)
    if isinstance(template_seed, list):
        return [copy.deepcopy(v) for v in values]
    if len(values) == 1:
        return copy.deepcopy(values[0])
    return [copy.deepcopy(v) for v in values]


def _unpack_candidate(
    item: Any,
    params: list[str],
    shape: str,
    defaults: dict[str, Any] | None = None,
) -> list[Any] | None:
    """Unpack positional/keyword/context arguments from any input envelope."""
    defaults = defaults or {}
    if isinstance(item, dict):
        if "context" in item and isinstance(item["context"], dict) and "args" not in item:
            ctx = item["context"]
            if not params:
                return []
            if any(p in ctx for p in params):
                return [copy.deepcopy(ctx[p]) if p in ctx else copy.deepcopy(defaults.get(p)) for p in params]
            return None
        if "args" in item or "kwargs" in item or "construct" in item:
            args = list(item.get("args", [])) if isinstance(item.get("args"), list) else []
            kwargs = dict(item.get("kwargs", {})) if isinstance(item.get("kwargs"), dict) else {}
            out = list(args)
            for idx in range(len(out), len(params)):
                pname = params[idx]
                if pname in kwargs:
                    out.append(copy.deepcopy(kwargs[pname]))
                elif pname in defaults:
                    out.append(copy.deepcopy(defaults[pname]))
            return out
    if isinstance(item, (list, tuple)):
        if shape == "scalar" and len(params) == 1 and len(item) != 1:
            return [item]
        return list(item)
    if len(params) == 1:
        return [item]
    return None


def _env_from_formatted(
    formatted: Any,
    params: list[str],
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a parameter evaluation environment from a formatted input envelope."""
    defaults = defaults or {}
    env: dict[str, Any] = {p: copy.deepcopy(defaults[p]) for p in params if p in defaults}
    if isinstance(formatted, dict):
        if "context" in formatted and isinstance(formatted["context"], dict) and "args" not in formatted:
            for k, v in formatted["context"].items():
                env[k] = v
            return env
        if "args" in formatted or "kwargs" in formatted or "construct" in formatted:
            args = formatted.get("args", [])
            if isinstance(args, (list, tuple)):
                for pname, val in zip(params, args):
                    env[pname] = val
            kwargs = formatted.get("kwargs", {})
            if isinstance(kwargs, dict):
                for k, v in kwargs.items():
                    env[k] = v
            return env
    if isinstance(formatted, (list, tuple)):
        for pname, val in zip(params, formatted):
            env[pname] = val
        return env
    if len(params) == 1:
        env[params[0]] = formatted
    return env


def _infer_param_types(
    params: list[str],
    annotations: dict[str, str],
    seed_inputs: list[Any],
    shape: str,
    fn_node: ast.AST,
    spec_rules: list[dict[str, Any]],
) -> dict[str, str]:
    types: dict[str, str] = {p: "any" for p in params}

    for p, ann in annotations.items():
        low = ann.lower()
        if "bool" in low:
            types[p] = "bool"
        elif "float" in low:
            types[p] = "float"
        elif "int" in low:
            types[p] = "int"
        elif "str" in low:
            types[p] = "str"
        elif "list" in low:
            types[p] = "list"
        elif "dict" in low:
            types[p] = "dict"

    for seed in seed_inputs:
        unpacked = _unpack_candidate(seed, params, shape)
        if not unpacked:
            continue
        for p, val in zip(params, unpacked):
            if types[p] != "any":
                continue
            if isinstance(val, bool):
                types[p] = "bool"
            elif isinstance(val, int):
                types[p] = "int"
            elif isinstance(val, float):
                types[p] = "float"
            elif isinstance(val, str):
                types[p] = "str"
            elif isinstance(val, list):
                types[p] = "list"
            elif isinstance(val, dict):
                types[p] = "dict"

    # Refine from AST / guard comparisons & string method calls
    guard_nodes: list[ast.AST] = [fn_node]
    for rule in spec_rules:
        for g in rule.get("guards", []):
            try:
                guard_nodes.append(ast.parse(g, mode="eval").body)
            except SyntaxError:
                pass

    for root in guard_nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Compare):
                names_in_cmp = [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in types]
                consts = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant)]
                for p in names_in_cmp:
                    if any(isinstance(c, float) for c in consts):
                        types[p] = "float"
                    elif any(isinstance(c, int) and not isinstance(c, bool) for c in consts):
                        if types[p] in ("any", "bool"):
                            types[p] = "int"
                    elif any(isinstance(c, str) for c in consts) and types[p] == "any":
                        types[p] = "str"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in types:
                    p = node.func.value.id
                    if node.func.attr in ("startswith", "endswith", "strip", "lstrip", "rstrip", "lower", "upper", "split"):
                        if types[p] == "any":
                            types[p] = "str"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance":
                if len(node.args) == 2 and isinstance(node.args[0], ast.Name) and node.args[0].id in types:
                    p = node.args[0].id
                    if isinstance(node.args[1], ast.Name) and node.args[1].id in ("int", "float", "str", "bool", "list", "dict"):
                        if types[p] == "any":
                            types[p] = node.args[1].id

    return types


def _default_for_type(ptype: str) -> Any:
    return {
        "int": 0,
        "float": 0.0,
        "bool": False,
        "str": "",
        "list": [],
        "dict": {},
    }.get(ptype, 0)


def _build_baseline_args(
    params: list[str],
    defaults: dict[str, Any],
    param_types: dict[str, str],
    seed_inputs: list[Any],
    shape: str,
) -> list[Any]:
    for seed in seed_inputs:
        unpacked = _unpack_candidate(seed, params, shape, defaults=defaults)
        if unpacked and len(unpacked) >= len(params):
            return list(unpacked[: len(params)])
    baseline: list[Any] = []
    for p in params:
        if p in defaults:
            baseline.append(copy.deepcopy(defaults[p]))
        else:
            baseline.append(_default_for_type(param_types.get(p, "any")))
    return baseline


# ---------------------------------------------------------------------------
# Z3 translation and boundary witness synthesis
# ---------------------------------------------------------------------------


def _z3_var_for(
    name: str,
    param_types: dict[str, str],
    vars_env: dict[str, Any],
) -> Any:
    if name in vars_env:
        return vars_env[name]
    ptype = param_types.get(name, "int")
    if ptype == "float":
        var = z3.Real(name)
    elif ptype == "bool":
        var = z3.Bool(name)
    else:
        var = z3.Int(name)
    vars_env[name] = var
    return var


def _as_bool_z3(val: Any) -> Any:
    if z3.is_bool(val):
        return val
    if z3.is_arith(val):
        return val != 0
    return None


def _as_arith_z3(val: Any) -> Any:
    if z3.is_arith(val):
        return val
    if z3.is_bool(val):
        return z3.If(val, 1, 0)
    return None


def _ast_to_z3(
    node: ast.AST,
    params: set[str],
    param_types: dict[str, str],
    vars_env: dict[str, Any],
    len_vars: dict[str, Any],
) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return z3.BoolVal(node.value)
        if isinstance(node.value, int):
            return z3.IntVal(node.value)
        if isinstance(node.value, float):
            return z3.RealVal(str(node.value))
        return None

    if isinstance(node, ast.Name):
        if node.id == "True":
            return z3.BoolVal(True)
        if node.id == "False":
            return z3.BoolVal(False)
        if node.id in params:
            return _z3_var_for(node.id, param_types, vars_env)
        return None

    if isinstance(node, ast.UnaryOp):
        operand = _ast_to_z3(node.operand, params, param_types, vars_env, len_vars)
        if operand is None:
            return None
        if isinstance(node.op, ast.Not):
            b = _as_bool_z3(operand)
            return z3.Not(b) if b is not None else None
        if isinstance(node.op, ast.USub):
            a = _as_arith_z3(operand)
            return -a if a is not None else None
        if isinstance(node.op, ast.UAdd):
            return _as_arith_z3(operand)
        return None

    if isinstance(node, ast.BoolOp):
        items = []
        for val in node.values:
            sub = _ast_to_z3(val, params, param_types, vars_env, len_vars)
            b = _as_bool_z3(sub) if sub is not None else None
            if b is None:
                return None
            items.append(b)
        return z3.And(*items) if isinstance(node.op, ast.And) else z3.Or(*items)

    if isinstance(node, ast.BinOp):
        left = _as_arith_z3(_ast_to_z3(node.left, params, param_types, vars_env, len_vars))
        right = _as_arith_z3(_ast_to_z3(node.right, params, param_types, vars_env, len_vars))
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Mod) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value != 0:
            if z3.is_int(left) and z3.is_int(right):
                return left % right
        if isinstance(node.op, ast.FloorDiv) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value != 0:
            if z3.is_int(left) and z3.is_int(right):
                return left / right
        return None

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "len" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Name) and node.args[0].id in params:
                pname = node.args[0].id
                if pname not in len_vars:
                    len_vars[pname] = z3.Int(f"__len_{pname}")
                return len_vars[pname]
        return None

    if isinstance(node, ast.Compare):
        parts: list[Any] = []
        left_raw = _ast_to_z3(node.left, params, param_types, vars_env, len_vars)
        if left_raw is None:
            return None
        cur_left = left_raw
        for op, comp in zip(node.ops, node.comparators):
            right_raw = _ast_to_z3(comp, params, param_types, vars_env, len_vars)
            if right_raw is None:
                return None
            if isinstance(op, (ast.Eq, ast.NotEq)):
                if z3.is_bool(cur_left) and z3.is_bool(right_raw):
                    expr = (cur_left == right_raw) if isinstance(op, ast.Eq) else (cur_left != right_raw)
                else:
                    la, ra = _as_arith_z3(cur_left), _as_arith_z3(right_raw)
                    if la is None or ra is None:
                        return None
                    expr = (la == ra) if isinstance(op, ast.Eq) else (la != ra)
            else:
                la, ra = _as_arith_z3(cur_left), _as_arith_z3(right_raw)
                if la is None or ra is None:
                    return None
                if isinstance(op, ast.Lt):
                    expr = la < ra
                elif isinstance(op, ast.LtE):
                    expr = la <= ra
                elif isinstance(op, ast.Gt):
                    expr = la > ra
                elif isinstance(op, ast.GtE):
                    expr = la >= ra
                else:
                    return None
            parts.append(expr)
            cur_left = right_raw
        return parts[0] if len(parts) == 1 else z3.And(*parts)

    return None


def _guard_expr_to_z3(
    expr_str: str,
    params: set[str],
    param_types: dict[str, str],
    vars_env: dict[str, Any],
    len_vars: dict[str, Any],
) -> Any:
    try:
        parsed = ast.parse(expr_str, mode="eval").body
    except SyntaxError:
        return None
    z3_expr = _ast_to_z3(parsed, params, param_types, vars_env, len_vars)
    return _as_bool_z3(z3_expr) if z3_expr is not None else None


def _extract_model_args(
    model: z3.ModelRef,
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
    vars_env: dict[str, Any],
    len_vars: dict[str, Any],
) -> list[Any]:
    out = list(baseline)
    for idx, pname in enumerate(params):
        if pname in len_vars:
            lv = model.eval(len_vars[pname], model_completion=True)
            length = max(0, min(20, lv.as_long())) if z3.is_int_value(lv) else 0
            if param_types.get(pname) == "str":
                out[idx] = "a" * length
            else:
                out[idx] = [0] * length
            continue
        if pname not in vars_env:
            continue
        val = model.eval(vars_env[pname], model_completion=True)
        if z3.is_bool(vars_env[pname]):
            out[idx] = z3.is_true(val)
        elif z3.is_int_value(val):
            out[idx] = val.as_long()
        elif z3.is_rational_value(val):
            out[idx] = float(val.numerator_as_long()) / float(val.denominator_as_long())
    return out


def _z3_blocking_clause(
    model: z3.ModelRef,
    vars_env: dict[str, Any],
    len_vars: dict[str, Any],
) -> Any | None:
    diffs: list[Any] = []
    for var in list(vars_env.values()) + list(len_vars.values()):
        val = model.eval(var, model_completion=True)
        diffs.append(var != val)
    return z3.Or(*diffs) if diffs else None


def _solve_z3_constraints(
    constraints: list[Any],
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
    vars_env: dict[str, Any],
    len_vars: dict[str, Any],
    avoid_formatted_keys: set[str] | None = None,
    template_seed: Any = None,
    kwonly_params: set[str] | frozenset[str] = frozenset(),
    max_attempts: int = 4,
) -> list[Any] | None:
    solver = z3.Solver()
    solver.set("timeout", 250)
    for lv in len_vars.values():
        solver.add(lv >= 0)
    for c in constraints:
        if c is not None:
            solver.add(c)

    first_valid: list[Any] | None = None
    for _ in range(max_attempts):
        if solver.check() != z3.sat:
            break
        model = solver.model()
        args = _extract_model_args(model, params, baseline, param_types, vars_env, len_vars)
        if first_valid is None:
            first_valid = args
        if not avoid_formatted_keys:
            return args
        formatted = (
            _format_with_template(args, template_seed, params, param_types, kwonly_params=kwonly_params)
            if template_seed is not None
            else list(args)
        )
        key = canonical_key(formatted)
        if key not in avoid_formatted_keys:
            return args
        block = _z3_blocking_clause(model, vars_env, len_vars)
        if block is None:
            break
        solver.add(block)
    return first_valid


def _atomic_numeric_comparisons(expr_str: str) -> list[tuple[ast.AST, ast.AST]]:
    """Return ``(lhs_ast, rhs_ast)`` pairs from comparison nodes in ``expr_str``."""
    pairs: list[tuple[ast.AST, ast.AST]] = []
    try:
        tree = ast.parse(expr_str, mode="eval").body
    except SyntaxError:
        return pairs
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            cur_left = node.left
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                    pairs.append((cur_left, comp))
                cur_left = comp
    return pairs


def _z3_boundary_witnesses(
    rules: list[dict[str, Any]],
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
) -> list[list[Any]]:
    with _Z3_LOCK:
        return _z3_boundary_witnesses_unlocked(rules, params, baseline, param_types)


def _z3_boundary_witnesses_unlocked(
    rules: list[dict[str, Any]],
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
) -> list[list[Any]]:
    witnesses: list[list[Any]] = []
    param_set = set(params)

    for idx, rule in enumerate(rules):
        vars_env: dict[str, Any] = {}
        len_vars: dict[str, Any] = {}
        guards = list(rule.get("guards", []))

        z3_guards: list[Any] = []
        for g in guards:
            zg = _guard_expr_to_z3(g, param_set, param_types, vars_env, len_vars)
            if zg is not None:
                z3_guards.append(zg)

        # Ensure earlier rule guards are negated if not already present in path
        for prev in rules[:idx]:
            prev_own = prev.get("own_guards") or prev.get("guards") or []
            if not prev_own:
                continue
            already_negated = any(
                simplify_guard_expr(f"not ({pg})") in guards for pg in prev_own
            )
            if already_negated:
                continue
            prev_z3 = [
                _guard_expr_to_z3(pg, param_set, param_types, vars_env, len_vars)
                for pg in prev_own
            ]
            valid_prev = [p for p in prev_z3 if p is not None]
            if valid_prev and len(valid_prev) == len(prev_own):
                z3_guards.append(z3.Not(z3.And(*valid_prev)))

        if z3_guards:
            sol = _solve_z3_constraints(z3_guards, params, baseline, param_types, vars_env, len_vars)
            if sol is not None:
                witnesses.append(sol)

        # Synthesize exact boundary witnesses (rhs - 1, rhs, rhs + 1)
        for g in guards:
            for lhs_ast, rhs_ast in _atomic_numeric_comparisons(g):
                lhs_z3 = _as_arith_z3(_ast_to_z3(lhs_ast, param_set, param_types, vars_env, len_vars))
                rhs_z3 = _as_arith_z3(_ast_to_z3(rhs_ast, param_set, param_types, vars_env, len_vars))
                if lhs_z3 is None or rhs_z3 is None:
                    continue
                delta = 0.5 if (z3.is_real(lhs_z3) or z3.is_real(rhs_z3)) else 1
                for offset in (-delta, 0, delta):
                    target_eq = lhs_z3 == (rhs_z3 + offset)
                    sol = _solve_z3_constraints(
                        z3_guards + [target_eq],
                        params,
                        baseline,
                        param_types,
                        vars_env,
                        len_vars,
                    )
                    if sol is not None:
                        witnesses.append(sol)

                    # Also probe negated guard boundary so single-if `x < 10` yields 9, 10, 11
                    if z3_guards:
                        flipped = z3_guards[:-1] + [z3.Not(z3_guards[-1])]
                        sol_flip = _solve_z3_constraints(
                            flipped + [target_eq],
                            params,
                            baseline,
                            param_types,
                            vars_env,
                            len_vars,
                        )
                        if sol_flip is not None:
                            witnesses.append(sol_flip)

    return witnesses


# ---------------------------------------------------------------------------
# AST/Guard literal, container, nested leaf, and string edge prober
# ---------------------------------------------------------------------------


def _extract_ast_and_guard_literals(
    fn_node: ast.AST,
    rules: list[dict[str, Any]],
    params: list[str],
) -> tuple[dict[str | None, list[Any]], list[str]]:
    """Collect numeric and string literals keyed by related parameter name (or None)."""
    num_lits: dict[str | None, list[Any]] = {None: [0, -1, 1, 2, 3, 5, 7, 10, -2]}
    str_lits: list[str] = []
    param_set = set(params)

    def _add_num(pname: str | None, val: Any) -> None:
        bucket = num_lits.setdefault(pname, [])
        for cand in (val - 1, val, val + 1):
            if cand not in bucket:
                bucket.append(cand)

    docstring_node: ast.AST | None = None
    body = getattr(fn_node, "body", None)
    if (
        isinstance(body, list)
        and body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        docstring_node = body[0].value

    roots: list[ast.AST] = []
    for rule in rules:
        for g in rule.get("guards", []):
            try:
                roots.append(ast.parse(g, mode="eval").body)
            except SyntaxError:
                pass
    roots.append(fn_node)

    for root in roots:
        for node in ast.walk(root):
            if node is docstring_node:
                continue
            if isinstance(node, ast.Compare):
                cmp_names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in param_set]
                target_p = cmp_names[0] if len(cmp_names) == 1 else None
                # Collect direct scalar constants (e.g. `f == 'special'`) ahead of large tuple/set literals
                scalar_consts = [
                    expr for expr in [node.left, *node.comparators] if isinstance(expr, ast.Constant)
                ]
                for child in scalar_consts + list(ast.walk(node)):
                    if isinstance(child, ast.Constant):
                        if isinstance(child.value, (int, float)) and not isinstance(child.value, bool):
                            _add_num(target_p, child.value)
                        elif isinstance(child.value, str) and child.value not in str_lits:
                            str_lits.append(child.value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in (
                    "startswith",
                    "endswith",
                    "split",
                    "strip",
                    "lstrip",
                    "rstrip",
                    "replace",
                    "find",
                    "count",
                    "get",
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value not in str_lits:
                                str_lits.append(arg.value)
            elif isinstance(node, ast.Subscript):
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value not in str_lits:
                    str_lits.append(sl.value)
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    _add_num(None, node.value)
                elif isinstance(node.value, str) and len(node.value) <= 64 and node.value not in str_lits:
                    str_lits.append(node.value)

    return num_lits, str_lits


def _string_edge_variants(seed_strings: list[str], guard_strings: list[str]) -> list[str]:
    variants: list[str] = [
        "",
        " ",
        "\n",
        "\r\n",
        "\t",
        "'",
        '"',
        "\\",
    ]
    sources = list(dict.fromkeys([s for s in guard_strings + seed_strings if isinstance(s, str) and s]))
    # Prioritize direct literal triggers, case-swaps, and leading/trailing whitespace
    for s in sources[:5]:
        variants.extend([s, s.swapcase(), f" {s}", f"{s} "])
    variants.extend(
        [
            "   ",
            "a\nb",
            "a\r\nb",
            "a\tb",
            "a'b",
            'a"b',
            "a\\b",
            "AbC",
        ]
    )
    for s in sources[:5]:
        variants.extend(
            [
                f" {s} ",
                f"{s}\n",
                f"{s}\r\n",
                f"{s}\t",
                f"'{s}'",
                f'"{s}"',
                f"{s}\\",
                s.upper(),
                s.lower(),
                f"{s}x",
                f"x{s}",
            ]
        )
        if len(s) > 1:
            variants.append(s[:-1])
    return list(dict.fromkeys(variants))


def _structure_preserving_string_variants(
    value: str,
    str_lits: list[str],
    num_vals: list[Any],
) -> list[str]:
    """Generate prefix/infix/suffix/delimiter edits that keep outer parser syntax valid."""
    if not value:
        return []
    out: list[str] = []

    # 1. Comment-bearing strings (TOML/config comments with `#`)
    if "#" in value:
        before, after = value.split("#", 1)
        trimmed_after = after.rstrip("\r\n")
        out.extend(
            [
                f"{before}#",
                f"{before}#{trimmed_after}",
                f"{before}#{trimmed_after}\n",
                f"{before}#{trimmed_after}\r\n",
                f"{before}#\t{trimmed_after.lstrip()}\n",
                f"{before}#{trimmed_after}\nvalue = 1\n",
                f"#{after}",
                f"\t#{after}",
                f" \t#{after}",
            ]
        )

    # 2. Assignment / key=value strings (TOML/ini/query)
    if "=" in value:
        lhs, rhs = value.split("=", 1)
        lhs_s = lhs.rstrip()
        rhs_s = rhs.strip()
        out.extend(
            [
                f"{lhs_s}={rhs_s}",
                f"{lhs_s} = {rhs_s}",
                f"{lhs_s}\t=\t{rhs_s}",
                f"{lhs_s} = {rhs_s}\r\n",
                f"{lhs_s} = {rhs_s} # comment\n",
            ]
        )
        if rhs_s.startswith('"""') and rhs_s.endswith('"""'):
            out.extend(
                [
                    f'{lhs_s} = """"""',
                    f'{lhs_s} = """line1\nline2"""',
                    f'{lhs_s} = """say "hi" """""',
                ]
            )
        elif rhs_s.startswith('"') and rhs_s.endswith('"'):
            out.extend(
                [
                    f'{lhs_s} = ""',
                    f'{lhs_s} = "a\\nb"',
                    f'{lhs_s} = "a\\\\b"',
                    f'{lhs_s} = "a\\"b"',
                    f"{lhs_s} = ''",
                ]
            )
        elif rhs_s.startswith("'") and rhs_s.endswith("'"):
            out.extend([f"{lhs_s} = ''", f"{lhs_s} = 'a\tb'", f'{lhs_s} = "double"'])
        else:
            for nv in num_vals[:4]:
                out.append(f"{lhs_s} = {nv}")
            for sl in str_lits[:2]:
                if '"' not in sl and "\n" not in sl:
                    out.append(f'{lhs_s} = "{sl}"')

    # 3. Header / colon-delimited strings
    if ":" in value:
        k, v = value.split(":", 1)
        out.extend(
            [
                f"{k}:",
                f"{k}: {v.strip()}",
                f"{k}:  {v.strip()} ",
                f"{k.lower()}:{v}",
                f"{k.upper()}:{v}",
                f"{k}:{v}\r\n",
            ]
        )

    # 4. Multiline strings
    if "\n" in value or "\r\n" in value:
        lines = value.splitlines()
        out.extend(
            [
                value.replace("\r\n", "\n"),
                value.replace("\n", "\r\n"),
                value.rstrip("\r\n"),
                f"{value.rstrip()}\n",
                f"{value.rstrip()}\r\n",
            ]
        )
        if len(lines) >= 2:
            out.append("\n".join(lines[:-1]))
            out.append(lines[0] + "\n")

    # 5. Inline braces / brackets
    if value.lstrip().startswith("{") and value.rstrip().endswith("}"):
        out.extend(["{}", "{ }", "{a = 1}", "{ a = 1, b = 2, }"])
    if value.lstrip().startswith("[") and value.rstrip().endswith("]"):
        out.extend(["[]", "[1]", "[1, 2,]"])

    # 6. General prefix/infix/suffix preserving edits
    mid = max(1, len(value) // 2)
    out.extend(
        [
            f"{value} ",
            f" {value}",
            f"{value}\t",
            f"{value}\n",
            f"{value}\r\n",
            value[:mid],
        ]
    )
    if len(value) > 1:
        out.append(value[1:])
    for lit in str_lits[:3]:
        if lit and lit not in value:
            out.extend([f"{value}{lit}", f"{lit}{value}", f"{value[:mid]}{lit}{value[mid:]}"])

    return [s for s in dict.fromkeys(out) if s != value][:28]


def _literal_boundary_candidates(
    fn_node: ast.AST,
    rules: list[dict[str, Any]],
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
    seed_inputs: list[Any],
    shape: str,
) -> list[list[Any]]:
    candidates: list[list[Any]] = []
    num_lits, str_lits = _extract_ast_and_guard_literals(fn_node, rules, params)

    seed_strings: list[str] = []
    for seed in seed_inputs:
        unpacked = _unpack_candidate(seed, params, shape) or []
        for item in unpacked:
            if isinstance(item, str):
                seed_strings.append(item)

    str_variants = _string_edge_variants(seed_strings, str_lits)
    container_boundaries: list[Any] = ["", [], {}, None]

    baselines: list[list[Any]] = [list(baseline)]
    if any(v is None for v in baseline) and len(params) >= 2:
        non_none = [
            (["a"] if param_types.get(p, "any") == "dict" else (
                "a" if param_types.get(p, "any") in ("any", "str") else _default_for_type(param_types.get(p, "any"))
            ))
            if v is None
            else v
            for p, v in zip(params, baseline)
        ]
        if non_none != baseline:
            baselines.append(non_none)

    for base_row in baselines:
        for idx, pname in enumerate(params):
            ptype = param_types.get(pname, "any")

            # Numeric boundaries bound to this parameter or generic numeric params
            if ptype in ("int", "float", "any"):
                vals = list(num_lits.get(pname, [])) + list(num_lits.get(None, []))
                for v in vals:
                    row = list(base_row)
                    row[idx] = float(v) if ptype == "float" and isinstance(v, int) else v
                    candidates.append(row)

            # Boolean boundaries
            if ptype in ("bool", "any"):
                for bv in (True, False):
                    row = list(base_row)
                    row[idx] = bv
                    candidates.append(row)

            # String escape / quote / whitespace / case variants
            if ptype in ("str", "any") or str_lits or seed_strings:
                if ptype in ("str", "any"):
                    for sv in str_variants:
                        row = list(base_row)
                        row[idx] = sv
                        candidates.append(row)

            # Empty / None / container & cross-type boundaries (keep strict int/float/bool typed params free of string/list crash junk)
            if ptype in ("any", "str", "list", "dict"):
                for cb in container_boundaries + ["__rs_unmatched__", True, False, 0, -1]:
                    row = list(base_row)
                    row[idx] = cb
                    candidates.append(row)
            elif ptype in ("int", "float", "bool"):
                row = list(base_row)
                row[idx] = None
                candidates.append(row)

    return candidates


def _param_hint_for_path(path: tuple[Any, ...], params: list[str]) -> str | None:
    if not path:
        return params[0] if len(params) == 1 else None
    if len(path) == 2 and path[0] == "args" and isinstance(path[1], int) and path[1] < len(params):
        return params[path[1]]
    if len(path) == 2 and path[0] in ("kwargs", "context") and path[1] in params:
        return str(path[1])
    if len(path) == 1 and isinstance(path[0], int) and path[0] < len(params):
        return params[path[0]]
    return None


def _template_leaf_candidates(
    seed_inputs: list[Any],
    fn_node: ast.AST,
    rules: list[dict[str, Any]],
    params: list[str],
    param_types: dict[str, str],
) -> list[Any]:
    """Mutate scalar, None, and nested dict/list leaves across ALL ``seed_inputs``.

    Walks ``args``, ``kwargs``, ``construct.args``, ``construct.kwargs``,
    ``context``, and nested dicts/lists while preserving outer envelopes.
    """
    if not seed_inputs:
        return []

    num_lits, str_lits = _extract_ast_and_guard_literals(fn_node, rules, params)
    generic_nums = list(dict.fromkeys(num_lits.get(None, []) + [v for lst in num_lits.values() for v in lst]))[:16]

    # Select diverse representative seeds (all seeds up to 10, prioritizing unique structures)
    selected_seeds: list[Any] = []
    seen_sigs: set[tuple[Any, ...]] = set()
    for seed in seed_inputs:
        sig = _template_signature(seed)
        if sig not in seen_sigs or len(selected_seeds) < 6:
            seen_sigs.add(sig)
            selected_seeds.append(seed)
        if len(selected_seeds) >= 10:
            break

    candidates: list[Any] = []
    deferred_candidates: list[Any] = []

    for seed in selected_seeds:
        # Prioritize container boundaries (len 0, 1, 2+, empty dicts, key swaps) early so they aren't starved by scalar grids
        for lpath, elem in _collect_non_envelope_lists(seed)[:8]:
            if lpath in _ENVELOPE_WRAPPER_PREFIXES:
                continue
            list_muts: list[Any] = [[], elem + [copy.deepcopy(elem[0])], [elem[0]], None]
            if len(elem) > 1:
                list_muts.append(list(reversed(elem)))
            if elem:
                list_muts.append([None] + copy.deepcopy(elem[1:]))
                first_el = elem[0]
                if isinstance(first_el, (int, float)) and not isinstance(first_el, bool):
                    list_muts.append([-1] + copy.deepcopy(elem[1:]))
                    list_muts.append([0] + copy.deepcopy(elem[1:]))
                elif isinstance(first_el, str):
                    for s_tok in ("", "__rs_unmatched__", '"', "\\", '\\"', ' "', "a b"):
                        list_muts.append([s_tok] + copy.deepcopy(elem[1:]))
                if len(elem) >= 2:
                    list_muts.append(copy.deepcopy(elem[:-1]) + [None])
            for lm in list_muts:
                cand = _replace_at_path(seed, lpath, lm)
                if cand is not None:
                    candidates.append(cand)

        for dpath, dval in _collect_non_envelope_dicts(seed)[:6]:
            if not dval:
                continue
            container_muts: list[Any] = [{}, None, list(dval.items()), [list(kv) for kv in dval.items()]]
            first_key, first_val = next(iter(dval.items()))
            if isinstance(first_key, str):
                for k_var in (first_key.upper(), first_key.lower(), f" {first_key} ", ""):
                    if k_var != first_key:
                        new_dict = dict(dval)
                        new_dict.pop(first_key, None)
                        new_dict[k_var] = copy.deepcopy(first_val)
                        container_muts.append(new_dict)
                for lit in str_lits[:3]:
                    if lit not in dval:
                        new_dict = dict(dval)
                        new_dict[lit] = copy.deepcopy(first_val)
                        container_muts.append(new_dict)
            for cm_idx, cm in enumerate(container_muts):
                cand = _replace_at_path(seed, dpath, cm)
                if cand is not None:
                    (candidates if cm_idx < 4 else deferred_candidates).append(cand)

        leaf_paths = _collect_leaf_paths(seed, include_none=True, include_empty_dicts=True)
        for path, leaf_val in leaf_paths[:24]:
            pname = _param_hint_for_path(path, params)
            ptype = param_types.get(pname, "any") if pname else "any"
            p_nums = list(dict.fromkeys((num_lits.get(pname, []) if pname else []) + generic_nums))[:14]
            muts: list[Any] = []

            if leaf_val is None:
                muts.extend(["", "a", 0, 1, -1, False, True, [], {}])
                for s in str_lits[:4]:
                    muts.append(s)
                    muts.append([[s, "v"]])
                    muts.append({s: "v"})
                muts.extend(p_nums[:6])
            elif isinstance(leaf_val, bool):
                muts.extend([not leaf_val, 0, 1, None])
            elif isinstance(leaf_val, (int, float)):
                local_nums = [leaf_val - 1, leaf_val + 1, 2, 5, 7, 11, -leaf_val, 0, -1, 1] + p_nums
                for v in local_nums:
                    if isinstance(leaf_val, float) and isinstance(v, int):
                        muts.append(float(v))
                        muts.append(v)
                    else:
                        muts.append(v)
                deferred_tail: list[Any] = [None]
                if ptype == "any":
                    deferred_tail.extend(["", "0"])
                for tv in deferred_tail:
                    cand = _replace_at_path(seed, path, tv)
                    if cand is not None:
                        deferred_candidates.append(cand)
            elif isinstance(leaf_val, str):
                if leaf_val and leaf_val.swapcase() != leaf_val:
                    muts.append(leaf_val.swapcase())
                for s_lit in str_lits[:8]:
                    if s_lit != leaf_val:
                        muts.append(s_lit)
                for sentinel_s in ("", " ", "__rs_unmatched__"):
                    if sentinel_s != leaf_val:
                        muts.append(sentinel_s)
                muts.extend(_structure_preserving_string_variants(leaf_val, str_lits, p_nums))
                muts.extend(_string_edge_variants([leaf_val], str_lits))
                cand_none = _replace_at_path(seed, path, None)
                if cand_none is not None:
                    deferred_candidates.append(cand_none)
            elif isinstance(leaf_val, list):
                muts.extend([[0], [""], [None], {}, None])
                for s in str_lits[:3]:
                    muts.append([s])
                    muts.append([[s, "v"]])
            elif isinstance(leaf_val, dict):
                muts.extend([[], None, {"a": 1}])
                for s in str_lits[:3]:
                    muts.append({s: ""})

            for m_idx, m in enumerate(muts):
                cand = _replace_at_path(seed, path, m)
                if cand is not None:
                    (candidates if m_idx < 3 else deferred_candidates).append(cand)

    return candidates + deferred_candidates


# ---------------------------------------------------------------------------
# Rule-order conflict prober
# ---------------------------------------------------------------------------


def _eval_guards_safely(guards: list[str], env: dict[str, Any]) -> bool:
    safe_builtins = {
        "len": len,
        "isinstance": isinstance,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "abs": abs,
        "min": min,
        "max": max,
        "any": any,
        "all": all,
        "True": True,
        "False": False,
        "None": None,
    }
    for g in guards:
        try:
            if not bool(eval(g, {"__builtins__": safe_builtins}, dict(env))):  # noqa: S307
                return False
        except Exception:
            return False
    return True


def _heuristic_conflict_candidates(
    g1: list[str],
    g2: list[str],
    params: list[str],
    baseline: list[Any],
    param_types: dict[str, str],
) -> list[list[Any]]:
    """Construct heuristic witnesses for overlaps (strings, ==, in, isinstance, None, bounds)."""
    combined = g1 + g2
    candidates: list[list[Any]] = []
    prefixes: dict[str, list[str]] = {}
    suffixes: dict[str, list[str]] = {}
    substrings: dict[str, list[str]] = {}
    exact_vals: dict[str, list[Any]] = {}
    type_hints: dict[str, set[str]] = {}

    for expr_str in combined:
        try:
            tree = ast.parse(expr_str, mode="eval").body
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in params:
                    pname = node.func.value.id
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        lit = node.args[0].value
                        if node.func.attr == "startswith":
                            prefixes.setdefault(pname, []).append(lit)
                        elif node.func.attr == "endswith":
                            suffixes.setdefault(pname, []).append(lit)
            elif isinstance(node, ast.Compare) and len(node.ops) == 1:
                op = node.ops[0]
                left = node.left
                right = node.comparators[0]
                if (
                    isinstance(op, ast.In)
                    and isinstance(left, ast.Constant)
                    and isinstance(left.value, str)
                    and isinstance(right, ast.Name)
                    and right.id in params
                ):
                    substrings.setdefault(right.id, []).append(left.value)
                elif isinstance(op, ast.In) and isinstance(left, ast.Name) and left.id in params:
                    if isinstance(right, (ast.Tuple, ast.List, ast.Set)):
                        for elt in right.elts:
                            if isinstance(elt, ast.Constant):
                                exact_vals.setdefault(left.id, []).append(elt.value)
                elif isinstance(op, (ast.Eq, ast.Is)) and isinstance(left, ast.Name) and left.id in params:
                    if isinstance(right, ast.Constant):
                        exact_vals.setdefault(left.id, []).append(right.value)
                elif isinstance(op, (ast.Eq, ast.Is)) and isinstance(right, ast.Name) and right.id in params:
                    if isinstance(left, ast.Constant):
                        exact_vals.setdefault(right.id, []).append(left.value)
                elif isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) and isinstance(left, ast.Name) and left.id in params:
                    if isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                        v = right.value
                        exact_vals.setdefault(left.id, []).extend([v - 1, v, v + 1])
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance":
                if len(node.args) == 2 and isinstance(node.args[0], ast.Name) and node.args[0].id in params:
                    pname = node.args[0].id
                    if isinstance(node.args[1], ast.Name):
                        type_hints.setdefault(pname, set()).add(node.args[1].id)
                    elif isinstance(node.args[1], ast.Tuple):
                        for elt in node.args[1].elts:
                            if isinstance(elt, ast.Name):
                                type_hints.setdefault(pname, set()).add(elt.id)

    per_param_opts: dict[int, list[Any]] = {}
    for idx, pname in enumerate(params):
        opts: list[Any] = []
        pref = max(prefixes.get(pname, [""]), key=len)
        suff = max(suffixes.get(pname, [""]), key=len)
        mids = "".join(substrings.get(pname, []))
        if pref or suff or mids:
            val = pref + mids + suff
            opts.extend([val, pref or suff or mids])
        opts.extend(exact_vals.get(pname, []))
        hints = type_hints.get(pname, set())
        if "bool" in hints or ("int" in hints and param_types.get(pname) in ("bool", "int", "any")):
            opts.extend([True, False, 0, 1])
        if "str" in hints:
            opts.extend(["", "a"])
        if "list" in hints:
            opts.extend([[], [0]])
        if "dict" in hints:
            opts.extend([{}, {"a": 1}])
        if "float" in hints:
            opts.extend([0.0, 1.0])
        if opts:
            # Deduplicate preserving order
            deduped: list[Any] = []
            seen_o: set[str] = set()
            for o in opts:
                ok = canonical_key(o)
                if ok not in seen_o:
                    seen_o.add(ok)
                    deduped.append(o)
            per_param_opts[idx] = deduped[:8]

    for idx, opts in per_param_opts.items():
        for val in opts:
            row = list(baseline)
            row[idx] = val
            candidates.append(row)

    # Pairwise combinations when 2 parameters both have conflict hints
    active_idxs = list(per_param_opts.keys())
    if len(active_idxs) >= 2:
        i0, i1 = active_idxs[0], active_idxs[1]
        for v0 in per_param_opts[i0][:4]:
            for v1 in per_param_opts[i1][:4]:
                row = list(baseline)
                row[i0] = v0
                row[i1] = v1
                candidates.append(row)

    return candidates


def _rule_order_conflict_witnesses(
    rules: list[dict[str, Any]],
    params: list[str],
    defaults: dict[str, Any],
    baseline: list[Any],
    param_types: dict[str, str],
    templates: list[Any],
    existing_formatted: list[Any],
    avoid_keys: set[str],
    kwonly_params: set[str] | frozenset[str] = frozenset(),
) -> list[Any]:
    """Synthesize formatted witnesses where two ordered rules' guards simultaneously hold."""
    witnesses: list[Any] = []
    seen_witness_keys = set(avoid_keys)
    param_set = set(params)
    active_rules = [r for r in rules if r.get("own_guards")]

    def _add_if_satisfies(formatted: Any, guards: list[str]) -> bool:
        key = canonical_key(formatted)
        if key in seen_witness_keys:
            return False
        env = _env_from_formatted(formatted, params, defaults)
        if _eval_guards_safely(guards, env):
            seen_witness_keys.add(key)
            witnesses.append(formatted)
            return True
        return False

    for i in range(len(active_rules)):
        g_i = list(active_rules[i]["own_guards"])
        for j in range(i + 1, len(active_rules)):
            g_j = list(active_rules[j]["own_guards"])
            combined_guards = g_i + g_j
            vars_env: dict[str, Any] = {}
            len_vars: dict[str, Any] = {}
            z3_rows: list[list[Any]] = []
            with _Z3_LOCK:
                z3_both = [
                    _guard_expr_to_z3(g, param_set, param_types, vars_env, len_vars)
                    for g in combined_guards
                ]
                valid_z3 = [c for c in z3_both if c is not None]
                if valid_z3:
                    for tmpl in templates[:4]:
                        sol = _solve_z3_constraints(
                            valid_z3,
                            params,
                            baseline,
                            param_types,
                            vars_env,
                            len_vars,
                            avoid_formatted_keys=seen_witness_keys,
                            template_seed=tmpl,
                            kwonly_params=kwonly_params,
                        )
                        if sol is not None:
                            z3_rows.append(sol)
                            if len(z3_both) == len(valid_z3):
                                formatted = _format_with_template(
                                    sol, tmpl, params, param_types, kwonly_params=kwonly_params
                                )
                                fkey = canonical_key(formatted)
                                if fkey not in seen_witness_keys:
                                    seen_witness_keys.add(fkey)
                                    witnesses.append(formatted)

            # Evaluate heuristic + Z3 partial rows across ALL templates & existing formatted pool
            heuristics = _heuristic_conflict_candidates(g_i, g_j, params, baseline, param_types)
            # Merge Z3 solutions with heuristic per-param overrides when guards mix Z3 & non-Z3
            merged_rows: list[list[Any]] = list(heuristics)
            for zrow in z3_rows:
                merged_rows.append(zrow)
                for hrow in heuristics[:8]:
                    combo = [
                        hrow[k] if hrow[k] != baseline[k] else zrow[k]
                        for k in range(len(params))
                    ]
                    merged_rows.append(combo)

            found = False
            for row in merged_rows:
                for tmpl in templates:
                    formatted = _format_with_template(
                        row, tmpl, params, param_types, kwonly_params=kwonly_params
                    )
                    if _add_if_satisfies(formatted, combined_guards):
                        found = True
                        break
                if found:
                    break

            if not found:
                for formatted in existing_formatted:
                    if _add_if_satisfies(formatted, combined_guards):
                        break

    return witnesses


# ---------------------------------------------------------------------------
# Coupled Multi-Parameter / Type-Variant Boundary Generator & Deterministic
# Spec-Guided Input Synthesizer
# ---------------------------------------------------------------------------


def _extract_fn_branch_lines_and_if_rules(
    fn_node: ast.AST,
) -> tuple[set[int], list[dict[str, Any]]]:
    """Collect fallback branch target lines and pure If-guards directly from ``fn_node`` AST."""
    branch_lines: set[int] = set()
    if_rules: list[dict[str, Any]] = []
    stack: list[ast.AST] = [fn_node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Return, ast.Raise)) and isinstance(getattr(cur, "lineno", None), int):
            branch_lines.add(int(cur.lineno))
        elif isinstance(cur, ast.If):
            for branch in (cur.body, cur.orelse):
                if branch:
                    ln = getattr(branch[0], "lineno", None)
                    if isinstance(ln, int):
                        branch_lines.add(ln)
            try:
                g_txt = ast.unparse(cur.test)
                ln_g = getattr(cur.test, "lineno", None) or getattr(cur, "lineno", None)
                if_rules.append({"line": ln_g, "guards": [g_txt], "own_guards": [g_txt], "kind": "branch"})
            except Exception:
                pass
        elif isinstance(cur, ast.ExceptHandler) and cur.body:
            ln = getattr(cur.body[0], "lineno", None)
            if isinstance(ln, int):
                branch_lines.add(ln)
        for child in ast.iter_child_nodes(cur):
            if child is not fn_node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)
    return branch_lines, if_rules


_MISSING_DEFAULT = object()
_HASHABLE_SCALAR_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "complex",
        "hashable",
        "literal",
        "enum",
        "intenum",
        "strenum",
    }
)
_UNHASHABLE_OR_OPEN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "any",
        "object",
        "list",
        "dict",
        "set",
        "sequence",
        "mapping",
        "iterable",
        "collection",
        "mutablemapping",
        "mutablesequence",
        "tuple",
        "callable",
    }
)


def _annotation_forbids_unhashable(ann: str) -> bool:
    """Return True only when an explicit annotation restricts a param to scalar/hashable types."""
    txt = str(ann or "").strip()
    if not txt:
        return False

    def _check_node(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return node.value is None or isinstance(node.value, (str, int, float, bool, bytes))
        if isinstance(node, ast.Name):
            low = node.id.lower()
            if low in ("none", "nonetype"):
                return True
            if low in _UNHASHABLE_OR_OPEN_TYPE_NAMES:
                return False
            return low in _HASHABLE_SCALAR_TYPE_NAMES
        if isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if low in _UNHASHABLE_OR_OPEN_TYPE_NAMES:
                return False
            return low in _HASHABLE_SCALAR_TYPE_NAMES
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return _check_node(node.left) and _check_node(node.right)
        if isinstance(node, ast.Subscript):
            base_name = ""
            if isinstance(node.value, ast.Name):
                base_name = node.value.id.lower()
            elif isinstance(node.value, ast.Attribute):
                base_name = node.value.attr.lower()
            if base_name in ("literal", "enum", "intenum", "strenum"):
                return True
            if base_name in ("optional", "union"):
                elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                return all(_check_node(e) for e in elts)
            if base_name == "annotated":
                elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                return _check_node(elts[0]) if elts else False
            return False
        return False

    try:
        parsed = ast.parse(txt, mode="eval").body
        # Ensure it's not purely NoneType
        non_none = txt.lower().replace("nonetype", "").replace("none", "").strip(" |[](),")
        return bool(non_none) and _check_node(parsed)
    except SyntaxError:
        return False


def _annotation_allows_none(ann: str, default: Any = _MISSING_DEFAULT) -> bool:
    """Return True if an annotation allows None or no strict scalar annotation is present."""
    if default is None:
        return True
    txt = str(ann or "").strip()
    if not txt:
        return True
    if not _annotation_forbids_unhashable(txt):
        return True
    low = txt.lower()
    return bool(re.search(r"\b(none|nonetype|optional)\b", low))


def _coupled_multiparam_and_type_candidates(
    fn_node: ast.AST,
    rules: list[dict[str, Any]],
    params: list[str],
    param_types: dict[str, str],
    baseline: list[Any],
    seed_inputs: list[Any],
    shape: str,
    annotations: dict[str, str] | None = None,
    defaults: dict[str, Any] | None = None,
) -> list[list[Any]]:
    """Synthesize deterministic multi-parameter coupled & isinstance type-variant inputs."""
    if not params:
        return []
    num_lits, str_lits = _extract_ast_and_guard_literals(fn_node, rules, params)
    type_hints: dict[str, set[str]] = {}
    guard_param_counts: dict[str, int] = {p: 0 for p in params}
    param_set = set(params)

    for node in ast.walk(fn_node):
        if isinstance(node, ast.If):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Name) and sub.id in param_set:
                    guard_param_counts[sub.id] = guard_param_counts.get(sub.id, 0) + 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance":
            if len(node.args) == 2 and isinstance(node.args[0], ast.Name) and node.args[0].id in param_set:
                pname = node.args[0].id
                if isinstance(node.args[1], ast.Name):
                    type_hints.setdefault(pname, set()).add(node.args[1].id)
                elif isinstance(node.args[1], ast.Tuple):
                    for elt in node.args[1].elts:
                        if isinstance(elt, ast.Name):
                            type_hints.setdefault(pname, set()).add(elt.id)

    for rule in rules:
        for g in rule.get("guards") or ():
            try:
                tree = ast.parse(str(g), mode="eval")
                for sub in ast.walk(tree):
                    if isinstance(sub, ast.Name) and sub.id in param_set:
                        guard_param_counts[sub.id] = guard_param_counts.get(sub.id, 0) + 2
            except SyntaxError:
                pass
    for seed in seed_inputs:
        if isinstance(seed, dict) and isinstance(seed.get("kwargs"), dict):
            for kw in seed["kwargs"]:
                if kw in param_set:
                    guard_param_counts[kw] = guard_param_counts.get(kw, 0) + 2

    per_param: list[list[Any]] = []
    neg_lits = [-v for v in num_lits.get(None, []) if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0]
    generic_nums = list(
        dict.fromkeys([0, -1, 1, -2, 2, 10, 100, 1000] + num_lits.get(None, []) + neg_lits)
    )[:14]
    generic_strs = list(dict.fromkeys(str_lits[:6] + ["", " ", "\n"]))[:8]
    for idx, pname in enumerate(params):
        ptype = param_types.get(pname, "any")
        vals: list[Any] = []
        if idx < len(baseline):
            vals.append(baseline[idx])
        p_lits = num_lits.get(pname, [])[:6]
        vals.extend(p_lits)
        vals.extend([-v for v in p_lits if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0][:4])
        hints = type_hints.get(pname, set())
        if ptype == "bool" or "bool" in hints:
            vals.extend([False, True])
        if ptype in ("int", "any") or "int" in hints:
            vals.extend(generic_nums)
        if ptype in ("float",) or "float" in hints:
            vals.extend([0.0, -1.0, 1.0, 0.123456789, 1e-10, -1e-10, 1e6, -1e6])
        if ptype in ("str", "any") or "str" in hints:
            vals.extend(generic_strs)
        if "list" in hints or ptype == "list":
            vals.extend([[], [0], [1, 2]])
        if "tuple" in hints:
            vals.extend([(), (0,), (1, 2)])
        if "set" in hints:
            vals.extend([[], [0], [1, 2]])
        if "dict" in hints or ptype == "dict":
            vals.extend([{}, {"a": 1}])
        if "bytes" in hints or ptype == "bytes":
            vals.extend([{"__bytes__": b"abc".hex()}, {"__bytes__": b"".hex()}])
        if ptype in ("any", "str", "list", "dict"):
            p_ann = (annotations or {}).get(pname, "")
            p_def = (defaults or {}).get(pname, _MISSING_DEFAULT)
            if _annotation_allows_none(p_ann, p_def):
                vals.append(None)

        # Reserve tail slots for unknown/fallback sentinels so AST literals never evict them
        sentinels: list[Any] = []
        if ptype == "bool" or "bool" in hints:
            sentinels.extend([False, True])
        if ptype in ("str", "any") or "str" in hints:
            sentinels.extend(["__rs_unmatched__", "", " "])
        if ptype in ("int", "any") or "int" in hints:
            sentinels.extend([-1, 0, 1])
        if ptype in ("float",) or "float" in hints:
            sentinels.extend([-1.0, 0.0, 1e-10, 1e6])
        if ptype in ("any", "str", "list", "dict"):
            p_ann = (annotations or {}).get(pname, "")
            p_def = (defaults or {}).get(pname, _MISSING_DEFAULT)
            if _annotation_allows_none(p_ann, p_def):
                sentinels.append(None)

        dedup_sentinels: list[Any] = []
        seen_s: set[str] = set()
        for sv in sentinels:
            sk = canonical_key(sv)
            if sk not in seen_s:
                seen_s.add(sk)
                dedup_sentinels.append(sv)
        dedup_sentinels = dedup_sentinels[:4]

        head_budget = max(4, 12 - len(dedup_sentinels))
        dedup_head: list[Any] = []
        seen_v: set[str] = set(seen_s)
        for v in vals:
            vk = canonical_key(v)
            if vk not in seen_v:
                seen_v.add(vk)
                dedup_head.append(v)
                if len(dedup_head) >= head_budget:
                    break
        # Interleave head priority values and guaranteed sentinels so both stay within [:5]
        combined: list[Any] = []
        if dedup_head and dedup_sentinels:
            combined.extend(dedup_head[:3])
            combined.extend(dedup_sentinels[:2])
            combined.extend(dedup_head[3:])
            combined.extend(dedup_sentinels[2:])
        else:
            combined = dedup_head + dedup_sentinels
        per_param.append(combined[:12])

    out: list[list[Any]] = []
    base = list(baseline)
    for seed in seed_inputs[:2]:
        unpacked = _unpack_candidate(seed, params, shape)
        if unpacked and len(unpacked) == len(params):
            base = list(unpacked)
            break

    ranked_indices = sorted(
        range(len(params)),
        key=lambda i: (-guard_param_counts.get(params[i], 0), i),
    )
    top_indices = ranked_indices[:6]
    cross_type_pool: tuple[Any, ...] = (
        "",
        "abc",
        None,
        False,
        True,
        0,
        -1,
        1.5,
        [],
        [1, 2],
        {},
        {"a": 1},
        ("a", 1),
        ' "',
        '\\"',
        '"',
    )
    cross_rows: list[list[Any]] = []
    for i in top_indices[:4]:
        pname = params[i]
        p_ann = (annotations or {}).get(pname, "")
        p_def = (defaults or {}).get(pname, _MISSING_DEFAULT)
        forbid_unhash = _annotation_forbids_unhashable(p_ann)
        allow_none = _annotation_allows_none(p_ann, p_def)
        pool_i = [
            cv
            for cv in cross_type_pool
            if (not forbid_unhash or not isinstance(cv, (list, dict, tuple, set)))
            and (cv is not None or allow_none)
        ]
        if "bytes" in type_hints.get(pname, set()) or param_types.get(pname) == "bytes":
            pool_i.extend([{"__bytes__": b"abc".hex()}, {"__bytes__": b"".hex()}])
        for cv in pool_i:
            row = list(base)
            row[i] = copy.deepcopy(cv)
            cross_rows.append(row)

    bool_indices = [
        i
        for i, p in enumerate(params)
        if param_types.get(p) == "bool"
        or "bool" in type_hints.get(p, set())
        or (i < len(base) and isinstance(base[i], bool))
    ]
    non_bool_top = [i for i in top_indices if i not in bool_indices][:2]
    bool_rows: list[list[Any]] = []
    if 2 <= len(bool_indices) <= 3:
        import itertools

        for combo in itertools.product((False, True), repeat=len(bool_indices)):
            row = list(base)
            for b_pos, b_val in zip(bool_indices, combo):
                row[b_pos] = b_val
            bool_rows.append(row)
            for nb_idx in non_bool_top:
                for bval in ("", 0, None):
                    row2 = list(row)
                    row2[nb_idx] = bval
                    bool_rows.append(row2)
    elif len(bool_indices) == 1:
        b_idx = bool_indices[0]
        alt_bool = not bool(base[b_idx]) if isinstance(base[b_idx], bool) else False
        for b_flag in (alt_bool, bool(base[b_idx]) if isinstance(base[b_idx], bool) else True):
            for i in top_indices[:3]:
                if i == b_idx:
                    continue
                sb_vals: list[Any] = ["", "abc", None, 0, [], {}]
                if "bytes" in type_hints.get(params[i], set()) or param_types.get(params[i]) == "bytes":
                    sb_vals.append({"__bytes__": b"abc".hex()})
                for val in sb_vals:
                    row = list(base)
                    row[b_idx] = b_flag
                    row[i] = copy.deepcopy(val)
                    bool_rows.append(row)

    # Do not skip bool_indices for Python truthy/falsy polymorphism (None, 0, 1, "", [], {})
    for b_idx in bool_indices:
        for tf_val in (None, 0, 1, "", [], {}):
            row = list(base)
            row[b_idx] = copy.deepcopy(tf_val)
            bool_rows.append(row)

    sec_rows: list[list[Any]] = []
    if len(params) >= 2:
        # Coupled secondary-parameter perturbations paired with AST/seed values for arg[0]
        # (catches helpers that hardcode secondary arguments like variant/default type tokens).
        sec_alt_by_type = {
            "str": ["_RS_ALT", "other_val", "X", ""],
            "int": [0, 1, -1, -2, 10, 100, 1000],
            "float": [0.0, 1.5, -1.0, 10.0, 1000.0],
            "bool": [True, False],
        }
        p0_cands: list[Any] = []
        seen_p0: set[str] = set()
        for v in per_param[0][:6] + str_lits[:4]:
            vk = canonical_key(v)
            if vk not in seen_p0:
                seen_p0.add(vk)
                p0_cands.append(v)
            if len(p0_cands) >= 8:
                break
        for j in range(1, min(len(params), 4)):
            p_j_type = param_types.get(params[j], "any")
            j_vals = list(per_param[j][:4])
            if p_j_type in sec_alt_by_type:
                j_vals.extend(sec_alt_by_type[p_j_type])
            elif j < len(base):
                if isinstance(base[j], bool):
                    j_vals.append(not base[j])
                elif isinstance(base[j], str):
                    j_vals.extend(["_RS_ALT", "other_val", ""])
                elif isinstance(base[j], int):
                    j_vals.extend([0, 1, -1])
            seen_j: set[str] = set()
            uniq_j: list[Any] = []
            for v in j_vals:
                vk = canonical_key(v)
                if vk not in seen_j:
                    seen_j.add(vk)
                    uniq_j.append(v)
            for v0 in p0_cands[:4]:
                for vj in uniq_j[:5]:
                    if j < len(base) and canonical_key(vj) == canonical_key(base[j]):
                        continue
                    row = list(base)
                    row[0] = copy.deepcopy(v0)
                    row[j] = copy.deepcopy(vj)
                    sec_rows.append(row)

        pair_streams: list[list[list[Any]]] = []
        for p_pos in range(len(top_indices)):
            i = top_indices[p_pos]
            for q_pos in range(p_pos + 1, len(top_indices)):
                j = top_indices[q_pos]
                stream: list[list[Any]] = []
                for vi in per_param[i][:4]:
                    for vj in per_param[j][:4]:
                        row = list(base)
                        row[i] = vi
                        row[j] = vj
                        stream.append(row)
                if stream:
                    pair_streams.append(stream)
        max_len = max((len(s) for s in pair_streams), default=0)
        for step in range(max_len):
            for stream in pair_streams:
                if step < len(stream):
                    out.append(stream[step])
                    if len(out) >= 120:
                        return (bool_rows + sec_rows + cross_rows + out)[:220]
        return (bool_rows + sec_rows + cross_rows + out)[:220]
    else:
        for v0 in per_param[0]:
            out.append([v0])
    return (bool_rows + cross_rows + out)[:180]


def _bare_truthy_param_names(expr: ast.AST, param_set: set[str]) -> set[str]:
    """Return parameter names tested directly by truthiness in ``expr``."""
    found: set[str] = set()
    if isinstance(expr, ast.Name) and expr.id in param_set:
        found.add(expr.id)
    elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        found |= _bare_truthy_param_names(expr.operand, param_set)
    elif isinstance(expr, ast.BoolOp):
        for val in expr.values:
            found |= _bare_truthy_param_names(val, param_set)
    return found


def _extract_string_constants_from_args(args: list[ast.expr]) -> list[str]:
    """Collect string constants from call args or tuple/list/set literals."""
    tokens: list[str] = []
    for arg in args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            tokens.append(arg.value)
        elif isinstance(arg, (ast.Tuple, ast.List, ast.Set)):
            for elt in arg.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    tokens.append(elt.value)
    return tokens


def _refactoring_sensitive_edge_candidates(
    fn_node: ast.AST,
    rules: list[dict[str, Any]],
    params: list[str],
    defaults: dict[str, Any],
    param_types: dict[str, str],
    baseline: list[Any],
    seed_inputs: list[Any],
    shape: str,
    annotations: dict[str, str] | None = None,
) -> list[tuple[list[Any], tuple[str, int]]]:
    """Generate deterministic refactoring-sensitive edge rows tagged by ``(category, param_idx)``.

    Targets three refactoring blind spots that often share original coverage lines:
    1) Python truthy/falsy polymorphism (None, 0, 1, "", [], {}) on boolean/flag/bare-if params.
    2) Unhashable ([], {}) and hashable (-1, "__rs_unmatched__") sentinels on equality-dispatched params.
    3) Repeated-prefix/delimiter/whitespace strings (tok*2, "  ", "") on startswith/endswith/strip params.
    """
    if not params:
        return []
    param_set = set(params)
    param_idx = {p: i for i, p in enumerate(params)}

    base_rows: list[list[Any]] = [list(baseline)]
    seen_base_keys: set[str] = {canonical_key(baseline)}
    for seed in seed_inputs[:4]:
        unpacked = _unpack_candidate(seed, params, shape, defaults=defaults)
        if unpacked and len(unpacked) >= len(params):
            row_s = list(unpacked[: len(params)])
            sk = canonical_key(row_s)
            if sk not in seen_base_keys:
                seen_base_keys.add(sk)
                base_rows.append(row_s)
            if len(base_rows) >= 3:
                break

    truthy_params: set[str] = set()
    eq_params: set[str] = set()
    str_edge_tokens: dict[str, list[str]] = {}

    for i, pname in enumerate(params):
        if param_types.get(pname) == "bool":
            truthy_params.add(pname)
        elif pname in defaults and (isinstance(defaults[pname], bool) or defaults[pname] is None):
            truthy_params.add(pname)
        elif any(i < len(r) and isinstance(r[i], bool) for r in base_rows):
            truthy_params.add(pname)

    roots: list[ast.AST] = [fn_node]
    for rule in rules:
        for g in rule.get("guards") or ():
            try:
                roots.append(ast.parse(str(g), mode="eval").body)
            except SyntaxError:
                pass

    for root in roots:
        for node in ast.walk(root):
            if isinstance(node, (ast.If, ast.IfExp, ast.While)):
                truthy_params |= _bare_truthy_param_names(node.test, param_set)
            elif isinstance(node, ast.Compare):
                if any(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in node.ops):
                    for expr in [node.left, *node.comparators]:
                        if isinstance(expr, ast.Name) and expr.id in param_set:
                            eq_params.add(expr.id)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("startswith", "endswith", "strip", "lstrip", "rstrip"):
                    cur: ast.AST = node.func.value
                    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
                        cur = cur.func.value
                    if isinstance(cur, ast.Name) and cur.id in param_set:
                        bucket = str_edge_tokens.setdefault(cur.id, [])
                        for tok in _extract_string_constants_from_args(node.args):
                            if tok not in bucket:
                                bucket.append(tok)

    tagged_rows: list[tuple[list[Any], tuple[str, int]]] = []

    for pname in sorted(truthy_params, key=lambda p: param_idx[p]):
        idx = param_idx[pname]
        p_ann = (annotations or {}).get(pname, "")
        p_def = defaults.get(pname, _MISSING_DEFAULT)
        forbid_unhash = _annotation_forbids_unhashable(p_ann)
        allow_none = _annotation_allows_none(p_ann, p_def)
        if forbid_unhash:
            ptype = param_types.get(pname, "any")
            low_ann = p_ann.lower()
            vals = []
            if allow_none:
                vals.append(None)
            if ptype == "str" or "str" in low_ann:
                vals.append("")
            elif ptype == "bool" or "bool" in low_ann:
                vals.extend([False, True])
            elif ptype in ("int", "float") or "int" in low_ann or "float" in low_ann:
                vals.extend([0, 1])
            else:
                vals.extend(["", 0, 1])
                if not isinstance(baseline[idx], bool):
                    vals.extend([False, True])
        else:
            vals = [None, [], {}, "", 0, 1]
            if not isinstance(baseline[idx], bool):
                vals.extend([False, True])
        for base_row in base_rows[:2]:
            for v in vals:
                row = list(base_row)
                row[idx] = copy.deepcopy(v)
                tagged_rows.append((row, ("truthy_falsy", idx)))

    for pname in sorted(eq_params, key=lambda p: param_idx[p]):
        idx = param_idx[pname]
        p_ann = (annotations or {}).get(pname, "")
        forbid_unhash = _annotation_forbids_unhashable(p_ann)
        for base_row in base_rows[:2]:
            if not forbid_unhash:
                for uv in ([], {}):
                    row = list(base_row)
                    row[idx] = copy.deepcopy(uv)
                    tagged_rows.append((row, ("sentinel_unhashable", idx)))
            hv_cands: list[Any] = ["__rs_unmatched__", -1]
            if base_row[idx] == -1 and not isinstance(base_row[idx], bool):
                hv_cands.append(-999)
            for hv in hv_cands:
                row = list(base_row)
                row[idx] = hv
                tagged_rows.append((row, ("sentinel_hashable", idx)))

    for pname, toks in sorted(str_edge_tokens.items(), key=lambda kv: param_idx[kv[0]]):
        idx = param_idx[pname]
        seed_strs = [r[idx] for r in base_rows if idx < len(r) and isinstance(r[idx], str) and r[idx]]
        edge_strs: list[str] = []
        for tok in toks[:4]:
            if tok:
                edge_strs.append(tok * 2)
        for tok in toks[:4]:
            if not tok:
                continue
            for ss in seed_strs[:1]:
                if ss.startswith(tok):
                    edge_strs.append(tok + ss)
                elif ss.endswith(tok):
                    edge_strs.append(ss + tok)
                else:
                    edge_strs.append(f"{tok * 2}{ss}")
            edge_strs.append(f"{tok * 2}x")
        edge_strs.extend(["  ", ""])
        dedup_strs = list(dict.fromkeys(edge_strs))
        for base_row in base_rows[:2]:
            for sv in dedup_strs:
                row = list(base_row)
                row[idx] = sv
                tagged_rows.append((row, ("str_repeat", idx)))

    return tagged_rows


def synthesize_spec_guided_inputs(
    source_text: str,
    entry_name: str,
    normalized_spec: dict[str, Any],
    seed_inputs: list[Any],
    probe_fn: Callable[[Any], Any] | None,
    exclude_inputs: list[Any] = (),
    llm_pool: Any = None,
    model: str | None = None,
    max_keep: int = 32,
    slow_probe_threshold_s: float = 0.25,
    reject_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Deterministically synthesize disjoint check inputs for A2 and RefactorSeal (Ours).

    Combines Z3 constraint/boundary solving, AST/spec literal and nested leaf
    mutations, coupled multi-parameter/type-variant boundaries, and rule-order
    conflict probing verified via ``probe_fn`` (zero LLM calls).
    """
    _ = (llm_pool, model)  # Kept only for signature compatibility; synthesis is 100% deterministic.
    fn_node, is_bound_method = locate_entry_node(source_text, entry_name)
    sig = extract_callable_signature(fn_node, is_bound_method)
    params: list[str] = sig["params"]
    kwonly_params = {a.arg for a in fn_node.args.kwonlyargs}
    rules: list[dict[str, Any]] = list(normalized_spec.get("rules", []))

    shape, _include_kwargs = _infer_input_shape(seed_inputs, params, sig["annotations"])
    templates = _build_seed_templates(seed_inputs, params, shape)
    param_types = _infer_param_types(params, sig["annotations"], seed_inputs, shape, fn_node, rules)
    baseline = _build_baseline_args(params, sig["defaults"], param_types, seed_inputs, shape)

    forbidden_keys = {canonical_key(x) for x in seed_inputs} | {canonical_key(x) for x in exclude_inputs}
    seen_keys = set(forbidden_keys)

    branch_lines, ast_if_rules = _extract_fn_branch_lines_and_if_rules(fn_node)
    probe_rules = rules if len(rules) > 1 else (rules + ast_if_rules)

    # 1. Guard Boundary Prober (Z3 + literal/container/string + coupled multi-param + nested leaf variants)
    z3_args = _z3_boundary_witnesses(probe_rules, params, baseline, param_types) if params else []
    lit_args = (
        _literal_boundary_candidates(fn_node, probe_rules, params, baseline, param_types, seed_inputs, shape)
        if params
        else []
    )
    coupled_args = (
        _coupled_multiparam_and_type_candidates(
            fn_node,
            probe_rules,
            params,
            param_types,
            baseline,
            seed_inputs,
            shape,
            annotations=sig["annotations"],
            defaults=sig["defaults"],
        )
        if params
        else []
    )
    boundary_formatted: list[Any] = []
    seen_boundary_keys: set[str] = set(forbidden_keys)

    def _append_boundary(cand: Any) -> None:
        key = canonical_key(cand)
        if key not in seen_boundary_keys:
            seen_boundary_keys.add(key)
            boundary_formatted.append(cand)

    for cand in _template_leaf_candidates(seed_inputs, fn_node, probe_rules, params, param_types):
        _append_boundary(cand)

    # Probe truncated positional argument prefixes and boundary numeric magnitudes
    # to cover default-parameter branches and multi-order thresholds.
    for seed in seed_inputs[:6]:
        if isinstance(seed, dict) and isinstance(seed.get("args"), list):
            s_args = seed["args"]
            for k in range(len(s_args) - 1, 0, -1):
                c_pref = copy.deepcopy(seed)
                c_pref["args"] = list(s_args[:k])
                _append_boundary(c_pref)
            for idx_a, aval in enumerate(s_args[:4]):
                if isinstance(aval, (int, float)) and not isinstance(aval, bool):
                    for mag in (-2, 10, 100, 1000):
                        c_mag = copy.deepcopy(seed)
                        c_mag["args"][idx_a] = float(mag) if isinstance(aval, float) else mag
                        _append_boundary(c_mag)

    for row in z3_args + lit_args + coupled_args:
        for tmpl in templates:
            _append_boundary(
                _format_with_template(
                    row,
                    tmpl,
                    params,
                    param_types,
                    kwonly_params=kwonly_params,
                    baseline_values=baseline,
                )
            )

    # 2. Rule-Order Conflict Prober (across all templates and existing boundary pool)
    conflict_formatted = (
        _rule_order_conflict_witnesses(
            probe_rules,
            params,
            sig["defaults"],
            baseline,
            param_types,
            templates=templates,
            existing_formatted=boundary_formatted,
            avoid_keys=forbidden_keys,
            kwonly_params=kwonly_params,
        )
        if params
        else []
    )

    # 3. Refactoring-Sensitive Edge Prober (truthy/falsy, unhashable/hashable sentinels, repeated prefixes)
    rs_edge_raw = (
        _refactoring_sensitive_edge_candidates(
            fn_node,
            probe_rules,
            params,
            sig["defaults"],
            param_types,
            baseline,
            seed_inputs,
            shape,
            annotations=sig["annotations"],
        )
        if params
        else []
    )

    # Track baseline line, signature, and non-exception outcome coverage from seeds
    covered_lines: set[int] = set()
    seed_sigs: set[tuple[Any, Any]] = set()
    seed_outcomes: set[str] = set()
    target_lines = {int(r["line"]) for r in rules if isinstance(r.get("line"), int)}
    if 1 <= len(target_lines) <= 2 and branch_lines:
        target_lines |= branch_lines
    if probe_fn is not None:
        for seed in seed_inputs:
            fb = _run_probe_detailed(probe_fn, seed)
            if fb["ok"]:
                covered_lines |= fb["covered_lines"]
                seed_sigs.add((fb["return_line"], fb["exception"]))
                if not fb.get("is_exc") and fb.get("outcome_key") is not None:
                    seed_outcomes.add(str(fb["outcome_key"]))

    pool: list[dict[str, Any]] = []
    slow_probes_seen = 0
    t_probe_start = time.perf_counter()

    seed_strings: set[str] = set()

    def _collect_seed_strings(obj: Any) -> None:
        if isinstance(obj, str):
            seed_strings.add(obj)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_seed_strings(x)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str):
                    seed_strings.add(k)
                _collect_seed_strings(v)

    _collect_seed_strings(seed_inputs)

    def _cap_long_strings(obj: Any, max_len: int = 128) -> Any:
        if isinstance(obj, str):
            if len(obj) <= max_len or obj in seed_strings:
                return obj
            return obj[:max_len]
        if isinstance(obj, list):
            return [_cap_long_strings(x, max_len) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_cap_long_strings(x, max_len) for x in obj)
        if isinstance(obj, dict):
            return {
                (_cap_long_strings(k, max_len) if isinstance(k, str) else k): _cap_long_strings(v, max_len)
                for k, v in obj.items()
            }
        return obj

    rs_edge_formatted: list[Any] = []
    rs_tag_by_key: dict[str, tuple[str, int]] = {}
    for row, tag in rs_edge_raw:
        for tmpl in templates:
            cand_rs = _cap_long_strings(
                _format_with_template(
                    row,
                    tmpl,
                    params,
                    param_types,
                    kwonly_params=kwonly_params,
                    baseline_values=baseline,
                ),
                128,
            )
            rkey = canonical_key(cand_rs)
            if rkey in forbidden_keys or rkey in rs_tag_by_key:
                continue
            rs_tag_by_key[rkey] = tag
            rs_edge_formatted.append(cand_rs)

    def _register_formatted_candidates(candidates: list[Any], source_kind: str) -> None:
        nonlocal slow_probes_seen
        for raw_formatted in candidates:
            formatted = _cap_long_strings(raw_formatted, 128)
            key = canonical_key(formatted)
            if key in seen_keys:
                continue
            if slow_probes_seen >= 3 and len(pool) >= max_keep and (time.perf_counter() - t_probe_start) > 10.0:
                break
            fb = _run_probe_detailed(probe_fn, formatted)
            if not fb["ok"] or fb.get("is_temp_path"):
                continue
            if reject_fn is not None and fb.get("row") and reject_fn(fb["row"]):
                continue
            elapsed = float(fb.get("elapsed") or 0.0)
            if slow_probe_threshold_s > 0 and elapsed > slow_probe_threshold_s:
                slow_probes_seen += 1
                if slow_probes_seen > 2:
                    continue
            if probe_fn is not None:
                fb2 = _run_probe_detailed(probe_fn, formatted, use_cache=False)
                if not fb2["ok"] or (fb.get("outcome_key") is not None and fb2.get("outcome_key") != fb.get("outcome_key")):
                    continue
            seen_keys.add(key)
            lines = set(fb["covered_lines"])
            covered_lines.update(lines)
            rs_tag = rs_tag_by_key.get(key)
            pool.append(
                {
                    "input": formatted,
                    "kind": source_kind,
                    "lines": lines,
                    "sig": (fb["return_line"], fb["exception"]),
                    "exc_sig": fb.get("exc_sig"),
                    "outcome_key": fb.get("outcome_key"),
                    "is_exc": bool(fb.get("is_exc")),
                    "key": key,
                    "rs_edge": rs_tag is not None,
                    "rs_tag": rs_tag,
                }
            )

    _register_formatted_candidates(conflict_formatted, "conflict")
    _register_formatted_candidates(boundary_formatted, "boundary")
    _register_formatted_candidates(rs_edge_formatted, "boundary")

    # Greedy prioritization up to max_keep while capping exception-raising probes and reserving
    # up to 6 refactoring-sensitive boundary slots that bypass zero-coverage-gain pruning.
    max_exc_total = max(8, max_keep // 3)
    max_exc_per_sig = 2
    rs_quota = min(6, max(1, max_keep // 2)) if max_keep > 0 else 0
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    covered_by_selected: set[int] = set()
    seen_sigs: set[tuple[Any, Any]] = set(seed_sigs)
    seen_exc_sigs: set[tuple[Any, ...]] = set()
    seen_outcomes: set[str] = set(seed_outcomes)
    seen_sec_args: set[tuple[int, str]] = set()
    seen_rs_cats: set[str] = set()
    seen_rs_tags: set[tuple[str, int]] = set()
    rs_tag_counts: dict[tuple[str, int], int] = {}
    rs_selected_count = 0
    exc_total = 0
    exc_by_sig: dict[tuple[Any, ...], int] = {}

    def _sec_arg_keys(inp: Any) -> list[tuple[Any, str]]:
        keys: list[tuple[Any, str]] = []
        args_list = (
            inp.get("args")
            if (isinstance(inp, dict) and isinstance(inp.get("args"), list))
            else (list(inp) if isinstance(inp, (list, tuple)) else [])
        )
        for idx, v in enumerate(args_list[1:4], start=1):
            keys.append((idx, canonical_key(v)))
        if isinstance(inp, dict) and isinstance(inp.get("kwargs"), dict):
            for kw_k, kw_v in sorted(inp["kwargs"].items()):
                keys.append((f"kw:{kw_k}", canonical_key(kw_v)))
        return keys

    def _can_pick_with_cap(item: dict[str, Any]) -> bool:
        if not item["is_exc"]:
            return True
        cap_key = item.get("exc_sig") or item["sig"]
        return exc_total < max_exc_total and exc_by_sig.get(cap_key, 0) < max_exc_per_sig

    def _rs_tag_cap(rtag: tuple[str, int] | None) -> int:
        if rtag is None:
            return 0
        return 3 if rtag[0] == "truthy_falsy" else 2

    def _rs_tag_under_cap(item: dict[str, Any]) -> bool:
        rtag = item.get("rs_tag")
        if rtag is None:
            return True
        return rs_tag_counts.get(rtag, 0) < _rs_tag_cap(rtag)

    def _is_non_int_truthy_edge(item: dict[str, Any]) -> int:
        rtag = item.get("rs_tag")
        if not rtag or rtag[0] != "truthy_falsy":
            return 0
        unpacked = _unpack_candidate(item["input"], params, shape, defaults=sig["defaults"])
        if unpacked and rtag[1] < len(unpacked):
            val = unpacked[rtag[1]]
            return 0 if isinstance(val, (bool, int)) else 1
        return 0

    def _commit(item: dict[str, Any]) -> None:
        nonlocal exc_total, rs_selected_count
        selected.append(item)
        selected_keys.add(item["key"])
        covered_by_selected.update(item["lines"])
        seen_sigs.add(item["sig"])
        if item.get("rs_edge"):
            rtag = item.get("rs_tag")
            if rtag is not None:
                if rs_tag_counts.get(rtag, 0) < _rs_tag_cap(rtag):
                    rs_selected_count += 1
                seen_rs_cats.add(rtag[0])
                seen_rs_tags.add(rtag)
                rs_tag_counts[rtag] = rs_tag_counts.get(rtag, 0) + 1
            else:
                rs_selected_count += 1
        if item["is_exc"]:
            exc_total += 1
            cap_key = item.get("exc_sig") or item["sig"]
            exc_by_sig[cap_key] = exc_by_sig.get(cap_key, 0) + 1
            if item.get("exc_sig") is not None:
                seen_exc_sigs.add(item["exc_sig"])
        else:
            if item["outcome_key"] is not None:
                seen_outcomes.add(str(item["outcome_key"]))
            seen_sec_args.update(_sec_arg_keys(item["input"]))

    remaining = list(pool)
    while len(selected) < max_keep and remaining:
        rem_tag_avail: dict[tuple[str, int], int] = {}
        for it in remaining:
            if it.get("rs_edge") and _can_pick_with_cap(it):
                rt = it.get("rs_tag")
                if rt is not None and rs_tag_counts.get(rt, 0) < _rs_tag_cap(rt):
                    rem_tag_avail[rt] = min(_rs_tag_cap(rt) - rs_tag_counts.get(rt, 0), rem_tag_avail.get(rt, 0) + 1)
        rs_rem_eligible = sum(rem_tag_avail.values())
        rs_reserve = min(max(0, rs_quota - rs_selected_count), rs_rem_eligible)
        best_idx = -1
        best_score = (0, 0, 0, 0, 0, 0, 0)
        for idx, item in enumerate(remaining):
            if not _can_pick_with_cap(item):
                continue
            if len(selected) >= max_keep - rs_reserve and not (item.get("rs_edge") and _rs_tag_under_cap(item)):
                continue
            target_gain = len((item["lines"] & target_lines) - covered_by_selected)
            sig_gain = 1 if item["sig"] not in seen_sigs else 0
            exc_sig_gain = (
                1
                if (item["is_exc"] and item.get("exc_sig") is not None and item["exc_sig"] not in seen_exc_sigs)
                else 0
            )
            out_gain = (
                1
                if (not item["is_exc"] and item["outcome_key"] is not None and item["outcome_key"] not in seen_outcomes)
                else 0
            )
            sec_gain = 0 if item["is_exc"] else sum(1 for k in _sec_arg_keys(item["input"]) if k not in seen_sec_args)
            all_line_gain = len(item["lines"] - covered_by_selected)
            kind_prio = 1 if item["kind"] == "conflict" else 0
            score = (target_gain, sig_gain, exc_sig_gain, out_gain, all_line_gain, kind_prio, sec_gain)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0 or max(best_score[:5]) == 0:
            break
        _commit(remaining.pop(best_idx))

    # Pass 1.5: Fill up to rs_quota mandatory refactoring-sensitive boundary slots
    # (bypasses zero-coverage-gain pruning while keeping reject_fn, determinism, exclusion, and exc cap).
    while len(selected) < max_keep and rs_selected_count < rs_quota:
        best_rs_idx = -1
        best_rs_score = (-1, -1, -1, -1, -1, -1)
        for idx, item in enumerate(remaining):
            if (
                not item.get("rs_edge")
                or item["key"] in selected_keys
                or not _can_pick_with_cap(item)
                or not _rs_tag_under_cap(item)
            ):
                continue
            rtag = item.get("rs_tag")
            cat_unseen = 1 if (rtag is not None and rtag[0] not in seen_rs_cats) else 0
            tag_unseen = 1 if (rtag is not None and rtag not in seen_rs_tags) else 0
            non_int_tf = _is_non_int_truthy_edge(item)
            cov_gain = len((item["lines"] & target_lines) - covered_by_selected)
            sig_gain = 1 if item["sig"] not in seen_sigs else 0
            non_exc_prio = 1 if not item["is_exc"] else 0
            rscore = (cat_unseen, tag_unseen, non_int_tf, cov_gain, sig_gain, non_exc_prio)
            if rscore > best_rs_score:
                best_rs_score = rscore
                best_rs_idx = idx
        if best_rs_idx < 0:
            break
        _commit(remaining.pop(best_rs_idx))

    # Reserve up to 4 non-exception secondary-argument diversity slots before Pass B
    sec_budget = 0
    while len(selected) < max_keep and sec_budget < 4:
        picked_sec = None
        for idx, item in enumerate(remaining):
            if item["is_exc"] or item["key"] in selected_keys:
                continue
            if any(k not in seen_sec_args for k in _sec_arg_keys(item["input"])):
                picked_sec = remaining.pop(idx)
                break
        if picked_sec is None:
            break
        _commit(picked_sec)
        sec_budget += 1

    # Guarantee at least 1 kept input per distinct exception signature before filling remaining normal slots
    for item in list(remaining):
        if len(selected) >= max_keep or exc_total >= max_exc_total:
            break
        if item["key"] in selected_keys or not item["is_exc"]:
            continue
        esig = item.get("exc_sig")
        if esig is not None and esig not in seen_exc_sigs and _can_pick_with_cap(item):
            _commit(item)

    # Pass B: Fill remaining slots maximizing non-exception outcome diversity first
    # Sub-pass B1: unseen non-exception outcome_key round-robin across return_line signatures
    # Sub-pass B2: remaining non-exception items round-robin across signatures (conflict first)
    # Sub-pass B3: remaining exception items still under cap
    # Sub-pass B4: final fallback if non-exception candidates could not fill max_keep
    def _fill_round_robin(items_list: list[dict[str, Any]], require_novel_outcome: bool = False, respect_cap: bool = True) -> None:
        buckets: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
        for item in items_list:
            if item["key"] in selected_keys:
                continue
            if respect_cap and not _can_pick_with_cap(item):
                continue
            buckets.setdefault(item["sig"], []).append(item)
        for bucket in buckets.values():
            bucket.sort(key=lambda it: 0 if it["kind"] == "conflict" else 1)
        sigs = sorted(
            buckets.keys(),
            key=lambda s: (
                0 if any(it["kind"] == "conflict" for it in buckets[s]) else 1,
                0 if s[1] is None else 1,
                0 if s[0] is None else -int(s[0]),
            ),
        )
        while len(selected) < max_keep and sigs:
            next_sigs: list[tuple[Any, Any]] = []
            for sig_key in sigs:
                if len(selected) >= max_keep:
                    break
                bucket = buckets[sig_key]
                picked = None
                while bucket:
                    cand = bucket.pop(0)
                    if cand["key"] in selected_keys:
                        continue
                    if respect_cap and not _can_pick_with_cap(cand):
                        continue
                    if require_novel_outcome and (cand["outcome_key"] is None or cand["outcome_key"] in seen_outcomes):
                        continue
                    picked = cand
                    break
                if picked is not None:
                    _commit(picked)
                if bucket:
                    next_sigs.append(sig_key)
            sigs = next_sigs

    non_exc_remaining = [it for it in remaining if not it["is_exc"]]
    exc_remaining = [it for it in remaining if it["is_exc"]]
    _fill_round_robin(non_exc_remaining, require_novel_outcome=True, respect_cap=True)
    _fill_round_robin(non_exc_remaining, require_novel_outcome=False, respect_cap=True)
    _fill_round_robin(exc_remaining, require_novel_outcome=False, respect_cap=True)
    if len(selected) < max_keep:
        _fill_round_robin(remaining, require_novel_outcome=False, respect_cap=False)

    check_inputs = [item["input"] for item in selected]
    assert_disjoint(check_inputs, exclude_inputs, label="synthesize_spec_guided_inputs:exclude")
    assert_disjoint(check_inputs, seed_inputs, label="synthesize_spec_guided_inputs:seed")

    counts = {"boundary": 0, "conflict": 0, "model_assisted": 0}
    for item in selected:
        counts[item["kind"]] = counts.get(item["kind"], 0) + 1

    rule_cov_pct = round(100.0 * len(covered_lines & target_lines) / len(target_lines), 2) if target_lines else 100.0

    return {
        "check_inputs": check_inputs,
        "stats": {
            "boundary": counts["boundary"],
            "conflict": counts["conflict"],
            "model_assisted": 0,
            "rule_coverage_pct": rule_cov_pct,
        },
    }
