"""Unit and smoke checks for crosslang native probers, line coverage, and M_t(e)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tool.studies.crosslang.runtime_harness import (
    assert_disjoint,
    build_independent_eval_inputs,
    build_polyglot_spec,
    check_structure_polyglot,
    coverage_guided_diff_inputs,
    execute_inputs_on_source,
    open_prober,
    outcomes_equal,
    synthesize_polyglot_spec_inputs,
)


class TestCrossLangHarness(unittest.TestCase):
    def _verify_language_pipeline(
        self,
        task: dict,
        ordinary: list,
        valid_after: str,
        noop_after: str,
    ) -> None:
        spec, contract = build_polyglot_spec(task["language"], task["source"], task["entry"])
        self.assertGreaterEqual(len(spec["rules"]), 3)
        self.assertIn("Behavioral Contract", contract)

        with open_prober(task, instrument=True) as prober:
            ord_rows = [prober.probe_one(x) for x in ordinary]
            self.assertTrue(all(r["ok"] and len(r["covered_lines"]) > 0 for r in ord_rows))

            o_eval = build_independent_eval_inputs(
                task["params"], task["language"], ordinary, prober, target_count=16
            )
            self.assertGreaterEqual(len(o_eval), 16)
            assert_disjoint(ordinary, o_eval, label=f"{task['language']}:ord_vs_eval")

            b3 = coverage_guided_diff_inputs(
                seed_inputs=ordinary,
                probe_fn=prober.probe_one,
                exclude_inputs=o_eval,
                max_keep=24,
            )
            self.assertGreater(len(b3["check_inputs"]), 0)
            assert_disjoint(b3["check_inputs"], o_eval, label=f"{task['language']}:b3_vs_eval")

            rs = synthesize_polyglot_spec_inputs(
                task, spec, ordinary, prober.probe_one, exclude_inputs=o_eval, max_keep=24
            )
            self.assertGreater(len(rs["check_inputs"]), 0)
            assert_disjoint(rs["check_inputs"], o_eval, label=f"{task['language']}:rs_vs_eval")

        # Verify uninstrumented execution matches instrumented on ordinary
        uninst = execute_inputs_on_source(task, task["source"], ordinary, instrument=False)
        for u, ins in zip(uninst, ord_rows):
            self.assertTrue(outcomes_equal(u["outcome"], ins["outcome"]))

        # Verify structural check M_t(e)
        ok_good, reason_good = check_structure_polyglot(
            task["language"], task["source"], valid_after, task["entry"], "guard_clauses"
        )
        self.assertTrue(ok_good, reason_good)
        ok_noop, _ = check_structure_polyglot(
            task["language"], task["source"], noop_after, task["entry"], "guard_clauses"
        )
        self.assertFalse(ok_noop)
        # Verify depth-unchanged edit is rejected for guard_clauses
        if "shallow_after" in task:
            ok_shallow, reason_shallow = check_structure_polyglot(
                task["language"], task["source"], task["shallow_after"], task["entry"], "guard_clauses"
            )
            self.assertFalse(ok_shallow)
            self.assertIn("ifNestingDepth", reason_shallow)

    def test_loop_if_nesting_depth_excludes_loops(self) -> None:
        import ast
        from tool.studies.crosslang.runtime_harness import compute_python_if_nesting_depth
        src = (
            "def flat_loop(items: list[int]) -> int:\n"
            "    total = 0\n"
            "    for x in items:\n"
            "        if x < 0:\n"
            "            continue\n"
            "        if x > 10:\n"
            "            total += 10\n"
            "        else:\n"
            "            total += x\n"
            "    return total\n"
        )
        fn = ast.parse(src).body[0]
        self.assertEqual(compute_python_if_nesting_depth(fn), 1)

    def test_python_pipeline(self) -> None:
        src = (
            "def classify(x: int, flag: bool) -> str:\n"
            "    if x < 0:\n"
            "        return 'neg'\n"
            "    else:\n"
            "        if flag:\n"
            "            if x > 10:\n"
            "                return 'big_flag'\n"
            "            return 'small_flag'\n"
            "        else:\n"
            "            if x == 0:\n"
            "                return 'zero'\n"
            "            return 'pos'\n"
        )
        after = (
            "def classify(x: int, flag: bool) -> str:\n"
            "    if x < 0:\n"
            "        return 'neg'\n"
            "    if flag and x > 10:\n"
            "        return 'big_flag'\n"
            "    if flag:\n"
            "        return 'small_flag'\n"
            "    if x == 0:\n"
            "        return 'zero'\n"
            "    return 'pos'\n"
        )
        shallow = (
            "def classify(x: int, flag: bool) -> str:\n"
            "    if x < 0:\n"
            "        return 'neg'\n"
            "    else:\n"
            "        if flag:\n"
            "            if x > 10:\n"
            "                return 'big_flag'\n"
            "            return 'small_flag'\n"
            "        else:\n"
            "            if x == 0:\n"
            "                return 'zero'\n"
            "            return 'pos_val'\n"
        )
        task = {
            "language": "python",
            "entry": "classify",
            "source": src,
            "shallow_after": shallow,
            "params": [{"name": "x", "type": "int"}, {"name": "flag", "type": "bool"}],
        }
        self._verify_language_pipeline(task, [[-1, False], [15, True], [0, False]], after, src)

    def test_typescript_pipeline(self) -> None:
        src = (
            "function classify(x: number, flag: boolean): string {\n"
            "  if (x < 0) {\n"
            "    return 'neg';\n"
            "  } else {\n"
            "    if (flag) {\n"
            "      if (x > 10) {\n"
            "        return 'big_flag';\n"
            "      }\n"
            "      return 'small_flag';\n"
            "    } else if (x === 0) {\n"
            "      return 'zero';\n"
            "    }\n"
            "  }\n"
            "  return 'pos';\n"
            "}\n"
        )
        after = (
            "function classify(x: number, flag: boolean): string {\n"
            "  if (x < 0) return 'neg';\n"
            "  if (flag && x > 10) return 'big_flag';\n"
            "  if (flag) return 'small_flag';\n"
            "  if (x === 0) return 'zero';\n"
            "  return 'pos';\n"
            "}\n"
        )
        task = {
            "language": "typescript",
            "entry": "classify",
            "source": src,
            "params": [{"name": "x", "type": "int"}, {"name": "flag", "type": "bool"}],
        }
        self._verify_language_pipeline(task, [[-1, False], [15, True], [0, False]], after, src)

    def test_java_pipeline(self) -> None:
        src = (
            "public class Solution {\n"
            "    public static String classify(int x, boolean flag) {\n"
            "        if (x < 0) {\n"
            "            return \"neg\";\n"
            "        } else {\n"
            "            if (flag) {\n"
            "                if (x > 10) {\n"
            "                    return \"big_flag\";\n"
            "                }\n"
            "                return \"small_flag\";\n"
            "            } else if (x == 0) {\n"
            "                return \"zero\";\n"
            "            }\n"
            "        }\n"
            "        return \"pos\";\n"
            "    }\n"
            "}\n"
        )
        after = (
            "public class Solution {\n"
            "    public static String classify(int x, boolean flag) {\n"
            "        if (x < 0) return \"neg\";\n"
            "        if (flag && x > 10) return \"big_flag\";\n"
            "        if (flag) return \"small_flag\";\n"
            "        if (x == 0) return \"zero\";\n"
            "        return \"pos\";\n"
            "    }\n"
            "}\n"
        )
        task = {
            "language": "java",
            "entry": "Solution.classify",
            "source": src,
            "params": [
                {"name": "x", "type": "int", "javaType": "int"},
                {"name": "flag", "type": "bool", "javaType": "boolean"},
            ],
            "returnType": "String",
        }
        self._verify_language_pipeline(task, [[-1, False], [15, True], [0, False]], after, src)

    def test_go_pipeline(self) -> None:
        src = (
            "package target\n\n"
            "func Classify(x int, flag bool) string {\n"
            "\tif x < 0 {\n"
            "\t\treturn \"neg\"\n"
            "\t} else {\n"
            "\t\tif flag {\n"
            "\t\t\tif x > 10 {\n"
            "\t\t\t\treturn \"big_flag\"\n"
            "\t\t\t}\n"
            "\t\t\treturn \"small_flag\"\n"
            "\t\t} else if x == 0 {\n"
            "\t\t\treturn \"zero\"\n"
            "\t\t}\n"
            "\t}\n"
            "\treturn \"pos\"\n"
            "}\n"
        )
        after = (
            "package target\n\n"
            "func Classify(x int, flag bool) string {\n"
            "\tif x < 0 {\n"
            "\t\treturn \"neg\"\n"
            "\t}\n"
            "\tif flag && x > 10 {\n"
            "\t\treturn \"big_flag\"\n"
            "\t}\n"
            "\tif flag {\n"
            "\t\treturn \"small_flag\"\n"
            "\t}\n"
            "\tif x == 0 {\n"
            "\t\treturn \"zero\"\n"
            "\t}\n"
            "\treturn \"pos\"\n"
            "}\n"
        )
        task = {
            "language": "go",
            "entry": "Classify",
            "source": src,
            "params": [
                {"name": "x", "type": "int", "goType": "int"},
                {"name": "flag", "type": "bool", "goType": "bool"},
            ],
            "returnType": "string",
            "hasError": False,
        }
        self._verify_language_pipeline(task, [[-1, False], [15, True], [0, False]], after, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
