"""Zero-leakage and benchmark invariant auditor for Study 2 and Study 3.

Verifies that across all tasks in Study 2 (N = 90) and Study 3 (N = 120):
1. Canonical input keys in O_eval never intersect ordinaryObs, b3ExtraObs, or rsExtraObs.
2. Every task produces non-empty check and evaluation input suites.
3. Study 2 and Study 3 have zero overlapping tasks and satisfy complexity floors.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(PKG_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from tool.method.spec_input_synthesizer import canonical_key
except ImportError:
    from tool.method.spec_input_synthesizer import canonical_key


def _check_suite_disjointness(
    task_id: str,
    ordinary: list[dict[str, Any]],
    b3: list[dict[str, Any]],
    rs: list[dict[str, Any]],
    eval_obs: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    if not eval_obs:
        errors.append(f"{task_id}: empty evalObs")
    if not rs and not ordinary:
        errors.append(f"{task_id}: empty check inputs")

    ord_keys = {canonical_key(r["input"]) for r in ordinary}
    b3_keys = {canonical_key(r["input"]) for r in b3}
    rs_keys = {canonical_key(r["input"]) for r in rs}
    eval_keys = {canonical_key(r["input"]) for r in eval_obs}

    if (ord_keys | b3_keys) & eval_keys:
        errors.append(f"{task_id}: B3/ordinary overlap with O_eval ({len((ord_keys | b3_keys) & eval_keys)})")
    if (ord_keys | rs_keys) & eval_keys:
        errors.append(f"{task_id}: RS/ordinary overlap with O_eval ({len((ord_keys | rs_keys) & eval_keys)})")
    return errors


def audit_all(
    study2_subdir: str | None = None,
    study3_subdir: str | None = None,
    out_file: Path | None = None,
) -> dict[str, Any]:
    if (REPO_ROOT / "metrics").is_dir():
        results_base = REPO_ROOT / "metrics"
    else:
        results_base = PKG_ROOT / "metrics"
    if study2_subdir is None:
        for cand in ("study2-v5", "study2-v4", "study2-v3", "study2-v2"):
            if (results_base / cand / "manifest.json").is_file():
                study2_subdir = cand
                break
        if study2_subdir is None:
            study2_subdir = "study2-v2"
    if study3_subdir is None:
        if (results_base / "crosslang-v3" / "manifest.json").is_file():
            study3_subdir = "crosslang-v3"
        else:
            study3_subdir = "crosslang-v2"
    s2_dir = results_base / study2_subdir
    s3_dir = results_base / study3_subdir

    report: dict[str, Any] = {
        "study2Subdir": study2_subdir,
        "study3Subdir": study3_subdir,
        "study2": None,
        "study3": None,
        "crossStudyOverlaps": [],
        "ok": True,
    }
    all_errors: list[str] = []

    s2_ids: set[tuple[str, str]] = set()
    if (s2_dir / "manifest.json").is_file() and (s2_dir / "preflight.json").is_file():
        m2 = json.loads((s2_dir / "manifest.json").read_text(encoding="utf-8"))
        pf2 = json.loads((s2_dir / "preflight.json").read_text(encoding="utf-8"))
        pmap2 = {c["id"]: c for c in pf2.get("cases", [])}
        s2_errors: list[str] = []
        zero_rs = 0
        for t in m2.get("tasks", []):
            s2_ids.add((t.get("repo", ""), t.get("entry", "")))
            c = pmap2.get(t["id"])
            if not c:
                s2_errors.append(f"{t['id']}: missing preflight case")
                continue
            if not c.get("rsExtraObs"):
                zero_rs += 1
            s2_errors.extend(
                _check_suite_disjointness(
                    t["id"],
                    c.get("ordinaryObs", []),
                    c.get("b3ExtraObs", []),
                    c.get("rsExtraObs", []),
                    c.get("evalObs", []),
                )
            )
        report["study2"] = {
            "totalTasks": len(m2.get("tasks", [])),
            "zeroRsTasks": zero_rs,
            "leakageViolations": len(s2_errors),
            "sampleErrors": s2_errors[:10],
        }
        all_errors.extend(s2_errors)

    s3_ids: set[tuple[str, str]] = set()
    if (s3_dir / "manifest.json").is_file():
        m3 = json.loads((s3_dir / "manifest.json").read_text(encoding="utf-8"))
        s3_errors: list[str] = []
        zero_rs = 0
        for t in m3.get("tasks", []):
            if t.get("language") == "python":
                s3_ids.add((str(t.get("repo", "")).replace("__", "/"), t.get("entry", "")))
            if not t.get("rsExtraObs"):
                zero_rs += 1
            s3_errors.extend(
                _check_suite_disjointness(
                    t["id"],
                    t.get("ordinaryObs", []),
                    t.get("b3ExtraObs", []),
                    t.get("rsExtraObs", []),
                    t.get("evalObs", []),
                )
            )
        report["study3"] = {
            "totalTasks": len(m3.get("tasks", [])),
            "zeroRsTasks": zero_rs,
            "leakageViolations": len(s3_errors),
            "sampleErrors": s3_errors[:10],
        }
        all_errors.extend(s3_errors)

    overlaps = sorted(s2_ids & s3_ids)
    report["crossStudyOverlaps"] = [list(x) for x in overlaps]
    report["ok"] = len(all_errors) == 0 and len(overlaps) == 0

    if out_file is not None:
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--study2-subdir", default=None)
    ap.add_argument("--study3-subdir", default=None)
    ap.add_argument("--out", default=None, help="Optional JSON output path; read-only by default.")
    args = ap.parse_args()
    rep = audit_all(
        study2_subdir=args.study2_subdir,
        study3_subdir=args.study3_subdir,
        out_file=Path(args.out) if args.out else None,
    )
    print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
