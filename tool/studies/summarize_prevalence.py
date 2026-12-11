"""Summarize real-world refactoring prevalence and test-blind-spot incidence from mined datasets."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "metrics/repo-study"
ROSTER = ROOT / "tool/studies/inrepo/spec_effect_tasks.json"
OUT = ROOT / "metrics/pillar1-prevalence-summary.json"


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    hist = read_json(RES / "formal-history-candidates.json")
    short = read_json(RES / "formal-python-shortlist.json")
    repo_short = read_json(RES / "formal-repository-shortlist.json")
    tasks = read_json(ROSTER)["tasks"]

    commits = hist["candidates"]
    py_commits = [c for c in commits if any(p.endswith(".py") for p in c["paths"])]
    jsts_commits = [c for c in commits if any(p.endswith((".js", ".ts", ".tsx", ".mjs", ".cjs")) for p in c["paths"])]
    fn_rows = short["candidates"]
    distinct_fn_commits = {(r["repo"], r["upstreamCommit"]) for r in fn_rows}
    decs = [r["beforeDecisions"] for r in fn_rows]

    hist_tasks = [t for t in tasks if t["origin"] == "historical"]
    deriv_tasks = [t for t in tasks if t["origin"] == "repository-derived"]
    hist_gap = sum(t.get("stratum", "gap") == "gap" for t in hist_tasks)
    deriv_gap = sum(t.get("stratum", "gap") == "gap" for t in deriv_tasks)

    summary = {
        "repositoriesScanned": len(hist["perRepository"]),
        "unavailableRepositories": len(hist["unavailable"]),
        "refactoringCommits": len(commits),
        "pythonRefactoringCommits": len(py_commits),
        "jstsRefactoringCommits": len(jsts_commits),
        "pythonCommitsTouchingDecisionFunctions": len(distinct_fn_commits),
        "pythonDecisionSharePct": round(100 * len(distinct_fn_commits) / len(py_commits), 1),
        "pythonRepositoriesWithDecisionFunctions": len({r["repo"] for r in fn_rows}),
        "ruleBearingFunctionsChanged": len(fn_rows),
        "changeKinds": short["counts"],
        "decisionsBeforeMin": min(decs),
        "decisionsBeforeMedian": median(decs),
        "decisionsBeforeMax": max(decs),
        "snapshotCandidateFunctions": len(repo_short["candidates"]),
        "snapshotCandidateRepositories": len(repo_short["countsByRepository"]),
        "qualifiedTasksTotal": len(tasks),
        "qualifiedRepos": len({t["repo"] for t in tasks}),
        "historicalQualifiedTasks": len(hist_tasks),
        "historicalWithTestBlindSpot": hist_gap,
        "historicalBlindSpotPct": round(100 * hist_gap / len(hist_tasks), 1),
        "repositoryDerivedQualifiedTasks": len(deriv_tasks),
        "repositoryDerivedWithTestBlindSpot": deriv_gap,
        "repositoryDerivedBlindSpotPct": round(100 * deriv_gap / len(deriv_tasks), 1),
        "overallWithTestBlindSpot": hist_gap + deriv_gap,
        "overallBlindSpotPct": round(100 * (hist_gap + deriv_gap) / len(tasks), 1),
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
