// Artifact-local baseline builder. Run from package root:
//   node scripts/build_paper_baseline.mjs
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (rel) => JSON.parse(readFileSync(path.join(root, rel), "utf8"));
const round = (x, d = 3) => (x == null ? null : Number(x.toFixed(d)));

const labs = read("metrics/tier2-labs-js.json");
const poly = read("metrics/tier2-labs-polyglot.json");
const real = read("metrics/tier3-real.json");
const tier1 = read("metrics/tier1-summary.json");

const n2a = 10,
  n2b = 30,
  n2 = n2a + n2b;
const combine = (a, b) => (n2a * a + n2b * b) / n2;

const tier2 = {
  tasks: n2,
  languages: { javascript: 10, python: 10, java: 10, go: 10 },
  completedRates: Object.fromEntries(
    Object.keys(labs.H1_successRates).map((k) => [
      k,
      round(combine(labs.H1_successRates[k], poly.H1_successRates[k])),
    ]),
  ),
  behavioralSuccessRates: Object.fromEntries(
    Object.keys(labs.H1_behavioralSuccessRates).map((k) => [
      k,
      round(combine(labs.H1_behavioralSuccessRates[k], poly.H1_behavioralSuccessRates[k])),
    ]),
  ),
  H4: {
    cases: labs.H4_testPassButHiddenBreak.cases + poly.H4_testPassButHiddenBreak.cases,
    fullRejected:
      labs.H4_testPassButHiddenBreak.fullRejected + poly.H4_testPassButHiddenBreak.fullRejected,
  },
  H5: {
    complexMeanRetries: {
      full: round(poly.H5_complexOffset.complexMeanRetries.full),
      "code-only": round(poly.H5_complexOffset.complexMeanRetries["code-only"]),
    },
  },
};

const baseline = {
  generatedAt: new Date().toISOString(),
  tier1_mechanism: tier1,
  tier2_controlled_labs: {
    ...tier2,
    sources: {
      javascriptLabs: "metrics/tier2-labs-js.json",
      crossLanguageLabs: "metrics/tier2-labs-polyglot.json",
    },
    role: "controlled multi-file benchmark; replicates tier-3 comparison under fixed budgets",
  },
  tier3_real_libraries: {
    file: "metrics/tier3-real.json",
    libraries: 59,
    runs: 295,
    languages: { python: 34, go: 9, javascript: 8, java: 7, typescript: 1 },
    completedRates: Object.fromEntries(
      Object.entries(real.H1_successRates).map(([k, v]) => [k, round(v)]),
    ),
    behavioralSuccessRates: Object.fromEntries(
      Object.entries(real.H1_behavioralSuccessRates).map(([k, v]) => [k, round(v)]),
    ),
    behavioralSuccessCounts: Object.fromEntries(
      Object.entries(real.H1_behavioralSuccessRates).map(([k, v]) => [k, Math.round(v * 59)]),
    ),
    H1_gap_vs_best_baseline: round(real.H1_gap_vs_best_baseline),
    H2_behavioralGap: {
      highStructuralGap: round(real.H2_behavioralGap.highStructuralGap),
      lowStructuralGap: round(real.H2_behavioralGap.lowStructuralGap),
    },
    H4: {
      cases: real.H4_testPassButHiddenBreak.cases,
      fullRejected: real.H4_testPassButHiddenBreak.fullRejected,
    },
    H5: {
      complexMeanRetries: Object.fromEntries(
        Object.entries(real.H5_complexOffset.complexMeanRetries).map(([k, v]) => [k, round(v)]),
      ),
      complexMeanFailedTestAttempts: Object.fromEntries(
        Object.entries(real.H5_complexOffset.complexMeanFailedTestAttempts).map(([k, v]) => [
          k,
          round(v),
        ]),
      ),
      specRecoverySecondsTotal: round(real.H5_complexOffset.specRecoveryMs / 1000, 1),
      coderSecondsTotal: round(real.H5_complexOffset.coderMs / 1000, 0),
    },
    wallClock: "about 4 h 38 min on 10 lanes",
    failedTasksAccounted:
      "one simple full-arm task (mistune) left the target unmodified and is recorded as not accepted",
    role: "primary external-validity evidence",
  },
};

const out = path.join(root, "metrics", "paper-baseline.json");
writeFileSync(out, JSON.stringify(baseline, null, 2) + "\n");
console.log("wrote", path.relative(root, out));