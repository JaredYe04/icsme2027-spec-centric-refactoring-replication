// Run from package root: node scripts/verify_baseline.mjs
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (rel) => JSON.parse(readFileSync(path.join(root, rel), "utf8"));

const tier3 = read("metrics/tier3-real.json");
const base = read("metrics/paper-baseline.json");

const approx = (a, b, tol = 0.002) => Math.abs(a - b) <= tol;

const checks = [
  () => approx(tier3.H1_behavioralSuccessRates.full, 58 / 59),
  () => approx(tier3.H1_behavioralSuccessRates["code-only"], 44 / 59),
  () => approx(tier3.H1_behavioralSuccessRates["spec-context"], 48 / 59),
  () => tier3.H4_testPassButHiddenBreak.cases === 11,
  () => tier3.H4_testPassButHiddenBreak.fullRejected === 11,
  () => approx(tier3.H2_behavioralGap.highStructuralGap, 0.25),
  () => tier3.H5_costTotals.specRecoveryMs === 9725,
  () => base.tier3_real_libraries.libraries === 59,
  () => base.tier2_controlled_labs.tasks === 40,
  () => base.tier1_mechanism.tasks === 95,
];

let failed = 0;
for (const [i, fn] of checks.entries()) {
  try {
    if (!fn()) {
      console.error(`FAIL check ${i + 1}`);
      failed++;
    }
  } catch (e) {
    console.error(`FAIL check ${i + 1}:`, e.message);
    failed++;
  }
}

if (failed) {
  process.exitCode = 1;
  console.error(`${failed} check(s) failed`);
} else {
  console.log("OK: headline equalities match paper-baseline and tier3-real.json");
}