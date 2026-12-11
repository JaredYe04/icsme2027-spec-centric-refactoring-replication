import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const load = (rel) => JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8').replace(/^\uFEFF/, ''))

const LEAK_RE = /([A-Za-z]:\\\\Users\\\\|[A-Za-z]:\/Users\/|\.edu\.cn|github\.com\/[^/\s]+\/spec-refactor|Bearer\s+[A-Za-z0-9._-]{16,}|sk-[A-Za-z0-9]{20,}|BEGIN\s+(?:RSA|EC|OPENSSH|PRIVATE)\s+KEY)/i

function listDataFiles(dir, { excludeDirs = [] } = {}) {
  const out = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (excludeDirs.includes(entry.name)) continue
      out.push(...listDataFiles(path.join(dir, entry.name), { excludeDirs }))
    } else if (entry.isFile() && (entry.name.endsWith('.json') || entry.name.endsWith('.jsonl'))) {
      out.push(path.join(dir, entry.name))
    }
  }
  return out
}

// 0. Zero internal leaks & zero missing trials across metrics/
const allMetricFiles = listDataFiles(path.join(root, 'metrics'))
for (const filePath of allMetricFiles) {
  const rel = path.relative(root, filePath)
  assert.equal(LEAK_RE.test(rel), false, `Leak in metric path: ${rel}`)
  const text = fs.readFileSync(filePath, 'utf8')
  const match = text.match(LEAK_RE)
  assert.equal(match, null, `Leak in metric file ${rel}: ${match?.[0]}`)
}

const study2bTrialFiles = listDataFiles(path.join(root, 'metrics/study2-v5/trials-v5-det'), {
  excludeDirs: ['_shared_a1', '_prompt_cache'],
})
assert.equal(study2bTrialFiles.length, 1080, 'Expected 1,080 Study 2B trial files (90 x 6 x 2)')

const study3TrialFiles = listDataFiles(path.join(root, 'metrics/crosslang-v3/trials'), {
  excludeDirs: ['_shared_a1', '_prompt_cache'],
})
assert.equal(study3TrialFiles.length, 960, 'Expected 960 Study 3 trial files (120 x 4 x 2)')

// 1. Study 1: Prevalence, test blind spots, and zero-LLM checker validation
const prev = load('metrics/study1-prevalence-summary.json')
assert.equal(prev.repositoriesScanned, 26)
assert.equal(prev.refactoringCommits, 800)
assert.equal(prev.python.refactoringCommits, 485)
assert.equal(prev.jsts.refactoringCommits, 315)
assert.equal(prev.combined.commitsTouchingDecisionFunctions, 372)
assert.equal(prev.combined.decisionSharePct, 46.5)
assert.equal(prev.combined.ruleBearingFunctionsChanged, 677)
assert.equal(prev.combined.changeKinds.extraction, 139)
assert.equal(prev.combined.changeKinds.rewrite, 538)
assert.equal(prev.snapshotAndTaskQualification.qualifiedTasksTotal, 78)
assert.equal(prev.snapshotAndTaskQualification.overallWithTestBlindSpot, 47)
assert.equal(prev.snapshotAndTaskQualification.overallBlindSpotPct, 60.3)

const chk = load('metrics/study1-checker-validation.json')
assert.equal(chk.llmCallsUsed, 0)
assert.equal(chk.overall.totalPairs, 128)
assert.equal(chk.overall.safePairs, 64)
assert.equal(chk.overall.buggyPairs, 64)
assert.equal(chk.overall.TP, 64)
assert.equal(chk.overall.TN, 64)
assert.equal(chk.overall.FP, 0)
assert.equal(chk.overall.FN, 0)
assert.equal(chk.overall.precision, 1.0)
assert.equal(chk.overall.recall, 1.0)
assert.equal(chk.overall.f1, 1.0)
assert.equal(chk.overall.falsePositiveRatePct, 0.0)
for (const lang of ['python', 'jsts', 'java', 'go']) {
  assert.equal(chk.byLanguage[lang].totalPairs, 32)
  assert.equal(chk.byLanguage[lang].TP, 16)
  assert.equal(chk.byLanguage[lang].TN, 16)
  assert.equal(chk.byLanguage[lang].FP, 0)
  assert.equal(chk.byLanguage[lang].FN, 0)
}

// 2. Unified Route-A Summary (Timings + Study 1 + Study 2A + Study 2B + Study 3)
const stats = load('metrics/final-stats-route-a.json')
assert.equal(stats.timings.study2SpecRecoveryMs.mean, 29.84)
assert.equal(stats.timings.study3SpecRecoveryMs.mean, 559.11)
assert.equal(stats.study1.prevalence.refactoringCommits, 800)
assert.equal(stats.study1.blindSpots.overallWithTestBlindSpot, 47)
assert.equal(stats.study1.checkerValidation.overall.totalPairs, 128)

// 2A. Study 2A: Escaping-Regression Detection Benchmark (90 tasks, 148 escaping mutants, 318 equiv across 76 LLM tasks)
const s2a = stats.study2a
const s2aRaw = load('metrics/study2a-detection/summary.json')
assert.equal(s2a.taskCount, 90)
assert.equal(s2aRaw.taskCount, 90)
assert.equal(s2a.overall.candidatesGenerated, 1136)
assert.equal(s2a.overall.totalNonEquivalentMutants, 508)
assert.equal(s2a.overall.caughtByNativePt, 186)
assert.equal(s2a.overall.caughtBySmokePt, 174)
assert.equal(s2a.overall.caughtByPt, 360)
assert.equal(s2a.overall.escapingPtMutants, 148)
assert.equal(s2a.overall.verifiedEquivalentRefactorings, 318)
assert.equal(s2a.equivalentVerification.fprBreakdown.ast_equivalent.count, 177)
assert.equal(s2a.equivalentVerification.fprBreakdown.llm_first_try_pass.count, 141)
assert.equal(s2a.equivalentVerification.llmFirstTryUniqueTasks, 76)

const det = s2a.overall.detectors
assert.deepEqual(
  {
    tp: det.b3ExtraObs.tp,
    fn: det.b3ExtraObs.fn,
    fp: det.b3ExtraObs.fp,
    tn: det.b3ExtraObs.tn,
    tprPct: det.b3ExtraObs.tprPct,
    fprPct: det.b3ExtraObs.fprPct,
    f1Pct: det.b3ExtraObs.f1Pct,
    llmCalls: det.b3ExtraObs.llmCalls,
  },
  { tp: 63, fn: 85, fp: 0, tn: 318, tprPct: 42.57, fprPct: 0.0, f1Pct: 59.72, llmCalls: 0 },
)

assert.deepEqual(
  {
    tp: det.covFuzzExtraObs.tp,
    fn: det.covFuzzExtraObs.fn,
    fp: det.covFuzzExtraObs.fp,
    tn: det.covFuzzExtraObs.tn,
    tprPct: det.covFuzzExtraObs.tprPct,
    fprPct: det.covFuzzExtraObs.fprPct,
    f1Pct: det.covFuzzExtraObs.f1Pct,
    llmCalls: det.covFuzzExtraObs.llmCalls,
  },
  { tp: 87, fn: 61, fp: 0, tn: 318, tprPct: 58.78, fprPct: 0.0, f1Pct: 74.04, llmCalls: 0 },
)

const dsDet = det['llmTestGen(deepseek-v4.1-flash)']
assert.deepEqual(
  {
    tp: dsDet.tp,
    fn: dsDet.fn,
    fp: dsDet.fp,
    tn: dsDet.tn,
    tprPct: dsDet.tprPct,
    fprPct: dsDet.fprPct,
    f1Pct: dsDet.f1Pct,
    llmCalls: dsDet.llmCalls,
  },
  { tp: 107, fn: 41, fp: 2, tn: 316, tprPct: 72.3, fprPct: 0.63, f1Pct: 83.27, llmCalls: 90 },
)

const qwDet = det['llmTestGen(qwen-3.8-flash-next)']
assert.deepEqual(
  {
    tp: qwDet.tp,
    fn: qwDet.fn,
    fp: qwDet.fp,
    tn: qwDet.tn,
    tprPct: qwDet.tprPct,
    fprPct: qwDet.fprPct,
    f1Pct: qwDet.f1Pct,
    llmCalls: qwDet.llmCalls,
  },
  { tp: 100, fn: 48, fp: 2, tn: 316, tprPct: 67.57, fprPct: 0.63, f1Pct: 80.0, llmCalls: 90 },
)

assert.deepEqual(
  {
    tp: det.rsExtraObs.tp,
    fn: det.rsExtraObs.fn,
    fp: det.rsExtraObs.fp,
    tn: det.rsExtraObs.tn,
    tprPct: det.rsExtraObs.tprPct,
    fprPct: det.rsExtraObs.fprPct,
    precisionPct: det.rsExtraObs.precisionPct,
    f1Pct: det.rsExtraObs.f1Pct,
    llmCalls: det.rsExtraObs.llmCalls,
    meanSynthesisMs: det.rsExtraObs.meanSynthesisMs,
  },
  {
    tp: 122,
    fn: 26,
    fp: 0,
    tn: 318,
    tprPct: 82.43,
    fprPct: 0.0,
    precisionPct: 100.0,
    f1Pct: 90.37,
    llmCalls: 0,
    meanSynthesisMs: 9818.82,
  },
)

assert.equal(s2a.overall.mcnemar.rs_vs_b3.rsOnlyKills, 61)
assert.equal(s2a.overall.mcnemar.rs_vs_b3.otherOnlyKills, 2)
assert.ok(s2a.overall.mcnemar.rs_vs_b3.pValue < 1e-10)
assert.equal(s2a.overall.mcnemar.rs_vs_cov.rsOnlyKills, 40)
assert.equal(s2a.overall.mcnemar.rs_vs_cov.otherOnlyKills, 5)
assert.ok(s2a.overall.mcnemar.rs_vs_cov.pValueHolm < 1e-6)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_deepseek_v4_1_flash.rsOnlyKills, 27)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_deepseek_v4_1_flash.otherOnlyKills, 12)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_deepseek_v4_1_flash.pValueHolm, 0.0237027)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_qwen_3_8_flash_next.rsOnlyKills, 31)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_qwen_3_8_flash_next.otherOnlyKills, 9)
assert.equal(s2a.overall.mcnemar.rs_vs_llmTestGen_qwen_3_8_flash_next.pValueHolm, 0.0013591)
assert.equal(s2a.byCohort.full.escapingPtMutants, 91)
assert.equal(s2a.byCohort.full.detectors.rsExtraObs.tp, 80)
assert.equal(s2a.byCohort.smoke.escapingPtMutants, 57)
assert.equal(s2a.byCohort.smoke.detectors.rsExtraObs.tp, 42)
assert.equal(s2a.byMutantFamily.dispatch_fallback.escapingPtMutants, 47)
assert.equal(s2a.byMutantFamily.branch_boundary.escapingPtMutants, 42)
assert.equal(s2a.byMutantFamily.guard_negation.escapingPtMutants, 23)
assert.equal(s2a.byMutantFamily.default_return_value.escapingPtMutants, 36)
assert.equal(s2a.realAttempt1SilentRegressions.count, 18)
assert.equal(s2a.realAttempt1SilentRegressions.rsKills, 4)
assert.equal(s2a.realAttempt1SilentRegressions.covFuzzKills, 1)
assert.equal(s2a.realAttempt1SilentRegressions.uniqueTaskSummary.uniqueTasks, 8)
assert.equal(s2a.realAttempt1SilentRegressions.uniqueTaskSummary.rsKills, 4)

// Study 2A task funnel & offline mutant gate sanity checks
const funnel = load('metrics/study2-v5/funnel.json')
assert.equal(funnel.finalCounts.totalTasks, 90)
assert.equal(funnel.finalCounts.categories.consolidate_dispatch, 32)
assert.equal(funnel.finalCounts.categories.flatten_nested_conditionals, 28)
assert.equal(funnel.finalCounts.categories.extract_decision_helper, 30)
assert.equal(funnel.finalCounts.testRegimes.full, 45)
assert.equal(funnel.finalCounts.testRegimes.smoke, 45)

const omg = load('metrics/study2-v5/offline-mutant-gate.json')
assert.equal(omg.llmCallsUsed, 0)
assert.equal(omg.overall.survivingMutants, 88)
assert.equal(omg.overall.b3Kills, 28)
assert.equal(omg.overall.rsKills, 67)

// 2B. Study 2B: In-Repository Python End-to-End (1,080 paired trials)
assert.equal(stats.study2b.totalTrialFiles, 1080)
const ds2M = stats.study2b.models['DeepSeek V4.1 Flash']
const ds2 = ds2M.overall
assert.equal(ds2.ordinary.n, 90)
assert.equal(ds2.ordinary.truePass, 73)
assert.equal(ds2.ordinary.silentRegressions, 7)
assert.equal(ds2['testgen-loop'].truePass, 76)
assert.equal(ds2['testgen-loop'].meanTestGenCalls, 1.0)
assert.equal(ds2['testgen-loop'].meanCalls, 2.944)
assert.equal(ds2['spec-before-edit'].truePass, 76)
assert.equal(ds2['spec-before-edit'].silentRegressions, 6)
assert.equal(ds2['diff-check-only'].truePass, 78)
assert.equal(ds2['diff-check-only'].overfitToXf, 4)
assert.equal(ds2['refactorseal-no-rule-fb'].truePass, 78)
assert.equal(ds2.refactorseal.truePass, 79)
assert.equal(ds2.refactorseal.passRatePct, 87.78)
assert.equal(ds2.refactorseal.silentRegressions, 6)
assert.equal(ds2.refactorseal.overfitToXf, 5)
assert.equal(ds2M.byCohort.full.refactorseal.truePass, 42)
assert.equal(ds2M.byCohort.full.refactorseal.silentRegressions, 3)
assert.equal(ds2M.byCohort.smoke.refactorseal.truePass, 37)

const qw2M = stats.study2b.models['Qwen 3.8 Flash Next']
const qw2 = qw2M.overall
assert.equal(qw2.ordinary.n, 90)
assert.equal(qw2.ordinary.truePass, 67)
assert.equal(qw2.ordinary.silentRegressions, 9)
assert.equal(qw2['testgen-loop'].truePass, 68)
assert.equal(qw2['testgen-loop'].meanTestGenCalls, 1.0)
assert.equal(qw2['testgen-loop'].meanCalls, 3.044)
assert.equal(qw2['spec-before-edit'].truePass, 70)
assert.equal(qw2['diff-check-only'].truePass, 69)
assert.equal(qw2['diff-check-only'].overfitToXf, 6)
assert.equal(qw2['refactorseal-no-rule-fb'].truePass, 70)
assert.equal(qw2.refactorseal.truePass, 73)
assert.equal(qw2.refactorseal.passRatePct, 81.11)
assert.equal(qw2.refactorseal.silentRegressions, 8)
assert.equal(qw2.refactorseal.overfitToXf, 7)
assert.equal(qw2M.byCohort.full.refactorseal.truePass, 39)
assert.equal(qw2M.byCohort.smoke.refactorseal.truePass, 34)

const p2b = stats.study2b.pooled.overall
assert.equal(p2b.ordinary.truePass, 140)
assert.equal(p2b['testgen-loop'].truePass, 144)
assert.equal(p2b['testgen-loop'].meanCalls, 2.994)
assert.equal(p2b['spec-before-edit'].truePass, 146)
assert.equal(p2b['diff-check-only'].truePass, 147)
assert.equal(p2b['refactorseal-no-rule-fb'].truePass, 148)
assert.equal(p2b.refactorseal.truePass, 152)
assert.equal(p2b.refactorseal.passRatePct, 84.44)
assert.equal(p2b.refactorseal.silentRegressions, 14)
assert.equal(stats.study2b.pooled.byCohort.full.refactorseal.truePass, 81)
assert.equal(stats.study2b.pooled.byCohort.full.refactorseal.passRatePct, 90.0)
assert.equal(stats.study2b.pooled.byCohort.smoke.refactorseal.truePass, 71)
assert.equal(stats.study2b.pooled.byCategory.consolidate_dispatch.refactorseal.truePass, 44)
assert.equal(stats.study2b.pooled.byCategory.consolidate_dispatch.refactorseal.passRatePct, 68.75)
assert.equal(stats.study2b.pooled.taskLevelTests.rs_vs_ordinary.truePass.tasksN, 90)
assert.equal(stats.study2b.pooled.taskLevelTests.rs_vs_ordinary.truePass.rsBetterTasks, 18)
assert.equal(stats.study2b.pooled.taskLevelTests.rs_vs_ordinary.truePass.otherBetterTasks, 10)
assert.equal(stats.study2b.pooled.taskLevelTests.rs_vs_ordinary.truePass.wilcoxonPValue, 0.05563652)

// Representative Study 2B live paired cases
const s2bCase1Base = 'metrics/study2-v5/trials-v5-det/qwen-3.8-flash-next/r0/s2-pygments-brainfucklexer-analyse-text-a3c5d6'
assert.equal(load(`${s2bCase1Base}/refactorseal.json`).truePass, true)
assert.equal(load(`${s2bCase1Base}/refactorseal.json`).silentRegression, false)
assert.equal(load(`${s2bCase1Base}/refactorseal.json`).attemptsUsed, 2)
for (const arm of ['ordinary', 'testgen-loop', 'spec-before-edit', 'diff-check-only', 'refactorseal-no-rule-fb']) {
  assert.equal(load(`${s2bCase1Base}/${arm}.json`).truePass, false, `Expected ${arm} failure on s2-pygments-brainfucklexer-analyse-text-a3c5d6`)
}

const s2bCase2Ds = 'metrics/study2-v5/trials-v5-det/deepseek-v4.1-flash/r0/rb10a-attrs-determine-attrs-eq-order'
const s2bCase2Qw = 'metrics/study2-v5/trials-v5-det/qwen-3.8-flash-next/r0/rb10a-attrs-determine-attrs-eq-order'
assert.equal(load(`${s2bCase2Ds}/refactorseal.json`).truePass, true)
assert.equal(load(`${s2bCase2Ds}/refactorseal.json`).attemptsUsed, 3)
assert.equal(load(`${s2bCase2Ds}/refactorseal-no-rule-fb.json`).truePass, false)
assert.equal(load(`${s2bCase2Ds}/refactorseal-no-rule-fb.json`).silentRegression, true)
assert.equal(load(`${s2bCase2Qw}/refactorseal.json`).truePass, true)
assert.equal(load(`${s2bCase2Qw}/refactorseal.json`).attemptsUsed, 4)
for (const arm of ['ordinary', 'spec-before-edit', 'diff-check-only', 'refactorseal-no-rule-fb']) {
  assert.equal(load(`${s2bCase2Ds}/${arm}.json`).truePass, false, `Expected DS ${arm} failure on rb10a-attrs-determine-attrs-eq-order`)
  assert.equal(load(`${s2bCase2Qw}/${arm}.json`).truePass, false, `Expected QW ${arm} failure on rb10a-attrs-determine-attrs-eq-order`)
}

// 3. Study 3: Cross-Language Generalization (960 deterministic 0-flip trials)
assert.equal(stats.study3.totalTrialFiles, 960)
const preflight3 = load('metrics/crosslang-v3/preflight.json')
assert.equal(preflight3.verifiedTasks, 120)
assert.equal(preflight3.zeroLeakageVerified, true)

const s3Raw = load('metrics/crosslang-v3/summary.json')
for (const mName of ['DeepSeek V4.1 Flash', 'Qwen 3.8 Flash Next']) {
  for (const arm of ['ordinary', 'spec-before-edit', 'diff-check-only', 'refactorseal']) {
    assert.equal(
      s3Raw.models[mName].overall[arm].truePass,
      stats.study3.models[mName].overall[arm].truePass,
      `crosslang-v3/summary.json mismatch for ${mName} ${arm}`,
    )
  }
}

const ds3M = stats.study3.models['DeepSeek V4.1 Flash']
const ds3 = ds3M.overall
assert.equal(ds3.ordinary.n, 120)
assert.equal(ds3.ordinary.truePass, 100)
assert.equal(ds3.ordinary.passRatePct, 83.33)
assert.equal(ds3['spec-before-edit'].truePass, 106)
assert.equal(ds3['spec-before-edit'].passRatePct, 88.33)
assert.equal(ds3['diff-check-only'].truePass, 106)
assert.equal(ds3['diff-check-only'].passRatePct, 88.33)
assert.equal(ds3.refactorseal.truePass, 109)
assert.equal(ds3.refactorseal.passRatePct, 90.83)
assert.equal(ds3.refactorseal.silentRegressions, 5)
assert.equal(ds3.refactorseal.overfitToXf, 3)
assert.equal(ds3.refactorseal.meanCalls, 1.733)
assert.equal(ds3.refactorseal.meanTotalS, 23.01)
assert.equal(ds3M.byGroup.python.refactorseal.truePass, 27)
assert.equal(ds3M.byGroup.jsts.refactorseal.truePass, 25)
assert.equal(ds3M.byGroup.java.refactorseal.truePass, 29)
assert.equal(ds3M.byGroup.go.refactorseal.truePass, 28)
assert.equal(ds3M.mcnemar.rs_vs_ordinary.truePass.pValue, 0.04904175)
assert.equal(ds3M.mcnemar.rs_vs_ordinary.truePass.pValueHolm, 0.14712525)

const qw3M = stats.study3.models['Qwen 3.8 Flash Next']
const qw3 = qw3M.overall
assert.equal(qw3.ordinary.n, 120)
assert.equal(qw3.ordinary.truePass, 94)
assert.equal(qw3.ordinary.passRatePct, 78.33)
assert.equal(qw3['spec-before-edit'].truePass, 101)
assert.equal(qw3['spec-before-edit'].passRatePct, 84.17)
assert.equal(qw3['diff-check-only'].truePass, 98)
assert.equal(qw3['diff-check-only'].passRatePct, 81.67)
assert.equal(qw3.refactorseal.truePass, 104)
assert.equal(qw3.refactorseal.passRatePct, 86.67)
assert.equal(qw3.refactorseal.silentRegressions, 6)
assert.equal(qw3.refactorseal.overfitToXf, 4)
assert.equal(qw3.refactorseal.meanCalls, 1.767)
assert.equal(qw3.refactorseal.meanTotalS, 15.17)
assert.equal(qw3M.byGroup.python.refactorseal.truePass, 27)
assert.equal(qw3M.byGroup.jsts.refactorseal.truePass, 21)
assert.equal(qw3M.byGroup.java.refactorseal.truePass, 29)
assert.equal(qw3M.byGroup.go.refactorseal.truePass, 27)
assert.equal(qw3M.mcnemar.rs_vs_ordinary.truePass.pValue, 0.04138947)
assert.equal(qw3M.mcnemar.rs_vs_ordinary.truePass.pValueHolm, 0.12416841)

const p3 = stats.study3.pooled.overall
assert.equal(p3.ordinary.truePass, 194)
assert.equal(p3.ordinary.passRatePct, 80.83)
assert.equal(p3.ordinary.silentRegressions, 25)
assert.equal(p3['diff-check-only'].truePass, 204)
assert.equal(p3['diff-check-only'].passRatePct, 85.0)
assert.equal(p3['spec-before-edit'].truePass, 207)
assert.equal(p3['spec-before-edit'].passRatePct, 86.25)
assert.equal(p3.refactorseal.truePass, 213)
assert.equal(p3.refactorseal.passRatePct, 88.75)
assert.equal(p3.refactorseal.firstTryPass, 132)
assert.equal(p3.refactorseal.silentRegressions, 11)
assert.equal(p3.refactorseal.overfitToXf, 7)
assert.equal(p3.refactorseal.meanCalls, 1.75)
assert.equal(p3.refactorseal.meanTotalS, 19.09)
assert.equal(stats.study3.pooled.byLanguage.python.refactorseal.truePass, 54)
assert.equal(stats.study3.pooled.byLanguage.jsts.refactorseal.truePass, 46)
assert.equal(stats.study3.pooled.byLanguage.java.refactorseal.truePass, 58)
assert.equal(stats.study3.pooled.byLanguage.go.refactorseal.truePass, 55)
assert.equal(stats.study3.pooled.mcnemar.rs_vs_ordinary.truePass.pValue, 0.00256321)
assert.equal(stats.study3.pooled.mcnemar.rs_vs_ordinary.truePass.pValueHolm, 0.00768963)
assert.equal(stats.study3.pooled.mcnemar.rs_vs_ordinary.silentRegressionReduction.pValue, 0.00434351)
assert.equal(stats.study3.pooled.mcnemar.rs_vs_ordinary.silentRegressionReduction.pValueHolm, 0.01303053)

const t3 = stats.study3.pooled.taskLevelTests.rs_vs_ordinary
assert.equal(t3.truePass.tasksN, 120)
assert.equal(t3.truePass.rsBetterTasks, 24)
assert.equal(t3.truePass.otherBetterTasks, 6)
assert.equal(t3.truePass.signPValueHolm, 0.00429273)
assert.equal(t3.truePass.wilcoxonPValueHolm, 0.00786417)
assert.equal(t3.silentRegressionReduction.tasksN, 120)
assert.equal(t3.silentRegressionReduction.rsBetterTasks, 18)
assert.equal(t3.silentRegressionReduction.otherBetterTasks, 4)
assert.equal(t3.silentRegressionReduction.signPValueHolm, 0.01303053)
assert.equal(t3.silentRegressionReduction.wilcoxonPValueHolm, 0.00904305)

// Representative Study 3 paired case #4 (jackson-databind _parseOctet, Qwen)
const s3Case4Spec = load('metrics/crosslang-v3/trials/qwen-3.8-flash-next/java_15_FasterXML__jackson-databind___parseOctet/spec-before-edit.json')
const s3Case4Rs = load('metrics/crosslang-v3/trials/qwen-3.8-flash-next/java_15_FasterXML__jackson-databind___parseOctet/refactorseal.json')
assert.equal(s3Case4Spec.task, 'java_15_FasterXML__jackson-databind___parseOctet')
assert.equal(s3Case4Spec.truePass, false)
assert.equal(s3Case4Spec.silentRegression, true)
assert.equal(s3Case4Rs.truePass, true)
assert.equal(s3Case4Rs.silentRegression, false)
assert.equal(s3Case4Rs.attemptsUsed, 3)

console.log(JSON.stringify({
  verified: true,
  leaks: 0,
  metricFilesChecked: allMetricFiles.length,
  study1: { repos: 26, commits: 800, blindSpots: '47/78', checkerPairs: 128 },
  study2a: {
    tasks: 90,
    escapingMutants: 148,
    verifiedEquivalent: 318,
    llmNegativeUniqueTasks: 76,
    archivedSrUniqueTasks: 8,
    archivedSrUniqueRsKills: 4,
    tp: {
      b3ExtraObs: det.b3ExtraObs.tp,
      covFuzzExtraObs: det.covFuzzExtraObs.tp,
      llmTestGenDeepSeek: dsDet.tp,
      llmTestGenQwen: qwDet.tp,
      rsExtraObs: det.rsExtraObs.tp,
    },
  },
  study2bTrials: study2bTrialFiles.length,
  study3Trials: study3TrialFiles.length,
  study2bTruePass: {
    deepseek: ds2.refactorseal.truePass,
    qwen: qw2.refactorseal.truePass,
    pooled: p2b.refactorseal.truePass,
    fullSuitePooled: stats.study2b.pooled.byCohort.full.refactorseal.truePass,
    dispatchPooled: stats.study2b.pooled.byCategory.consolidate_dispatch.refactorseal.truePass,
  },
  study3TruePass: {
    deepseek: ds3.refactorseal.truePass,
    qwen: qw3.refactorseal.truePass,
    pooled: p3.refactorseal.truePass,
  },
}, null, 2))
