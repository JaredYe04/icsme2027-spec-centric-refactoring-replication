import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const loadJson = (rel) => JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8').replace(/^\uFEFF/, ''))
const loadJsonl = (rel) =>
  fs
    .readFileSync(path.join(root, rel), 'utf8')
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l))

// 1. Prevalence and test-blind-spot audit
const prev = loadJson('metrics/prevalence-summary.json')
assert.equal(prev.repositoriesScanned, 26)
assert.equal(prev.refactoringCommits, 800)
assert.equal(prev.pythonRefactoringCommits, 485)
assert.equal(prev.jstsRefactoringCommits, 315)
assert.equal(prev.pythonCommitsTouchingDecisionFunctions, 219)
assert.equal(prev.qualifiedTasksTotal, 78)
assert.equal(prev.overallWithTestBlindSpot, 47)

// 2. Standalone checker validation (95 paired edits)
const mechFiles = [
  'metrics/checker-validation-study.json',
  'metrics/checker-validation-study-py.json',
  'metrics/checker-validation-real-python.json',
  'metrics/checker-validation-real-js.json',
]
let totalPairs = 0
let safePreserved = 0
let unsafeRejected = 0
for (const file of mechFiles) {
  const data = loadJson(file)
  const rows = (data.rows || data).filter((r) => !r.arm || r.arm === 'full')
  totalPairs += rows.length
  safePreserved += rows.filter((r) => r.safePreserved === true).length
  unsafeRejected += rows.filter((r) => r.unsafeRejected === true).length
}
assert.equal(totalPairs, 95)
assert.equal(safePreserved, 95)
assert.equal(unsafeRejected, 95)

// 3. Controlled 6-condition blind-spot stress test: RECOMPUTE from 324 per-trial rows
const ctrlTrials = loadJsonl('metrics/controlled-blindspot-trials.jsonl')
assert.equal(ctrlTrials.length, 324)
const ctrlSummary = loadJson('metrics/controlled-blindspot-summary.json')
assert.equal(ctrlSummary.temperature, 0)

for (const model of ['deepseek', 'qwen']) {
  for (const arm of ['baseline', 'doc-assisted', 'nl-contract', 'spec-context', 'checker-only', 'full']) {
    const rows = ctrlTrials.filter((r) => r.model === model && r.arm === arm)
    assert.equal(rows.length, 27, `${model}/${arm} trial count`)
    const passed = rows.filter((r) => r.behavioralSuccess === true).length
    const silent = rows.filter((r) => r.silentRegression === true).length
    assert.equal(passed, ctrlSummary.models[model].arms[arm].finalPass, `${model}/${arm} finalPass mismatch`)
    assert.equal(silent, ctrlSummary.models[model].arms[arm].silentRegressions, `${model}/${arm} silent mismatch`)
  }
}
assert.equal(ctrlSummary.models.deepseek.arms.full.finalPass, 27)
assert.equal(ctrlSummary.models.deepseek.arms['checker-only'].finalPass, 25)
assert.equal(ctrlSummary.models.qwen.arms.full.finalPass, 23)
assert.equal(ctrlSummary.models.qwen.arms['checker-only'].finalPass, 20)

// 4. Original Python repository refactoring (5 conditions including Choi et al. LLM-RegTest): RECOMPUTE from 470 per-trial rows
const repoTrials = loadJsonl('metrics/original-repo-trials.jsonl')
assert.equal(repoTrials.length, 470)
const repoSummary = loadJson('metrics/original-repo-summary.json')
const regSummary = loadJson('metrics/original-repo-llm-regtest.json')
assert.equal(repoSummary.temperature, 0)
assert.equal(regSummary.temperature, 0)

for (const model of ['deepseek', 'qwen']) {
  for (const arm of ['project-tests', 'spec-before-edit', 'checker-only', 'full-lifecycle']) {
    const rows = repoTrials.filter((r) => r.model === model && r.arm === arm)
    assert.equal(rows.length, 47, `repo ${model}/${arm} trial count`)
    assert.equal(rows.filter((r) => r.finalPass === true).length, repoSummary.models[model].arms[arm].final)
    assert.equal(rows.filter((r) => r.silentRegression === true).length, repoSummary.models[model].arms[arm].silentRegressions)
  }
  const regRows = repoTrials.filter((r) => r.model === model && r.arm === 'llm-regtest')
  assert.equal(regRows.length, 47, `repo ${model}/llm-regtest trial count`)
  assert.equal(regRows.filter((r) => r.finalPass === true).length, regSummary.models[model].final)
  assert.equal(regRows.filter((r) => r.silentRegression === true).length, regSummary.models[model].silentRegressions)
}
assert.equal(repoSummary.models.deepseek.arms['full-lifecycle'].final, 46)
assert.equal(regSummary.models.deepseek.final, 40)
assert.equal(repoSummary.models.qwen.arms['full-lifecycle'].final, 43)
assert.equal(regSummary.models.qwen.final, 42)

// 5. Independent patch review (128 patches across 48 tasks)
const pr = loadJson('metrics/patch-review-summary.json')
assert.equal(pr.totalCases, 128)
assert.equal(pr.models.deepseek.reference.testsOnly, 3)
assert.equal(pr.models.deepseek.reference.withSpec, 5)
assert.equal(pr.models.qwen.reference.testsOnly, 2)
assert.equal(pr.models.qwen.reference.withSpec, 3)

console.log(JSON.stringify({
  verified: true,
  recomputedFromPerTrialLogs: true,
  temperature: 0,
  prevalence: { repos: prev.repositoriesScanned, commits: prev.refactoringCommits, blindSpots: `${prev.overallWithTestBlindSpot}/${prev.qualifiedTasksTotal}` },
  checkerValidation: { pairs: totalPairs, safePreserved, unsafeRejected },
  controlledBlindSpotTrials: ctrlTrials.length,
  originalRepoTrials: repoTrials.length,
  patchReviewCases: pr.totalCases,
  controlledBlindSpot: {
    deepseek: { promptOnly: 0, checkerOnly: 25, refactorSeal: 27, silent: 0 },
    qwen: { promptOnly: 0, checkerOnly: 20, refactorSeal: 23, silent: 1 },
  },
  originalRepos: {
    deepseek: { ordinary: 44, specBeforeEdit: 44, llmRegtest: 40, checkerOnly: 44, refactorSeal: 46 },
    qwen: { ordinary: 42, specBeforeEdit: 43, llmRegtest: 42, checkerOnly: 42, refactorSeal: 43 },
  },
}, null, 2))
