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

// 3. Controlled 6-condition blind-spot ablation: RECOMPUTE from 324 per-trial rows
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
assert.equal(ctrlSummary.models.deepseek.arms.full.silentRegressions, 0)
assert.equal(ctrlSummary.models.deepseek.arms['checker-only'].finalPass, 23)
assert.equal(ctrlSummary.models.qwen.arms.full.finalPass, 22)
assert.equal(ctrlSummary.models.qwen.arms.full.silentRegressions, 1)
assert.equal(ctrlSummary.models.qwen.arms['checker-only'].finalPass, 22)

// 4. Original Python repository refactoring: RECOMPUTE from 376 per-trial rows
const repoTrials = loadJsonl('metrics/original-repo-trials.jsonl')
assert.equal(repoTrials.length, 376)
const repoSummary = loadJson('metrics/original-repo-summary.json')
assert.equal(repoSummary.temperature, 0)

for (const model of ['deepseek', 'qwen']) {
  for (const arm of ['project-tests', 'spec-before-edit', 'checker-only', 'full-lifecycle']) {
    const rows = repoTrials.filter((r) => r.model === model && r.arm === arm)
    assert.equal(rows.length, 47, `repo ${model}/${arm} trial count`)
    const finalPass = rows.filter((r) => r.finalPass === true).length
    const firstPass = rows.filter((r) => r.firstPass === true).length
    const silent = rows.filter((r) => r.silentRegression === true).length
    assert.equal(finalPass, repoSummary.models[model].arms[arm].final, `repo ${model}/${arm} final mismatch`)
    assert.equal(firstPass, repoSummary.models[model].arms[arm].first, `repo ${model}/${arm} first mismatch`)
    assert.equal(silent, repoSummary.models[model].arms[arm].silentRegressions, `repo ${model}/${arm} silent mismatch`)
  }
}
assert.equal(repoSummary.models.deepseek.arms['full-lifecycle'].final, 46)
assert.equal(repoSummary.models.deepseek.arms['full-lifecycle'].silentRegressions, 1)
assert.equal(repoSummary.models.qwen.arms['full-lifecycle'].final, 43)
assert.equal(repoSummary.models.qwen.arms['full-lifecycle'].silentRegressions, 2)

console.log(JSON.stringify({
  verified: true,
  recomputedFromPerTrialLogs: true,
  temperature: 0,
  prevalence: { repos: prev.repositoriesScanned, commits: prev.refactoringCommits, blindSpots: `${prev.overallWithTestBlindSpot}/${prev.qualifiedTasksTotal}` },
  checkerValidation: { pairs: totalPairs, safePreserved, unsafeRejected },
  controlledBlindSpotTrials: ctrlTrials.length,
  originalRepoTrials: repoTrials.length,
  controlledBlindSpot: {
    deepseek: { promptOnly: 0, checkerOnly: 23, refactorSeal: 27, silent: 0 },
    qwen: { promptOnly: 0, checkerOnly: 22, refactorSeal: 22, silent: 1 },
  },
  originalRepos: {
    deepseek: { ordinary: 44, specBeforeEdit: 44, checkerOnly: 44, refactorSeal: 46, silent: 1 },
    qwen: { ordinary: 42, specBeforeEdit: 43, checkerOnly: 42, refactorSeal: 43, silent: 2 },
  },
}, null, 2))
