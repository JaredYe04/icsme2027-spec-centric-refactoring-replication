import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const load = (rel) => JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8').replace(/^\uFEFF/, ''))

// 1. Prevalence and test-blind-spot audit
const prev = load('metrics/prevalence-summary.json')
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
  const data = load(file)
  const rows = (data.rows || data).filter((r) => !r.arm || r.arm === 'full')
  totalPairs += rows.length
  safePreserved += rows.filter((r) => r.safePreserved === true).length
  unsafeRejected += rows.filter((r) => r.unsafeRejected === true).length
}
assert.equal(totalPairs, 95)
assert.equal(safePreserved, 95)
assert.equal(unsafeRejected, 95)

// 3. Controlled 6-condition blind-spot ablation (T=0, 27 tasks x 6 arms x 2 models = 324 runs)
const ctrl = load('metrics/controlled-blindspot-summary.json')
assert.equal(ctrl.temperature, 0)
assert.equal(ctrl.totalRows, 324)
for (const arm of ['baseline', 'doc-assisted', 'nl-contract', 'spec-context']) {
  assert.equal(ctrl.models.deepseek.arms[arm].finalPass, 0)
  assert.equal(ctrl.models.qwen.arms[arm].finalPass, 0)
}
assert.equal(ctrl.models.deepseek.arms['checker-only'].finalPass, 23)
assert.equal(ctrl.models.deepseek.arms.full.finalPass, 27)
assert.equal(ctrl.models.deepseek.arms.full.silentRegressions, 0)
assert.equal(ctrl.models.qwen.arms['checker-only'].finalPass, 22)
assert.equal(ctrl.models.qwen.arms.full.finalPass, 22)
assert.equal(ctrl.models.qwen.arms.full.silentRegressions, 1)

// 4. Original Python repository refactoring (T=0, 47 tasks across 20 repos, 4 conditions = 376 runs)
const repo = load('metrics/original-repo-summary.json')
assert.equal(repo.temperature, 0)
assert.equal(repo.models.deepseek.arms['project-tests'].final, 44)
assert.equal(repo.models.deepseek.arms['project-tests'].silentRegressions, 2)
assert.equal(repo.models.deepseek.arms['spec-before-edit'].final, 44)
assert.equal(repo.models.deepseek.arms['spec-before-edit'].silentRegressions, 1)
assert.equal(repo.models.deepseek.arms['checker-only'].final, 44)
assert.equal(repo.models.deepseek.arms['checker-only'].silentRegressions, 2)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].final, 46)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].first, 41)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].silentRegressions, 1)
assert.equal(repo.models.qwen.arms['project-tests'].final, 42)
assert.equal(repo.models.qwen.arms['project-tests'].silentRegressions, 5)
assert.equal(repo.models.qwen.arms['spec-before-edit'].final, 43)
assert.equal(repo.models.qwen.arms['spec-before-edit'].silentRegressions, 4)
assert.equal(repo.models.qwen.arms['checker-only'].final, 42)
assert.equal(repo.models.qwen.arms['checker-only'].silentRegressions, 2)
assert.equal(repo.models.qwen.arms['full-lifecycle'].final, 43)
assert.equal(repo.models.qwen.arms['full-lifecycle'].first, 39)
assert.equal(repo.models.qwen.arms['full-lifecycle'].silentRegressions, 2)

console.log(JSON.stringify({
  verified: true,
  temperature: 0,
  prevalence: { repos: prev.repositoriesScanned, commits: prev.refactoringCommits, blindSpots: `${prev.overallWithTestBlindSpot}/${prev.qualifiedTasksTotal}` },
  checkerValidation: { pairs: totalPairs, safePreserved, unsafeRejected },
  controlledBlindSpotRuns: ctrl.totalRows,
  controlledBlindSpot: {
    deepseek: { promptOnly: 0, checkerOnly: 23, refactorSeal: 27, silent: 0 },
    qwen: { promptOnly: 0, checkerOnly: 22, refactorSeal: 22, silent: 1 },
  },
  originalRepos: {
    deepseek: { ordinary: 44, specBeforeEdit: 44, checkerOnly: 44, refactorSeal: 46, silent: 1 },
    qwen: { ordinary: 42, specBeforeEdit: 43, checkerOnly: 42, refactorSeal: 43, silent: 2 },
  },
}, null, 2))
