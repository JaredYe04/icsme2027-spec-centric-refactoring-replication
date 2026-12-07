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

// 3. Controlled multi-language evaluation (1,390 runs)
const ctrl = load('metrics/controlled-summary.json')
assert.equal(ctrl.real.deepseek.full.passed, 79)
assert.equal(ctrl.real.deepseek.full.evaluable, 79)
assert.equal(ctrl.real.deepseek['code-only'].passed, 66)
assert.equal(ctrl.real.qwen.full.passed, 79)
assert.equal(ctrl.real.qwen['code-only'].passed, 74)
assert.equal(ctrl.templates.deepseek.full.passed, 60)
assert.equal(ctrl.templates.deepseek.full.evaluable, 60)
assert.equal(ctrl.templates.deepseek['code-only'].passed, 49)
assert.equal(ctrl.templates.qwen.full.passed, 60)
assert.equal(ctrl.templates.qwen['code-only'].passed, 58)

// Verify per-run JSON row counts match 1,390 total runs
const runFiles = [
  ['metrics/controlled-library-deepseek.json', 395],
  ['metrics/controlled-library-qwen.json', 395],
  ['metrics/controlled-templates-deepseek.json', 300],
  ['metrics/controlled-templates-qwen.json', 300],
]
let totalRuns = 0
for (const [file, expected] of runFiles) {
  const data = load(file)
  const rows = data.rows || data
  assert.equal(rows.length, expected, `Unexpected row count in ${file}`)
  totalRuns += rows.length
}
assert.equal(totalRuns, 1390)

// 4. Original Python repository refactoring (47 tasks across 20 repos, 4 conditions)
const repo = load('metrics/original-repo-summary.json')
assert.equal(repo.models.deepseek.arms['project-tests'].final, 42)
assert.equal(repo.models.deepseek.arms['project-tests'].silentRegressions, 4)
assert.equal(repo.models.deepseek.arms['spec-before-edit'].final, 47)
assert.equal(repo.models.deepseek.arms['checker-only'].final, 44)
assert.equal(repo.models.deepseek.arms['checker-only'].silentRegressions, 1)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].final, 46)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].first, 43)
assert.equal(repo.models.deepseek.arms['full-lifecycle'].silentRegressions, 0)
assert.equal(repo.models.qwen.arms['project-tests'].final, 40)
assert.equal(repo.models.qwen.arms['project-tests'].silentRegressions, 6)
assert.equal(repo.models.qwen.arms['spec-before-edit'].final, 38)
assert.equal(repo.models.qwen.arms['checker-only'].final, 44)
assert.equal(repo.models.qwen.arms['checker-only'].silentRegressions, 3)
assert.equal(repo.models.qwen.arms['full-lifecycle'].final, 43)
assert.equal(repo.models.qwen.arms['full-lifecycle'].first, 40)
assert.equal(repo.models.qwen.arms['full-lifecycle'].silentRegressions, 3)

console.log(JSON.stringify({
  verified: true,
  prevalence: { repos: prev.repositoriesScanned, commits: prev.refactoringCommits, blindSpots: `${prev.overallWithTestBlindSpot}/${prev.qualifiedTasksTotal}` },
  checkerValidation: { pairs: totalPairs, safePreserved, unsafeRejected },
  controlledRuns: totalRuns,
  originalRepos: {
    deepseek: { ordinary: 42, specBeforeEdit: 47, checkerOnly: 44, refactorSeal: 46, refactorSealFirst: 43 },
    qwen: { ordinary: 40, specBeforeEdit: 38, checkerOnly: 44, refactorSeal: 43, refactorSealFirst: 40 },
  },
}, null, 2))
