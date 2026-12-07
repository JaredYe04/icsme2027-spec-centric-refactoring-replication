import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { ROOT, readJson, readJsonl, writeJson } from './lib/paths.mjs'
import {
  loadScopedSources,
  recoverAndApprove,
  nlContractFromApproved,
  planForTask,
} from './lib/spec_agent.mjs'
import { buildCoderPrompt } from './lib/prompt_pack.mjs'
import { judgeAttempt, shouldRejectForFull } from './lib/judge.mjs'

const COMP = path.join(ROOT, 'research', 'experiments', 'component')
const PACK = path.join(COMP, 'supplement', 'pack')
const DS = path.join(COMP, 'datasets')
const OUT_DIR = path.join(ROOT, 'research', 'results', 'controlled-fair-v3')

const ARMS = ['baseline', 'doc-assisted', 'nl-contract', 'spec-context', 'checker-only', 'full']
const MODELS = [
  { id: 'deepseek', route: 'deepseek-v3.2', label: 'DeepSeek-V3.2' },
  { id: 'qwen', route: 'qwen3.5-plus', label: 'Qwen3.5-Plus' },
]
const MAX_RETRIES = 3
const SLOTS_PER_KEY = 6
const API_URL = 'https://api.provider.example/v1/chat/completions'

// Ensure strict judge executables are configured
process.env.COMPONENT_STRICT_JUDGE = '1'
if (!process.env.COMPONENT_PYTHON) process.env.COMPONENT_PYTHON = 'C:\\Python312\\python.exe'
if (!process.env.COMPONENT_GO) process.env.COMPONENT_GO = 'C:\\Program Files\\Go\\bin\\go.exe'
const jdkBin = 'C:\\Program Files\\Java\\jdk-21\\bin'
if (fs.existsSync(jdkBin) && !(process.env.PATH || '').includes(jdkBin)) {
  process.env.PATH = `${jdkBin};${process.env.PATH || ''}`
}

function loadApiKeys() {
  const keys = []
  const seen = new Set()
  const envFile = path.join(ROOT, '.env.keys')
  if (fs.existsSync(envFile)) {
    for (const line of fs.readFileSync(envFile, 'utf8').split(/\r?\n/)) {
      const m = line.match(/^\s*PROVIDER_API_KEY_[A-Z0-9_]+\s*=\s*(.+)$/)
      if (m) {
        const val = m[1].trim().replace(/^["']|["']$/g, '')
        if (val && !seen.has(val)) {
          seen.add(val)
          keys.push(val)
        }
      }
    }
  }
  if (!keys.length) throw new Error('No PROVIDER_API_KEY_* found in .env.keys')
  return keys
}

class KeyPool {
  constructor(keys, slotsPerKey) {
    this.slots = []
    for (const key of keys) {
      for (let i = 0; i < slotsPerKey; i++) this.slots.push(key)
    }
    this.waiters = []
  }
  async acquire() {
    if (this.slots.length > 0) return this.slots.shift()
    return new Promise((resolve) => this.waiters.push(resolve))
  }
  release(key) {
    if (this.waiters.length > 0) {
      const next = this.waiters.shift()
      next(key)
    } else {
      this.slots.push(key)
    }
  }
}

async function callLLM(pool, route, systemPrompt, userPrompt) {
  let lastErr = null
  for (let attempt = 0; attempt < 5; attempt++) {
    const key = await pool.acquire()
    const started = Date.now()
    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${key}`,
        },
        body: JSON.stringify({
          model: route,
          temperature: 0,
          max_tokens: 4096,
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPrompt },
          ],
        }),
        signal: AbortSignal.timeout(120_000),
      })
      const durationMs = Date.now() - started
      if (!res.ok) {
        const body = await res.text().catch(() => '')
        throw new Error(`HTTP ${res.status}: ${body.slice(0, 200)}`)
      }
      const data = await res.json()
      const content = data?.choices?.[0]?.message?.content || ''
      return { ok: true, content, durationMs }
    } catch (err) {
      lastErr = err
      await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)))
    } finally {
      pool.release(key)
    }
  }
  return { ok: false, content: '', durationMs: 0, error: String(lastErr) }
}

function isTestFile(relPath) {
  const norm = relPath.replace(/\\/g, '/').toLowerCase()
  return (
    norm.startsWith('test/') ||
    norm.includes('/test/') ||
    norm.endsWith('_test.go') ||
    norm.endsWith('test.java') ||
    norm.includes('public_test') ||
    norm.includes('hidden_test') ||
    norm.includes('differential')
  )
}

function loadEditableFiles(repoPath, scopeFiles) {
  const out = {}
  for (const rel of scopeFiles) {
    if (isTestFile(rel)) continue
    const full = path.join(repoPath, rel)
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      out[rel] = fs.readFileSync(full, 'utf8')
    }
  }
  return out
}

function parseEdits(responseText) {
  const writes = {}
  const deletes = []
  const writeRe = /<<<FILE\s+([^\r\n>]+)>>>\r?\n([\s\S]*?)<<<END>>>/g
  let m
  while ((m = writeRe.exec(responseText)) !== null) {
    const filePath = m[1].trim().replace(/\\/g, '/')
    let body = m[2]
    // Strip accidental outer markdown code fences inside <<<FILE>>> block
    const fence = body.match(/^\s*```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n```\s*$/)
    if (fence) body = fence[1] + '\n'
    writes[filePath] = body
  }
  const delRe = /<<<DELETE\s+([^\r\n>]+)>>>/g
  while ((m = delRe.exec(responseText)) !== null) {
    deletes.push(m[1].trim().replace(/\\/g, '/'))
  }
  return { writes, deletes }
}

function applyEdits(repoPath, scopeFiles, edits) {
  const allowed = new Set(scopeFiles.filter((f) => !isTestFile(f)).map((f) => f.replace(/\\/g, '/')))
  let touched = false
  for (const [rel, content] of Object.entries(edits.writes)) {
    const norm = rel.replace(/\\/g, '/')
    if (isTestFile(norm)) continue
    // Allow writing scoped files or newly created helper files inside project
    if (norm.includes('..') || path.isAbsolute(norm)) continue
    const full = path.join(repoPath, norm)
    fs.mkdirSync(path.dirname(full), { recursive: true })
    fs.writeFileSync(full, content, 'utf8')
    touched = true
  }
  for (const rel of edits.deletes) {
    const norm = rel.replace(/\\/g, '/')
    if (isTestFile(norm) || !allowed.has(norm)) continue
    const full = path.join(repoPath, norm)
    if (fs.existsSync(full)) {
      fs.rmSync(full, { force: true })
      touched = true
    }
  }
  return touched
}

function collect27HiddenTasks() {
  const realIds = new Set(
    readJson(path.join(ROOT, 'research/results/pillar2-clean/merged-real-deepseek.json'))
      .rows.filter((r) => r.taskId.endsWith(':hidden'))
      .map((r) => r.taskId)
  )
  const tmplIds = new Set(
    readJson(path.join(ROOT, 'research/results/pillar2-clean/merged-templates-deepseek.json'))
      .rows.filter((r) => r.taskId.endsWith(':hidden'))
      .map((r) => r.taskId)
  )

  const tasks = {}
  for (const p of [
    path.join(DS, 'tasks-real.jsonl'),
    path.join(DS, 'tasks-wire.jsonl'),
    path.join(DS, 'tasks-polyglot.jsonl'),
    path.join(PACK, 'real', 'tasks.jsonl'),
    path.join(PACK, 'templates', 'tasks.jsonl'),
  ]) {
    if (fs.existsSync(p)) {
      for (const t of readJsonl(p)) tasks[t.id] = t
    }
  }

  const projs = {}
  for (const p of [
    path.join(DS, 'projects-real.jsonl'),
    path.join(DS, 'projects-wire.jsonl'),
    path.join(DS, 'projects-polyglot.jsonl'),
    path.join(PACK, 'real', 'projects.jsonl'),
    path.join(PACK, 'templates', 'projects.jsonl'),
  ]) {
    if (fs.existsSync(p)) {
      for (const pr of readJsonl(p)) projs[pr.id] = pr
    }
  }

  const items = []
  for (const [cohort, ids] of [
    ['library', [...realIds].sort()],
    ['template', [...tmplIds].sort()],
  ]) {
    for (const tid of ids) {
      const task = tasks[tid]
      const proj = projs[task.projectId]
      let repoPath = proj.repoPath
      if (!path.isAbsolute(repoPath)) repoPath = path.join(ROOT, repoPath)
      if (!fs.existsSync(repoPath)) {
        const alt = path.join(PACK, cohort === 'library' ? 'real' : 'templates', 'projects', proj.id)
        if (fs.existsSync(alt)) repoPath = alt
      }
      if (!fs.existsSync(repoPath)) throw new Error(`Missing repoPath for ${tid}: ${repoPath}`)
      items.push({ cohort, task, project: { ...proj, repoPath } })
    }
  }
  return items
}

function isolatedCopy(srcDir, destDir) {
  fs.rmSync(destDir, { recursive: true, force: true })
  fs.mkdirSync(destDir, { recursive: true })
  fs.cpSync(srcDir, destDir, {
    recursive: true,
    filter: (s) => !/[\\/](\.git|node_modules|__pycache__|\.venv|dist|target|build)([\\/]|$)/.test(s),
  })
}

async function runTrial(pool, item, model, arm) {
  const { cohort, task, project } = item
  const trialFile = path.join(
    OUT_DIR,
    'trials',
    model.id,
    arm,
    `${task.id.replace(/[^a-zA-Z0-9._-]+/g, '_')}.json`
  )
  if (fs.existsSync(trialFile)) {
    return readJson(trialFile)
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ctrl-v3-'))
  try {
    isolatedCopy(project.repoPath, tmpDir)
    const workProject = { ...project, repoPath: tmpDir }
    const baselineFiles = loadScopedSources(tmpDir, task.scopeFiles)

    const usesSpec = arm === 'nl-contract' || arm === 'spec-context' || arm === 'full'
    const specStart = Date.now()
    const { recovered, contract } = recoverAndApprove(baselineFiles)
    const nlContract = nlContractFromApproved(contract)
    const plan = planForTask(recovered, task, baselineFiles)
    const specRecoveryMs = usesSpec ? Date.now() - specStart : 0

    let feedback = null
    let attempts = 0
    let retries = 0
    let coderMs = 0
    let judgeMs = 0
    let firstAttemptBehavioral = false
    let finalBehavioral = false
    let finalTestsPass = false
    let finalDifferentialFail = false
    let edited = false
    let lastError = null

    const systemPrompt = [
      'You are an automated refactoring engine.',
      'Apply the requested refactoring to the provided source files.',
      'Output ONLY the modified files and any deleted files using this exact format:',
      '<<<FILE relative/path>>>',
      '<full updated file content>',
      '<<<END>>>',
      'If a file should be deleted, output:',
      '<<<DELETE relative/path>>>',
      'Do not include markdown code fences around the file contents. Do not explain.',
    ].join('\n')

    while (attempts <= MAX_RETRIES) {
      attempts++
      // Always start each attempt from a clean baseline copy so deleted files (e.g. bits.go) are never lost across retries
      if (attempts > 1) {
        isolatedCopy(project.repoPath, tmpDir)
      }
      const basePrompt = buildCoderPrompt({
        arm,
        task,
        contract,
        nlContract,
        plan,
        docExcerpt: project.readmeExcerpt,
        feedback,
      })
      const currentFiles = loadEditableFiles(tmpDir, task.scopeFiles)
      const fileSections = Object.entries(currentFiles)
        .map(([rel, src]) => `--- FILE: ${rel} ---\n${src}`)
        .join('\n\n')
      const fullPrompt = `${basePrompt}\n\n# Baseline scoped source files\n${fileSections}`

      const llm = await callLLM(pool, model.route, systemPrompt, fullPrompt)
      coderMs += llm.durationMs
      if (!llm.ok) lastError = llm.error

      if (llm.content) {
        const edits = parseEdits(llm.content)
        applyEdits(tmpDir, task.scopeFiles, edits)
      }

      const afterFiles = loadScopedSources(tmpDir, task.scopeFiles)
      edited =
        Object.keys(baselineFiles).some((k) => baselineFiles[k] !== afterFiles[k]) ||
        Object.keys(afterFiles).some((k) => !(k in baselineFiles))

      const jStart = Date.now()
      const judgement = await judgeAttempt({
        project: workProject,
        task,
        repoRoot: tmpDir,
        baselineFiles,
        afterFiles,
        dryRun: false,
        simulate: null,
      })
      judgeMs += judgement.durationMs || Date.now() - jStart

      const behavioralOk = edited && judgement.testsPass && !judgement.differentialFail
      if (attempts === 1) firstAttemptBehavioral = behavioralOk
      finalBehavioral = behavioralOk
      finalTestsPass = judgement.testsPass
      finalDifferentialFail = judgement.differentialFail

      const budgetLeft = attempts <= MAX_RETRIES
      const testFailed = !judgement.testsPass
      const checkerRejected = (arm === 'full' || arm === 'checker-only') && shouldRejectForFull(judgement)
      const noEdit = !edited

      if (!(budgetLeft && (testFailed || checkerRejected || noEdit))) {
        break
      }

      retries++
      if (!edited) {
        feedback = 'No change detected in the scoped source files. Output updated files with <<<FILE path>>> ... <<<END>>>.'
      } else if (!judgement.testsPass) {
        feedback = `Public tests failed. Fix the patch so public tests pass.\n${(judgement.testLog || '').trim().slice(0, 800)}`
      } else if (arm === 'full') {
        const missing = (judgement.semanticDiff?.removedConditions || []).slice(0, 12)
        feedback = [
          'Your previous edit passed the public tests, but the RefactorSeal behavior checker REJECTED it because it dropped or altered original behavior on untested inputs.',
          missing.length ? `Missing recovered conditions: ${missing.join(', ')}` : '',
          (judgement.differentialLog || '').trim().slice(0, 500),
          'You MUST preserve every recovered return rule from the baseline so the refactored code matches the baseline on all inputs, even if the task mentions a shorter rule.',
        ]
          .filter(Boolean)
          .join('\n')
      } else {
        feedback = [
          'Your previous edit passed the public tests, but the differential behavior checker REJECTED it because its outputs diverged from the baseline on untested inputs.',
          (judgement.differentialLog || '').trim().slice(0, 500),
          'You MUST preserve all original input-output branches from the baseline source files so the refactored code matches the baseline on all inputs.',
        ]
          .filter(Boolean)
          .join('\n')
      }
    }

    const row = {
      cohort,
      model: model.id,
      modelLabel: model.label,
      arm,
      taskId: task.id,
      projectId: project.id,
      language: project.language,
      temperature: 0,
      edited,
      firstAttemptBehavioral,
      behavioralSuccess: finalBehavioral,
      testsPass: finalTestsPass,
      differentialFail: finalDifferentialFail,
      silentRegression: edited && finalTestsPass && finalDifferentialFail,
      attempts,
      retries,
      costs: { specRecoveryMs, coderMs, judgeMs },
      lastError,
    }
    writeJson(trialFile, row)
    return row
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true })
  }
}

function summarize(rows) {
  const out = { temperature: 0, totalRows: rows.length, models: {} }
  for (const model of MODELS) {
    const mRows = rows.filter((r) => r.model === model.id)
    const armsObj = {}
    for (const arm of ARMS) {
      const aRows = mRows.filter((r) => r.arm === arm)
      const lib = aRows.filter((r) => r.cohort === 'library')
      const tmpl = aRows.filter((r) => r.cohort === 'template')
      const n = aRows.length || 1
      const usesSpec = arm === 'nl-contract' || arm === 'spec-context' || arm === 'full'
      armsObj[arm] = {
        total: aRows.length,
        finalPass: aRows.filter((r) => r.behavioralSuccess).length,
        firstPass: aRows.filter((r) => r.firstAttemptBehavioral).length,
        testsPass: aRows.filter((r) => r.testsPass).length,
        silentRegressions: aRows.filter((r) => r.silentRegression).length,
        libraryPass: lib.filter((r) => r.behavioralSuccess).length,
        libraryTotal: lib.length,
        templatePass: tmpl.filter((r) => r.behavioralSuccess).length,
        templateTotal: tmpl.length,
        meanAttempts: +(aRows.reduce((s, r) => s + r.attempts, 0) / n).toFixed(2),
        meanRetries: +(aRows.reduce((s, r) => s + r.retries, 0) / n).toFixed(2),
        meanSpecMs: usesSpec ? +(aRows.reduce((s, r) => s + r.costs.specRecoveryMs, 0) / n).toFixed(1) : null,
        meanCoderSec: +(aRows.reduce((s, r) => s + r.costs.coderMs, 0) / n / 1000).toFixed(2),
        meanJudgeSec: +(aRows.reduce((s, r) => s + r.costs.judgeMs, 0) / n / 1000).toFixed(2),
      }
    }
    out.models[model.id] = { label: model.label, arms: armsObj }
  }
  return out
}

async function main() {
  const args = process.argv.slice(2)
  const limitIdx = args.indexOf('--limit')
  const limit = limitIdx >= 0 ? Number(args[limitIdx + 1]) : Infinity

  const keys = loadApiKeys()
  const pool = new KeyPool(keys, SLOTS_PER_KEY)
  const items = collect27HiddenTasks().slice(0, limit)
  console.log(`Loaded ${items.length} hidden tasks, ${keys.length} API keys (${keys.length * SLOTS_PER_KEY} slots).`)

  const jobs = []
  for (const model of MODELS) {
    for (const arm of ARMS) {
      for (const item of items) {
        jobs.push({ item, model, arm })
      }
    }
  }
  console.log(`Total jobs: ${jobs.length}`)

  let done = 0
  const results = new Array(jobs.length)
  const concurrency = keys.length * SLOTS_PER_KEY
  let cursor = 0

  async function worker() {
    while (true) {
      const idx = cursor++
      if (idx >= jobs.length) break
      const { item, model, arm } = jobs[idx]
      const row = await runTrial(pool, item, model, arm)
      results[idx] = row
      done++
      if (done % 24 === 0 || done === jobs.length) {
        console.log(`[${done}/${jobs.length}] ${model.id} ${arm} ${item.task.id} -> pass=${row.behavioralSuccess} att=${row.attempts}`)
      }
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => worker()))
  const summary = summarize(results)
  writeJson(path.join(OUT_DIR, 'summary-controlled-v3.json'), summary)
  console.log('\n=== SUMMARY ===')
  console.log(JSON.stringify(summary, null, 2))
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
