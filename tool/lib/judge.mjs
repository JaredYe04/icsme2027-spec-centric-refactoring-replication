import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { readJson } from './paths.mjs'
import { compareSemantics } from './spec_agent.mjs'
import { evaluateDifferential } from './differential.mjs'

const protocol = readJson(path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'protocol.json'))

function testInvocation(cwd, command) {
  if (process.env.COMPONENT_STRICT_JUDGE !== '1') return [command, [], true]
  if (command === 'npm test') {
    const scripts = readJson(path.join(cwd, 'package.json')).scripts
    if (scripts?.pretest || scripts?.posttest || !/^node test\/[\w.-]+\.js$/.test(scripts?.test || '')) {
      throw new Error('Unsupported npm test lifecycle in frozen project')
    }
    return testInvocation(cwd, scripts.test)
  }
  const script = command.match(/^(python|node) (test\/[\w.-]+\.(?:py|js))$/)
  if (script) {
    if (!fs.existsSync(path.join(cwd, script[2]))) throw new Error('Test script missing: ' + script[2])
    const exe = script[1] === 'node' ? process.execPath : process.env.COMPONENT_PYTHON
    if (!exe || !path.isAbsolute(exe)) throw new Error('Absolute Python executable required')
    return [exe, script[1] === 'node' ? [script[2]] : ['-B', script[2]], false]
  }
  const go = command.match(/^(?:go|"[^"]*[\\/]go\.exe") test -count=1 -run (TestPublic|TestHidden) \.$/i)
  if (go) {
    const exe = process.env.COMPONENT_GO
    if (!exe || !path.isAbsolute(exe)) throw new Error('Absolute Go executable required')
    if (!fs.existsSync(path.join(cwd, 'go.mod')) || !fs.readdirSync(cwd).some((n) => n.endsWith('_test.go'))) {
      throw new Error('Go test harness missing')
    }
    return [exe, ['test', '-count=1', '-run', go[1], '.'], false]
  }
  throw new Error('Unknown frozen test command: ' + command)
}

function runCommand(cwd, command, timeoutMs) {
  return new Promise((resolve) => {
    const started = Date.now()
    const [exe, args, shell] = testInvocation(cwd, command)
    const env = Object.fromEntries(Object.entries(process.env).filter(([key]) =>
      !/^(PROVIDER_API_(RUN_KEY|KEY_)|ANTHROPIC_(AUTH_TOKEN|API_KEY))/i.test(key)))
    const child = spawn(exe, args, { cwd, shell, env, windowsHide: true })
    let stdout = ''
    let stderr = ''
    child.stdout.on('data', (d) => {
      stdout += d.toString()
    })
    child.stderr.on('data', (d) => {
      stderr += d.toString()
    })
    const timer = setTimeout(() => {
      child.kill('SIGTERM')
      resolve({ ok: false, timeout: true, durationMs: Date.now() - started, stdout, stderr })
    }, timeoutMs)
    child.on('error', (error) => {
      clearTimeout(timer)
      resolve({ ok: false, launchError: error.code || error.name, stdout, stderr })
    })
    child.on('close', (code, signal) => {
      clearTimeout(timer)
      resolve({ ok: code === 0, exitCode: code, signal, durationMs: Date.now() - started, stdout, stderr })
    })
  })
}

function requireTestExecution(result, kind) {
  if (process.env.COMPONENT_STRICT_JUDGE !== '1') return
  if (result.launchError || result.timeout || result.signal || !Number.isInteger(result.exitCode) ||
      [126, 127, 9009].includes(result.exitCode) ||
      /can't open file|\(no tests to run\)|\[no test files\]/i.test(result.stdout + '\n' + result.stderr)) {
    throw new Error(kind + ' judge infrastructure failure: ' +
      (result.launchError || (result.timeout && 'timeout') || result.signal || ('exit ' + result.exitCode)) +
      '\n' + (result.stderr || result.stdout).slice(0, 1500))
  }
}

export async function judgeAttempt({ project, task, repoRoot, baselineFiles, afterFiles, dryRun, simulate }) {
  const started = Date.now()
  if (dryRun || simulate) {
    const mode = simulate || (dryRun ? 'pass' : null)
    return {
      testsPass: mode !== 'fail-tests',
      semanticBreak: mode === 'semantic-break',
      differentialFail: mode === 'differential-fail',
      semanticDiff: { semanticBreak: mode === 'semantic-break', removed: [], kept: [] },
      testLog: simulate ? `simulated:${mode}` : 'dry-run:pass',
      durationMs: Date.now() - started,
    }
  }

  let testsPass = true
  let testLog = ''
  if (protocol.judge?.runProjectTests && project.testCommand) {
    const result = await runCommand(repoRoot, project.testCommand, protocol.testTimeoutMs || 600_000)
    requireTestExecution(result, 'Public')
    testsPass = result.ok
    testLog = [result.stdout, result.stderr].join('\n').slice(0, 20_000)
  }

  const diff = compareSemantics(baselineFiles, afterFiles)
  const semanticBreak = Boolean(diff.semanticBreak)

  let differentialFail = false
  let differentialLog = ''
  let differentialDetail = { failed: [], unchecked: [] }
  if (project.differentialCommand) {
    const hidden = await runCommand(repoRoot, project.differentialCommand, protocol.testTimeoutMs || 600_000)
    requireTestExecution(hidden, 'Hidden')
    differentialFail = !hidden.ok
    differentialLog = [hidden.stdout, hidden.stderr].join('\n').slice(0, 20_000)
    differentialDetail = { failed: hidden.ok ? [] : [{ id: 'differential-command', reason: 'exit' }], unchecked: [] }
  }
  if (protocol.judge?.differentialCases && task.differentialCases?.length) {
    const diff = evaluateDifferential(afterFiles, task.differentialCases)
    differentialFail = diff.differentialFail
    differentialDetail = { failed: diff.failed, unchecked: diff.unchecked }
  }

  return {
    testsPass,
    semanticBreak,
    differentialFail,
    semanticDiff: diff,
    differential: differentialDetail,
    testLog,
    differentialLog,
    durationMs: Date.now() - started,
  }
}

export function successForArm(arm, judgement) {
  const testsOk = judgement.testsPass
  const semOk = !judgement.semanticBreak
  if (arm === 'full') return testsOk && !judgement.differentialFail
  return testsOk
}

export function shouldRejectForFull(judgement) {
  return !judgement.testsPass || judgement.differentialFail
}