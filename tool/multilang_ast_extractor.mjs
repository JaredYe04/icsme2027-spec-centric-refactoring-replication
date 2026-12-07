import fs from 'node:fs'
import path from 'node:path'
import { recoverProject, approveContract, planRefactor, semanticDiff } from '../../../method/lifecycle.mjs'

function walkSources(dir, prefix, files) {
  if (!fs.existsSync(dir)) return
  for (const name of fs.readdirSync(dir)) {
    const full = path.join(dir, name)
    const rel = `${prefix}${name}`
    if (fs.statSync(full).isDirectory()) walkSources(full, `${rel}/`, files)
    else if (/\.(js|mjs|py|java|go|rs|cs|php|rb)$/.test(name)) {
      const source = fs.readFileSync(full, 'utf8')
      if (source.length > 400_000) throw new Error(`scope file too large: ${rel}`)
      files[rel] = source
    }
  }
}

export function loadScopedSources(repoRoot, scopeFiles) {
  const files = {}
  walkSources(path.join(repoRoot, 'src'), 'src/', files)
  for (const rel of scopeFiles) {
    const full = path.join(repoRoot, rel)
    if (!fs.existsSync(full)) continue
    const source = fs.readFileSync(full, 'utf8')
    if (source.length > 400_000) throw new Error(`scope file too large: ${rel}`)
    files[rel.replace(/\\/g, '/')] = source
  }
  return files
}

export function recoverAndApprove(files) {
  const recovered = recoverProject(files)
  const contract = approveContract(recovered)
  return { recovered, contract }
}

export function nlContractFromApproved(contract) {
  const lines = ['Behavior that must be preserved after refactoring:']
  for (const item of contract.approved) {
    const cond = item.condition ?? '(default path)'
    lines.push(`- In process ${item.process}, when ${cond}, the observable result must stay the same as before.`)
  }
  for (const id of contract.unknown) {
    lines.push(`- Obligation ${id} is unknown; do not rely on undocumented behavior.`)
  }
  return lines.join('\n')
}

function rememberRule(rules, seen, condition, result) {
  const normalized = String(condition).replace(/\s+/g, '').replace(/self\./g, '')
  if (!normalized || normalized === 'true' || normalized === 'false' || !/state/i.test(normalized)) return
  const key = `${normalized}->${result}`
  if (seen.has(key)) return
  seen.add(key)
  rules.push({ condition: normalized, result })
}

/** Return rules recovered from comparisons, in source order, across the lab languages. */
export function recoverReturnRules(files) {
  const rules = []
  const seen = new Set()
  const patterns = [
    {
      re: /if\s*\(([^)]*)\)\s*return\s+(['"])(block|allow|closed|sent)\2/g,
      pick: (match) => [match[1], match[3]],
    },
    {
      re: /if\s*\(\s*state\.equals\(\s*(['"])([^'"]+)\1\s*\)\s*\)\s*return\s+(['"])(block|allow|closed|sent)\3/g,
      pick: (match) => [`state.equals("${match[2]}")`, match[4]],
    },
    {
      re: /if\s+([^:\n]+):\s*\n\s*return\s+(['"])(block|allow|closed|sent)\2/g,
      pick: (match) => [match[1], match[3]],
    },
    {
      re: /if\s+([^{]+)\{\s*\n\s*return\s+"(block|allow|closed|sent)"/g,
      pick: (match) => [match[1], match[2]],
    },
  ]
  for (const source of Object.values(files)) {
    for (const { re, pick } of patterns) {
      re.lastIndex = 0
      let match
      while ((match = re.exec(source))) {
        const [condition, result] = pick(match)
        rememberRule(rules, seen, condition, result)
      }
    }
  }
  return rules
}

function pushLiteral(rules, seen, param, value, result) {
  if (!/^[A-Za-z_][\w]*$/.test(param)) return
  if (!value || !result || value.length > 90 || result.length > 90) return
  const condition = `${param}==${value}`
  const key = `${condition}->${result}`
  if (seen.has(key)) return
  seen.add(key)
  rules.push({ condition, result, param, value })
}

/** Equality-to-literal return rules, including ones whose parameter is not named state. */
export function recoverLiteralRules(files) {
  const rules = []
  const seen = new Set()
  const qv = `(['"])([^'"\\n]{1,80})\\2`
  const qr = `(['"])([^'"\\n]{1,80})\\4`
  const patterns = [
    {
      re: new RegExp(`if\\s+([A-Za-z_][\\w]*)\\s*==\\s*${qv}\\s*:\\s*(?:\\n\\s*)?return\\s+${qr}`, 'g'),
      pick: (match) => [match[1], `${match[2]}${match[3]}${match[2]}`, `${match[4]}${match[5]}${match[4]}`],
    },
    {
      re: new RegExp(`if\\s*\\(\\s*([A-Za-z_][\\w]*)\\.equals\\(\\s*${qv}\\s*\\)\\s*\\)\\s*return\\s+${qr}`, 'g'),
      pick: (match) => [match[1], `${match[2]}${match[3]}${match[2]}`, `${match[4]}${match[5]}${match[4]}`],
    },
    {
      re: new RegExp(`if\\s*\\(?\\s*([A-Za-z_][\\w]*)\\s*===?\\s*${qv}\\s*\\)?\\s*\\{?\\s*(?:\\n\\s*)?return\\s+${qr}`, 'g'),
      pick: (match) => [match[1], `${match[2]}${match[3]}${match[2]}`, `${match[4]}${match[5]}${match[4]}`],
    },
    {
      re: /if\s+([A-Za-z_][\w]*)\s*==\s*(-?\d+)\s*:\s*(?:\n\s*)?return\s+(-?\d+)/g,
      pick: (match) => [match[1], match[2], match[3]],
    },
    {
      re: /if\s*\(?\s*([A-Za-z_][\w]*)\s*===?\s*(-?\d+)\s*\)?\s*\{?\s*(?:\n\s*)?return\s+(-?\d+)/g,
      pick: (match) => [match[1], match[2], match[3]],
    },
  ]
  for (const source of Object.values(files)) {
    for (const { re, pick } of patterns) {
      re.lastIndex = 0
      let match
      while ((match = re.exec(source))) {
        const [param, value, result] = pick(match)
        pushLiteral(rules, seen, param, value, result)
      }
    }
  }
  return rules
}

export function moduleRequest(fromFile, toFile) {
  const fromDir = path.posix.dirname(fromFile)
  const target = toFile.replace(/\.js$/, '')
  let rel = path.posix.relative(fromDir, target)
  if (!rel.startsWith('.')) rel = `./${rel}`
  return rel
}

function resolveRequire(fromFile, request) {
  let resolved = path.posix.normalize(path.posix.join(path.posix.dirname(fromFile), request))
  if (!resolved.endsWith('.js')) resolved += '.js'
  return resolved
}

/** Impact plan: every relative require that currently loads `fromRel` must load `toRel` instead. */
export function callerRewrites(files, fromRel, toRel) {
  const rewrites = []
  for (const [file, source] of Object.entries(files)) {
    const re = /require\(\s*(['"])(\.[^'"]+)\1\s*\)/g
    let match
    while ((match = re.exec(source))) {
      if (resolveRequire(file, match[2]) !== fromRel) continue
      rewrites.push({ file, from: match[2], to: moduleRequest(file, toRel) })
    }
  }
  return rewrites
}

export function planForTask(recovered, task, files = {}) {
  const plan = planRefactor(recovered, { processes: task.processes })
  const fallbackReturns = []
  for (const source of Object.values(files)) {
    for (const line of source.split(/\n/)) {
      if (/^\s*return ['"]block['"]\s*$/.test(line)) fallbackReturns.push(line.trim())
    }
  }
  plan.fallbackReturns = [...new Set(fallbackReturns)]
  plan.returnRules = task.literalRules ? recoverLiteralRules(files) : recoverReturnRules(files)
  if (task.move?.from && task.move?.to) plan.callerRewrites = callerRewrites(files, task.move.from, task.move.to)
  return plan
}

function normalizeCondition(condition) {
  return String(condition).replace(/\s+/g, '').replace(/self\./g, '')
}

/**
 * A known obligation is kept when its comparison still appears in the edited
 * sources, including after the comparison moves into a helper. Dropping the
 * comparison text is a semantic break. Equivalent helper extraction is not.
 */
export function compareSemantics(beforeFiles, afterFiles) {
  const before = recoverProject(beforeFiles)
  const after = recoverProject(afterFiles)
  const structural = semanticDiff(before, after)
  const blob = Object.values(afterFiles).join('\n').replace(/\s+/g, '').replace(/self\./g, '')
  const removed = []
  const kept = []
  for (const item of before.obligations) {
    if (item.status !== 'known' || !item.condition) continue
    if (blob.includes(normalizeCondition(item.condition))) kept.push(item.id)
    else removed.push(item.id)
  }
  const removedConditions = []
  for (const item of before.obligations) {
    if (!removed.includes(item.id) || !item.condition) continue
    if (!removedConditions.includes(item.condition)) removedConditions.push(item.condition)
  }
  return {
    kept,
    removed,
    removedConditions,
    structural: structural.structural,
    semanticBreak: removed.length > 0,
  }
}