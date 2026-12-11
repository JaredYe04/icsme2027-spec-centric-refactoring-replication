/**
 * Analyze all 315 JS/TS refactoring commits in formal-history-candidates.json
 * using the TypeScript Compiler AST and the exact decision-function criteria
 * from shortlist_context_history.py.
 *
 * Outputs:
 *   - metrics/repo-study/formal-jsts-shortlist.json
 *   - metrics/study1-prevalence-summary.json
 */

import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { loadTypeScriptCompiler } from '../../method/polyglot_ast/extract_jsts.mjs'

const ts = loadTypeScriptCompiler()

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(HERE, '..', '..', '..')
const PROVIDER_DIR = path.join(ROOT, 'research', 'results', 'repo-study')
const CANDIDATES_PATH = path.join(PROVIDER_DIR, 'formal-history-candidates.json')
const PYTHON_SHORTLIST_PATH = path.join(PROVIDER_DIR, 'formal-python-shortlist.json')
const REPO_SHORTLIST_PATH = path.join(PROVIDER_DIR, 'formal-repository-shortlist.json')
const PILLAR1_SUMMARY_PATH = path.join(ROOT, 'research', 'results', 'pillar1-prevalence-summary.json')
const JSTS_SHORTLIST_PATH = path.join(PROVIDER_DIR, 'formal-jsts-shortlist.json')
const STUDY1_SUMMARY_PATH = path.join(ROOT, 'research', 'results', 'study1-prevalence-summary.json')

const CONTEXT_HISTORY_DIR = path.join(ROOT, 'research', 'formal-results', 'context-history')
const OSS_SRC_DIR = path.join(ROOT, 'research', 'dataset', 'oss-src')

const JSTS_EXTS = ['.js', '.ts', '.tsx', '.mjs', '.cjs']
const MAX_BLOB_BYTES = 350_000
const MIN_SPAN_LINES = 8
const MAX_SPAN_LINES = 165
const MIN_DECISIONS = 2
const MAX_DECISIONS = 24

function isJstsPath(filePath) {
  return JSTS_EXTS.some((ext) => filePath.endsWith(ext))
}

function resolveRepoMirror(repo) {
  const slug = repo.replace('/', '__')
  for (const base of [CONTEXT_HISTORY_DIR, OSS_SRC_DIR]) {
    const candidate = path.join(base, slug)
    if (fs.existsSync(candidate)) return candidate
  }
  return null
}

/**
 * Batch-read git blobs via `git cat-file --batch` for a single repository.
 * Returns a Map keyed by `${revision}:${filePath}` -> string | null.
 */
function batchReadGitBlobs(repoDir, requests) {
  const results = new Map()
  if (requests.length === 0) return results

  const uniqueKeys = [...new Set(requests.map((r) => `${r.revision}:${r.path}`))]
  const proc = spawnSync('git', ['-C', repoDir, 'cat-file', '--batch'], {
    input: `${uniqueKeys.join('\n')}\n`,
    maxBuffer: 256 * 1024 * 1024,
  })
  if (proc.error) {
    throw proc.error
  }
  const buf = proc.stdout
  if (!Buffer.isBuffer(buf)) return results

  let offset = 0
  for (const key of uniqueKeys) {
    if (offset >= buf.length) break
    const nl = buf.indexOf(0x0a, offset)
    if (nl < 0) break
    const header = buf.toString('utf8', offset, nl).trim().split(' ')
    offset = nl + 1
    if (header.length === 3 && header[1] === 'blob') {
      const size = Number(header[2])
      if (size <= MAX_BLOB_BYTES && offset + size <= buf.length) {
        results.set(key, buf.toString('utf8', offset, offset + size))
      }
      offset += size + 1 // skip trailing LF
    }
  }
  return results
}

function scriptKindForPath(filePath) {
  if (filePath.endsWith('.tsx')) return ts.ScriptKind.TSX
  if (filePath.endsWith('.ts')) return ts.ScriptKind.TS
  if (filePath.endsWith('.jsx')) return ts.ScriptKind.JSX
  return ts.ScriptKind.JS
}

function unwrapExpression(expr) {
  let cur = expr
  while (cur) {
    if (
      ts.isParenthesizedExpression(cur) ||
      ts.isAsExpression(cur) ||
      ts.isTypeAssertionExpression(cur) ||
      ts.isSatisfiesExpression(cur) ||
      ts.isNonNullExpression(cur)
    ) {
      cur = cur.expression
    } else {
      break
    }
  }
  return cur
}

function isFunctionLike(node) {
  return Boolean(
    node &&
      (ts.isFunctionDeclaration(node) ||
        ts.isFunctionExpression(node) ||
        ts.isArrowFunction(node) ||
        ts.isMethodDeclaration(node) ||
        ts.isGetAccessorDeclaration(node) ||
        ts.isSetAccessorDeclaration(node)) &&
      node.body,
  )
}

function propNameText(nameNode, sourceFile) {
  if (!nameNode) return ''
  if (ts.isIdentifier(nameNode) || ts.isPrivateIdentifier(nameNode)) return nameNode.text
  if (ts.isStringLiteral(nameNode) || ts.isNumericLiteral(nameNode)) return nameNode.text
  return nameNode.getText(sourceFile)
}

function lineSpan(sourceFile, node) {
  const start = sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile)).line + 1
  const end = sourceFile.getLineAndCharacterOfPosition(node.getEnd()).line + 1
  return [start, end]
}

/**
 * Collect module-level, class-level, namespace-level, and CommonJS-exported
 * functions/methods (excluding nested closures inside function bodies).
 */
function collectModuleFunctions(sourceFile) {
  const found = new Map()

  function register(qualified, short, node) {
    if (!isFunctionLike(node)) return
    const [startLine, endLine] = lineSpan(sourceFile, node)
    found.set(qualified, { qualified, short, node, startLine, endLine })
  }

  function visitObjectMembers(objLiteral, prefix) {
    for (const prop of objLiteral.properties) {
      if (
        (ts.isMethodDeclaration(prop) ||
          ts.isGetAccessorDeclaration(prop) ||
          ts.isSetAccessorDeclaration(prop)) &&
        prop.body
      ) {
        const short = propNameText(prop.name, sourceFile)
        if (short) register(`${prefix}${short}`, short, prop)
      } else if (ts.isPropertyAssignment(prop) && prop.initializer) {
        const rhs = unwrapExpression(prop.initializer)
        const short = propNameText(prop.name, sourceFile)
        if (short && isFunctionLike(rhs)) {
          register(`${prefix}${short}`, short, rhs)
        }
      }
    }
  }

  function visitClass(clsNode, prefix) {
    const clsName = clsNode.name ? clsNode.name.text : ''
    const nextPrefix = clsName ? `${prefix}${clsName}.` : prefix
    for (const member of clsNode.members) {
      if (
        (ts.isMethodDeclaration(member) ||
          ts.isGetAccessorDeclaration(member) ||
          ts.isSetAccessorDeclaration(member)) &&
        member.body
      ) {
        const short = propNameText(member.name, sourceFile)
        if (short) register(`${nextPrefix}${short}`, short, member)
      } else if (ts.isPropertyDeclaration(member) && member.initializer) {
        const rhs = unwrapExpression(member.initializer)
        const short = propNameText(member.name, sourceFile)
        if (short && isFunctionLike(rhs)) {
          register(`${nextPrefix}${short}`, short, rhs)
        }
      }
    }
  }

  function visitStatements(stmts, prefix) {
    for (const stmt of stmts) {
      if (ts.isFunctionDeclaration(stmt) && stmt.body) {
        const short = stmt.name ? stmt.name.text : 'default'
        register(`${prefix}${short}`, short, stmt)
      } else if (ts.isClassDeclaration(stmt)) {
        visitClass(stmt, prefix)
      } else if (ts.isModuleDeclaration(stmt) && stmt.body && ts.isModuleBlock(stmt.body)) {
        const modName = stmt.name ? propNameText(stmt.name, sourceFile) : ''
        const nextPrefix = modName ? `${prefix}${modName}.` : prefix
        visitStatements(stmt.body.statements, nextPrefix)
      } else if (ts.isVariableStatement(stmt)) {
        for (const decl of stmt.declarationList.declarations) {
          if (!ts.isIdentifier(decl.name) || !decl.initializer) continue
          const varName = decl.name.text
          const rhs = unwrapExpression(decl.initializer)
          if (isFunctionLike(rhs)) {
            register(`${prefix}${varName}`, varName, rhs)
          } else if (rhs && ts.isClassExpression(rhs)) {
            visitClass({ name: decl.name, members: rhs.members }, prefix)
          } else if (rhs && ts.isObjectLiteralExpression(rhs)) {
            visitObjectMembers(rhs, `${prefix}${varName}.`)
          }
        }
      } else if (ts.isExportAssignment(stmt) && stmt.expression) {
        const rhs = unwrapExpression(stmt.expression)
        if (isFunctionLike(rhs)) {
          const short = rhs.name ? rhs.name.text : 'default'
          register(`${prefix}${short}`, short, rhs)
        } else if (rhs && ts.isObjectLiteralExpression(rhs)) {
          visitObjectMembers(rhs, prefix)
        }
      } else if (
        ts.isExpressionStatement(stmt) &&
        ts.isBinaryExpression(stmt.expression) &&
        stmt.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken
      ) {
        const lhs = stmt.expression.left
        const rhs = unwrapExpression(stmt.expression.right)
        const lhsText = lhs.getText(sourceFile).replace(/\s+/g, '')
        const isCjsRoot = lhsText === 'module.exports' || lhsText === 'exports'
        if (isFunctionLike(rhs)) {
          let short = ''
          let qualified = ''
          if (isCjsRoot) {
            short = rhs.name ? rhs.name.text : 'module.exports'
            qualified = `${prefix}${short}`
          } else if (lhsText.startsWith('exports.')) {
            short = lhsText.slice('exports.'.length)
            qualified = `${prefix}${short}`
          } else if (lhsText.startsWith('module.exports.')) {
            short = lhsText.slice('module.exports.'.length)
            qualified = `${prefix}${short}`
          } else {
            short = ts.isPropertyAccessExpression(lhs) ? lhs.name.text : lhsText
            qualified = `${prefix}${lhsText}`
          }
          if (short) register(qualified, short, rhs)
        } else if (rhs && ts.isObjectLiteralExpression(rhs)) {
          const objPrefix = isCjsRoot ? prefix : `${prefix}${lhsText}.`
          visitObjectMembers(rhs, objPrefix)
        }
      }
    }
  }

  visitStatements(sourceFile.statements, '')
  return found
}

/**
 * Exact parallel to shortlist_context_history.py's decision_count:
 * count If/IfExp/Match (IfStatement, ConditionalExpression, SwitchStatement)
 * plus lookup dicts/objects with 2..30 entries.
 */
function decisionCount(fnNode) {
  let count = 0
  function visit(node) {
    if (
      ts.isIfStatement(node) ||
      ts.isConditionalExpression(node) ||
      ts.isSwitchStatement(node) ||
      (ts.isObjectLiteralExpression(node) &&
        node.properties.length >= 2 &&
        node.properties.length <= 30)
    ) {
      count += 1
    }
    ts.forEachChild(node, visit)
  }
  if (fnNode.body) visit(fnNode.body)
  return count
}

function serializeAstShape(node) {
  if (!node) return ''
  if (ts.isIdentifier(node) || ts.isPrivateIdentifier(node)) return `Id(${node.text})`
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
    return `Str(${JSON.stringify(node.text)})`
  }
  if (ts.isNumericLiteral(node)) return `Num(${node.text})`
  if (ts.isRegularExpressionLiteral(node)) return `Re(${node.text})`
  const children = []
  ts.forEachChild(node, (child) => {
    children.push(serializeAstShape(child))
  })
  return `${ts.SyntaxKind[node.kind]}(${children.join(',')})`
}

function signatureShape(fnNode) {
  return fnNode.parameters.map((p) => serializeAstShape(p)).join('|')
}

function bodyShape(fnNode) {
  if (!fnNode.body) return ''
  if (ts.isBlock(fnNode.body)) {
    let stmts = Array.from(fnNode.body.statements)
    if (
      stmts.length > 0 &&
      ts.isExpressionStatement(stmts[0]) &&
      ts.isStringLiteral(stmts[0].expression)
    ) {
      stmts = stmts.slice(1)
    }
    return stmts.map((s) => serializeAstShape(s)).join(';')
  }
  return serializeAstShape(fnNode.body)
}

function callNames(fnNode) {
  const names = new Set()
  function visit(node) {
    if (ts.isCallExpression(node) || ts.isNewExpression(node)) {
      const expr = node.expression
      if (ts.isIdentifier(expr)) {
        names.add(expr.text)
      } else if (ts.isPropertyAccessExpression(expr)) {
        names.add(expr.name.text)
      }
    }
    ts.forEachChild(node, visit)
  }
  if (fnNode.body) visit(fnNode.body)
  return names
}

function parseFunctionsFromText(filePath, sourceText) {
  if (!sourceText) return new Map()
  const sf = ts.createSourceFile(
    filePath,
    sourceText,
    ts.ScriptTarget.Latest,
    true,
    scriptKindForPath(filePath),
  )
  if (sf.parseDiagnostics && sf.parseDiagnostics.length > 0) {
    return new Map()
  }
  return collectModuleFunctions(sf)
}

function makeRecord(row, srcPath, name, oldEntry, targetPath, targetName, targetEntry, change) {
  return {
    source: srcPath,
    entry: name,
    destination: targetPath,
    target: targetName,
    change,
    beforeDecisions: decisionCount(oldEntry.node),
    afterDecisions: decisionCount(targetEntry.node),
    beforeSpan: [oldEntry.startLine, oldEntry.endLine],
    afterSpan: [targetEntry.startLine, targetEntry.endLine],
    repo: row.repo,
    upstreamCommit: row.revision,
    baseCommit: row.parent,
    date: row.date,
    title: row.title,
  }
}

function analyzeCommit(row, blobMap) {
  const paths = row.paths.filter(isJstsPath)
  const before = new Map()
  const after = new Map()
  for (const p of paths) {
    before.set(p, parseFunctionsFromText(p, blobMap.get(`${row.parent}:${p}`)))
    after.set(p, parseFunctionsFromText(p, blobMap.get(`${row.revision}:${p}`)))
  }

  const newHelpers = new Map()
  for (const [p, fnMap] of after.entries()) {
    const oldMap = before.get(p) || new Map()
    for (const [qname, entry] of fnMap.entries()) {
      if (!oldMap.has(qname) && decisionCount(entry.node) >= 1) {
        const bucket = newHelpers.get(entry.short) || []
        bucket.push([p, qname, entry])
        newHelpers.set(entry.short, bucket)
      }
    }
  }

  const output = []
  for (const [p, oldMap] of before.entries()) {
    const afterMap = after.get(p) || new Map()
    for (const [qname, oldEntry] of oldMap.entries()) {
      const changed = afterMap.get(qname)
      if (!changed) continue
      if (signatureShape(changed.node) !== signatureShape(oldEntry.node)) continue
      if (bodyShape(changed.node) === bodyShape(oldEntry.node)) continue
      const spanLen = oldEntry.endLine - oldEntry.startLine
      if (spanLen < MIN_SPAN_LINES || spanLen > MAX_SPAN_LINES) continue
      const beforeDec = decisionCount(oldEntry.node)
      if (beforeDec < MIN_DECISIONS || beforeDec > MAX_DECISIONS) continue

      const oldCalls = callNames(oldEntry.node)
      const newCalls = [...callNames(changed.node)].filter((c) => !oldCalls.has(c)).sort()
      const extracted = []
      for (const call of newCalls) {
        const helpers = newHelpers.get(call)
        if (helpers && helpers.length === 1) {
          const [targetPath, targetName, targetEntry] = helpers[0]
          extracted.push(
            makeRecord(row, p, qname, oldEntry, targetPath, targetName, targetEntry, 'extraction'),
          )
        }
      }
      if (extracted.length > 0) {
        output.push(...extracted)
      } else if (decisionCount(changed.node) >= 1 && !oldEntry.short.startsWith('_')) {
        output.push(makeRecord(row, p, qname, oldEntry, p, qname, changed, 'rewrite'))
      }
    }
  }
  return output
}

function median(values) {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8').replace(/^\uFEFF/, ''))
}

function main() {
  const hist = readJson(CANDIDATES_PATH)
  const pyShort = readJson(PYTHON_SHORTLIST_PATH)
  const repoShort = fs.existsSync(REPO_SHORTLIST_PATH) ? readJson(REPO_SHORTLIST_PATH) : null
  const pillar1 = fs.existsSync(PILLAR1_SUMMARY_PATH) ? readJson(PILLAR1_SUMMARY_PATH) : null

  const allCommits = hist.candidates
  const pyCommits = allCommits.filter((c) => c.paths.some((p) => p.endsWith('.py')))
  const jstsCommits = allCommits.filter((c) => c.paths.some(isJstsPath))

  const byRepo = new Map()
  for (const commit of jstsCommits) {
    const list = byRepo.get(commit.repo) || []
    list.push(commit)
    byRepo.set(commit.repo, list)
  }

  const jstsRows = []
  const missingMirrors = []

  for (const [repo, commits] of [...byRepo.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const mirror = resolveRepoMirror(repo)
    if (!mirror) {
      missingMirrors.push(repo)
      continue
    }
    const blobRequests = []
    for (const c of commits) {
      for (const p of c.paths.filter(isJstsPath)) {
        blobRequests.push({ revision: c.parent, path: p })
        blobRequests.push({ revision: c.revision, path: p })
      }
    }
    const blobMap = batchReadGitBlobs(mirror, blobRequests)
    const repoRows = []
    for (const c of commits) {
      repoRows.push(...analyzeCommit(c, blobMap))
    }
    jstsRows.push(...repoRows)
    console.log(`${repo}: ${commits.length} commits -> ${repoRows.length} source-level candidates`)
  }

  jstsRows.sort((a, b) => {
    if ((a.change !== 'extraction') !== (b.change !== 'extraction')) {
      return a.change === 'extraction' ? -1 : 1
    }
    if (a.repo !== b.repo) return a.repo.localeCompare(b.repo)
    if (a.upstreamCommit !== b.upstreamCommit) return a.upstreamCommit.localeCompare(b.upstreamCommit)
    return a.entry.localeCompare(b.entry)
  })

  const jstsCounts = {
    extraction: jstsRows.filter((r) => r.change === 'extraction').length,
    rewrite: jstsRows.filter((r) => r.change === 'rewrite').length,
  }

  fs.writeFileSync(
    JSTS_SHORTLIST_PATH,
    JSON.stringify({ candidates: jstsRows, counts: jstsCounts }, null, 2) + '\n',
    'utf8',
  )

  const pyRows = pyShort.candidates
  const pyDistinctCommits = new Set(pyRows.map((r) => `${r.repo}::${r.upstreamCommit}`))
  const jstsDistinctCommits = new Set(jstsRows.map((r) => `${r.repo}::${r.upstreamCommit}`))
  const combinedDistinctCommits = new Set([...pyDistinctCommits, ...jstsDistinctCommits])
  const combinedReposWithDecisions = new Set([
    ...pyRows.map((r) => r.repo),
    ...jstsRows.map((r) => r.repo),
  ])

  const pyDecs = pyRows.map((r) => r.beforeDecisions)
  const jstsDecs = jstsRows.map((r) => r.beforeDecisions)
  const allDecs = [...pyDecs, ...jstsDecs]

  const jstsPerRepo = {}
  for (const [repo, commits] of [...byRepo.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const rows = jstsRows.filter((r) => r.repo === repo)
    const distinctC = new Set(rows.map((r) => r.upstreamCommit))
    jstsPerRepo[repo] = {
      refactoringCommits: commits.length,
      commitsTouchingDecisionFunctions: distinctC.size,
      decisionSharePct: commits.length ? Number(((100 * distinctC.size) / commits.length).toFixed(1)) : 0,
      ruleBearingFunctionsChanged: rows.length,
      extraction: rows.filter((r) => r.change === 'extraction').length,
      rewrite: rows.filter((r) => r.change === 'rewrite').length,
    }
  }

  const pyReposTotal = new Set(pyCommits.map((c) => c.repo)).size
  const jstsReposTotal = byRepo.size

  const summary = {
    criteria: {
      gitDepthPerRepo: 650,
      mergeCommitsExcluded: true,
      refactoringCommitRegex:
        'refactor|extract|simplif|rewrite|consolidat|deduplic|centraliz|reorgani|move .* (to|into)',
      excludedCommitRegex: '\\b(?:bug\\s*fix|security|vulnerability|exploit|changelog|dependency update)\\b',
      excludedPaths: ['test', 'tests', '__tests__', 'doc', 'docs', 'example', 'examples', 'benchmark', 'benchmarks', 'fixtures', 'vendor', 'dist'],
      maxSourceFilesPerCommit: 16,
      functionSpanLinesMin: MIN_SPAN_LINES,
      functionSpanLinesMax: MAX_SPAN_LINES,
      beforeDecisionsMin: MIN_DECISIONS,
      beforeDecisionsMax: MAX_DECISIONS,
      decisionConstructsPython: ['ast.If', 'ast.IfExp', 'ast.Match', 'ast.Dict(2..30)'],
      decisionConstructsJsts: ['IfStatement', 'ConditionalExpression', 'SwitchStatement', 'ObjectLiteralExpression(2..30)'],
    },
    repositoriesScanned: Object.keys(hist.perRepository).length,
    unavailableRepositories: hist.unavailable.length,
    missingJstsMirrors: missingMirrors,
    refactoringCommits: allCommits.length,
    python: {
      repositoriesScanned: pyReposTotal,
      refactoringCommits: pyCommits.length,
      commitsTouchingDecisionFunctions: pyDistinctCommits.size,
      decisionSharePct: Number(((100 * pyDistinctCommits.size) / pyCommits.length).toFixed(1)),
      repositoriesWithDecisionFunctions: new Set(pyRows.map((r) => r.repo)).size,
      ruleBearingFunctionsChanged: pyRows.length,
      changeKinds: pyShort.counts,
      decisionsBeforeMin: Math.min(...pyDecs),
      decisionsBeforeMedian: median(pyDecs),
      decisionsBeforeMax: Math.max(...pyDecs),
    },
    jsts: {
      repositoriesScanned: jstsReposTotal,
      refactoringCommits: jstsCommits.length,
      commitsTouchingDecisionFunctions: jstsDistinctCommits.size,
      decisionSharePct: Number(((100 * jstsDistinctCommits.size) / jstsCommits.length).toFixed(1)),
      repositoriesWithDecisionFunctions: new Set(jstsRows.map((r) => r.repo)).size,
      ruleBearingFunctionsChanged: jstsRows.length,
      changeKinds: jstsCounts,
      decisionsBeforeMin: jstsDecs.length ? Math.min(...jstsDecs) : 0,
      decisionsBeforeMedian: median(jstsDecs),
      decisionsBeforeMax: jstsDecs.length ? Math.max(...jstsDecs) : 0,
      perRepository: jstsPerRepo,
    },
    combined: {
      repositoriesScanned: Object.keys(hist.perRepository).length,
      refactoringCommits: allCommits.length,
      commitsTouchingDecisionFunctions: combinedDistinctCommits.size,
      decisionSharePct: Number(((100 * combinedDistinctCommits.size) / allCommits.length).toFixed(1)),
      repositoriesWithDecisionFunctions: combinedReposWithDecisions.size,
      ruleBearingFunctionsChanged: pyRows.length + jstsRows.length,
      changeKinds: {
        extraction: pyShort.counts.extraction + jstsCounts.extraction,
        rewrite: pyShort.counts.rewrite + jstsCounts.rewrite,
      },
      decisionsBeforeMin: Math.min(...allDecs),
      decisionsBeforeMedian: median(allDecs),
      decisionsBeforeMax: Math.max(...allDecs),
    },
    snapshotAndTaskQualification: {
      snapshotCandidateFunctions: repoShort ? repoShort.candidates.length : pillar1?.snapshotCandidateFunctions,
      snapshotCandidateRepositories: repoShort
        ? Object.keys(repoShort.countsByRepository).length
        : pillar1?.snapshotCandidateRepositories,
      qualifiedTasksTotal: pillar1?.qualifiedTasksTotal,
      qualifiedRepos: pillar1?.qualifiedRepos,
      historicalQualifiedTasks: pillar1?.historicalQualifiedTasks,
      historicalWithTestBlindSpot: pillar1?.historicalWithTestBlindSpot,
      historicalBlindSpotPct: pillar1?.historicalBlindSpotPct,
      repositoryDerivedQualifiedTasks: pillar1?.repositoryDerivedQualifiedTasks,
      repositoryDerivedWithTestBlindSpot: pillar1?.repositoryDerivedWithTestBlindSpot,
      repositoryDerivedBlindSpotPct: pillar1?.repositoryDerivedBlindSpotPct,
      overallWithTestBlindSpot: pillar1?.overallWithTestBlindSpot,
      overallBlindSpotPct: pillar1?.overallBlindSpotPct,
    },
  }

  fs.writeFileSync(STUDY1_SUMMARY_PATH, JSON.stringify(summary, null, 2) + '\n', 'utf8')
  console.log('\n=== Study 1 Unified Prevalence Summary ===')
  console.log(JSON.stringify(summary, null, 2))
}

main()
