/**
 * JS/TS AST rule and complexity extractor using the TypeScript compiler API.
 *
 * Reads source text from stdin and prints JSON:
 *   { entry, complexity, decisions, maxNestingDepth, rules: [{ when, action, line }] }
 */

import fs from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)

export function loadTypeScriptCompiler() {
  const here = path.dirname(fileURLToPath(import.meta.url))
  const repoRoot = path.resolve(here, '..', '..', '..')
  const candidates = [
    path.join(repoRoot, 'research', '.tools', 'bun-pkg', 'node_modules', 'typescript', 'lib', 'typescript.js'),
    path.join(repoRoot, 'node_modules', 'typescript', 'lib', 'typescript.js'),
  ]

  const ossRoot = path.join(repoRoot, 'research', 'dataset', 'oss-src')
  if (fs.existsSync(ossRoot)) {
    const dirs = fs.readdirSync(ossRoot, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort()
    for (const dir of dirs) {
      candidates.push(path.join(ossRoot, dir, 'node_modules', 'typescript', 'lib', 'typescript.js'))
    }
  }

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      const mod = require(candidate)
      if (mod && typeof mod.createSourceFile === 'function') return mod
    }
  }

  const fallback = require('typescript')
  if (fallback && typeof fallback.createSourceFile === 'function') return fallback
  throw new Error('Could not locate TypeScript compiler API (lib/typescript.js).')
}

const ts = loadTypeScriptCompiler()

function parseArgs(argv) {
  let entry = ''
  let lang = 'typescript'
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--entry' && i + 1 < argv.length) {
      entry = argv[i + 1]
      i += 1
    } else if (argv[i] === '--lang' && i + 1 < argv.length) {
      lang = argv[i + 1]
      i += 1
    }
  }
  return { entry, lang }
}

function collectFunctions(sourceFile) {
  const found = []

  function classOrOwnerName(node) {
    let cur = node.parent
    while (cur) {
      if (ts.isClassDeclaration(cur) || ts.isClassExpression(cur)) {
        return cur.name ? cur.name.getText(sourceFile) : ''
      }
      cur = cur.parent
    }
    return ''
  }

  function visit(node) {
    if (ts.isFunctionDeclaration(node) && node.body) {
      const name = node.name ? node.name.getText(sourceFile) : '<anonymous>'
      found.push({ qualified: name, short: name, node })
    } else if (
      (ts.isMethodDeclaration(node) || ts.isGetAccessorDeclaration(node) || ts.isSetAccessorDeclaration(node)) &&
      node.body
    ) {
      const short = node.name ? node.name.getText(sourceFile) : '<method>'
      const owner = classOrOwnerName(node)
      const qualified = owner ? `${owner}.${short}` : short
      found.push({ qualified, short, node })
    } else if (ts.isVariableDeclaration(node) && node.initializer && ts.isIdentifier(node.name)) {
      const init = node.initializer
      if (ts.isArrowFunction(init) || ts.isFunctionExpression(init)) {
        const name = node.name.getText(sourceFile)
        found.push({ qualified: name, short: name, node: init })
      }
    } else if (ts.isPropertyAssignment(node) && node.initializer) {
      const init = node.initializer
      if (ts.isArrowFunction(init) || ts.isFunctionExpression(init)) {
        const name = node.name ? node.name.getText(sourceFile) : '<prop>'
        found.push({ qualified: name, short: name, node: init })
      }
    }
    ts.forEachChild(node, visit)
  }

  visit(sourceFile)
  return found
}

function findTargetFunction(sourceFile, entryName) {
  const funcs = collectFunctions(sourceFile)
  if (funcs.length === 0) {
    throw new Error('No function or method found in JS/TS source.')
  }
  if (!entryName) return funcs[0]
  for (const item of funcs) {
    if (item.qualified === entryName || item.short === entryName) return item
  }
  throw new Error(`Entry '${entryName}' not found in JS/TS source.`)
}

function lineOf(sourceFile, node) {
  return sourceFile.getLineAndCharacterOfPosition(node.getStart(sourceFile)).line + 1
}

function textOf(sourceFile, node) {
  return node.getText(sourceFile).replace(/\s+/g, ' ').trim()
}

function isOuterParenthesized(expr) {
  const s = expr.trim()
  if (!s.startsWith('(') || !s.endsWith(')')) return false
  let depth = 0
  let quote = null
  let escaped = false
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i]
    if (escaped) {
      escaped = false
      continue
    }
    if (quote !== null) {
      if (ch === '\\') escaped = true
      else if (ch === quote) quote = null
      continue
    }
    if (ch === "'" || ch === '"' || ch === '`') {
      quote = ch
    } else if (ch === '(') {
      depth += 1
    } else if (ch === ')') {
      depth -= 1
      if (depth === 0 && i < s.length - 1) return false
    }
  }
  return depth === 0
}

function hasTopLevelDisjunction(expr) {
  let depth = 0
  let quote = null
  let escaped = false
  for (let i = 0; i < expr.length; i += 1) {
    const ch = expr[i]
    if (escaped) {
      escaped = false
      continue
    }
    if (quote !== null) {
      if (ch === '\\') escaped = true
      else if (ch === quote) quote = null
      continue
    }
    if (ch === "'" || ch === '"' || ch === '`') {
      quote = ch
    } else if (ch === '(' || ch === '[' || ch === '{') {
      depth += 1
    } else if (ch === ')' || ch === ']' || ch === '}') {
      depth = Math.max(0, depth - 1)
    } else if (depth === 0 && ch === '|' && expr[i + 1] === '|') {
      return true
    }
  }
  return false
}

function wrapDisjunction(cond) {
  const s = cond.trim()
  if (hasTopLevelDisjunction(s) && !isOuterParenthesized(s)) {
    return `(${s})`
  }
  return s
}

function countBoolOps(expr) {
  if (!expr) return 0
  let count = 0
  function visit(node) {
    if (ts.isBinaryExpression(node)) {
      const kind = node.operatorToken.kind
      if (
        kind === ts.SyntaxKind.AmpersandAmpersandToken ||
        kind === ts.SyntaxKind.BarBarToken ||
        kind === ts.SyntaxKind.QuestionQuestionToken
      ) {
        count += 1
      }
    }
    ts.forEachChild(node, visit)
  }
  visit(expr)
  return count
}

function analyzeFunction(sourceFile, fnNode) {
  let decisions = 0
  let boolBranches = 0
  let maxNestingDepth = 0
  const rules = []

  const enterDepth = (depth) => {
    if (depth > maxNestingDepth) maxNestingDepth = depth
  }

  const joinGuards = (guards) => {
    if (guards.length === 0) return 'default'
    if (guards.length === 1) return guards[0]
    return guards.map(wrapDisjunction).join(' && ')
  }

  const emit = (guards, action, node) => {
    rules.push({
      when: joinGuards(guards),
      action,
      line: lineOf(sourceFile, node),
    })
  }

  const scanTernaries = (expr, guards, depth) => {
    if (!expr) return
    function visit(node) {
      if (ts.isConditionalExpression(node)) {
        decisions += 1
        boolBranches += countBoolOps(node.condition)
        enterDepth(depth + 1)
        const cond = textOf(sourceFile, node.condition)
        emit([...guards, cond], textOf(sourceFile, node.whenTrue), node)
        emit([...guards, `!(${cond})`], textOf(sourceFile, node.whenFalse), node)
        return
      }
      ts.forEachChild(node, visit)
    }
    visit(expr)
  }

  const walkBranch = (stmtOrList, guards, depth) => {
    const before = rules.length
    const list = Array.isArray(stmtOrList) ? stmtOrList : [stmtOrList]
    walkStatements(list, guards, depth)
    if (rules.length === before && list.length > 0) {
      const first = ts.isBlock(list[0]) && list[0].statements.length > 0 ? list[0].statements[0] : list[0]
      if (!ts.isBlock(first)) {
        emit(guards, textOf(sourceFile, first), first)
      }
    }
  }

  const walkIf = (stmt, guards, depth, isElseIf) => {
    decisions += 1
    boolBranches += countBoolOps(stmt.expression)
    const nextDepth = isElseIf ? depth : depth + 1
    enterDepth(nextDepth)

    const cond = textOf(sourceFile, stmt.expression)
    walkBranch(stmt.thenStatement, [...guards, cond], nextDepth)

    if (stmt.elseStatement) {
      if (ts.isIfStatement(stmt.elseStatement)) {
        walkIf(stmt.elseStatement, [...guards, `!(${cond})`], nextDepth, true)
      } else {
        walkBranch(stmt.elseStatement, [...guards, `!(${cond})`], nextDepth)
      }
    }
  }

  const walkSwitch = (stmt, guards, depth) => {
    const nextDepth = depth + 1
    enterDepth(nextDepth)
    const tag = textOf(sourceFile, stmt.expression)
    for (const clause of stmt.caseBlock.clauses) {
      if (ts.isCaseClause(clause)) {
        decisions += 1
        const caseExpr = textOf(sourceFile, clause.expression)
        walkBranch(Array.from(clause.statements), [...guards, `${tag} === ${caseExpr}`], nextDepth)
      } else {
        walkBranch(Array.from(clause.statements), [...guards, `switch(${tag}) default`], nextDepth)
      }
    }
  }

  const walkTry = (stmt, guards, depth) => {
    const nextDepth = depth + 1
    enterDepth(nextDepth)
    walkStatements([stmt.tryBlock], [...guards, 'try'], nextDepth)
    if (stmt.catchClause) {
      decisions += 1
      const param = stmt.catchClause.variableDeclaration
        ? textOf(sourceFile, stmt.catchClause.variableDeclaration)
        : 'error'
      walkBranch(stmt.catchClause.block, [...guards, `catch (${param})`], nextDepth)
    }
    if (stmt.finallyBlock) {
      walkStatements([stmt.finallyBlock], [...guards, 'finally'], nextDepth)
    }
  }

  const walkStatement = (stmt, guards, depth) => {
    if (ts.isBlock(stmt)) {
      walkStatements(Array.from(stmt.statements), guards, depth)
      return
    }
    if (ts.isIfStatement(stmt)) {
      walkIf(stmt, guards, depth, false)
      return
    }
    if (ts.isSwitchStatement(stmt)) {
      walkSwitch(stmt, guards, depth)
      return
    }
    if (ts.isTryStatement(stmt)) {
      walkTry(stmt, guards, depth)
      return
    }
    if (
      ts.isForStatement(stmt) ||
      ts.isForInStatement(stmt) ||
      ts.isForOfStatement(stmt) ||
      ts.isWhileStatement(stmt) ||
      ts.isDoStatement(stmt)
    ) {
      decisions += 1
      if (stmt.condition) boolBranches += countBoolOps(stmt.condition)
      if (stmt.expression && (ts.isWhileStatement(stmt) || ts.isDoStatement(stmt))) {
        boolBranches += countBoolOps(stmt.expression)
      }
      const nextDepth = depth + 1
      enterDepth(nextDepth)
      const label = ts.isForInStatement(stmt)
        ? `for (${textOf(sourceFile, stmt.initializer)} in ${textOf(sourceFile, stmt.expression)})`
        : ts.isForOfStatement(stmt)
          ? `for (${textOf(sourceFile, stmt.initializer)} of ${textOf(sourceFile, stmt.expression)})`
          : ts.isForStatement(stmt)
            ? `for (${stmt.condition ? textOf(sourceFile, stmt.condition) : 'loop'})`
            : `while (${textOf(sourceFile, stmt.expression)})`
      walkBranch(stmt.statement, [...guards, label], nextDepth)
      return
    }
    if (ts.isReturnStatement(stmt)) {
      if (stmt.expression && ts.isConditionalExpression(stmt.expression)) {
        const condNode = stmt.expression
        decisions += 1
        boolBranches += countBoolOps(condNode.condition)
        enterDepth(depth + 1)
        const cond = textOf(sourceFile, condNode.condition)
        emit([...guards, cond], `return ${textOf(sourceFile, condNode.whenTrue)}`, stmt)
        emit([...guards, `!(${cond})`], `return ${textOf(sourceFile, condNode.whenFalse)}`, stmt)
      } else {
        if (stmt.expression) scanTernaries(stmt.expression, guards, depth)
        emit(guards, textOf(sourceFile, stmt), stmt)
      }
      return
    }
    if (ts.isThrowStatement(stmt)) {
      emit(guards, textOf(sourceFile, stmt), stmt)
      return
    }
    if (ts.isVariableStatement(stmt)) {
      for (const decl of stmt.declarationList.declarations) {
        if (decl.initializer) scanTernaries(decl.initializer, guards, depth)
      }
      return
    }
    if (ts.isExpressionStatement(stmt)) {
      scanTernaries(stmt.expression, guards, depth)
    }
  }

  function walkStatements(list, guards, depth) {
    for (const stmt of list) {
      walkStatement(stmt, guards, depth)
    }
  }

  if (ts.isBlock(fnNode.body)) {
    walkStatements(Array.from(fnNode.body.statements), [], 0)
  } else if (fnNode.body) {
    if (ts.isConditionalExpression(fnNode.body)) {
      const condNode = fnNode.body
      decisions += 1
      boolBranches += countBoolOps(condNode.condition)
      enterDepth(1)
      const cond = textOf(sourceFile, condNode.condition)
      emit([cond], `return ${textOf(sourceFile, condNode.whenTrue)}`, condNode)
      emit([`!(${cond})`], `return ${textOf(sourceFile, condNode.whenFalse)}`, condNode)
    } else {
      scanTernaries(fnNode.body, [], 0)
      emit([], `return ${textOf(sourceFile, fnNode.body)}`, fnNode.body)
    }
  }

  return {
    decisions,
    complexity: 1 + decisions + boolBranches,
    maxNestingDepth,
    rules,
  }
}

function main() {
  const { entry, lang } = parseArgs(process.argv.slice(2))
  const sourceText = fs.readFileSync(0, 'utf8')
  const isTs = lang === 'typescript' || lang === 'ts' || lang === 'tsx'
  const fileName = isTs ? 'input.tsx' : 'input.jsx'
  const scriptKind = isTs ? ts.ScriptKind.TSX : ts.ScriptKind.JSX
  const sourceFile = ts.createSourceFile(fileName, sourceText, ts.ScriptTarget.Latest, true, scriptKind)

  const target = findTargetFunction(sourceFile, entry)
  const result = analyzeFunction(sourceFile, target.node)
  process.stdout.write(JSON.stringify({
    entry: target.qualified,
    decisions: result.decisions,
    complexity: result.complexity,
    maxNestingDepth: result.maxNestingDepth,
    rules: result.rules,
  }))
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main()
}
