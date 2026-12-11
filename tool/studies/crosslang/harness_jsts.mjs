/**
 * Node/TypeScript AST inspection, line-coverage instrumentation, execution,
 * and structural refactoring checks for Study 3 crosslang benchmark.
 */

import fs from 'node:fs'
import path from 'node:path'
import readline from 'node:readline'
import { fileURLToPath } from 'node:url'
import vm from 'node:vm'

const here = path.dirname(fileURLToPath(import.meta.url))
const polyglotModPath = path.resolve(here, '..', '..', 'method', 'polyglot_ast', 'extract_jsts.mjs')
const { loadTypeScriptCompiler } = await import(`file:///${polyglotModPath.replace(/\\/g, '/')}`)
const ts = loadTypeScriptCompiler()

function parseFlags(argv) {
  let mode = 'run'
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--mode' && i + 1 < argv.length) {
      mode = argv[i + 1]
      i += 1
    }
  }
  return { mode }
}

function getScriptKind(lang) {
  return lang === 'typescript' ? ts.ScriptKind.TS : ts.ScriptKind.JS
}

function parseSource(source, lang) {
  const fileName = lang === 'typescript' ? 'input.ts' : 'input.js'
  return ts.createSourceFile(fileName, source, ts.ScriptTarget.ES2022, true, getScriptKind(lang))
}

function hasParseErrors(sourceFile) {
  return Array.isArray(sourceFile.parseDiagnostics) && sourceFile.parseDiagnostics.length > 0
}

function countBoolOps(expr) {
  if (!expr) return 0
  let count = 0
  function visit(n) {
    if (ts.isBinaryExpression(n)) {
      const k = n.operatorToken.kind
      if (
        k === ts.SyntaxKind.AmpersandAmpersandToken ||
        k === ts.SyntaxKind.BarBarToken ||
        k === ts.SyntaxKind.QuestionQuestionToken
      ) {
        count += 1
      }
    }
    ts.forEachChild(n, visit)
  }
  visit(expr)
  return count
}

function computeComplexity(fnNode) {
  let decisions = 0
  let boolBranches = 0
  let maxDepth = 0
  let ifNestingDepth = 0
  let ifCount = 0
  let stmtCount = 0
  let hasSwitchOrMap = false

  function walk(node, depth, ifDepth) {
    if (depth > maxDepth) maxDepth = depth
    if (ifDepth > ifNestingDepth) ifNestingDepth = ifDepth
    if (ts.isStatement(node) && !ts.isBlock(node)) {
      stmtCount += 1
    }
    if (ts.isObjectLiteralExpression(node) && node.properties.length >= 2) {
      hasSwitchOrMap = true
    }
    if (ts.isNewExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === 'Map') {
      hasSwitchOrMap = true
    }
    if (ts.isIfStatement(node)) {
      decisions += 1
      ifCount += 1
      boolBranches += countBoolOps(node.expression)
      walk(node.thenStatement, depth + 1, ifDepth + 1)
      if (node.elseStatement) {
        if (ts.isIfStatement(node.elseStatement)) {
          walk(node.elseStatement, depth, ifDepth)
        } else {
          walk(node.elseStatement, depth + 1, ifDepth + 1)
        }
      }
      return
    }
    if (ts.isSwitchStatement(node)) {
      hasSwitchOrMap = true
      for (const cl of node.caseBlock.clauses) {
        if (ts.isCaseClause(cl)) decisions += 1
        for (const st of cl.statements) walk(st, depth + 1, ifDepth)
      }
      return
    }
    if (
      ts.isForStatement(node) ||
      ts.isForInStatement(node) ||
      ts.isForOfStatement(node) ||
      ts.isWhileStatement(node) ||
      ts.isDoStatement(node)
    ) {
      decisions += 1
      if (node.condition) boolBranches += countBoolOps(node.condition)
      if (node.expression && (ts.isWhileStatement(node) || ts.isDoStatement(node))) {
        boolBranches += countBoolOps(node.expression)
      }
      walk(node.statement, depth + 1, ifDepth)
      return
    }
    if (ts.isTryStatement(node)) {
      walk(node.tryBlock, depth + 1, ifDepth)
      if (node.catchClause) {
        decisions += 1
        walk(node.catchClause.block, depth + 1, ifDepth)
      }
      if (node.finallyBlock) walk(node.finallyBlock, depth + 1, ifDepth)
      return
    }
    if (ts.isConditionalExpression(node)) {
      decisions += 1
      boolBranches += countBoolOps(node.condition)
    }
    ts.forEachChild(node, (ch) => walk(ch, depth, ifDepth))
  }

  if (fnNode.body) walk(fnNode.body, 0, 0)
  return {
    decisionCount: decisions,
    cyclomaticComplexity: 1 + decisions + boolBranches,
    maxNestingDepth: maxDepth,
    ifNestingDepth,
    ifCount,
    stmtCount,
    hasSwitchOrMap,
  }
}

const JS_SAFE_PARAM_PROPS = new Set([
  'length', 'trim', 'trimStart', 'trimEnd', 'slice', 'substring', 'substr',
  'split', 'join', 'replace', 'replaceAll', 'match', 'search', 'indexOf',
  'lastIndexOf', 'includes', 'startsWith', 'endsWith', 'toLowerCase',
  'toUpperCase', 'charAt', 'charCodeAt', 'codePointAt', 'padStart', 'padEnd',
  'repeat', 'concat', 'map', 'filter', 'reduce', 'some', 'every', 'find',
  'findIndex', 'forEach', 'flat', 'flatMap', 'reverse', 'sort', 'toString',
  'valueOf', 'hasOwnProperty',
])

function hasOpaqueParamUsage(fnNode, sourceFile) {
  const paramNames = new Set()
  for (const p of fnNode.parameters) {
    if (!ts.isIdentifier(p.name)) return true
    paramNames.add(p.name.text)
    if (p.type) {
      const t = p.type.getText(sourceFile).replace(/\s+/g, ' ').trim()
      if (/=>|RegExp|Set<|Map<|Function|Symbol|Uint|Buffer|Promise|Error/.test(t)) return true
      const primOk = /^(number|string|boolean|any|unknown|string\[\]|number\[\]|boolean\[\]|Array<string>|Array<number>|readonly string\[\]|readonly number\[\]|Record<string,\s*(string|number|boolean|any|unknown)>|(\w+\s*\|\s*)+undefined|(\w+\s*\|\s*)+null)$/.test(t)
      if (!primOk && /[A-Z]/.test(t[0])) return true
    }
  }
  let opaque = false
  function visit(n) {
    if (opaque) return
    if (ts.isCallExpression(n) && ts.isIdentifier(n.expression) && paramNames.has(n.expression.text)) {
      opaque = true
      return
    }
    if (ts.isNewExpression(n) && ts.isIdentifier(n.expression) && paramNames.has(n.expression.text)) {
      opaque = true
      return
    }
    if (ts.isPropertyAccessExpression(n) && ts.isIdentifier(n.expression) && paramNames.has(n.expression.text)) {
      const prop = n.name.text
      const paramNode = fnNode.parameters.find((p) => p.name.text === n.expression.text)
      const isTypedRecord = paramNode && paramNode.type && /^Record</.test(paramNode.type.getText(sourceFile).trim())
      if (!isTypedRecord && !JS_SAFE_PARAM_PROPS.has(prop)) {
        opaque = true
        return
      }
    }
    ts.forEachChild(n, visit)
  }
  if (fnNode.body) visit(fnNode.body)
  return opaque
}

function inferParamType(param, sourceFile) {
  if (param.type) {
    const t = param.type.getText(sourceFile).trim().toLowerCase()
    if (t === 'number' || t === 'number | undefined' || t === 'number | null') return 'float'
    if (t === 'string' || t === 'string | undefined' || t === 'string | null') return 'str'
    if (t === 'boolean' || t === 'boolean | undefined' || t === 'boolean | null') return 'bool'
    if (t === 'number[]' || t === 'array<number>' || t === 'readonly number[]') return 'list_int'
    if (t === 'string[]' || t === 'array<string>' || t === 'readonly string[]') return 'list_str'
    if (t.endsWith('[]') || t.startsWith('array<') || t.startsWith('readonly ')) return 'list'
    if (t.startsWith('record<') || t.startsWith('{')) return 'dict'
  }
  if (param.initializer) {
    if (ts.isStringLiteral(param.initializer) || ts.isNoSubstitutionTemplateLiteral(param.initializer)) return 'str'
    if (ts.isNumericLiteral(param.initializer)) return 'int'
    if (param.initializer.kind === ts.SyntaxKind.TrueKeyword || param.initializer.kind === ts.SyntaxKind.FalseKeyword) {
      return 'bool'
    }
    if (ts.isArrayLiteralExpression(param.initializer)) return 'list'
    if (ts.isObjectLiteralExpression(param.initializer)) return 'dict'
  }
  return 'any'
}

const JS_BUILTINS = new Set([
  'undefined', 'null', 'true', 'false', 'NaN', 'Infinity',
  'Math', 'Number', 'String', 'Boolean', 'Array', 'Object', 'Map', 'Set',
  'RegExp', 'Date', 'JSON', 'Error', 'TypeError', 'RangeError', 'SyntaxError',
  'URIError', 'parseInt', 'parseFloat', 'isNaN', 'isFinite',
  'encodeURIComponent', 'decodeURIComponent', 'encodeURI', 'decodeURI',
  'Intl', 'Symbol', 'BigInt', 'Promise', 'Reflect', 'console',
  'arguments', 'Uint8Array', 'Int32Array', 'ArrayBuffer', 'TextEncoder', 'TextDecoder',
])

function collectFreeIdentifiers(fnNode, sourceFile) {
  const bound = new Set()
  if (fnNode.name && ts.isIdentifier(fnNode.name)) bound.add(fnNode.name.text)

  function collectBindingNames(pat) {
    if (!pat) return
    if (ts.isIdentifier(pat)) {
      bound.add(pat.text)
    } else if (ts.isObjectBindingPattern(pat) || ts.isArrayBindingPattern(pat)) {
      for (const el of pat.elements) {
        if (ts.isBindingElement(el)) collectBindingNames(el.name)
      }
    }
  }

  for (const p of fnNode.parameters) collectBindingNames(p.name)

  function scanDecls(n) {
    if (ts.isVariableDeclaration(n)) collectBindingNames(n.name)
    else if (ts.isFunctionDeclaration(n) && n.name) bound.add(n.name.text)
    else if (ts.isCatchClause(n) && n.variableDeclaration) collectBindingNames(n.variableDeclaration.name)
    ts.forEachChild(n, scanDecls)
  }
  if (fnNode.body) scanDecls(fnNode.body)

  const free = new Set()
  let usesForbidden = false

  function scanRefs(n) {
    if (
      n.kind === ts.SyntaxKind.ThisKeyword ||
      n.kind === ts.SyntaxKind.SuperKeyword ||
      ts.isAwaitExpression(n) ||
      ts.isYieldExpression(n)
    ) {
      usesForbidden = true
      return
    }
    if (ts.isIdentifier(n)) {
      const parent = n.parent
      // Skip property access rhs, object literal keys, type references, parameter/var decl names
      if (parent) {
        if (ts.isPropertyAccessExpression(parent) && parent.name === n) return
        if (ts.isPropertyAssignment(parent) && parent.name === n) return
        if (ts.isMethodDeclaration(parent) && parent.name === n) return
        if (ts.isTypeReferenceNode(parent) || ts.isTypeParameterDeclaration(parent) || ts.isInterfaceDeclaration(parent)) return
        if (ts.isParameter(parent) && parent.name === n) return
        if (ts.isVariableDeclaration(parent) && parent.name === n) return
        if (ts.isFunctionDeclaration(parent) && parent.name === n) return
        if (ts.isBindingElement(parent) && parent.name === n) return
        if (ts.isLabeledStatement(parent) && parent.label === n) return
        if ((ts.isBreakStatement(parent) || ts.isContinueStatement(parent)) && parent.label === n) return
      }
      if (!bound.has(n.text) && !JS_BUILTINS.has(n.text)) {
        free.add(n.text)
      }
    }
    ts.forEachChild(n, scanRefs)
  }
  if (fnNode.body) scanRefs(fnNode.body)
  return { free: Array.from(free), usesForbidden }
}

function collectTopLevelFunctions(sourceFile) {
  const fns = []
  for (const stmt of sourceFile.statements) {
    if (ts.isFunctionDeclaration(stmt) && stmt.name && stmt.body) {
      fns.push({ name: stmt.name.text, node: stmt, declNode: stmt })
    } else if (ts.isVariableStatement(stmt)) {
      for (const decl of stmt.declarationList.declarations) {
        if (ts.isIdentifier(decl.name) && decl.initializer) {
          if (ts.isArrowFunction(decl.initializer) || ts.isFunctionExpression(decl.initializer)) {
            if (decl.initializer.body) {
              fns.push({ name: decl.name.text, node: decl.initializer, declNode: stmt })
            }
          }
        }
      }
    }
  }
  return fns
}

function handleInspect(payload) {
  const candidates = []
  const stats = { filesScanned: 0, functionsScanned: 0, passedComplexity: 0, passedSelfContained: 0 }

  for (const file of payload.files) {
    stats.filesScanned += 1
    let sf
    try {
      sf = parseSource(file.source, file.lang)
    } catch {
      continue
    }
    if (hasParseErrors(sf)) continue

    // Collect simple top-level const primitives/regexes that might be referenced
    const topConsts = new Map()
    for (const stmt of sf.statements) {
      if (ts.isVariableStatement(stmt)) {
        for (const decl of stmt.declarationList.declarations) {
          if (ts.isIdentifier(decl.name) && decl.initializer) {
            if (
              ts.isStringLiteral(decl.initializer) ||
              ts.isNumericLiteral(decl.initializer) ||
              ts.isRegularExpressionLiteral(decl.initializer) ||
              ts.isPrefixUnaryExpression(decl.initializer) ||
              ts.isArrayLiteralExpression(decl.initializer)
            ) {
              const txt = stmt.getText(sf).replace(/^export\s+/, '')
              if (txt.length <= 250) topConsts.set(decl.name.text, txt)
            }
          }
        }
      }
    }

    const topFnList = collectTopLevelFunctions(sf)
    const topFnMap = new Map()
    for (const item of topFnList) {
      const txt = item.declNode.getText(sf).replace(/^\s*export\s+(default\s+)?/, '')
      if (txt.length <= 1600) topFnMap.set(item.name, { ...item, text: txt })
    }

    for (const fn of topFnList) {
      stats.functionsScanned += 1
      const { node, name, declNode } = fn
      if (
        node.modifiers &&
        node.modifiers.some((m) => m.kind === ts.SyntaxKind.AsyncKeyword)
      ) {
        continue
      }
      if (node.asteriskToken) continue
      const params = node.parameters
      if (params.length < 1 || params.length > 4) continue
      if (params.some((p) => p.dotDotDotToken || !ts.isIdentifier(p.name))) continue
      if (hasOpaqueParamUsage(node, sf)) continue

      const startLine = sf.getLineAndCharacterOfPosition(declNode.getStart(sf)).line + 1
      const endLine = sf.getLineAndCharacterOfPosition(declNode.getEnd()).line + 1
      const lineCount = endLine - startLine + 1
      if (lineCount < 8 || lineCount > 140) continue

      const metrics = computeComplexity(node)
      if (metrics.decisionCount < 5 && !(metrics.cyclomaticComplexity >= 6 && metrics.decisionCount >= 4)) {
        continue
      }
      stats.passedComplexity += 1

      const { free, usesForbidden } = collectFreeIdentifiers(node, sf)
      if (usesForbidden) continue
      const helperNames = []
      let missingRef = false
      for (const id of free) {
        if (topConsts.has(id)) continue
        if (topFnMap.has(id) && id !== name) {
          const h = topFnMap.get(id)
          const hInfo = collectFreeIdentifiers(h.node, sf)
          if (!hInfo.usesForbidden && hInfo.free.every((hid) => topConsts.has(hid))) {
            helperNames.push(id)
            continue
          }
        }
        missingRef = true
        break
      }
      if (missingRef || helperNames.length > 2) continue
      if (/Math\.random|Date\.now|new\s+Date\(|process\.|fs\.|fetch\(|require\(/.test(declNode.getText(sf))) {
        continue
      }

      // Build clean self-contained snippet
      const constPrefix = free.filter((id) => topConsts.has(id)).map((id) => topConsts.get(id)).join('\n')
      const helperPrefix = helperNames.map((id) => topFnMap.get(id).text).join('\n\n')
      let fnText = declNode.getText(sf).replace(/^\s*export\s+(default\s+)?/, '')
      const prefixParts = [constPrefix, helperPrefix].filter(Boolean)
      const snippet = (prefixParts.length ? prefixParts.join('\n\n') + '\n\n' : '') + fnText + '\n'
      if (snippet.length > 5000) continue

      stats.passedSelfContained += 1
      candidates.push({
        repo: file.repo,
        path: file.path,
        language: file.lang,
        entry: name,
        source: snippet,
        params: params.map((p) => ({ name: p.name.text, type: inferParamType(p, sf) })),
        metrics,
        lineCount,
      })
    }
  }
  return { stats, candidates }
}

function instrumentJsTs(source, lang) {
  const sf = parseSource(source, lang)
  if (hasParseErrors(sf)) {
    throw new Error('Syntax error in JS/TS source')
  }
  const edits = []

  function lineAt(pos) {
    return sf.getLineAndCharacterOfPosition(pos).line + 1
  }

  function addHitBefore(stmt) {
    const pos = stmt.getStart(sf)
    const ln = lineAt(pos)
    edits.push({ start: pos, end: pos, text: `__covHit(${ln}); ` })
  }

  function wrapBranch(stmt) {
    if (!stmt) return
    if (ts.isBlock(stmt)) {
      walkBlock(stmt)
      return
    }
    if (ts.isIfStatement(stmt)) {
      walkIf(stmt)
      return
    }
    const ln = lineAt(stmt.getStart(sf))
    const sPos = stmt.getStart(sf)
    const ePos = stmt.getEnd()
    if (ts.isReturnStatement(stmt)) {
      instrumentReturn(stmt, true)
      return
    }
    edits.push({ start: sPos, end: sPos, text: `{ __covHit(${ln}); ` })
    edits.push({ start: ePos, end: ePos, text: ' }' })
  }

  function instrumentReturn(stmt, wrapBraces) {
    const ln = lineAt(stmt.getStart(sf))
    const sPos = stmt.getStart(sf)
    const ePos = stmt.getEnd()
    const prefix = wrapBraces ? `{ __covHit(${ln}); __covRet(${ln}); ` : `__covHit(${ln}); __covRet(${ln}); `
    const suffix = wrapBraces ? ' }' : ''
    edits.push({ start: sPos, end: sPos, text: prefix })
    if (suffix) edits.push({ start: ePos, end: ePos, text: suffix })
  }

  function walkIf(stmt) {
    wrapBranch(stmt.thenStatement)
    if (stmt.elseStatement) {
      if (ts.isIfStatement(stmt.elseStatement)) {
        addHitBefore(stmt.elseStatement)
        walkIf(stmt.elseStatement)
      } else {
        wrapBranch(stmt.elseStatement)
      }
    }
  }

  function walkStatement(stmt) {
    if (ts.isBlock(stmt)) {
      walkBlock(stmt)
      return
    }
    addHitBefore(stmt)
    if (ts.isIfStatement(stmt)) {
      walkIf(stmt)
    } else if (
      ts.isForStatement(stmt) ||
      ts.isForInStatement(stmt) ||
      ts.isForOfStatement(stmt) ||
      ts.isWhileStatement(stmt) ||
      ts.isDoStatement(stmt)
    ) {
      wrapBranch(stmt.statement)
    } else if (ts.isSwitchStatement(stmt)) {
      for (const cl of stmt.caseBlock.clauses) {
        for (const st of cl.statements) walkStatement(st)
      }
    } else if (ts.isTryStatement(stmt)) {
      walkBlock(stmt.tryBlock)
      if (stmt.catchClause) walkBlock(stmt.catchClause.block)
      if (stmt.finallyBlock) walkBlock(stmt.finallyBlock)
    } else if (ts.isReturnStatement(stmt)) {
      const ln = lineAt(stmt.getStart(sf))
      const sPos = stmt.getStart(sf)
      edits.push({ start: sPos, end: sPos, text: `__covRet(${ln}); ` })
    }
  }

  function walkBlock(block) {
    for (const st of block.statements) walkStatement(st)
  }

  function walkFunction(fn) {
    if (!fn.body) return
    if (ts.isBlock(fn.body)) {
      walkBlock(fn.body)
    } else {
      const ln = lineAt(fn.body.getStart(sf))
      const sPos = fn.body.getStart(sf)
      const ePos = fn.body.getEnd()
      edits.push({ start: sPos, end: sPos, text: `{ __covHit(${ln}); __covRet(${ln}); return (` })
      edits.push({ start: ePos, end: ePos, text: '); }' })
    }
  }

  function visitTop(node) {
    if (ts.isFunctionDeclaration(node) || ts.isArrowFunction(node) || ts.isFunctionExpression(node) || ts.isMethodDeclaration(node)) {
      walkFunction(node)
      return
    }
    ts.forEachChild(node, visitTop)
  }
  visitTop(sf)

  // Apply edits from back to front
  edits.sort((a, b) => b.start - a.start || b.end - a.end)
  let out = source
  for (const ed of edits) {
    out = out.slice(0, ed.start) + ed.text + out.slice(ed.end)
  }
  return out
}

function normalizeOutcomeValue(val) {
  if (val === undefined) return { __undefined__: true }
  if (typeof val === 'number') {
    if (Number.isNaN(val)) return { __float__: 'NaN' }
    if (val === Infinity) return { __float__: 'Infinity' }
    if (val === -Infinity) return { __float__: '-Infinity' }
    if (Object.is(val, -0)) return 0
    return val
  }
  if (typeof val === 'bigint') return { __bigint__: val.toString() }
  if (val === null || typeof val === 'boolean' || typeof val === 'string') return val
  if (Array.isArray(val)) return val.map(normalizeOutcomeValue)
  if (val instanceof Set) return { __set__: Array.from(val).map(normalizeOutcomeValue) }
  if (val instanceof Map) {
    return {
      __map__: Array.from(val.entries()).map(([k, v]) => [normalizeOutcomeValue(k), normalizeOutcomeValue(v)]),
    }
  }
  if (val instanceof RegExp) return { __regexp__: val.toString() }
  if (typeof val === 'object') {
    const out = {}
    for (const k of Object.keys(val).sort()) {
      out[k] = normalizeOutcomeValue(val[k])
    }
    return out
  }
  return String(val)
}

function transpileCode(code, lang) {
  if (lang !== 'typescript') return code
  const res = ts.transpileModule(code, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
    reportDiagnostics: true,
  })
  return res.outputText
}

function runOneItem(item) {
  const { lang, source, entry, inputs, instrument } = item
  const sf = parseSource(source, lang)
  if (hasParseErrors(sf)) {
    return { ok: false, error: 'SyntaxError' }
  }
  const codeToRun = instrument ? instrumentJsTs(source, lang) : source
  const jsCode =
    transpileCode(codeToRun, lang).replace(/^\s*export\s+(?:default\s+)?/gm, '') +
    `\n;if (typeof ${entry} === 'function') { module.exports[${JSON.stringify(entry)}] = ${entry}; }\n`

  let coveredSet = new Set()
  let retLine = null
  const exportsObj = {}
  const moduleObj = { exports: exportsObj }
  const ctx = vm.createContext({
    exports: exportsObj,
    module: moduleObj,
    Math, Number, String, Boolean, Array, Object, Map, Set, RegExp, Date, JSON,
    Error, TypeError, RangeError, SyntaxError, URIError,
    parseInt, parseFloat, isNaN, isFinite,
    encodeURIComponent, decodeURIComponent, encodeURI, decodeURI, Intl,
    Uint8Array, Int32Array,
    __covHit: (ln) => { coveredSet.add(ln) },
    __covRet: (ln) => { retLine = ln },
  })

  try {
    vm.runInContext(jsCode, ctx, { timeout: 500 })
  } catch (err) {
    return { ok: false, error: err && err.name ? `${err.name}: ${err.message}` : String(err) }
  }

  const fn = ctx[entry] || (moduleObj.exports && moduleObj.exports[entry])
  if (typeof fn !== 'function') {
    return { ok: false, error: `MissingEntry: ${entry}` }
  }

  const rows = []
  for (const inp of inputs) {
    const args = Array.isArray(inp) ? inp : [inp]
    coveredSet = new Set()
    retLine = null
    try {
      const val = fn(...args)
      rows.push({
        ok: true,
        outcome: { value: normalizeOutcomeValue(val) },
        covered_lines: Array.from(coveredSet).sort((a, b) => a - b),
        returnLine: retLine,
      })
    } catch (err) {
      const name = err && err.name ? String(err.name) : 'Error'
      const fatal = name === 'ReferenceError' || name === 'SyntaxError'
      rows.push({
        ok: !fatal,
        outcome: { exception: name },
        covered_lines: Array.from(coveredSet).sort((a, b) => a - b),
        returnLine: retLine,
        ...(fatal ? { error: `${name}: ${err.message}` } : {}),
      })
    }
  }
  return { ok: true, rows }
}

function handleRun(payload) {
  const results = {}
  for (const item of payload.items) {
    results[item.id] = runOneItem(item)
  }
  return { results }
}

function stripCommentsAndWs(sf, node) {
  const printer = ts.createPrinter({ removeComments: true })
  return printer.printNode(ts.EmitHint.Unspecified, node, sf).replace(/\s+/g, ' ').trim()
}

function collectAllFunctions(sf) {
  const fns = []
  function visit(n) {
    if (ts.isFunctionDeclaration(n) && n.name && n.body) {
      fns.push({ name: n.name.text, node: n })
    } else if (ts.isVariableDeclaration(n) && ts.isIdentifier(n.name) && n.initializer) {
      if (ts.isArrowFunction(n.initializer) || ts.isFunctionExpression(n.initializer)) {
        fns.push({ name: n.name.text, node: n.initializer })
      }
    } else if (ts.isMethodDeclaration(n) && n.name && n.body) {
      fns.push({ name: n.name.getText(sf), node: n })
    }
    ts.forEachChild(n, visit)
  }
  visit(sf)
  return fns
}

function collectCallNames(node, sf) {
  const names = new Set()
  function visit(n) {
    if (ts.isCallExpression(n)) {
      if (ts.isIdentifier(n.expression)) names.add(n.expression.text)
      else if (ts.isPropertyAccessExpression(n.expression)) names.add(n.expression.name.text)
    }
    ts.forEachChild(n, visit)
  }
  visit(node)
  return names
}

function handleStructure(payload) {
  const { lang, before, after, entry, refactorKind } = payload
  let sfBefore, sfAfter
  try {
    sfBefore = parseSource(before, lang)
    sfAfter = parseSource(after, lang)
  } catch {
    return { ok: false, reason: 'parse_exception' }
  }
  if (hasParseErrors(sfAfter)) {
    return { ok: false, reason: 'syntax_error' }
  }

  const fnsBefore = collectAllFunctions(sfBefore)
  const fnsAfter = collectAllFunctions(sfAfter)
  const bTarget = fnsBefore.find((f) => f.name === entry)
  const aTarget = fnsAfter.find((f) => f.name === entry)
  if (!bTarget || !aTarget) {
    return { ok: false, reason: 'missing_entry' }
  }
  if (bTarget.node.parameters.length !== aTarget.node.parameters.length) {
    return { ok: false, reason: 'param_count_changed' }
  }

  const normBefore = stripCommentsAndWs(sfBefore, bTarget.node)
  const normAfter = stripCommentsAndWs(sfAfter, aTarget.node)
  const fullBefore = stripCommentsAndWs(sfBefore, sfBefore)
  const fullAfter = stripCommentsAndWs(sfAfter, sfAfter)
  if (fullBefore === fullAfter || normBefore === normAfter) {
    return { ok: false, reason: 'noop_edit' }
  }

  const mb = computeComplexity(bTarget.node)
  const ma = computeComplexity(aTarget.node)
  const calls = collectCallNames(aTarget.node, sfAfter)
  const beforeNames = new Set(fnsBefore.map((f) => f.name))
  const helper = fnsAfter.find(
    (f) => f.name !== entry && calls.has(f.name) && (!beforeNames.has(f.name) || fnsAfter.length > fnsBefore.length),
  )

  if (refactorKind === 'guard_clauses') {
    if (ma.ifNestingDepth >= mb.ifNestingDepth) {
      return {
        ok: false,
        reason: `ifNestingDepth did not decrease (before=${mb.ifNestingDepth}, after=${ma.ifNestingDepth})`,
      }
    }
  } else if (refactorKind === 'consolidate_dispatch') {
    const consolidated =
      ma.ifCount <= mb.ifCount - 2 ||
      ((ma.hasSwitchOrMap || Boolean(helper)) && ma.ifCount < mb.ifCount)
    if (!consolidated) {
      return {
        ok: false,
        reason: `conditional branches not consolidated (ifCount before=${mb.ifCount}, after=${ma.ifCount})`,
      }
    }
  } else if (refactorKind === 'extract_helper') {
    if (!helper) {
      return { ok: false, reason: 'missing_extracted_helper_call' }
    }
    const reduced =
      ma.stmtCount <= Math.floor(mb.stmtCount * 0.8) ||
      ma.decisionCount <= mb.decisionCount - 2
    if (!reduced) {
      return {
        ok: false,
        reason: `caller complexity not reduced (branches before=${mb.decisionCount}, after=${ma.decisionCount}; stmts before=${mb.stmtCount}, after=${ma.stmtCount})`,
      }
    }
  }

  return { ok: true }
}

function handleWorker() {
  let compiledFn = null
  let coveredSet = new Set()
  let retLine = null

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })
  rl.on('line', (line) => {
    const trimmed = line.trim()
    if (!trimmed) return
    try {
      const msg = JSON.parse(trimmed)
      if (msg.init) {
        const { lang, source, entry, instrument } = msg.init
        const sf = parseSource(source, lang)
        if (hasParseErrors(sf)) {
          process.stdout.write(JSON.stringify({ ok: false, error: 'SyntaxError' }) + '\n')
          return
        }
        const codeToRun = instrument ? instrumentJsTs(source, lang) : source
        const jsCode =
          transpileCode(codeToRun, lang).replace(/^\s*export\s+(?:default\s+)?/gm, '') +
          `\n;if (typeof ${entry} === 'function') { module.exports[${JSON.stringify(entry)}] = ${entry}; }\n`
        const exportsObj = {}
        const moduleObj = { exports: exportsObj }
        const ctx = vm.createContext({
          exports: exportsObj,
          module: moduleObj,
          Math, Number, String, Boolean, Array, Object, Map, Set, RegExp, Date, JSON,
          Error, TypeError, RangeError, SyntaxError, URIError,
          parseInt, parseFloat, isNaN, isFinite,
          encodeURIComponent, decodeURIComponent, encodeURI, decodeURI, Intl,
          Uint8Array, Int32Array,
          __covHit: (ln) => { coveredSet.add(ln) },
          __covRet: (ln) => { retLine = ln },
        })
        vm.runInContext(jsCode, ctx, { timeout: 500 })
        compiledFn = ctx[entry] || (moduleObj.exports && moduleObj.exports[entry])
        if (typeof compiledFn !== 'function') {
          process.stdout.write(JSON.stringify({ ok: false, error: `MissingEntry: ${entry}` }) + '\n')
          return
        }
        process.stdout.write(JSON.stringify({ ok: true, ready: true }) + '\n')
        return
      }
      if (!compiledFn) {
        process.stdout.write(JSON.stringify({ ok: false, error: 'WorkerNotInitialized' }) + '\n')
        return
      }
      const args = Array.isArray(msg.input) ? msg.input : [msg.input]
      coveredSet = new Set()
      retLine = null
      try {
        const val = compiledFn(...args)
        process.stdout.write(JSON.stringify({
          ok: true,
          outcome: { value: normalizeOutcomeValue(val) },
          covered_lines: Array.from(coveredSet).sort((a, b) => a - b),
          returnLine: retLine,
        }) + '\n')
      } catch (err) {
        const name = err && err.name ? String(err.name) : 'Error'
        const fatal = name === 'ReferenceError' || name === 'SyntaxError'
        process.stdout.write(JSON.stringify({
          ok: !fatal,
          outcome: { exception: name },
          covered_lines: Array.from(coveredSet).sort((a, b) => a - b),
          returnLine: retLine,
          ...(fatal ? { error: `${name}: ${err.message}` } : {}),
        }) + '\n')
      }
    } catch (err) {
      process.stdout.write(JSON.stringify({ ok: false, error: String(err) }) + '\n')
    }
  })
}

const { mode } = parseFlags(process.argv.slice(2))
if (mode === 'worker') {
  handleWorker()
} else {
  const payload = JSON.parse(fs.readFileSync(0, 'utf8'))
  if (mode === 'inspect') {
    process.stdout.write(JSON.stringify(handleInspect(payload)))
  } else if (mode === 'run') {
    process.stdout.write(JSON.stringify(handleRun(payload)))
  } else if (mode === 'structure') {
    process.stdout.write(JSON.stringify(handleStructure(payload)))
  } else {
    throw new Error(`Unknown mode: ${mode}`)
  }
}
