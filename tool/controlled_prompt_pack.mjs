export function buildCoderPrompt({ arm, task, contract, nlContract, plan, docExcerpt, feedback }) {
  const sections = [
    '# Refactoring task',
    task.description.trim(),
    '',
    '# Constraints',
    '- Follow the refactoring task. Do not add features or fix unrelated bugs.',
    `- Touch at least these files: ${task.scopeFiles.join(', ')}`,
    `- Task type: ${task.taskType}`,
  ]

  if (arm === 'doc-assisted' || arm === 'spec-context' || arm === 'nl-contract' || arm === 'full') {
    sections.push('', '# Project documentation excerpt', docExcerpt?.trim() || '(no README excerpt)')
  }
  if (arm === 'spec-context' || arm === 'full') {
    sections.push('', '# Approved behavioral contract (structured)', JSON.stringify(contract.approved, null, 2))
  }
  if (arm === 'nl-contract') {
    sections.push('', '# Behavioral contract (natural language)', nlContract)
  }
  if (arm === 'full') {
    sections.push('', '# Recovered return rules that the edit must preserve')
    const rules = plan.returnRules?.length
      ? plan.returnRules
      : [...new Set((contract.approved || []).map((item) => item.condition).filter(Boolean))].map((condition) => ({ condition, result: null }))
    for (const rule of rules) {
      sections.push(rule.result ? `- \`${rule.condition}\` returns \`${rule.result}\`` : `- \`${rule.condition}\``)
    }
    for (const line of plan.fallbackReturns || []) sections.push(`- keep \`${line}\``)
    if (plan.callerRewrites?.length) {
      sections.push('', '# Call sites that must load the moved module')
      for (const item of plan.callerRewrites) {
        sections.push(`- ${item.file}: replace \`${item.from}\` with \`${item.to}\``)
      }
    }
  }
  if (feedback) {
    sections.push('', '# Previous attempt rejected', feedback)
  }
  sections.push('', '# Output', 'Edit the scoped source files with Write. Do not read or modify the test directory. Do not run the test suite. Do not explain.')
  return sections.join('\n')
}