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
  if (arm === 'nl-contract') {
    sections.push(
      '',
      '# Behavioral specification to preserve (natural language)',
      'Preserve the required input-output behavior summarized below when refactoring:',
      nlContract
    )
  }
  if (arm === 'spec-context' || arm === 'full') {
    sections.push(
      '',
      '# Behavioral specification to preserve (structured)',
      'Preserve the required input-output rules listed below when refactoring:',
      JSON.stringify(contract.approved, null, 2)
    )
  }
  if (arm === 'full') {
    sections.push('', '# Recovered return rules to preserve')
    const rules = plan.returnRules?.length
      ? plan.returnRules
      : [...new Set((contract.approved || []).map((item) => item.condition).filter(Boolean))].map((condition) => ({
          condition,
          result: null,
        }))
    for (const rule of rules) {
      sections.push(rule.result ? `- \`${rule.condition}\` returns \`${rule.result}\`` : `- \`${rule.condition}\``)
    }
    for (const line of plan.fallbackReturns || []) sections.push(`- default: \`${line}\``)
  }
  if (feedback) {
    sections.push('', '# Previous attempt rejected', feedback)
  }
  sections.push(
    '',
    '# Output',
    'Edit the scoped source files. Do not read or modify the test directory. Do not run the test suite. Do not explain.'
  )
  return sections.join('\n')
}
