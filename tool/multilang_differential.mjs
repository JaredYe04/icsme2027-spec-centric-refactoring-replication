import { runCases } from '../../../method/lifecycle.mjs'

export function evaluateDifferential(files, cases) {
  if (!cases?.length) return { differentialFail: false, failed: [], unchecked: [] }
  const result = runCases(files, cases)
  return {
    differentialFail: result.failed.length > 0,
    failed: result.failed,
    unchecked: result.unchecked,
  }
}