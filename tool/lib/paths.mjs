import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))

export const ROOT = path.resolve(HERE, '..', '..', '..', '..')
export const CLONE_DIR = path.join(ROOT, 'research', 'dataset', 'formal-clones')
export const COMPONENT_DIR = path.join(ROOT, 'research', 'experiments', 'component')
export const DATASETS_DIR = path.join(COMPONENT_DIR, 'datasets')
export const RUNS_DIR = path.join(COMPONENT_DIR, 'runs')
export const RESULTS_DIR = path.join(ROOT, 'research', 'results')

export function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, ''))
}

export function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, JSON.stringify(value, null, 2), 'utf8')
}

export function readJsonl(file) {
  if (!fs.existsSync(file)) return []
  return fs
    .readFileSync(file, 'utf8')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line))
}

export function writeJsonl(file, rows) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, rows.map((row) => JSON.stringify(row)).join('\n') + '\n', 'utf8')
}