# ICSME 2027 replication package (anonymized)

This package supports verification of the empirical claims in:

**Specification-Centric Behavior-Preserving Software Refactoring: Recovered
Specifications as Live Constraints in LLM-Assisted Maintenance** (ICSME 2027 submission).

It is a **Simple Package** in the ICSME artifact taxonomy: aggregated results,
recompute scripts, and corpus metadata. Re-running the full LLM agent study is
**not** required to check the numbers in the paper; re-running the baseline builder
**is** sufficient for arithmetic verification.

Paper link: included in the submission PDF (double-blind; no author PDF in this
mirror during review).

## Package inventory

| Path | Role |
|------|------|
| `README.md` | This file: requirements, installation, reproduction steps |
| `LICENSE.md` | CC BY 4.0 |
| `aggregated-metrics.md` | Human-readable summary of all headline rates |
| `corpus-list.json` | 59 real-library tasks: language, upstream repo, mined file (no local paths) |
| `protocol/measurement-definitions.md` | Outcome labels and setting names |
| `metrics/paper-baseline.json` | Single derived file matching every paper table number |
| `metrics/tier3-real.json` | Tier-3 aggregate verdict (59 libraries, 5 settings) |
| `metrics/tier2-labs-js.json` | Tier-2 JavaScript controlled labs (10 tasks) |
| `metrics/tier2-labs-polyglot.json` | Tier-2 polyglot controlled labs (30 tasks) |
| `metrics/tier1-summary.json` | Tier-1 mechanism aggregates (95 tasks, no LLM) |
| `scripts/build_paper_baseline.mjs` | Rebuild `paper-baseline.json` from tier-2/3 inputs |
| `scripts/verify_baseline.mjs` | Assert key equalities (Table I, RQ2–RQ4 headlines) |

### Deliberately omitted (anonymity / size)

- API keys, prompts tied to institutional endpoints, and per-run agent transcripts.
- Full Tier-1 per-function rows (~8k lines); Tier-1 totals are in `tier1-summary.json`.
- Cloned upstream repositories and lab harnesses (task metadata lists public sources).

For **Research Object Reviewed**, reviewers can verify headline statistics without GPU
or paid API access in under **15 minutes** on a laptop.

## Requirements

- **OS:** Windows, Linux, or macOS.
- **Software:** Node.js 18+ (tested with Node 20).
- **Hardware:** Any machine with 512 MB free disk and 1 GB RAM for scripts; no GPU.
- **Network:** Optional; only needed if you fetch upstream repos to extend the study.

## Installation

```bash
cd <unpack-directory>
node --version   # expect v18+
```

Smoke test:

```bash
node scripts/verify_baseline.mjs
```

Expected: `OK` on the console with no thrown errors.

Configuration tested: Node 20.x on Windows 11 and Ubuntu 22.04.

## Reproducing paper statistics (step-by-step)

Each step lists **input → command → output → paper claim**.

### Step 1: Tier-3 primary table (Section V, Table I)

| Input | `metrics/tier3-real.json` |
| Output | Counts `H1_behavioralSuccessRates` per setting |
| Paper | Table I rows `44/59` … `58/59` |

```bash
node -e "const j=require('./metrics/tier3-real.json');console.log(j.H1_behavioralSuccessRates)"
```

### Step 2: Regenerate unified baseline

| Input | `metrics/tier2-labs-js.json`, `metrics/tier2-labs-polyglot.json`, `metrics/tier3-real.json` |
| Command | `node scripts/build_paper_baseline.mjs` |
| Output | `metrics/paper-baseline.json` |
| Paper | All combined tier-2 rates, H4/H5 summaries in Evaluation |

```bash
node scripts/build_paper_baseline.mjs
```

Paths in the script are relative to the package root when run from `scripts/..`.

### Step 3: Automated check of headline equalities

| Command | `node scripts/verify_baseline.mjs` |
| Paper | RQ1 gap 58 vs 48; RQ3 eleven silent-breakage cases; RQ4 recovery 9.7 s |

### Step 4: Corpus coverage (Section IV)

| Input | `corpus-list.json` |
| Output | 59 tasks, language histogram |
| Paper | “59 open-source libraries in five languages” |

```bash
node -e "const c=require('./corpus-list.json');console.log(c.count,c.languages)"
```

### Step 5: Tier-1 mechanism (feasibility only)

| Input | `metrics/tier1-summary.json` |
| Paper | Introduction / design: 95 mechanism tasks; 100% unsafe reject under full |

Tier-1 does **not** feed the Tier-3 headline claims; see `aggregated-metrics.md`.

## Mapping claims → files

| Claim in paper | File / field |
|----------------|--------------|
| 58/59 behavior-preserving (full) | `tier3-real.json` → `H1_behavioralSuccessRates.full` |
| 48/59 spec-context baseline | `H1_behavioralSuccessRates.spec-context` |
| Gap 0.169 | `H1_gap_vs_best_baseline` |
| 11 silent-breakage cases | `H4_testPassButHiddenBreak.cases` |
| Complex-task gap 0.25 | `H2_behavioralGap.highStructuralGap` |
| Recovery 9.7 s | `H5_costTotals.specRecoveryMs` |
| Tier-2 40/40 full | `paper-baseline.json` → `tier2_controlled_labs.behavioralSuccessRates.full` |

## Anonymity

- No author names, affiliations, or funding text in this package.
- No institutional API hostnames or tokens.
- `corpus-list.json` uses only public GitHub coordinates.

## Persistent archival (post-review)

For the IEEE **Open Research Object** badge, upload the zip from `pack.ps1` to Zenodo
(see `upload-zenodo.ps1`) and cite the DOI in the camera-ready Data Availability block.

For double-blind review, use [4open.science](https://anonymous.4open.science/) per
`PUBLISH-4OPEN.md`.