# AGENTS.md

This file gives coding agents the working rules for this repository. The
authoritative research and implementation plan is `ROADMAP.md`; read it before
making non-trivial changes.

## Project Direction

SECSA (Self-Evolving Cognitive Student Agent) is currently a CCF-A paper
project about learner response simulation, not a generic physics problem
solver.

Current paper line:

- Title direction: Graph-Grounded Self-Evolving Cognitive Student Agent for
  Learner Response Simulation
- Main dataset: DBE-KT22
- Primary baseline: Agent4Edu
- Legacy physics files are preserved for compatibility and exploratory history
  only.

The core research object is:

```text
Pi_t = (G_t, M_t, P, Psi)
```

- `G_t`: bipolar cognitive graph
- `M_t`: cognitive state over graph nodes and edges
- `P`: perception and actuation
- `Psi`: evolution function after feedback

Do not change this formulation, the DBE-KT22 task boundary, the Agent4Edu
baseline protocol, or the mastery semantics without first updating
`ROADMAP.md` through discussion.

## Repository Map

- `secsa/core/`: builder, reasoner, cognitive state, traces, harness contracts,
  and agent ports
- `secsa/reasoning/`: controller, executor, state, actuation, and orchestration
  for the cognitive reasoner
- `secsa/actuation/`: visible-choice selection and auditable domain rules
- `secsa/harness/`: harness helper logic such as student-context formatting
- `secsa/datasets/`: DBE-KT22 episode construction plus legacy physics adapter
- `secsa/evaluation/`: deterministic DBE metrics, statistics, and paper
  analyses
- `secsa/baselines/`: majority, direct LLM, and Agent4Edu bridge
- `secsa/evolution/`: harness adapter for SECSA evolution
- `secsa/legacy/`: compatibility code for older KG, oracle, and evolution
  imports; do not add new paper logic here
- `experiments/`: reproducible runners for suites, tables, analyses, ablations,
  baselines, and audits
- `configs/experiments/`: paper smoke and main suite presets
- `docs/`: architecture, environment, graph schema, Agent4Edu workflow, and
  paper outline
- `data/raw/`: local downloaded datasets such as DBE-KT22
- `third_party/`: local external baseline checkouts such as Agent4Edu
- `artifacts/`: generated runs, graph snapshots, caches, and obsolete-run
  indexes
- `archive/legacy/`: historical physics prototype, old graph snapshots, and
  presentation material
- Root compatibility wrappers such as `secsa_kg_builder.py` and
  `secsa_reasoner.py` should remain thin.

## Common Commands

Run deterministic tests:

```bash
python3 -m pytest tests
```

Compile the package and compatibility entrypoints:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/secsa_pycache python3 -m compileall secsa experiments main.py secsa_evaluator.py secsa_evolution.py secsa_kg_modules.py secsa_kg_config.py secsa_entry.py secsa_kg_builder.py secsa_reasoner.py
```

Inspect DBE inputs without running LLM reasoning:

```bash
python3 -m secsa.core.builder --dataset dbe_kt22 --inspect-only --preview-problems 1
python3 -m secsa.core.reasoner --dataset dbe_kt22 --inspect-only --preview-problems 1
```

Dry-run the main paper suite:

```bash
python3 experiments/run_paper_suite.py --config configs/experiments/dbe_paper_main.json --dry-run
```

Audit paper readiness:

```bash
python3 experiments/audit_paper_readiness.py
```

## Engineering Rules

- Prefer cohesive refactors over scattered special-case patches.
- Keep generated runs under `artifacts/runs/` or `/private/tmp`; do not treat
  generated artifacts as source.
- Use deterministic tests for local changes before expensive LLM experiments.
- Keep secrets out of source files. Use environment variables documented in
  `docs/ENVIRONMENT.md`.
- Preserve fair baseline boundaries: exported visible Agent4Edu inputs and
  hidden truth files must stay separate.
- If a change affects the research question, task definition, module boundary,
  core metrics, cognitive-state semantics, or baseline protocol, stop and
  discuss before implementing.

## Current External Blockers

Full paper-level runs still require:

- LLM credentials such as `SECSA_DEEPSEEK_API_KEY`
- `AGENT4EDU_ROOT` pointing to an official local Agent4Edu checkout
- `SECSA_CACHE_DIR` pointing to a local embedding model cache

Offline smoke runs can verify graph loading, harness plumbing, traces,
evolution updates, tables, and audits, but they cannot replace real
LLM-enabled SECSA and Agent4Edu results.
