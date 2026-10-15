# SECSA

SECSA (Self-Evolving Cognitive Student Agent) is a graph-grounded cognitive
student agent for learner response simulation.

The current research line targets a CCF-A paper:

**Graph-Grounded Self-Evolving Cognitive Student Agent for Learner Response Simulation**

The main experimental setting is DBE-KT22, with Agent4Edu as the primary
baseline. The older physics data and legacy entrypoints are preserved for
compatibility only. Historical prototype assets live in `archive/legacy/` and
should not drive the paper narrative.

## Start Here

- [docs/COLLABORATOR_BRIEFING.md](docs/COLLABORATOR_BRIEFING.md): current research decisions, implemented prototype, historical results, known risks, and unresolved method choices for new collaborators.
- [docs/COLLABORATOR_AI_PROMPT.md](docs/COLLABORATOR_AI_PROMPT.md): a copyable read-only onboarding prompt for a collaborator's AI.
- [docs/MIGRATION_HANDOFF.md](docs/MIGRATION_HANDOFF.md): later research discussion and migration context. The competing-error-hypotheses method remains unapproved.
- [ROADMAP.md](ROADMAP.md): authoritative project roadmap and implementation protocol.
- [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md): directory responsibilities and recommended reading order.
- [docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md): paper structure, research questions, and artifact map.
- [docs/HARNESS_ARCHITECTURE.md](docs/HARNESS_ARCHITECTURE.md): shared experiment boundary for SECSA and baselines.
- [docs/AGENT4EDU_BASELINE.md](docs/AGENT4EDU_BASELINE.md): Agent4Edu export/run/import workflow.
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md): environment variables, cached models, and reproducible run commands.
- [docs/GRAPH_SCHEMA.md](docs/GRAPH_SCHEMA.md): DBE-KT22 graph fields and cognitive-state semantics.

The prototype and small smoke results described below do not establish the
paper claims. Read the collaborator briefing before planning experiments or
refactoring. A Git clone excludes the raw dataset, local Agent4Edu checkout,
embedding cache, and current `artifacts/runs/` bundles; their presence on the
original working machine does not imply they are available in a fresh clone.

The root launcher is intentionally thin:

```bash
python3 main.py
python3 main.py plan
python3 main.py inspect --target builder
```

It points to the DBE-KT22 paper line and delegates real work to package modules
and experiment runners.

## Repository Layout

First-glance rule: read `secsa/`, `experiments/`, `configs/`, `tests/`, and
`docs/` as the project; treat `data/`, `third_party/`, `artifacts/`, and
`archive/` as local inputs, generated outputs, or historical reference.

| Area | Files | Responsibility |
| --- | --- | --- |
| Source package | `secsa/` | SECSA model, harness contracts, datasets, baselines, evaluation, and legacy compatibility modules |
| Experiment runners | `experiments/` | reproducible scripts for suites, baselines, tables, analyses, ablations, and audits |
| Configs | `configs/` | dataset and paper-suite presets |
| Tests | `tests/` | deterministic regression tests |
| Docs | `docs/` | architecture, environment, graph schema, Agent4Edu workflow, and paper outline |
| Local data | `data/raw/` | downloaded DBE-KT22 raw files, ignored by git |
| Generated artifacts | `artifacts/` | run bundles, graph snapshots, caches, and obsolete-run indexes |
| Third-party code | `third_party/` | local external baseline checkouts such as Agent4Edu, ignored by git |
| Historical archive | `archive/legacy/` | old physics prototype, old graph snapshots, and presentation material |
| Thin launchers | `main.py`, `secsa_*.py` | convenience and backward-compatible entrypoints |

The active default graph path is `artifacts/graphs/dbe_builder_graph.json`.
Historical graph snapshots are kept under `archive/legacy/graphs/` only for
compatibility checks.

Current reference artifacts:

- SECSA DeepSeek V4 Flash local reference: `artifacts/runs/deepseek_secsa_smoke_50_trigger_gated_map/report.json`
- Agent4Edu comparison smoke: `artifacts/runs/agent4edu_deepseek_smoke_all5/summary.json`
- Deterministic KT baselines: `artifacts/runs/dbe_paper_main/`

## Verification

Run deterministic tests:

```bash
python3 -m pytest tests
```

Run compile checks:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/secsa_pycache python3 -m compileall \
  secsa experiments main.py secsa_evaluator.py secsa_evolution.py \
  secsa_kg_modules.py secsa_kg_config.py secsa_entry.py \
  secsa_kg_builder.py secsa_reasoner.py
```

## Paper Smoke Suite

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_smoke.json \
  --output-dir artifacts/runs/dbe_paper_smoke

python3 experiments/build_paper_tables.py \
  --suite-summary artifacts/runs/dbe_paper_smoke/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_smoke/tables
```

## SECSA Ablations

```bash
python3 experiments/run_secsa_ablation_suite.py \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --run-dir artifacts/runs/secsa_ablation_suite

python3 experiments/build_ablation_tables.py \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json \
  --output-dir artifacts/runs/secsa_ablation_suite/tables
```

## Paper Readiness Audit

Before using any run as paper evidence:

```bash
python3 experiments/audit_paper_readiness.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json
```

The audit exits with a non-zero status until required runs, tables, analyses,
prediction coverage, actual matched evaluation size, LLM credentials,
Agent4Edu checkout, and embedding cache are ready.

## External Prerequisites For Full Paper Runs

Local secrets and machine-specific paths should be configured through the
project-local `.env` file. Start from the tracked template:

```bash
cp .env.example .env
```

The real `.env` file is ignored by git and is loaded automatically by SECSA
entrypoints. Existing shell environment variables override `.env` values.

LLM-enabled SECSA and direct-LLM runs require credentials configured through
`.env` or environment variables, for example `SECSA_LLM_API_KEY`,
`SECSA_DEEPSEEK_API_KEY`, `DEEPSEEK_API_KEY`, or `OPENAI_API_KEY`. DeepSeek V4
Flash is the default low-cost development backend, but paper-suite commands can
override the active basemodel:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --run-id secsa_static_vs_evolving \
  --llm-provider deepseek \
  --llm-model deepseek-v4-pro \
  --llm-thinking enabled \
  --llm-reasoning-effort high
```

Paper runs should record `SECSA_LLM_PROVIDER`, `SECSA_LLM_MODEL`, thinking
mode, and reasoning effort for every LLM-enabled artifact.

Agent4Edu runs require a local official checkout configured with
`AGENT4EDU_ROOT`. Paper-level Agent4Edu runs should use a real provider through
`AGENT4EDU_LLM_PROVIDER`; `mock` is only for bridge smoke tests. The official
subprocess should use `AGENT4EDU_PYTHON=python3.12` on this machine because the
official repository uses Python 3.10+ syntax.

Offline smoke runs can verify graph loading, trace capture, evolution, tables,
and artifact plumbing, but missing LLM credentials may produce empty final
responses and missing prediction metrics. Main LLM paper runs are configured to
fail fast on backend errors so connection failures do not become result
artifacts.
