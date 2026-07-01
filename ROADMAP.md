# SECSA Project Roadmap

> Audience: human researchers, engineering collaborators, and vibecoding agents.
> Purpose: guide SECSA from the current research prototype to a CCF-A paper-level system.
> Current main line: Agent4Edu-aligned learner response simulation, with DBE-KT22 as the active paper adapter.
> Last updated: 2026-07-01.

## 1. North Star

SECSA is a graph-grounded, self-evolving cognitive student agent. The project should not be developed as a generic problem solver. Its paper-level objective is:

**Graph-Grounded Self-Evolving Cognitive Student Agent for Learner Response Simulation**

The central research question is:

> Compared with LLM-only learner agents such as Agent4Edu, can an explicit cognitive graph and self-evolving cognitive state produce learner responses that are more accurate, more stable, more interpretable, and closer to real student error distributions?

The main experimental domain is DBE-KT22. The core harness is dataset-agnostic: `Episode`, `ProblemContext`, `StudentProfile`, `AgentRunResult`, and `EvaluationPacket` should remain reusable for other learner-response datasets. DBE-KT22-specific code belongs in dataset adapters, evaluators, and experiment presets. The older physics data is historical exploration material and should not drive the main paper narrative.

## 2. Paper Positioning

### 2.1 Baseline Anchor

Agent4Edu is the primary learner-agent baseline. SECSA should be compared against Agent4Edu under the same learner-response simulation boundary:

- same student history
- same current question
- same options
- same hidden ground truth
- same train/validation/test split
- same metrics

Exported baseline inputs must keep visible cases and hidden truth in separate files. Do not give `secsa_eval_truth.jsonl` to Agent4Edu or other predictive baselines.

Agent4Edu represents an LLM-powered learner-agent route based on profile, memory, and action simulation. SECSA must differentiate itself through:

- explicit bipolar cognitive graph
- cognitive state over graph nodes and edges
- interpretable reasoning trace
- misconception and slip mechanisms
- self-evolution after feedback

Knowledge tracing baselines are also required because DBE-KT22 is a KT dataset. The local main suite should include classic BKT and Rasch/IRT. Server-side experiments should additionally import deep KT baselines such as DKT, DKVMN, SAKT, AKT, and SimpleKT through the external prediction importer when their preprocessing and split can be aligned with the SECSA harness.

Recent literature guidance:

- DBE-KT22 frames the dataset around knowledge tracing and learner performance prediction: https://arxiv.org/abs/2208.12651
- pyKT emphasizes standardized preprocessing and warns that wrong KT evaluation settings can inflate results through leakage: https://arxiv.org/abs/2206.11460
- SAKT and AKT are representative attention-based KT baselines for sequence modeling and interpretability: https://arxiv.org/abs/1907.06837 and https://arxiv.org/abs/2007.12324
- Agent4Edu is the primary LLM learner-agent baseline for response-data generation and simulation: https://arxiv.org/abs/2501.10332
- Emerging education-agent simulators should be treated as optional secondary baselines only when their code and task boundary can be aligned without changing SECSA's main response-simulation protocol.

### 2.2 Recommended Claim

The recommended paper claim is not "SECSA solves questions better." The claim is:

> SECSA simulates learner responses with an explicit, inspectable cognitive mechanism, and its self-evolution improves response simulation and error realism over static or LLM-only learner agents.

### 2.3 Minimum Contribution Set

A credible paper should contain at least four contributions:

1. A cognitive student agent formulation: `Pi_t = (G_t, M_t, P, Psi)`.
2. A bipolar knowledge graph that represents correct strategies and misconception strategies.
3. A dual-layer controller/executor that produces traceable learner responses.
4. A self-evolution loop that updates mastery, memory, triggers, errors, and chunks from feedback.

## 3. Non-Negotiable Project Principles

These rules are for both human contributors and coding agents.

### 3.1 Roadmap Discipline

Implementation should follow this roadmap. If an implementation discovery requires changing the research question, task definition, module boundary, key metric, cognitive-state semantics, or baseline protocol, stop and update this roadmap before continuing.

### 3.2 Clean Project Rule

Do not accumulate one-off patches. If a feature naturally touches multiple modules, create or refactor the appropriate abstraction instead of scattering special cases.

Keep the project clean:

- move obsolete draft files or redundant generated material into a dedicated pending-deletion folder when user confirmation is needed
- delete obsolete files only when deletion is clearly safe or explicitly approved
- merge redundant notes
- prefer stable package modules over loose scripts
- keep generated artifacts out of core code
- avoid duplicate schema definitions
- keep compatibility wrappers thin

### 3.3 Verification Rule

Every meaningful code change should have a verification path. Prefer lightweight deterministic tests before expensive LLM experiments.

Current basic verification commands:

```bash
python3 -m pytest tests
PYTHONPYCACHEPREFIX=/private/tmp/secsa_pycache python3 -m compileall secsa experiments main.py secsa_evaluator.py secsa_evolution.py secsa_kg_modules.py secsa_kg_config.py secsa_entry.py secsa_kg_builder.py secsa_reasoner.py
python3 -m secsa.core.builder --dataset dbe_kt22 --inspect-only --preview-problems 1
python3 -m secsa.core.reasoner --dataset dbe_kt22 --inspect-only --preview-problems 1
```

### 3.4 Secret Handling

No API key or credential may be stored in source files. LLM credentials must come from environment variables such as:

- `SECSA_LLM_API_KEY`
- `SECSA_LLM_PROVIDER`
- `SECSA_LLM_MODEL`
- `SECSA_LLM_TEMPERATURE`
- `SECSA_LLM_REASONING_EFFORT`
- `SECSA_LLM_THINKING`
- `SECSA_DEEPSEEK_API_KEY`
- `DEEPSEEK_API_KEY`
- `OPENAI_API_KEY`
- `SECSA_LLM_BASE_URL`
- `DEEPSEEK_BASE_URL`

DeepSeek V4 Flash is the default low-cost development backend, with DeepSeek V4 Pro reserved for stronger comparison runs. Paper-scale experiments should keep the same OpenAI-compatible interface, select the active basemodel through runner command-line options, and record the provider, model, base URL, thinking mode, and reasoning effort used by every LLM-enabled run. If no key is configured, the LLM backend should fail softly for offline tests and deterministic smoke runs.

Smoke runners should avoid implicit model downloads. For SECSA runs that need SentenceTransformer, prefer a local model cache by default and require an explicit flag for first-time download.

## 4. System Narrative

SECSA is a dynamic agent:

```text
Pi_t = (G_t, M_t, P, Psi)
```

Where:

- `G_t`: a four-layer heterogeneous cognitive graph.
- `M_t`: cognitive state, including mastery, confidence, priors, and friction.
- `P`: perception and actuation, including embedding retrieval, LLM execution, local computation, and structured output.
- `Psi`: evolution function that updates the agent after feedback.

For DBE-KT22 learner response simulation, SECSA receives:

- a student history prefix
- a current question
- answer choices
- KC labels
- difficulty and metadata

SECSA outputs:

- predicted correctness
- predicted selected choice
- final answer text
- cognitive trace
- optional graph/state updates after evaluation

## 5. Core Cognitive Semantics

### 5.1 Mastery

`mastery` has one unified interpretation:

- positive or neutral nodes: competence/mastery of a concept, strategy, or skill
- negative nodes: resistance to the misconception represented by that node

Thus a negative strategy becomes more attractive when its resistance mastery is low:

```text
negative_strategy_attraction = trigger_score * (1.2 - mastery)
```

Error tendency is not stored as `mastery`. It is stored separately as `misconception_prior`.

### 5.2 Evidence-to-State Mapping

Builder evidence should map into cognitive state as follows:

```text
confidence = support_size / (support_size + 5)
success_prior = confidence * cohort_accuracy
misconception_prior = confidence * (1 - cohort_accuracy)
mastery = clamp(0.05, 0.95, 0.5 * (1 - confidence) + cohort_accuracy * confidence)
```

Positive nodes:

```text
prior_strength = success_prior
mastery_semantics = competence
```

Negative nodes:

```text
prior_strength = misconception_prior
mastery_semantics = misconception_resistance
```

This keeps the reasoner and paper semantics aligned.

## 6. Architecture Overview

### 6.1 Current Package Layout

Current important modules:

| Area | Files | Responsibility |
| --- | --- | --- |
| compatibility entrypoints | `secsa_kg_builder.py`, `secsa_reasoner.py`, `secsa_entry.py` | preserve old commands and import paths |
| root launcher | `main.py` | thin paper-line navigation, suite dry-run, inspect, and audit helper for the active dataset adapter |
| builder core | `secsa/core/builder.py`, `secsa/core/builder_types.py`, `secsa/core/config.py` | graph construction |
| cognitive state | `secsa/core/state.py` | evidence-to-mastery mapping |
| reasoner | `secsa/core/reasoner.py`, `secsa/reasoning/` | public reasoner wrapper plus split controller, executor, state, and actuation modules |
| actuation | `secsa/actuation/` | visible-choice mapping and auditable domain rules |
| harness contracts | `secsa/core/harness.py` | episode/result/evaluation data boundary |
| agent ports | `secsa/core/ports.py`, `secsa/harness/` | harness wrappers and student-context helpers |
| DBE dataset adapter | `secsa/datasets/dbe_kt22.py`, `secsa/datasets/episodes.py` | DBE-KT22 parsing and generic episode construction |
| physics dataset | `secsa/datasets/physics.py` | legacy exploratory adapter |
| evaluation | `secsa/evaluation/`, `secsa_evaluator.py` | deterministic DBE metrics plus legacy oracle evaluator |
| baselines | `secsa/baselines/` | majority, Rasch/IRT, BKT, direct LLM, Agent4Edu bridge, and generic external prediction import |
| experiments | `experiments/` | runnable experiment entrypoints |
| evolution | `secsa/evolution/`, `secsa_evolution.py` | harness-to-evolution adapter plus five-dimensional evolution prototype |
| LLM/embed tools | `secsa/core/llm_backends.py`, `secsa/legacy/kg_modules.py` | OpenAI-compatible LLM configuration plus legacy embedding/reasoning tools |
| legacy compatibility | `secsa/legacy/`, root `secsa_*.py` wrappers | old import paths and physics-era internals behind thin wrappers |
| data | `data/raw/` | local downloaded datasets such as DBE-KT22 |
| third-party baselines | `third_party/` | local external repositories such as Agent4Edu |
| artifacts | `artifacts/README.md`, `artifacts/runs/`, `artifacts/graphs/`, `artifacts/cache/` | generated experiment outputs, graph snapshots, and caches |
| archive | `archive/legacy/` | archived physics prototype, old graph snapshots, and presentation material |
| docs | `ROADMAP.md`, `docs/HARNESS_ARCHITECTURE.md`, `docs/ENVIRONMENT.md`, `docs/GRAPH_SCHEMA.md`, `docs/AGENT4EDU_BASELINE.md`, `docs/PAPER_OUTLINE.md` | project guidance, harness design, environment setup, graph schema, baseline workflow, and paper-writing plan |

### 6.2 Current Engineering Direction

The project should preserve these module boundaries:

```text
secsa/
  core/
    builder.py
    builder_io.py
    builder_stats.py
    builder_types.py
    config.py
    reasoner.py
    state.py
    traces.py
    harness.py
    llm_backends.py
    ports.py
  reasoning/
    controller.py
    executor.py
    state.py
    actuation.py
    reasoner.py
    legacy_impl.py
  legacy/
    kg_modules.py
    kg_config.py
    evolution_engine.py
    oracle_evaluator.py
  actuation/
    choice_selection.py
    domain_rules.py
  harness/
    student_context.py
  datasets/
    base.py
    dbe_kt22.py
    episodes.py
    physics.py
  evaluation/
    dbe.py
    metrics.py
    paper_analysis.py
    statistics.py
  evolution/
    adapter.py
  baselines/
    majority.py
    irt.py
    bkt.py
    direct_llm.py
    agent4edu.py
    external.py
configs/
experiments/
tests/
docs/
artifacts/
data/
third_party/
archive/
```

Compatibility entrypoints and legacy import paths should stay thin. New
reasoning logic belongs in the focused `secsa/reasoning/` modules; new
visible-choice domain rules belong in `secsa/actuation/domain_rules.py`; new
harness formatting helpers belong in `secsa/harness/`.

## 7. Module Guidance

### 7.1 Dataset Layer

The dataset layer should parse raw educational data into stable internal records.

Current DBE-KT22 facts:

- transaction rows: 161,953
- students: 1,264
- questions: 212
- hidden transactions: 3,564
- available tables: transactions, questions, choices, KCs, question-KC links

Responsibilities:

- load raw sessions
- build question-level problems for graph construction
- build harness episodes for response simulation
- preserve choices and ground truth for deterministic evaluation

Do not put reasoner logic in dataset adapters.

### 7.2 Builder Layer

The builder creates `G_t`.

Pipeline:

1. L0 problem nodes.
2. L1 concept nodes from explicit KC labels or clustering.
3. L2 positive strategies and evidence-triggered negative strategies.
4. L3 atomic rules and traps.
5. cognitive state fields on graph nodes.
6. graph metadata, stats, and config.

Builder outputs must be reproducible. LLM calls should eventually be cached or mockable.

### 7.3 Reasoner Layer

The reasoner implements Controller + Executor.

Controller:

- concept perception
- strategy planning
- trigger matching
- episodic-memory familiarity bonus
- multi-strategy routing

Executor:

- L3 skill sequence execution
- IRT-style slip
- working memory decay
- metacognitive shift
- backtracking
- local computation
- structured final answer synthesis

For DBE-KT22, the executor must evolve from open-form answer synthesis toward multiple-choice response selection.

### 7.4 Harness Layer

The harness defines the experiment boundary shared by SECSA and baselines.
It is not a DBE-only layer. DBE-KT22 is the current adapter/evaluator plugged into this boundary.

Core contracts:

- `StudentProfile`
- `ProblemContext`
- `Episode`
- `AgentRunConfig`
- `AgentRunResult`
- `EvaluationPacket`
- `EvolutionPacket`
- `AgentPort`

The harness should make the following flow possible:

```text
DatasetAdapter -> EpisodeBuilder -> AgentPort -> Evaluator -> Evolution -> ArtifactWriter
```

This is essential for fair Agent4Edu comparison.

### 7.5 Evaluation Layer

The DBE main evaluator should be deterministic where possible.

Minimum evaluation fields:

- predicted correctness
- true correctness
- predicted selected choice
- true selected choice
- correctness accuracy
- choice accuracy
- per-KC aggregates
- per-question aggregates
- wrong-choice distribution

LLM evaluation should only be used for trace plausibility or qualitative analysis, not as the primary correctness metric.

### 7.6 Evolution Layer

Evolution should not be a decorative post-process. It must be experimentally measurable.

Required comparisons:

- static SECSA
- evolving SECSA
- no episodic memory
- no negative strategies
- no working memory decay
- no trigger hybrid matching

## 8. Experiment Plan

### 8.1 Main Task

Learner response simulation on DBE-KT22:

```text
Input:
  student history prefix
  current question
  choices
  KC metadata

Output:
  predicted correctness
  predicted selected choice
  cognitive trace
```

For multiple-choice DBE evaluation, selected-choice prediction is primary. If an
agent does not explicitly emit `predicted_correct`, the evaluator may derive
response correctness from the predicted selected choice and hidden answer key at
evaluation time. This derived correctness must never be exposed to the agent
prompt or reasoning trace.

### 8.2 Baselines

Minimum baselines:

1. majority per question
2. majority per KC
3. IRT/Rasch
4. BKT
5. direct LLM
6. Agent4Edu
7. SECSA-static
8. SECSA-full

Server-side optional baselines:

- deep KT models imported as external predictions: DKT, DKVMN, SAKT, AKT, SimpleKT
- additional LLM education agents imported as external predictions when their visible input protocol can match the SECSA harness
- multiple base models for `direct_llm`, Agent4Edu, and SECSA LLM components, all recorded through `llm.provider`, `llm.model`, and `llm.base_url`

If time is tight, prioritize:

1. Agent4Edu
2. majority baselines
3. BKT and Rasch/IRT
4. direct LLM
5. SECSA-static vs SECSA-full

### 8.3 Metrics

Prediction metrics:

- accuracy
- macro F1
- AUC when probability is available
- Brier score when probability is available
- choice accuracy
- calibration error when confidence is available

Distribution metrics:

- per-question accuracy gap
- per-KC accuracy gap
- wrong-choice JS divergence

Trace metrics:

- trace completion rate
- strategy selection stability
- slip rate by mastery bucket
- misconception-trigger alignment
- qualitative trace plausibility

Evolution metrics:

- static vs evolving gain
- performance over interaction time
- episodic retrieval usefulness
- error consolidation hit rate

Paper reporting should include bootstrap confidence intervals for packet-level
metrics and paired significance tests for per-episode comparisons when two
methods share the same evaluation episodes.

## 9. Implementation Phases

### Phase 0: Reproducibility and Safety

Status: completed initial pass.

Completed:

- moved LLM secrets to environment variables
- added requirements file
- added `.gitignore`
- added config directory
- added smoke tests
- added artifact policy under `artifacts/`
- aligned root launcher and agent instruction files with the DBE-KT22 paper line

Remaining:

- no current Phase 0 item

### Phase 1: Unified Cognitive State

Status: completed initial pass.

Completed:

- added `secsa/core/state.py`
- connected builder state mapping
- added tests for positive and negative mastery semantics
- confirmed negative `mastery` means misconception resistance

Remaining:

- regenerate canonical graph artifacts with the new state schema
- no documentation gap remains; see `docs/GRAPH_SCHEMA.md`

### Phase 2: Harnessed DBE Response Simulation

Status: in progress.

Completed:

- added harness dataclasses
- added DBE episode builder
- added deterministic DBE response evaluator
- added majority-per-question baseline
- added majority baseline runner
- added JSON/JSONL artifact writing
- added aggregate reporting for per-question and per-KC metrics
- added first `SECSAAgentPort` wrapper
- added wrong-choice distribution metrics
- added small `SECSAAgentPort` smoke runner
- added auditable DBE multiple-choice selection for SECSA outputs
- added reusable experiment run manifests under `artifacts/runs/`
- added Agent4Edu DBE export/import bridge
- aligned Agent4Edu export schema with the official `Code/main.py` data contract
- added majority-per-KC baseline
- added Rasch/IRT baseline with visible-history ability and train-time item/KC difficulty
- added BKT baseline and runner as the local classic KT baseline
- added direct-LLM baseline
- added generic external prediction importer for server-side deep KT and additional agent baselines
- added environment documentation for cached embedding models and offline smoke runs
- added graph schema documentation for cognitive-state fields
- verified deterministic DBE-KT22 baseline smoke runs after DeepSeek setup
- completed full local `dbe_paper_main` deterministic baselines for majority-question, majority-KC, Rasch/IRT, and BKT

Next:

- import at least one deep KT result through `external_predictions` if server-side preprocessing is available

### Phase 3: Agent4Edu Baseline

Status: bridge implemented; real-provider smoke verified; paper-scale coverage pending.

Completed:

- export DBE episodes to Agent4Edu-compatible data
- import Agent4Edu outputs into SECSA evaluation packets
- keep visible evaluation cases separate from hidden truth
- confirm the official Agent4Edu entrypoint: `python Code/main.py --data-dir ... --result-dir ...`
- add a one-command wrapper for local official Agent4Edu runs
- verify the official bridge with a mock-provider smoke run and `python3.12`
- map SECSA's unified LLM config into the Agent4Edu subprocess environment
- support OpenAI-compatible Agent4Edu runs without requiring the `openai` Python package in `python3.12`
- verify a DeepSeek V4 Flash Agent4Edu smoke at `artifacts/runs/agent4edu_deepseek_smoke`

Remaining:

- run paper-scale Agent4Edu with `students=all`, match-coverage gates, and a server-sized API budget

### Phase 4: SECSA Full Pipeline

Status: in progress.

Completed:

- harden `Episode -> SECSAReasoner -> AgentRunResult`
- support DBE multiple-choice answer selection without leaking answer labels
- normalize SECSA reasoning traces into JSON-friendly harness traces
- connect DBE evaluator feedback to the evolution engine through `secsa.evolution`
- add optional evolving mode and evolution packet artifacts to the SECSA smoke runner
- add a static-vs-evolving SECSA comparison runner with isolated evolving graph artifacts
- verify offline static-vs-evolving SECSA smoke with a local graph and cached embedding model
- add OpenAI-compatible LLM backend configuration shared by SECSA and direct LLM runs
- add `experiments/check_deepseek_secsa_smoke.py` as the DeepSeek-backed SECSA smoke gate
- verify a DeepSeek V4 Flash SECSA smoke through the explicit smoke gate
- verify DeepSeek V4 Flash static-vs-evolving SECSA on 50 DBE episodes / 5 held-out evaluation episodes
- add evidence-gated negative-strategy selection and MAP controller decisions for stable learner-response prediction
- verify `artifacts/runs/deepseek_secsa_smoke_50_trigger_gated_map/report.json`: static SECSA reaches 0.6 choice accuracy, 0.8 correctness accuracy, and 0.8 macro-F1; evolving SECSA reaches 0.8 choice accuracy, 1.0 correctness accuracy, and 1.0 macro-F1 on the 5 held-out local smoke cases

Remaining:

- add configurable execution/API budgets before server-scale SECSA LLM runs if long metacognitive shift chains remain expensive
- scale the DeepSeek static-vs-evolving SECSA run beyond the local smoke before promoting the result into paper tables

### Phase 5: Paper Experiments

Status: scaffold ready; LLM-enabled main runs pending.

Completed:

- add JSON paper suite presets under `configs/experiments/`
- add `experiments/run_paper_suite.py` for reproducible suite execution
- add suite-level artifact summaries and per-run manifests
- add `experiments/build_paper_tables.py` to aggregate suite manifests into JSON/CSV/Markdown table drafts
- add macro F1, AUC, Brier score, and expected calibration error to evaluation summaries and paper tables
- add bootstrap confidence intervals and paired permutation significance tests to paper-table outputs
- add `experiments/build_paper_analyses.py` for run-level and suite-level trace, error-realism, qualitative-case, and evolution-over-time analysis artifacts
- add controlled SECSA ablation switches and `experiments/run_secsa_ablation_suite.py`
- add `experiments/build_ablation_tables.py` for ablation table drafts
- add `docs/PAPER_OUTLINE.md` to connect paper claims, sections, tables, figures, and artifact commands
- add `experiments/audit_paper_readiness.py` as a strict gate before paper reporting
- verify `dbe_paper_smoke` end-to-end through suite execution, paper tables,
  paper analyses, and the expected failing readiness audit
- verify a local offline SECSA ablation smoke with `full` and
  `no_negative_strategies`, plus ablation table generation
- add Rasch/IRT to paper suite presets, table generation, and readiness audit
- align paper-suite LLM credential aliases with the runtime backend and
  readiness audit
- add explicit multi-base-model interface fields for LLM-enabled suite runs
- harden paper-readiness checks against tiny smoke artifacts and partial
  Agent4Edu imports
- add all-student batching for the Agent4Edu official wrapper and reject
  mock-provider Agent4Edu artifacts in paper readiness
- add `save_packets=false` support for large full-DBE main-table baselines
- make paper-suite CLI output compact by default while preserving full
  `suite_summary.json`
- harden readiness audit so ablation variants must meet minimum evaluation
  size and prediction coverage
- preserve existing completed suite records during incremental `--run-id`
  paper-suite runs
- keep dry-run paper-suite plans in `suite_plan.json` so they cannot overwrite
  completed `suite_summary.json`
- align readiness audit with Agent4Edu official entrypoint and provider
  prerequisites
- guard paper-analysis artifact loading against accidental multi-GB packet reads
- add a dry-run-first packet artifact pruning utility that preserves summaries
  and records applied pruning in run manifests
- allow packet pruning to move candidates into a pending-delete folder instead
  of deleting them immediately
- require BKT in readiness audit as the local KT baseline
- run the BKT main-suite baseline into `dbe_paper_main`
- harden Direct LLM so backend connection failures cannot silently become completed empty-prediction artifacts
- configure main-suite LLM runs with `raise_on_error=true` so API failures stop the run instead of polluting paper summaries
- add reusable prediction-coverage quality gates for LLM-enabled Direct LLM and SECSA comparison runs
- add Agent4Edu match-coverage and prediction-coverage quality gates for the official wrapper and main suite
- verify a real DeepSeek V4 Flash Direct LLM smoke at `artifacts/runs/deepseek_direct_llm_smoke`
- verify a real DeepSeek V4 Flash SECSA smoke at `artifacts/runs/deepseek_secsa_smoke_50`
- verify a real DeepSeek V4 Flash Agent4Edu smoke at `artifacts/runs/agent4edu_deepseek_smoke`
- verify `dbe_paper_main` dry-run plans all seven main runs with the unified `.env` settings
- complete the non-LLM `dbe_paper_main` baselines for 31,186 held-out DBE evaluation episodes

Tasks:

- run `direct_llm`, `secsa_static_vs_evolving`, and full-coverage `agent4edu_official` into `dbe_paper_main` with real DeepSeek provider settings when a server/API budget is available
- rerun main comparison tables after the LLM-enabled and Agent4Edu runs complete
- run full LLM-enabled ablation table
- run error realism analysis
- run evolution-over-time analysis
- prepare qualitative trace cases
- draft the final paper text after LLM-enabled and Agent4Edu results are available

## 10. Coding Agent Protocol

Vibecoding agents working on this repository should follow this protocol.

### 10.1 Before Editing

1. Read the relevant roadmap section.
2. Inspect the current files with `rg`, `sed`, or tests.
3. Identify the intended module boundary.
4. Decide whether a small change or a refactor is appropriate.
5. Avoid editing generated artifacts unless the task is artifact generation.

### 10.2 During Editing

Prefer cohesive changes over repeated tiny patches.

Use existing abstractions:

- dataset parsing belongs in `secsa/datasets`
- cognitive state belongs in `secsa/core/state.py`
- experiment contracts belong in `secsa/core/harness.py`
- evaluation belongs in `secsa/evaluation`
- baselines belong in `secsa/baselines`
- paper artifact analysis belongs in `secsa/evaluation/paper_analysis.py` and `experiments/build_paper_analyses.py`
- ablation execution belongs in `experiments/run_secsa_ablation_suite.py`
- paper readiness checks belong in `experiments/audit_paper_readiness.py`
- long-term docs belong in `docs` or `ROADMAP.md`

Delete or merge obsolete files. Do not keep outdated drafts that confuse future agents.

### 10.3 After Editing

Run the narrowest meaningful tests, then broader smoke checks if module boundaries changed.

At minimum, consider:

```bash
python3 -m pytest tests
PYTHONPYCACHEPREFIX=/private/tmp/secsa_pycache python3 -m compileall secsa experiments main.py secsa_evaluator.py secsa_evolution.py secsa_kg_modules.py secsa_kg_config.py secsa_entry.py secsa_kg_builder.py secsa_reasoner.py
```

Report:

- what changed
- why it changed
- what was verified
- what remains

## 11. Stop Conditions

Stop implementation and discuss before continuing if any of these occur:

- Agent4Edu cannot be run fairly on the same DBE split.
- DBE-KT22 cannot support the defined response simulation task.
- `mastery` semantics need to change.
- `Pi_t = (G_t, M_t, P, Psi)` needs a new component or changed meaning.
- the primary metric must change.
- an implementation requires a major roadmap phase reorder.
- a baseline result suggests the paper positioning is invalid.
- a refactor would remove or rewrite a large part of the project.

Small implementation choices do not require discussion if they preserve the roadmap.

## 12. Current Next Tasks

Current verified state as of 2026-07-01:

- `.env` is configured locally and should remain the single source for API keys, provider defaults, embedding cache paths, and Agent4Edu paths.
- project structure has been cleaned around the DBE-KT22 paper line: raw DBE files live under `data/raw/`, the Agent4Edu checkout lives under `third_party/`, generated graph snapshots live under `artifacts/graphs/`, historical physics/presentation material lives under `archive/legacy/`, obsolete run bundles are summarized under `artifacts/run_index/obsolete_20260624/`, and generated cache files are not part of the source tree.
- the reasoner is split into `secsa/reasoning/state.py`, `controller.py`, `executor.py`, `actuation.py`, and `reasoner.py`; `secsa/reasoning/legacy_impl.py` and `secsa/core/_legacy_reasoner_impl.py` are compatibility exports only.
- visible-choice actuation is split into generic matching in `secsa/actuation/choice_selection.py` and auditable domain rules in `secsa/actuation/domain_rules.py`.
- student-context formatting lives in `secsa/harness/student_context.py`; `SECSAAgentPort` remains a thin `Episode -> Reasoner -> AgentRunResult` adapter.
- `artifacts/runs/deepseek_direct_llm_smoke/summary.json` records a real DeepSeek V4 Flash Direct LLM smoke with full prediction coverage on 5 held-out DBE eval episodes.
- `artifacts/runs/deepseek_secsa_smoke_50/report.json` records an earlier real DeepSeek V4 Flash SECSA static-vs-evolving smoke. Static and evolving both reached 0.4 choice accuracy and 0.6 correctness accuracy on the 5 local eval episodes; evolving improved wrong-choice JS divergence from 1.0 to about 0.491.
- `artifacts/runs/deepseek_secsa_smoke_50_trigger_gated_map/report.json` is the current local SECSA reference. Static reaches 0.6 choice accuracy, 0.8 correctness accuracy, and 0.8 macro-F1; evolving reaches 0.8 choice accuracy, 1.0 correctness accuracy, and 1.0 macro-F1 on the 5 local held-out cases.
- `artifacts/runs/agent4edu_deepseek_smoke/summary.json` records a real DeepSeek V4 Flash Agent4Edu bridge smoke. It is a pipeline proof only because `students=0` covers one exported evaluation target.
- `artifacts/runs/agent4edu_deepseek_smoke_all5/summary.json` records the current Agent4Edu comparison smoke on the same 5 held-out targets: 0.4 choice accuracy, 0.6 correctness accuracy, and 0.5833 macro-F1.
- Deterministic DBE-KT22 baselines in `artifacts/runs/dbe_paper_main` are complete for majority-question, majority-KC, Rasch/IRT, and BKT on 31,186 held-out evaluation episodes.
- `artifacts/runs/dbe_baseline_smoke_after_deepseek/suite_summary.json` records a quick local smoke for majority, Rasch/IRT, and BKT baselines after DeepSeek configuration.
- `experiments/audit_paper_readiness.py` is expected to fail until the LLM-enabled main-suite runs, full Agent4Edu coverage, paper analyses, and full ablation outputs exist.
- `artifacts/cleanup_manifest_20260624.json` records the structure cleanup and legacy/archive moves.

The next coding and run tasks should be:

1. Add configurable execution/API budgets for SECSA LLM runs if local trace inspection shows long metacognitive shift chains at larger sample sizes.
2. Scale the DeepSeek SECSA static-vs-evolving run beyond the 5-case local smoke when server/API budget is available.
3. Run full-coverage Agent4Edu with `students=all`, `AGENT4EDU_PYTHON=python3.12`, match-coverage gates, and the selected basemodel.
4. Run `direct_llm` and `secsa_static_vs_evolving` into `dbe_paper_main` with fail-fast and prediction-coverage gates when ready to spend server/API budget.
5. Use `external_predictions` for server-side deep KT or additional agent baselines when their predictions are available.
6. Run the full LLM-enabled SECSA ablation suite and build ablation tables.
7. Build paper tables and analyses from the first complete suite, then run `experiments/audit_paper_readiness.py` and resolve all critical failures.

Recommended next local commands:

For commands executed directly in the shell, `$VAR` placeholders are expanded
by the shell, not by SECSA. Either export the variables first or replace them
with literal values from `.env`. Suite JSON placeholders are resolved by SECSA
after `.env` loading.

```bash
python3 experiments/run_direct_llm_baseline.py \
  --max-episodes 50 \
  --include-groups \
  --raise-on-error \
  --min-choice-prediction-rate 0.95 \
  --min-correctness-prediction-rate 0.95 \
  --llm-provider deepseek \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --run-dir artifacts/runs/deepseek_direct_llm_smoke

python3 experiments/check_deepseek_secsa_smoke.py \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --max-episodes 50 \
  --run-dir artifacts/runs/deepseek_secsa_smoke_50 \
  --report-output artifacts/runs/deepseek_secsa_smoke_50/report.json

python3 experiments/run_agent4edu_official.py \
  --agent4edu-root /Users/zhaoziming/secsa1/secsa/third_party/Agent4Edu \
  --export-dir artifacts/runs/agent4edu_deepseek_smoke/export \
  --result-dir artifacts/runs/agent4edu_deepseek_smoke/official_results \
  --max-episodes 50 \
  --students 0 \
  --max-steps 0 \
  --llm-provider deepseek \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --python-executable python3.12 \
  --run-dir artifacts/runs/agent4edu_deepseek_smoke \
  --include-groups
```
