# SECSA Harness Architecture

> Status: design note for roadmap implementation.
> Goal: organize SECSA and Agent4Edu-style baselines under one reproducible experiment boundary.

## 1. Why A Harness

SECSA is moving from a module demo to a CCF-A paper system. The project needs a thin harness layer so that each learner-response simulation run has the same input boundary, output schema, evaluation packet, and artifact policy.

The harness should not replace the existing builder, reasoner, evaluator, or evolution engine. It should orchestrate them.

The harness is dataset-agnostic. DBE-KT22 is the current paper adapter plugged into this boundary, not the boundary itself. Future datasets should add `DatasetAdapter`/evaluator implementations while reusing the core contracts.

## 2. Core Responsibilities

The harness owns:

- Student profile construction.
- Chronological episode construction.
- Problem context assembly.
- Agent run configuration.
- Trace capture.
- Evaluation dispatch.
- Evolution dispatch.
- Artifact writing.
- Baseline parity with Agent4Edu.

The harness does not own:

- KG construction internals.
- LLM prompt internals.
- Reasoner step execution internals.
- Metric formulas.
- Dataset-specific parsing.

## 3. Standard Flow

```text
DatasetAdapter
  -> StudentProfileBuilder
  -> EpisodeBuilder
  -> AgentHarness
      -> SECSAAgentPort
      -> Agent4EduAgentPort
      -> DirectLLMAgentPort
  -> Evaluator
  -> EvolutionEngine
  -> ArtifactWriter
```

## 4. Shared Data Contracts

### StudentProfile

Contains:

- `student_id`
- chronological history prefix
- per-KC accuracy summary
- per-question history summary
- optional natural-language profile for Agent4Edu

### ProblemContext

Contains:

- `problem_id`
- problem text
- choices
- correct choice if evaluation-time only
- KC ids and names
- difficulty metadata

### Episode

Contains:

- `episode_id`
- `student_profile`
- `problem_context`
- hidden ground truth response
- split label
- random seed

### AgentRunResult

Contains:

- predicted correctness
- predicted selected choice
- generated final answer text
- trace
- runtime metadata
- model/backend metadata

### EvaluationPacket

Contains:

- episode metadata
- prediction
- ground truth
- metric-ready fields
- trace-quality fields

### EvolutionPacket

Contains:

- trace
- evaluation result
- feedback signals
- graph/state update summary

## 5. Agent Ports

Each agent baseline should implement the same conceptual port:

```text
run_episode(episode, config) -> AgentRunResult
```

Initial ports:

- `SECSAAgentPort`: wraps `SECSAReasoner`.
- `Agent4EduAgentPort`: wraps Agent4Edu data export and run output.
- `DirectLLMAgentPort`: prompt-only baseline.
- local deterministic/KT baselines: majority, Rasch/IRT, and BKT.
- external prediction import: deep KT or agent baselines produced outside this repo.

## 6. Why This Helps Agent4Edu Comparison

Agent4Edu uses profile, memory, and action simulation. SECSA has graph state, working memory, and evolution. A harness gives both systems the same outer interface:

- same student history
- same current question
- same options
- same hidden ground truth
- same split
- same metrics

This keeps the paper comparison focused on the method difference instead of data plumbing.

## 7. Incremental Implementation Plan

Completed:

- Define dataclasses for `StudentProfile`, `ProblemContext`, `Episode`, and `AgentRunResult`.
- Build DBE-KT22 episode generation from existing adapter.
- Add deterministic majority baseline path.
- Add artifact writer for JSON/JSONL summaries and packets.
- Add grouped metric aggregation.
- Add the first `SECSAAgentPort` wrapper.
- Add a small SECSA smoke runner.
- Add auditable DBE multiple-choice selection for SECSA outputs.
- Add run manifests for reproducible experiment bundles.
- Add Agent4Edu export/import bridge.
- Add direct-LLM baseline port and runner.
- Normalize legacy SECSA traces into JSON-friendly harness traces.
- Add a harness-to-evolution adapter under `secsa/evolution`.
- Add optional evolving mode to the SECSA smoke runner.
- Allow run bundles to include evolution packet artifacts.
- Add a static-vs-evolving SECSA comparison runner.
- Add paper-suite presets and a suite runner for reproducible table scaffolds.
- Add paper-table aggregation from completed suite summaries.
- Add probability-aware paper metrics: macro F1, AUC, Brier score, and ECE.
- Add paper-table confidence intervals and paired permutation significance tests.
- Add trace, error-realism, qualitative-case, and evolution-over-time artifact analysis.
- Add controlled SECSA ablation execution and ablation table drafts.
- Verify offline static-vs-evolving SECSA smoke with a local graph and cached embedding model.

Next:

- Run Agent4Edu externally and import its outputs.
- Run LLM-enabled SECSA smoke to confirm non-null predictions.

The SECSA smoke runner should run offline by default. It may use cached embedding
models, but it should not silently spend minutes trying to download model files.
Use `--allow-model-download` only when setting up a machine intentionally.

Experiment runners should support `--run-dir artifacts/runs/<name>` and write
`summary.json`, `packets.jsonl`, and `manifest.json` together. Evolving runs
should also write `evolution_packets.jsonl`. The manifest is the stable
entrypoint for later paper tables, trace analyses, and reproduction.

The first contract layer lives in `secsa/core/harness.py`.
The first DBE-KT22 episode builder lives in `secsa/datasets/episodes.py`.

## 8. Roadmap Boundary

Harness adoption does not change the SECSA cognitive model. It only organizes execution and experiment reproducibility. If future harness requirements force changes to `Pi_t`, `M_t`, or the response simulation task definition, `ROADMAP.md` must be updated before implementation continues.
