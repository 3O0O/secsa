# SECSA Paper Outline

> Purpose: turn the roadmap and experiment harness into a paper-writing guide.
> Target: CCF-A level paper on DBE-KT22 learner response simulation.
> Primary baseline: Agent4Edu.

## 1. Working Title

Graph-Grounded Self-Evolving Cognitive Student Agent for Learner Response Simulation

## 2. Core Claim

SECSA simulates learner responses with an explicit, inspectable cognitive
mechanism. Compared with static or LLM-only learner agents, SECSA should improve
response simulation, error realism, interpretability, and adaptation after
feedback.

The paper should not claim that SECSA is simply a better question solver. The
paper should claim that SECSA is a better cognitive learner simulator.

## 3. Research Questions

RQ1: Does SECSA improve learner-response prediction over deterministic baselines,
direct LLM prompting, and Agent4Edu under the same DBE-KT22 task boundary?

RQ2: Does self-evolution improve SECSA over a static SECSA variant?

RQ3: Do explicit cognitive mechanisms, such as negative strategies, episodic
memory, working-memory decay, and hybrid trigger matching, contribute measurable
gains?

RQ4: Are SECSA traces and wrong-choice distributions closer to real student
error behavior than LLM-only predictions?

## 4. Contributions

1. A graph-grounded cognitive student agent formulation:
   `Pi_t = (G_t, M_t, P, Psi)`.
2. A bipolar cognitive graph that represents positive strategies, misconception
   strategies, rules, and traps.
3. A dual-layer Controller/Executor reasoning process with cognitive limits,
   slips, strategic shifts, backtracking, and traceable final responses.
4. A harnessed learner-response simulation protocol on DBE-KT22 with Agent4Edu
   as the primary baseline.
5. A self-evolution loop that updates mastery, episodic memory, trigger behavior,
   error consolidation, and chunking signals after feedback.

## 5. Paper Structure

### 5.1 Introduction

Motivation:

- Learner response simulation is important for intelligent tutoring and
  educational AI evaluation.
- LLM-only agents can produce plausible answers but often hide the cognitive
  mechanism behind unstructured generation.
- A paper-level learner simulator needs accuracy, error realism,
  interpretability, and adaptation.

Main contrast:

- Agent4Edu models student behavior through LLM-based profiles, memory, and
  action simulation.
- SECSA models student behavior through an explicit cognitive graph and
  evolving cognitive state.

### 5.2 Related Work

Required clusters:

- Knowledge tracing and learner modeling.
- LLM learner agents and Agent4Edu-style simulation.
- Cognitive architectures, misconceptions, and bounded rationality.
- Graph-based educational knowledge representation.

Keep this section focused. Avoid turning it into a generic LLM survey.

### 5.3 Task Definition

Dataset: DBE-KT22.

Input:

- Student history prefix.
- Current problem text.
- Choices.
- KC metadata.
- Difficulty and available transaction metadata.

Output:

- Predicted correctness.
- Predicted selected choice.
- Cognitive trace.

Evaluation must keep visible cases separate from hidden truth. Baselines may see
student history and current visible problem context, but not target labels or
selected answers before prediction.

### 5.4 Method

Method sections:

1. Cognitive formulation.
2. Bipolar graph schema.
3. Evidence-to-state initialization.
4. Controller planning.
5. Executor execution and cognitive limits.
6. Learner response selection.
7. Self-evolution from feedback.
8. Harness protocol and artifact boundary.

Use `ROADMAP.md`, `docs/GRAPH_SCHEMA.md`, and
`docs/HARNESS_ARCHITECTURE.md` as implementation anchors.

### 5.5 Experiments

Main comparison:

- Majority per question.
- Majority per KC.
- Rasch/IRT.
- BKT.
- Server-side deep KT baselines imported through `external_predictions` when available.
- Direct LLM.
- Agent4Edu.
- SECSA-static.
- SECSA-evolving.

Ablations:

- Full SECSA.
- No episodic memory.
- No negative strategies.
- No working-memory decay.
- No trigger hybrid matching.

Analyses:

- Wrong-choice distribution and JS divergence.
- Trace completion and trace event rates.
- Slip, trap, and generated-error rates.
- Evolution-over-time updates.
- Qualitative trace cases.

### 5.6 Results

The results section should answer the research questions in order:

- RQ1 with the main comparison table.
- RQ2 with static-vs-evolving deltas.
- RQ3 with ablation table.
- RQ4 with error realism, trace analysis, and qualitative cases.

### 5.7 Discussion

Discuss:

- Why graph-grounded cognitive state helps.
- Where evolution helps and where it does not.
- Whether SECSA errors are plausible or merely noisy.
- Failure modes when LLM generation is missing, weak, or overconfident.
- Differences between DBE-KT22 and the legacy physics prototype.

### 5.8 Limitations

Known limitations:

- Full paper results require LLM-enabled SECSA and Agent4Edu runs.
- Agent4Edu must be run from a local official checkout.
- Offline SECSA smoke runs validate graph/evolution infrastructure but may not
  produce non-null response predictions.
- Current chunking is instrumented but not yet a main empirical result.

## 6. Artifact Map

### 6.1 Main Table

Source:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --output-dir artifacts/runs/dbe_paper_main

python3 experiments/build_paper_tables.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_main/tables
```

Expected outputs:

- `main_comparison.csv`
- `evolution_deltas.csv`
- `paired_significance.csv`
- `paper_tables.md`

### 6.2 Ablation Table

Source:

```bash
python3 experiments/run_secsa_ablation_suite.py \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --run-dir artifacts/runs/secsa_ablation_suite

python3 experiments/build_ablation_tables.py \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json \
  --output-dir artifacts/runs/secsa_ablation_suite/tables
```

Expected outputs:

- `ablation_comparison.csv`
- `ablation_tables.md`

### 6.3 Trace And Error Realism Analysis

Source:

```bash
python3 experiments/build_paper_analyses.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_main/analyses
```

Expected outputs:

- `trace_analysis.csv`
- `qualitative_cases.jsonl`
- `evolution_analysis.csv`
- `evolution_timeline.csv`

## 7. Figure Plan

Figure 1: Task and harness protocol.

Figure 2: SECSA cognitive graph schema.

Figure 3: Controller/Executor reasoning flow.

Figure 4: Self-evolution loop.

Figure 5: Static-vs-evolving performance or update trajectory over time.

Figure 6: Example qualitative trace with misconception, slip, and evolution
feedback.

## 8. Writing Checklist

Before drafting the final paper:

- Confirm Agent4Edu was run on the same DBE split.
- Confirm no hidden target truth leaked into baseline inputs.
- Confirm SECSA LLM-enabled runs produce non-null prediction coverage.
- Build main tables with confidence intervals and paired significance tests.
- Build ablation tables.
- Build trace/error/evolution analyses.
- Select qualitative cases only from trace-rich SECSA runs.
- Record all run manifests used for paper numbers.
- Run `experiments/audit_paper_readiness.py` and resolve all critical failures.

## 9. Do Not Do

- Do not center the paper on the legacy physics demo.
- Do not claim general problem-solving superiority.
- Do not compare Agent4Edu and SECSA with different visible inputs.
- Do not use offline missing-prediction smoke runs as main paper results.
- Do not hide failed, skipped, or prerequisite-missing runs.
