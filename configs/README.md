# SECSA Configs

This directory stores reproducible experiment and dataset configuration.

Secrets must not be stored here. Configure local credentials and machine paths
in the project `.env` file created from `.env.example`, or with environment
variables:

- `SECSA_LLM_API_KEY`
- `SECSA_LLM_PROVIDER`
- `SECSA_LLM_MODEL`
- `SECSA_LLM_TEMPERATURE`
- `SECSA_LLM_REASONING_EFFORT`
- `SECSA_LLM_THINKING`
- `SECSA_LLM_TIMEOUT_SECONDS`
- `SECSA_LLM_MAX_RETRIES`
- `SECSA_DEEPSEEK_API_KEY`
- `DEEPSEEK_API_KEY`
- `SECSA_LLM_BASE_URL`
- `DEEPSEEK_BASE_URL`

## Paper Suites

Experiment presets live under `configs/experiments/`.

Dry-run a suite without executing models:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_smoke.json \
  --dry-run
```

Run the small deterministic DBE smoke suite:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_smoke.json \
  --output-dir artifacts/runs/dbe_paper_smoke
```

Each suite writes `suite_summary.json` plus one subdirectory per completed run.
Deterministic baselines such as majority, Rasch/IRT, and BKT should run without
external state. Runs that require external state, such as an official Agent4Edu
checkout, an LLM credential alias, or a cached embedding model, declare
prerequisites and are recorded as skipped when the prerequisite is unavailable.
The suite command prints a compact summary by default; inspect
`suite_summary.json` for the full nested result.
Dry runs write `suite_plan.json`, leaving any existing `suite_summary.json`
untouched.
Subset runs merge with an existing `suite_summary.json` by default, which lets
paper runs be completed incrementally as LLM credentials, Agent4Edu, and cached
embedding prerequisites become available.
The main Agent4Edu preset also requires `AGENT4EDU_LLM_PROVIDER` and uses
`students=all`; `mock` provider settings belong only in smoke configs. Use
`AGENT4EDU_PYTHON=python3.12` locally so the official Agent4Edu subprocess runs
with Python 3.10+ syntax support.
For full DBE main-table deterministic baselines, use `save_packets=false` when
aggregate summaries are enough. This keeps main run directories compact; packet
artifacts can be enabled again for per-episode significance or qualitative
analysis.
If an older run already contains multi-GB packet artifacts, audit them before
pruning:

```bash
python3 experiments/prune_packet_artifacts.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json
```

Add `--apply` only after confirming the dry-run candidate list.

Use `required_env` when every listed variable must exist. Use
`required_env_any` for aliases where any one variable in a group is enough, for
example `SECSA_LLM_API_KEY`, `SECSA_DEEPSEEK_API_KEY`, `DEEPSEEK_API_KEY`, or
`OPENAI_API_KEY`.
LLM-enabled suite runs can be switched from the command line without editing the
JSON preset:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --run-id direct_llm \
  --llm-provider deepseek \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --llm-timeout-seconds 60 \
  --llm-max-retries 1
```

Use `external_predictions` runs for server-side KT or agent baselines that
return harness-compatible prediction JSONL.

Build table drafts after a suite has completed:

```bash
python3 experiments/build_paper_tables.py \
  --suite-summary artifacts/runs/dbe_paper_smoke/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_smoke/tables
```

Build trace and evolution analyses after a suite has completed:

```bash
python3 experiments/build_paper_analyses.py \
  --suite-summary artifacts/runs/dbe_paper_smoke/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_smoke/analyses
```

Run and tabulate SECSA ablations separately:

```bash
python3 experiments/run_secsa_ablation_suite.py \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --run-dir artifacts/runs/secsa_ablation_suite

python3 experiments/build_ablation_tables.py \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json \
  --output-dir artifacts/runs/secsa_ablation_suite/tables
```
