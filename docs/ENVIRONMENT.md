# SECSA Environment Notes

This project should run deterministic tests without secrets or network access.
Full SECSA and direct-LLM experiments may need an LLM key and a cached embedding
model.

## Unified `.env` File

SECSA automatically loads a project-local `.env` file before resolving runtime
configuration. Copy the tracked template and fill local-only values:

```bash
cp .env.example .env
```

The real `.env` file is ignored by git. Keep API keys there or in your shell
environment; never place real keys in tracked configs, docs, or experiment
presets. Shell environment variables take precedence over `.env` values.

Use `SECSA_ENV_FILE=/absolute/path/to/secsa.env` only when you want to load a
different local env file.

When a standalone command contains a shell placeholder such as `$SECSA_CACHE_DIR`
or `$AGENT4EDU_ROOT`, the shell must know that value before Python starts. Either
export the variable in the shell or replace the placeholder with the literal
value from `.env`. Paper-suite JSON placeholders are resolved by SECSA after
`.env` loading.

## LLM Credentials And Basemodel Selection

Keep credentials and provider defaults in the unified `.env` file or
environment variables:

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
- provider-specific aliases such as `OPENAI_API_KEY`, `OPENAI_MODEL`, and
  `OPENAI_BASE_URL`

If no key is configured, low-level LLM calls return empty text so deterministic
tests and offline plumbing checks can still run. Paper-level LLM runs should use
fail-fast settings such as `--raise-on-error` or suite options
`"raise_on_error": true`, so API failures cannot become empty-prediction result
artifacts.
Use `SECSA_LLM_TIMEOUT_SECONDS` and `SECSA_LLM_MAX_RETRIES` to keep long
DeepSeek/OpenAI-compatible calls from hanging a paper run indefinitely.

DeepSeek V4 Flash is the default low-cost development backend. Official
DeepSeek API docs list `deepseek-v4-flash` and `deepseek-v4-pro`; legacy
`deepseek-chat` and `deepseek-reasoner` are scheduled for deprecation on
2026-07-24 15:59 UTC.

Use `.env` to store all provider credentials, then select the active basemodel
from the command line:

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

Switch to DeepSeek V4 Pro thinking mode when you want a stronger but slower
comparison:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --run-id secsa_static_vs_evolving \
  --llm-provider deepseek \
  --llm-model deepseek-v4-pro \
  --llm-thinking enabled \
  --llm-reasoning-effort high
```

For another OpenAI-compatible endpoint, keep its key/base URL in `.env` and
override the active model in the command:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --run-id direct_llm \
  --llm-provider openai \
  --llm-model gpt-4.1-mini \
  --llm-base-url "$OPENAI_BASE_URL" \
  --llm-api-key-envs OPENAI_API_KEY
```

The same command-line LLM options also apply to the Agent4Edu wrapper. For
non-mock Agent4Edu runs, SECSA resolves the active provider/model/key from
`.env` or command-line overrides, then passes a sanitized OpenAI-compatible
environment to the Agent4Edu subprocess.

## Embedding Model

The default embedding model is `all-MiniLM-L6-v2`.

Set a local cache location with:

```bash
export SECSA_CACHE_DIR=artifacts/cache/embeddings
```

If the model already exists in the standard HuggingFace hub cache, point SECSA
there instead:

```bash
export SECSA_CACHE_DIR=~/.cache/huggingface/hub
```

The SECSA smoke runner defaults to offline HuggingFace mode:

```bash
python3 experiments/run_secsa_agent_smoke.py \
  --max-episodes 2 \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --run-dir artifacts/runs/secsa_smoke
```

Use `--allow-model-download` only during intentional machine setup:

```bash
python3 experiments/run_secsa_agent_smoke.py \
  --max-episodes 2 \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --allow-model-download
```

Compare static and evolving SECSA on the same DBE episodes with:

```bash
python3 experiments/run_secsa_evolution_comparison.py \
  --max-episodes 20 \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --embedding-cache-dir ~/.cache/huggingface/hub \
  --run-dir artifacts/runs/secsa_static_vs_evolving_smoke
```

By default, the comparison runner copies the graph to
`<run-dir>/evolving_graph.json` before applying evolution updates. This keeps
the canonical graph artifact unchanged during experiments. Use
`--no-isolate-evolution-graph` only for deliberate graph mutation experiments.

If offline mode is active and the embedding model is not present in
`SECSA_CACHE_DIR`, SECSA runners exit with code `2` and a cache setup message.
Without an LLM key, offline SECSA runs can still verify graph loading, reasoning
trace capture, and evolution updates, but correctness and choice predictions may
be missing. Do not use those offline outputs as paper evidence.

After configuring a DeepSeek-compatible key, run the explicit SECSA smoke gate:

```bash
python3 experiments/check_deepseek_secsa_smoke.py \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --embedding-cache-dir "$SECSA_CACHE_DIR" \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --max-episodes 10 \
  --run-dir artifacts/runs/deepseek_secsa_smoke
```

Without a key, use `--check-only` to inspect missing prerequisites. The gate
passes only when static and evolving SECSA produce enough choice and correctness
coverage; use `--min-choice-accuracy` to set a stricter local quality threshold
before promoting a DeepSeek run to the paper suite.

Run the Direct LLM baseline with fail-fast enabled when validating the real API
path:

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
```

## Reproducible Run Artifacts

Prefer runner-level bundles:

```bash
python3 experiments/run_majority_baseline.py \
  --baseline question \
  --max-episodes 1000 \
  --run-dir artifacts/runs/majority_question
```

Run the deterministic Rasch/IRT baseline:

```bash
python3 experiments/run_irt_baseline.py \
  --max-episodes 1000 \
  --run-dir artifacts/runs/irt_rasch
```

Run the classic BKT baseline:

```bash
python3 experiments/run_bkt_baseline.py \
  --max-episodes 1000 \
  --run-dir artifacts/runs/bkt
```

Import predictions from a server-side deep KT model or another agent baseline:

```bash
python3 experiments/import_external_baseline_results.py \
  --predictions artifacts/external/akt_predictions.jsonl \
  --baseline-name akt \
  --run-dir artifacts/runs/akt_external
```

External prediction JSONL rows must include `episode_id` and should include
`predicted_choice`, `predicted_correct`, and optionally
`predicted_correct_probability`.

Each run directory should contain:

- `summary.json`
- `manifest.json`

Small smoke runs usually also contain `packets.jsonl`. Full DBE paper-table
runs may set `save_packets=false` for deterministic baselines to avoid
multi-GB packet artifacts when only aggregate summaries are needed.

Static-vs-evolving comparison run directories contain:

- `summary.json`
- `static_packets.jsonl`
- `evolving_packets.jsonl`
- `evolution_packets.jsonl`
- `manifest.json`

Paper suites can orchestrate multiple run bundles:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_smoke.json \
  --output-dir artifacts/runs/dbe_paper_smoke
```

The suite CLI prints a compact status and metric summary by default. The full
run record, including grouped metrics and distributions, is written to
`suite_summary.json`. Use `--print-full-summary` only when that large JSON is
really needed in the terminal.
Dry runs write `suite_plan.json` instead of overwriting `suite_summary.json`.
When running a subset with `--run-id`, existing completed records in the same
output directory are preserved by default. Use `--no-merge-existing` only when
you intentionally want the new subset run to replace the suite summary.

Dry-run the main paper scaffold before prerequisites are available:

```bash
python3 experiments/run_paper_suite.py \
  --config configs/experiments/dbe_paper_main.json \
  --dry-run
```

For a paper-level Agent4Edu run, set the checkout and Python executable:

```bash
export AGENT4EDU_ROOT=/absolute/path/to/Agent4Edu
export AGENT4EDU_PYTHON=python3.12
```

The main suite uses `students=all` and batches official Agent4Edu calls; the
smoke examples may still use `students=0` and `llm_provider=mock`.
The readiness audit also checks that
`$AGENT4EDU_ROOT/Code/main.py` exists, matching the official wrapper entrypoint.
The local Agent4Edu checkout uses Python 3.10+ syntax; on the current local
machine the official subprocess should use `python3.12`. Its LLM client can call
OpenAI-compatible endpoints with the Python standard library, so `python3.12`
does not need the `openai` package for the DeepSeek smoke path.
The main paper-suite config also sets Agent4Edu match and prediction coverage
gates; standalone paper-level Agent4Edu commands should use
`--min-match-rate 0.95`, `--min-choice-prediction-rate 0.95`, and
`--min-correctness-prediction-rate 0.95`.

Build paper-table drafts from a completed suite:

```bash
python3 experiments/build_paper_tables.py \
  --suite-summary artifacts/runs/dbe_paper_smoke/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_smoke/tables \
  --bootstrap-samples 1000 \
  --random-seed 42
```

The main comparison table includes correctness accuracy, macro F1, AUC when
probability scores are available, Brier score, expected calibration error,
choice accuracy, wrong-choice JS divergence, and bootstrap confidence intervals.
When two completed runs share episode ids, the table builder also writes paired
permutation significance tests to `paired_significance.csv`.
Confidence intervals and paired significance require packet artifacts; if a
run was saved with `save_packets=false`, its aggregate metric row is still
written but those packet-dependent fields remain empty.
When a run directory already contains very large packet artifacts and you only
need aggregate table drafts, add `--skip-packet-statistics` to avoid loading
those JSONL files.

After aggregate summaries have been preserved, large packet artifacts can be
audited for pruning without touching files:

```bash
python3 experiments/prune_packet_artifacts.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json
```

The pruning command is dry-run by default and reports candidate packet paths,
existence, total bytes, and whether the packet is still referenced by a
manifest or is a standard orphan packet file. Apply it only after reviewing the
candidate list:

```bash
python3 experiments/prune_packet_artifacts.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --apply
```

Applied pruning deletes packet JSONL artifacts referenced by completed run
manifests, removes those packet entries from `artifact_files`, and records the
operation in each manifest's `pruned_artifacts` field. It preserves
`summary.json`, `manifest.json`, and suite-level aggregate reporting.
If packet artifacts should be kept for manual review before deletion, move them
instead of deleting them:

```bash
python3 experiments/prune_packet_artifacts.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --move-to-pending-delete /private/tmp/secsa_pending_delete \
  --apply
```

This removes packet references from each run manifest but keeps the files under
the chosen quarantine directory for manual cleanup.

Build trace, error-realism, qualitative-case, and evolution-over-time analyses
from a completed run bundle:

```bash
python3 experiments/build_paper_analyses.py \
  --run-dir artifacts/runs/secsa_static_vs_evolving_smoke \
  --output-dir artifacts/runs/secsa_static_vs_evolving_smoke/analyses \
  --max-cases 10
```

Or from a completed paper suite:

```bash
python3 experiments/build_paper_analyses.py \
  --suite-summary artifacts/runs/dbe_paper_smoke/suite_summary.json \
  --output-dir artifacts/runs/dbe_paper_smoke/analyses \
  --max-cases 10
```

The analysis builder reads `manifest.json` and any available `packets.jsonl`,
`static_packets.jsonl`, `evolving_packets.jsonl`, and
`evolution_packets.jsonl` artifacts.
To avoid accidental multi-GB reads, it skips packet artifacts larger than 100MB
by default and records them in `skipped_artifacts.csv`. Use
`--max-artifact-mb 0` only when intentionally loading all packet files.

Run a SECSA ablation suite:

```bash
python3 experiments/run_secsa_ablation_suite.py \
  --max-episodes 20 \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --run-dir artifacts/runs/secsa_ablation_suite
```

For a fast local smoke that should not be treated as the full ablation table:

```bash
python3 experiments/run_secsa_ablation_suite.py \
  --max-episodes 3 \
  --graph artifacts/graphs/dbe_builder_graph.json \
  --embedding-cache-dir ~/.cache/huggingface/hub \
  --ablation-id full \
  --ablation-id no_negative_strategies \
  --run-dir artifacts/runs/secsa_ablation_smoke
```

Build ablation table drafts:

```bash
python3 experiments/build_ablation_tables.py \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json \
  --output-dir artifacts/runs/secsa_ablation_suite/tables
```

Audit paper readiness:

```bash
python3 experiments/audit_paper_readiness.py \
  --suite-summary artifacts/runs/dbe_paper_main/suite_summary.json \
  --ablation-summary artifacts/runs/secsa_ablation_suite/ablation_summary.json \
  --output artifacts/runs/paper_readiness_audit.json
```

The audit is intentionally strict. It should fail until Agent4Edu, LLM-enabled
SECSA, full ablations, tables, and analyses are all available.
By default it also requires at least 100 actual evaluated or matched main-suite
episodes per completed method. Use `--min-eval-episodes` only when explicitly
auditing a smaller non-paper smoke.
The same minimum-size and prediction-coverage checks apply to every SECSA
ablation variant's static and evolving splits, so offline ablation smoke runs
cannot satisfy paper readiness by accident.

Do not commit generated run directories unless explicitly preparing a frozen
paper artifact.
