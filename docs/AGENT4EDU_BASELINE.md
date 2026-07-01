# Agent4Edu Baseline Workflow

SECSA uses Agent4Edu as the primary LLM learner-agent baseline.

Official repository: https://github.com/bigdata-ustc/Agent4Edu

The official repository entrypoint is:

```bash
python Code/main.py --data-dir data/demo --result-dir Code/simulation --students 0 --max-steps 3 --llm-provider mock
```

The official code expects a data directory containing:

- `stu_logs.json`
- `profile.json`
- `know_name_list.json`
- `know_course_list.json`
- `kcg.json`

SECSA's exporter writes these files in the official code's expected shapes:
`profile.json` is keyed by student id with tab-separated profile rows,
`know_name_list.json` maps concept name to concept id, `know_course_list.json`
maps concept name to course name, and `kcg.json` is a list of relation pairs.

## Export DBE-KT22 From SECSA

```bash
python3 experiments/export_agent4edu_dbe.py \
  --max-episodes 1000 \
  --output-dir artifacts/runs/agent4edu_dbe_export
```

The export contains:

- visible baseline inputs: `stu_logs.json`, `profile.json`, `know_name_list.json`, `know_course_list.json`, `kcg.json`, `secsa_eval_cases.jsonl`
- hidden evaluator file: `secsa_eval_truth.jsonl`
- official runner data dir: `official_eval/`
- export manifest: `manifest.json`

Do not give `secsa_eval_truth.jsonl` to Agent4Edu or any predictive baseline.

## Run Official Agent4Edu Smoke

Clone or open the official Agent4Edu repository outside this project, then run:

```bash
python Code/main.py \
  --data-dir /absolute/path/to/artifacts/runs/agent4edu_dbe_export/official_eval \
  --result-dir /absolute/path/to/agent4edu_results \
  --students 0 \
  --max-steps 0 \
  --llm-provider mock
```

For real baseline runs, prefer the SECSA wrapper below so the unified `.env`
provider/model/key settings are mapped into the Agent4Edu subprocess. In
`official_eval/`, each synthetic student row contains train-history logs
followed by one evaluation target. The target log uses `exer_id = episode_id`,
so SECSA can match Agent4Edu's `exercise_id` output back to the harness episode.
The target keeps hidden `score` for Agent4Edu's internal scoring but blanks
`exer_answer`, `exer_analysis`, `student_answer`, and `answer_choice_id`.

## Import Agent4Edu Outputs

SECSA can import JSON or JSONL outputs with records containing either:

- `episode_id`, `predicted_correct`, and `predicted_choice`; or
- official-style `exercise_id` and `parsed_response.task3/task4`.

Then evaluate with:

```bash
python3 experiments/import_agent4edu_results.py \
  --results-path /absolute/path/to/agent4edu_results \
  --max-episodes 1000 \
  --run-dir artifacts/runs/agent4edu_imported
```

The importer writes the standard `summary.json`, `packets.jsonl`, and
`manifest.json` bundle.

## Fairness Rule

Use the same DBE split as SECSA and local baselines. Agent4Edu may receive:

- student history
- current question
- visible choices
- KC labels

It must not receive hidden selected choices or correctness labels for evaluation
targets before generating predictions.

## One-Command Wrapper

When the official repository is available locally, SECSA can run the full bridge:

```bash
python3 experiments/run_agent4edu_official.py \
  --agent4edu-root /absolute/path/to/Agent4Edu \
  --export-dir artifacts/runs/agent4edu_export \
  --result-dir artifacts/runs/agent4edu_official_outputs \
  --students all \
  --student-batch-size 100 \
  --llm-provider deepseek \
  --llm-model deepseek-v4-flash \
  --llm-thinking disabled \
  --max-episodes 1000 \
  --min-match-rate 0.95 \
  --min-choice-prediction-rate 0.95 \
  --min-correctness-prediction-rate 0.95 \
  --run-dir artifacts/runs/agent4edu_imported
```

This wrapper exports DBE data, invokes `Code/main.py`, imports
`student_*/actions.json`, evaluates matched target episodes, and writes the
standard SECSA run bundle.

The local Agent4Edu checkout accepts `mock` plus OpenAI-compatible providers
such as `deepseek`, `openai`, `qwen`, and `moonshot`. The wrapper resolves
`SECSA_LLM_*` and provider-specific env vars, then sets `OPENAI_API_KEY`,
`OPENAI_BASE_URL`, `AGENT4EDU_LLM_MODEL`, and related runtime fields for the
subprocess. This keeps basemodel selection on the SECSA command line and avoids
placing secrets in command history or tracked files.

For paper readiness, `n_matched` must cover the exported evaluation targets.
A smoke run with `--students 0` is useful for validating the bridge, but it is
not a valid paper-level Agent4Edu baseline artifact. The wrapper expands
`--students all` into comma-list batches so the official runner can cover every
exported evaluation target without an oversized command line. Paper-level runs
should set `--min-match-rate` and prediction-coverage thresholds so incomplete
official outputs fail before they are written as completed result bundles.

Current verified real-provider smoke:

```bash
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

That smoke covers one synthetic evaluation target and proves the DeepSeek
export/run/import path. It is not a paper-level Agent4Edu result; paper-level
runs must use `--students all` and the coverage gates above.
