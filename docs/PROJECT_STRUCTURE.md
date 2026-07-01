# Project Structure

SECSA is organized around the DBE-KT22 learner-response simulation paper line.
The core harness is dataset-agnostic; DBE-KT22 is the active adapter.

## Reading Order

1. `README.md` for the project entrypoint and current best artifacts.
2. `ROADMAP.md` for research goals, implementation rules, and next tasks.
3. `docs/HARNESS_ARCHITECTURE.md` for the shared experiment boundary.
4. `docs/GRAPH_SCHEMA.md` for cognitive graph fields.
5. `secsa/` source modules, starting from `secsa/core/ports.py`,
   `secsa/core/reasoner.py`, and `secsa/reasoning/reasoner.py`.
6. `experiments/run_paper_suite.py` for how baselines and SECSA runs are
   executed in a reproducible suite.

## Top-Level Layout

| Path | Role |
| --- | --- |
| `secsa/` | Main Python package. Read this for implementation. |
| `experiments/` | Reproducible experiment runners and paper-table builders. |
| `configs/` | Dataset and experiment presets. |
| `docs/` | Human-facing project, paper, and environment documentation. |
| `tests/` | Regression tests for contracts, baselines, runners, and reasoning behavior. |
| `data/raw/` | Downloaded DBE-KT22 raw files. External data, not source. |
| `artifacts/` | Generated runs, graph snapshots, caches, and run indexes. |
| `third_party/` | Local external baseline repositories such as Agent4Edu. |
| `archive/legacy/` | Historical physics-era material and old presentation assets. |

## Source Layout

| Path | Role |
| --- | --- |
| `secsa/core/` | Stable contracts, builder entrypoints, public reasoner wrapper, traces, LLM backend, and agent ports. |
| `secsa/reasoning/` | Cognitive reasoner implementation boundary: controller, executor, state, answer actuation, and top-level orchestration. |
| `secsa/actuation/` | Visible-choice answer selection and auditable domain-specific actuation rules. |
| `secsa/harness/` | Harness helper logic such as student-context formatting. |
| `secsa/datasets/` | Dataset adapters and episode builders. |
| `secsa/evaluation/` | Metrics, deterministic DBE evaluation, statistics, and paper analysis. |
| `secsa/baselines/` | Majority, Rasch/IRT, BKT, Direct LLM, Agent4Edu, and external prediction baselines. |
| `secsa/evolution/` | Harness-to-evolution adapter. |
| `secsa/legacy/` | Legacy-compatible KG, oracle, and evolution internals behind thin root wrappers. |

## Compatibility And Legacy

Root scripts such as `secsa_reasoner.py`, `secsa_kg_builder.py`, and
`secsa_entry.py` are compatibility wrappers. They should stay thin and delegate
to package modules.

`archive/legacy/` stores historical material that should not drive the DBE paper line:

- `archive/legacy/physics/`: old physics prototype data.
- `archive/legacy/graphs/`: old graph snapshots.
- `archive/legacy/presentation/`: presentation drafts and generated slide assets.

## Generated Outputs

`artifacts/runs/` stores reproducible run bundles. Keep only paper-relevant or
current reference runs there. Old tuning runs should be summarized under
`artifacts/run_index/` and then removed.

`secsa/legacy/` is different from `archive/legacy/`: it contains compatibility
code that keeps old imports working behind the current package boundary.

The active DBE graph snapshot is `artifacts/graphs/dbe_builder_graph.json`.
Historical graph files under `archive/legacy/graphs/` are not paper defaults.

`artifacts/cleanup_manifest_20260624.json` records the cleanup actions used to
create the current structure.
