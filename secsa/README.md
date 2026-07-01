# SECSA Source Package

This package contains the implementation used by the DBE-KT22 learner-response
simulation paper line.

| Subpackage | Role |
| --- | --- |
| `core/` | stable contracts, builder CLI, public reasoner wrapper, traces, LLM backend, and agent ports |
| `reasoning/` | SECSA cognitive reasoner: state, controller, executor, answer actuation, and orchestration |
| `actuation/` | visible-choice selection and auditable domain rules |
| `harness/` | helper logic for harness adapters, such as student-context formatting |
| `datasets/` | dataset adapters and episode builders |
| `evaluation/` | metrics, deterministic DBE evaluator, statistics, and paper analyses |
| `baselines/` | deterministic, LLM, Agent4Edu, and external-prediction baselines |
| `evolution/` | harness adapter for SECSA evolution |
| `legacy/` | compatibility internals for older KG, oracle, and evolution entrypoints |

Prefer importing from these package modules in new code. Root-level
`secsa_*.py` files are thin compatibility wrappers only.
