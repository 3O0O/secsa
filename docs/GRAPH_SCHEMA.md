# SECSA Graph Schema

This document records the stable graph fields used by the DBE-KT22 paper line.
It complements `ROADMAP.md` and should be updated when graph semantics change.

## Layer Contract

SECSA uses a four-layer heterogeneous directed graph:

- `L0`: problem/stimulus nodes.
- `L1`: concept/KC nodes.
- `L2`: strategy nodes, including positive strategies and misconception strategies.
- `L3`: atomic rules and traps.

Compatibility wrappers may still read legacy physics graphs, but DBE experiments
should use the schema below.

## Core Node Fields

Common cognitive nodes should expose:

- `layer`: graph layer label such as `L1`, `L2`, or `L3`.
- `name`: human-readable node name.
- `type`: node subtype, such as `concept`, `strategy`, `rule`, or `trap`.
- `cognitive_polarity`: `positive`, `negative`, or `neutral`.
- `cohort_accuracy`: observed correctness rate used for initialization.
- `support_size`: number of records supporting this estimate.
- `confidence`: support-derived reliability, `support / (support + 5)`.
- `mastery`: unified competence or misconception-resistance value in `[0.05, 0.95]`.
- `mastery_semantics`: `competence` or `misconception_resistance`.
- `success_prior`: evidence-backed tendency toward successful use.
- `misconception_prior`: evidence-backed tendency toward misconception/error.
- `prior_strength`: active prior for the node polarity.

## Mastery Semantics

`mastery` has one meaning with two polarities:

- positive/neutral nodes: learner competence.
- negative nodes: resistance to the misconception encoded by the node.

For negative strategy attraction, low mastery means high vulnerability:

```text
negative_strategy_attraction = trigger_score * (1.2 - mastery)
```

Do not use `mastery` as an error tendency. Use `misconception_prior` for that.

## Evidence Mapping

The builder initializes cognitive state with:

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

## Edge Fields

Important edge fields include:

- `relation`: semantic relation, such as `INVOLVES`, `ENABLES_STRATEGY`, `USES_SKILL`, or `CONFLICTS_WITH`.
- `sequence_index`: ordered L3 execution position for strategy-to-rule edges.
- `mu_friction`: context friction in `[0, 1]`, used by slip logic.

## Schema Rule

If future implementation changes the interpretation of `mastery`, the polarity
contract, or the evidence mapping formula, update `ROADMAP.md` before changing
code. These fields are part of the paper method, not incidental metadata.
