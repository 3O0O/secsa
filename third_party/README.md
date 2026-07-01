# Third-Party Code

This directory stores local checkouts of external baseline repositories used by
the experiment harness.

- `Agent4Edu/`: official Agent4Edu checkout used for the primary LLM learner
  agent baseline.

Do not edit third-party code as if it were SECSA source. Configure paths through
`.env`, for example:

```text
AGENT4EDU_ROOT=third_party/Agent4Edu
```

