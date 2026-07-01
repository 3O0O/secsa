# SECSA Artifact Policy

This directory is reserved for reproducible experiment outputs.

Keep source code, configs, and documentation outside generated run folders. Use:

- `artifacts/runs/` for run summaries, predictions, traces, and evaluation packets.
- `artifacts/graphs/` for generated graph snapshots used by local experiments.
- `artifacts/cache/` for reusable local caches that can be regenerated.
- `artifacts/run_index/` for summary-only records of obsolete or removed tuning runs.

Keep only paper-relevant or current reference runs in `artifacts/runs/`.
Intermediate tuning runs should be reduced to `summary.json`, `report.json`, and
`manifest.json` under `artifacts/run_index/` before the full generated bundle is
removed.

The run and cache directories are ignored by Git. Keep this README tracked so
future coding agents know where generated files belong.
