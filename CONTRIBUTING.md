# Milestone workflow

- Start from the latest main; use a focused feature or experiment branch.
- Include a reproducible benchmark, exact model/runtime/settings, workload, sample size, p50/p95/p99, quality and limitations. Distinguish cached response, TTFT, stream chunk gap, and end-to-end latency.
- Keep private data, personal contact details, credentials, model weights and machine-specific paths out of commits. Use synthetic examples. Never publish proprietary work.
- Run locally: `python3 -B -m unittest -v`. For actual inference changes, run the relevant real-model benchmark on the specified hardware; do not pass fake results as real benchmarks.
- Push the branch, open a pull request, review the diff for correctness/security/claims and wait for CI. Merge only after relevant checks pass. Keep failed or inconclusive experiments explicitly labeled; do not inflate measured results or delete contradictory evidence.
- Never force-push main. Use follow-up PRs for regressions and record next hypotheses in the PR.
