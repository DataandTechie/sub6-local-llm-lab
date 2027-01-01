# Sub-6 ms Local LLM Lab

Reproducible research benchmark on an Apple Silicon Mac, 2027-01-01 IST. No inference deployment, no API keys, no private prompt data, no remote inference. Goal: tightly bound the fast path and separately quantify fresh inference latency. **Fresh-generation latency target NOT met.** Cached HTTP response path passed sub-6 ms locally.

## Device and runtime
- MacBook Pro, Apple M5, 10 CPU cores (4 P / 6 E), 16 GB unified memory, macOS 26.7.1, arm64.
- Preinstalled Ollama running at 127.0.0.1:11434. Stage 1 installed model: llama3.2:latest (3.2B, Q4_K_M, GGUF, ~2.02 GB), digest a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72.
- No model downloads or dependencies installed. Model not loaded before baseline. Cold first request measures model load too, not cold disk-cache guarantee. Existing Ollama model retained at standard 5-minute keep-alive; no service restart/unload.
- Every timing is in milliseconds; percentile method nearest rank, small-N p95/p99 are exploratory rather than production SLO. One device and one run; thermal and background load not controlled.

## Measured result

| Workload | N | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Warm distinct short prompts TTFT | 12 | 64.7165 | 68.0552 | 68.0552 |
| Warm distinct short prompts E2E | 12 | 83.4841 | 88.7353 | 88.7353 |
| Server average decode/token (short output) | 12 | 9.3075 | 10.2875 | 10.2875 |
| Warm repeated prompt TTFT | 5 | 19.1883 | 38.1503 | 38.1503 |
| Warm repeated prompt E2E | 5 | 37.1553 | 56.4451 | 56.4451 |
| Four concurrent requests TTFT | 4 | 96.8285 | 431.6139 | 431.6139 |
| Four concurrent requests E2E | 4 | 226.279 | 562.0198 | 562.0198 |
| Multi-token validated output TTFT | 12 | 65.6119 | 87.1383 | 87.1383 |
| Multi-token validated output E2E | 12 | 155.1125 | 180.1256 | 180.1256 |
| Multi-token server average decode/token | 12 | 14.844 | 15.4878 | 15.4878 |
| Multi-token streaming chunk gap | 48 | 17.7215 | 19.815 | 21.027 |
| In-process exact cache response lookup | 5000 | 0.0007 | 0.0017 | 0.0019 |
| In-process cache namespace miss lookup | 5000 | 0.0007 | 0.0016 | 0.0019 |
| Four-thread cache lookup | 4000 | 0.0007 | 0.0007 | 0.0008 |
| Authenticated HTTP cached local response | 300 | 0.1787 | 0.3277 | 0.4077 |

Cold first TTFT 1407.49 ms, E2E 1429.28 ms; model load 1308.13 ms. HTTP cache seeded once by **real local inference**, then 300 new localhost request connections returned the same exact completed output. The first model-backed cache miss took 116.48 ms; a different namespace took 52.37 ms (cache miss); explicit disabled cache took 42.31 ms (cache miss, server-side prompt reuse may still occur). Cache is not a speedup to actual token generation and cache-miss lookup does not measure inference. TTFT is first nonempty streamed text chunk, not necessarily one token; chunk gaps are not exact ITL. Server average decode/token is eval_duration / eval_count, not per-token tail latency. Distinct prompt IDs avoid exact-response repeats but backend prefix reuse may occur; KV cache not disabled.

## Optimization experiments
Three same-task modes, 12 trials/mode after one warmup:
- Context 2048, standard instruction template: 67.3878 ms TTFT p95, 86.3303 ms E2E p95, 12/12 exact "4".
- Context 512, standard template: 72.981 ms TTFT p95, 91.968 ms E2E p95, 12/12 exact. No benefit in this sample.
- Context 512, raw completion: 70.7205 ms TTFT p95, 202.2357 ms E2E p95, **0/12 exact**, all length-capped. Do not ship.
- Exploratory prompt "Case ID. Name three colors..." caused irrelevant case-ID replies in 8/8 requests (seven length-capped). Revised instruction explicitly ignored the nonsemantic nonce and specified expected output: correct 12/12, latency in table. Demonstrates fragile prompt format and correctness gates, not general model competence.
- For deterministic repeated tasks the exact-result cache is opt-in and includes namespace, model digest, full prompt and generation settings; LRU and approximate byte-budget bounded; only complete stop-terminated outputs cached. No semantic matching, no cached errors, no persistent storage. Ephemeral server bound to loopback, randomly generated bearer token, closes at test end. Not production multi-user auth, TLS, isolation or operating service.

## Edge-case coverage
- 10 unit tests: invalid/empty/whitespace/oversize UTF-8, invalid namespace/num_predict/timeout, cache config/digest/prompt/namespace isolation, LRU & approximate memory budget/replacement, rejection of invalid cache payload, concurrent namespaces, pre-cancel, percentile math. All passed.
- Actual arithmetic output 12/12; Telugu returned నమస్కారం on a 16-token budget (length-capped, therefore not cache-safe); JSON parsed and matched expected; ~290 evaluated-token long prompt TTFT 219.71 ms, output "OK." (not exact "OK"); deliberately short timeout raised TimeoutError; pre-cancel raised InterruptedError.
- Real mid-request cancellation observed InterruptedError at 116.04 ms from call initiation (cancel set at 100 ms), next request recovered with "YES". This checks client stream closing only; server cancellation/compute cessation not verified. Socket read timeout is not a strict total deadline during blocked I/O.
- Loopback HTTP invalid request returned 400; wrong auth 403; namespace miss and cache-disabled path verified. Concurrent model requests performed; first-token and E2E latency degraded substantially.
- Actual OS memory-pressure, process crash/restart, model swap, arbitrary malformed backend frames, sustained load, security/auth penetration, diverse real-world quality, and multimodal/model-scale tasks still need larger dedicated controlled tests. No destructive RAM pressure performed.

## Reproduce
Use local Python 3 standard library and the existing Ollama model digest shown above. No network beyond localhost. Run in a fresh isolated copy of source files (model benchmark JSON outputs use exclusive creation and refuse overwrite):
```sh
python3 -B -m unittest -v
python3 -B local_lab.py --n 12 --output benchmark.json
python3 -B optimize_lab.py
python3 -B quality_lab.py
```
Before comparing a rerun, check `ollama list` and `curl http://127.0.0.1:11434/api/ps` to document loaded status. Run during quiet conditions. Cached results do not establish LLM performance. To target <6 ms/token genuine inference next, use smaller 0.3–1B quantized model (download separately with approval if needed), compare Metal/MLX and llama.cpp, test after model warmup, optimize prompt/KV reuse, optional speculative decoding, and measure quality vs latency. A 6 ms p95 TTFT for arbitrary prompts or full generation is not a credible blanket guarantee. Pursue bounded intent/classification or exact-cache fast paths separately.

## References
- Ollama Generate API durations/prompt and eval counts: https://docs.ollama.com/api/generate
- Apple mlx-lm: https://github.com/ml-explore/mlx-lm
- llama.cpp native benchmark scope: https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md

Stage 2 results: see [STAGE2.md](STAGE2.md) for real tiny-model speed versus quality. Fresh decode/token target achieved in a narrow performance metric; overall TTFT/E2E and accuracy targets remain unmet.
