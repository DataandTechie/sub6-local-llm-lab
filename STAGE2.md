# Stage 2 — 135M real inference

Same Apple M5 Mac, 16 GB RAM, ~492 GiB available disk before pull. Official free Ollama tag `smollm2:135m-instruct-q5_0`, 105,010,673 bytes, 134.52M GGUF Q5_0 parameters, verified installed digest `b4ae22539f3fa19d095f2263e28d6e9874aef13546d9df6f4fb79ed966adc2fe`; [official tag registry](https://registry.ollama.com/library/smollm2/tags). Existing Llama 3.2 model unchanged. Only the official model was downloaded; no remote inference, no private data. MLX/llama.cpp CLI or Python runtimes not installed; no runtime install attempted. On-device requests use ordinary Ollama loopback generate API, no exact-response cache. Common prefixes may be reused by backend; prompt evaluation counts are recorded.

## Latency and quality

| Workload | N | p50 TTFT ms | p95 TTFT ms | p95 E2E ms | p95 server mean decode ms/token | Exact output |
|---|---:|---:|---:|---:|---:|---:|
| Warm arithmetic short, distinct nonce | 30 | 7.4695 | 10.1643 | 27.5275 | 2.3109 | 0/30 (29/30 correct equation, one wrong; formatting failed all) |
| Warm multi-token, distinct nonce | 30 | 7.5383 | 10.4795 | 47.7851 | 2.4786 | 0/30 |
| Naive one-token chat, context 512 | 50 | 6.4547 | 20.2557 | 20.2817 | n/a | 0/50 |
| CPU-only same one-token test | 30 | 15.7178 | 20.1094 | 20.365 | n/a | 0/30 |
| Parallel warm requests | 4 | 41.394 | 98.3422 | 115.7373 | 3.0850 | 0/4 |
| Held-out minimal raw one-token completion | 40 | 7.1709 | 9.7233 | 9.7729 | n/a | 1/40 |
| Held-out few-shot raw one-token completion | 40 | 5.4702 | 6.5061 | 6.5592 | n/a | 22/40 |

- **Genuine decoder measured <6 ms**: 2.4786 ms p95 per-request server average decode/token on the 30 multi-token cases, ~403 tokens/sec at this average decode throughput threshold; 3.6757 ms p95 observed gap between streamed nonempty chunks over 450 gaps; p99 chunk gap 3.9188 ms. These are not exact individual-token p95 and are not time to first token or finished output latency. One-token samples' server eval_duration reports 0.001 ms while first-token evaluation is in prefill: not a valid token decoding speed claim.
- Stage 1 comparable validated multi-token baseline server mean decode/token p95 15.4878 ms; 135M sample 6.25× faster on this timing metric, **not** a quality-equivalent speedup. Baseline had 12/12 exact, tiny model 0/30.
- Largest speed gain is model-size reduction, not raw prompts or CPU. GPU-default one-token first group includes context reload (p99 TTFT 289.0 ms); recorded rather than discarded. CPU group has explicit warmup and is slower than GPU-default median. Cannot conclude exact apples-to-apples CPU p95 because first GPU config transition included.
- Cold first request TTFT 655.742 ms / E2E 671.944 ms, server load 526.253 ms. Cold output also failed strict formatting.
- Held-out arithmetic one-token raw few-shot test uses three examples only, 40 fixed seeded distinct unseen one-digit sums, first test/warmup excluded. It beats minimal prompting, but **55% exact accuracy is not deployable**. Observed 22/40 = 55%; p95 E2E exceeds 6 ms (6.5592). p50 5.5466 ms passes only the median threshold. Do not claim arbitrary sub-6 ms fresh generation.
- Edge cases: Telugu wrong text; strict JSON malformed/unparseable (length-capped), long prompt echoed filler, deliberate tiny timeout raised TimeoutError and pre-cancel raised InterruptedError. The 135M model fails the intended edge quality gate. Llama3.2 already achieves much higher smoke-test accuracy.

## Next experiment

Compare a somewhat larger compact 0.5–1B model on the same exact fixed prompts and Apple-native runtime if available, set a quality floor before selection, improve prefill and optimize for defined tasks with constrained output. For general workloads preserving accuracy, route deterministically to a stronger model for unsupported/uncertain cases (measure full fallback latency including routing, not just the fast path). Verify language coverage and structured output independently. A 135M model is not a replacement for a robust general-purpose assistant. No additional model or runtime was installed.

## Reproduce

Run from a fresh isolated copy of this code (output files are exclusively created, never overwritten):
```sh
ollama list
python3 -B tiny_lab.py --output tiny-benchmark.json
python3 -B tiny_specialized.py
```

Measured raw data: `tiny-benchmark.json`, `tiny-specialized.json`. These are exploratory local-device results with nearest-rank percentiles, small N and uncontrolled background load. Stage 1 report remains in README.md.
