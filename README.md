# vllm-bench: latency, throughput and cost of an open-weight LLM on one GPU

Load-tests an OpenAI-compatible vLLM endpoint and compares **bf16 vs 4-bit AWQ** for the same model family
(Qwen2.5-7B-Instruct). Reports p50/p95/p99 latency, time to first token, output tokens/s and **USD per 1M
output tokens** at concurrency 1, 8 and 32.

## Honest scope
- Single GPU, single run per setting, one synthetic prompt (about 600 input tokens), 128 output tokens, greedy decoding.
- Not a production traffic model: no variable prompt lengths, no multi-GPU, no autoscaling.
- Cost uses the hourly price I actually paid for the rented GPU, with no utilisation or idle time included.
- The harness itself is tested (percentiles, cost formula, error counting, streaming against a mock server): `pytest -q`.
- Results below are from a laptop (Ollama on Apple Silicon), not vLLM or a datacentre GPU.

## Run (one GPU box, e.g. RTX 4090 or A10G on a rental provider)
```
pip install -r requirements.txt
bash scripts/serve_bf16.sh &            # wait for "Application startup complete"
python bench.py --model Qwen/Qwen2.5-7B-Instruct --label qwen2.5-7b-bf16 \
    --gpu "RTX 4090 24GB" --gpu-usd-per-hour <price paid>
kill %1
bash scripts/serve_awq.sh &
python bench.py --model Qwen/Qwen2.5-7B-Instruct-AWQ --label qwen2.5-7b-awq \
    --gpu "RTX 4090 24GB" --gpu-usd-per-hour <price paid>
```
Results append to `results.json`. Quality check (do this too, or the speed comparison is meaningless):
run the same 50 prompts through both models and compare outputs against reference answers.

## Results (measured, Apple M5 16 GB, Ollama, Qwen2.5-7B-Instruct 4-bit)
Unique prompt per request (about 600 input tokens), 32 requests per level, about 48 output tokens per request (the model stops early; `max_tokens` was 128), greedy decoding. Cost is n/a (owned hardware).

| run | conc | p50 s | p95 s | TTFT p95 s | out tok/s | errors |
|---|---|---|---|---|---|---|
| default server | 1 | 2.94 | 3.17 | 0.96 | 16.9 | 0 |
| default server | 8 | 22.84 | 23.55 | 21.58 | 16.1 | 0 |
| default server | 32 | 49.27 | 90.84 | 88.90 | 16.0 | 0 |
| `OLLAMA_NUM_PARALLEL=4` | 1 | 2.14 | 2.34 | 0.14 | 23.1 | 0 |
| `OLLAMA_NUM_PARALLEL=4` | 8 | 16.06 | 17.25 | 15.26 | 22.7 | 0 |
| `OLLAMA_NUM_PARALLEL=4` | 32 | 34.44 | 63.46 | 61.51 | 22.9 | 0 |

### What these show
- **Throughput does not scale with concurrency.** It is flat (within about 5%) from 1 to 32 concurrent requests in both configurations, so latency grows with queue length: 8 concurrent requests take about 8x the single-request latency.
- **Setting `OLLAMA_NUM_PARALLEL=4` did not produce batching gains on this machine.** I did not verify from server logs that the setting took effect.
- **Run-to-run variance is large.** Concurrency-1 throughput was 16.9 vs 23.1 tok/s and TTFT 0.96 vs 0.14 s between the two runs, with the same prompts. I did not control for thermal state or background load, so do not read the gap as an effect of the setting.
- An earlier run (first entry in `results.json`, marked SUPERSEDED) reused one identical prompt and showed 0.04 s TTFT and 23.7 tok/s: that was prefix-cache reuse and is superseded. `bench.py` now uses unique prompts by default (`--same-prompt` restores the old behaviour).

### Not measured
vLLM, any NVIDIA GPU, continuous batching, bf16 vs quantised quality, long contexts. The `scripts/serve_bf16.sh` and `serve_awq.sh` runs on a rented GPU are the planned next step.

## What I'd look at next
Prefix caching on shared prompts, speculative decoding, continuous-batching limits (`--max-num-seqs`), and
KV-cache memory at longer contexts.

## Apple Silicon (MacBook) variant
vLLM targets NVIDIA GPUs, so on a Mac use MLX's OpenAI-compatible server with the same harness:
```
bash scripts/serve_mlx_4bit.sh &     # wait until it is listening
python bench.py --model mlx-community/Qwen2.5-7B-Instruct-4bit --label qwen2.5-7b-mlx-4bit --gpu "Apple M5 <RAM>GB"
kill %1
bash scripts/serve_mlx_8bit.sh &
python bench.py --model mlx-community/Qwen2.5-7B-Instruct-8bit --label qwen2.5-7b-mlx-8bit --gpu "Apple M5 <RAM>GB"
```
Cost column shows n/a for owned hardware. Label these results as laptop MLX numbers, not vLLM or datacentre GPU numbers.
Close other apps and keep the laptop plugged in; thermal throttling changes results, so note it.

## Data source and retrieval

There is no external dataset. The prompt is synthetic: a fixed instruction
plus a repeated filing-style sentence built in `bench.py` (about 600 input
tokens), with a per-request nonce prefix by default so prefix-cache reuse does
not flatter the result. It is not a real filing. The endpoint under test is
supplied by the operator with `--base-url` and must speak the OpenAI-compatible
streaming completions API; the model weights are served by that endpoint and
are not in this repository. `results.json` holds historical runs recorded on
an Apple M5 laptop through Ollama, including one superseded entry that reused
an identical prompt. Those numbers describe that machine and those runs only.
A new run appends its label, model, GPU name, hourly price and per-level
metrics to `results.json`; record the date, hardware and price paid alongside
any result you publish, because the harness does not stamp them itself.

## Error handling

- A non-200 response is counted as an error with its HTTP status, and any
  network, timeout or stream-parsing exception is counted as an error with its
  exception type. Errors are never silently dropped: each level reports
  `requests` and `errors`, with a 600 second per-request timeout.
- Latency and time-to-first-token percentiles are computed over successful
  requests only, so read them together with the error count. A level with many
  errors can show deceptively good latency.
- Output tokens come from the stream usage block when the server sends one,
  and fall back to counting streamed text chunks when it does not. The two are
  not identical measures, so compare runs from servers with the same usage
  behaviour.
- Percentiles of an empty sample and cost at zero throughput return NaN rather
  than a fabricated number. Cost is reported as `n/a` when no hourly price is
  supplied, for owned hardware.
- Warmup requests run before timing and their failures are not counted, so
  check the endpoint is actually serving before trusting a level.
- Results are appended to `results.json`, creating it if missing. A corrupt
  existing file raises instead of being overwritten.

## Error analysis and limitations

- In the recorded laptop runs, throughput was flat within about 5% from
  concurrency 1 to 32 in both configurations, so latency grew with queue
  length: 8 concurrent requests took about 8 times the single-request latency,
  and p95 latency at concurrency 32 reached 90.84 s in the default
  configuration. That is queueing on one small machine, not a serving-stack
  limit.
- Run-to-run variance was large: concurrency-1 throughput of 16.9 versus
  23.1 tokens/s and time to first token of 0.96 s versus 0.14 s between two
  runs with the same prompts. Thermal state and background load were not
  controlled, so that gap cannot be read as an effect of
  `OLLAMA_NUM_PARALLEL=4`, whose effect was also not verified from server logs.
- The superseded first entry shows the main measurement trap: an identical
  prompt every request reused the prefix cache and produced a 0.04 s time to
  first token. Unique prompts are now the default; `--same-prompt` restores the
  old behaviour for cache studies.
- Requests stopped early at about 48 output tokens against a 128 token cap, so
  throughput reflects short generations. One synthetic prompt shape, greedy
  decoding, a single run per setting and no variable prompt lengths mean this
  is not a production traffic model.
- No answer-quality comparison was run, so the bf16 versus 4-bit AWQ speed
  comparison this harness is built for is not yet supported by committed
  results. vLLM, any NVIDIA GPU, continuous batching and long contexts are not
  measured. Cost per million tokens uses only the supplied hourly price and
  measured throughput, with no utilisation or idle time included.

## Run and test

Follow "Run" above against a serving endpoint, or the Apple Silicon variant.
The harness tests need no GPU, because `mock_server.py` is a tiny fake
streaming server used only as a test fixture:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests cover percentile interpolation, the cost formula, a full level
against the mock server, and error counting against an unreachable endpoint.
Continuous integration runs the same tests plus a compile check; it does not
run a model.

## Licence

MIT. See [LICENSE](LICENSE).
