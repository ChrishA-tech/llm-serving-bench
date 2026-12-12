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
