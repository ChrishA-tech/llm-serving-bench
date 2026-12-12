# vllm-bench: latency, throughput and cost of an open-weight LLM on one GPU

Load-tests an OpenAI-compatible vLLM endpoint and compares **bf16 vs 4-bit AWQ** for the same model family
(Qwen2.5-7B-Instruct). Reports p50/p95/p99 latency, time to first token, output tokens/s and **USD per 1M
output tokens** at concurrency 1, 8 and 32.

## Honest scope
- Single GPU, single run per setting, one synthetic prompt (about 600 input tokens), 128 output tokens, greedy decoding.
- Not a production traffic model: no variable prompt lengths, no multi-GPU, no autoscaling.
- Cost uses the hourly price I actually paid for the rented GPU, with no utilisation or idle time included.
- The harness itself is tested (percentiles, cost formula, error counting, streaming against a mock server): `pytest -q`.
- **Results below are empty until I run them on a real GPU.**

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

## Results
| label | concurrency | p50 s | p95 s | TTFT p95 s | tok/s | $/1M out | errors |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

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
