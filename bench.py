"""Load-test an OpenAI-compatible completions endpoint (vLLM) and report latency, throughput and cost.

Measures per request: time to first token (TTFT), end-to-end latency, output tokens.
Reports per concurrency level: p50/p95/p99 latency, p50/p95 TTFT, output tokens/s, req/s, errors,
and cost per 1M output tokens from a GPU hourly price you supply.
"""
import argparse, asyncio, json, math, time
import aiohttp

PROMPT = ("Summarise the following filing excerpt in three bullet points, then list every monetary "
          "amount with its label. ") + ("Revenue rose on higher volumes while operating costs were flat. " * 40)


def percentile(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def cost_per_million_tokens(gpu_usd_per_hour, tokens_per_sec):
    if tokens_per_sec <= 0:
        return float("nan")
    return gpu_usd_per_hour / (tokens_per_sec * 3600) * 1_000_000


async def one_request(session, url, model, max_tokens, nonce=None):
    prompt = PROMPT if nonce is None else f"[request {nonce}] " + PROMPT
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, chunks, usage_tokens = None, 0, None
    try:
        async with session.post(url, json=body) as r:
            if r.status != 200:
                return {"ok": False, "err": f"http {r.status}"}
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                msg = json.loads(line[5:])
                if msg.get("usage"):
                    usage_tokens = msg["usage"].get("completion_tokens")
                if msg.get("choices") and msg["choices"][0].get("text"):
                    chunks += 1
                    if ttft is None:
                        ttft = time.perf_counter() - t0
        return {"ok": True, "lat": time.perf_counter() - t0, "ttft": ttft,
                "tokens": usage_tokens if usage_tokens is not None else chunks}
    except Exception as e:  # network/timeout: count as error, never silently drop
        return {"ok": False, "err": type(e).__name__}


async def run_level(base_url, model, concurrency, n_requests, max_tokens, warmup, unique=True):
    url = base_url.rstrip("/") + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for _ in range(warmup):
            await one_request(session, url, model, max_tokens)
        sem = asyncio.Semaphore(concurrency)

        async def guarded(i):
            async with sem:
                return await one_request(session, url, model, max_tokens, nonce=(f"{concurrency}-{i}" if unique else None))

        t0 = time.perf_counter()
        results = await asyncio.gather(*[guarded(i) for i in range(n_requests)])
        wall = time.perf_counter() - t0
    ok = [r for r in results if r["ok"]]
    toks = sum(r["tokens"] for r in ok)
    return {"concurrency": concurrency, "requests": n_requests, "errors": n_requests - len(ok), "mean_out_tokens": round(toks / max(len(ok), 1), 1),
            "wall_s": round(wall, 2), "req_per_s": round(len(ok) / wall, 3),
            "out_tokens_per_s": round(toks / wall, 1),
            "lat_p50_s": round(percentile([r["lat"] for r in ok], 50), 3),
            "lat_p95_s": round(percentile([r["lat"] for r in ok], 95), 3),
            "lat_p99_s": round(percentile([r["lat"] for r in ok], 99), 3),
            "ttft_p50_s": round(percentile([r["ttft"] for r in ok if r["ttft"]], 50), 3),
            "ttft_p95_s": round(percentile([r["ttft"] for r in ok if r["ttft"]], 95), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="e.g. qwen2.5-7b-bf16 or qwen2.5-7b-awq")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gpu", default="unspecified", help="GPU name for the record, e.g. 'RTX 4090 24GB'")
    ap.add_argument("--gpu-usd-per-hour", type=float, default=0.0, help="rental price you paid; leave 0 for owned hardware (cost column shows n/a)")
    ap.add_argument("--same-prompt", action="store_true")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    levels = []
    for c in a.concurrency:
        lv = asyncio.run(run_level(a.base_url, a.model, c, a.requests, a.max_tokens, a.warmup, unique=not a.same_prompt))
        lv["usd_per_1m_out_tokens"] = round(cost_per_million_tokens(a.gpu_usd_per_hour, lv["out_tokens_per_s"]), 3) if a.gpu_usd_per_hour > 0 else "n/a"
        levels.append(lv)
        print(json.dumps(lv))
    rec = {"label": a.label, "model": a.model, "gpu": a.gpu, "gpu_usd_per_hour": a.gpu_usd_per_hour,
           "max_tokens": a.max_tokens, "levels": levels}
    try:
        data = json.load(open(a.out))
    except FileNotFoundError:
        data = []
    data.append(rec)
    json.dump(data, open(a.out, "w"), indent=2)

    print("\n| label | conc | p50 s | p95 s | TTFT p95 s | tok/s | $/1M out | errors |\n|---|---|---|---|---|---|---|---|")
    for lv in levels:
        print(f"| {a.label} | {lv['concurrency']} | {lv['lat_p50_s']} | {lv['lat_p95_s']} | {lv['ttft_p95_s']} | "
              f"{lv['out_tokens_per_s']} | {lv['usd_per_1m_out_tokens']} | {lv['errors']} |")


if __name__ == "__main__":
    main()
