"""Tiny fake OpenAI-style streaming server used only to test bench.py without a GPU."""
import asyncio, json
from aiohttp import web

async def completions(request):
    body = await request.json()
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    n = body["max_tokens"]
    await asyncio.sleep(0.05)
    for _ in range(n):
        await resp.write(b"data: " + json.dumps({"choices": [{"text": "x"}]}).encode() + b"\n\n")
        await asyncio.sleep(0.002)
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": n}}).encode() + b"\n\n")
    await resp.write(b"data: [DONE]\n\n")
    return resp

def make_app():
    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    return app

if __name__ == "__main__":
    web.run_app(make_app(), port=8000)
