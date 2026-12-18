import asyncio, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from aiohttp.test_utils import TestServer
from bench import percentile, cost_per_million_tokens, run_level
from mock_server import make_app

def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert math.isnan(percentile([], 50))

def test_cost_formula():
    # $2/h at 1,000 tok/s -> 3.6M tok/h -> $0.5556 per 1M tokens
    assert cost_per_million_tokens(2.0, 1000) == pytest.approx(0.5556, abs=1e-3)
    assert math.isnan(cost_per_million_tokens(2.0, 0))

def test_run_level_against_mock():
    async def go():
        server = TestServer(make_app()); await server.start_server()
        try:
            return await run_level(f"http://127.0.0.1:{server.port}", "m", 4, 12, 20, 1)
        finally:
            await server.close()
    r = asyncio.run(go())
    assert r["errors"] == 0 and r["requests"] == 12
    assert r["out_tokens_per_s"] > 0 and r["ttft_p95_s"] > 0
    assert r["lat_p95_s"] >= r["lat_p50_s"]

def test_counts_errors_not_drops():
    r = asyncio.run(run_level("http://127.0.0.1:9", "m", 2, 4, 5, 0))
    assert r["errors"] == 4

def test_percentile_endpoints_and_cost_guard():
    assert percentile([3, 1, 2], 0) == 1
    assert percentile([3, 1, 2], 100) == 3
    assert math.isnan(cost_per_million_tokens(2.0, -10))
