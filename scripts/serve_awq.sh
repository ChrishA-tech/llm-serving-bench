#!/usr/bin/env bash
# 4-bit AWQ quantised variant of the same model family.
pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --max-model-len 4096 --port 8000
