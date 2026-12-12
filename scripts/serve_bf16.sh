#!/usr/bin/env bash
# Full-precision baseline. Needs a >=24 GB GPU for a 7B model in bf16.
pip install -q vllm
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --max-model-len 4096 --port 8000
