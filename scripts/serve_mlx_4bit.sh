#!/usr/bin/env bash
# Apple Silicon: OpenAI-compatible server via MLX. ~4.5 GB download.
pip install -q mlx-lm
python -m mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8000
