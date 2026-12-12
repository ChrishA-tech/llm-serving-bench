#!/usr/bin/env bash
# 8-bit comparison (~8 GB download; needs 16 GB+ unified memory, 24 GB+ is comfortable).
pip install -q mlx-lm
python -m mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-8bit --port 8000
