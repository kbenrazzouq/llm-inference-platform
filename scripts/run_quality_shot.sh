#!/usr/bin/env bash
VARIANT=$1
lm-eval run -M local-completions -a model=qwen,base_url=http://localhost:8000/v1/completions,num_concurrent=4,tokenizer_backend=huggingface,tokenizer=Qwen/Qwen2.5-1.5B-Instruct -t arc_challenge,hellaswag -f 0 --seed 1234 -L 2000 -s -o quality/zeroshot/$VARIANT