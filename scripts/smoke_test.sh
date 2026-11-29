#!/usr/bin/env bash
# Phase 1 smoke test: one prompt per model through llama_main, raw output saved, metrics appended to results/runs.jsonl.
# Usage: scripts/smoke_test.sh [host_label]   (default: laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
HOST="${1:-laptop}"; BIN="${BIN:-bin/host/llama_main}"; THREADS="${THREADS:-4}"
Q="What is the capital of France? Answer in one word."
QWEN=$(printf "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" "$Q")
LLAMA=$(printf "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n" "$Q")
mkdir -p results/phase1
# name | quant | pte | tokenizer | family
MODELS="qwen3_0_6b|8da4w|models/qwen3_06b/qwen3_0_6b_8da4w.pte|models/qwen3_06b/tokenizer.json|qwen3
qwen3_1_7b|8da4w|models/qwen3_17b/qwen3_1_7b_8da4w.pte|models/qwen3_17b/tokenizer.json|qwen3
llama32_1b_spinquant|spinquant_int4_eo8|models/llama32_1b_spinquant_community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8.pte|models/llama32_1b_spinquant_community/tokenizer.model|llama3
llama32_1b_qlora|qlora_int4_eo8|models/llama32_1b_qlora_community/Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte|models/llama32_1b_qlora_community/tokenizer.model|llama3"
while IFS="|" read -r name quant pte tok fam; do
  [[ "$fam" == qwen3 ]] && P="$QWEN" || P="$LLAMA"
  out="results/phase1/smoke_${name}_${HOST}.stdout"; err="results/phase1/smoke_${name}_${HOST}.stderr"
  /usr/bin/time -v "$BIN" --model_path "$pte" --tokenizer_path "$tok" --prompt "$P" --temperature 0 \
    --max_new_tokens 16 --cpu_threads "$THREADS" > "$out" 2> "$err"
  python3 scripts/log_smoke.py "$out" "$err" "$name" "$quant" "$pte" "$HOST" "$THREADS"
done <<< "$MODELS"
