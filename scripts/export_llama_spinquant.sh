#!/usr/bin/env bash
# Export Meta Llama 3.2 1B Instruct SpinQuant (pre-quantised INT4, EO8) to ExecuTorch with
# KV cache, SDPA-with-KV-cache and XNNPACK delegation.
# Source: executorch v1.6.0 examples/models/llama/README.md, "Step 2: Prepare model" -> SpinQuant,
#         and its config examples/models/llama/config/llama_xnnpack_spinquant.yaml
#         (preq_mode preq_8da4w_out_8da8w, group size 32, 8-bit embeddings, use_spin_quant native,
#          max_seq_length/max_context_length 2048).
# seq_len: 2048 is the value the official config and the README perplexity evaluation use. It is
# >= the 1024 we need (quiz prompt ~700-900 tokens incl. output), and the KV cache cost for a 1B
# model at 2048 is small, so we keep the documented value instead of an untested one.
#
# Required files (download yourself from https://www.llama.com/llama-downloads/ ->
# "Llama 3.2 1B Instruct" -> the SpinQuant / INT4-EO8 quantized variant) into
# models/llama32_1b_spinquant/:  consolidated.00.pth  params.json  tokenizer.model
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ET_SRC="${ET_SRC:-$HOME/src/executorch}"   # executorch git checkout at tag v1.6.0
DIR="$ROOT/models/llama32_1b_spinquant"
CKPT="$DIR/consolidated.00.pth"
PARAMS="$DIR/params.json"

for f in "$CKPT" "$PARAMS" "$DIR/tokenizer.model"; do
  [[ -f "$f" ]] || { echo "Missing $f - download the SpinQuant checkpoint from llama.com first." >&2; exit 1; }
done

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

cd "$ET_SRC"
python -m executorch.extension.llm.export.export_llm \
  --config examples/models/llama/config/llama_xnnpack_spinquant.yaml \
  +base.model_class="llama3_2" \
  +base.checkpoint="$CKPT" \
  +base.params="$PARAMS" \
  +export.output_dir="$DIR" \
  +export.output_name="$DIR/llama32_1b_spinquant.pte"  # full path: export_llm resolves output_name against the cwd, not output_dir

ls -lh "$DIR"
