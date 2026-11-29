#!/usr/bin/env bash
# Export Qwen3-1.7B to ExecuTorch: 8da4w quantisation, KV cache, SDPA-with-KV-cache, XNNPACK.
# Source: executorch v1.6.0 examples/models/qwen3/README.md ("Export 1.7b to XNNPack, quantized with 8da4w")
#         and its config examples/models/qwen3/config/qwen3_xnnpack_q8da4w.yaml
#         (max_seq_length/max_context_length 2048, embedding_quantize 8,0, extended XNNPACK ops).
# The export downloads the Qwen/Qwen3-1.7B checkpoint from Hugging Face (~3.5 GB) the first time.
# Export-time only; nothing is downloaded at runtime.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ET_SRC="${ET_SRC:-$HOME/src/executorch}"   # executorch git checkout at tag v1.6.0
OUT_DIR="$ROOT/models/qwen3_17b"
mkdir -p "$OUT_DIR"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

cd "$ET_SRC"
python -m executorch.extension.llm.export.export_llm \
  --config examples/models/qwen3/config/qwen3_xnnpack_q8da4w.yaml \
  +base.model_class="qwen3_1_7b" \
  +base.params="examples/models/qwen3/config/1_7b_config.json" \
  +export.output_dir="$OUT_DIR" \
  +export.output_name="$OUT_DIR/qwen3_1_7b_8da4w.pte"  # full path: export_llm resolves output_name against the cwd, not output_dir

# The C++ runner needs the HF tokenizer.json; copy it next to the .pte from the HF cache.
SNAP="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"Qwen/Qwen3-1.7B\", allow_patterns=[\"tokenizer*.json\"]))")"
cp "$SNAP/tokenizer.json" "$SNAP/tokenizer_config.json" "$OUT_DIR/"
ls -lh "$OUT_DIR"
