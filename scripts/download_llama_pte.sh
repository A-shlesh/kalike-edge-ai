#!/usr/bin/env bash
# Download the ExecuTorch team's pre-exported Llama 3.2 1B Instruct .pte files (SpinQuant and QLoRA,
# INT4 weights / 8-bit embeddings). These Hugging Face repos are NOT gated (the meta-llama checkpoints
# are), and they are linked from the executorch v1.6.0 examples/models/llama/README.md. ~1.1 GB each.
# Use is under the Llama 3.2 Community License.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/.venv/bin/activate"
for v in SpinQuant QLORA; do
  dir="$ROOT/models/llama32_1b_$(echo "$v" | tr 'A-Z' 'a-z')_community"
  hf download "executorch-community/Llama-3.2-1B-Instruct-${v}_INT4_EO8-ET" --local-dir "$dir" --exclude "*.ipynb"
  ls -lh "$dir"
done
echo "Check against models/CHECKSUMS.txt:  (cd models && sha256sum -c CHECKSUMS.txt)"
