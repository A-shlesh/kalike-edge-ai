# Phase 1 notes: ExecuTorch setup, export, runner (laptop)

## Versions (pinned)
- ExecuTorch 1.6.0 (pip, CPU variant), torch 2.15.0+cpu, torchao 0.18.0, pytorch-tokenizers 1.6.0 — see `requirements-export.txt`.
- ExecuTorch source checkout for configs and the C++ runner: `~/src/executorch`, tag `v1.6.0` (commit 4776f71).
- Host: WSL2 Ubuntu 24.04, x86_64, Intel Core 7 150U, Python 3.12.3, cmake 4.4.4 (pip, inside `.venv`).

## Where each command came from
| Step | Source (in executorch v1.6.0) |
|---|---|
| pip install (cpu index) | `docs/source/getting-started.md` |
| Qwen3 export | `examples/models/qwen3/README.md` + `config/qwen3_xnnpack_q8da4w.yaml` |
| Llama SpinQuant export | `examples/models/llama/README.md` Step 2 + `config/llama_xnnpack_spinquant.yaml` |
| Runner build | `examples/models/llama/README.md` Step 3 (`cmake --workflow llm-release`, then `--preset llama-release`) |
| Runner flags | `llama_main --help` (flags from `examples/models/llama/main.cpp`) |

## Export settings
- Both: KV cache, SDPA-with-KV-cache, XNNPACK (extended ops), fp32 dtype override, max_seq_length = max_context_length = 2048 (value used by both official configs; >= the 1024 we need).
- Qwen3-0.6B: `qmode 8da4w`, 8-bit embeddings. Checkpoint auto-downloaded from HF `Qwen/Qwen3-0.6B` at export time.
- Llama 3.2 1B Instruct SpinQuant: `preq_mode preq_8da4w_out_8da8w`, group size 32, 8-bit embeddings, `use_spin_quant native`. Needs `consolidated.00.pth`, `params.json`, `tokenizer.model` in `models/llama32_1b_spinquant/` (from llama.com or HF `meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8`).

## llama_main flags (from `--help`)
| Purpose | Flag | Default |
|---|---|---|
| Model | `--model_path` | `llama2.pte` |
| Tokenizer | `--tokenizer_path` | `tokenizer.bin` |
| Prompt | `--prompt` / `--prompt_file` (overrides prompt) | |
| Output length | `--max_new_tokens` (capped by max_seq_len − prompt tokens) | -1 |
| Sequence length | `--seq_len` is DEPRECATED; the limit comes from the .pte (2048) | 128 |
| Temperature | `--temperature` (0 = greedy argmax, deterministic) | 0.8 |
| CPU threads | `--cpu_threads` (-1 = heuristic) | -1 |
| Other | `--warmup`, `--num_bos`, `--num_eos`, `--ignore_eos`, `--etdump_path`, `--data_paths`, `--method_name` | |

## Findings that matter for later phases
1. **No chat template in the runner.** `llama_main` sends the prompt as-is (checked `main.cpp`, `text_llm_runner.cpp`; Qwen3 README: "you have to apply the chat template manually"). `prompts.py` must apply templates.
2. **No seed flag.** At temperature 0 output is deterministic; retries must change the prompt (or use `retry_temperature`).
3. **Stats format:** stdout ends with one line `PyTorchObserver {json}` with `prompt_tokens`, `generated_tokens`, `prefill_token_per_sec`, `decode_token_per_sec`, and ms timestamps (`model_load_start/end_ms`, `inference_start_ms`, `first_token_ms`, ...). Load time = load_end − load_start; TTFT = first_token − inference_start.
4. **Echo:** stdout echoes the full prompt, then the answer, then the end token (`<|im_end|>` for Qwen3). The runner wrapper must strip these.
5. **Qwen3 thinking off: use the empty `<think>\n\n</think>\n\n` prefill ONLY, not `/no_think`.** With both, Qwen3-0.6B answered "France" to the smoke prompt; with the prefill only (the official `enable_thinking=False` template) it answered "Paris". Raw outputs of the variants were checked by hand.
6. **export_llm path quirk:** `export.output_name` is resolved against the current directory, not `export.output_dir`, so the scripts pass a full path.

7. **Llama files without a login:** the `meta-llama/*SpinQuant*` and `*QLORA*` checkpoints are gated, but the ExecuTorch team publishes ready-exported, ungated `.pte` files (linked from the v1.6.0 Llama README): HF `executorch-community/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8-ET` and `...-QLORA_INT4_EO8-ET`. Both load and run in our 1.6.0 runner. They live in `models/llama32_1b_{spinquant,qlora}_community/`. `scripts/export_llama_spinquant.sh` stays for anyone with the gated checkpoint.
8. **Harmless tokenizer error:** with a Llama `tokenizer.model`, the runner first tries to parse it as HF JSON, logs `E tokenizers:hf_tokenizer.cpp ... parse error`, then loads it correctly as tiktoken. Ignore it.
9. **Models not shortlisted** (checked in the v1.6.0 source): Qwen3.5 exports as fp32 only (its README says 4-bit is deferred); Gemma 4 needs buck2 and its own runner; Phi-4-mini (3.8B) is too slow for a Pi; SmolLM2 is too weak for reliable JSON.

## Smoke test results (laptop, threads 4, temperature 0) — logged in results/runs.jsonl
Prompt: "What is the capital of France? Answer in one word." Run with `scripts/smoke_test.sh laptop` on 2026-11-12, with nothing else running.

| Model | Quant | .pte MB | Answer | Load s | TTFT s | decode tok/s | Peak RSS MB | Wall s |
|---|---|---|---|---|---|---|---|---|
| qwen3_0_6b | 8da4w | 446.9 | Paris | 1.57 | 0.54 | 42.55 | 1092.0 | 2.63 |
| qwen3_1_7b | 8da4w | 1148.4 | Paris. | 18.64* | 1.36 | 16.39 | 1940.9 | 21.93 |
| llama32_1b_spinquant | SpinQuant INT4 EO8 | 1083.3 | Paris. | 6.19* | 0.41 | 20.69 | 1630.2 | 7.81 |
| llama32_1b_qlora | QLoRA INT4 EO8 | 1126.7 | Paris. | 5.90* | 0.63 | 17.14 | 1806.2 | 7.61 |

\* First run after the file was written or downloaded: load time includes reading the file from disk for the first time, so expect lower load times on repeat runs. These are one-shot smoke numbers on an x86 laptop, not benchmarks and not Pi numbers.

Raw outputs: `results/phase1/smoke_<model>_laptop.stdout` (Phase 2 fixture source).
