"""Parse one llama_main smoke run (stdout + /usr/bin/time -v stderr) and append it to results/runs.jsonl."""
import datetime
import json
import os
import platform
import re
import sys

out_p, err_p, name, quant, pte, host, threads = sys.argv[1:8]
out, err = open(out_p).read(), open(err_p).read()
st = json.loads(re.search(r"PyTorchObserver (\{.*\})", out).group(1))
rss_kb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", err).group(1))
mm, ss = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", err).group(1).split(":")[-2:]
answer = re.split(r"</think>\s*|<\|end_header_id\|>\s*", out)[-1]
answer = re.split(r"<\|im_end\|>|<\|eot_id\|>|PyTorchObserver", answer)[0].strip()
rec = {
    "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "host": host,
    "host_detail": f"{platform.machine()} {platform.node()}",
    "phase": "1-smoke",
    "model": name,
    "quantisation": quant,
    "threads": int(threads),
    "temperature": 0,
    "pte_mb": round(os.path.getsize(pte) / 2**20, 1),
    "answer": answer,
    "model_load_s": (st["model_load_end_ms"] - st["model_load_start_ms"]) / 1000,
    "ttft_s": (st["first_token_ms"] - st["inference_start_ms"]) / 1000,
    "prefill_tok_s": round(st["prefill_token_per_sec"], 2),
    "decode_tok_s": round(st["decode_token_per_sec"], 2),
    "prompt_tokens": st["prompt_tokens"],
    "generated_tokens": st["generated_tokens"],
    "wall_s": int(mm) * 60 + float(ss),
    "peak_rss_mb": round(rss_kb / 1024, 1),
}
with open("results/runs.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(
    f"{name:22} {quant:19} {rec['pte_mb']:7} MB  answer={answer!r:9} load={rec['model_load_s']:.2f}s "
    f"ttft={rec['ttft_s']:.2f}s decode={rec['decode_tok_s']} tok/s rss={rec['peak_rss_mb']} MB wall={rec['wall_s']}s"
)
