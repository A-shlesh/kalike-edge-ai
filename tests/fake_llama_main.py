"""Stand-in for the llama_main binary in tests. Behaves like the real one, driven by FAKE_MODE:

ok    echo the prompt, print FAKE_ANSWER (default 'Paris.') + end token, then the real stats line
sleep sleep 30 s (for timeout tests)
fail  print an error to stderr and exit 1
"""
import os
import sys
import time
from pathlib import Path

STATS = (Path(__file__).parent / "fixtures" / "llama_main_output.txt").read_text().splitlines()[-1]

args = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "sleep":
    time.sleep(30)
elif mode == "fail":
    print("E main.cpp] Failed to load model", file=sys.stderr)
    sys.exit(1)
else:
    blob = bytearray(20 * 2**20)  # hold ~20 MB so the RSS poller has something to see
    time.sleep(0.3)
    sys.stdout.write(args.get("--prompt", "") + os.environ.get("FAKE_ANSWER", "Paris.") + "<|eot_id|>\n\n")
    sys.stdout.write(STATS + "\n")
    print("I tokenizers:regex.cpp:40] Registering override fallback regex", file=sys.stderr)
    del blob
