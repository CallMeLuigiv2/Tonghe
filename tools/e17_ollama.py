#!/usr/bin/env python3
"""E17 reference: the same four requests as e17_bench.py, sent to Ollama (the owner's current setup).

    python tools/e17_ollama.py --model NAME --label NAME --out results/E17/ollama.jsonl --code FILE

Ollama loads the model with its own placement and its own stored settings for
this model (they include MTP drafting, draft_num_predict 4). Requests are raw
(no chat template), so the prompts are the same tokens as in e17_bench.py.
Ollama has no ignore_eos: a request may end early; gen_n says how many tokens
came. The model is unloaded at the end (keep_alive 0). One load per call.
"""
import argparse
import json
import subprocess
import threading
import time
import urllib.request

import psutil

from e17_bench import STORY, code_prompt, vram_used_mib

URL = "http://127.0.0.1:11434"


def post(endpoint, body, timeout=1800):
    req = urllib.request.Request(URL + endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--num-ctx", type=int, default=16384)
    a = ap.parse_args()
    code = code_prompt(a.code)
    low = [psutil.virtual_memory().available >> 20]
    done = threading.Event()

    def watch():
        while not done.is_set():
            low[0] = min(low[0], psutil.virtual_memory().available >> 20)
            done.wait(0.25)

    threading.Thread(target=watch, daemon=True).start()
    rec = {"test": "e17_ollama", "label": a.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "avail_before_mib": low[0], "vram_before_mib": vram_used_mib(), "num_ctx": a.num_ctx}
    reqs = {}
    try:
        t0 = time.perf_counter()
        r = post("/api/generate", {"model": a.model, "prompt": "", "keep_alive": "10m", "options": {"num_ctx": a.num_ctx}})
        rec["ready_s"] = round(time.perf_counter() - t0, 2)
        rec["load_duration_s"] = round(r.get("load_duration", 0) / 1e9, 2)
        rec["vram_loaded_mib"] = vram_used_mib()
        rec["ps"] = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[-1:]
        base = {"num_ctx": a.num_ctx, "top_k": 20, "min_p": 0.05}  # llama-server's sampler took these from the GGUF
        plan = [
            ("greedy", STORY, dict(base, num_predict=256, temperature=0)),
            ("decode1", STORY, dict(base, num_predict=512, temperature=0.8, top_p=0.95, seed=1)),
            ("decode2", STORY, dict(base, num_predict=512, temperature=0.8, top_p=0.95, seed=2)),
            ("long", code, dict(base, num_predict=64, temperature=0)),
        ]
        for name, prompt, opts in plan:
            r = post("/api/generate", {"model": a.model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "10m", "options": opts})
            pn, pd, gn, gd = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0), r.get("eval_count", 0), r.get("eval_duration", 0)
            reqs[name] = {"prompt_n": pn, "prompt_ms": round(pd / 1e6, 2), "prompt_tps": round(pn / (pd / 1e9), 2) if pd else None,
                          "gen_n": gn, "gen_ms": round(gd / 1e6, 2), "gen_tps": round(gn / (gd / 1e9), 3) if gd else None,
                          "done_reason": r.get("done_reason")}
            if name == "greedy":
                reqs[name]["text_head"] = r.get("response", "")[:200]
        rec["vram_end_mib"] = vram_used_mib()
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            post("/api/generate", {"model": a.model, "keep_alive": 0}, timeout=120)
        except Exception as e:
            rec["unload_error"] = f"{type(e).__name__}: {e}"
        done.set()
    rec["requests"] = reqs
    rec["low_avail_mib"] = low[0]
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{a.label}: ready {rec.get('ready_s')} s, decode2 {reqs.get('decode2', {}).get('gen_tps')} t/s, long prompt "
          f"{reqs.get('long', {}).get('prompt_tps')} t/s" + (f", ERROR {rec['error']}" if "error" in rec else ""))


if __name__ == "__main__":
    main()
