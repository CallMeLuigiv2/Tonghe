#!/usr/bin/env python3
"""E17 determinism probe: is llama-server's greedy output the same within one start, across
starts, and across settings, and how close is the choice where it is not?

    python tools/e17_det.py --exe ... --model ... --label NAME --out results/E17/det.jsonl --logs DIR -- [server args]

One server start; the tuner's prompt, 64 tokens at temperature 0, three times in a row
(cache_prompt false), each with n_probs 2: the two most likely tokens and their
log-probabilities at every position. Writes one JSON line.
"""
import argparse
import json
import os
import socket
import subprocess
import time

from e17_bench import NEW_GROUP, STOP_SIGNAL, STORY, http, warm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = a.server_args[1:] if a.server_args[:1] == ["--"] else a.server_args
    os.makedirs(a.logs, exist_ok=True)
    log_path = os.path.join(a.logs, f"det-{a.label}-{time.strftime('%Y%m%d-%H%M%S')}.log")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rec = {"test": "e17_det", "label": a.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "server_args": extra, "warm_read_s": warm(a.model)}
    with open(log_path, "w") as log:
        proc = subprocess.Popen([a.exe, "-m", a.model, "--host", "127.0.0.1", "--port", str(port), "-lv", "4"] + extra,
                                stdout=log, stderr=subprocess.STDOUT, creationflags=NEW_GROUP)
    reps = []
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({proc.returncode}) during load")
            try:
                if http(port, "/health", timeout=5).get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.25)
        for _ in range(a.repeats):
            r = http(port, "/completion", {"prompt": STORY, "n_predict": 64, "ignore_eos": True, "temperature": 0,
                                           "cache_prompt": False, "n_probs": 2, "return_tokens": True})
            probs = []
            for p in r.get("completion_probabilities", []):
                top = p.get("top_logprobs") or p.get("top_probs") or []
                probs.append([[t.get("id"), round(t.get("logprob", t.get("prob", 0.0)), 5)] for t in top[:2]])
            reps.append({"tokens": r.get("tokens"), "top2": probs})
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            if proc.poll() is None:
                proc.send_signal(STOP_SIGNAL)
                proc.wait(timeout=120)
        except (subprocess.TimeoutExpired, OSError):
            pass
        finally:
            proc.kill()
            proc.wait()
    rec["repeats"] = reps
    rec["log_file"] = os.path.basename(log_path)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    same = len({json.dumps(x["tokens"]) for x in reps}) == 1 if reps else None
    p1 = reps[0]["top2"][1] if reps and len(reps[0]["top2"]) > 1 else None
    print(f"{a.label}: repeats identical {same}; position 1 top-2 {p1}" + (f", ERROR {rec['error']}" if "error" in rec else ""))


if __name__ == "__main__":
    main()
