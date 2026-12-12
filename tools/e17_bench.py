#!/usr/bin/env python3
"""E17: time llama.cpp's llama-server on this PC, one server start per call.

    python tools/e17_bench.py --exe PATH/llama-server.exe --model PATH/model.gguf \
        --label NAME --out results/E17/runs.jsonl --logs DIR -- [server args]

One server start, four requests, in this order:
  greedy   256 tokens at temperature 0 from the tuner's prompt, token ids kept
           (the same-output check across settings)
  decode1  512 tokens, temperature 0.8, top_p 0.95, seed 1, ignore_eos
  decode2  the same with seed 2 (the tuner's own measurement: llama.cpp
           scripts/moe-cache-tune.py, PROMPT and these settings)
  long     a code prompt of about 4,000 tokens, then 64 tokens at temperature 0
           (prompt speed, and decoding after a long prompt)
No request reuses another's prompt cache (cache_prompt false). The greedy
request is the first after load and runs cold (lazy page-ins); decode2 is the
headline number, as the tuner's warmer second generation.

Before the server starts, the model file is read once (as the tuner's warm()),
so every start begins with the same page-cache state as far as RAM allows.

Writes one JSON line to --out. The server log goes to --logs (keep it out of
the repository: it holds local paths); the line keeps what is taken from it.
Stops the server if available RAM falls under --min-free-mib.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import ctypes
import psutil

# llama.cpp scripts/moe-cache-tune.py, PROMPT (MIT, ggml authors)
STORY = ("The lighthouse keeper had kept a logbook for thirty-one years, and in all that time he had never once written down a lie. "
         "So when the ship appeared on the horizon on the first calm morning of October, with no flag, no lights and no one on deck, "
         "he sat at his small wooden table for a long while before he picked up the pen. Below him the sea was flat and grey, and the "
         "gulls had gone quiet. He wrote the date, the hour and the direction of the wind, and then he stopped, because the next line "
         "would have to say what he had seen, and he was no longer sure that he had seen it at all. This is what he finally wrote:")
CODE_CHARS = 14000
STOP_SIGNAL = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT
NEW_GROUP = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0


def code_prompt(path):
    text = open(path, encoding="utf-8").read()[:CODE_CHARS]
    return "Explain, section by section, what this C++ program measures and how:\n\n```cpp\n" + text + "\n```\n"


def http(port, endpoint, body=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_room_mib():
    """the commit limit minus the commit charge (Windows); None elsewhere"""
    if sys.platform != "win32":
        return None
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile >> 20


def warm(path):
    """read the file once, as moe-cache-tune.py does before each run"""
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        while f.read(64 << 20):
            pass
    return round(time.perf_counter() - t0, 1)


def disk_read_mib():
    return psutil.disk_io_counters().read_bytes >> 20


def vram_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    return int(out.split()[0])


class Watch(threading.Thread):
    """every 0.25 s: available RAM, commit room, the server's working set and committed private bytes;
    kills the server when available RAM runs out"""

    def __init__(self, proc, min_free_mib):
        super().__init__(daemon=True)
        self.p, self.proc, self.min_free = psutil.Process(proc.pid), proc, min_free_mib
        self.low_avail_mib, self.killed, self.stop = 1 << 30, False, threading.Event()
        self.peak_private_mib = self.peak_wset_mib = 0
        self.low_commit_room_mib = 1 << 30

    def run(self):
        while not self.stop.is_set():
            avail = psutil.virtual_memory().available >> 20
            self.low_avail_mib = min(self.low_avail_mib, avail)
            room = commit_room_mib()
            if room is not None:
                self.low_commit_room_mib = min(self.low_commit_room_mib, room)
            try:
                mi = self.p.memory_info()
                self.peak_private_mib = max(self.peak_private_mib, mi.private >> 20)
                self.peak_wset_mib = max(self.peak_wset_mib, mi.wset >> 20)
            except (psutil.Error, AttributeError):
                pass
            if avail < self.min_free and not self.killed:
                self.killed = True
                self.proc.kill()
            self.stop.wait(0.25)

    def faults(self):
        """soft and hard page faults together (not disk reads)"""
        try:
            return self.p.memory_info().num_page_faults
        except (psutil.Error, AttributeError):
            return None


def from_log(log):
    r = {}
    m = re.search(r"pin: pinned ([0-9.]+) of ([0-9.]+) MiB", log)
    r["pinned_mib"], r["mmapped_mib"] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    # --fit prints one such line per step; the last one is its choice
    m = re.findall(r"- CUDA0(?: \([^)]*\))?:\s+(\d+) layers(?: \(\s*(\d+) overflowing\))?,\s+(\d+) MiB used", log)
    r["fit_choice"] = {"layers": int(m[-1][0]), "overflowing": int(m[-1][1] or 0), "gpu_mib": int(m[-1][2])} if m else None
    m = re.search(r"MoE cache size =\s+([0-9.]+) MiB for ([0-9.]+) MiB of host experts", log)
    r["cache_mib"], r["host_experts_mib"] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    hits = misses = cpu = 0
    up = 0.0
    for m in re.finditer(r"llama_moe_cache: ubatch .. 8: hits = (\d+), misses = (\d+)(?: \((\d+) on the CPU\))?, hit rate = [0-9.]+%, uploaded = ([0-9.]+) MiB", log):
        hits += int(m.group(1)); misses += int(m.group(2)); cpu += int(m.group(3) or 0); up += float(m.group(4))
    r["cache_small_batches"] = {"hits": hits, "misses": misses, "cpu": cpu, "uploaded_mib": up} if hits + misses else None
    m = re.search(r"([0-9.]+) GiB of unpinned mmap'd host experts, ([0-9.]+) GiB of memory available, direct I/O (on|off)", log)
    r["unpinned_experts_gib"], r["avail_at_load_gib"], r["direct_io"] = (float(m.group(1)), float(m.group(2)), m.group(3) == "on") if m else (None, None, None)
    m = re.search(r"llama_moe_cache: large batches: (\d+) experts copied from the cache, ([0-9.]+) MiB", log)
    r["cache_large_batches"] = {"experts": int(m.group(1)), "mib": float(m.group(2))} if m else None
    # the memory table is printed during --fit and once at exit: only a table after the exit line counts
    k = log.find("cleaning up before exit")
    tail = log[k:] if k >= 0 else ""
    r["gpu_at_exit_mib"] = r["host_at_exit_mib"] = None
    rows = re.findall(r"\|\s+- CUDA0 \(RTX 4070\)\s+\|\s+(\d+) =\s+(\d+) \+ \(\s*(\d+) =\s+(\d+) \+\s+(\d+) \+\s+(\d+)\)", tail)
    if rows:
        t, free, self_, model, ctx, comp = map(int, rows[-1])
        r["gpu_at_exit_mib"] = {"free": free, "self": self_, "model": model, "context": ctx, "compute": comp}
    m = re.findall(r"\|\s+- Host\s+\|\s+(\d+) =\s+(\d+) \+\s+(\d+) \+\s+(\d+)", tail)
    if m:
        r["host_at_exit_mib"] = dict(zip(("self", "model", "context", "compute"), map(int, m[-1])))
    m = re.search(r"n_threads = (\d+) \(n_threads_batch = (\d+)\)", log)
    r["threads"] = [int(m.group(1)), int(m.group(2))] if m else None
    r["log_errors"] = sorted(set(re.findall(r"^\S+ E (.{0,120})", log, re.M)))[:10]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--code", required=True, help="the C++ file whose first 14,000 characters make the long prompt")
    ap.add_argument("--min-free-mib", type=int, default=1000)
    ap.add_argument("--no-warm", action="store_true", help="skip reading the model file before the start")
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = a.server_args[1:] if a.server_args[:1] == ["--"] else a.server_args
    os.makedirs(a.logs, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = os.path.join(a.logs, f"{a.label}-{stamp}.log")
    code = code_prompt(a.code)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [a.exe, "-m", a.model, "--host", "127.0.0.1", "--port", str(port), "-lv", "4"] + extra
    rec = {"test": "e17_run", "label": a.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "server_args": extra}
    if not a.no_warm:
        rec["warm_read_s"] = warm(a.model)
    rec.update({"avail_before_mib": psutil.virtual_memory().available >> 20, "commit_room_before_mib": commit_room_mib(),
           "vram_before_mib": vram_used_mib(), "code_prompt_sha256": hashlib.sha256(code.encode()).hexdigest()[:16]})
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, creationflags=NEW_GROUP)
    watch = Watch(proc, a.min_free_mib)
    watch.start()
    reqs = {}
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
        rec["ready_s"] = round(time.perf_counter() - t0, 2)
        rec["n_ctx"] = http(port, "/props")["default_generation_settings"]["n_ctx"]
        rec["vram_loaded_mib"] = vram_used_mib()
        plan = [
            ("greedy", {"prompt": STORY, "n_predict": 256, "ignore_eos": True, "temperature": 0, "return_tokens": True}),
            ("decode1", {"prompt": STORY, "n_predict": 512, "ignore_eos": True, "temperature": 0.8, "top_p": 0.95, "seed": 1}),
            ("decode2", {"prompt": STORY, "n_predict": 512, "ignore_eos": True, "temperature": 0.8, "top_p": 0.95, "seed": 2}),
            ("long", {"prompt": code, "n_predict": 64, "ignore_eos": True, "temperature": 0}),
        ]
        for name, body in plan:
            body["cache_prompt"] = False
            f0, d0 = watch.faults(), disk_read_mib()
            r = http(port, "/completion", body)
            f1, d1 = watch.faults(), disk_read_mib()
            t = r["timings"]
            reqs[name] = {"prompt_n": t["prompt_n"], "prompt_ms": round(t["prompt_ms"], 2), "prompt_tps": round(t["prompt_per_second"], 2),
                          "gen_n": t["predicted_n"], "gen_ms": round(t["predicted_ms"], 2), "gen_tps": round(t["predicted_per_second"], 3),
                          "server_page_faults": None if f0 is None or f1 is None else f1 - f0,
                          "disk_read_mib_all": d1 - d0}
            if name == "greedy":
                reqs[name]["tokens"] = r.get("tokens")
        rec["vram_end_mib"] = vram_used_mib()
    except Exception as e:  # recorded, not hidden: the line says what failed
        rec["error"] = f"{type(e).__name__}: {e}"
        if watch.killed:
            rec["error"] = f"RAM guard: available RAM fell under {a.min_free_mib} MiB, server killed ({rec['error']})"
    finally:
        clean = False
        try:
            if proc.poll() is None:
                proc.send_signal(STOP_SIGNAL)
                proc.wait(timeout=120)
                clean = True
        except (subprocess.TimeoutExpired, OSError):
            pass
        finally:
            proc.kill()
            proc.wait()
        rec["stopped_cleanly"] = clean
        rec["exit_code"] = proc.returncode
        watch.stop.set()
        watch.join()
    rec["requests"] = reqs
    rec["low_avail_mib"] = watch.low_avail_mib
    rec["low_commit_room_mib"] = watch.low_commit_room_mib
    rec["peak_committed_private_mib"] = watch.peak_private_mib
    rec["peak_working_set_mib"] = watch.peak_wset_mib
    rec["killed_for_ram"] = watch.killed
    rec.update(from_log(open(log_path, errors="replace").read()))
    rec["log_file"] = os.path.basename(log_path)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    g = reqs.get("decode2", {}).get("gen_tps")
    print(f"{a.label}: ready {rec.get('ready_s')} s, decode2 {g} t/s, long prompt {reqs.get('long', {}).get('prompt_tps')} t/s"
          + (f", ERROR {rec['error']}" if "error" in rec else ""))
    sys.exit(1 if "error" in rec else 0)


if __name__ == "__main__":
    main()
