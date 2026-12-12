#!/usr/bin/env python3
"""E17 tables from results/E17/*.jsonl (and, with --logs, MTP statistics from the server logs).

    python tools/e17_tables.py [--logs DIR]

--logs reads the llama-server logs named in runs.jsonl (kept outside the repository)
and writes the MTP draft statistics to results/E17/mtp.jsonl; without it, that file is read.
"""
import argparse
import json
import os
import re
import statistics

R = "results/E17"


def load(name):
    p = os.path.join(R, name)
    return [json.loads(l) for l in open(p)] if os.path.isfile(p) else []


def mtp_from_log(text):
    acc = re.findall(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", text)
    pos = re.findall(r"#acc rate/pos = \(([^)]*)\)", text)
    return {"per_request": [{"rate": float(a), "accepted": int(b), "generated": int(c), "mean_len": float(d)} for a, b, c, d in acc],
            "rate_per_position_cumulative": [float(x) for x in pos[-1].split(",")] if pos else None}


def first_diff(a, b):
    if a is None or b is None:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1  # -1: identical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs")
    a = ap.parse_args()
    runs = load("runs.jsonl")
    if a.logs:
        with open(os.path.join(R, "mtp.jsonl"), "w") as f:
            for r in runs:
                if "--spec-type" in r["server_args"]:
                    text = open(os.path.join(a.logs, r["log_file"]), errors="replace").read()
                    f.write(json.dumps({"label": r["label"], **mtp_from_log(text)}) + "\n")
        from e17_bench import from_log  # the same parser as the runs
        with open(os.path.join(R, "det-logs.jsonl"), "w") as f:
            for r in load("det.jsonl"):
                text = open(os.path.join(a.logs, r["log_file"]), errors="replace").read()
                f.write(json.dumps({"label": r["label"], "fit_choice": from_log(text)["fit_choice"],
                                    **(mtp_from_log(text) if "--spec-type" in r["server_args"] else {})}) + "\n")
    mtp = {m["label"]: m for m in load("mtp.jsonl")}

    print("E17 runs (one row per server start; t/s from the server's own timings)\n")
    hdr = ["label", "ready s", "greedy", "decode1", "decode2", "long pp", "long gen", "hit %", "pinned", "low avail", "low commit", "gpu free", "err"]
    print(" | ".join(hdr))
    bad = []
    for r in runs:
        q = r.get("requests", {})
        c = r.get("cache_small_batches") or {}
        hit = 100 * c["hits"] / (c["hits"] + c["misses"]) if c.get("hits") is not None else None
        for name, want in (("greedy", 256), ("decode1", 512), ("decode2", 512), ("long", 64)):
            if name in q and q[name]["gen_n"] != want:
                bad.append(f"{r['label']} {name}: {q[name]['gen_n']} tokens, not {want}")
        g = r.get("gpu_at_exit_mib") or {}
        row = [r["label"], r.get("ready_s"), q.get("greedy", {}).get("gen_tps"), q.get("decode1", {}).get("gen_tps"),
               q.get("decode2", {}).get("gen_tps"), q.get("long", {}).get("prompt_tps"), q.get("long", {}).get("gen_tps"),
               None if hit is None else round(hit, 1), r.get("pinned_mib"), r.get("low_avail_mib"), r.get("low_commit_room_mib"),
               g.get("free"), "yes" if "error" in r else ""]
        print(" | ".join("-" if x is None else str(x) for x in row))
    print()
    for b in bad:
        print("SHORT:", b)
    errs = [f"{r['label']}: {r['error']}" for r in runs if "error" in r]
    for e in errs:
        print("ERROR:", e)

    print("\nPer setting (the two starts; median of the two = their mean):")
    by = {}
    for r in runs:
        if "error" not in r:
            by.setdefault(r["label"].rsplit("-", 1)[0], []).append(r)
    for k, rs in by.items():
        def vals(req, f):
            return [x["requests"][req][f] for x in rs if req in x["requests"]]
        d2, d1, gr = vals("decode2", "gen_tps"), vals("decode1", "gen_tps"), vals("greedy", "gen_tps")
        pp, lg = vals("long", "prompt_tps"), vals("long", "gen_tps")
        print(f"  {k}: decode2 {d2} (mean {statistics.mean(d2):.1f}); decode1 {d1}; greedy {gr}; long prompt {pp}; long gen {lg}")
        fc = [x.get("fit_choice") for x in rs if x.get("fit_choice")]
        if fc:
            print(f"     fit chose {fc[-1]}")
        print(f"     ready s {[x.get('ready_s') for x in rs]}, warm read s {[x.get('warm_read_s') for x in rs]}, "
              f"pinned {[x.get('pinned_mib') for x in rs]}, unpinned GiB {[x.get('unpinned_experts_gib') for x in rs]}, "
              f"avail at load GiB {[x.get('avail_at_load_gib') for x in rs]}, direct I/O {[x.get('direct_io') for x in rs]}")
        print(f"     faults per decode2 token {[round(x['requests']['decode2']['server_page_faults'] / 512) for x in rs if x['requests'].get('decode2', {}).get('server_page_faults') is not None]}, "
              f"disk MiB in decode2 {[x['requests'].get('decode2', {}).get('disk_read_mib_all') for x in rs]}, "
              f"peak working set MiB {[x.get('peak_working_set_mib') for x in rs]}, gpu at exit {[x.get('gpu_at_exit_mib') for x in rs]}")
        for x in rs:
            if x["label"] in mtp:
                m = mtp[x["label"]]
                print(f"     {x['label']} MTP: per request rate {[p['rate'] for p in m['per_request']]}, mean len {[p['mean_len'] for p in m['per_request']]}, "
                      f"per position (whole run) {m['rate_per_position_cumulative']}")

    print("\nGreedy tokens (256 at temperature 0): first position that differs from each reference (-1 = identical)")
    ok = [r for r in runs if "error" not in r and r["requests"].get("greedy", {}).get("tokens")]
    for ref in [r for r in ok if r["label"] in ("fit-1", "tuned-1")]:
        print(f"  against {ref['label']}: " + ", ".join(f"{r['label']} {first_diff(ref['requests']['greedy']['tokens'], r['requests']['greedy']['tokens'])}" for r in ok))

    for name, title in (("runs-ub.jsonl", "Prompt batch 2048 (-b 2048 -ub 2048), one start each"),
                        ("runs-diag.jsonl", "Diagnosis, back to back: full GPU (ub 2048) against 292 MiB free (ub 512)")):
        extra = load(name)
        if extra:
            print(f"\n{title}:")
            for r in extra:
                q = r.get("requests", {})
                c = r.get("cache_small_batches") or {}
                hit = round(100 * c["hits"] / (c["hits"] + c["misses"]), 1) if c else None
                print(f"  {r['label']}: greedy {q.get('greedy', {}).get('gen_tps')}, decode1 {q.get('decode1', {}).get('gen_tps')}, "
                      f"decode2 {q.get('decode2', {}).get('gen_tps')}, long prompt {q.get('long', {}).get('prompt_tps')}, long gen {q.get('long', {}).get('gen_tps')}, "
                      f"cache {r.get('cache_mib')}, hit {hit}, gpu at exit {r.get('gpu_at_exit_mib')}, fit {r.get('fit_choice')}" + (f", ERROR {r['error']}" if "error" in r else ""))

    det = load("det.jsonl")
    if det:
        print("\nSame output? 64 greedy tokens, repeated within one server start (first position that differs from repeat 1; -1 = identical)")
        for r in det:
            toks = [x["tokens"] for x in r["repeats"]]
            d = [first_diff(toks[0], t) for t in toks[1:]]
            t2 = r["repeats"][0]["top2"]
            p1 = t2[1] if len(t2) > 1 else None
            gap = round(p1[0][1] - p1[1][1], 4) if p1 and len(p1) == 2 else None
            print(f"  {r['label']}: repeats {d}; position 1 token per repeat {[t[1] for t in toks]}; position 1 top-2 {p1} (gap {gap})")
        dl = {x["label"]: x for x in load("det-logs.jsonl")}
        print("  from the same starts' logs (det-logs.jsonl): placement chosen by --fit, and MTP drafts accepted per repeat")
        for r in det:
            x = dl.get(r["label"], {})
            pr = x.get("per_request")
            print(f"    {r['label']}: fit {x.get('fit_choice')}" + (f"; drafts accepted/generated per repeat {[(q['accepted'], q['generated']) for q in pr]}" if pr else ""))
        print("  across starts (repeat 1 of each), first differing position:")
        for x in det:
            print(f"    {x['label']}: " + ", ".join(f"{y['label']} {first_diff(x['repeats'][0]['tokens'], y['repeats'][0]['tokens'])}" for y in det))

    oll = load("ollama.jsonl")
    if oll:
        print("\nOllama (its own placement and stored settings, MTP drafting 4), raw prompts:")
        for r in oll:
            q = r.get("requests", {})
            print(f"  {r['label']}: ready {r.get('ready_s')} s, ps {r.get('ps')}, greedy {q.get('greedy', {}).get('gen_tps')} ({q.get('greedy', {}).get('gen_n')} tok), "
                  f"decode1 {q.get('decode1', {}).get('gen_tps')} ({q.get('decode1', {}).get('gen_n')}), decode2 {q.get('decode2', {}).get('gen_tps')} ({q.get('decode2', {}).get('gen_n')}), "
                  f"long prompt {q.get('long', {}).get('prompt_tps')} ({q.get('long', {}).get('prompt_n')} tok), long gen {q.get('long', {}).get('gen_tps')}, "
                  f"low avail {r.get('low_avail_mib')}, vram {r.get('vram_loaded_mib')}" + (f", ERROR {r['error']}" if "error" in r else ""))


if __name__ == "__main__":
    main()
