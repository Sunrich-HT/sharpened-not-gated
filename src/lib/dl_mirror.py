#!/usr/bin/env python
"""Robust HF downloader via hf-mirror.com: list files through the mirror API, then
wget -c each (resumable). The hf CLI + mirror combination fails silently; this doesn't.
Usage: python dl_mirror.py <models|datasets> <repo_id> <dest_dir>"""
import json, os, subprocess, sys, urllib.request

kind, repo, dest = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(dest, exist_ok=True)
api = f"https://hf-mirror.com/api/{kind}/{repo}"
with urllib.request.urlopen(api, timeout=60) as r:
    meta = json.load(r)
files = [s["rfilename"] for s in meta.get("siblings", []) if not s["rfilename"].startswith(".")]
base = (f"https://hf-mirror.com/{repo}/resolve/main"
        if kind == "models" else f"https://hf-mirror.com/datasets/{repo}/resolve/main")
print(f"[{repo}] {len(files)} files -> {dest}", flush=True)
fail = 0
for f in files:
    out = os.path.join(dest, f)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    ok = False
    for attempt in range(6):
        if subprocess.run(["wget", "-c", "-q", "-T", "90", f"{base}/{f}", "-O", out]).returncode == 0:
            ok = True; break
    sz = os.path.getsize(out) if os.path.exists(out) else 0
    print(f"[{repo}] {'ok ' if ok else 'FAIL'} {f} ({sz} B)", flush=True)
    fail += 0 if ok else 1
print(f"[{repo}] done, failures={fail}", flush=True)
sys.exit(1 if fail else 0)
