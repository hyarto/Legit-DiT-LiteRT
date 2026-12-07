#!/usr/bin/env python
"""Replace (or add) assets of a GitHub release with as little downtime as possible.

For every file: upload it under a temporary name (``<name>.new``) -> delete the old asset -> rename the new one.
If an upload fails the old asset is left untouched.  Pass the files in the order they should go live and put
``manifest.json`` / ``attributes-*.json`` LAST (the web demo reads sha256 / one-hot sizes from them).

    GH_TOKEN=... python scripts/release_replace.py --tag v0.1.0-pre dist/legit-dit-maskrefine-cfg8.tflite ... dist/manifest.json

The token is only read from the environment (``GH_TOKEN``), never from a file or the command line.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

API = "https://api.github.com"


def call(method, url, token, body=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        return json.loads(data) if data else None


def list_assets(repo, rid, token):
    return call("GET", f"{API}/repos/{repo}/releases/{rid}/assets?per_page=100", token)


def upload(repo, rid, path, name, token, retries=3):
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    url = f"https://uploads.github.com/repos/{repo}/releases/{rid}/assets?name={name}"
    for attempt in range(retries):
        # curl streams the file from disk (the weights are 300 MB+); the token goes through stdin, not argv
        p = subprocess.run(
            ["curl", "-sS", "--fail-with-body", "-X", "POST", "-K", "-", "-H", "Accept: application/vnd.github+json",
             "-H", f"Content-Type: {ctype}", "--data-binary", f"@{path}", url],
            input=f'header = "Authorization: Bearer {token}"\n', capture_output=True, text=True)
        if p.returncode == 0:
            return json.loads(p.stdout)
        print(f"  upload attempt {attempt + 1} failed: {p.stderr.strip()[:200]} {p.stdout.strip()[:200]}", flush=True)
        time.sleep(3 * (attempt + 1))
        for a in list_assets(repo, rid, token):  # a half-created asset with that name may exist
            if a["name"] == name:
                call("DELETE", f"{API}/repos/{repo}/releases/assets/{a['id']}", token)
    raise SystemExit(f"upload of {path} failed")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="hyarto/Legit-DiT-LiteRT")
    p.add_argument("--tag", default="v0.1.0-pre")
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args(argv)
    token = os.environ.get("GH_TOKEN")
    if not token:
        sys.exit("set GH_TOKEN")
    rid = call("GET", f"{API}/repos/{a.repo}/releases/tags/{a.tag}", token)["id"]
    for f in a.files:
        assets = {x["name"]: x for x in list_assets(a.repo, rid, token)}
        tmp = f.name + ".new"
        if tmp in assets:  # leftover of an interrupted run
            call("DELETE", f"{API}/repos/{a.repo}/releases/assets/{assets[tmp]['id']}", token)
        t0 = time.time()
        print(f"[{f.name}] uploading {f.stat().st_size / 1e6:.1f} MB ...", flush=True)
        new = upload(a.repo, rid, f, tmp, token)
        if f.name in assets:
            call("DELETE", f"{API}/repos/{a.repo}/releases/assets/{assets[f.name]['id']}", token)
        done = call("PATCH", f"{API}/repos/{a.repo}/releases/assets/{new['id']}", token, {"name": f.name})
        ok = done["size"] == f.stat().st_size and done["state"] == "uploaded"
        print(f"[{f.name}] {'ok' if ok else 'SIZE MISMATCH'}  id={done['id']} size={done['size']}  {time.time() - t0:.0f}s", flush=True)
        if not ok:
            raise SystemExit(f"{f.name}: uploaded asset does not match the local file")


if __name__ == "__main__":
    main()
