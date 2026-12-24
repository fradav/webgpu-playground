#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub", "hf_xet"]
# ///
"""Publish an exported ONNX model directory to a Hugging Face repo.

Only files whose sha256 differs from the repo's current `main` are uploaded
(the unchanged tokenizer/config/embed files are skipped). The new weights land
on `main`, then a branch revision is created from it so browsers that cached
the previous `resolve/main/...` URLs (the Cache API keys by URL) download the
new weights through `resolve/<revision>/...`.

The token is read from `HF_TOKEN`; never pass it on the command line.

Usage:
  HF_TOKEN=... uv run tools/ai-eval/publish_hf.py \
      --dir .models/ai-eval/Qwen3.5-0.8B-LoRA-ONNX \
      --repo fradav/Qwen3.5-0.8B-LoRA-ONNX --revision v2
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

SKIP = {"README.md", ".gitattributes"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="exported model directory")
    ap.add_argument("--repo", required=True, help="Hugging Face repo id")
    ap.add_argument("--revision", default="", help="branch to create from main after uploading")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=args.token or None)
    root = Path(args.dir).expanduser()
    info = api.repo_info(args.repo, files_metadata=True)
    remote = {}
    for s in info.siblings:
        if s.lfs is not None:
            remote[s.rfilename] = s.lfs.sha256
        else:
            remote[s.rfilename] = s.blob_id

    files = sorted(p for p in root.rglob("*") if p.is_file())
    todo = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in SKIP:
            print(f"skip    {rel}")
            continue
        local = sha256(p)
        if remote.get(rel) == local:
            print(f"same    {rel} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            todo.append((p, rel))

    total = sum(p.stat().st_size for p, _ in todo)
    print(f"{len(todo)} file(s) to upload, {total / 1e6:.1f} MB", flush=True)
    for p, rel in todo:
        t0 = time.time()
        print(f"upload  {rel} ({p.stat().st_size / 1e6:.1f} MB) ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=rel,
            repo_id=args.repo,
            revision="main",
            commit_message=f"Update {rel}",
        )
        dt = max(time.time() - t0, 1e-6)
        print(f"        done in {dt:.0f}s ({p.stat().st_size / 1e6 / dt:.2f} MB/s)", flush=True)

    if args.revision:
        api.create_branch(args.repo, branch=args.revision, revision="main", exist_ok=True)
        print(f"branch  {args.revision} -> main", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
