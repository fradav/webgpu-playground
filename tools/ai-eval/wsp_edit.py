#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.20", "numpy", "huggingface-hub"]
# ///
"""Apply the published Weight-Space Programming edit to the MLX Qwen3.5-0.8B.

"Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab, 2026)
edited Qwen3.5-0.8B with no gradients: it traced the thinking loops to one
direction written by the MLPs of layers 15 and 19 and subtracted/flipped it in
64 output columns of `down_proj` in each layer (131,072 weights, 0.016% of the
model). The bit-exact diff is published at
https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math/runs/p50c/edit

The edit is rank-1: delta[:, j] = -alpha * (u . w_j) * u on the selected columns
(alpha = 6 for the published checkpoint). `--scale` multiplies the delta
(scale 1 = published alpha 6, scale 1/6 = alpha 1, ...) and `--topk` keeps only
the strongest columns, so weaker edits can be tested on another task without
the full loop-removal strength.

Usage:
  uv run tools/ai-eval/wsp_edit.py --out ~/.cache/ai-eval/Qwen3.5-0.8B-WSP
  uv run tools/ai-eval/wsp_edit.py --scale 0.333 --out ~/.cache/ai-eval/Qwen3.5-0.8B-WSP-a2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

EDIT_BASE = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/runs/p50c/edit/"
CACHE = Path(__file__).resolve().parent / ".cache" / "wsp-edit"


def fetch(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / name
    if not dst.exists():
        print(f"fetching {name} ...")
        urllib.request.urlretrieve(EDIT_BASE + name, dst)
    return dst


def sha256_bits(t: mx.array) -> str:
    raw = bytes(memoryview(t.view(mx.uint8)))
    return hashlib.sha256(raw).hexdigest()


def edited_tensor(base: mx.array, idx: np.ndarray, val: np.ndarray) -> mx.array:
    u16 = np.array(base.view(mx.uint16), copy=True).reshape(-1)
    u16[idx] = val
    return mx.array(u16, dtype=mx.uint16).reshape(base.shape).view(mx.bfloat16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="mlx-community/Qwen3.5-0.8B-MLX-bf16")
    ap.add_argument("--out", default=str(Path.home() / ".cache" / "ai-eval" / "Qwen3.5-0.8B-WSP"))
    ap.add_argument("--scale", type=float, default=1.0, help="delta multiplier (1 = published alpha 6)")
    ap.add_argument("--topk", type=int, default=64, help="columns kept per layer (64 = all edited columns)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    base_dir = Path(args.base)
    if not base_dir.is_dir():
        base_dir = Path(snapshot_download(args.base))

    manifest = json.loads(fetch("manifest.json").read_text())
    edit = np.load(fetch("edit.npz"))
    weights = mx.load(str(base_dir / "model.safetensors"))
    exact = args.scale == 1.0 and args.topk >= 64

    for i, meta in enumerate(manifest["tensors"]):
        # HF multimodal key -> mlx_lm key (see mlx_lm.models.qwen3_5.Model.sanitize)
        name = meta["name"]
        key = name.replace("model.language_model.", "language_model.model.")
        base = weights[key]
        if list(base.shape) != meta["shape"]:
            raise SystemExit(f"{key}: shape {base.shape} != manifest {meta['shape']}")
        base_sha = sha256_bits(base)
        if base_sha != meta["base_sha256"]:
            raise SystemExit(f"{key}: base sha256 {base_sha} != manifest {meta['base_sha256']}")

        idx = edit[f"t{i}_idx"]
        val = edit[f"t{i}_val"]
        published = edited_tensor(base, idx, val)
        if sha256_bits(published) != meta["edited_sha256"]:
            raise SystemExit(f"{key}: published edit does not reproduce manifest edited_sha256")

        if exact:
            weights[key] = published
            print(f"{key}: published edit (bit-exact), sha256 {meta['edited_sha256'][:16]}… ok")
            continue

        base_f = np.array(base.astype(mx.float32))
        delta = np.array(published.astype(mx.float32)) - base_f
        cols = np.unique(idx % base.shape[1])
        norms = np.linalg.norm(delta[:, cols], axis=0)
        keep = cols[np.argsort(norms)[::-1][: min(args.topk, len(cols))]]
        mask = np.zeros(base.shape[1], dtype=bool)
        mask[keep] = True
        new_f = base_f + args.scale * delta * mask[None, :]
        new_t = mx.array(new_f.astype(np.float32)).astype(mx.bfloat16)
        weights[key] = new_t
        print(
            f"{key}: scale {args.scale:g} (alpha {6 * args.scale:g}) on {len(keep)} columns, "
            f"max |dw| {np.abs(new_f - base_f).max():.4f}"
        )

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for f in base_dir.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copyfile(f.resolve(), out / f.name)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
