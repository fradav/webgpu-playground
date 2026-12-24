#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["onnx", "numpy", "safetensors"]
# ///
"""Write a merged MLX Qwen3.5-0.8B model into the q4f16 ONNX model used by the browser.

The published `onnx-community/Qwen3.5-0.8B-ONNX` checkpoint stores every linear
layer as a `MatMulNBits` node (4-bit, block size 32, asymmetric):

  model_layers_<i>_<path>_MatMul_weight_quant   uint8 [N, K/32, 16]  (2 nibbles/byte, low first)
  model_layers_<i>_<path>_MatMul_weight_scales  float16 [N, K/32]
  model_layers_<i>_<path>_MatMul_weight_zp      uint8 [N, K/64]      (2 nibbles/byte, low first)

We re-quantize the merged weights with the same scheme (verified to reproduce
the published tensors bit-for-bit on most blocks) and rewrite the initializers,
then save the model with its external data file.

Usage:
  uv run tools/ai-eval/export_onnx.py --merged ~/.cache/ai-eval/Qwen3.5-0.8B-LoRA \
      --out ~/.cache/ai-eval/Qwen3.5-0.8B-LoRA-ONNX
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]

# ONNX MatMulNBits suffix -> MLX (language_model.model.layers.N.) path
SUFFIX_MAP = {
    "attn_k_proj_MatMul": "self_attn.k_proj",
    "attn_o_proj_MatMul": "self_attn.o_proj",
    "attn_q_proj_MatMul": "self_attn.q_proj",
    "attn_v_proj_MatMul": "self_attn.v_proj",
    "gdn_in_proj_a_MatMul": "linear_attn.in_proj_a",
    "gdn_in_proj_b_MatMul": "linear_attn.in_proj_b",
    "gdn_in_proj_qkv_MatMul": "linear_attn.in_proj_qkv",
    "gdn_in_proj_z_MatMul": "linear_attn.in_proj_z",
    "gdn_out_proj_MatMul": "linear_attn.out_proj",
    "mlp_down_proj_MatMul": "mlp.down_proj",
    "mlp_gate_proj_MatMul": "mlp.gate_proj",
    "mlp_up_proj_MatMul": "mlp.up_proj",
}

GROUP_SIZE = 32


def quantize(w: np.ndarray):
    n, k = w.shape
    nb = k // GROUP_SIZE
    blocks = w.reshape(n, nb, GROUP_SIZE).astype(np.float32)
    mn = blocks.min(-1)
    mx = blocks.max(-1)
    scale = (mx - mn) / 15.0
    scale = np.where(scale == 0, 1e-8, scale)
    zp = np.round(-mn / scale).clip(0, 15)
    q = np.round(blocks / scale[:, :, None] + zp[:, :, None]).clip(0, 15).astype(np.uint8)
    q = q.reshape(n, nb, GROUP_SIZE)
    lo = q[:, :, 0::2]
    hi = q[:, :, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)
    zpb = zp.astype(np.uint8).reshape(n, nb // 2, 2)
    zpacked = (zpb[:, :, 0] | (zpb[:, :, 1] << 4)).astype(np.uint8)
    return packed, scale.astype(np.float16), zpacked


def mlx_key_for(base: str) -> str | None:
    # model_layers_<i>_<suffix>; `lm_head_MatMul` has no layer prefix and is
    # tied to embed_tokens (never touched by the LoRA adapter).
    if not base.startswith("model_layers_"):
        return None
    rest = base[len("model_layers_") :]
    i_str, _, suffix = rest.partition("_")
    layer = int(i_str)
    tail = SUFFIX_MAP.get(suffix)
    if tail is None:
        return None
    return f"language_model.model.layers.{layer}.{tail}.weight"


def replace_initializer(model: onnx.ModelProto, name: str, arr: np.ndarray) -> None:
    new_t = numpy_helper.from_array(arr, name=name)
    for idx, t in enumerate(model.graph.initializer):
        if t.name == name:
            model.graph.initializer[idx].CopyFrom(new_t)
            return
    raise KeyError(name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", default=str(Path.home() / ".cache" / "ai-eval" / "Qwen3.5-0.8B-LoRA"))
    ap.add_argument("--base-onnx", default=str(ROOT / ".models" / "onnx-community" / "Qwen3.5-0.8B-ONNX"))
    ap.add_argument("--out", default=str(Path.home() / ".cache" / "ai-eval" / "Qwen3.5-0.8B-LoRA-ONNX"))
    ap.add_argument("--file", default="onnx/decoder_model_merged_q4f16.onnx")
    args = ap.parse_args()

    merged = Path(args.merged).expanduser()
    base = Path(args.base_onnx)
    out = Path(args.out).expanduser()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(base, out)

    onnx_path = out / args.file
    model = onnx.load(str(onnx_path))  # loads external data into raw_data
    # Drop the external-data markers so save_model re-externalizes cleanly.
    for t in model.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            t.data_location = onnx.TensorProto.DEFAULT
            del t.external_data[:]

    inits = {t.name: t for t in model.graph.initializer}
    bases = sorted(
        {
            n.input[1][: -len("_weight_quant")]
            for n in model.graph.node
            if n.op_type == "MatMulNBits" and n.input[1].endswith("_weight_quant")
        }
    )

    sf = safe_open(str(merged / "model.safetensors"), framework="numpy")
    keys = set(sf.keys())
    updated = 0
    skipped = 0
    for base_name in bases:
        key = mlx_key_for(base_name)
        if key is None:
            # lm_head: tied to embed_tokens, never trained by the LoRA adapter.
            skipped += 1
            continue
        if key not in keys:
            raise SystemExit(f"missing merged key {key}")
        w = sf.get_tensor(key).astype(np.float32)
        packed, scales, zp = quantize(w)
        old_q = inits[base_name + "_weight_quant"]
        n, nb, _ = old_q.dims
        if w.shape != (n, nb * GROUP_SIZE):
            raise SystemExit(f"shape mismatch for {key}: merged {w.shape}, onnx {(n, nb * GROUP_SIZE)}")
        replace_initializer(model, base_name + "_weight_quant", packed)
        replace_initializer(model, base_name + "_weight_scales", scales)
        replace_initializer(model, base_name + "_weight_zp", zp)
        updated += 1
        if updated % 24 == 0:
            print(f"  {updated}/{len(bases) - skipped} quantized weights rewritten", flush=True)

    data_name = Path(args.file).name + "_data"
    # onnx.save_model appends to an existing external data file; the copy we
    # made with copytree still has the original one.
    stale_data = onnx_path.parent / data_name
    if stale_data.exists():
        stale_data.unlink()
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    print(f"rewrote {updated} quantized weights ({skipped} skipped: lm_head) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
