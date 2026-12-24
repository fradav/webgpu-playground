#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.9", "transformers>=5.27", "peft>=0.17", "safetensors", "numpy", "huggingface-hub"]
# ///
"""LoRA fine-tune of Qwen3.5-0.8B on the shader-edit dataset (PyTorch / MPS).

MLX cannot train Qwen3.5 efficiently: the GatedDeltaNet Metal kernel is
inference-only and the fallback (`gated_delta_ops`) is a per-token Python loop
(> 2 min per step at 3k tokens). Transformers' `torch_chunk_gated_delta_rule`
chunks the recurrence (chunk size 64), so training runs in PyTorch on MPS.

The base weights are read from the local mlx-community safetensors (keys
`language_model.model.*`, remapped to HF's `model.language_model.*`), and the
merged result is written back in the MLX layout so `tools/ai-eval/eval.py`
(mlx_lm) can evaluate it.

Usage:
  uv run tools/ai-eval/lora_train.py --iters 200 --lr 1e-4 --rank 16
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILE = ROOT / "repl" / "ai-prompt.json"

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]


def hf_key(k: str) -> str | None:
    # Vision tower weights are skipped: MLX stores conv3d kernels channels-last
    # and we only train the text model; the original vision tensors are kept
    # untouched when the merged model is written back.
    if k.startswith("language_model.model."):
        return "model.language_model." + k[len("language_model.model.") :]
    if k.startswith("language_model."):
        return "model.language_model." + k[len("language_model.") :]
    return None


def mlx_key(k: str) -> str:
    if k.startswith("model.language_model."):
        return "language_model.model." + k[len("model.language_model.") :]
    return k


def is_centered_norm(mlx_k: str) -> bool:
    # HF's Qwen3_5RMSNorm computes (1 + weight) * x, so the checkpoint stores
    # zero-centered weights. mlx_lm's sanitize adds 1.0 when converting from
    # HF (see mlx_lm/models/qwen3_5.py), and its RMSNorm multiplies by the
    # stored value directly. The linear_attn RMSNormGated is NOT centered in
    # either implementation.
    return mlx_k.endswith(
        ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")
    ) or mlx_k == "language_model.model.norm.weight"


def load_base(model_dir: Path):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

    cfg = AutoConfig.from_pretrained(str(model_dir))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = Qwen3_5ForConditionalGeneration(cfg)
    sd = load_file(str(model_dir / "model.safetensors"))
    mapped = {}
    for k, v in sd.items():
        hk = hf_key(k)
        if hk is None:
            continue
        # MLX conv1d weights are [out, kernel, in]; torch wants [out, in, kernel].
        if k.endswith("linear_attn.conv1d.weight"):
            v = v.transpose(1, 2).contiguous()
        if is_centered_norm(k):
            v = v.float() - 1.0
        mapped[hk] = v
    if "model.language_model.embed_tokens.weight" in mapped:
        mapped["lm_head.weight"] = mapped["model.language_model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing_text = [k for k in missing if "visual" not in k]
    if missing_text:
        raise SystemExit(f"missing text keys after remap: {missing_text[:10]}")
    unexpected_text = [k for k in unexpected if "visual" not in k]
    if unexpected_text:
        raise SystemExit(f"unexpected keys after remap: {unexpected_text[:10]}")
    return model, tok


def encode(tok, messages, thinking: bool):
    full = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=thinking
    )
    prompt = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    n = 0
    while n < min(len(full_ids), len(prompt_ids)) and full_ids[n] == prompt_ids[n]:
        n += 1
    return full_ids, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-MLX-bf16")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "dataset"))
    ap.add_argument("--adapter-path", default=str(Path(__file__).resolve().parent / "lora-adapter"))
    ap.add_argument("--merged-out", default=str(Path.home() / ".cache" / "ai-eval" / "Qwen3.5-0.8B-LoRA"))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=8)
    ap.add_argument("--merge-only-adapter", default="", help="merge an existing adapter dir instead of training")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    model_dir = Path(args.model)
    if not model_dir.is_dir():
        model_dir = Path(snapshot_download(args.model))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model, tok = load_base(model_dir)
    model.to(device)

    data_dir = Path(args.data)
    thinking = args.thinking == "on"

    def load_split(name: str):
        p = data_dir / f"{name}.jsonl"
        if not p.exists():
            return [], 0
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        out = []
        truncated = 0
        for r in rows:
            ids, n = encode(tok, r["messages"], thinking)
            if len(ids) > args.max_len:
                # Cutting the assistant tail drops the closing fence and the
                # end-of-turn token, and the model then never learns to stop.
                truncated += 1
                ids = ids[: args.max_len]
                n = min(n, args.max_len)
            labels = [-100] * n + ids[n:]
            out.append((ids, labels))
        return out, truncated

    raw_train, train_truncated = load_split("train")
    raw_valid, valid_truncated = load_split("valid")
    raw_valid = raw_valid[: args.val_limit]
    # Pad every example to one fixed length: the MPS caching allocator keeps a
    # buffer per distinct shape, so varying sequence lengths accumulate memory
    # until the machine swaps.
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_len = max(len(ids) for ids, _ in raw_train + raw_valid)
    pad_len = ((pad_len + 63) // 64) * 64

    def pad(examples):
        out = []
        for ids, labels in examples:
            mask = [1] * len(ids) + [0] * (pad_len - len(ids))
            ids = ids + [pad_id] * (pad_len - len(ids))
            labels = labels + [-100] * (pad_len - len(labels))
            out.append(
                (
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(labels, dtype=torch.long),
                    torch.tensor(mask, dtype=torch.long),
                )
            )
        return out

    train = pad(raw_train)
    valid = pad(raw_valid)
    print(
        f"loaded {len(train)} train, {len(valid)} valid examples (thinking={args.thinking}, pad-len={pad_len})"
        + (f"; WARNING {train_truncated} train / {valid_truncated} valid truncated at max-len={args.max_len}" if train_truncated or valid_truncated else ""),
        flush=True,
    )

    from peft import LoraConfig, PeftModel, get_peft_model

    adapter_dir = Path(args.adapter_path)
    if args.merge_only_adapter:
        peft_model = PeftModel.from_pretrained(model, args.merge_only_adapter)
    else:
        lcfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=TARGET_MODULES,
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lcfg)
        peft_model.print_trainable_parameters()

    def batch_loss(ids: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ids = ids.unsqueeze(0).to(device)
        labels = labels.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)
        return peft_model(input_ids=ids, attention_mask=mask, labels=labels).loss

    if not args.merge_only_adapter:
        params = [p for p in peft_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        # sched.step() runs once per iteration (not per optimizer step).
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.iters))))
        )
        peft_model.train()
        adapter_dir.mkdir(parents=True, exist_ok=True)
        idx = 0
        t0 = time.time()
        tokens_seen = 0
        for step in range(1, args.iters + 1):
            opt.zero_grad()
            step_loss = 0.0
            for _ in range(args.grad_accum):
                ids, labels, mask = train[idx % len(train)]
                idx += 1
                loss = batch_loss(ids, labels, mask) / args.grad_accum
                loss.backward()
                step_loss += float(loss.item())
                tokens_seen += len(ids)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % args.log_every == 0 or step == 1:
                dt = time.time() - t0
                print(
                    f"step {step:4d}/{args.iters}  loss {step_loss:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                    f"{tokens_seen / max(dt, 1e-6):.0f} tok/s  {dt:.0f}s",
                    flush=True,
                )
            if step % args.val_every == 0 and valid:
                peft_model.eval()
                with torch.no_grad():
                    vl = sum(float(batch_loss(i, l, m).item()) for i, l, m in valid) / len(valid)
                print(f"  valid loss {vl:.4f}", flush=True)
                peft_model.train()
            if step % args.save_every == 0 or step == args.iters:
                peft_model.save_pretrained(str(adapter_dir))

    print("merging adapter ...", flush=True)
    merged = peft_model.merge_and_unload()
    msd = merged.state_dict()
    # Start from the base MLX tensors so the vision tower stays byte-identical
    # (it is never trained and its conv3d layout differs in torch).
    out_sd = load_file(str(model_dir / "model.safetensors"))
    for k, v in msd.items():
        if not k.startswith("model.language_model."):
            continue
        mk = mlx_key(k)
        v = v.detach().to("cpu").float()
        if k.endswith("linear_attn.conv1d.weight"):
            v = v.transpose(1, 2).contiguous()
        if is_centered_norm(mk):
            v = v + 1.0
        # Keep the original per-tensor dtype (A_log is float32, the rest bf16).
        out_sd[mk] = v.to(out_sd[mk].dtype).contiguous()
    merged_dir = Path(args.merged_out).expanduser()
    merged_dir.mkdir(parents=True, exist_ok=True)
    for f in model_dir.iterdir():
        if f.is_file() and f.name not in ("model.safetensors", "model.safetensors.index.json"):
            shutil.copyfile(f.resolve(), merged_dir / f.name)
    save_file(out_sd, str(merged_dir / "model.safetensors"))
    print(f"wrote merged model to {merged_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
