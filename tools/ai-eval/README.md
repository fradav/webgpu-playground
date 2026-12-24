# ai-eval — shader-edit LLM evaluation, LoRA training and ONNX export

Offline tooling for the in-browser LLM of the live shader REPL
(`samples/site/repl.html`, `repl/ReplHost.fs`, `samples/site/ai.js`).
The prompt texts are shared with the page through `repl/ai-prompt.json`.

## Eval harness (`eval.py`, `cases.json`)

Runs the browser prompt through a local MLX model, extracts the fenced F#
block exactly like `ReplHost.fs`, compiles `repl/ReplShader.fs` with
`dotnet fable`, imports the compiled module with node (`build()`/`host()`),
and checks the edit with per-case regexes (25 precise cases + 2 natural
cases that only need a changed, compiling, building shader). The cases cover
single-constant edits, combined two-slot edits, palette replacements (solid
color, horizontal/vertical/radial gradient, two-color `lerp`) and two free-form
multi-edit requests.

```bash
uv run tools/ai-eval/eval.py --model mlx-community/Qwen3.5-0.8B-MLX-bf16 --thinking on --max-tokens 3000
uv run tools/ai-eval/eval.py --model ~/.cache/ai-eval/Qwen3.5-0.8B-LoRA-off --thinking off --max-tokens 2000
```

Results are written to `results/` (gitignored). `compile_and_build` restores
`repl/ReplShader.fs` in a `finally` block.

## Dataset (`gen_dataset.py`)

Parameterized template of the REPL shader (21 float slots, reproduces the
canonical body byte-for-byte) with 21 edit kinds: single-slot constant edits,
warp/palette/vignette/glow edits, adding a uniform, band speed/negation,
combined two-slot band edits, palette replacements (solid color,
horizontal/vertical/radial gradient, two-color gradient from the named color
table) and two free-form multi-edit requests ("make the bands swirl faster and
tint them red", "slow the animation down and shift the palette toward blue").
Writes 240 train / 48 valid chat-format rows to `dataset/` (gitignored) using
the same system/user prompt as the browser and a plain fenced fsharp assistant
reply. `repl/ai-prompt.json` includes the named-color table and the gradient
coordinate/`lerp` guidance the templates rely on.

## LoRA (`lora_train.py`)

PyTorch/MPS LoRA because MLX cannot train Qwen3.5 efficiently (the
GatedDeltaNet Metal kernel is inference-only and the fallback is a per-token
Python loop). The base weights are read from the local
`mlx-community/Qwen3.5-0.8B-MLX-bf16` safetensors and remapped to the HF
`Qwen3_5ForConditionalGeneration` layout:

- `language_model.model.*` -> `model.language_model.*` (vision tower skipped)
- `linear_attn.conv1d.weight` transposed `[out, kernel, in]` -> `[out, in, kernel]`
- centered RMSNorm weights (`input_layernorm`, `post_attention_layernorm`,
  `q_norm`, `k_norm`, `model.norm`): HF computes `(1 + weight) * x` while the
  MLX checkpoint already has the `+1` baked in, so load subtracts 1 and merge
  adds it back. (`linear_attn.norm` is not centered in either layout.)

The merged model is written back in the MLX layout (original vision tensors
and per-tensor dtypes kept) and evaluated with `eval.py`.

Sequences are ~3400 tokens with the current prompt (system + shader + reply).
`--max-len` defaults to 4096: truncating the assistant tail drops the closing
fence and the end-of-turn token, and the model then never learns to stop.
Every example is padded to one fixed length with an attention mask — the MPS
caching allocator keeps a buffer per distinct shape, so varying sequence
lengths grow to tens of GB and swap.

```bash
uv run --python 3.11 --offline tools/ai-eval/lora_train.py --iters 120 --grad-accum 2 --lr 1.5e-4 \
    --rank 16 --alpha 32 --thinking off --data tools/ai-eval/dataset \
    --adapter-path tools/ai-eval/lora-adapter-off-v6 \
    --merged-out ~/.cache/ai-eval/Qwen3.5-0.8B-LoRA-off-v6
```

## ONNX export (`export_onnx.py`)

Rewrites the q4f16 ONNX checkpoint (`onnx-community/Qwen3.5-0.8B-ONNX`,
`MatMulNBits`: 4-bit, group size 32, asymmetric) with the merged weights:
`_weight_quant` `[N, K/32, 16]` (low nibble first), `_weight_scales` fp16
`[N, K/32]`, `_weight_zp` `[N, K/64]` (low nibble first). The scheme
reproduces the published tensors on most blocks. `lm_head` is tied to
`embed_tokens` and skipped. Copy the output under `.models/` so ReplServer
serves it at `/models/...`:

```bash
uv run tools/ai-eval/export_onnx.py --merged ~/.cache/ai-eval/Qwen3.5-0.8B-LoRA-off-v6 \
    --out .models/ai-eval/Qwen3.5-0.8B-LoRA-ONNX-v2
```

Publish with `publish_hf.py` (token from `HF_TOKEN`, never on the command
line). It compares each file's sha256 with the repo's `main`, uploads only the
changed files (the 437 MB decoder data; tokenizer/config/embed files are
skipped), then creates a branch revision from `main`:

```bash
HF_TOKEN=... uv run tools/ai-eval/publish_hf.py \
    --dir .models/ai-eval/Qwen3.5-0.8B-LoRA-ONNX-v2 \
    --repo fradav/Qwen3.5-0.8B-LoRA-ONNX --revision v2
```

The revision is a cache-buster: the browser Cache API keys by request URL, so
browsers that cached `resolve/main/...` would otherwise keep the old weights.
`samples/site/ai.js` passes `revision: "v2"` for the LoRA model id.

## Results (Qwen3.5-0.8B, greedy)

Original 21-case set:

| model / mode | pass | notes |
| --- | --- | --- |
| base, thinking off | 8/21 | 9 unchanged (echoes the file), 2 compile_fail, 2 check_fail |
| base, thinking on | 15/21 | 4 no_code from loops, 2 compile_fail |
| WSP published edit (α=6), thinking on | 3/21 | 16 compile_fail (drops `(y ndc)`), 12 loops |
| WSP α=1 / α=2 / α=3, thinking on | 13 / 13 / 7 | loops remain, copying still broken |
| LoRA thinking-on (step 50) | 16/21 | 5 no_code from loops; fixes the 2 compile_fail and 2 check_fail |
| LoRA thinking-off (step 40) | 21/21 | 0 loops, ~1160 tokens/case |

Current 27-case set (adds gradient, named-color, combined and free-form cases):

| model / mode | pass | notes |
| --- | --- | --- |
| **LoRA v2 thinking-off (120 steps, 240 train / 48 valid)** | **27/27** | 0 loops, ~1160 tokens/case |
| LoRA v1 thinking-off (40 steps, old dataset) | 24/27 | gradient cases echo or compile-fail |

The published weight-space-programming edit targets math "Wait..." loops and
does not fix this task's loops; it is a dead end here. The LoRA run trained
with `--thinking off` teaches an empty thinking block followed by the edited
file and removes the loops completely.

Browser: verified end-to-end in Chrome (WebGPU, `?nofallback=1` optional):
LoRA 0.8B loads in ~70 s from the local `.models/` cache, prefill of the
~2000-token prompt ~37 s, full generation ~53 s, then Fable compiles and the
canvas renders. On the static page (no server, revision `v2` fetched from the
hub) the prompt "replace the cosine palette by a gradient" produced the
horizontal `vec3E` gradient, compiled in the browser and rendered
(`llm: done — shader live`, `ok · compiled in browser`). Safari's WebGPU
stalls on the long prefill of the same model (the short test prompt works);
use Chrome for now. The ReplServer dispatches requests on the thread pool so
a stalled client downloading a large ONNX data file does not block other
requests.
