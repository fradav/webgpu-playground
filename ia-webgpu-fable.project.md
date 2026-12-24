# AI / WebGPU / Fable — AI-assisted shader generator

**Brainstorm note** — the generator is now prototyped on the existing Fable REPL; see "Implementation status" at the end for what was built and measured.
(Source: Zed conversation « Port WebGPU Demos To Fable Aardvark Portable », sub-agent of 2026-12-15; it was published then removed from the Quarto site.)

## Idea

Propose a short loop: the user describes an effect, an LLM running in the browser proposes a modification of the F# shader, the REPL compiles it, and the result is displayed on the WebGPU canvas. The user can adjust the prompt or the code until the desired effect is obtained.

The LLM does not replace the compiler: it produces or modifies source code. F#/Fable compilation and graphical evaluation remain separate steps.

## Proposed architecture

1. One page combines a prompt field, the shader editor and the REPL canvas.
2. The in-browser LLM receives the prompt and the current shader, then returns a modified F# version.
3. The source is sent to the existing REPL server, which compiles it with `dotnet fable` and returns diagnostics and the generated module.
4. The browser loads that module, assembles and validates the WGSL with `Wgsl.Backend.Assemble.assemble`, then evaluates the result visually.

The loop becomes: **prompt → edit → compile → visual evaluation**. On error, the last valid shader stays displayed and the diagnostics are presented in the page.

## What F# and Fable bring

- The `Wgsl.Dsl` DSL and the `Wgsl.Backend.Assemble.assemble` assembler reuse the stack already documented by the site.
- F# typing provides diagnostics before WebGPU execution.
- The existing REPL can reuse its compilation server, its diagnostics, its WGSL display and its canvas.
- The LLM works on readable F# code, instead of inventing WGSL directly without type checking.

## Limits to take into account

- **Compilation:** the REPL server compiles the full F# shader with `dotnet fable`; on a static host a small Fable-compiled interpreter (`repl/ReplInterpreter.fs`) evaluates the shader subset in the browser and produces the same WGSL and uniform layout, so the GitHub Pages site works with no server. Arbitrary F# helpers still need the server.
- **Latency:** each iteration combines LLM inference, Fable compilation, WebGPU pipeline creation and rendering. The state of each step must be displayed and the last valid render kept.
- **WGSL validation:** a successful F# compilation does not guarantee a valid WebGPU shader. Module errors, pipeline errors and uncaptured WebGPU errors must stay visible.
- **Automated evaluation:** a successful render is not enough to judge the quality of the effect. A first version can use manual visual evaluation; automatic evaluation would have to fix the scene, the time and the camera, then compare images or metrics.

## Possible first implementation

Start with a local prototype limited to the fragment shader of a full-screen triangle, with fixed uniforms. The prototype would reuse the current REPL, add a prompt and an in-browser LLM, then apply a single modification at a time. The WGSL, the diagnostics and the canvas would stay visible to allow human verification. Freer prompts, uniform changes and automatic evaluation would come after this first attempt.

## Implementation status (prototype, December 2026)

**What is in place.** The REPL page has a prompt field, a model picker and a Generate button. The in-browser LLM runs through Transformers.js 4.3.2 on WebGPU (WASM fallback, `?nofallback=1` to disable it); `samples/site/ai.js` wraps loading and streaming, `repl/ReplHost.fs` drives the loop and keeps the last good shader when a reply has no code or fails to compile. The prompt texts live in `repl/ai-prompt.json` (served at `/api/prompt`) so the page and the offline harness use the same text. Local weights are served from `.models/` at `/models/...`; missing files fall back to the Hugging Face hub.

**Models.** The candidates were restricted to models released after March 2026, VLMs, no Gemma: Qwen3.5-0.8B / 2B / 4B (`onnx-community/...-ONNX`, q4f16 text sessions, vision encoder not fetched). Nanbeige was dropped (not a VLM). The default is `fradav/Qwen3.5-0.8B-LoRA-ONNX`, the LoRA fine-tune of Qwen3.5-0.8B for this edit task (see below), published on the Hugging Face hub and also served from the local `.models/` cache by `ReplServer`; 2B, stock 0.8B and 4B remain selectable.

**Evaluation harness (`tools/ai-eval`).** 27 cases (25 precise regex cases + 2 natural prompts) graded on the full loop: extract the fenced F# block, compile with `dotnet fable`, import the compiled module and run `build()`/`host()`, then check the edit. The cases cover single-constant edits, combined two-slot edits, palette replacements (solid color, horizontal/vertical/radial gradient, two-color `lerp`) and two free-form multi-edit requests. Greedy decoding, max 3000 tokens.

| model / mode | pass | notes |
| --- | --- | --- |
| Qwen3.5-0.8B base, thinking off | 8/21 | 9 unchanged (echoes the file), 2 compile_fail, 2 check_fail |
| Qwen3.5-0.8B base, thinking on | 15/21 | 4 no_code from reasoning loops, 2 compile_fail |
| Weight-space programming (published edit, α=6), thinking on | 3/21 | 16 compile_fail (drops `(y ndc)`), 12 loops |
| WSP α=1 / α=2 / α=3, thinking on | 13 / 13 / 7 | loops remain, copying still corrupted |
| LoRA thinking-on (50 steps) | 16/21 | 5 no_code from loops; fixes the compile/check failures |
| LoRA thinking-off (40 steps, original 21 cases) | 21/21 | 0 loops, ~1160 tokens per case |
| **LoRA v2 thinking-off (120 steps, 240 train / 48 valid)** | **27/27** | 0 loops, ~1160 tokens per case; gradients, named colors, combined and free-form edits |

**Weight-space programming: negative result.** The published WSP edit (built to remove math "Wait…" loops) does not fix this task's loops and corrupts copying of the shader file; weaker α variants remain loop-prone. WSP was dropped.

**LoRA fine-tune (the win).** A synthetic dataset of 240 train / 48 valid edits is generated from a parameterized template of the shader (21 float slots, 21 edit kinds, byte-identical to `repl/ReplShader.fs`). The kinds include single-slot constants, combined two-slot band edits, palette replacements (solid colors, horizontal/vertical/radial gradients, two-color `lerp` gradients using the named-color table added to `repl/ai-prompt.json`) and two free-form multi-edit requests. Training is PyTorch/MPS (`tools/ai-eval/lora_train.py`) because MLX cannot train Qwen3.5 efficiently (inference-only Metal kernel, per-token Python fallback). The MLX checkpoint is remapped to the HF layout; the subtle part is the centered RMSNorm weights: HF computes `(1 + weight) * x` while the MLX checkpoint already has the `+1` baked in, so load subtracts 1 and merge adds it back (missing this gave garbage logits). Two training pitfalls matter: sequences are ~3400 tokens with the current prompt, so `--max-len` must keep the closing fence and end-of-turn token (truncating them teaches the model never to stop), and all examples must be padded to one fixed length with an attention mask (the MPS caching allocator keeps a buffer per shape and varying lengths grow to tens of GB and swap). The merged model is written back in MLX layout for evaluation and in ONNX q4f16 layout for the browser: `export_onnx.py` re-quantizes the `MatMulNBits` weights (4-bit, group 32, asymmetric, low nibble first) in place in the ONNX external data, reproducing the published tensors on most blocks. Training with `--thinking off` teaches an empty thinking block followed by the edited file, which removes the loops; 120 steps over the 240-example set give 27/27.

**Browser verification.** End-to-end in Chrome (WebGPU): the LoRA 0.8B loads in ~70 s, the ~2000-token prefill takes ~37 s, full generation ~53 s, then Fable compiles (`ok · v2 · compiled`) and the canvas renders the edited shader. On a static host the same loop runs without the server: `ReplInterpreter.js` compiles the editor source in the browser (`ok · compiled in browser`), and the published `fradav/Qwen3.5-0.8B-LoRA-ONNX` model loads from the hub at revision `v2` (the revision is a cache-buster; the browser Cache API keys by URL, so `resolve/main` caches would keep the old weights). Safari's WebGPU stalls on the long prefill of the same model (short prompts work), so Chrome is the supported browser for now. The ReplServer now dispatches requests on the thread pool: a client that stops reading a large `.onnx_data` download no longer freezes every other request.

**Known limits / next steps.** The LoRA is trained on the fixed template and the 27-case set is close to its training distribution; arbitrary free-form requests, uniform edits and new shader structures still need more data and cases (a reply that leaves the file unchanged is now reported as `llm: reply unchanged — last good shader kept` instead of silently recompiling). The LoRA ONNX model is published at `fradav/Qwen3.5-0.8B-LoRA-ONNX` revision `v2` and also kept in the local `.models/` cache (gitignored). Safari long-prompt WebGPU is unresolved. The 2B/4B models have not been re-tested in Chrome.