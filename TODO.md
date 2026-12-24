- [x] the general doc of the demos should be synched with the Fable.Wgsl new port (it still reflects the FShade code)
- [x] integrate the repl demo like the others to be served/hosted by quarto website like other demos
- [x] make the right footer bar of demos/doc a menu, it’s too cluttered right now
- [x] restore the no ui shortcut
- [x] the real time plot right to the fps should be a plain plot of the GPU load
- [x] port `/Users/fradav/Documents/Dev/dotnet/FSharp/quarto-engines/fable-engine/fable/webgpu.qmd` to Fable.Wgsl so that the shaders are real F# code, update the tutorial, add it to /Users/fradav/Documents/Dev/Sites/webgpu-playground/samples/docs
- [ ] Brainstorm an AI assisted shader generator. How could Fable/Fsharp helps it with, the idea is to have a 100% browser backed LLM with the Fable repl modifying iteratively a shader from a prompt, compiling it and assessing the result and so on. Discuss the result

## AI assisted shader generator (note: `ia-webgpu-fable.project.md`)

- [x] Local prototype on the existing REPL: full-screen-triangle fragment shader, fixed uniforms, one change at a time
- [x] Add a prompt field and an in-browser LLM to the REPL page (Transformers.js 4.3.2 on WebGPU)
- [x] Wire the prompt → edit → compile loop: send the F# source to the REPL server, get back the diagnostics and the generated module
- [x] Assemble and validate the WGSL with `Wgsl.Backend.Assemble.assemble`, display the result on the canvas
- [x] On error, keep the last valid shader displayed and present the diagnostics in the page (also reject replies without `let shader`)
- [x] Share the prompt between the page and the offline harness (`repl/ai-prompt.json`)
- [x] Offline eval harness (`tools/ai-eval`): 27 cases, extract → Fable compile → node build → regex checks
- [x] Evaluate Qwen3.5-0.8B baseline: thinking off 8/21, thinking on 15/21 (loops on hard cases)
- [x] Try weight-space programming on Qwen3.5-0.8B (published edit and weaker α variants): negative, dropped
- [x] Synthetic edit dataset (240 train / 48 valid, 21 edit kinds incl. gradients, named colors, combined and free-form edits) + PyTorch/MPS LoRA fine-tune → 27/27, 0 loops (thinking off)
- [x] Export the LoRA model to ONNX q4f16 (re-quantize `MatMulNBits` in place) and serve it from `.models/ai-eval/`
- [x] Verify the full browser flow in Chrome: generate → compile → canvas render (`llm: done — shader live`)
- [ ] Fix or work around Safari's WebGPU hang on the long shader prefill (Chrome is the supported browser for now)
- [x] Publish the LoRA ONNX model to Hugging Face (`fradav/Qwen3.5-0.8B-LoRA-ONNX`) and restore it as the REPL default
- [x] Publish the gradient/free-form retrain as revision `v2` (cache-busting: browsers cached `resolve/main` weights) and pass `revision` from `ai.js`
- [x] Make the static page truly server-free: local `.models/` lookup only when the REPL server answers `/api/source`
- [x] Rebuild the full site (`./build.sh -t Docs`) after the `repl.html` / `ai.js` changes and check the docs pages
- [ ] Re-test Qwen3.5-2B and 4B in Chrome on the eval cases; keep them as optional models
- [x] Extend the eval cases and the training data beyond the fixed template: gradients, named colors, combined two-slot edits, free-form multi-edit requests
- [ ] Extend beyond the fixed template: uniforms, new shader structures, arbitrary new expressions
- [ ] Later: automated visual evaluation (fixed scene/time/camera, image or metric comparison)

## Generic L-Systen 
- [x] translate any L-System syntax into Fable/shaders
- [x] Three dimensional
- [x] generic "whole" system animation/perturbation like the "soft aquatic" wind we already did

## Various 
- [x] Put proper LICENSE on all sites : CC-by-4
- [x] Add HDR rendering to the starry night sample
- [x] Waterfall : wind and light sliders have no effect
- [x] Flower : better interpolation of outlines/boundaries, too much staircase effect ![](flower-staircase.png)
- [x] L-system : 3D only in Tree, and it goes only one axis, wind slider have no effect, put a reset view, a jitter slider, which at 0 gives the original formula
- [x] Repl : static hosts compile edits in the browser (`repl/ReplInterpreter.fs`, Fable-compiled, same WGSL and uniform layout); full F# still uses the optional `ReplServer`
