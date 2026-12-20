// In-browser LLM glue for the live shader REPL (samples/site/repl.html).
//
// Wraps the vendored Hugging Face Transformers.js bundle
// (samples/site/vendor/transformers, Apache-2.0) so the Fable host
// (repl/ReplHost.fs) only deals with strings:
//   ensure(modelId, onProgress)       load a model on WebGPU (WASM fallback)
//   generate(sys, user, onToken)      stream one chat completion, return the text
// The model weights are downloaded from Hugging Face on first use and cached
// by the browser; inference runs locally (WebGPU when available).
//
// The default model is ai-eval/Qwen3.5-0.8B-LoRA-ONNX, a Qwen3.5-0.8B LoRA
// fine-tune for this shader-edit task (trained non-thinking; built by
// tools/ai-eval). The stock onnx-community Qwen3.5-2B/0.8B/4B-ONNX models
// (native VLMs, q4f16 text sessions only — the vision encoder is not fetched)
// are also offered. enable_thinking=false keeps the chat template in its fast
// non-thinking mode.

let transformers = null;
let generator = null;
let loadedModel = null;
let loadedDevice = null;
let loadedRequest = null;

// Models served from the local .models/ cache are not on the Hugging Face hub
// (the LoRA fine-tune is not published). On a static host (GitHub Pages) the
// local files 404 and the hub has no such repo, so fall back to a hub model.
const FALLBACK_MODEL = "onnx-community/Qwen3.5-0.8B-ONNX";

async function library() {
  if (!transformers) {
    transformers = await import(new URL("./vendor/transformers/transformers.min.js", import.meta.url).href);
    // Prefer a local model cache served by the REPL server at /models/;
    // missing files (404) fall back to the Hugging Face hub.
    transformers.env.allowLocalModels = true;
    transformers.env.localModelPath = "/models/";
  }
  return transformers;
}

function progressText(report) {
  if (!report) return "";
  if (report.status === "progress" && report.file) {
    return `${report.file} ${Math.round(report.progress || 0)}%`;
  }
  if (report.status === "download" && report.file) return `fetching ${report.file}`;
  if (report.status === "done" && report.file) return `${report.file} ready`;
  if (report.status === "ready") return "model ready";
  return "";
}

async function hasWebGpu() {
  if (typeof navigator === "undefined" || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return !!adapter;
  } catch (_) {
    return false;
  }
}

async function loadPipeline(lib, modelId, attempts, onProgress) {
  let lastError = null;
  for (const attempt of attempts) {
    try {
      const gen = await lib.pipeline("text-generation", modelId, {
        device: attempt.device,
        dtype: attempt.dtype,
        progress_callback: (report) => {
          if (!onProgress) return;
          const text = progressText(report);
          if (text) onProgress(text);
        },
      });
      return { gen, device: attempt.device };
    } catch (e) {
      lastError = e;
      const msg = e && e.message ? e.message : String(e);
      console.warn(`[ai] ${modelId} ${attempt.device}/${attempt.dtype} failed:`, e);
      if (onProgress) onProgress(`${attempt.device} failed: ${msg}`);
    }
  }
  throw lastError || new Error("could not load the model");
}

export async function ensure(modelId, onProgress) {
  if (generator && loadedRequest === modelId) return;
  if (generator) {
    try { await generator.dispose(); } catch (_) {}
    generator = null;
    loadedModel = null;
    loadedRequest = null;
  }
  const lib = await library();
  const attempts = [];
  if (await hasWebGpu()) attempts.push({ device: "webgpu", dtype: "q4f16" });
  // ?nofallback=1 keeps a WebGPU failure visible (no silent WASM hang).
  if (!/nofallback=1/.test(typeof location !== "undefined" ? location.search : "")) {
    attempts.push({ device: "wasm", dtype: "q4f16" });
  }
  let resolvedId = modelId;
  let loaded;
  try {
    loaded = await loadPipeline(lib, modelId, attempts, onProgress);
  } catch (e) {
    if (modelId === FALLBACK_MODEL) throw e;
    if (onProgress) onProgress(`${modelId} unavailable — using ${FALLBACK_MODEL} from Hugging Face`);
    console.warn(`[ai] ${modelId} unavailable, falling back to ${FALLBACK_MODEL}:`, e);
    loaded = await loadPipeline(lib, FALLBACK_MODEL, attempts, onProgress);
    resolvedId = FALLBACK_MODEL;
  }
  generator = loaded.gen;
  loadedDevice = loaded.device;
  loadedModel = resolvedId;
  loadedRequest = modelId;
}

export async function generate(systemPrompt, userPrompt, onToken, thinking) {
  if (!generator) throw new Error("no model loaded");
  const lib = await library();
  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: userPrompt },
  ];
  const streamer = new lib.TextStreamer(generator.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (text) => {
      if (onToken) onToken(text);
    },
  });
  const out = await generator(messages, {
    max_new_tokens: 1800,
    do_sample: false,
    tokenizer_encode_kwargs: { enable_thinking: !!thinking },
    streamer,
  });
  const reply = out && out[0] ? out[0].generated_text : null;
  if (Array.isArray(reply)) {
    const last = reply[reply.length - 1];
    return last && last.content ? String(last.content) : "";
  }
  return reply ? String(reply) : "";
}
