Vendored `@huggingface/transformers` 4.3.2 (Apache-2.0, see LICENSE), the
browser ESM bundle `dist/transformers.min.js` from the npm package (the
`jsdelivr` / `unpkg` entry, with onnxruntime-web bundled in; the
`transformers.web.js` variant leaves `onnxruntime-web/webgpu` as a bare import
and cannot be loaded directly in a browser).

`transformers.min.js` is not committed: GitHub push protection flags a
false-positive secret inside the minified file. The Fable build target
downloads it once from jsDelivr (`@huggingface/transformers@4.3.2`, sha256
`8b5a3171f8876bab2b1820a7d65eb87628e3d30bb5ea85b9dd398e76eb34decb`) into this
directory when it is missing.

Transformers.js runs the LLM with ONNX Runtime Web on WebGPU (WASM fallback)
inside the browser; the model weights are downloaded from Hugging Face on
first use and cached by the browser. The onnxruntime-web wasm binary is
fetched from the jsDelivr CDN. Only `samples/site/ai.js` imports this file.
