# Poststack — archived demo

The poststack HDR effects-rack demo was dropped from the site on the
`port-fable-generator` branch: the user excluded it from the port of the
demos to the 100 % Fable WGSL generator, and keeping it running meant
keeping the hosted FShade.WGSL pipeline (`tools/ShaderGen` +
`samples/generated/PoststackShaders.fs`) alive for a single sample.

This directory keeps, for reference:

- `PoststackDemo.fs` / `PoststackDemo.fsproj` — the demo as it ran on the
  generated `let code` modules (`generated/PoststackShaders.fs`,
  `generated/RaytraceShader.fs`, `generated/RaytracePresentHdrShader.fs`,
  still present in `samples/generated/`).
- `poststack.html` — the sample page that loaded `js/PoststackDemo.js`.
- `07-poststack.qmd` + `poststack.png` — the Quarto chapter and its
  screenshot, removed from the site nav and index.
- The hosted-pipeline shader sources for poststack stay in
  `tools/ShaderGen/` (`Poststack.fs`, `Post.fs`, `Shafts.fs`); ShaderGen
  still regenerates their `samples/generated/*.fs` and WGSL goldens.

To revive the demo: move the files back to their original paths
(`samples/`, `samples/site/`, `samples/docs/`), re-add the project to
`src.slnx` and to `sampleProjects` in `Build.fs`, and re-add the chapter to
`samples/docs/_quarto.yml` and `index.qmd`.
