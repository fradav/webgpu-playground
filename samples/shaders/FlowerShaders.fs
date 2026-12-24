/// The flower demo's three shader modules (hatch flower, normal buffer, sobel
/// outline post) re-expressed as eager F# building the IR through Wgsl.Dsl: the
/// phase-3 port of tools/ShaderGen/{Flower,Normal,Post}.fs from the
/// webgpu-playground FShade.WGSL pipeline.
///
/// First port exercising the D15 additions: module functions (Shader.Fn) and
/// sampled textures (Texture/Sampler/sampleLevel -> texture_2d<f32> + sampler
/// bindings after the storage bindings, sorted by name within the kind).
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port golds), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
module FlowerShaders

// The Fn bodies pattern-match their argument list ([ uv; res ] etc.); the arity
// is guaranteed by the adjacent CType * string parameter list, so the exhaustiveness
// warning is noise here.
#nowarn "25"

open Wgsl
open Wgsl.Dsl

// shared literal: luminance weights of the three.js luma()
let private lumaW : E = vec3E (f 0.299) (f 0.587) (f 0.114)

// ------------------------------------------------------------------
// flower: luminance-driven cross-hatch sampled from a tiling noise texture
// ------------------------------------------------------------------

let buildFlower () : CModule =
    let m = Shader("flower")

    let dirI = m.Uniform("dirI", CType.f32)
    let exposure = m.Uniform("exposure", CType.f32)
    let groundColor = m.Uniform("groundColor", CType.vec3)
    let hemiI = m.Uniform("hemiI", CType.f32)
    let lightDir = m.Uniform("lightDir", CType.vec3)
    let noiseSize = m.Uniform("noiseSize", CType.vec2)
    let proj = m.Uniform("proj", CType.mat44)
    let resolution = m.Uniform("resolution", CType.vec2)
    let scale = m.Uniform("scale", CType.f32)
    let skyColor = m.Uniform("skyColor", CType.vec3)
    let view = m.Uniform("view", CType.mat44)

    let noiseTexture = m.Texture("noiseTexture")
    let noiseSampler = m.Sampler("noiseSampler")

    let pi2 = f 6.28318530718

    // break the seamless-tiling sample grid: add a sub-texel sine jitter
    let uvSmooth =
        m.Fn("uvSmooth", CType.vec2, [ CType.vec2, "uv"; CType.vec2, "res" ], fun [ uv; res ] ->
            let s = vec2E (sin (x uv * x res * pi2)) (sin (y uv * y res * pi2))
            m.Ret (uv + (f 0.6 * s / pi2 / res)))

    let getRand =
        m.Fn("getRand", CType.vec4, [ CType.vec2, "pos" ], fun [ pos ] ->
            let uv = uvSmooth [ pos / noiseSize; noiseSize ]
            m.Ret (sampleLevel noiseTexture noiseSampler uv (f 0.0)))

    /// Hatch value for a 2D projection of the surface at a given luminance.
    /// The loop bound is chosen so the executed count is fixed (lum is uniform
    /// across the loop), matching the host's reasoning.
    let texh =
        m.Fn("texh", CType.f32, [ CType.vec2, "p"; CType.f32, "lum" ], fun [ p; lum ] ->
            let sq = m.Declare("sq", sqrt (x resolution / f 300.0))
            let r =
                m.Declare("r",
                    getRand [ p * f 1.2 / sq ]
                    - getRand [ p * f 1.2 / sq + vec2E (f 1.0) (f -1.0) * f 1.5 ])
            let t = m.Declare("t", (f 1.0 - lum) * f 5.0)
            let nIter =
                m.Declare("nIter",
                    condE (lt t (f 2.0)) (i 3) (condE (lt t (f 3.0)) (i 4) (i 5)))
            let hatch = m.Declare("hatch", f 0.0)
            let hatch2 = m.Declare("hatch2", f 0.0)
            // loop-body scratch variables must be declared outside the loop
            // (entry-scoped Declare) and assigned inside it
            let fi = m.Declare("fi", f 0.0)
            let ang = m.Declare("ang", f 0.0)
            let c0 = m.Declare("c0", v2all 0.0)
            let c1 = m.Declare("c1", v2all 0.0)
            let pp = m.Declare("pp", v2all 0.0)
            let mp = m.Declare("mp", v2all 0.0)
            let uvh = m.Declare("uvh", v2all 0.0)
            let rh = m.Declare("rh", vec4E (f 0.0) (f 0.0) (f 0.0) (f 0.0))
            let term = m.Declare("term", f 0.0)
            m.Add(
                m.ForVar("i", i 0, nIter - i 1, fun iv ->
                    m.Seq [
                        m.Assign(fi, toF32 iv)
                        m.Assign(ang, f -0.5 - f 0.08 * fi * fi)
                        m.Assign(c0, vec2E (cos ang) (cos (ang - f 1.6)))
                        m.Assign(c1, vec2E (- (y c0)) (x c0))
                        m.Assign(pp, p / sq)
                        m.Assign(mp, vec2E (x c0 * x pp + x c1 * y pp) (y c0 * x pp + y c1 * y pp))
                        m.Assign(uvh, mp * vec2E (f 0.05) (f 1.0) * f 1.3)
                        m.Assign(rh, getRand [ uvh + vec2E (sin (y uvh)) (f 0.0) ])
                        m.Assign(term,
                            f 1.0 - smoothstep (f 0.5) (f 1.5) (x rh + lum) - f 0.3 * abs (z r))
                        m.Assign(hatch, hatch + term)
                        m.Assign(hatch2, maxE hatch2 term)
                    ]))
            m.Ret (f 1.0 - clamp (f 0.0) (f 1.0) (lerp (f 0.5) (hatch / toF32 nIter) hatch2)))

    /// Blend the three axis-projected hatch values weighted by the normal.
    let texcube =
        m.Fn("texcube", CType.f32,
            [ CType.vec3, "p"; CType.vec3, "n"; CType.f32, "lum"; CType.f32, "a" ],
            fun [ p; n; lum; a ] ->
                let s = sin a
                let c = cos a
                let rz = vec2E (c * z p + s * x p) (-s * z p + c * x p)
                let rxy = vec2E (c * x p + s * y p) (-s * x p + c * y p)
                let v =
                    vec3E (texh [ vec2E (y p) (z p); lum ]) (texh [ rz; lum ]) (texh [ rxy; lum ])
                m.Ret (dot v (vec3E (x n * x n) (y n * y n) (z n * z n))))

    m.Entry("vs_main", fun () ->
        let nrm = m.Input("Nrm", CType.vec3)
        let pos = m.Input("Pos", CType.vec3)
        let vp = m.Declare("vp", view * vec4E (x pos) (y pos) (z pos) (f 1.0))
        m.WriteOut("Nrm", CType.vec3, xyz (view * vec4E (x nrm) (y nrm) (z nrm) (f 0.0)))
        m.WriteOut("Positions", CType.vec4, proj * vp)
        m.WriteOut("ViewPos", CType.vec3, xyz vp)
    )

    m.Entry("fs_main", fun () ->
        let nrm = m.Input("Nrm", CType.vec3)
        let vpos = m.Input("ViewPos", CType.vec3)

        let n = m.Declare("n", normalize nrm)
        let upV = m.Declare("upV", normalize (xyz (view * vec4E (f 0.0) (f 1.0) (f 0.0) (f 0.0))))
        let lV = m.Declare("lV", normalize (xyz (view * vec4E (x lightDir) (y lightDir) (z lightDir) (f 0.0))))

        // hemisphere + directional diffuse (three.js MeshStandardMaterial)
        let ndl = m.Declare("ndl", maxE (f 0.0) (dot n lV))
        let w = m.Declare("w", f 0.5 * dot n upV + f 0.5)
        let hemi = m.Declare("hemi", lerp w groundColor skyColor * hemiI)
        let dir = m.Declare("dir", vec3E (ndl * dirI) (ndl * dirI) (ndl * dirI))
        let lit = m.Declare("lit", (hemi + dir) * f 0.06869126856327057 * exposure)
        let luma = m.Declare("luma", dot lit lumaW)
        let lum = m.Declare("lum", f 3.0 * luma)

        let line =
            m.Declare("line", texcube [ scale * vpos; n; lum; f 0.39269909262657166 ])
        m.WriteOut("Colors", CType.vec4, vec4E line line line (f 1.0))
    )

    m.Build()

// ------------------------------------------------------------------
// normal buffer: view-space normal remapped to [0,1]
// ------------------------------------------------------------------

let buildNormal () : CModule =
    let m = Shader("normal")

    let proj = m.Uniform("proj", CType.mat44)
    let view = m.Uniform("view", CType.mat44)

    m.Entry("vs_main", fun () ->
        let nrm = m.Input("Nrm", CType.vec3)
        let pos = m.Input("Pos", CType.vec3)
        let vp = m.Declare("vp", view * vec4E (x pos) (y pos) (z pos) (f 1.0))
        m.WriteOut("Nrm", CType.vec3, xyz (view * vec4E (x nrm) (y nrm) (z nrm) (f 0.0)))
        m.WriteOut("Positions", CType.vec4, proj * vp)
    )

    m.Entry("fs_main", fun () ->
        let nrm = m.Input("Nrm", CType.vec3)
        let n = m.Declare("n", normalize nrm)
        let c = m.Declare("c", n * f 0.5 + v3all 0.5)
        m.WriteOut("Colors", CType.vec4, vec4E (x c) (y c) (z c) (f 1.0))
    )

    m.Build()

// ------------------------------------------------------------------
// post: fullscreen sobel outline over the hatch + normal buffers
// ------------------------------------------------------------------

let buildPost () : CModule =
    let m = Shader("post")

    let outline = m.Uniform("outline", CType.f32)
    let texelSize = m.Uniform("texelSize", CType.vec2)

    let diffuseTexture = m.Texture("diffuseTexture")
    let normalsTexture = m.Texture("normalsTexture")
    let diffuseSampler = m.Sampler("diffuseSampler")
    let normalsSampler = m.Sampler("normalsSampler")

    let luma =
        m.Fn("luma", CType.f32, [ CType.vec3, "c" ], fun [ c ] -> m.Ret (dot c lumaW))

    let nval =
        m.Fn("nval", CType.f32, [ CType.vec2, "uv" ], fun [ uv ] ->
            m.Ret (luma [ xyz (sampleLevel normalsTexture normalsSampler uv (f 0.0)) ]))

    m.Entry("vs_main", fun () ->
        let id = m.Input("VertexId", CType.u32)
        let p =
            m.Declare("p",
                condE (eq id (u 0u))
                    (vec2E (f -1.0) (f -1.0))
                    (condE (eq id (u 1u))
                        (vec2E (f 3.0) (f -1.0))
                        (vec2E (f -1.0) (f 3.0))))
        m.WriteOut("Positions", CType.vec4, vec4E (x p) (y p) (f 0.0) (f 1.0))
        m.WriteOut("Uv", CType.vec2, vec2E (x p * f 0.5 + f 0.5) (f 0.5 - y p * f 0.5))
    )

    m.Entry("fs_main", fun () ->
        let uv = m.Input("Uv", CType.vec2)

        let texel = m.Declare("texel", texelSize)
        let s00 = m.Declare("s00", nval [ uv + texel * vec2E (f -1.0) (f -1.0) ])
        let s10 = m.Declare("s10", nval [ uv + texel * vec2E (f 0.0) (f -1.0) ])
        let s20 = m.Declare("s20", nval [ uv + texel * vec2E (f 1.0) (f -1.0) ])
        let s01 = m.Declare("s01", nval [ uv + texel * vec2E (f -1.0) (f 0.0) ])
        let s21 = m.Declare("s21", nval [ uv + texel * vec2E (f 1.0) (f 0.0) ])
        let s02 = m.Declare("s02", nval [ uv + texel * vec2E (f -1.0) (f 1.0) ])
        let s12 = m.Declare("s12", nval [ uv + texel * vec2E (f 0.0) (f 1.0) ])
        let s22 = m.Declare("s22", nval [ uv + texel * vec2E (f 1.0) (f 1.0) ])
        let gx = m.Declare("gx", (s20 + f 2.0 * s21 + s22) - (s00 + f 2.0 * s01 + s02))
        let gy = m.Declare("gy", (s02 + f 2.0 * s12 + s22) - (s00 + f 2.0 * s10 + s20))
        // The offscreen colour/normal targets are supersampled 2x; a per-texel
        // gradient is ~4x smaller in squared magnitude, so compensate before
        // the linear downsample keeps the outline width and softens the edge.
        let g = m.Declare("g", (gx * gx + gy * gy) * f 4.0)
        let edge = m.Declare("edge", smoothstep (f 0.0) (f 0.03) g * outline)
        let baseCol = m.Declare("baseCol", xyz (sampleLevel diffuseTexture diffuseSampler uv (f 0.0)))
        let lineColor = m.Declare("lineColor", vec3E (f 0.32) (f 0.12) (f 0.2))
        let out3 = m.Declare("out3", lerp edge baseCol lineColor)
        m.WriteOut("Colors", CType.vec4, vec4E (x out3) (y out3) (z out3) (f 1.0))
    )

    m.Build()
