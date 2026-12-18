namespace ShaderGen

open Aardvark.Base
open FShade

/// F# port of the cross-hatch pencil material from the three.js
/// `flower-scale-relativity` project (see `crossHatchMaterial.ts`).
///
/// The final look is a luminance-driven 3D cross-hatch sampled from a noise
/// texture: bright, lit areas stay white; shadowed areas fill with hatch lines.
///
/// Fidelity notes vs. the original:
///  * The hatch is evaluated in **view space** (`modelViewMatrix * position` and
///    the view-space normal), exactly like the three.js shader.
///  * `texh` uses `SampleLevel(..., 0)` (→ `textureSampleLevel` in WGSL) to match
///    the original `textureLod(..., 0)` and stay valid under non-uniform control
///    flow (the loop bound depends on per-fragment luminance).
///  * Lighting is the hemisphere + directional diffuse term of three.js's
///    `MeshStandardMaterial` (albedo 0x808080, hemi 16, dir 12). The three.js
///    composer renders the scene into a render target, which disables tone
///    mapping and output colour conversion, so the luminance driving the hatch
///    is taken from the linear lit colour (scaled by `exposure` for calibration).
module Flower =

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj
        member x.resolution : V2f = uniform?Globals?resolution
        member x.noiseSize : V2f = uniform?Globals?noiseSize
        member x.scale : float32 = uniform?Globals?scale
        member x.exposure : float32 = uniform?Globals?exposure
        member x.lightDir : V3f = uniform?Globals?lightDir
        member x.skyColor : V3f = uniform?Globals?skyColor
        member x.groundColor : V3f = uniform?Globals?groundColor
        member x.hemiI : float32 = uniform?Globals?hemiI
        member x.dirI : float32 = uniform?Globals?dirI

    /// Repeating noise texture (assets/noise1.png, 256×256).
    let noise =
        sampler2d {
            texture uniform?NoiseTexture
            filter Filter.MinMagLinear
            addressU WrapMode.Wrap
            addressV WrapMode.Wrap
        }

    [<ReflectedDefinition>]
    let uvSmooth (uv : V2f) (res : V2f) =
        let pi2 = 6.28318530718f
        let s = V2f(sin (uv.X * res.X * pi2), sin (uv.Y * res.Y * pi2))
        uv + 0.6f * s / pi2 / res

    [<ReflectedDefinition>]
    let getRand (pos : V2f) =
        let tres = uniform.noiseSize
        // textureLod(..., 0): explicit level keeps this legal in non-uniform flow.
        noise.SampleLevel(uvSmooth (pos / tres) tres, 0.0f)

    /// Hatch value for a 2D projection of the surface at a given luminance.
    [<ReflectedDefinition>]
    let texh (p : V2f) (lum : float32) =
        let sc = uniform.resolution.X / 300.0f
        let sq = sqrt sc
        let r =
            getRand (p * 1.2f / sq)
            - getRand (p * 1.2f / sq + V2f(1.0f, -1.0f) * 1.5f)

        // The original breaks out of the loop once `i > (1 - lum) * 5 && i >= 2`.
        // `lum` is constant across the loop, so the executed count is fixed:
        let t = (1.0f - lum) * 5.0f
        let nIter = if t < 2.0f then 3 elif t < 3.0f then 4 else 5

        let mutable hatch = 0.0f
        let mutable hatch2 = 0.0f

        for i in 0 .. nIter - 1 do
            let fi = float32 i
            let ang = -0.5f - 0.08f * fi * fi
            // mat2(CS(ang), N(CS(ang))) * p  (columns c0, c1)
            let c0 = V2f(cos ang, cos (ang - 1.6f))
            let c1 = V2f(-c0.Y, c0.X)
            let pp = p / sq
            let mp = V2f(c0.X * pp.X + c1.X * pp.Y, c0.Y * pp.X + c1.Y * pp.Y)
            let uvh = mp * V2f(0.05f, 1.0f) * 1.3f
            let rh = getRand (uvh + V2f(sin uvh.Y, 0.0f))
            let term =
                1.0f - Fun.Smoothstep(rh.X + lum, 0.5f, 1.5f) - 0.3f * abs r.Z
            hatch <- hatch + term
            hatch2 <- max hatch2 term

        let s = float32 nIter
        1.0f - clamp 0.0f 1.0f (Fun.Lerp(0.5f, hatch / s, hatch2))

    /// Blend the three axis-projected hatch values weighted by the normal.
    [<ReflectedDefinition>]
    let texcube (p : V3f) (n : V3f) (lum : float32) (a : float32) =
        let s = sin a
        let c = cos a
        // rot = mat2(c, -s, s, c)
        let rz = V2f(c * p.Z + s * p.X, -s * p.Z + c * p.X)
        let rxy = V2f(c * p.X + s * p.Y, -s * p.X + c * p.Y)
        let v =
            V3f(
                texh (V2f(p.Y, p.Z)) lum,
                texh rz lum,
                texh rxy lum
            )
        Vec.dot v (V3f(n.X * n.X, n.Y * n.Y, n.Z * n.Z))

    // -- stages ---------------------------------------------------------------

    type FlowerVertex =
        {
            [<Semantic("Pos")>] p : V3f
            [<Semantic("Nrm")>] n : V3f
        }

    type FlowerVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("ViewPos")>] vpos : V3f
            [<Semantic("Nrm")>] nrm : V3f
        }

    let vertexShader (v : FlowerVertex) =
        vertex {
            let vp = uniform.view * V4f(v.p, 1.0f)
            let vn = uniform.view * V4f(v.n, 0.0f)
            return {
                clip = uniform.proj * vp
                vpos = vp.XYZ
                nrm = vn.XYZ
            }
        }

    let fragmentShader (v : FlowerVarying) =
        fragment {
            let n = Vec.normalize v.nrm
            // Light directions live in view space (three.js transforms them too).
            let upV = Vec.normalize (uniform.view * V4f(0.0f, 1.0f, 0.0f, 0.0f)).XYZ
            let lV = Vec.normalize (uniform.view * V4f(uniform.lightDir, 0.0f)).XYZ

            // Hemisphere + directional diffuse (three.js MeshStandardMaterial).
            let ndl = max 0.0f (Vec.dot n lV)
            let w = 0.5f * Vec.dot n upV + 0.5f
            let hemi = Fun.Lerp(w, uniform.groundColor, uniform.skyColor) * uniform.hemiI
            let dir = V3f(ndl * uniform.dirI)
            let albedo = 0.2158f // linear luminance of 0x808080
            let lit = (hemi + dir) * (albedo / 3.14159265f) * uniform.exposure
            let luma = Vec.dot lit (V3f(0.299f, 0.587f, 0.114f))
            let lum = 3.0f * luma

            let line = texcube (uniform.scale * v.vpos) n lum (6.28318530718f / 16.0f)
            return V4f(line, line, line, 1.0f)
        }
