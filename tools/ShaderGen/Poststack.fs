namespace ShaderGen

open Aardvark.Base
open FShade

/// Post-processing rack for the ray tracer.
///
/// Twelve fragment effects share one input texture and one `Post` uniform
/// scope. `Effect.compose` fuses any prefix of the rack into a single
/// `fs_main` (the fused mode); the same effect functions are also emitted one
/// per module so the host can run a hand-rolled ping-pong chain for
/// comparison.
///
/// Spatial effects (pixelate, bloom, fov, bokeh, chromatic aberration) sample
/// the *input* texture. In the fused chain that is the source HDR image; in
/// the ping-pong chain it is the previous pass. This is the fundamental
/// trade-off the demo visualises. `fov`, `bokeh` and `chroma` add the local
/// difference of their resample to the current colour, so upstream effects
/// survive the fused chain.
module Poststack =

    // ------------------------------------------------------------------
    // Uniforms, input texture, fullscreen triangle
    // ------------------------------------------------------------------

    type UniformScope with
        member x.pixelSize : float32 = uniform?Post?pixelSize
        member x.brush : float32 = uniform?Post?brush
        member x.brushLength : float32 = uniform?Post?brushLength
        member x.brushRough : float32 = uniform?Post?brushRough
        member x.bloomThreshold : float32 = uniform?Post?bloomThreshold
        member x.bloomIntensity : float32 = uniform?Post?bloomIntensity
        member x.saturation : float32 = uniform?Post?saturation
        member x.contrast : float32 = uniform?Post?contrast
        member x.exposure : float32 = uniform?Post?exposure
        member x.aberration : float32 = uniform?Post?aberration
        member x.fovWarp : float32 = uniform?Post?fovWarp
        member x.bokehRadius : float32 = uniform?Post?bokehRadius
        member x.bokehHighlights : float32 = uniform?Post?bokehHighlights
        member x.cellBands : float32 = uniform?Post?cellBands
        member x.cellEdge : float32 = uniform?Post?cellEdge
        member x.cellOutline : float32 = uniform?Post?cellOutline
        member x.scanline : float32 = uniform?Post?scanline
        member x.vignette : float32 = uniform?Post?vignette
        member x.grain : float32 = uniform?Post?grain
        member x.dither : float32 = uniform?Post?dither
        member x.time : float32 = uniform?Post?time
        member x.resolution : V2f = uniform?Post?resolution
        member x.texelSize : V2f = uniform?Post?texelSize

    /// The HDR scene colour. In the ping-pong mode this is the previous pass.
    let input =
        sampler2d {
            texture uniform?InputTexture
            filter Filter.MinMagLinear
            addressU WrapMode.Clamp
            addressV WrapMode.Clamp
        }

    type PostVertex =
        {
            [<VertexId>] id : int
        }

    type PostVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("UV")>] uv : V2f
        }

    let vertexShader (v : PostVertex) =
        vertex {
            let p =
                match v.id with
                | 0 -> V2f(-1.0f, -1.0f)
                | 1 -> V2f(3.0f, -1.0f)
                | _ -> V2f(-1.0f, 3.0f)

            return {
                clip = V4f(p, 0.0f, 1.0f)
                uv = V2f(p.X * 0.5f + 0.5f, 0.5f - p.Y * 0.5f)
            }
        }

    /// Fragment record threaded through the chain: the current colour and the
    /// screen UV that spatial effects need.
    type Pixel =
        {
            [<Semantic("Colors")>] color : V4f
            [<Semantic("UV")>] uv : V2f
        }

    /// Chain head: sample the scene texture into the `Colors` semantic.
    let source (v : PostVarying) =
        fragment {
            return { color = input.SampleLevel(v.uv, 0.0f); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------------

    [<ReflectedDefinition>]
    let private luma (c : V3f) =
        Vec.dot c (V3f(0.299f, 0.587f, 0.114f))

    [<ReflectedDefinition>]
    let private hash2 (p : V2f) =
        Fun.Frac(sin (Vec.dot p (V2f(12.9898f, 78.233f))) * 43758.5453f)

    /// Bilinear value noise, used for the brush direction field and for the
    /// rough cell boundaries.
    [<ReflectedDefinition>]
    let private vnoise2 (p : V2f) =
        let i = Fun.Floor p
        let f = p - i
        let w = f * f * (V2f(3.0f) - 2.0f * f)
        let n00 = hash2 i
        let n10 = hash2 (i + V2f(1.0f, 0.0f))
        let n01 = hash2 (i + V2f(0.0f, 1.0f))
        let n11 = hash2 (i + V2f(1.0f, 1.0f))
        let x0 = Fun.Lerp(w.X, n00, n10)
        let x1 = Fun.Lerp(w.X, n01, n11)
        Fun.Lerp(w.Y, x0, x1)

    [<ReflectedDefinition>]
    let private bright (threshold : float32) (c : V4f) =
        if luma c.XYZ > threshold then c else V4f.Zero

    // ------------------------------------------------------------------
    // 1. Pixelate / brush — spatial
    // ------------------------------------------------------------------

    let pixelate (v : Pixel) =
        fragment {
            let n = max 1.0f uniform.pixelSize
            let brush = clamp 0.0f 1.0f uniform.brush
            let p = v.uv * n
            // Stroke direction from a smooth noise field: neighbouring cells
            // share it, so their dabs chain into one stroke. At brush = 0 the
            // angle is zero, the cells stay square and the effect reduces
            // exactly to the plain pixelate.
            let ang = brush * 6.2831853f * vnoise2 (p * 0.16f)
            let dir = V2f(cos ang, sin ang)
            let perp = V2f(-dir.Y, dir.X)
            // Cells are elongated along the stroke by `brushLength`.
            let elong = 1.0f + brush * (max 1.0f uniform.brushLength - 1.0f)
            // Wavy stroke sides and ragged ends: warp both cell coordinates
            // with higher-frequency noise before quantising.
            let rough = brush * uniform.brushRough
            let side = rough * (vnoise2 (p * 0.6f) - 0.5f)
            let ends = rough * (vnoise2 (p * 0.5f + V2f(17.0f, 31.0f)) - 0.5f)
            let t = Vec.dot p dir + ends * 1.5f
            let s = Vec.dot p perp + side * 2.0f
            let ct = Fun.Floor(t / elong)
            let cs = Fun.Floor s
            // Per-cell jitter along the stroke, so dabs of one stroke differ.
            let j = hash2 (V2f(ct, cs)) - 0.5f
            let centre =
                dir * ((ct + 0.5f + j * brush * 0.35f) * elong)
                + perp * (cs + 0.5f)
            return { color = input.SampleLevel(centre / n, 0.0f); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 2. Bloom — spatial (9-tap bright-pass blur)
    // ------------------------------------------------------------------

    let bloom (v : Pixel) =
        fragment {
            let t = uniform.texelSize * 2.0f
            let threshold = uniform.bloomThreshold
            let intensity = uniform.bloomIntensity

            let s =
                bright threshold (input.SampleLevel(v.uv, 0.0f)) * 0.25f
                + bright threshold (input.SampleLevel(v.uv + V2f(t.X, 0.0f), 0.0f)) * 0.125f
                + bright threshold (input.SampleLevel(v.uv - V2f(t.X, 0.0f), 0.0f)) * 0.125f
                + bright threshold (input.SampleLevel(v.uv + V2f(0.0f, t.Y), 0.0f)) * 0.125f
                + bright threshold (input.SampleLevel(v.uv - V2f(0.0f, t.Y), 0.0f)) * 0.125f
                + bright threshold (input.SampleLevel(v.uv + V2f(t.X, t.Y), 0.0f)) * 0.0625f
                + bright threshold (input.SampleLevel(v.uv + V2f(-t.X, t.Y), 0.0f)) * 0.0625f
                + bright threshold (input.SampleLevel(v.uv + V2f(t.X, -t.Y), 0.0f)) * 0.0625f
                + bright threshold (input.SampleLevel(v.uv + V2f(-t.X, -t.Y), 0.0f)) * 0.0625f

            return { color = v.color + s * intensity; uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 3. FOV / lens warp — spatial
    // ------------------------------------------------------------------

    let fov (v : Pixel) =
        fragment {
            let d = v.uv - V2f(0.5f)
            let r2 = Vec.dot d d
            // Positive warp widens the field of view: the output pixel at
            // radius r samples the source at r * (1 + k r²).
            let warped = V2f(0.5f) + d * (1.0f + uniform.fovWarp * r2 * 4.0f)
            let inside =
                if warped.X < 0.0f || warped.X > 1.0f || warped.Y < 0.0f || warped.Y > 1.0f then 0.0f
                else 1.0f
            let center = input.SampleLevel(v.uv, 0.0f)
            let moved = input.SampleLevel(warped, 0.0f)
            // Apply the warp as a local difference so upstream effects stay in
            // the fused chain. In ping-pong mode `v.color` is the centre
            // sample, so this reduces to the resample itself.
            return { color = v.color + (moved - center) * inside; uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 4. Bokeh — spatial (12-tap bright-weighted disc blur)
    // ------------------------------------------------------------------

    let bokeh (v : Pixel) =
        fragment {
            let radius = uniform.bokehRadius
            let t = uniform.texelSize
            let center = input.SampleLevel(v.uv, 0.0f)
            let mutable acc = V3f.Zero
            let mutable wsum = 0.0f
            // Two rings of six taps; bright samples weigh more, which is what
            // turns highlights into discs instead of an even box blur.
            for i in 0 .. 11 do
                let a = 6.2831853f * float32 i / 12.0f
                let ring = if i % 2 = 0 then 1.0f else 0.55f
                let off = V2f(cos a, sin a) * t * (radius * ring)
                let s = input.SampleLevel(v.uv + off, 0.0f)
                let w = 1.0f + uniform.bokehHighlights * luma s.XYZ
                acc <- acc + s.XYZ * w
                wsum <- wsum + w
            let blurred = acc / wsum
            // Difference form: preserves upstream effects in the fused chain
            // and reduces to the blur itself in ping-pong mode.
            return { color = V4f(v.color.XYZ + (blurred - center.XYZ), v.color.W); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 5. Colour grade — pointwise
    // ------------------------------------------------------------------

    let grade (v : Pixel) =
        fragment {
            let c = v.color
            let l = luma c.XYZ
            let s = Fun.Lerp(uniform.saturation, c.XYZ, V3f(l))
            let g = (s - V3f(0.5f)) * uniform.contrast + V3f(0.5f)
            return { color = V4f(g, c.W); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 6. Tone map — pointwise (ACES-ish filmic curve)
    // ------------------------------------------------------------------

    let tonemap (v : Pixel) =
        fragment {
            let e = exp2 uniform.exposure
            let x = v.color.XYZ * e
            let filmic =
                x * (2.51f * x + 0.03f)
                / (x * (2.43f * x + 0.59f) + 0.14f)
            // The canvas is an 8-bit sRGB target: encode the display-referred
            // result the same way the standalone ray tracer does.
            let encoded = V3f(sqrt filmic.X, sqrt filmic.Y, sqrt filmic.Z)
            return { color = V4f(encoded, v.color.W); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 7. Cell shading — posterised luminance + Sobel-style outline
    // ------------------------------------------------------------------

    let cellshading (v : Pixel) =
        fragment {
            let bands = max 2.0f uniform.cellBands
            let c = v.color.XYZ
            let l = luma c
            let q = (Fun.Floor(l * bands) + 0.5f) / bands
            let scale = if l > 1.0e-4f then min 8.0f (q / l) else 1.0f
            // Relative luminance gradient of the input: scale-invariant, so it
            // works on HDR and on tone-mapped input alike.
            let t = uniform.texelSize
            let l0 = luma (input.SampleLevel(v.uv, 0.0f).XYZ)
            let lx = luma (input.SampleLevel(v.uv + V2f(t.X, 0.0f), 0.0f).XYZ)
            let ly = luma (input.SampleLevel(v.uv + V2f(0.0f, t.Y), 0.0f).XYZ)
            let gx = lx - l0
            let gy = ly - l0
            let g = sqrt (gx * gx + gy * gy) / (0.1f + abs l0)
            let edge = Fun.Smoothstep(g, uniform.cellEdge, uniform.cellEdge * 2.5f)
            let shade = 1.0f - uniform.cellOutline * edge
            return { color = V4f(c * scale * shade, v.color.W); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 8. Chromatic aberration — spatial
    // ------------------------------------------------------------------

    let chroma (v : Pixel) =
        fragment {
            let d = (v.uv - V2f(0.5f)) * uniform.aberration * 0.01f
            // Apply the channel offsets relative to the centre sample so that
            // upstream effects (grade, tone map, bloom) survive the fused chain.
            // In ping-pong mode `v.color` is the centre sample, so this is the
            // same as resampling the previous pass.
            let center = input.SampleLevel(v.uv, 0.0f)
            let dr = input.SampleLevel(v.uv + d, 0.0f).X - center.X
            let db = input.SampleLevel(v.uv - d, 0.0f).Z - center.Z
            return { color = V4f(v.color.X + dr, v.color.Y, v.color.Z + db, v.color.W); uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 9. Scanlines — pointwise
    // ------------------------------------------------------------------

    let scanlines (v : Pixel) =
        fragment {
            let y = v.uv.Y * uniform.resolution.Y
            let line = 0.5f + 0.5f * cos (y * 3.14159265f)
            let f = 1.0f - uniform.scanline * (1.0f - line) * 0.5f
            return { color = v.color * f; uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 10. Vignette — pointwise
    // ------------------------------------------------------------------

    let vignette (v : Pixel) =
        fragment {
            let d = v.uv - V2f(0.5f)
            let r = sqrt (Vec.dot d d)
            let f = 1.0f - uniform.vignette * Fun.Smoothstep(r, 0.3f, 0.75f)
            return { color = v.color * f; uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 11. Film grain — pointwise, animated
    // ------------------------------------------------------------------

    let grain (v : Pixel) =
        fragment {
            let p =
                v.uv * uniform.resolution
                + V2f(uniform.time * 37.0f, uniform.time * 17.0f)
            let n = hash2 p
            let f = 1.0f + uniform.grain * (n - 0.5f) * 0.5f
            return { color = v.color * f; uv = v.uv }
        }

    // ------------------------------------------------------------------
    // 12. Ordered dither — pointwise (2x2 Bayer, enough to break banding)
    // ------------------------------------------------------------------

    let dither (v : Pixel) =
        fragment {
            let px = v.uv * uniform.resolution
            let bx = if Fun.Frac(px.X * 0.5f) < 0.5f then 0.0f else 1.0f
            let by = if Fun.Frac(px.Y * 0.5f) < 0.5f then 0.0f else 1.0f
            let b = (bx + 2.0f * by + 0.5f) / 4.0f - 0.5f
            let q = uniform.dither / 255.0f
            let c = v.color.XYZ + V3f(b * q)
            return { color = V4f(c, v.color.W); uv = v.uv }
        }

    /// The effect rack, in chain order. The host can reorder the first two
    /// entries to demonstrate order semantics.
    let rack =
        [
            "pixelate", pixelate
            "bloom", bloom
            "fov", fov
            "bokeh", bokeh
            "grade", grade
            "tonemap", tonemap
            "cellshading", cellshading
            "chroma", chroma
            "scanlines", scanlines
            "vignette", vignette
            "grain", grain
            "dither", dither
        ]
