namespace ShaderGen

open Aardvark.Base
open FShade

/// F# port of the hand-written WGSL water-surface shader from `samples/OceanCube.fs`.
/// The math is kept expression-for-expression so the generated shader renders
/// identically to the original.
module Surface =

    [<Literal>]
    let BOXH = 3.0f

    [<Literal>]
    let SURFY = 1.30f

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj
        member x.camPos : V3f = uniform?Globals?camPos
        member x.time : float32 = uniform?Globals?time
        member x.lightDir : V3f = uniform?Globals?lightDir
        member x.waveAmp : float32 = uniform?Globals?waveAmp
        member x.waveSpeed : float32 = uniform?Globals?waveSpeed

    // -- value noise (same constants as the hand-written shader) --------------

    [<ReflectedDefinition>]
    let h21 (p : V2f) =
        let q = Fun.Frac (p * V2f(269.5f, 183.3f))
        Fun.Frac ((q.X + q.Y) * q.X * q.Y * 43758.5453f)

    [<ReflectedDefinition>]
    let vnoise (p : V2f) =
        let i = Fun.Floor p
        let f = Fun.Frac p
        let w = f * f * (V2f(3.0f) - 2.0f * f)
        let a = Fun.Lerp(w.X, h21 i, h21 (i + V2f(1.0f, 0.0f)))
        let b = Fun.Lerp(w.X, h21 (i + V2f(0.0f, 1.0f)), h21 (i + V2f(1.0f, 1.0f)))
        Fun.Lerp(w.Y, a, b)

    // Amplitude fades to zero at the box walls so the surface meets the glass
    // rim instead of spilling over it.
    [<ReflectedDefinition>]
    let edgeFade (p : V2f) =
        let e = min (BOXH - abs p.X) (BOXH - abs p.Y)
        Fun.Smoothstep(e, 0.0f, 0.40f)

    /// Low-frequency domain warp that bends the crests.
    [<ReflectedDefinition>]
    let surfWarp (p : V2f) (t : float32) =
        let tw = t * 0.12f
        V2f(
            vnoise (p * 0.30f + V2f(tw, 0.0f)),
            vnoise (p * 0.30f + V2f(0.0f, tw) + V2f(3.1f, 7.7f))
        ) - V2f(0.5f)

    /// Eight incommensurate sine components (no common wavelength, so no
    /// interference lattice) plus a slow amplitude modulation.
    [<ReflectedDefinition>]
    let wh (p : V2f) (t : float32) (amp : float32) =
        let q = p + surfWarp p t * 1.9f

        let h =
            sin (Vec.dot q (V2f(0.943f, 0.333f)) * 1.6f + t * 1.10f) * 0.55f +
            sin (Vec.dot q (V2f(-0.514f, 0.857f)) * 2.3f + t * 1.45f) * 0.30f +
            sin (Vec.dot q (V2f(0.371f, -0.929f)) * 3.1f + t * 1.90f) * 0.13f +
            sin (Vec.dot q (V2f(-0.958f, -0.287f)) * 4.3f + t * 2.35f) * 0.06f +
            sin (Vec.dot q (V2f(0.600f, -0.800f)) * 5.9f + t * 2.85f) * 0.040f +
            sin (Vec.dot q (V2f(-0.208f, 0.978f)) * 7.3f + t * 3.30f) * 0.028f +
            sin (Vec.dot q (V2f(0.766f, 0.643f)) * 9.1f + t * 3.95f) * 0.018f +
            sin (Vec.dot q (V2f(-0.849f, 0.528f)) * 12.7f + t * 4.60f) * 0.011f

        let swell = 0.72f + 0.56f * vnoise (p * 0.55f + V2f(t * 0.06f, t * 0.04f))
        h * swell * amp * edgeFade p

    /// Normals come from finite differences of the same height function, so
    /// they always match the displaced geometry.
    [<ReflectedDefinition>]
    let wgrad (p : V2f) (t : float32) (amp : float32) =
        let e = 0.02f
        let h0 = wh p t amp
        V2f(
            wh (p + V2f(e, 0.0f)) t amp - h0,
            wh (p + V2f(0.0f, e)) t amp - h0
        ) / e

    // -- stages ---------------------------------------------------------------

    type SurfaceVertex =
        {
            [<Semantic("GridPos")>] p : V2f
        }

    type SurfaceVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("World")>] world : V3f
        }

    let vertexShader (v : SurfaceVertex) =
        vertex {
            let t = uniform.time * uniform.waveSpeed
            let p = v.p
            let w = V3f(p.X, SURFY + wh p t uniform.waveAmp, p.Y)

            return {
                clip = uniform.proj * (uniform.view * V4f(w, 1.0f))
                world = w
            }
        }

    let fragmentShader (v : SurfaceVarying) =
        fragment {
            let t = uniform.time * uniform.waveSpeed
            let g = wgrad (V2f(v.world.X, v.world.Z)) t uniform.waveAmp
            let n = Vec.normalize (V3f(-g.X, 1.0f, -g.Y))
            let viewDir = Vec.normalize (uniform.camPos - v.world)
            let lightDir = Vec.normalize uniform.lightDir

            // Sky reflection: gradient by elevation + sun disc and its halo.
            let r = Vec.Reflect(-viewDir, n)
            let up = clamp 0.0f 1.0f r.Y
            let sky0 =
                Fun.Lerp(
                    Fun.Smoothstep(up, 0.0f, 0.50f),
                    V3f(0.70f, 0.83f, 0.95f),
                    V3f(0.08f, 0.20f, 0.36f)
                )
            let sd = max 0.0f (Vec.dot r lightDir)
            let sky =
                sky0
                + V3f(1.0f, 0.94f, 0.82f)
                  * (Fun.Pow(sd, 400.0f) * 12.0f + Fun.Pow(sd, 24.0f) * 0.25f)

            // Fresnel: near-grazing angles turn the surface into a mirror.
            let fres = Fun.Pow(1.0f - max 0.0f (Vec.dot n viewDir), 3.0f)
            let f = 0.06f + 0.94f * fres

            // Two specular lobes: a tight glint plus a weak broad sheen.
            let h = Vec.normalize (lightDir + viewDir)
            let nh = max 0.0f (Vec.dot n h)
            let spec = Fun.Pow(nh, 500.0f) * 3.0f + Fun.Pow(nh, 60.0f) * 0.25f

            // Dark water body under the reflection.
            let deep = V3f(0.020f, 0.120f, 0.150f)
            let col = Fun.Lerp(f, deep, sky) + V3f(1.0f, 0.97f, 0.90f) * spec
            let alpha = 0.25f + 0.70f * f
            return V4f(col, clamp 0.0f 0.95f alpha)
        }
