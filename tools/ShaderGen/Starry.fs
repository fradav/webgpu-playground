namespace ShaderGen

open Aardvark.Base
open FShade

/// Starry night: a fractal star distribution rendered as a sky.
///
/// The generator samples a number density n(r) ∝ r^(D-3) between the lower
/// transition scale r₀ and the upper one r₁ = min(rMax, horizon), with a
/// log-periodic modulation (1 + a·cos(2π ln(r/r₀)/ln λ)) applied by
/// rejection. The sky brightness is the Olbers integral ∫ n(r) dr: it
/// converges for D < 2, is logarithmic at D = 2 and diverges for D > 2,
/// unless the Big Bang horizon bounds it.
///
/// The turbulence is a K41 swirl (δv ∝ ℓ^(1/3)): three ABC-flow octaves with
/// amplitude ∝ k^(-1/3), applied to the star directions and to the background,
/// which gives the Van Gogh arcs.
module Starry =

    /// One sampled star, read by the render pass (32-byte WGSL struct).
    type Star =
        {
            dir : V3f
            radius : float32
            color : V3f
            lum : float32
        }

    type UniformScope with
        member x.stars : Star[] = uniform?StorageBuffer?stars

        // generator
        member x.count : float32 = uniform?Params?count
        member x.dimension : float32 = uniform?Params?dimension
        member x.rMin : float32 = uniform?Params?rMin
        member x.rMax : float32 = uniform?Params?rMax
        member x.harmonic : float32 = uniform?Params?harmonic
        member x.logLambda : float32 = uniform?Params?logLambda
        member x.seed : float32 = uniform?Params?seed

        // renderer
        member x.view : M44f = uniform?Params?view
        member x.invView : M44f = uniform?Params?invView
        member x.proj : M44f = uniform?Params?proj
        member x.time : float32 = uniform?Params?time
        member x.weight : float32 = uniform?Params?weight
        member x.strength : float32 = uniform?Params?strength
        member x.flux : float32 = uniform?Params?flux
        member x.tanHalfFov : float32 = uniform?Params?tanHalfFov
        member x.aspect : float32 = uniform?Params?aspect
        member x.pixelNdc : V2f = uniform?Params?pixelNdc
        member x.haloGain : float32 = uniform?Params?haloGain
        member x.spinAngle : float32 = uniform?Params?spinAngle

    // ------------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------------

    /// Deterministic float hash of (star index, draw index).
    [<ReflectedDefinition>]
    let private hash (i : int) (k : int) =
        Fun.Frac(sin (float32 i * 12.9898f + float32 k * 78.233f) * 43758.5453f)

    /// Hermite smoothstep.
    [<ReflectedDefinition>]
    let private sstep (a : float32) (b : float32) (x : float32) =
        let t = clamp 0.0f 1.0f ((x - a) / (b - a))
        t * t * (3.0f - 2.0f * t)

    /// One ABC-flow octave, with the radial component removed so the
    /// displacement slides along the sphere. The temporal frequencies are slow
    /// by design: the HUD reads the clock as a time-lapse (1 s ≈ 1 Myr), so a
    /// swirl period of ~80 s is a few tens of Myr of evolution.
    [<ReflectedDefinition>]
    let private octave (d0 : V3f) (freq : float32) (a : float32) (t : float32) =
        let q = d0 * freq + V3f(0.0f, 0.0f, t * 0.0075f)
        let v =
            V3f(
                sin (q.Y * 1.7f + t * 0.0775f) + 0.55f * cos (q.Z * 2.3f - t * 0.0475f),
                sin (q.Z * 1.9f - t * 0.0575f) + 0.55f * cos (q.X * 2.1f + t * 0.0425f),
                sin (q.X * 2.2f + t * 0.0325f) + 0.55f * cos (q.Y * 2.4f - t * 0.0725f)
            )
        (v - d0 * Vec.dot v d0) * a

    /// K41 swirl: amplitudes 1, 2^(-1/3), 2^(-2/3) (δv ∝ ℓ^(1/3)).
    [<ReflectedDefinition>]
    let swirl (d0 : V3f) (t : float32) (amp : float32) =
        let off =
            octave d0 2.0f 1.0f t
            + octave d0 4.0f 0.7937005f t
            + octave d0 8.0f 0.6299605f t
        Vec.normalize (d0 + off * amp)

    /// Rotate a sky direction about a fixed celestial pole. The angle is the
    /// sidereal rotation accumulated on the host, wrapped to [0, 2π) there so
    /// a float32 uniform never loses precision.
    [<ReflectedDefinition>]
    let spinSky (a : float32) (v : V3f) =
        let k = V3f(0.4494f, 0.7990f, 0.3995f)
        let c = cos a
        let s = sin a
        v * c + Vec.cross k v * s + k * (Vec.dot k v) * (1.0f - c)

    [<ReflectedDefinition>]
    let private hash31 (p : V3f) =
        let q0 = Fun.Frac(p * 0.1031f)
        let q = q0 + Vec.dot q0 (V3f(q0.Y, q0.Z, q0.X) + V3f(33.33f))
        Fun.Frac((q.X + q.Y) * q.Z)

    [<ReflectedDefinition>]
    let private vnoise (p : V3f) =
        let i = Fun.Floor p
        let f = p - i
        let w = f * f * (V3f(3.0f) - 2.0f * f)
        let n000 = hash31 i
        let n100 = hash31 (i + V3f(1.0f, 0.0f, 0.0f))
        let n010 = hash31 (i + V3f(0.0f, 1.0f, 0.0f))
        let n110 = hash31 (i + V3f(1.0f, 1.0f, 0.0f))
        let n001 = hash31 (i + V3f(0.0f, 0.0f, 1.0f))
        let n101 = hash31 (i + V3f(1.0f, 0.0f, 1.0f))
        let n011 = hash31 (i + V3f(0.0f, 1.0f, 1.0f))
        let n111 = hash31 (i + V3f(1.0f, 1.0f, 1.0f))
        let x00 = Fun.Lerp(w.X, n000, n100)
        let x10 = Fun.Lerp(w.X, n010, n110)
        let x01 = Fun.Lerp(w.X, n001, n101)
        let x11 = Fun.Lerp(w.X, n011, n111)
        let y0 = Fun.Lerp(w.Z, x00, x01)
        let y1 = Fun.Lerp(w.Z, x10, x11)
        Fun.Lerp(w.Y, y0, y1)

    [<ReflectedDefinition>]
    let private fbm (p : V3f) =
        vnoise p * 0.5f + vnoise (p * 2.03f) * 0.25f + vnoise (p * 4.1209f) * 0.125f

    // ------------------------------------------------------------------
    // Generator (parallel over stars)
    // ------------------------------------------------------------------

    [<LocalSize(X = 64)>]
    let generate () =
        compute {
            let i = getGlobalId().X
            if i < int uniform.count then
                // Radius: p(r) ∝ r^(D-1) with the harmonic modulation applied
                // by rejection (acceptance (1 + a cos)/(1 + a)).
                let lo = uniform.rMin
                let hi = max uniform.rMax (lo * 1.001f)
                let loD = Fun.Pow(lo, uniform.dimension)
                let hiD = Fun.Pow(hi, uniform.dimension)
                let mutable r = hi
                let mutable picked = false
                for k in 0 .. 31 do
                    if not picked then
                        let u = hash i (2 * k)
                        let rk = Fun.Pow(loD + u * (hiD - loD), 1.0f / uniform.dimension)
                        let m =
                            1.0f
                            + uniform.harmonic
                              * cos (6.2831853f * log (rk / lo) / uniform.logLambda)
                        if hash i (2 * k + 1) <= m / (1.0f + uniform.harmonic) then
                            r <- rk
                            picked <- true

                // Isotropic direction.
                let z = 2.0f * hash i 100 - 1.0f
                let phi = 6.2831853f * hash i 101
                let s = sqrt (max 0.0f (1.0f - z * z))
                let dir = V3f(s * cos phi, z, s * sin phi)

                // Stellar colour: orange K/M → white G → blue O/B.
                let t = hash i 102
                let col =
                    if t < 0.55f then
                        Fun.Lerp(t / 0.55f, V3f(1.0f, 0.55f, 0.28f), V3f(1.0f, 0.86f, 0.64f))
                    else
                        Fun.Lerp((t - 0.55f) / 0.45f, V3f(1.0f, 0.86f, 0.64f), V3f(0.68f, 0.79f, 1.0f))

                // Heavy-tailed luminosity, normalised to mean 1.
                let lum = (0.25f + 4.0f * Fun.Pow(hash i 103, 6.0f)) / 0.8214286f

                uniform.stars.[i] <-
                    {
                        dir = dir
                        radius = r
                        color = col
                        lum = lum
                    }
        }

    // ------------------------------------------------------------------
    // Background: unresolved light, swirls, Olbers glow
    // ------------------------------------------------------------------

    type BackgroundVertex =
        {
            [<VertexId>] id : int
        }

    type BackgroundVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Ndc")>] ndc : V2f
        }

    let backgroundVertex (v : BackgroundVertex) =
        vertex {
            let p =
                match v.id with
                | 0 -> V2f(-1.0f, -1.0f)
                | 1 -> V2f(3.0f, -1.0f)
                | _ -> V2f(-1.0f, 3.0f)
            return {
                clip = V4f(p, 0.0f, 1.0f)
                ndc = p
            }
        }

    let backgroundFragment (v : BackgroundVarying) =
        fragment {
            let vdir =
                Vec.normalize(
                    V3f(
                        v.ndc.X * uniform.tanHalfFov * uniform.aspect,
                        v.ndc.Y * uniform.tanHalfFov,
                        -1.0f
                    )
                )
            // The camera sits at the origin, so invView maps the view ray to
            // the world direction (and keeps the swirl fixed in the sky).
            let wdir = Vec.normalize (uniform.invView * V4f(vdir, 0.0f)).XYZ

            let d = swirl wdir uniform.time (uniform.strength * 0.55f)
            let ds = spinSky uniform.spinAngle d
            let n = fbm (ds * 2.6f + V3f(0.0f, 0.0f, uniform.time * 0.012f))
            let n2 = fbm (ds * 5.3f + V3f(7.3f, 1.7f, 4.1f))
            let streak = sstep 0.40f 0.78f n * (0.55f + 0.45f * n2)

            let deep = V3f(0.010f, 0.022f, 0.058f)
            let teal = V3f(0.016f, 0.075f, 0.125f)
            let warm = V3f(0.46f, 0.36f, 0.11f)
            let baseCol = Fun.Lerp(sstep 0.22f 0.72f n, deep, teal)
            let col = baseCol + warm * Fun.Pow(streak, 2.4f) * 0.20f

            // Unresolved background light follows the Olbers integral.
            let gain = 0.35f + 0.65f * clamp 0.0f 1.0f uniform.flux
            let wash = max 0.0f (uniform.flux - 1.0f) * 0.05f
            let finalCol = col * gain + V3f(0.52f, 0.58f, 0.66f) * wash
            return V4f(finalCol, 1.0f)
        }

    // ------------------------------------------------------------------
    // Stars: additive billboards with a fixed angular PSF
    // ------------------------------------------------------------------

    type StarVertex =
        {
            [<Semantic("Corner")>] corner : V2f
            [<InstanceId>] id : int
        }

    type StarVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Local")>] local : V2f
            [<Semantic("Color")>] color : V3f
            [<Semantic("Sigma")>] sigmaPx : float32
            [<Semantic("Half")>] halfPx : float32
            [<Semantic("HaloSigma")>] haloSigma : float32
            [<Semantic("HaloAmp")>] haloAmp : float32
            [<Semantic("OuterSigma")>] outerSigma : float32
            [<Semantic("OuterAmp")>] outerAmp : float32
            [<Semantic("SpikeAmp")>] spikeAmp : float32
            [<Semantic("SpikeLen")>] spikeLen : float32
            [<Semantic("SpikeWidth")>] spikeWidth : float32
        }

    let starVertex (v : StarVertex) =
        vertex {
            let s = uniform.stars.[v.id]
            let d = swirl s.dir uniform.time uniform.strength
            let ds = spinSky uniform.spinAngle d
            let wpos = ds * s.radius
            let clip = uniform.proj * (uniform.view * V4f(wpos, 1.0f))
            let flux = uniform.weight * s.lum / max 1.0e-6f (s.radius * s.radius)
            let mag = clamp 0.0f 3.0f (sqrt flux * 0.8f)
            // The inverse-square flux spans several orders of magnitude. Compress
            // it before the PSF: the core still clips to white, but a very near
            // star cannot saturate its whole halo into a disk.
            let intensity = 2.5f * flux / (2.5f + flux)

            // Star-to-star differentiation lives in the halos, not in the
            // core: every star stays a sub-pixel point (brightness changes
            // intensity, not size), while a hash-based physical-radius class
            // and the brightness set how wide and how strong the halo is.
            let sizeClass = hash v.id 104
            let sigmaPx = 0.30f + 0.03f * mag
            // Two halo scales: a brighter inner glow and a faint wide wing.
            // Both stay below the tone-map knee, so they read as a halo and
            // not as a saturated disk.
            let haloScale = 0.6f + 0.9f * sizeClass
            let haloSigma = min 3.0f ((0.7f + 0.5f * mag) * haloScale)
            let haloAmp =
                uniform.haloGain * (0.04f + 0.09f * mag) / (0.8f + 0.4f * sizeClass)
            let outerSigma = min 8.0f (haloSigma * 2.5f)
            let outerAmp =
                uniform.haloGain * (0.015f + 0.03f * mag) / (1.0f + 0.6f * sizeClass)
            let spikeAmp = 0.08f * max 0.0f (mag - 1.0f)
            let spikeLen = 1.0f + 0.6f * mag
            let spikeWidth = 0.45f + 0.15f * mag
            let halfPx =
                max 4.0f (
                    max (3.5f * sigmaPx)
                        (max (3.0f * haloSigma) (max (3.0f * outerSigma) (3.0f * spikeLen)))
                )
            let size = uniform.pixelNdc * halfPx
            let ndc = clip.XYZ / clip.W
            let moved =
                V4f(
                    (ndc.X + v.corner.X * size.X) * clip.W,
                    (ndc.Y + v.corner.Y * size.Y) * clip.W,
                    clip.Z,
                    clip.W
                )
            return {
                clip = (if clip.W > 0.0f then moved else V4f(3.0f, 3.0f, 3.0f, 1.0f))
                local = v.corner
                color = s.color * intensity
                sigmaPx = sigmaPx
                halfPx = halfPx
                haloSigma = haloSigma
                haloAmp = haloAmp
                outerSigma = outerSigma
                outerAmp = outerAmp
                spikeAmp = spikeAmp
                spikeLen = spikeLen
                spikeWidth = spikeWidth
            }
        }

    let starFragment (v : StarVarying) =
        fragment {
            // Radial profile in pixels, independent of the quad size.
            let px = v.local * v.halfPx
            let rPx2 = Vec.dot px px
            let core = exp (-0.5f * rPx2 / (v.sigmaPx * v.sigmaPx))
            // Two-scale diffraction halo: a compact inner glow and a faint wide
            // wing. Their sum stays below saturation even for the nearest stars.
            let halo =
                v.haloAmp * exp (-0.5f * rPx2 / (v.haloSigma * v.haloSigma))
                + v.outerAmp * exp (-0.5f * rPx2 / (v.outerSigma * v.outerSigma))
            // Spikes on the brightest stars only, along the pixel axes.
            let sx = abs px.X
            let sy = abs px.Y
            let cross =
                exp (-sx / v.spikeLen) * exp (-(sy * sy) / (v.spikeWidth * v.spikeWidth))
                + exp (-sy / v.spikeLen) * exp (-(sx * sx) / (v.spikeWidth * v.spikeWidth))
            let a = core + halo + v.spikeAmp * cross
            // Tone-map before the additive blend: otherwise a bright star
            // saturates every pixel of its quad and reads as a white square.
            let rad = v.color * a
            let mapped =
                V3f(
                    1.0f - exp (-rad.X),
                    1.0f - exp (-rad.Y),
                    1.0f - exp (-rad.Z)
                )
            return V4f(mapped, 1.0f)
        }
