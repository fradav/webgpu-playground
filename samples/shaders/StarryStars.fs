/// The starry star pass (instanced additive billboards with a fixed angular
/// PSF) re-expressed as eager F# building the IR through Wgsl.Dsl: the
/// phase-3 port of tools/ShaderGen/Starry.fs starVertex/starFragment from the
/// webgpu-playground FShade.WGSL pipeline.
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port gold), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
///
/// The helpers are spelled out here rather than imported from
/// StarryBackground.fs because the host lowers each module with its own copy
/// of the functions it uses; this file must build a module that only carries
/// the swirl/spin code the star pass needs.
module StarryStars

open Wgsl
open Wgsl.Dsl

// ------------------------------------------------------------------
// Shared helpers (same maths as StarryBackground.fs)
// ------------------------------------------------------------------

/// Deterministic float hash of (star index, draw index).
let private hashIK (i : E) (k : E) : E =
    fract (sin (toF32 i * f 12.9898 + toF32 k * f 78.233) * f 43758.5453)

/// One ABC-flow octave, radial component removed (slides along the sphere).
let private octave (d0 : E) (freq : float) (a : float) (t : E) =
    let q = d0 * (f freq) + vec3E (f 0.0) (f 0.0) (t * (f 0.0075))
    let v =
        vec3E
            (sin (y q * (f 1.7) + t * (f 0.0775)) + f 0.55 * cos (z q * (f 2.3) - t * (f 0.0475)))
            (sin (z q * (f 1.9) - t * (f 0.0575)) + f 0.55 * cos (x q * (f 2.1) + t * (f 0.0425)))
            (sin (x q * (f 2.2) + t * (f 0.0325)) + f 0.55 * cos (y q * (f 2.4) - t * (f 0.0725)))
    (v - d0 * dot v d0) * (f a)

/// K41 swirl: amplitudes 1, 2^(-1/3), 2^(-2/3).
let private swirl (d0 : E) (t : E) (amp : E) =
    let off =
        octave d0 2.0 1.0 t + octave d0 4.0 0.7937005 t + octave d0 8.0 0.6299605 t
    normalize (d0 + off * amp)

/// Rotate a sky direction about a fixed celestial pole.
let private spinSky (a : E) (v : E) =
    let k = vec3E (f 0.4494) (f 0.7990) (f 0.3995)
    let c = cos a
    let s = sin a
    v * c + cross k v * s + k * (dot k v) * (f 1.0 - c)

// ------------------------------------------------------------------
// Module construction
// ------------------------------------------------------------------

let buildStarryStars () : CModule =
    let m = Shader("starry_stars")

    let star =
        m.Struct("Star", [ CType.vec3, "dir"; CType.f32, "radius"; CType.vec3, "color"; CType.f32, "lum" ])
    let stars = m.Storage("stars", star)

    let haloGain = m.Uniform("haloGain", CType.f32)
    let pixelNdc = m.Uniform("pixelNdc", CType.vec2)
    let proj = m.Uniform("proj", CType.mat44)
    let spinAngle = m.Uniform("spinAngle", CType.f32)
    let strength = m.Uniform("strength", CType.f32)
    let time = m.Uniform("time", CType.f32)
    let view = m.Uniform("view", CType.mat44)
    let weight = m.Uniform("weight", CType.f32)

    m.Entry("vs_main", fun () ->
        let corner = m.Input("Corner", CType.vec2)
        let id = m.Input("InstanceId", CType.u32)

        let s = m.Declare("s", storageAt stars (toI32 id))
        let radius = field "radius" s

        let d = swirl (field "dir" s) time strength
        let ds = spinSky spinAngle d
        let clip =
            m.Declare("clip", proj * (view * vec4E (x ds * radius) (y ds * radius) (z ds * radius) (f 1.0)))

        let flux =
            m.Declare("flux", weight * field "lum" s / maxE (f 1e-6) (radius * radius))
        let mag = m.Declare("mag", clamp (f 0.0) (f 3.0) (sqrt flux * (f 0.8)))
        // The inverse-square flux spans several orders of magnitude; compress
        // it before the PSF so a near star cannot saturate its halo.
        let intensity = m.Declare("intensity", (f 2.5) * flux / ((f 2.5) + flux))

        // Star-to-star differentiation lives in the halos, not in the core.
        let sizeClass = m.Declare("sizeClass", hashIK (toI32 id) (i 104))
        let sigmaPx = m.Declare("sigmaPx", f 0.3 + f 0.03 * mag)
        let haloScale = m.Declare("haloScale", f 0.6 + f 0.9 * sizeClass)
        let haloSigma = m.Declare("haloSigma", minE (f 3.0) ((f 0.7 + f 0.5 * mag) * haloScale))
        let haloAmp =
            m.Declare("haloAmp", haloGain * (f 0.04 + f 0.09 * mag) / (f 0.8 + f 0.4 * sizeClass))
        let outerSigma = m.Declare("outerSigma", minE (f 8.0) (haloSigma * (f 2.5)))
        let outerAmp =
            m.Declare("outerAmp", haloGain * (f 0.015 + f 0.03 * mag) / (f 1.0 + f 0.6 * sizeClass))
        let spikeAmp = m.Declare("spikeAmp", f 0.08 * maxE (f 0.0) (mag - f 1.0))
        let spikeLen = m.Declare("spikeLen", f 1.0 + f 0.6 * mag)
        let spikeWidth = m.Declare("spikeWidth", f 0.45 + f 0.15 * mag)
        let halfPx =
            m.Declare("halfPx",
                maxE (f 4.0)
                    (maxE (sigmaPx * (f 3.5))
                        (maxE (haloSigma * (f 3.0))
                            (maxE (outerSigma * (f 3.0)) (spikeLen * (f 3.0))))))
        let size = m.Declare("size", pixelNdc * halfPx)
        let ndc = m.Declare("ndc", xyz clip / w clip)

        // Varyings in alphabetical order, as the host lowering sorts them;
        // the Locations are then identical to the generated shader.
        m.WriteOut("Color", CType.vec3, field "color" s * intensity)
        m.WriteOut("Half", CType.f32, halfPx)
        m.WriteOut("HaloAmp", CType.f32, haloAmp)
        m.WriteOut("HaloSigma", CType.f32, haloSigma)
        m.WriteOut("Local", CType.vec2, corner)
        m.WriteOut("OuterAmp", CType.f32, outerAmp)
        m.WriteOut("OuterSigma", CType.f32, outerSigma)

        // Stars behind the camera collapse to an off-screen degenerate quad.
        m.Add(
            m.If(
            gt (w clip) (f 0.0),
            m.Out("Positions", CType.vec4,
                vec4E
                    ((x ndc + x corner * x size) * w clip)
                    ((y ndc + y corner * y size) * w clip)
                    (z clip)
                    (w clip)),
            m.Out("Positions", CType.vec4, vec4E (f 3.0) (f 3.0) (f 3.0) (f 1.0))))

        m.WriteOut("Sigma", CType.f32, sigmaPx)
        m.WriteOut("SpikeAmp", CType.f32, spikeAmp)
        m.WriteOut("SpikeLen", CType.f32, spikeLen)
        m.WriteOut("SpikeWidth", CType.f32, spikeWidth)
    )

    m.Entry("fs_main", fun () ->
        // Radial profile in pixels, independent of the quad size.
        let local = m.Input("Local", CType.vec2)
        let halfV = m.Input("Half", CType.f32)
        let color = m.Input("Color", CType.vec3)
        let sigma = m.Input("Sigma", CType.f32)
        let haloSigma = m.Input("HaloSigma", CType.f32)
        let haloAmp = m.Input("HaloAmp", CType.f32)
        let outerSigma = m.Input("OuterSigma", CType.f32)
        let outerAmp = m.Input("OuterAmp", CType.f32)
        let spikeAmp = m.Input("SpikeAmp", CType.f32)
        let spikeLen = m.Input("SpikeLen", CType.f32)
        let spikeWidth = m.Input("SpikeWidth", CType.f32)

        let px = m.Declare("px", local * halfV)
        let rPx2 = m.Declare("rPx2", dot px px)
        let core = m.Declare("core", exp (f -0.5 * rPx2 / (sigma * sigma)))

        // Two-scale diffraction halo: a compact inner glow and a faint wide
        // wing; the sum stays below saturation even for the nearest stars.
        let halo =
            m.Declare("halo",
                haloAmp * exp (f -0.5 * rPx2 / (haloSigma * haloSigma))
                + outerAmp * exp (f -0.5 * rPx2 / (outerSigma * outerSigma)))

        // Spikes on the brightest stars only, along the pixel axes.
        let sx = m.Declare("sx", abs (x px))
        let sy = m.Declare("sy", abs (y px))
        let cross' =
            m.Declare("cross",
                exp (neg sx / spikeLen) * exp (neg (sy * sy) / (spikeWidth * spikeWidth))
                + exp (neg sy / spikeLen) * exp (neg (sx * sx) / (spikeWidth * spikeWidth)))

        let rad = m.Declare("rad", color * (core + halo + spikeAmp * cross'))

        // Tone-map before the additive blend: otherwise a bright star
        // saturates every pixel of its quad and reads as a white square.
        m.WriteOut("Colors", CType.vec4,
            vec4E
                (f 1.0 - exp (neg (x rad)))
                (f 1.0 - exp (neg (y rad)))
                (f 1.0 - exp (neg (z rad)))
                (f 1.0))
    )

    m.Build()
