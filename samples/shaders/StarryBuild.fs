/// The starry build pass (the compute shader that fills the star storage
/// buffer) re-expressed as eager F# building the IR through Wgsl.Dsl: the
/// phase-3 port of tools/ShaderGen/Starry.fs generate() from the
/// webgpu-playground FShade.WGSL pipeline.
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port gold), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
///
/// Radius distribution: p(r) ∝ r^(D-1) with the log-periodic harmonic applied
/// by rejection, identical maths to the host generator.
module StarryBuild

open Wgsl
open Wgsl.Dsl

/// One sampled star: the storage payload. Field order and types must stay
/// identical to the host lowering (Star) so the demo's storage buffer bytes
/// keep matching the generated metadata layout (32 bytes, sorted offsets).
let starType (m : Shader) : CType =
    m.Struct("Star", [ CType.vec3, "dir"; CType.f32, "radius"; CType.vec3, "color"; CType.f32, "lum" ])

/// Deterministic float hash of (star index, draw index).
let private hashIK (i : E) (k : E) : E =
    fract (sin (toF32 i * f 12.9898 + toF32 k * f 78.233) * f 43758.5453)

let buildStarryBuild () : CModule =
    let m = Shader("starry_build")

    let star = starType m
    let stars = m.StorageRW("stars", star)

    let count = m.Uniform("count", CType.f32)
    let dimension = m.Uniform("dimension", CType.f32)
    let harmonic = m.Uniform("harmonic", CType.f32)
    let logLambda = m.Uniform("logLambda", CType.f32)
    let rMax = m.Uniform("rMax", CType.f32)
    let rMin = m.Uniform("rMin", CType.f32)

    m.Compute("cs_main", 64, 1, 1, fun () ->
        // (the star index is named ix so the Dsl.i int literal stays reachable)
        let ix = m.Declare("i", x globalInvocationId)

        m.Add(
            m.If(
            lt ix (toI32 count),
            m.Seq [
                // Radius: p(r) ∝ r^(D-1) with the harmonic modulation applied
                // by rejection (acceptance (1 + a cos)/(1 + a)).
                let hi = m.Declare("hi", maxE rMax (rMin * f 1.001))
                let loD = m.Declare("loD", pow rMin dimension)
                let hiD = m.Declare("hiD", pow hi dimension)

                let r = m.Declare("r", hi)
                let picked = m.Declare("picked", b false)

                m.ForVar("k", i 0, i 31, fun k ->
                    m.If(
                        notL picked,
                        m.Seq [
                            // rk is an F# expression (not a Declare): the port's Declare is
                            // entry-scoped, so a loop-dependent declaration would be hoisted
                            // above the loop and reference an undeclared k. Inlining it twice
                            // keeps the emitted WGSL valid.
                            let rk =
                                pow (loD + hashIK ix ((i 2) * k) * (hiD - loD)) (f 1.0 / dimension)
                            let m' =
                                (f 1.0 + harmonic * cos (f 6.2831853 * log (rk / rMin) / logLambda))
                                / (f 1.0 + harmonic)
                            m.If(le (hashIK ix ((i 2) * k + (i 1))) m',
                                m.Seq [ m.Assign(r, rk); m.Assign(picked, b true) ],
                                m.Nop)
                        ],
                        m.Nop))

                // Isotropic direction.
                let z = m.Declare("z", (f 2.0) * hashIK ix (i 100) - f 1.0)
                let phi = m.Declare("phi", f 6.2831853 * hashIK ix (i 101))
                let s = m.Declare("s", sqrt (maxE (f 0.0) (f 1.0 - z * z)))
                let dir = m.Declare("dir", vec3E (s * cos phi) z (s * sin phi))

                // Stellar colour: orange K/M → white G → blue O/B.
                let t = m.Declare("t", hashIK ix (i 102))
                let col =
                    m.Declare("col",
                        condE
                            (lt t (f 0.55))
                            (lerp (t / (f 0.55)) (vec3E (f 1.0) (f 0.55) (f 0.28)) (vec3E (f 1.0) (f 0.86) (f 0.64)))
                            (lerp ((t - (f 0.55)) / (f 0.45)) (vec3E (f 1.0) (f 0.86) (f 0.64)) (vec3E (f 0.68) (f 0.79) (f 1.0))))

                // Heavy-tailed luminosity, normalised to mean 1.
                let lum =
                    m.Declare("lum", (f 0.25 + f 4.0 * pow (hashIK ix (i 103)) (f 6.0)) / (f 0.8214286))

                storagePut stars ix (ctor star [ dir; r; col; lum ])
            ],
            m.Nop))
    )

    m.Build()
