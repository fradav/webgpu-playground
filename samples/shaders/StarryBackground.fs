/// The starry night background (the shader hosted by the FShade.WGSL
/// pipeline in webgpu-playground/tools/ShaderGen/Starry.fs) re-expressed as
/// eager F# building the IR through Wgsl.Dsl. Phase-0 spike body.
///
/// Shared file: compiled by the Fable spike runner (StarryBackgroundSpike.fs)
/// and by tests/Wgsl.Golden.Tests, so the .NET oracle and the in-browser
/// emission run the same builder source. Run via -t Spike / -t Golden.
///
/// Expression sites use the symbolic operators of decision D8 (`+`, `-`, `*`,
/// `/` as static members on E); the emitted WGSL must be byte-identical to the
/// word-form spelling the operators delegate to.
module StarryBackground

open Wgsl
open Wgsl.Dsl

// ------------------------------------------------------------------
// Shared helpers — eager: each use builds its own subtree, handles are
// shared by reference exactly where the F# code shares them
// ------------------------------------------------------------------

/// Hermite smoothstep.
let private sstep (a : float) (bnd : float) (x : E) =
    let t = clamp (f 0.0) (f 1.0) ((x - f a) / (f (bnd - a)))
    t * t * (f 3.0 - f 2.0 * t)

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

let private hash31 (p : E) =
    let q0 = fract (p * (f 0.1031))
    let shuf = vec3E (y q0) (z q0) (x q0)
    let q = q0 + dot q0 (shuf + v3all 33.33)
    fract ((x q + y q) * z q)

let private vnoise (p : E) =
    let i0 = floor p
    let fl = p - i0
    let w = fl * fl * (v3all 3.0 - v3all 2.0 * fl)
    let n000 = hash31 i0
    let n100 = hash31 (i0 + vec3E (f 1.0) (f 0.0) (f 0.0))
    let n010 = hash31 (i0 + vec3E (f 0.0) (f 1.0) (f 0.0))
    let n110 = hash31 (i0 + vec3E (f 1.0) (f 1.0) (f 0.0))
    let n001 = hash31 (i0 + vec3E (f 0.0) (f 0.0) (f 1.0))
    let n101 = hash31 (i0 + vec3E (f 1.0) (f 0.0) (f 1.0))
    let n011 = hash31 (i0 + vec3E (f 0.0) (f 1.0) (f 1.0))
    let n111 = hash31 (i0 + v3all 1.0)
    let wx = x w
    let wz = z w
    let wy = y w
    let x00 = lerp wx n000 n100
    let x10 = lerp wx n010 n110
    let x01 = lerp wx n001 n101
    let x11 = lerp wx n011 n111
    let y0 = lerp wz x00 x01
    let y1 = lerp wz x10 x11
    lerp wy y0 y1

let private fbm (p : E) =
    vnoise p * (f 0.5) + vnoise (p * (f 2.03)) * (f 0.25) + vnoise (p * (f 4.1209)) * (f 0.125)

// ------------------------------------------------------------------
// Module construction
// ------------------------------------------------------------------

let buildStarryBackground () : CModule =
    let m = Shader("starry_background")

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
        m.WriteOut("Ndc", CType.vec2, p)
    )

    let time = m.Uniform("time", CType.f32)
    let strength = m.Uniform("strength", CType.f32)
    let flux = m.Uniform("flux", CType.f32)
    let spinAngle = m.Uniform("spinAngle", CType.f32)
    let tanHalfFov = m.Uniform("tanHalfFov", CType.f32)
    let aspect = m.Uniform("aspect", CType.f32)
    let invView = m.Uniform("invView", CType.mat44)

    m.Entry("fs_main", fun () ->
        let ndc = m.Input("Ndc", CType.vec2)

        let vdir =
            m.Declare("vdir",
                normalize(
                    vec3E
                        (x ndc * tanHalfFov * aspect)
                        (y ndc * tanHalfFov)
                        (f -1.0)
                ))

        // camera at the origin: invView maps the view ray to the world direction
        let w4 = m.Declare("w4", invView * vec4E (x vdir) (y vdir) (z vdir) (f 0.0))
        let wdir = m.Declare("wdir", normalize (xyz w4))

        let d = m.Declare("d", swirl wdir time (strength * (f 0.55)))
        let ds = m.Declare("ds", spinSky spinAngle d)
        let n =
            m.Declare("n", fbm (ds * (f 2.6) + vec3E (f 0.0) (f 0.0) (time * (f 0.012))))
        let n2 =
            m.Declare("n2", fbm (ds * (f 5.3) + vec3E (f 7.3) (f 1.7) (f 4.1)))
        let streak =
            m.Declare("streak", sstep 0.40 0.78 n * (f 0.55 + f 0.45 * n2))

        let deep = vec3E (f 0.010) (f 0.022) (f 0.058)
        let teal = vec3E (f 0.016) (f 0.075) (f 0.125)
        let warm = vec3E (f 0.46) (f 0.36) (f 0.11)
        let baseCol = m.Declare("baseCol", lerp (sstep 0.22 0.72 n) deep teal)
        let col = m.Declare("col", baseCol + warm * pow streak (f 2.4) * (f 0.20))

        // unresolved background light follows the Olbers integral
        let gain = m.Declare("gain", f 0.35 + f 0.65 * clamp (f 0.0) (f 1.0) flux)
        let wash = m.Declare("wash", maxE (f 0.0) (flux - f 1.0) * (f 0.05))
        let finalCol =
            m.Declare("finalCol",
                col * gain + vec3E (f 0.52) (f 0.58) (f 0.66) * wash)

        m.WriteOut("out_color", CType.vec4,
            vec4E (x finalCol) (y finalCol) (z finalCol) (f 1.0))
    )

    m.Build()
