/// The ocean-cube demo's six shader modules (background, lines, surface,
/// interior, glass, shafts) re-expressed as eager F# building the IR through
/// Wgsl.Dsl: the phase-3 port of tools/ShaderGen/{Background,Lines,Surface,
/// Interior,Glass,Shafts}.fs from the webgpu-playground FShade.WGSL pipeline.
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port golds), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
///
/// Attribute and varying registrations are declared in alphabetical order so
/// the assigned locations match the generated metadata; uniform fields are
/// declared in the metadata's (alphabetical) field order so the std140 layout
/// of the single UniformsData buffer matches the demo's byte writes.
module OceanShaders

open Wgsl
open Wgsl.Dsl

// ------------------------------------------------------------------
// Shared helpers (2d value noise, same constants as the host sources)
// ------------------------------------------------------------------

let private h21 (p : E) : E =
    let q = fract (p * vec2E (f 269.5) (f 183.3))
    fract ((x q + y q) * x q * y q * (f 43758.5453))

let private vnoise2 (p : E) : E =
    let i = floor p
    let fr = p - i
    let w = fr * fr * (v2all 3.0 - v2all 2.0 * fr)
    let a = lerp (x w) (h21 i) (h21 (i + vec2E (f 1.0) (f 0.0)))
    let b = lerp (x w) (h21 (i + vec2E (f 0.0) (f 1.0))) (h21 (i + v2all 1.0))
    lerp (y w) a b

// ------------------------------------------------------------------
// Background (fullscreen triangle from the vertex index, no uniforms)
// ------------------------------------------------------------------

let buildBackground () : CModule =
    let m = Shader("background")

    m.Entry("vs_main", fun () ->
        let id = m.Input("VertexId", CType.u32)
        let p =
            m.Declare("p",
                condE (eq id (u 0u))
                    (vec2E (f -1.0) (f -3.0))
                    (condE (eq id (u 1u))
                        (vec2E (f -1.0) (f 1.0))
                        (vec2E (f 3.0) (f 1.0))))
        m.WriteOut("Positions", CType.vec4, vec4E (x p) (y p) (f 0.0) (f 1.0))
        m.WriteOut("Uv", CType.vec2, p * (f 0.5) + v2all 0.5)
    )

    m.Entry("fs_main", fun () ->
        let uv = m.Input("Uv", CType.vec2)
        // vertical gradient + soft pool of light behind the cube
        let d = m.Declare("d", (uv - vec2E (f 0.5) (f 0.54)) * vec2E (f 1.0) (f 1.55))
        let col =
            m.Declare("col",
                lerp (smoothstep (f 0.0) (f 1.0) (y uv))
                    (vec3E (f 0.105) (f 0.140) (f 0.165))
                    (vec3E (f 0.040) (f 0.062) (f 0.085)))
        let glow = m.Declare("glow", f 1.0 - smoothstep (f 0.0) (f 0.60) (length d))
        m.WriteOut("Colors", CType.vec4,
            vec4E
                (x col + f 0.070 * glow)
                (y col + f 0.140 * glow)
                (z col + f 0.175 * glow)
                (f 1.0))
    )

    m.Build()

// ------------------------------------------------------------------
// Lines (cube wireframe: 12 lines, additive, translucent cyan)
// ------------------------------------------------------------------

let buildLines () : CModule =
    let m = Shader("lines")
    let proj = m.Uniform("proj", CType.mat44)
    let view = m.Uniform("view", CType.mat44)

    m.Entry("vs_main", fun () ->
        let p = m.Input("Pos", CType.vec3)
        m.WriteOut("Positions", CType.vec4, proj * (view * vec4E (x p) (y p) (z p) (f 1.0)))
    )

    m.Entry("fs_main", fun () ->
        m.WriteOut("Colors", CType.vec4,
            vec4E (f 0.165) (f 0.258) (f 0.300) (f 0.300))
    )

    m.Build()

// ------------------------------------------------------------------
// Surface (eight incommensurate wave components + sky reflection)
// ------------------------------------------------------------------

/// Low-frequency domain warp that bends the crests.
let private surfWarp (p : E) (t : E) : E =
    let tw = t * (f 0.12)
    vec2E
        (vnoise2 (p * (f 0.30) + vec2E tw (f 0.0)))
        (vnoise2 (p * (f 0.30) + vec2E (f 0.0) tw + vec2E (f 3.1) (f 7.7)))
    - v2all 0.5

/// Amplitude fades to zero at the box walls (BOXH = 3).
let private edgeFade (p : E) : E =
    smoothstep (f 0.0) (f 0.40)
        (minE (f 3.0 - abs (x p)) (f 3.0 - abs (y p)))

/// Height function: eight incommensurate sines over the warped domain,
/// times a slow swell and the wall fade. Eager helper: each call site
/// re-emits the expression, exactly as the host inlines its quotation.
let private whF (p : E) (t : E) (amp : E) : E =
    let q = p + surfWarp p t * (f 1.9)
    let h =
        sin (dot q (vec2E (f 0.943) (f 0.333)) * (f 1.6) + t * (f 1.10)) * (f 0.55)
        + sin (dot q (vec2E (f -0.514) (f 0.857)) * (f 2.3) + t * (f 1.45)) * (f 0.30)
        + sin (dot q (vec2E (f 0.371) (f -0.929)) * (f 3.1) + t * (f 1.90)) * (f 0.13)
        + sin (dot q (vec2E (f -0.958) (f -0.287)) * (f 4.3) + t * (f 2.35)) * (f 0.06)
        + sin (dot q (vec2E (f 0.600) (f -0.800)) * (f 5.9) + t * (f 2.85)) * (f 0.040)
        + sin (dot q (vec2E (f -0.208) (f 0.978)) * (f 7.3) + t * (f 3.30)) * (f 0.028)
        + sin (dot q (vec2E (f 0.766) (f 0.643)) * (f 9.1) + t * (f 3.95)) * (f 0.018)
        + sin (dot q (vec2E (f -0.849) (f 0.528)) * (f 12.7) + t * (f 4.60)) * (f 0.011)
    let swell = f 0.72 + f 0.56 * vnoise2 (p * (f 0.55) + vec2E (t * (f 0.06)) (t * (f 0.04)))
    h * swell * amp * edgeFade p

let buildSurface () : CModule =
    let m = Shader("surface")

    // metadata field order: camPos, lightDir, proj, time, view, waveAmp, waveSpeed
    let camPos = m.Uniform("camPos", CType.vec3)
    let lightDir = m.Uniform("lightDir", CType.vec3)
    let proj = m.Uniform("proj", CType.mat44)
    let time = m.Uniform("time", CType.f32)
    let view = m.Uniform("view", CType.mat44)
    let waveAmp = m.Uniform("waveAmp", CType.f32)
    let waveSpeed = m.Uniform("waveSpeed", CType.f32)

    let t = time * waveSpeed

    m.Entry("vs_main", fun () ->
        let gp = m.Input("GridPos", CType.vec2)
        let h = m.Declare("h", whF gp t waveAmp)
        let w = m.Declare("w", vec3E (x gp) (f 1.30 + h) (y gp))
        m.WriteOut("Positions", CType.vec4, proj * (view * vec4E (x w) (y w) (z w) (f 1.0)))
        m.WriteOut("World", CType.vec3, w)
    )

    m.Entry("fs_main", fun () ->
        let world = m.Input("World", CType.vec3)
        let p2 = vec2E (x world) (z world)

        // normal from finite differences of the same height function
        let e = f 0.02
        let h0 = m.Declare("h0", whF p2 t waveAmp)
        let gx = m.Declare("gx", (whF (p2 + vec2E e (f 0.0)) t waveAmp - h0) / e)
        let gy = m.Declare("gy", (whF (p2 + vec2E (f 0.0) e) t waveAmp - h0) / e)
        let n = m.Declare("n", normalize (vec3E (f 0.0 - gx) (f 1.0) (f 0.0 - gy)))
        let viewDir = m.Declare("viewDir", normalize (camPos - world))
        let ldir = m.Declare("ldir", normalize lightDir)

        // sky reflection by elevation + sun disc and halo
        let r = m.Declare("r", reflect (neg viewDir) n)
        let up = m.Declare("up", clamp (f 0.0) (f 1.0) (y r))
        let sky0 =
            m.Declare("sky0",
                lerp (smoothstep (f 0.0) (f 0.50) up)
                    (vec3E (f 0.70) (f 0.83) (f 0.95))
                    (vec3E (f 0.08) (f 0.20) (f 0.36)))
        let sd = m.Declare("sd", maxE (f 0.0) (dot r ldir))
        let sky =
            m.Declare("sky",
                sky0 + vec3E (f 1.0) (f 0.94) (f 0.82)
                       * (pow sd (f 400.0) * (f 12.0) + pow sd (f 24.0) * (f 0.25)))

        // fresnel: near-grazing angles turn the surface into a mirror
        let fres = m.Declare("fres", pow (f 1.0 - maxE (f 0.0) (dot n viewDir)) (f 3.0))
        let fr = m.Declare("fr", f 0.06 + f 0.94 * fres)

        // two specular lobes: a tight glint plus a weak broad sheen
        let hv = m.Declare("hv", normalize (ldir + viewDir))
        let nh = m.Declare("nh", maxE (f 0.0) (dot n hv))
        let spec = m.Declare("spec", pow nh (f 500.0) * (f 3.0) + pow nh (f 60.0) * (f 0.25))

        let deep = vec3E (f 0.020) (f 0.120) (f 0.150)
        let col = m.Declare("col", lerp fr deep sky + vec3E (f 1.0) (f 0.97) (f 0.90) * spec)
        m.WriteOut("Colors", CType.vec4,
            vec4E (x col) (y col) (z col) (clamp (f 0.0) (f 0.95) (f 0.25 + f 0.70 * fr)))
    )

    m.Build()

// ------------------------------------------------------------------
// Interior (seabed + far walls: absorption, caustics, sand/stone)
// ------------------------------------------------------------------

/// exp(-5|sin|) peaks in thin bright lines: the classic caustic ridge.
let private ridge (x' : E) : E = exp (f -5.0 * abs (sin x'))

let private causticF (p : E) (t : E) : E =
    let w1 =
        vec2E
            (vnoise2 (p * (f 0.22) + vec2E (t * (f 0.05)) (f 0.0)))
            (vnoise2 (p * (f 0.22) + vec2E (f 0.0) (t * (f 0.045)) + vec2E (f 5.3) (f 1.7)))
        - v2all 0.5
    let q = p + w1 * (f 1.6)
    let a =
        ridge (dot q (vec2E (f 0.943) (f 0.333)) * (f 3.0) + t * (f 0.55)
               + sin (y q * (f 1.1) + t * (f 0.30)) * (f 0.8))
    let b =
        ridge (dot q (vec2E (f -0.514) (f 0.857)) * (f 4.0) - t * (f 0.45)
               + sin (x q * (f 1.3) - t * (f 0.25)) * (f 0.8))
    let c =
        ridge (dot q (vec2E (f 0.371) (f -0.929)) * (f 5.0) + t * (f 0.70)
               + sin ((x q + y q) * (f 0.9) + t * (f 0.20)) * (f 0.8))
    a * b * (f 0.70) + b * c * (f 0.30)

let buildInterior () : CModule =
    let m = Shader("interior")

    // metadata field order: absorb, camPos, causticI, causticSpd, lightDir,
    // proj, time, view
    let absorb = m.Uniform("absorb", CType.f32)
    let camPos = m.Uniform("camPos", CType.vec3)
    let causticI = m.Uniform("causticI", CType.f32)
    let causticSpd = m.Uniform("causticSpd", CType.f32)
    let lightDir = m.Uniform("lightDir", CType.vec3)
    let proj = m.Uniform("proj", CType.mat44)
    let time = m.Uniform("time", CType.f32)
    let view = m.Uniform("view", CType.mat44)

    m.Entry("vs_main", fun () ->
        // attributes and varyings alphabetical: Kind, Nrm, Pos -> world/nrm/kind
        let kind = m.Input("Kind", CType.f32)
        let nrm = m.Input("Nrm", CType.vec3)
        let p = m.Input("Pos", CType.vec3)
        m.WriteOut("Kind", CType.f32, kind)
        m.WriteOut("Nrm", CType.vec3, nrm)
        m.WriteOut("Positions", CType.vec4, proj * (view * vec4E (x p) (y p) (z p) (f 1.0)))
        m.WriteOut("World", CType.vec3, p)
    )

    let t = time * causticSpd

    m.Entry("fs_main", fun () ->
        // fs inputs alphabetical: Kind, Nrm, World
        let kind = m.Input("Kind", CType.f32)
        let nrm = m.Input("Nrm", CType.vec3)
        let world = m.Input("World", CType.vec3)

        let viewDir = m.Declare("viewDir", normalize (camPos - world))
        let n = m.Declare("n", normalize nrm)
        // walls carry inward normals: keep only the far ones
        m.Add(m.If(le (dot n viewDir) (f 0.0), m.Discard(), m.Nop))

        let ldir = m.Declare("ldir", normalize lightDir)

        // project the point back up along the light to the surface crossing
        let drop = m.Declare("drop", maxE (f 1.30 - y world) (f 0.0))
        let lxz =
            m.Declare("lxz", vec2E (x ldir) (z ldir) / maxE (y ldir) (f 0.25))
        let surf =
            m.Declare("surf", vec2E (x world) (z world) + lxz * drop)
        let warp =
            m.Declare("warp",
                vec2E
                    (vnoise2 (surf * (f 1.3) + vec2E (t * (f 0.20)) (t * (f 0.20))))
                    (vnoise2 (surf * (f 1.3) - vec2E (t * (f 0.17)) (t * (f 0.17))))
                - v2all 0.5)
        let p = m.Declare("p", surf * (f 2.0) + warp * (f 0.5))
        let caus =
            m.Declare("caus",
                causticF p t * causticI
                * (f 0.45 + f 0.85 * vnoise2 (surf * (f 0.85) + vec2E (t * (f 0.05)) (f 0.0))))

        // sunlight pool fading toward the corners
        let pool = m.Declare("pool", exp (f 0.0 - dot surf surf * (f 0.16)))
        let sun = m.Declare("sun", f 0.30 + f 0.70 * pool)

        // base colour per material kind, both branches computed then selected
        let g1s = m.Declare("g1s", vnoise2 (vec2E (x world) (z world) * (f 4.5)))
        let g2s = m.Declare("g2s", vnoise2 (vec2E (x world) (z world) * (f 26.0)))
        let b0 =
            m.Declare("b0",
                lerp (g1s * (f 0.75) + g2s * (f 0.25))
                    (vec3E (f 0.60) (f 0.56) (f 0.47))
                    (vec3E (f 0.82) (f 0.78) (f 0.65)))
        let edge =
            m.Declare("edge", minE (f 3.0 - abs (x world)) (f 3.0 - abs (z world)))
        let sand =
            m.Declare("sand",
                b0 * (f 0.55 + f 0.45 * smoothstep (f 0.0) (f 1.1) edge))
        let g1w =
            m.Declare("g1w",
                vnoise2 (vec2E (x world) (z world) * (f 3.5)
                         + vec2E (y world * (f 2.5)) (y world * (f 2.5))))
        let stone =
            m.Declare("stone", lerp g1w (vec3E (f 0.24) (f 0.28) (f 0.29)) (vec3E (f 0.36) (f 0.41) (f 0.42)))
        let baseCol = m.Declare("baseCol", condE (lt kind (f 0.5)) sand stone)

        let base1 = m.Declare("base1", baseCol * (f 0.45 + f 0.85 * sun))
        let base2 =
            m.Declare("base2", base1 + caus * vec3E (f 0.85) (f 0.97) (f 1.0) * (f 4.0) * sun)

        // Beer-Lambert absorption, then distance haze
        let att = m.Declare("att", exp (f 0.0 - absorb * drop))
        let water = vec3E (f 0.050) (f 0.200) (f 0.240)
        let col0 = m.Declare("col0", lerp att water base2)
        let dd = m.Declare("dd", length (camPos - world))
        let col =
            m.Declare("col",
                lerp (clamp (f 0.0) (f 0.45) ((dd - f 9.0) / f 30.0)) col0 water)
        m.WriteOut("Colors", CType.vec4, vec4E (x col) (y col) (z col) (f 1.0))
    )

    m.Build()

// ------------------------------------------------------------------
// Glass (fresnel sheen + bright rim at the pane borders)
// ------------------------------------------------------------------

let buildGlass () : CModule =
    let m = Shader("glass")

    // metadata field order: camPos, proj, view
    let camPos = m.Uniform("camPos", CType.vec3)
    let proj = m.Uniform("proj", CType.mat44)
    let view = m.Uniform("view", CType.mat44)

    m.Entry("vs_main", fun () ->
        // attributes alphabetical: Nrm, Pos, Uv
        let nrm = m.Input("Nrm", CType.vec3)
        let p = m.Input("Pos", CType.vec3)
        let uv = m.Input("Uv", CType.vec2)
        m.WriteOut("Positions", CType.vec4, proj * (view * vec4E (x p) (y p) (z p) (f 1.0)))
        m.WriteOut("Nrm", CType.vec3, nrm)
        m.WriteOut("Uv", CType.vec2, uv)
        m.WriteOut("World", CType.vec3, p)
    )

    m.Entry("fs_main", fun () ->
        // fs inputs alphabetical: Nrm, Uv, World
        let nrm = m.Input("Nrm", CType.vec3)
        let uv = m.Input("Uv", CType.vec2)
        let world = m.Input("World", CType.vec3)

        let viewDir = m.Declare("viewDir", normalize (camPos - world))
        let n = m.Declare("n", normalize nrm)
        let ndv = m.Declare("ndv", dot n viewDir)
        // only the panes between us and the water are drawn
        m.Add(m.If(le ndv (f 0.0), m.Discard(), m.Nop))

        let fres = m.Declare("fres", pow (f 1.0 - ndv) (f 4.0))
        let e =
            m.Declare("e", maxE (abs (x uv * (f 2.0) - f 1.0)) (abs (y uv * (f 2.0) - f 1.0)))
        let rim = m.Declare("rim", smoothstep (f 0.988) (f 1.0) e)
        let col =
            m.Declare("col",
                vec3E (f 0.55) (f 0.75) (f 0.90) * (f 0.06 + f 0.50 * fres)
                + vec3E (f 0.82) (f 0.94) (f 1.0) * rim * (f 1.2))
        let a = m.Declare("a", f 0.015 + f 0.16 * fres + rim * (f 0.45))
        m.WriteOut("Colors", CType.vec4,
            vec4E (x col) (y col) (z col) (clamp (f 0.0) (f 0.85) a))
    )

    m.Build()

// ------------------------------------------------------------------
// Shafts (additive beams aligned with the sun direction)
// ------------------------------------------------------------------

let buildShafts () : CModule =
    let m = Shader("shafts")

    // metadata field order: camPos, lightDir, proj, shaftI, time, view
    let camPos = m.Uniform("camPos", CType.vec3)
    let lightDir = m.Uniform("lightDir", CType.vec3)
    let proj = m.Uniform("proj", CType.mat44)
    let shaftI = m.Uniform("shaftI", CType.f32)
    let time = m.Uniform("time", CType.f32)
    let view = m.Uniform("view", CType.mat44)

    m.Entry("vs_main", fun () ->
        // attributes alphabetical: Center, Corner, Seed
        let c = m.Input("Center", CType.vec3)
        let corner = m.Input("Corner", CType.vec2)
        let seed = m.Input("Seed", CType.f32)

        let l = m.Declare("l", normalize lightDir)
        let axis = m.Declare("axis", normalize (vec3E (x l) (f -1.0) (z l)))
        let toCam = m.Declare("toCam", normalize (camPos - c))
        let raw = m.Declare("raw", cross axis toCam)
        let right = m.Declare("right", normalize (condE (lt (dot raw raw) (f 1e-6)) (vec3E (f 1.0) (f 0.0) (f 0.0)) raw))
        let w = m.Declare("w", f 0.16 + fract (seed * (f 7.3)) * (f 0.26))
        let pos =
            m.Declare("pos",
                c + right * (x corner * w) + axis * (y corner * (f 3.5) * (f 0.5)))
        m.WriteOut("Local", CType.vec2, corner)
        m.WriteOut("Positions", CType.vec4, proj * (view * vec4E (x pos) (y pos) (z pos) (f 1.0)))
        m.WriteOut("Seed", CType.f32, seed)
    )

    m.Entry("fs_main", fun () ->
        // fs inputs alphabetical: Local, Seed
        let local = m.Input("Local", CType.vec2)
        let seed = m.Input("Seed", CType.f32)

        let across = m.Declare("across", f 1.0 - abs (x local))
        let a0 = m.Declare("a0", across * across)
        // brighter near the surface, gone before the floor
        let top = m.Declare("top", smoothstep (f -1.0) (f 1.0) (y local))
        let streak =
            m.Declare("streak",
                f 0.55 + f 0.45 * sin (x local * (f 3.4) + seed * (f 21.0) + time * (f 0.7)))
        let a =
            m.Declare("a",
                shaftI * (f 0.24) * a0 * (f 0.30 + f 0.70 * top) * streak)
        m.WriteOut("Colors", CType.vec4,
            vec4E (f 0.62 * a) (f 0.86 * a) (f 0.98 * a) a)
    )

    m.Build()
