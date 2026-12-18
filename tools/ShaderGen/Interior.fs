namespace ShaderGen

open Aardvark.Base
open FShade

/// F# port of the hand-written WGSL interior shader from `samples/OceanCube.fs`
/// (seabed + far walls: absorption, caustics, sand/stone). The math is kept
/// expression-for-expression so the generated shader renders identically.
module Interior =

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
        member x.causticI : float32 = uniform?Globals?causticI
        member x.causticSpd : float32 = uniform?Globals?causticSpd
        member x.absorb : float32 = uniform?Globals?absorb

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

    /// exp(-k|sin|) peaks in thin bright lines: the classic caustic ridge.
    [<ReflectedDefinition>]
    let ridge (x : float32) =
        exp (-5.0f * abs (sin x))

    [<ReflectedDefinition>]
    let caustic (p : V2f) (t : float32) =
        // Low-frequency domain warp; a strong/fast warp shreds the ridges.
        let w1 =
            V2f(
                vnoise (p * 0.22f + V2f(t * 0.05f, 0.0f)),
                vnoise (p * 0.22f + V2f(0.0f, t * 0.045f) + V2f(5.3f, 1.7f))
            ) - V2f(0.5f)
        let q = p + w1 * 1.6f
        let a =
            ridge (
                Vec.dot q (V2f(0.943f, 0.333f)) * 3.0f + t * 0.55f
                + sin (q.Y * 1.1f + t * 0.30f) * 0.8f
            )
        let b =
            ridge (
                Vec.dot q (V2f(-0.514f, 0.857f)) * 4.0f - t * 0.45f
                + sin (q.X * 1.3f - t * 0.25f) * 0.8f
            )
        let c =
            ridge (
                Vec.dot q (V2f(0.371f, -0.929f)) * 5.0f + t * 0.70f
                + sin ((q.X + q.Y) * 0.9f + t * 0.20f) * 0.8f
            )
        a * b * 0.70f + b * c * 0.30f

    // -- stages ---------------------------------------------------------------

    type InteriorVertex =
        {
            [<Semantic("Pos")>] p : V3f
            [<Semantic("Nrm")>] n : V3f
            [<Semantic("Kind")>] k : float32
        }

    type InteriorVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("World")>] world : V3f
            [<Semantic("Nrm")>] nrm : V3f
            [<Semantic("Kind")>] kind : float32
        }

    let vertexShader (v : InteriorVertex) =
        vertex {
            return {
                clip = uniform.proj * (uniform.view * V4f(v.p, 1.0f))
                world = v.p
                nrm = v.n
                kind = v.k
            }
        }

    let fragmentShader (v : InteriorVarying) =
        fragment {
            let viewDir = Vec.normalize (uniform.camPos - v.world)
            let n = Vec.normalize v.nrm
            // Walls carry inward normals: keep only the far ones, so the near
            // walls never occlude the interior.
            if Vec.dot n viewDir <= 0.0f then discard ()

            let lightDir = Vec.normalize uniform.lightDir
            let t = uniform.time * uniform.causticSpd

            // Project the point back up along the light to where it crossed the
            // surface, so caustics line up between floor and walls.
            let drop = max (SURFY - v.world.Y) 0.0f
            let lxz = V2f(lightDir.X, lightDir.Z) / max lightDir.Y 0.25f
            let surf = V2f(v.world.X, v.world.Z) + lxz * drop
            let warp =
                V2f(
                    vnoise (surf * 1.3f + V2f(t * 0.20f)),
                    vnoise (surf * 1.3f - V2f(t * 0.17f))
                ) - V2f(0.5f)
            let p = surf * 2.0f + warp * 0.5f
            let caus =
                caustic p t * uniform.causticI
                * (0.45f + 0.85f * vnoise (surf * 0.85f + V2f(t * 0.05f, 0.0f)))
            // Sunlight pool: brightest where the beam that entered near the box
            // centre lands, fading toward the corners.
            let pool = exp (-(Vec.dot surf surf) * 0.16f)
            let sun = 0.30f + 0.70f * pool

            let baseCol =
                if v.kind < 0.5f then
                    // Sand: two noise scales, coarse dunes plus grain.
                    let g1 = vnoise (V2f(v.world.X, v.world.Z) * 4.5f)
                    let g2 = vnoise (V2f(v.world.X, v.world.Z) * 26.0f)
                    let b0 =
                        Fun.Lerp(
                            g1 * 0.75f + g2 * 0.25f,
                            V3f(0.60f, 0.56f, 0.47f),
                            V3f(0.82f, 0.78f, 0.65f)
                        )
                    // Contact shadow where the floor meets the walls.
                    let edge = min (BOXH - abs v.world.X) (BOXH - abs v.world.Z)
                    b0 * (0.55f + 0.45f * Fun.Smoothstep(edge, 0.0f, 1.1f))
                else
                    let g1 = vnoise (V2f(v.world.X, v.world.Z) * 3.5f + V2f(v.world.Y * 2.5f))
                    Fun.Lerp(g1, V3f(0.24f, 0.28f, 0.29f), V3f(0.36f, 0.41f, 0.42f))

            let base1 = baseCol * (0.45f + 0.85f * sun)
            let base2 = base1 + caus * V3f(0.85f, 0.97f, 1.0f) * 4.0f * sun

            // Beer-Lambert: the deeper the point, the more red is absorbed first.
            let att = exp (-uniform.absorb * drop)
            let water = V3f(0.050f, 0.200f, 0.240f)
            let col0 = Fun.Lerp(att, water, base2)
            // Underwater haze with distance.
            let d = Vec.Length(uniform.camPos - v.world)
            let col = Fun.Lerp(clamp 0.0f 0.45f ((d - 9.0f) / 30.0f), col0, water)
            return V4f(col, 1.0f)
        }
