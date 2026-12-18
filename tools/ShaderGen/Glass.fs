namespace ShaderGen

open Aardvark.Base
open FShade

/// F# port of the hand-written WGSL glass-pane shader from `samples/OceanCube.fs`
/// (fresnel sheen + bright rim at the pane borders).
module Glass =

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj
        member x.camPos : V3f = uniform?Globals?camPos

    type GlassVertex =
        {
            [<Semantic("Pos")>] p : V3f
            [<Semantic("Nrm")>] n : V3f
            [<Semantic("Uv")>] uv : V2f
        }

    type GlassVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("World")>] world : V3f
            [<Semantic("Nrm")>] nrm : V3f
            [<Semantic("Uv")>] uv : V2f
        }

    let vertexShader (v : GlassVertex) =
        vertex {
            return {
                clip = uniform.proj * (uniform.view * V4f(v.p, 1.0f))
                world = v.p
                nrm = v.n
                uv = v.uv
            }
        }

    let fragmentShader (v : GlassVarying) =
        fragment {
            let viewDir = Vec.normalize (uniform.camPos - v.world)
            let n = Vec.normalize v.nrm
            let ndv = Vec.dot n viewDir
            // Outward normals: only the panes between us and the water are drawn.
            if ndv <= 0.0f then discard ()

            let fres = Fun.Pow(1.0f - ndv, 4.0f)
            let e = max (abs (v.uv.X * 2.0f - 1.0f)) (abs (v.uv.Y * 2.0f - 1.0f))
            // Thin rim only: an 8% band on a 6-unit pane is a 25 cm white slab.
            let rim = Fun.Smoothstep(e, 0.988f, 1.0f)
            let col =
                V3f(0.55f, 0.75f, 0.90f) * (0.06f + 0.50f * fres)
                + V3f(0.82f, 0.94f, 1.0f) * rim * 1.2f
            let a = 0.015f + 0.16f * fres + rim * 0.45f
            return V4f(col, clamp 0.0f 0.85f a)
        }
