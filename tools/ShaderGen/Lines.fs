namespace ShaderGen

open Aardvark.Base
open FShade

/// Cube wireframe: 12 lines, additive, translucent cyan.
module Lines =

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj

    type LineVertex =
        {
            [<Semantic("Pos")>] p : V3f
        }

    type LineVarying =
        {
            [<Position>] clip : V4f
        }

    let vertexShader (v : LineVertex) =
        vertex {
            return { clip = uniform.proj * (uniform.view * V4f(v.p, 1.0f)) }
        }

    let fragmentShader (_ : LineVarying) =
        fragment {
            return V4f(V3f(0.55f, 0.86f, 1.0f) * 0.30f, 0.30f)
        }
