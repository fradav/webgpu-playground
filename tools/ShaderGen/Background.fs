namespace ShaderGen

open Aardvark.Base
open FShade

/// Studio background for the ocean cube: a fullscreen triangle generated from
/// the vertex index (no vertex buffer), with a vertical gradient and a soft
/// pool of light behind the cube.
module Background =

    type BgVertex =
        {
            [<VertexId>] id : int
        }

    type BgVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Uv")>] uv : V2f
        }

    let vertexShader (v : BgVertex) =
        vertex {
            let p =
                match v.id with
                | 0 -> V2f(-1.0f, -3.0f)
                | 1 -> V2f(-1.0f, 1.0f)
                | _ -> V2f(3.0f, 1.0f)

            return {
                clip = V4f(p, 0.0f, 1.0f)
                uv = p * 0.5f + V2f(0.5f)
            }
        }

    let fragmentShader (v : BgVarying) =
        fragment {
            let top = V3f(0.040f, 0.062f, 0.085f)
            let bot = V3f(0.105f, 0.140f, 0.165f)
            let col = Fun.Lerp(Fun.Smoothstep(v.uv.Y, 0.0f, 1.0f), bot, top)
            let d = (v.uv - V2f(0.5f, 0.54f)) * V2f(1.0f, 1.55f)
            let glow = 1.0f - Fun.Smoothstep(Vec.Length d, 0.0f, 0.60f)
            return V4f(col + V3f(0.070f, 0.140f, 0.175f) * glow, 1.0f)
        }
