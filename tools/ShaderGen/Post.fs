namespace ShaderGen

open Aardvark.Base
open FShade

/// Fullscreen Sobel outline composite over the flower's hatch and normal
/// buffers (port of the original `pencilLines.frag.glsl`).
module Post =

    type UniformScope with
        member x.outline : float32 = uniform?Globals?outline
        member x.texelSize : V2f = uniform?Globals?texelSize

    let diffuse =
        sampler2d {
            texture uniform?DiffuseTexture
            filter Filter.MinMagLinear
            addressU WrapMode.Clamp
            addressV WrapMode.Clamp
        }

    let normals =
        sampler2d {
            texture uniform?NormalsTexture
            filter Filter.MinMagLinear
            addressU WrapMode.Clamp
            addressV WrapMode.Clamp
        }

    type PostVertex =
        {
            [<VertexId>] id : int
        }

    type PostVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Uv")>] uv : V2f
        }

    let vertexShader (v : PostVertex) =
        vertex {
            let p =
                match v.id with
                | 0 -> V2f(-1.0f, -1.0f)
                | 1 -> V2f(3.0f, -1.0f)
                | _ -> V2f(-1.0f, 3.0f)

            return {
                clip = V4f(p, 0.0f, 1.0f)
                uv = V2f(p.X * 0.5f + 0.5f, 0.5f - p.Y * 0.5f)
            }
        }

    [<ReflectedDefinition>]
    let luma (c : V3f) =
        Vec.dot c (V3f(0.299f, 0.587f, 0.114f))

    [<ReflectedDefinition>]
    let nval (uv : V2f) =
        luma (normals.SampleLevel(uv, 0.0f).XYZ)

    let fragmentShader (v : PostVarying) =
        fragment {
            let texel = uniform.texelSize
            let s00 = nval (v.uv + texel * V2f(-1.0f, -1.0f))
            let s10 = nval (v.uv + texel * V2f(0.0f, -1.0f))
            let s20 = nval (v.uv + texel * V2f(1.0f, -1.0f))
            let s01 = nval (v.uv + texel * V2f(-1.0f, 0.0f))
            let s21 = nval (v.uv + texel * V2f(1.0f, 0.0f))
            let s02 = nval (v.uv + texel * V2f(-1.0f, 1.0f))
            let s12 = nval (v.uv + texel * V2f(0.0f, 1.0f))
            let s22 = nval (v.uv + texel * V2f(1.0f, 1.0f))
            let gx = (s20 + 2.0f * s21 + s22) - (s00 + 2.0f * s01 + s02)
            let gy = (s02 + 2.0f * s12 + s22) - (s00 + 2.0f * s10 + s20)
            let g = gx * gx + gy * gy
            let edge = Fun.Smoothstep(g, 0.0f, 0.03f) * uniform.outline
            let baseCol = diffuse.SampleLevel(v.uv, 0.0f).XYZ
            let lineColor = V3f(0.32f, 0.12f, 0.2f)
            return V4f(Fun.Lerp(edge, baseCol, lineColor), 1.0f)
        }
