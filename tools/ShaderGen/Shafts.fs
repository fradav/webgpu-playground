namespace ShaderGen

open Aardvark.Base
open FShade

/// F# port of the hand-written WGSL light-shaft shader from `samples/OceanCube.fs`
/// (additive beams aligned with the sun direction).
module Shafts =

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj
        member x.camPos : V3f = uniform?Globals?camPos
        member x.lightDir : V3f = uniform?Globals?lightDir
        member x.time : float32 = uniform?Globals?time
        member x.shaftI : float32 = uniform?Globals?shaftI

    type ShaftVertex =
        {
            [<Semantic("Center")>] c : V3f
            [<Semantic("Seed")>] seed : float32
            [<Semantic("Corner")>] corner : V2f
        }

    type ShaftVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Local")>] local : V2f
            [<Semantic("Seed")>] seed : float32
        }

    let vertexShader (v : ShaftVertex) =
        vertex {
            let l = Vec.normalize uniform.lightDir
            let axis = Vec.normalize (V3f(l.X, -1.0f, l.Z))
            let toCam = Vec.normalize (uniform.camPos - v.c)
            let raw = Vec.cross axis toCam
            let right0 =
                if Vec.dot raw raw < 1e-6f then V3f(1.0f, 0.0f, 0.0f)
                else raw
            let right = Vec.normalize right0
            let w = 0.16f + Fun.Frac(v.seed * 7.3f) * 0.26f
            let h = 3.5f
            let pos = v.c + right * (v.corner.X * w) + axis * (v.corner.Y * h * 0.5f)
            return {
                clip = uniform.proj * (uniform.view * V4f(pos, 1.0f))
                local = v.corner
                seed = v.seed
            }
        }

    let fragmentShader (v : ShaftVarying) =
        fragment {
            let across = 1.0f - abs v.local.X
            let a0 = across * across
            // Brighter near the surface, gone before the floor.
            let top = Fun.Smoothstep(v.local.Y, -1.0f, 1.0f)
            let streak =
                0.55f + 0.45f * sin (v.local.X * 3.4f + v.seed * 21.0f + uniform.time * 0.7f)
            let a = uniform.shaftI * 0.24f * a0 * (0.30f + 0.70f * top) * streak
            let col = V3f(0.62f, 0.86f, 0.98f)
            return V4f(col * a, a)
        }
