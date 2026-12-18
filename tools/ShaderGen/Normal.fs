namespace ShaderGen

open Aardvark.Base
open FShade

/// Normal-buffer material for the flower's Sobel outline pass: the view-space
/// normal remapped to [0,1] (the three.js `MeshNormalMaterial` equivalent).
module Normal =

    type UniformScope with
        member x.view : M44f = uniform?Globals?view
        member x.proj : M44f = uniform?Globals?proj

    type NormalVertex =
        {
            [<Semantic("Pos")>] p : V3f
            [<Semantic("Nrm")>] n : V3f
        }

    type NormalVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Nrm")>] nrm : V3f
        }

    let vertexShader (v : NormalVertex) =
        vertex {
            let vp = uniform.view * V4f(v.p, 1.0f)
            let vn = uniform.view * V4f(v.n, 0.0f)
            return {
                clip = uniform.proj * vp
                nrm = vn.XYZ
            }
        }

    let fragmentShader (v : NormalVarying) =
        fragment {
            let n = Vec.normalize v.nrm
            return V4f(n * 0.5f + V3f(0.5f), 1.0f)
        }
