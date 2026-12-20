/// Final HDR present pass for the starry night demo. The scene passes write
/// linear radiance to an rgba16float target; this pass applies exposure and
/// tone mapping once, after all additive star contributions have been blended.
module StarryPresent

open Wgsl
open Wgsl.Dsl

let buildStarryPresent () : CModule =
    let m = Shader("starry_present")

    let exposure = m.Uniform("exposure", CType.f32)
    let hdrTexture = m.Texture("hdrTexture")
    let hdrSampler = m.Sampler("hdrSampler")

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
        m.WriteOut("Uv", CType.vec2, vec2E (x p * f 0.5 + f 0.5) (f 0.5 - y p * f 0.5))
    )

    m.Entry("fs_main", fun () ->
        let uv = m.Input("Uv", CType.vec2)
        let hdr = m.Declare("hdr", xyz (sampleLevel hdrTexture hdrSampler uv (f 0.0)))
        let c = m.Declare("c", hdr * exposure)
        let mapped =
            m.Declare("mapped",
                vec3E (f 1.0 - exp (neg (x c)))
                      (f 1.0 - exp (neg (y c)))
                      (f 1.0 - exp (neg (z c))))
        m.WriteOut("Colors", CType.vec4,
            vec4E (sqrt (x mapped)) (sqrt (y mapped)) (sqrt (z mapped)) (f 1.0))
    )

    m.Build()
