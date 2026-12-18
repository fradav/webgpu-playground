/// The raytrace demo's three shader modules (compute trace against analytic
/// spheres + checkerboard floor, LDR present with exposure/tonemap, raw HDR
/// present) re-expressed as eager F# building the IR through Wgsl.Dsl: the
/// phase-3 port of tools/ShaderGen/Raytrace.fs from the webgpu-playground
/// FShade.WGSL pipeline.
///
/// First port with struct-valued module functions (the Hit record lowers to
/// a WGSL struct returned by hitSphere/hitPlane/sceneHit, mirroring the
/// host's ShaderGen_Raytrace_Hit); branches return structs directly because
/// WGSL select() is not defined on structs.
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port golds), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
module RaytraceShaders

open Wgsl
open Wgsl.Dsl

// The Fn bodies pattern-match their argument list; arity is guaranteed by the
// adjacent CType * string parameter list, so the exhaustiveness warning is
// noise here (same convention as FlowerShaders).
#nowarn "25"

let private farAway : E = f 1.0e30

// ------------------------------------------------------------------
// trace: one primary ray per pixel, mirror bounces, linear HDR radiance
// written to the pixels storage buffer
// ------------------------------------------------------------------

let buildRaytrace () : CModule =
    let m = Shader("raytrace")

    let bounces = m.Uniform("bounces", CType.f32)
    let camDistance = m.Uniform("camDistance", CType.f32)
    let camPitch = m.Uniform("camPitch", CType.f32)
    let camYaw = m.Uniform("camYaw", CType.f32)
    let height = m.Uniform("height", CType.f32)
    let lightAzimuth = m.Uniform("lightAzimuth", CType.f32)
    let lightElevation = m.Uniform("lightElevation", CType.f32)
    let sphereSpeed = m.Uniform("sphereSpeed", CType.f32)
    let targetX = m.Uniform("targetX", CType.f32)
    let targetY = m.Uniform("targetY", CType.f32)
    let targetZ = m.Uniform("targetZ", CType.f32)
    let time = m.Uniform("time", CType.f32)
    let width = m.Uniform("width", CType.f32)

    let pixels = m.StorageRW("pixels", CType.vec4)

    let hitTy =
        m.Struct("Hit",
            [ CType.f32, "t"; CType.vec3, "p"; CType.vec3, "n"
              CType.vec3, "albedo"; CType.f32, "metal" ])

    let miss = [ farAway; v3all 0.0; v3all 0.0; v3all 0.0; f 0.0 ]

    // declaration order == emission order; mirrors the host's fn order
    // (triangle, filteredSquare, sphereT, hitPlane, hitSphere, sceneHit, sky)

    let triangle =
        m.Fn("triangle", CType.f32, [ CType.f32, "x" ], function
            | [ x ] -> m.Ret (f 1.0 - f 4.0 * abs (fract x - f 0.5))
            | _ -> failwith "triangle/1")

    let filteredSquare =
        m.Fn("filteredSquare", CType.f32, [ CType.f32, "x"; CType.f32, "w" ], function
            | [ x; w ] ->
                let h = m.Declare("h", f 0.5 * w)
                m.If(lt w (f 1.0e-4),
                    m.Ret (condE (lt (fract x) (f 0.5)) (f 1.0) (f -1.0)),
                    m.Ret ((triangle [ x + h ] - triangle [ x - h ]) / (f 4.0 * w)))
            | _ -> failwith "filteredSquare/2")

    let sphereT =
        m.Fn("sphereT", CType.f32,
            [ CType.vec3, "ro"; CType.vec3, "rd"; CType.vec3, "c"; CType.f32, "r" ],
            function
            | [ ro; rd; c; r ] ->
                let oc = m.Declare("oc", ro - c)
                let b = m.Declare("b", dot oc rd)
                let disc = m.Declare("disc", b * b - (dot oc oc - r * r))
                let sq = m.Declare("sq", sqrt disc)
                let t0 = m.Declare("t0", -b - sq)
                let t1 = m.Declare("t1", -b + sq)
                m.If(lt disc (f 0.0),
                    m.Ret (f -1.0),
                    m.If(gt t0 (f 0.002),
                        m.Ret t0,
                        m.If(gt t1 (f 0.002), m.Ret t1, m.Ret (f -1.0))))
            | _ -> failwith "sphereT/4")

    let hitPlane =
        m.Fn("hitPlane", hitTy, [ CType.vec3, "ro"; CType.vec3, "rd" ], function
            | [ ro; rd ] ->
                let t = m.Declare("t", condE (lt (y rd) (f -0.001)) (- (y ro) / y rd) (f -1.0))
                let p = m.Declare("p", ro + rd * t)
                // footprint of one pixel on the floor, used to fade the
                // checker to its average grey near the horizon
                let w =
                    m.Declare("w",
                        (t * (f 1.56 / maxE (f 1.0) height) / maxE (f 0.05) (- (y rd)))
                        * f 0.75)
                let cx = m.Declare("cx", filteredSquare [ x p * f 0.75; w ])
                let cz = m.Declare("cz", filteredSquare [ z p * f 0.75; w ])
                let checker = f 0.39 - f 0.23 * cx * cz
                m.If(gt t (f 0.002),
                    m.Ret (ctor hitTy
                        [ t; p; vec3E (f 0.0) (f 1.0) (f 0.0); vec3E checker checker checker; f 0.65 ]),
                    m.Ret (ctor hitTy miss))
            | _ -> failwith "hitPlane/2")

    let hitSphere =
        m.Fn("hitSphere", hitTy,
            [ CType.vec3, "ro"; CType.vec3, "rd"; CType.vec3, "c"; CType.f32, "r"
              CType.vec3, "albedo"; CType.f32, "metal" ],
            function
            | [ ro; rd; c; r; albedo; metal ] ->
                let t = m.Declare("t", sphereT [ ro; rd; c; r ])
                let p = m.Declare("p", ro + rd * t)
                m.If(gt t (f 0.0),
                    m.Ret (ctor hitTy [ t; p; normalize (p - c); albedo; metal ]),
                    m.Ret (ctor hitTy miss))
            | _ -> failwith "hitSphere/6")

    let sceneHit =
        m.Fn("sceneHit", hitTy, [ CType.vec3, "ro"; CType.vec3, "rd" ], function
            | [ ro; rd ] ->
                let t = m.Declare("t", time * sphereSpeed)
                let s1 =
                    m.Declare("s1",
                        hitSphere [ ro; rd
                                    vec3E (f -1.15) (f 0.62 + f 0.18 * sin (t * f 0.9)) (f 0.10)
                                    f 0.55; vec3E (f 0.86) (f 0.24) (f 0.18); f 0.05 ])
                let s2 =
                    m.Declare("s2",
                        hitSphere [ ro; rd; vec3E (f 0.95) (f 0.48) (f -0.25); f 0.46;
                                    vec3E (f 0.92) (f 0.92) (f 0.96); f 1.0 ])
                let s3 =
                    m.Declare("s3",
                        hitSphere [ ro; rd; vec3E (f 0.05) (f 0.36) (f 0.95); f 0.34;
                                    vec3E (f 0.96) (f 0.74) (f 0.18); f 0.9 ])
                let floorHit = m.Declare("floorHit", hitPlane [ ro; rd ])
                m.If(andL (andL (lt (field "t" s1) (field "t" s2)) (lt (field "t" s1) (field "t" s3)))
                        (lt (field "t" s1) (field "t" floorHit)),
                    m.Ret s1,
                    m.If(andL (lt (field "t" s2) (field "t" s3)) (lt (field "t" s2) (field "t" floorHit)),
                        m.Ret s2,
                        m.If(lt (field "t" s3) (field "t" floorHit),
                            m.Ret s3,
                            m.Ret floorHit)))
            | _ -> failwith "sceneHit/2")

    let sky =
        m.Fn("sky", CType.vec3, [ CType.vec3, "rd" ], function
            | [ rd ] ->
                m.Ret (lerp (clamp (f 0.0) (f 1.0) (y rd * f 0.5 + f 0.5))
                             (vec3E (f 0.015) (f 0.022) (f 0.045))
                             (vec3E (f 0.22) (f 0.42) (f 0.82)))
            | _ -> failwith "sky/1")

    m.Compute("cs_main", 8, 8, 1, fun () ->
        let gid = m.Declare("gid", globalInvocationId)
        let w = m.Declare("w", toI32 width)
        let h = m.Declare("h", toI32 height)
        let fw = m.Declare("fw", toF32 w)
        let fh = m.Declare("fh", toF32 h)
        let aspect = m.Declare("aspect", fw / fh)
        let target = m.Declare("target", vec3E targetX targetY targetZ)
        let cp = m.Declare("cp", cos camPitch)
        let camPos =
            m.Declare("camPos",
                target + vec3E (camDistance * cp * sin camYaw)
                               (camDistance * sin camPitch)
                               (camDistance * cp * cos camYaw))
        let fwd = m.Declare("fwd", normalize (target - camPos))
        let right = m.Declare("right", normalize (cross fwd (vec3E (f 0.0) (f 1.0) (f 0.0))))
        let up = m.Declare("up", cross right fwd)
        let lightDir =
            m.Declare("lightDir",
                normalize (vec3E (cos lightAzimuth * cos lightElevation)
                                 (sin lightElevation)
                                 (sin lightAzimuth * cos lightElevation)))
        // loop-carried state must be declared at entry scope and assigned in
        // the loop (flat Declare rule); the struct slot gets a miss value
        let col = m.Declare("col", v3all 0.0)
        let throughput = m.Declare("throughput", v3all 1.0)
        let ro = m.Declare("ro", camPos)
        let rdir = m.Declare("rdir", v3all 0.0)
        let alive = m.Declare("alive", b true)
        let hit = m.Declare("hit", ctor hitTy miss)
        let n = m.Declare("n", v3all 0.0)
        let shadow = m.Declare("shadow", ctor hitTy miss)
        let lit = m.Declare("lit", f 0.0)
        let ndl = m.Declare("ndl", f 0.0)
        m.Add(
            m.If(andL (lt (x gid) w) (lt (y gid) h),
                m.Seq [
                    m.Assign(rdir,
                        normalize (fwd
                            + right * ((toF32 (x gid) + f 0.5) / fw * f 2.0 - f 1.0) * aspect * f 0.78
                            + up * ((f 1.0 - (toF32 (y gid) + f 0.5) / fh * f 2.0) * f 0.78)))
                    m.ForVar("i", i 0, toI32 bounces - i 1, fun _ ->
                        m.If(alive,
                            m.Seq [
                                m.Assign(hit, sceneHit [ ro; rdir ])
                                m.If(gt (field "t" hit) (f 5.0e29),
                                    m.Seq [
                                        m.Assign(col, col + throughput * sky [ rdir ])
                                        m.Assign(alive, b false)
                                    ],
                                    m.Seq [
                                        m.Assign(n, field "n" hit)
                                        m.Assign(shadow,
                                            sceneHit [ field "p" hit + n * f 0.003; lightDir ])
                                        m.Assign(lit,
                                            condE (gt (field "t" shadow) (f 5.0e29)) (f 1.0) (f 0.0))
                                        m.Assign(ndl, maxE (f 0.0) (dot n lightDir))
                                        m.Assign(col,
                                            col + throughput * field "albedo" hit
                                                  * (f 0.04 + f 0.96 * ndl * lit))
                                        m.If(gt (field "metal" hit) (f 0.5),
                                            m.Seq [
                                                m.Assign(rdir, reflect rdir n)
                                                m.Assign(ro, field "p" hit + n * f 0.003)
                                                m.Assign(throughput,
                                                    throughput * field "albedo" hit * field "metal" hit)
                                            ],
                                            m.Assign(alive, b false))
                                    ])
                            ],
                            m.Nop))
                    storagePut pixels (y gid * w + x gid)
                        (vec4E (x col) (y col) (z col) (f 1.0))
                ],
                m.Nop)))

    m.Build()

// ------------------------------------------------------------------
// present passes: fullscreen triangle copying the pixels buffer to the
// canvas, LDR (exposure + exposure tonemap + gamma) or raw HDR
// ------------------------------------------------------------------

let private presentVertex (m : Shader) =
    m.Entry("vs_main", fun () ->
        let id = m.Input("VertexId", CType.u32)
        let id32 = m.Declare("id32", toI32 id)
        let px =
            m.Declare("x",
                condE (eq id32 (i 1)) (f 3.0) (condE (eq id32 (i 0)) (f -1.0) (f -1.0)))
        let py =
            m.Declare("y",
                condE (eq id32 (i 1)) (f -1.0) (condE (eq id32 (i 0)) (f -1.0) (f 3.0)))
        m.WriteOut("Positions", CType.vec4, vec4E px py (f 0.0) (f 1.0))
        m.WriteOut("UV", CType.vec2, vec2E ((px + f 1.0) * f 0.5) ((f 1.0 - py) * f 0.5))
    )

/// storage index of the pixel under uv, clamped to the image
let private pixelIndex (width : E) (height : E) (uv : E) =
    let w = toI32 width
    let h = toI32 height
    let px = minE (w - i 1) (maxE (i 0) (toI32 (x uv * toF32 w)))
    let py = minE (h - i 1) (maxE (i 0) (toI32 (y uv * toF32 h)))
    py * w + px

let buildPresent () : CModule =
    let m = Shader("raytrace-present")

    let exposure = m.Uniform("exposure", CType.f32)
    let height = m.Uniform("height", CType.f32)
    let width = m.Uniform("width", CType.f32)

    let pixels = m.Storage("pixels", CType.vec4)

    presentVertex m

    m.Entry("fs_main", fun () ->
        let uv = m.Input("UV", CType.vec2)
        let c =
            m.Declare("c", xyz (storageAt pixels (pixelIndex width height uv)) * exposure)
        let mapped =
            m.Declare("mapped",
                vec3E (f 1.0 - exp (- x c)) (f 1.0 - exp (- y c)) (f 1.0 - exp (- z c)))
        m.WriteOut("Colors", CType.vec4,
            vec4E (sqrt (x mapped)) (sqrt (y mapped)) (sqrt (z mapped)) (f 1.0))
    )

    m.Build()

let buildPresentHdr () : CModule =
    let m = Shader("raytrace-present-hdr")

    let height = m.Uniform("height", CType.f32)
    let width = m.Uniform("width", CType.f32)

    let pixels = m.Storage("pixels", CType.vec4)

    presentVertex m

    m.Entry("fs_main", fun () ->
        let uv = m.Input("UV", CType.vec2)
        m.WriteOut("Colors", CType.vec4, storageAt pixels (pixelIndex width height uv))
    )

    m.Build()
