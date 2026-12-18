/// The L-system demo's three shader modules (build: grammar expansion + turtle,
/// animate: chain walk + wind, render: instance quads) re-expressed as eager F#
/// building the IR through Wgsl.Dsl: the phase-3 port of
/// tools/ShaderGen/LSystem.fs from the webgpu-playground FShade.WGSL pipeline.
///
/// Shared file like StarryBackground.fs: compiled by tests/Wgsl.Golden.Tests
/// (committed port golds), by the -t Spike runner (Fable byte-compare) and by
/// the webgpu-playground demo (in-app assembly, branch port-fable-generator).
///
/// Each pass has its own Params scope; uniform fields are declared in the
/// metadata's (alphabetical) field order and the storage buffers in the
/// metadata's binding order (the layout sorts storages by name, which matches).
/// Declares are entry-scoped: everything that changes inside a loop or a
/// conditional is an inlined expression or an Assign of an entry-level var.
module LSystemShaders

open Wgsl
open Wgsl.Dsl

// ------------------------------------------------------------------
// Shared types and constants (identical numbers to the host source)
// ------------------------------------------------------------------

let private boundsType (m : Shader) : CType =
    m.Struct("Bounds", [ CType.f32, "minX"; CType.f32, "maxX"; CType.f32, "minY"; CType.f32, "maxY" ])

let private segmentType (m : Shader) : CType =
    m.Struct("Segment",
        [ CType.f32, "ax"; CType.f32, "ay"; CType.f32, "bx"; CType.f32, "by"
          CType.i32, "parent"; CType.f32, "restAngle"; CType.f32, "length"
          CType.f32, "depth"; CType.f32, "order"; CType.i32, "chain" ])

let private animSegmentType (m : Shader) : CType =
    m.Struct("AnimSegment",
        [ CType.f32, "ax"; CType.f32, "ay"; CType.f32, "bx"; CType.f32, "by"
          CType.f32, "depth"; CType.f32, "order" ])

/// SegmentLength 0.085 * RefLengthFactor 0.8788972... inlined by the host.
let private segLen = 0.07470626384019852
/// The host's start angle constant (f32 print of 90° as it was authored).
let private startAngle = 1.570796251296997
/// Turtle start y (world).
let private startY = -0.949999988079071
let private minusFactor = 0.9276812076568604
let private plusFactor = 1.1583597660064697

// ASCII symbol codes used by the grammar buffer.
let private sF = u 70u
let private sPlus = u 43u
let private sMinus = u 45u
let private sOpen = u 91u
let private sClose = u 93u
let private sX = u 88u

// ------------------------------------------------------------------
// build: grammar expansion (bufA/bufB ping-pong) then the turtle pass
// ------------------------------------------------------------------

let buildLSystemBuild () : CModule =
    let m = Shader("lsystem_build")

    let boundsTy = boundsType m
    let stackTy =
        m.Struct("StackEntry",
            [ CType.f32, "px"; CType.f32, "py"; CType.f32, "angle"
              CType.i32, "parent"; CType.f32, "parentAngle"; CType.f32, "depth" ])
    let segTy = segmentType m

    // Registration order follows the metadata bindings: bounds, bufA, bufB,
    // meta, segments, stack (the layout sorts by name, which is that order).
    let bounds = m.StorageRW("bounds", boundsTy)
    let bufA = m.StorageRW("bufA", CType.u32)
    let bufB = m.StorageRW("bufB", CType.u32)
    let meta = m.StorageRW("meta", CType.u32)
    let segments = m.StorageRW("segments", segTy)
    let stack = m.StorageRW("stack", stackTy)

    let angle = m.Uniform("angle", CType.f32)
    let depth = m.Uniform("depth", CType.f32)

    m.Compute("cs_main", 1, 1, 1, fun () ->
        // --- grammar expansion -----------------------------------------
        m.Add(storagePut bufA (i 0) (u 88u))
        let len = m.Declare("len", i 1)
        let last = m.Declare("last", toI32 depth - i 1)
        let outLen = m.Declare("outLen", i 0)

        // one emit+advance per produced symbol
        let emit (sym : E) : CStatement list =
            [ storagePut bufB outLen sym; m.Assign(outLen, outLen + i 1) ]

        // X -> F+[[X]-X]-F[-FX]+X
        let xRule =
            [ sF; sPlus; sOpen; sOpen; sX; sClose; sMinus; sX; sClose; sMinus
              sF; sOpen; sMinus; sF; sX; sClose; sPlus; sX ]
            |> List.collect emit

        m.Add(m.ForVar("g", i 0, last, fun _ ->
            m.Seq [
                m.Assign(outLen, i 0)
                m.ForVar("i", i 0, len - i 1, fun iv ->
                    let s = storageAt bufA iv
                    m.If(eq s sF,
                        m.Seq(emit sF @ emit sF),
                        m.If(eq s sX,
                            m.Seq xRule,
                            m.Seq(emit s))))
                m.Assign(len, outLen)
                m.ForVar("i1", i 0, len - i 1, fun iv ->
                    storagePut bufA iv (storageAt bufB iv))
            ]))

        // --- turtle pass ------------------------------------------------
        let minusAngle = m.Declare("minusAngle", angle * f minusFactor)
        let px = m.Declare("px", f 0.0)
        let py = m.Declare("py", f startY)
        let ang = m.Declare("ang", f startAngle + minusAngle)
        let parent = m.Declare("parent", i -1)
        let parentAngle = m.Declare("parentAngle", f startAngle)
        let branchDepth = m.Declare("branchDepth", f 0.0)
        let sp = m.Declare("sp", i 0)
        let segCount = m.Declare("segCount", i 0)
        let minX = m.Declare("minX", f 0.0)
        let maxX = m.Declare("maxX", f 0.0)
        let minY = m.Declare("minY", f startY)
        let maxY = m.Declare("maxY", f startY)

        let segStep = f segLen

        let track = fun (lo : E) (hi : E) (v : E) ->
            [ m.If(lt v lo, m.Assign(lo, v), m.Nop)
              m.If(gt v hi, m.Assign(hi, v), m.Nop) ]

        m.Add(m.ForVar("i2", i 0, len - i 1, fun iv ->
            let s1 = storageAt bufA iv
            let nx = px + cos ang * segStep
            let ny = py + sin ang * segStep
            m.Seq [
                m.If(eq s1 sF,
                    m.Seq [
                        m.If(lt segCount (i 32768),
                            m.Seq [
                                let chain =
                                    condE (ge parent (i 0))
                                        (field "chain" (storageAt segments parent) + i 1) (i 1)
                                storagePut segments segCount
                                    (ctor segTy [ px; py; nx; ny; parent; ang - parentAngle
                                                  segStep; branchDepth; toF32 segCount; chain ])
                                m.Seq(track minX maxX px @ track minY maxY py
                                      @ track minX maxX nx @ track minY maxY ny)
                                m.Assign(parent, segCount)
                                m.Assign(segCount, segCount + i 1)
                            ],
                            m.Nop)
                        m.Assign(px, nx)
                        m.Assign(py, ny)
                        m.Assign(parentAngle, ang)
                    ],
                    m.If(eq s1 sPlus,
                        m.Assign(ang, ang - (angle * f plusFactor)),
                        m.If(eq s1 sMinus,
                            m.Assign(ang, ang + minusAngle),
                            m.If(eq s1 sOpen,
                                m.If(lt sp (i 256),
                                    m.Seq [
                                        storagePut stack sp
                                            (ctor stackTy [ px; py; ang; parent; parentAngle; branchDepth ])
                                        m.Assign(sp, sp + i 1)
                                        m.Assign(branchDepth, branchDepth + f 1.0)
                                    ],
                                    m.Nop),
                                m.If(eq s1 sClose,
                                    m.If(gt sp (i 0),
                                        m.Seq [
                                            m.Assign(sp, sp - i 1)
                                            m.Assign(px, field "px" (storageAt stack sp))
                                            m.Assign(py, field "py" (storageAt stack sp))
                                            m.Assign(ang, field "angle" (storageAt stack sp))
                                            m.Assign(parent, field "parent" (storageAt stack sp))
                                            m.Assign(parentAngle, field "parentAngle" (storageAt stack sp))
                                            m.Assign(branchDepth, field "depth" (storageAt stack sp))
                                        ],
                                        m.Nop),
                                    m.Nop)))))
            ]))

        m.Add(storagePut meta (i 0) (toU32 segCount))
        m.Add(storagePut bounds (i 0) (ctor boundsTy [ minX; maxX; minY; maxY ]))
    )

    m.Build()

// ------------------------------------------------------------------
// animate: per-segment chain walk (2x2 matrix + translation) and wind
// ------------------------------------------------------------------

let buildLSystemAnimate () : CModule =
    let m = Shader("lsystem_animate")

    let boundsTy = boundsType m
    let animTy = animSegmentType m
    let segTy = segmentType m

    let animated = m.StorageRW("animated", animTy)
    let bounds = m.Storage("bounds", boundsTy)
    let meta = m.Storage("meta", CType.u32)
    let segments = m.Storage("segments", segTy)

    let growth = m.Uniform("growth", CType.f32)
    let time = m.Uniform("time", CType.f32)
    let wind = m.Uniform("wind", CType.f32)

    m.Compute("cs_main", 64, 1, 1, fun () ->
        let idx = m.Declare("i", toI32 (x globalInvocationId))
        let count = m.Declare("count", toI32 (storageAt meta (i 0)))
        // seg/b are read unconditionally at entry scope; the results are only
        // used inside the count guard (the host reads them inside it, same
        // values whenever the guard holds).
        let seg = m.Declare("seg", storageAt segments idx)
        let b = m.Declare("b", storageAt bounds (i 0))

        let j = m.Declare("j", idx)
        let m01 = m.Declare("m01", f 0.0)
        let m11 = m.Declare("m11", f 1.0)
        let tx = m.Declare("tx", f 0.0)
        let ty = m.Declare("ty", f 0.0)
        // staging vars: the new components all depend on the old ones, so
        // compute into temporaries before assigning back (mirrors the host's
        // n01/n11/ntx/nty locals)
        let m01n = m.Declare("m01n", f 0.0)
        let m11n = m.Declare("m11n", f 0.0)
        let txn = m.Declare("txn", f 0.0)
        let typ = m.Declare("typ", f 0.0)

        m.Add(
            m.If(lt idx count,
                m.Seq [
                    // walk the parent chain, accumulating rotation and offset
                    m.ForVar("k", i 0, field "chain" seg - i 1, fun _ ->
                        m.If(ge j (i 0),
                            m.Seq [
                                let s = storageAt segments j
                                let p = storageAt segments (field "parent" s)
                                let parentLength =
                                    condE (ge (field "parent" s) (i 0))
                                        (field "length" p
                                         * clamp (f 0.0) (f 1.0)
                                             (growth * toF32 count - field "order" p))
                                        (f 0.0)
                                let c = cos (field "restAngle" s)
                                let sn = sin (field "restAngle" s)
                                // read the old values before assigning: the
                                // new components all depend on the old ones
                                let n01 = c * m01 - sn * m11
                                let n11 = sn * m01 + c * m11
                                let ntx = c * tx - sn * ty
                                let nty = (sn * tx + c * ty) + parentLength
                                m.Seq [
                                    m.Assign(m01n, n01)
                                    m.Assign(m11n, n11)
                                    m.Assign(txn, ntx)
                                    m.Assign(typ, nty)
                                    m.Assign(m01, m01n)
                                    m.Assign(m11, m11n)
                                    m.Assign(tx, txn)
                                    m.Assign(ty, typ)
                                    m.Assign(j, field "parent" s)
                                ]
                            ],
                            m.Nop))

                    let grow =
                        clamp (f 0.0) (f 1.0) (growth * toF32 count - field "order" seg)
                    // host: ay0 = ty - 0.95 (startY already carries the sign)
                    let ay0 = ty + f startY
                    let by0 = (ty + f startY) + (m11 * field "length" seg) * grow
                    let treeHeight = maxE (f 0.001) (field "maxY" b - field "minY" b)
                    let windAmt = ((wind * f 0.05) * treeHeight) * sin (time * f 1.1)
                    let hfA = clamp (f 0.0) (f 1.0) ((ay0 - field "minY" b) / treeHeight)
                    let hfB = clamp (f 0.0) (f 1.0) ((by0 - field "minY" b) / treeHeight)

                    storagePut animated idx
                        (ctor animTy [ tx + ((windAmt * hfA) * hfA); ay0
                                       tx + ((m01 * field "length" seg) * grow) + ((windAmt * hfB) * hfB)
                                       by0; field "depth" seg; field "order" seg ])
                ],
                // out-of-range instances collapse to an order-1e9 degenerate
                // quad, exactly like the host
                m.Seq [
                    storagePut animated idx
                        (ctor animTy [ f 0.0; f 0.0; f 0.0; f 0.0; f 0.0; f 1000000000.0 ])
                ]))
    )

    m.Build()

// ------------------------------------------------------------------
// render: one instanced quad per animated segment, bounds-fitted
// ------------------------------------------------------------------

let buildLSystem () : CModule =
    let m = Shader("lsystem")

    let boundsTy = boundsType m
    let animTy = animSegmentType m

    let animated = m.Storage("animated", animTy)
    let bounds = m.Storage("bounds", boundsTy)

    let maxDepth = m.Uniform("maxDepth", CType.f32)
    let zoom = m.Uniform("zoom", CType.f32)

    m.Entry("vs_main", fun () ->
        let corner = m.Input("Corner", CType.vec2)
        let instId = m.Input("InstanceId", CType.u32)

        let seg = m.Declare("seg", storageAt animated (toI32 instId))
        let b = m.Declare("b", storageAt bounds (i 0))
        let centerX = m.Declare("centerX", f 0.5 * (field "minX" b + field "maxX" b))
        let centerY = m.Declare("centerY", f 0.5 * (field "minY" b + field "maxY" b))
        let scale =
            m.Declare("scale",
                (f 1.9
                 / maxE (f 0.001)
                     (maxE (field "maxX" b - field "minX" b) (field "maxY" b - field "minY" b)))
                * zoom)
        let ax = m.Declare("ax", (field "ax" seg - centerX) * scale)
        let ay = m.Declare("ay", (field "ay" seg - centerY) * scale)
        let dx = m.Declare("dx", ((field "bx" seg - centerX) * scale) - ax)
        let dy = m.Declare("dy", ((field "by" seg - centerY) * scale) - ay)
        let len = m.Declare("len", sqrt (dx * dx + dy * dy))
        let inv = m.Declare("inv", condE (gt len (f 0.000001)) (f 1.0 / len) (f 0.0))
        let dirX = m.Declare("dirX", dx * inv)
        let dirY = m.Declare("dirY", dy * inv)
        let t =
            m.Declare("t",
                clamp (f 0.0) (f 1.0) (field "depth" seg / maxE (f 1.0) maxDepth))
        let w =
            m.Declare("w",
                condE (gt len (f 0.000001)) (f 0.0045 * (f 1.0 - (f 0.65 * t))) (f 0.0))

        m.WriteOut("Color", CType.vec3,
            lerp t
                (vec3E (f 0.52) (f 0.64) (f 0.34))
                (vec3E (f 0.82) (f 0.9) (f 0.62)))
        m.WriteOut("Positions", CType.vec4,
            vec4E
                (ax + (dirX * (x corner * len)) + ((-dirY) * (y corner * w)))
                (ay + (dirY * (x corner * len)) + (dirX * (y corner * w)))
                (f 0.0) (f 1.0))
    )

    m.Entry("fs_main", fun () ->
        let c = m.Input("Color", CType.vec3)
        m.WriteOut("Colors", CType.vec4, vec4E (x c) (y c) (z c) (f 1.0))
    )

    m.Build()
