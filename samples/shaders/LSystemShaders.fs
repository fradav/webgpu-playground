/// GPU L-system shaders. Grammar expansion is performed by Fable and uploaded
/// as symbols; these modules interpret the symbols with a 3D turtle, animate
/// the resulting hierarchy, and draw instanced branch quads.
module LSystemShaders

open Wgsl
open Wgsl.Dsl

// All storage structs contain only 32-bit scalar fields. Their sizes therefore
// match the host's explicit buffer strides without hidden vector alignment.
let private boundsType (m: Shader) : CType =
    m.Struct("Bounds",
        [ CType.f32, "minX"; CType.f32, "maxX"
          CType.f32, "minY"; CType.f32, "maxY"
          CType.f32, "minZ"; CType.f32, "maxZ" ])

/// World orientation columns followed by hierarchy and growth metadata.
let private segmentType (m: Shader) : CType =
    m.Struct("Segment",
        [ CType.f32, "x0"; CType.f32, "x1"; CType.f32, "x2"
          CType.f32, "y0"; CType.f32, "y1"; CType.f32, "y2"
          CType.f32, "z0"; CType.f32, "z1"; CType.f32, "z2"
          CType.i32, "parent"; CType.f32, "length"
          CType.f32, "depth"; CType.f32, "order"; CType.i32, "chain" ])

let private animSegmentType (m: Shader) : CType =
    m.Struct("AnimSegment",
        [ CType.f32, "ax"; CType.f32, "ay"; CType.f32, "az"
          CType.f32, "bx"; CType.f32, "by"; CType.f32, "bz"
          CType.f32, "depth"; CType.f32, "order" ])

let private stackType (m: Shader) : CType =
    m.Struct("StackEntry",
        [ CType.f32, "px"; CType.f32, "py"; CType.f32, "pz"
          CType.f32, "x0"; CType.f32, "x1"; CType.f32, "x2"
          CType.f32, "y0"; CType.f32, "y1"; CType.f32, "y2"
          CType.f32, "z0"; CType.f32, "z1"; CType.f32, "z2"
          CType.i32, "parent"; CType.f32, "depth" ])

let private segLen = 0.07470626384019852
let private startY = -0.949999988079071
let private minusFactor = 0.9276812076568604
let private plusFactor = 1.1583597660064697

let private sF = u 70u
let private sPlus = u 43u
let private sMinus = u 45u
let private sOpen = u 91u
let private sClose = u 93u
let private sAmp = u 38u       // &
let private sCircumflex = u 94u // ^
let private sBackslash = u 92u  // \
let private sSlash = u 47u      // /

/// A host-side orientation value. X/Y/Z are the world-space columns of the
/// local coordinate frame; Y is the turtle's forward direction.
type private Orientation =
    { X: E
      Y: E
      Z: E }

let private identityOrientation =
    { X = vec3E (f 1.0) (f 0.0) (f 0.0)
      Y = vec3E (f 0.0) (f 1.0) (f 0.0)
      Z = vec3E (f 0.0) (f 0.0) (f 1.0) }

let private orientationFields (o: Orientation) =
    [ x o.X; y o.X; z o.X
      x o.Y; y o.Y; z o.Y
      x o.Z; y o.Z; z o.Z ]

let private orientationOf (value: E) : Orientation =
    { X = vec3E (field "x0" value) (field "x1" value) (field "x2" value)
      Y = vec3E (field "y0" value) (field "y1" value) (field "y2" value)
      Z = vec3E (field "z0" value) (field "z1" value) (field "z2" value) }

/// Local rotations use the turtle's own axes, so the same symbols work in 2D
/// and in a fully three-dimensional tree.
let private rotateZ (o: Orientation) angle =
    let c = cos angle
    let s = sin angle
    { X = o.X * c + o.Y * s
      Y = o.Y * c - o.X * s
      Z = o.Z }

let private rotateY (o: Orientation) angle =
    let c = cos angle
    let s = sin angle
    { X = o.X * c - o.Z * s
      Y = o.Y
      Z = o.X * s + o.Z * c }

let private rotateX (o: Orientation) angle =
    let c = cos angle
    let s = sin angle
    { X = o.X
      Y = o.Y * c + o.Z * s
      Z = o.Z * c - o.Y * s }

/// Apply a rotation represented by its three column vectors to a vector.
let private applyRotation (o: Orientation) (v: E) =
    o.X * (x v) + o.Y * (y v) + o.Z * (z v)

/// A smooth, spatially coherent vector field. Evaluating it at both endpoints
/// keeps shared joints together while allowing the whole tree to undulate.
let private perturbationOffset (minB: E) (treeSize: E) (time: E) (p: E) =
    let q = (p - minB) / treeSize
    let phase = time * f 0.8
    vec3E
        (sin (phase + (y q) * f 6.0 + (z q) * f 4.0)
         * cos ((x q) * f 3.0 - phase * f 0.7))
        ((sin (phase * f 0.9 + (x q) * f 5.0 + (z q) * f 4.0)) * f 0.35)
        (cos (phase * f 0.8 + (x q) * f 4.0 + (y q) * f 3.0)
         * sin ((z q) * f 5.0 + phase * f 0.6))

/// Smooth out-of-plane wave for planar grammars. It depends only on the
/// segment position, so shared joints stay connected and closed curves stay
/// closed while the front view keeps the original planar shape.
let private depthWaveOffset (minB: E) (treeSize: E) (p: E) =
    let q = (p - minB) / treeSize
    let u = x q
    let v = y q
    sin (u * f 6.2831853 + v * f 3.1415927) * f 0.16
    + sin (v * f 9.424778 - u * f 3.1415927) * f 0.05

/// Orthographic view rotation. The default yaw/pitch are zero, preserving the
/// original 2D presentation; rotating them reveals the third dimension.
let private viewPoint (p: E) (center: E) (yaw: E) (pitch: E) =
    let d = p - center
    let cy = cos yaw
    let sy = sin yaw
    let cp = cos pitch
    let sp = sin pitch
    let x1 = cy * (x d) - sy * (z d)
    let z1 = sy * (x d) + cy * (z d)
    let y1 = y d
    let y2 = cp * y1 - sp * z1
    let z2 = sp * y1 + cp * z1
    vec3E x1 y2 z2

// ------------------------------------------------------------------
// Build: interpret uploaded symbols with a 3D turtle.
// ------------------------------------------------------------------

let buildLSystemBuild () : CModule =
    let m = Shader("lsystem_build")
    let boundsTy = boundsType m
    let stackTy = stackType m
    let segTy = segmentType m

    let bounds = m.StorageRW("bounds", boundsTy)
    let bufA = m.StorageRW("bufA", CType.u32)
    let meta = m.StorageRW("meta", CType.u32)
    let segments = m.StorageRW("segments", segTy)
    let stack = m.StorageRW("stack", stackTy)

    let angle = m.Uniform("angle", CType.f32)
    let threeD = m.Uniform("threeD", CType.f32)
    let referenceJitter = m.Uniform("referenceJitter", CType.f32)
    let jitter = m.Uniform("jitter", CType.f32)

    m.Compute("cs_main", 1, 1, 1, fun () ->
        // The host writes the expanded symbol count before this pass. The
        // same meta slot is replaced with the segment count for animate.
        let len = m.Declare("len", toI32 (storageAt meta (i 0)))
        let p = m.Declare("p", vec3E (f 0.0) (f startY) (f 0.0))
        // The original tree uses its reference jitter; classic grammars use
        // the canonical angles so their familiar shapes remain recognizable.
        let minusAngle =
            m.Declare("minusAngle", condE (gt referenceJitter (f 0.5)) (angle * f minusFactor) angle)
        let plusAngle =
            m.Declare("plusAngle", condE (gt referenceJitter (f 0.5)) (angle * f plusFactor) angle)
        let c0 = cos minusAngle
        let s0 = sin minusAngle
        let ox = m.Declare("ox", vec3E c0 s0 (f 0.0))
        let oy = m.Declare("oy", vec3E (f 0.0 - s0) c0 (f 0.0))
        let oz = m.Declare("oz", vec3E (f 0.0) (f 0.0) (f 1.0))
        let parent = m.Declare("parent", i -1)
        let branchDepth = m.Declare("branchDepth", f 0.0)
        let sp = m.Declare("sp", i 0)
        let has3D = m.Declare("has3D", i 0)
        let segCount = m.Declare("segCount", i 0)
        let minX = m.Declare("minX", f 0.0)
        let maxX = m.Declare("maxX", f 0.0)
        let minY = m.Declare("minY", f startY)
        let maxY = m.Declare("maxY", f startY)
        let minZ = m.Declare("minZ", f 0.0)
        let maxZ = m.Declare("maxZ", f 0.0)
        let segStep = f segLen

        let current = { X = ox; Y = oy; Z = oz }
        // WGSL assignments are sequential; stage every rotated column before
        // updating the frame so later expressions read the original vectors.
        let nextX = m.Declare("nextX", identityOrientation.X)
        let nextY = m.Declare("nextY", identityOrientation.Y)
        let nextZ = m.Declare("nextZ", identityOrientation.Z)
        let assignOrientation (next: Orientation) =
            m.Seq [
                m.Assign(nextX, next.X)
                m.Assign(nextY, next.Y)
                m.Assign(nextZ, next.Z)
                m.Assign(ox, nextX)
                m.Assign(oy, nextY)
                m.Assign(oz, nextZ)
            ]

        let track lo hi value =
            [ m.If(lt value lo, m.Assign(lo, value), m.Nop)
              m.If(gt value hi, m.Assign(hi, value), m.Nop) ]

        let trackPoint (point: E) =
            track minX maxX (x point) @ track minY maxY (y point) @ track minZ maxZ (z point)

        m.Add(m.ForVar("i2", i 0, len - i 1, fun iv ->
            let symbol = storageAt bufA iv
            let jitterWave = sin (toF32 iv * f 1.37 + branchDepth * f 0.71)
            let plusTurn = plusAngle * (f 1.0 + jitter * f 0.30 * jitterWave)
            let minusTurn = minusAngle * (f 1.0 - jitter * f 0.25 * jitterWave)
            // Deterministic per-symbol hash: 3D mode uses it to roll and tilt
            // each branch and turn differently, instead of applying one
            // constant rotation that turns every subtree into the same ribbon.
            let seed = toF32 iv + branchDepth * f 17.0
            let h1 = fract (sin (seed * f 12.9898) * f 43758.5453)
            let h2 = fract (sin (seed * f 78.233) * f 24634.6345)
            let h3 = fract (sin (seed * f 39.3467) * f 38534.1234)
            // Only turns inside a bracketed branch get the random roll;
            // planar grammars are spread in 3D by the coherent depth wave.
            let inBranch = condE (gt branchDepth (f 0.0)) (f 1.0) (f 0.0)
            let turnRoll = (h1 - f 0.5) * f 0.36 * inBranch
            let branchRoll = (h3 - f 0.5) * f 1.2
            let branchTilt = (h2 - f 0.5) * f 0.6
            let next = p + oy * segStep
            let drawAction =
                m.Seq [
                    m.If(lt segCount (i 32768),
                        m.Seq [
                            let chain =
                                condE (ge parent (i 0))
                                    (field "chain" (storageAt segments parent) + i 1) (i 1)
                            storagePut segments segCount
                                (ctor segTy
                                    (orientationFields current
                                     @ [ parent; segStep; branchDepth; toF32 segCount; chain ]))
                            m.Seq(trackPoint p @ trackPoint next)
                            m.Assign(parent, segCount)
                            m.Assign(segCount, segCount + i 1)
                        ],
                        m.Nop)
                    m.Assign(p, next)
                ]
            let pushAction =
                m.Seq [
                    m.Assign(has3D, i 1)
                    m.If(lt sp (i 256),
                        m.Seq [
                            storagePut stack sp
                                (ctor stackTy
                                    ([ x p; y p; z p ] @ orientationFields current @ [ parent; branchDepth ]))
                            m.Assign(sp, sp + i 1)
                            m.Assign(branchDepth, branchDepth + f 1.0)
                        ],
                        m.Nop)
                    m.If(gt threeD (f 0.5),
                        assignOrientation
                            (rotateX
                                (rotateY current branchRoll)
                                branchTilt), m.Nop)
                ]
            let popAction =
                let saved = storageAt stack sp
                m.Seq [
                    m.Assign(sp, sp - i 1)
                    m.Assign(p, vec3E (field "px" saved) (field "py" saved) (field "pz" saved))
                    assignOrientation (orientationOf saved)
                    m.Assign(parent, field "parent" saved)
                    m.Assign(branchDepth, field "depth" saved)
                ]
            let actions =
                [ sF, drawAction
                  sPlus,
                    assignOrientation
                        (rotateY
                            (rotateZ current (f 0.0 - plusTurn))
                            (threeD * turnRoll))
                  sMinus,
                    assignOrientation
                        (rotateY
                            (rotateZ current minusTurn)
                            (threeD * turnRoll))
                  sAmp, m.Seq [ m.Assign(has3D, i 1); assignOrientation (rotateY current angle) ]
                  sCircumflex, m.Seq [ m.Assign(has3D, i 1); assignOrientation (rotateY current (f 0.0 - angle)) ]
                  sBackslash, m.Seq [ m.Assign(has3D, i 1); assignOrientation (rotateX current angle) ]
                  sSlash, m.Seq [ m.Assign(has3D, i 1); assignOrientation (rotateX current (f 0.0 - angle)) ]
                  sOpen, pushAction
                  sClose, m.If(gt sp (i 0), popAction, m.Nop) ]
            let rec select (cases: (E * CStatement) list) : CStatement =
                match cases with
                | [] -> m.Nop
                | (code, action) :: rest -> m.If(eq symbol code, action, select rest)
            select actions))

        m.Add(storagePut meta (i 0) (toU32 segCount))
        m.Add(storagePut meta (i 1) (toU32 has3D))
        m.Add(storagePut bounds (i 0)
            (ctor boundsTy [ minX; maxX; minY; maxY; minZ; maxZ ]))
    )
    m.Build()

// ------------------------------------------------------------------
// Animate: compose 3D parent transforms and apply coherent perturbation.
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
    let perturbation = m.Uniform("perturbation", CType.f32)
    let threeD = m.Uniform("threeD", CType.f32)

    m.Compute("cs_main", 64, 1, 1, fun () ->
        let idx = m.Declare("i", toI32 (x globalInvocationId))
        let count = m.Declare("count", toI32 (storageAt meta (i 0)))
        let has3D = m.Declare("has3D", toF32 (storageAt meta (i 1)))
        let seg = m.Declare("seg", storageAt segments idx)
        let b = m.Declare("b", storageAt bounds (i 0))
        let j = m.Declare("j", idx)
        let mx = m.Declare("mx", identityOrientation.X)
        let my = m.Declare("my", identityOrientation.Y)
        let mz = m.Declare("mz", identityOrientation.Z)
        let t = m.Declare("t", vec3E (f 0.0) (f 0.0) (f 0.0))

        m.Add(
            m.If(lt idx count,
                m.Seq [
                    m.ForVar("k", i 0, field "chain" seg - i 1, fun _ ->
                        m.If(ge j (i 0),
                            m.Seq [
                                let s = storageAt segments j
                                let parentIndex = field "parent" s
                                let safeParent = condE (ge parentIndex (i 0)) parentIndex (i 0)
                                let p = storageAt segments safeParent
                                let parentLength =
                                    condE (ge parentIndex (i 0))
                                        (field "length" p
                                         * clamp (f 0.0) (f 1.0)
                                             (growth * toF32 count - field "order" p))
                                        (f 0.0)
                                let current = orientationOf s
                                let parentOrientation = orientationOf p
                                let parentOrIdentity =
                                    { X = condE (ge parentIndex (i 0)) parentOrientation.X identityOrientation.X
                                      Y = condE (ge parentIndex (i 0)) parentOrientation.Y identityOrientation.Y
                                      Z = condE (ge parentIndex (i 0)) parentOrientation.Z identityOrientation.Z }
                                // L = transpose(parentWorld) * currentWorld.
                                let lx =
                                    vec3E (dot parentOrIdentity.X current.X)
                                          (dot parentOrIdentity.Y current.X)
                                          (dot parentOrIdentity.Z current.X)
                                let ly =
                                    vec3E (dot parentOrIdentity.X current.Y)
                                          (dot parentOrIdentity.Y current.Y)
                                          (dot parentOrIdentity.Z current.Y)
                                let lz =
                                    vec3E (dot parentOrIdentity.X current.Z)
                                          (dot parentOrIdentity.Y current.Z)
                                          (dot parentOrIdentity.Z current.Z)
                                let rotation = { X = lx; Y = ly; Z = lz }
                                m.Seq [
                                    m.Assign(mx, applyRotation rotation mx)
                                    m.Assign(my, applyRotation rotation my)
                                    m.Assign(mz, applyRotation rotation mz)
                                    m.Assign(t, applyRotation rotation t + vec3E (f 0.0) parentLength (f 0.0))
                                    m.Assign(j, parentIndex)
                                ]
                            ],
                            m.Nop))

                    let grow =
                        clamp (f 0.0) (f 1.0) (growth * toF32 count - field "order" seg)
                    let origin = vec3E (f 0.0) (f startY) (f 0.0)
                    let a0 = t + origin
                    let b0 = a0 + my * (field "length" seg * grow)
                    let minB = vec3E (field "minX" b) (field "minY" b) (field "minZ" b)
                    let treeSize =
                        maxE (f 0.001)
                            (maxE (maxE (field "maxX" b - field "minX" b)
                                        (field "maxY" b - field "minY" b))
                                  (field "maxZ" b - field "minZ" b))
                    let windAmt = ((wind * f 0.16) * treeSize) * sin (time * f 1.1)
                    let windZ = ((wind * f 0.07) * treeSize) * sin (time * f 0.8)
                    let hfA = clamp (f 0.0) (f 1.0) ((y a0 - field "minY" b) / treeSize)
                    let hfB = clamp (f 0.0) (f 1.0) ((y b0 - field "minY" b) / treeSize)
                    let perturbAmt = perturbation * f 0.035 * treeSize
                    let offsetA =
                        perturbationOffset minB treeSize time a0 * perturbAmt
                        + vec3E (windAmt * hfA * hfA) (f 0.0) (windZ * hfA * hfA)
                    let offsetB =
                        perturbationOffset minB treeSize time b0 * perturbAmt
                        + vec3E (windAmt * hfB * hfB) (f 0.0) (windZ * hfB * hfB)
                    let waveOn =
                        condE (gt threeD (f 0.5))
                            (condE (lt has3D (f 0.5)) (f 1.0) (f 0.0))
                            (f 0.0)
                    let waveA = depthWaveOffset minB treeSize a0 * waveOn * treeSize
                    let waveB = depthWaveOffset minB treeSize b0 * waveOn * treeSize
                    let a = a0 + offsetA + vec3E (f 0.0) (f 0.0) waveA
                    let bPoint = b0 + offsetB + vec3E (f 0.0) (f 0.0) waveB

                    storagePut animated idx
                        (ctor animTy
                            [ x a; y a; z a; x bPoint; y bPoint; z bPoint
                              field "depth" seg; field "order" seg ])
                ],
                // Out-of-range instances collapse to a degenerate quad.
                m.Seq [
                    storagePut animated idx
                        (ctor animTy
                            [ f 0.0; f 0.0; f 0.0; f 0.0
                              f 0.0; f 0.0; f 0.0; f 1000000000.0 ])
                ]))
    )
    m.Build()

// ------------------------------------------------------------------
// Render: project 3D endpoints and draw one instanced quad per segment.
// ------------------------------------------------------------------

let buildLSystem () : CModule =
    let m = Shader("lsystem")
    let boundsTy = boundsType m
    let animTy = animSegmentType m
    let animated = m.Storage("animated", animTy)
    let bounds = m.Storage("bounds", boundsTy)

    let maxDepth = m.Uniform("maxDepth", CType.f32)
    let zoom = m.Uniform("zoom", CType.f32)
    let yaw = m.Uniform("yaw", CType.f32)
    let pitch = m.Uniform("pitch", CType.f32)
    let panX = m.Uniform("panX", CType.f32)
    let panY = m.Uniform("panY", CType.f32)

    m.Entry("vs_main", fun () ->
        let corner = m.Input("Corner", CType.vec2)
        let instId = m.Input("InstanceId", CType.u32)
        let seg = m.Declare("seg", storageAt animated (toI32 instId))
        let b = m.Declare("b", storageAt bounds (i 0))
        let center =
            vec3E
                (f 0.5 * (field "minX" b + field "maxX" b))
                (f 0.5 * (field "minY" b + field "maxY" b))
                (f 0.5 * (field "minZ" b + field "maxZ" b))
        let extent =
            maxE (maxE (field "maxX" b - field "minX" b)
                        (field "maxY" b - field "minY" b))
                  (field "maxZ" b - field "minZ" b)
        let scale = (f 1.9 / maxE (f 0.001) extent) * zoom
        let a = vec3E (field "ax" seg) (field "ay" seg) (field "az" seg)
        let bPoint = vec3E (field "bx" seg) (field "by" seg) (field "bz" seg)
        let av = viewPoint a center yaw pitch
        let bv = viewPoint bPoint center yaw pitch
        let ax = m.Declare("ax", x av * scale)
        let ay = m.Declare("ay", y av * scale)
        let dx = m.Declare("dx", (x bv * scale) - ax)
        let dy = m.Declare("dy", (y bv * scale) - ay)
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
                (ax + panX + (dirX * (x corner * len)) + ((-dirY) * (y corner * w)))
                (ay + panY + (dirY * (x corner * len)) + (dirX * (y corner * w)))
                (f 0.0) (f 1.0))
    )

    m.Entry("fs_main", fun () ->
        let c = m.Input("Color", CType.vec3)
        m.WriteOut("Colors", CType.vec4, vec4E (x c) (y c) (z c) (f 1.0)))
    m.Build()
