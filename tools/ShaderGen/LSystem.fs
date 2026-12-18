namespace ShaderGen

open Aardvark.Base
open FShade

/// GPU L-system tree.
///
/// `build` runs on the GPU: it expands the axiom `X` for `depth` generations
/// with the rules
///
///     F -> FF
///     X -> F+[[X]-X]-F[-FX]+X
///
/// and then interprets the final string with a turtle, writing one rest-pose
/// segment per `F` to a storage buffer. `animate` runs every frame and walks
/// each segment's parent chain to produce the wind-swayed, growing geometry.
///
/// The grammar, the prepended `-` and the jitter factors are taken from the
/// reference implementation (lsystem.fsx, `Random(1234)`), so the tree matches
/// that image. The reference works in SVG coordinates (y down); with +Y up the
/// signs of the turns are inverted to produce the same picture.
module LSystem =

    [<Literal>]
    let MaxSegments = 32768

    [<Literal>]
    let MaxStack = 256

    // Symbol codes (ASCII).
    [<Literal>]
    let SF = 70u // 'F'
    [<Literal>]
    let SX = 88u // 'X'
    [<Literal>]
    let SPlus = 43u // '+'
    [<Literal>]
    let SMinus = 45u // '-'
    [<Literal>]
    let SOpen = 91u // '['
    [<Literal>]
    let SClose = 93u // ']'

    /// Rest pose of one branch, as produced by the turtle.
    type Segment =
        {
            ax : float32
            ay : float32
            bx : float32
            by : float32
            /// Index of the parent segment, or -1 for a trunk segment.
            parent : int
            /// Angle relative to the parent's direction (+Y); the root is
            /// relative to the world +Y (so 0 is straight up).
            restAngle : float32
            length : float32
            /// Branch depth (number of `[` on the path), used for colour.
            depth : float32
            /// Traversal order; growth reveals segments in this order.
            order : float32
            /// Number of segments on the path to the root (1 for the trunk).
            chain : int
        }

    /// One frame of animated geometry, read by the render shader.
    type AnimSegment =
        {
            ax : float32
            ay : float32
            bx : float32
            by : float32
            depth : float32
            order : float32
        }

    type StackEntry =
        {
            px : float32
            py : float32
            angle : float32
            parent : int
            parentAngle : float32
            depth : float32
        }

    /// Axis-aligned bounds of the rest pose, written by `build`.
    type Bounds =
        {
            minX : float32
            maxX : float32
            minY : float32
            maxY : float32
        }

    type UniformScope with
        member x.bufA : uint32[] = uniform?StorageBuffer?bufA
        member x.bufB : uint32[] = uniform?StorageBuffer?bufB
        member x.meta : uint32[] = uniform?StorageBuffer?meta
        member x.segments : Segment[] = uniform?StorageBuffer?segments
        member x.animated : AnimSegment[] = uniform?StorageBuffer?animated
        member x.stack : StackEntry[] = uniform?StorageBuffer?stack
        member x.bounds : Bounds[] = uniform?StorageBuffer?bounds

        member x.time : float32 = uniform?Params?time
        member x.wind : float32 = uniform?Params?wind
        member x.growth : float32 = uniform?Params?growth
        member x.depth : float32 = uniform?Params?depth
        member x.angle : float32 = uniform?Params?angle
        member x.maxDepth : float32 = uniform?Params?maxDepth
        member x.zoom : float32 = uniform?Params?zoom

    let private baseAngle = 1.5707963f // +Y

    /// `Random(1234)` perturbations used by the reference: one length factor
    /// and one factor for each turn direction, shared by the whole tree.
    [<Literal>]
    let private SegmentLength = 0.085f

    [<Literal>]
    let private RefLengthFactor = 0.8788972f

    [<Literal>]
    let private RefPlusFactor = 1.1583598f

    [<Literal>]
    let private RefMinusFactor = 0.9276812f

    // ------------------------------------------------------------------
    // L-system expansion + turtle (one invocation)
    // ------------------------------------------------------------------

    [<LocalSize(X = 1)>]
    let build () =
        compute {
            let depth = int uniform.depth

            // Axiom: X.
            uniform.bufA.[0] <- SX
            let mutable len = 1

            for g in 0 .. depth - 1 do
                let mutable outLen = 0

                for i in 0 .. len - 1 do
                    let s = uniform.bufA.[i]

                    if s = SF then
                        // F -> FF
                        uniform.bufB.[outLen] <- SF
                        outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SF
                        outLen <- outLen + 1

                    elif s = SX then
                        // X -> F+[[X]-X]-F[-FX]+X
                        uniform.bufB.[outLen] <- SF; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SPlus; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SOpen; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SOpen; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SX; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SClose; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SMinus; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SX; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SClose; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SMinus; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SF; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SOpen; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SMinus; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SF; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SX; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SClose; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SPlus; outLen <- outLen + 1
                        uniform.bufB.[outLen] <- SX; outLen <- outLen + 1

                    else
                        uniform.bufB.[outLen] <- s
                        outLen <- outLen + 1

                len <- outLen

                // The next generation reads A; copy the result back.
                for i in 0 .. len - 1 do
                    uniform.bufA.[i] <- uniform.bufB.[i]

            // -- turtle -------------------------------------------------
            let segLength = SegmentLength * RefLengthFactor
            let plusAngle = uniform.angle * RefPlusFactor
            let minusAngle = uniform.angle * RefMinusFactor

            let mutable px = 0.0f
            let mutable py = -0.95f
            // The reference prepends '-' to the string; in its y-down frame
            // that tilts the first segment. With +Y up, '-' is a positive turn.
            let mutable ang = baseAngle + minusAngle
            let mutable parent = -1
            let mutable parentAngle = baseAngle
            let mutable branchDepth = 0.0f
            let mutable sp = 0
            let mutable segCount = 0

            let mutable minX = 0.0f
            let mutable maxX = 0.0f
            let mutable minY = -0.95f
            let mutable maxY = -0.95f

            for i in 0 .. len - 1 do
                let s = uniform.bufA.[i]

                if s = SF then
                    let nx = px + cos ang * segLength
                    let ny = py + sin ang * segLength

                    if segCount < MaxSegments then
                        let chain =
                            if parent >= 0 then uniform.segments.[parent].chain + 1
                            else 1

                        uniform.segments.[segCount] <-
                            {
                                ax = px
                                ay = py
                                bx = nx
                                by = ny
                                parent = parent
                                restAngle = ang - parentAngle
                                length = segLength
                                depth = branchDepth
                                order = float32 segCount
                                chain = chain
                            }

                        if px < minX then minX <- px
                        if nx < minX then minX <- nx
                        if px > maxX then maxX <- px
                        if nx > maxX then maxX <- nx
                        if py < minY then minY <- py
                        if ny < minY then minY <- ny
                        if py > maxY then maxY <- py
                        if ny > maxY then maxY <- ny

                        parent <- segCount
                        segCount <- segCount + 1

                    px <- nx
                    py <- ny
                    parentAngle <- ang

                elif s = SPlus then
                    // '+' turns one way in the reference's y-down frame.
                    ang <- ang - plusAngle

                elif s = SMinus then
                    ang <- ang + minusAngle

                elif s = SOpen then
                    if sp < MaxStack then
                        uniform.stack.[sp] <-
                            {
                                px = px
                                py = py
                                angle = ang
                                parent = parent
                                parentAngle = parentAngle
                                depth = branchDepth
                            }
                        sp <- sp + 1
                    branchDepth <- branchDepth + 1.0f

                elif s = SClose then
                    if sp > 0 then
                        sp <- sp - 1
                        let e = uniform.stack.[sp]
                        px <- e.px
                        py <- e.py
                        ang <- e.angle
                        parent <- e.parent
                        parentAngle <- e.parentAngle
                        branchDepth <- e.depth

            uniform.meta.[0] <- uint32 segCount
            uniform.bounds.[0] <-
                {
                    minX = minX
                    maxX = maxX
                    minY = minY
                    maxY = maxY
                }
        }

    // ------------------------------------------------------------------
    // Per-frame animation (parallel over segments)
    // ------------------------------------------------------------------

    [<LocalSize(X = 64)>]
    let animate () =
        compute {
            let i = getGlobalId().X
            let count = int uniform.meta.[0]

            if i < count then
                let seg = uniform.segments.[i]

                // Walk from the segment to the root, composing the rest pose.
                // A child's frame is its parent's frame translated by the
                // parent's length and rotated by the child's rest angle, so the
                // translation accumulates *before* the current rotation.
                let mutable j = i
                let mutable m00 = 1.0f
                let mutable m01 = 0.0f
                let mutable m10 = 0.0f
                let mutable m11 = 1.0f
                let mutable tx = 0.0f
                let mutable ty = 0.0f

                for _ in 0 .. seg.chain - 1 do
                    if j >= 0 then
                        let s = uniform.segments.[j]

                        let parentLength =
                            if s.parent >= 0 then
                                let p = uniform.segments.[s.parent]
                                let grow = clamp 0.0f 1.0f (uniform.growth * float32 count - p.order)
                                p.length * grow
                            else
                                0.0f

                        let th = s.restAngle
                        let c = cos th
                        let sn = sin th

                        let n00 = c * m00 - sn * m10
                        let n01 = c * m01 - sn * m11
                        let n10 = sn * m00 + c * m10
                        let n11 = sn * m01 + c * m11
                        let ntx = c * tx - sn * ty
                        let nty = sn * tx + c * ty + parentLength

                        m00 <- n00
                        m01 <- n01
                        m10 <- n10
                        m11 <- n11
                        tx <- ntx
                        ty <- nty

                        j <- s.parent

                let grow = clamp 0.0f 1.0f (uniform.growth * float32 count - seg.order)
                let ex = m01 * seg.length * grow
                let ey = m11 * seg.length * grow

                let ax0 = tx
                let ay0 = ty - 0.95f
                let bx0 = tx + ex
                let by0 = ty - 0.95f + ey

                // Wind is a pure horizontal displacement field, evaluated from
                // each endpoint's own height. Two segments sharing a joint get
                // exactly the same offset, so the chain never separates; the
                // trunk stays put and the tips move the most. No rotation.
                let b = uniform.bounds.[0]
                let treeHeight = max 1.0e-3f (b.maxY - b.minY)
                let windAmt = uniform.wind * 0.05f * treeHeight * sin (uniform.time * 1.1f)
                let hfA = clamp 0.0f 1.0f ((ay0 - b.minY) / treeHeight)
                let hfB = clamp 0.0f 1.0f ((by0 - b.minY) / treeHeight)

                uniform.animated.[i] <-
                    {
                        ax = ax0 + windAmt * hfA * hfA
                        ay = ay0
                        bx = bx0 + windAmt * hfB * hfB
                        by = by0
                        depth = seg.depth
                        order = seg.order
                    }

            else
                uniform.animated.[i] <-
                    {
                        ax = 0.0f
                        ay = 0.0f
                        bx = 0.0f
                        by = 0.0f
                        depth = 0.0f
                        order = 1.0e9f
                    }
        }

    // ------------------------------------------------------------------
    // Render
    // ------------------------------------------------------------------

    type QuadVertex =
        {
            [<Semantic("Corner")>] corner : V2f
            [<InstanceId>] id : int
        }

    type TreeVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("Color")>] color : V3f
        }

    let vertexShader (v : QuadVertex) =
        vertex {
            let seg = uniform.animated.[v.id]
            let b = uniform.bounds.[0]

            // Fit the rest-pose bounds into the clip square (the canvas is
            // square), leaving a small margin and keeping the aspect ratio.
            let centerX = 0.5f * (b.minX + b.maxX)
            let centerY = 0.5f * (b.minY + b.maxY)
            let extent = max 1.0e-3f (max (b.maxX - b.minX) (b.maxY - b.minY))
            let scale = 1.9f / extent * uniform.zoom

            let ax = (seg.ax - centerX) * scale
            let ay = (seg.ay - centerY) * scale
            let bx = (seg.bx - centerX) * scale
            let by = (seg.by - centerY) * scale

            let dx = bx - ax
            let dy = by - ay
            let len = sqrt (dx * dx + dy * dy)
            let inv = if len > 1.0e-6f then 1.0f / len else 0.0f
            let dirX = dx * inv
            let dirY = dy * inv
            let normalX = -dirY
            let normalY = dirX

            let t = clamp 0.0f 1.0f (seg.depth / max 1.0f uniform.maxDepth)
            let w =
                if len > 1.0e-6f then 0.0045f * (1.0f - 0.65f * t)
                else 0.0f

            let px = ax + dirX * (v.corner.X * len) + normalX * (v.corner.Y * w)
            let py = ay + dirY * (v.corner.X * len) + normalY * (v.corner.Y * w)

            let color = Fun.Lerp(t, V3f(0.52f, 0.64f, 0.34f), V3f(0.82f, 0.90f, 0.62f))
            return { clip = V4f(px, py, 0.0f, 1.0f); color = color }
        }

    let fragmentShader (v : TreeVarying) =
        fragment {
            return V4f(v.color, 1.0f)
        }
