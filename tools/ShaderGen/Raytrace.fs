namespace ShaderGen

open Aardvark.Base
open FShade

/// Software ray tracer in a compute shader (WebGPU has no hardware ray tracing).
///
/// The compute pass traces one ray per pixel against a handful of analytic
/// spheres and a mirror-like checkerboard floor, writes the tone-mapped result
/// into a storage buffer, and the present pass copies that buffer to the
/// canvas through a fullscreen triangle.
module Raytrace =

    [<Literal>]
    let MaxWidth = 960

    [<Literal>]
    let MaxHeight = 540

    type UniformScope with
        member x.pixels : V4f[] = uniform?StorageBuffer?pixels
        member x.width : float32 = uniform?Params?width
        member x.height : float32 = uniform?Params?height
        member x.time : float32 = uniform?Params?time
        member x.bounces : float32 = uniform?Params?bounces
        member x.lightAzimuth : float32 = uniform?Params?lightAzimuth
        member x.lightElevation : float32 = uniform?Params?lightElevation
        member x.exposure : float32 = uniform?Params?exposure
        member x.sphereSpeed : float32 = uniform?Params?sphereSpeed
        member x.camYaw : float32 = uniform?Params?camYaw
        member x.camPitch : float32 = uniform?Params?camPitch
        member x.camDistance : float32 = uniform?Params?camDistance
        member x.targetX : float32 = uniform?Params?targetX
        member x.targetY : float32 = uniform?Params?targetY
        member x.targetZ : float32 = uniform?Params?targetZ

    type Hit =
        {
            t : float32
            p : V3f
            n : V3f
            albedo : V3f
            metal : float32
        }

    let private farAway = 1.0e30f

    [<ReflectedDefinition>]
    let sphereT (ro : V3f) (rd : V3f) (c : V3f) (r : float32) =
        let oc = ro - c
        let b = Vec.dot oc rd
        let cc = Vec.dot oc oc - r * r
        let disc = b * b - cc
        if disc < 0.0f then
            -1.0f
        else
            let sq = sqrt disc
            let t0 = -b - sq
            let t1 = -b + sq
            if t0 > 0.002f then t0
            elif t1 > 0.002f then t1
            else -1.0f

    [<ReflectedDefinition>]
    let hitSphere (ro : V3f) (rd : V3f) (c : V3f) (r : float32) (albedo : V3f) (metal : float32) =
        let t = sphereT ro rd c r
        if t > 0.0f then
            let p = ro + rd * t
            {
                t = t
                p = p
                n = Vec.normalize (p - c)
                albedo = albedo
                metal = metal
            }
        else
            {
                t = farAway
                p = V3f.Zero
                n = V3f.Zero
                albedo = V3f.Zero
                metal = 0.0f
            }

    /// Triangle wave in [-1, 1] with period 1: the antiderivative of the
    /// square wave `if frac x < 0.5 then 1 else -1`.
    [<ReflectedDefinition>]
    let private triangle (x : float32) =
        let f = Fun.Frac x
        1.0f - 4.0f * abs (f - 0.5f)

    /// Box-filtered square wave over a window of `w` periods. For `w -> 0` it
    /// is the square wave itself; for `w > 1` the contrast fades towards the
    /// average of the cells covered by one pixel footprint.
    [<ReflectedDefinition>]
    let private filteredSquare (x : float32) (w : float32) =
        if w < 1.0e-4f then
            if Fun.Frac x < 0.5f then 1.0f else -1.0f
        else
            let h = 0.5f * w
            (triangle (x + h) - triangle (x - h)) / (4.0f * w)

    [<ReflectedDefinition>]
    let hitPlane (ro : V3f) (rd : V3f) =
        let t = if rd.Y < -0.001f then -ro.Y / rd.Y else -1.0f
        if t > 0.002f then
            let p = ro + rd * t
            // Pixel footprint on the floor: one pixel subtends
            // `2 * 0.78 / height` radians (0.78 is the tangent of the vertical
            // half-FOV used by the trace pass) and the hit point stretches it
            // by the grazing angle. Filtering the checker with that footprint
            // fades it to its average grey before it can alias near the
            // horizon.
            let pixelAngle = 1.56f / max 1.0f uniform.height
            let footprint = t * pixelAngle / max 0.05f (-rd.Y)
            let w = footprint * 0.75f
            let cx = filteredSquare (p.X * 0.75f) w
            let cz = filteredSquare (p.Z * 0.75f) w
            // The two cell values are 0.16 and 0.62; the filtered product
            // fades to their average, 0.39.
            let checker = 0.39f - 0.23f * cx * cz
            {
                t = t
                p = p
                n = V3f(0.0f, 1.0f, 0.0f)
                albedo = V3f(checker)
                metal = 0.65f
            }
        else
            {
                t = farAway
                p = V3f.Zero
                n = V3f.Zero
                albedo = V3f.Zero
                metal = 0.0f
            }

    [<ReflectedDefinition>]
    let sceneHit (ro : V3f) (rd : V3f) =
        let t = uniform.time * uniform.sphereSpeed
        let s1 = hitSphere ro rd (V3f(-1.15f, 0.62f + 0.18f * sin (t * 0.9f), 0.10f)) 0.55f (V3f(0.86f, 0.24f, 0.18f)) 0.05f
        let s2 = hitSphere ro rd (V3f(0.95f, 0.48f, -0.25f)) 0.46f (V3f(0.92f, 0.92f, 0.96f)) 1.0f
        let s3 = hitSphere ro rd (V3f(0.05f, 0.36f, 0.95f)) 0.34f (V3f(0.96f, 0.74f, 0.18f)) 0.9f
        let floor = hitPlane ro rd

        if s1.t < s2.t && s1.t < s3.t && s1.t < floor.t then s1
        elif s2.t < s3.t && s2.t < floor.t then s2
        elif s3.t < floor.t then s3
        else floor

    [<ReflectedDefinition>]
    let sky (rd : V3f) =
        let t = clamp 0.0f 1.0f (rd.Y * 0.5f + 0.5f)
        Fun.Lerp(t, V3f(0.015f, 0.022f, 0.045f), V3f(0.22f, 0.42f, 0.82f))

    [<LocalSize(X = 8, Y = 8)>]
    let trace () =
        compute {
            let gid = getGlobalId()
            let x = gid.X
            let y = gid.Y
            let w = int uniform.width
            let h = int uniform.height

            if x < w && y < h then
                let fw = float32 w
                let fh = float32 h
                let aspect = fw / fh

                // Camera: user-controlled orbit around a pannable target.
                let target = V3f(uniform.targetX, uniform.targetY, uniform.targetZ)
                let cp = cos uniform.camPitch
                let camPos =
                    target + V3f(
                        uniform.camDistance * cp * sin uniform.camYaw,
                        uniform.camDistance * sin uniform.camPitch,
                        uniform.camDistance * cp * cos uniform.camYaw
                    )
                let fwd = Vec.normalize (target - camPos)
                let right = Vec.normalize (Vec.cross fwd (V3f(0.0f, 1.0f, 0.0f)))
                let up = Vec.cross right fwd

                let uvX = (float32 x + 0.5f) / fw * 2.0f - 1.0f
                let uvY = 1.0f - (float32 y + 0.5f) / fh * 2.0f
                let rd = Vec.normalize (fwd + right * (uvX * aspect * 0.78f) + up * (uvY * 0.78f))

                let lightDir =
                    Vec.normalize (
                        V3f(
                            cos uniform.lightAzimuth * cos uniform.lightElevation,
                            sin uniform.lightElevation,
                            sin uniform.lightAzimuth * cos uniform.lightElevation
                        )
                    )

                let mutable col = V3f.Zero
                let mutable throughput = V3f(1.0f)
                let mutable ro = camPos
                let mutable rdir = rd
                let mutable alive = true
                let bounces = int uniform.bounces

                for _ in 0 .. bounces - 1 do
                    if alive then
                        let hit = sceneHit ro rdir

                        if hit.t > farAway * 0.5f then
                            col <- col + throughput * sky rdir
                            alive <- false
                        else
                            let n = hit.n
                            let shadowOrigin = hit.p + n * 0.003f
                            let shadow = sceneHit shadowOrigin lightDir
                            let lit = if shadow.t > farAway * 0.5f then 1.0f else 0.0f
                            let ndl = max 0.0f (Vec.dot n lightDir)

                            // Direct light + a small ambient term.
                            col <- col + throughput * hit.albedo * (0.04f + 0.96f * ndl * lit)

                            // Mirror-like surfaces keep bouncing; diffuse
                            // surfaces stop after their direct contribution.
                            if hit.metal > 0.5f then
                                rdir <- Vec.Reflect(rdir, n)
                                ro <- hit.p + n * 0.003f
                                throughput <- throughput * hit.albedo * hit.metal
                            else
                                alive <- false

                // Linear HDR radiance. Tone mapping belongs to the post
                // stack; the standalone demo applies it in the present pass.
                uniform.pixels.[y * w + x] <- V4f(col, 1.0f)
        }

    // ------------------------------------------------------------------
    // Present pass
    // ------------------------------------------------------------------

    type PresentVertex =
        {
            [<VertexId>] id : int
        }

    type PresentVarying =
        {
            [<Position>] clip : V4f
            [<Semantic("UV")>] uv : V2f
        }

    let presentVertex (v : PresentVertex) =
        vertex {
            let x =
                if v.id = 0 then -1.0f
                elif v.id = 1 then 3.0f
                else -1.0f
            let y =
                if v.id = 0 then -1.0f
                elif v.id = 1 then -1.0f
                else 3.0f
            return {
                clip = V4f(x, y, 0.0f, 1.0f)
                uv = V2f((x + 1.0f) * 0.5f, (1.0f - y) * 0.5f)
            }
        }

    let presentFragment (v : PresentVarying) =
        fragment {
            let w = int uniform.width
            let h = int uniform.height
            let px = min (w - 1) (max 0 (int (v.uv.X * float32 w)))
            let py = min (h - 1) (max 0 (int (v.uv.Y * float32 h)))
            let c = uniform.pixels.[py * w + px].XYZ * uniform.exposure
            let mapped =
                V3f(
                    1.0f - exp (-c.X),
                    1.0f - exp (-c.Y),
                    1.0f - exp (-c.Z)
                )
            let gamma = V3f(sqrt mapped.X, sqrt mapped.Y, sqrt mapped.Z)
            return V4f(gamma, 1.0f)
        }

    /// Raw HDR copy for the post stack: no exposure, no tone map.
    let presentHdrFragment (v : PresentVarying) =
        fragment {
            let w = int uniform.width
            let h = int uniform.height
            let px = min (w - 1) (max 0 (int (v.uv.X * float32 w)))
            let py = min (h - 1) (max 0 (int (v.uv.Y * float32 h)))
            return uniform.pixels.[py * w + px]
        }
