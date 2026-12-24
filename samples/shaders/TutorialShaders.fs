/// Shader builders for the live WebGPU tutorial in samples/docs/08-webgpu-tutorial.qmd.
/// Ordinary F# runs while the CModule is built; Wgsl.Backend turns that IR into WGSL.
module TutorialShaders

open Wgsl
open Wgsl.Dsl


/// Wgsl.Dsl exposes the IR node for remainder but no infix `%` operator.
let private modI (left : E) (right : E) : E =
    { e = CMod(CType.i32, left.e, right.e) }

/// Positive modulo, including the negative neighbours at the grid boundary.
let private wrapI (value : E) (size : E) : E =
    modI (modI (value + size) size) size

/// The same instanced-quad calculation is used by Grid, Cells and Life.
/// `scale` is one for the plain grid and the cell state for the storage demos.
let private gridVertex (m : Shader) (grid : E) (scale : E) =
    let pos = m.Input("Pos", CType.vec2)
    let id = m.Input("InstanceId", CType.u32)
    let i = m.Declare("i", toF32 id)
    let gx = m.Declare("gx", x grid)
    let cell =
        m.Declare("cell",
            vec2E (i - gx * floor (i / gx)) (floor (i / gx)))
    let cellOffset = cell / grid * f 2.0
    let gridPos =
        (pos * scale + v2all 1.0) / grid - v2all 1.0 + cellOffset
    m.WriteOut("Cell", CType.vec2, cell)
    m.WriteOut("Positions", CType.vec4,
        vec4E (x gridPos) (y gridPos) (f 0.0) (f 1.0))

let private gridFragment (m : Shader) (grid : E) =
    m.Entry("fs_main", fun () ->
        let cell = m.Input("Cell", CType.vec2)
        let c = m.Declare("c", cell / grid)
        m.WriteOut("Colors", CType.vec4,
            vec4E (x c) (y c) ((f 1.0) - (x c)) (f 1.0)))

/// One six-vertex quad. The host supplies Pos as a float32x2 vertex attribute.
let buildSquare () : CModule =
    let m = Shader("tutorial_square")

    m.Entry("vs_main", fun () ->
        let pos = m.Input("Pos", CType.vec2)
        m.WriteOut("Positions", CType.vec4,
            vec4E (x pos) (y pos) (f 0.0) (f 1.0)))

    m.Entry("fs_main", fun () ->
        m.WriteOut("Colors", CType.vec4,
            vec4E (f 1.0) (f 0.15) (f 0.1) (f 1.0)))

    m.Build()

/// A grid of instanced quads. The grid uniform is a vec2<f32>.
let buildGrid () : CModule =
    let m = Shader("tutorial_grid")
    let grid = m.Uniform("grid", CType.vec2)

    m.Entry("vs_main", fun () -> gridVertex m grid (f 1.0))
    gridFragment m grid

    m.Build()

/// The same grid, with one read-only u32 storage element per instance.
/// State zero collapses the quad; state one draws the full quad.
let buildCells () : CModule =
    let m = Shader("tutorial_cells")
    let grid = m.Uniform("grid", CType.vec2)
    let cellState = m.Storage("cellState", CType.u32)

    m.Entry("vs_main", fun () ->
        let id = m.Input("InstanceId", CType.u32)
        let state = m.Declare("state", toF32 (storageAt cellState (toI32 id)))
        gridVertex m grid state)
    gridFragment m grid

    m.Build()

/// Game of Life plus the renderer that displays cellStateIn. The two storage
/// buffers sort to bindings 1 and 2 after the grid uniform at binding 0.
/// A single module lets the host share one explicit pipeline layout.
let buildLife () : CModule =
    let m = Shader("tutorial_life")
    let grid = m.Uniform("grid", CType.vec2)
    let cellStateIn = m.Storage("cellStateIn", CType.u32)
    let cellStateOut = m.StorageRW("cellStateOut", CType.u32)

    let cellIndex =
        m.Fn("cellIndex", CType.i32, [ CType.i32, "px"; CType.i32, "py" ], fun args ->
            let px = args[0]
            let py = args[1]
            let gx = toI32 (x grid)
            let gy = toI32 (y grid)
            let wx = wrapI px gx
            let wy = wrapI py gy
            m.Ret (wy * gx + wx))

    let cellActive =
        m.Fn("cellActive", CType.u32, [ CType.i32, "px"; CType.i32, "py" ], fun args ->
            let px = args[0]
            let py = args[1]
            m.Ret (storageAt cellStateIn (cellIndex [ px; py ])))

    m.Entry("vs_main", fun () ->
        let id = m.Input("InstanceId", CType.u32)
        let state = m.Declare("state", toF32 (storageAt cellStateIn (toI32 id)))
        gridVertex m grid state)
    gridFragment m grid

    m.Compute("cs_main", 8, 8, 1, fun () ->
        let gid = m.Declare("gid", globalInvocationId)
        let gx = m.Declare("gx", toI32 (x grid))
        let gy = m.Declare("gy", toI32 (y grid))
        let px = m.Declare("px", x gid)
        let py = m.Declare("py", y gid)
        let inside = andL (lt px gx) (lt py gy)

        let nextGeneration =
            let neighbors =
                (cellActive [ px + i 1; py + i 1 ]) +
                (cellActive [ px + i 1; py ]) +
                (cellActive [ px + i 1; py - i 1 ]) +
                (cellActive [ px; py - i 1 ]) +
                (cellActive [ px - i 1; py - i 1 ]) +
                (cellActive [ px - i 1; py ]) +
                (cellActive [ px - i 1; py + i 1 ]) +
                (cellActive [ px; py + i 1 ])
            let index = cellIndex [ px; py ]
            let current = storageAt cellStateIn index
            let next =
                condE (eq neighbors (u 2u)) current
                    (condE (eq neighbors (u 3u)) (u 1u) (u 0u))
            m.Seq [ storagePut cellStateOut index next ]

        m.Add(m.If(inside, nextGeneration, m.Nop)))

    m.Build()

/// Assemble in the browser just like the other Fable.Wgsl demos.
let assemble (build : unit -> CModule) =
    Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (build ())
