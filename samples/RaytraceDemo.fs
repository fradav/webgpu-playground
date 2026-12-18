module RaytraceDemo

// Real-time software ray tracer.
//
// WebGPU has no hardware ray tracing, so `raytrace.wgsl` (generated from
// tools/ShaderGen/Raytrace.fs by FShade.WGSL) traces one ray per pixel in a
// compute shader: three analytic spheres, a mirror-like checkerboard floor,
// shadow rays and up to four reflection bounces. The result is tone-mapped
// into an RGBA f32 storage buffer; `raytrace-present.wgsl` copies that buffer
// to the canvas with a fullscreen triangle.
//
// The camera can be orbited, panned and zoomed; it auto-orbits again two
// seconds after the last interaction. One sphere bobs, and every slider only
// updates the uniform buffer - no CPU pixels, no readback.

open System
open System.Threading.Tasks
open Fable.Core
open Fable.Core.JS
open Fable.Core.JsInterop
open Browser
open Browser.Types
// Browser.Types shadows F#'s Array module; reopen it last.
open Microsoft.FSharp.Collections

// ---------------------------------------------------------------------------
// lil-gui
// ---------------------------------------------------------------------------

[<Import("default", "lil-gui")>]
let private LilGui : obj = jsNative

[<Emit("new $0({ title: $1 })")>]
let private makeGui (cls: obj) (title: string) : obj = jsNative

[<Emit("$0.add($1, $2, $3, $4, $5)")>]
let private addSlider (gui: obj) (target: obj) (prop: string) (mn: float) (mx: float) (step: float) : obj = jsNative

[<Emit("$0.add($1, $2)")>]
let private addControl (gui: obj) (target: obj) (prop: string) : obj = jsNative

[<Emit("$1.name($0)")>]
let private named (label: string) (ctrl: obj) : obj = jsNative

// requestAnimationFrame is suspended in hidden tabs (and in automation
// harnesses); fall back to a timer so the demo still renders one frame at a
// time instead of staying black.
[<Emit("document.hidden")>]
let private documentHidden () : bool = jsNative

[<Emit("performance.now()")>]
let private nowMs () : float = jsNative

let private wallNow () : float = nowMs () * 0.001

[<Emit("$0.style.cursor = $1")>]
let private setCursor (el : obj) (c : string) : unit = jsNative

[<Emit("window.setTimeout($0, 16)")>]
let private scheduleTimeout (f: unit -> unit) : obj = jsNative

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

let awaitAny (p: 'p) : Task<'T> = unbox p

let makeBuffer (device: GPUDevice) (label: string) (size: float) (usage: GPUBufferUsageFlags) =
    let d = createEmpty<GPUBufferDescriptor>
    d.label <- Some label
    d.size <- size
    d.usage <- usage
    device.createBuffer d

let bindBuffer (binding: float) (buffer: GPUBuffer) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case4 buffer
    e

/// Field offsets of one reflected uniform buffer.
let private fieldsOf scope (uniforms : (string * int * int * int * (string * int) list) list) =
    match List.tryFind (fun (n, _, _, _, _) -> n = scope) uniforms with
    | Some (_, _, _, _, fields) -> fields
    | None -> []

let private uniformBinding scope (uniforms : (string * int * int * int * (string * int) list) list) =
    match List.tryFind (fun (n, _, _, _, _) -> n = scope) uniforms with
    | Some (_, _, binding, _, _) -> float binding
    | None -> failwithf "uniform buffer %s not found" scope

let private storageBinding name (storage : (string * int * int * string) list) =
    match List.tryFind (fun (n, _, _, _) -> n = name) storage with
    | Some (_, _, binding, _) -> float binding
    | None -> failwithf "storage buffer %s not found" name

let private setField (data : float32[]) (fields : (string * int) list) (name : string) (value : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) -> data.[offset / 4] <- value
    | None -> failwithf "uniform field %s not found" name

// ---------------------------------------------------------------------------
// Scene constants (must match tools/ShaderGen/Raytrace.fs)
// ---------------------------------------------------------------------------

/// MaxWidth / MaxHeight in Raytrace.fs; the storage buffer is allocated once
/// for this resolution, the render scale only changes the dispatched area.
let maxWidth = 960
let maxHeight = 540

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

let init () = task {
    let canvas : HTMLCanvasElement = unbox (document.getElementById "gpu")
    let ctx : GPUCanvasContext = canvas.getContextWebGPU

    let! (adapterOpt : GPUAdapter option) = awaitAny (gpu.requestAdapter())
    match adapterOpt with
    | None ->
        printfn "WebGPU: no adapter available"
        return ()
    | Some adapter ->
        let! (device : GPUDevice) = awaitAny (adapter.requestDevice())
        device.onuncapturederror <-
            Some(fun (ev : GPUUncapturedErrorEvent) ->
                printfn "WebGPU error: %s" ev.error.message
                box ())

        let format = gpu.getPreferredCanvasFormat()
        let cfg = createEmpty<GPUCanvasConfiguration>
        cfg.device <- device
        cfg.format <- format
        cfg.alphaMode <- Some GPUCanvasAlphaMode.Opaque
        ctx.configure cfg

        let resize () =
            let dpr = window.devicePixelRatio
            canvas.width <- int (float canvas.clientWidth * dpr)
            canvas.height <- int (float canvas.clientHeight * dpr)
        resize ()
        window.addEventListener("resize", fun (_ : Event) -> resize ()) |> ignore

        // -- shader modules --------------------------------------------------
        let mkModule (label : string) (code : string) =
            let d = createEmpty<GPUShaderModuleDescriptor>
            d.label <- Some label
            d.code <- code
            device.createShaderModule d

        // port-fable-generator: the two modules are assembled at runtime by the
        // 100%-Fable generator (sibling webgpu repo: spike/RaytraceShaders.fs
        // through Wgsl.Backend); the generated files still provide the binding
        // and uniform-offset metadata the buffers and bind groups below use.
        let assemble (build : unit -> Wgsl.CModule) =
            (Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig
                (build ())).code
        let traceModule = mkModule "raytrace" (assemble RaytraceShaders.buildRaytrace)
        let presentModule = mkModule "raytrace-present" (assemble RaytraceShaders.buildPresent)

        // -- pixel storage buffer + uniforms ---------------------------------
        let pixelCount = maxWidth * maxHeight
        let pixelsBuf =
            makeBuffer device "raytrace-pixels"
                (float (pixelCount * 16))
                (GPUBufferUsage.Storage ||| GPUBufferUsage.CopyDst ||| GPUBufferUsage.CopySrc)

        let uniformUsage = GPUBufferUsage.Uniform ||| GPUBufferUsage.CopyDst
        let traceParamsBuf = makeBuffer device "raytrace-params" 64. uniformUsage
        let presentParamsBuf = makeBuffer device "raytrace-present-params" 16. uniformUsage

        let traceData = Microsoft.FSharp.Collections.Array.zeroCreate<float32> 16
        let presentData = Microsoft.FSharp.Collections.Array.zeroCreate<float32> 4

        let traceFields = fieldsOf "Params" RaytraceShader.uniforms
        let presentFields = fieldsOf "Params" RaytracePresentShader.uniforms

        // -- compute pipeline ------------------------------------------------
        let cd = createEmpty<GPUComputePipelineDescriptor>
        cd.label <- Some "raytrace"
        cd.layout <- U2.Case2 GPUAutoLayoutMode.Auto
        let cs = createEmpty<GPUProgrammableStage>
        cs.``module`` <- traceModule
        cs.entryPoint <- Some RaytraceShader.entry
        cd.compute <- cs
        let tracePipeline = device.createComputePipeline cd

        // -- present pipeline ------------------------------------------------
        let pd = createEmpty<GPURenderPipelineDescriptor>
        pd.label <- Some "raytrace-present"
        pd.layout <- U2.Case2 GPUAutoLayoutMode.Auto

        let vs = createEmpty<GPUVertexState>
        vs.``module`` <- presentModule
        vs.entryPoint <- Some RaytracePresentShader.vertexEntry
        vs.buffers <- Some (ResizeArray [])
        pd.vertex <- vs

        let fs = createEmpty<GPUFragmentState>
        fs.``module`` <- presentModule
        fs.entryPoint <- Some RaytracePresentShader.fragmentEntry
        let target = createEmpty<GPUColorTargetState>
        target.format <- format
        fs.targets <- ResizeArray [ target ]
        pd.fragment <- Some fs

        let prim = createEmpty<GPUPrimitiveState>
        prim.topology <- Some GPUPrimitiveTopology.TriangleList
        pd.primitive <- Some prim
        let presentPipeline = device.createRenderPipeline pd

        // -- bind groups -----------------------------------------------------
        let mkBindGroup (layout : GPUBindGroupLayout) (label : string) (entries : (float * GPUBuffer) list) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.label <- Some label
            d.layout <- layout
            d.entries <- ResizeArray [ for (b, buf) in entries -> bindBuffer b buf ]
            device.createBindGroup d

        let traceBG =
            mkBindGroup (tracePipeline.getBindGroupLayout 0.) "raytrace-bg" [
                uniformBinding "Params" RaytraceShader.uniforms, traceParamsBuf
                storageBinding "pixels" RaytraceShader.storageBuffers, pixelsBuf
            ]

        let presentBG =
            mkBindGroup (presentPipeline.getBindGroupLayout 0.) "raytrace-present-bg" [
                uniformBinding "Params" RaytracePresentShader.uniforms, presentParamsBuf
                storageBinding "pixels" RaytracePresentShader.storageBuffers, pixelsBuf
            ]

        // -- interactive camera ----------------------------------------------
        let mutable camYaw = Math.PI / 2.0
        let mutable camPitch = 0.385
        let mutable camDistance = 3.72
        let mutable targetX = 0.0
        let mutable targetY = 0.55
        let mutable targetZ = 0.0
        let mutable dragging = 0
        let mutable lastX = 0.0
        let mutable lastY = 0.0
        let mutable lastInteract = 0.0

        let resetCamera () =
            camYaw <- Math.PI / 2.0
            camPitch <- 0.385
            camDistance <- 3.72
            targetX <- 0.0
            targetY <- 0.55
            targetZ <- 0.0

        let bumpPitch (d : float) =
            camPitch <- max -0.15 (min 1.35 (camPitch + d))

        let bumpZoom (f : float) =
            camDistance <- max 1.6 (min 10.0 (camDistance * f))

        // -- control panel ---------------------------------------------------
        let guiParams = createObj []
        guiParams?bounces <- 2.0
        guiParams?exposure <- 1.35
        guiParams?lightAzimuth <- 35.0
        guiParams?lightElevation <- 42.0
        guiParams?sphereSpeed <- 1.0
        guiParams?scale <- 1.0
        guiParams?paused <- false
        guiParams?resetView <- (fun () -> resetCamera ())

        let gui = makeGui LilGui "ray tracer"
        addSlider gui guiParams "bounces" 1. 4. 1. |> named "bounces" |> ignore
        addSlider gui guiParams "exposure" 0.4 3. 0.05 |> named "exposure" |> ignore
        addSlider gui guiParams "lightAzimuth" 0. 360. 1. |> named "light azimuth (°)" |> ignore
        addSlider gui guiParams "lightElevation" 5. 89. 1. |> named "light elevation (°)" |> ignore
        addSlider gui guiParams "sphereSpeed" 0. 2. 0.05 |> named "sphere speed" |> ignore
        addSlider gui guiParams "scale" 0.4 1. 0.05 |> named "render scale" |> ignore
        addControl gui guiParams "paused" |> named "pause" |> ignore
        addControl gui guiParams "resetView" |> named "reset view" |> ignore
        window?__params <- guiParams

        // -- pointer / keyboard camera ----------------------------------------
        canvas.addEventListener("pointerdown", fun (e : Event) ->
            let pe = e :?> PointerEvent
            dragging <- (if pe.button = 2 || pe.shiftKey then 2 else 1)
            lastX <- pe.clientX
            lastY <- pe.clientY
            lastInteract <- wallNow ()
            setCursor canvas (if dragging = 2 then "move" else "grabbing")) |> ignore

        window.addEventListener("pointermove", fun (e : Event) ->
            let pe = e :?> PointerEvent
            if dragging <> 0 then
                let dx = pe.clientX - lastX
                let dy = pe.clientY - lastY
                lastX <- pe.clientX
                lastY <- pe.clientY
                lastInteract <- wallNow ()
                if dragging = 1 then
                    camYaw <- camYaw - dx * 0.006
                    bumpPitch (-dy * 0.005)
                else
                    let s = camDistance * 0.0016
                    targetX <- targetX - dx * s * cos camYaw
                    targetZ <- targetZ + dx * s * sin camYaw
                    targetY <- targetY + dy * s) |> ignore

        window.addEventListener("pointerup", fun (_ : Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        window.addEventListener("pointercancel", fun (_ : Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        canvas.addEventListener("wheel", fun (e : Event) ->
            let we = e :?> WheelEvent
            bumpZoom (exp (we.deltaY * 0.0012))
            lastInteract <- wallNow ()) |> ignore

        canvas.addEventListener("contextmenu", fun (e : Event) -> e.preventDefault()) |> ignore

        window.addEventListener("keydown", fun (e : Event) ->
            let ke = e :?> KeyboardEvent
            let t = ke.target :?> HTMLElement
            let onInput = not (isNull t) && t.tagName = "INPUT"
            if not onInput then
                let step = if ke.shiftKey then 4.0 else 1.0
                let mutable handled = true
                match ke.key with
                | "ArrowLeft" -> camYaw <- camYaw + 0.06 * step
                | "ArrowRight" -> camYaw <- camYaw - 0.06 * step
                | "ArrowUp" -> bumpPitch (0.06 * step)
                | "ArrowDown" -> bumpPitch (-0.06 * step)
                | "+" | "=" -> bumpZoom 0.92
                | "-" | "_" -> bumpZoom 1.08
                | " " ->
                    let p : bool = guiParams?paused
                    guiParams?paused <- not p
                | "r" | "R" -> resetCamera ()
                | _ -> handled <- false
                if handled then
                    ke.preventDefault ()
                    lastInteract <- wallNow ()) |> ignore

        // -- frame loop ------------------------------------------------------
        let mutable shaderTime = 0.0
        let mutable lastTime = 0.0
        let mutable frames = 0

        let rec frame (t : float) =
            let now = t * 0.001
            let dt = if lastTime = 0.0 then 0.0 else min 0.1 (now - lastTime)
            lastTime <- now

            let paused : bool = guiParams?paused
            let bounces : float = guiParams?bounces
            let exposure : float = guiParams?exposure
            let lightAzimuth : float = guiParams?lightAzimuth
            let lightElevation : float = guiParams?lightElevation
            let sphereSpeed : float = guiParams?sphereSpeed
            let scale : float = guiParams?scale

            if not paused then shaderTime <- shaderTime + dt

            // Auto-orbit resumes two seconds after the last interaction.
            if not paused && wallNow () - lastInteract > 2.0 then
                camYaw <- camYaw + dt * 0.16

            let width = max 64 (int (float maxWidth * scale))
            let height = max 36 (int (float maxHeight * scale))

            setField traceData traceFields "bounces" (float32 bounces)
            setField traceData traceFields "height" (float32 height)
            setField traceData traceFields "lightAzimuth" (float32 (lightAzimuth * Math.PI / 180.0))
            setField traceData traceFields "lightElevation" (float32 (lightElevation * Math.PI / 180.0))
            setField traceData traceFields "sphereSpeed" (float32 sphereSpeed)
            setField traceData traceFields "time" (float32 shaderTime)
            setField traceData traceFields "width" (float32 width)
            setField traceData traceFields "camYaw" (float32 camYaw)
            setField traceData traceFields "camPitch" (float32 camPitch)
            setField traceData traceFields "camDistance" (float32 camDistance)
            setField traceData traceFields "targetX" (float32 targetX)
            setField traceData traceFields "targetY" (float32 targetY)
            setField traceData traceFields "targetZ" (float32 targetZ)
            device.queue.writeBuffer(traceParamsBuf, 0., !!traceData)

            setField presentData presentFields "exposure" (float32 exposure)
            setField presentData presentFields "height" (float32 height)
            setField presentData presentFields "width" (float32 width)
            device.queue.writeBuffer(presentParamsBuf, 0., !!presentData)

            let enc = device.createCommandEncoder()

            let cp = enc.beginComputePass()
            cp.setPipeline tracePipeline
            cp.setBindGroup(0., Some traceBG)
            cp.dispatchWorkgroups(float ((width + 7) / 8), float ((height + 7) / 8), 1.)
            cp.``end``()

            let pass =
                enc.beginRenderPass (
                    let d = createEmpty<GPURenderPassDescriptor>
                    let ca = createEmpty<GPURenderPassColorAttachment>
                    ca.view <- U2.Case2 (ctx.getCurrentTexture().createView())
                    ca.clearValue <- Some (U2.Case1 [| 0.0; 0.0; 0.0; 1.0 |])
                    ca.loadOp <- GPULoadOp.Clear
                    ca.storeOp <- GPUStoreOp.Store
                    d.colorAttachments <- ResizeArray [ ca ]
                    d
                )
            pass.setPipeline presentPipeline
            pass.setBindGroup(0., Some presentBG)
            pass.draw 3.
            pass.``end``()

            device.queue.submit (ResizeArray [ enc.finish() ])
            frames <- frames + 1
            window?__frames <- float frames
            schedule ()

        and schedule () =
            if documentHidden () then
                scheduleTimeout (fun () -> frame (nowMs ())) |> ignore
            else
                window.requestAnimationFrame (fun (t : float) -> frame t) |> ignore

        schedule ()
}

init () |> ignore
