module LSystemDemo

// Interactive L-system tree with runtime grammars and 3D turtle geometry.
//
// Fable expands the validated axiom/rules when the grammar or depth changes
// and uploads the symbols. The GPU then:
//   1. `lsystem-build` interprets those symbols with a 3D turtle.
//   2. `lsystem-animate` walks each segment's parent chain and applies growth,
//      wind and a coherent perturbation field.
//   3. `lsystem` draws one instanced quad per segment.
//
// The sliders and grammar controls only update uniforms or request a rebuild.

open System
open System.Threading.Tasks
open Fable.Core
open Fable.Core.JS
open Fable.Core.JsInterop
open Browser
open Browser.Types
// Browser.Types shadows F#'s Array module; reopen it last.
open Microsoft.FSharp.Collections
open ShaderMetadata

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

[<Emit("$0.add($1, $2, $3)")>]
let private addMenu (gui: obj) (target: obj) (prop: string) (options: string[]) : obj = jsNative

[<Emit("$1.name($0)")>]
let private named (label: string) (ctrl: obj) : obj = jsNative

[<Emit("$0.updateDisplay()")>]
let private updateDisplay (ctrl: obj) : unit = jsNative

[<Emit("$0.style.cursor = $1")>]
let private setCursor (el: obj) (c: string) : unit = jsNative

// requestAnimationFrame is suspended in hidden tabs
[<Emit("$1.onChange(() => $0())")>]
let private onChangeUnit (f: unit -> unit) (ctrl: obj) : obj = jsNative

// requestAnimationFrame is suspended in hidden tabs (and in automation
// harnesses); fall back to a timer so the demo still renders one frame at a
// time instead of staying black.
[<Emit("document.hidden")>]
let private documentHidden () : bool = jsNative

[<Emit("performance.now()")>]
let private nowMs () : float = jsNative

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


let private setField (data : float32[]) (fields : (string * int) list) (name : string) (value : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) -> data.[offset / 4] <- value
    | None -> failwithf "uniform field %s not found" name

// ---------------------------------------------------------------------------
// Scene constants (must match tools/ShaderGen/LSystem.fs)
// ---------------------------------------------------------------------------

/// MaxSegments in the build shader.
let maxSegments = 32768
/// Scalar-only WGSL structs: Segment and StackEntry are 56 bytes;
/// AnimSegment is 32 bytes and Bounds is 24 bytes.
let segmentStride = 56
let animStride = 32
let stackStride = 56
let maxStack = 256
/// One u32 per symbol. Depth 7 expands to ~221k symbols; 256k is headroom.
let symbolCapacity = 262144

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

        // Assemble the Fable DSL modules and keep their reflection metadata.
        let assemble (build : unit -> Wgsl.CModule) =
            Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (build ())
        let buildShader = assemble LSystemShaders.buildLSystemBuild
        let animateShader = assemble LSystemShaders.buildLSystemAnimate
        let renderShader = assemble LSystemShaders.buildLSystem
        let buildModule = mkModule "lsystem-build" buildShader.code
        let animateModule = mkModule "lsystem-animate" animateShader.code
        let renderModule = mkModule "lsystem-render" renderShader.code

        // -- storage buffers -------------------------------------------------
        let storage = GPUBufferUsage.Storage ||| GPUBufferUsage.CopyDst ||| GPUBufferUsage.CopySrc
        let bufA = makeBuffer device "lsystem-symbols-a" (float symbolCapacity * 4.) storage
        let metaBuf = makeBuffer device "lsystem-meta" 16. storage
        let segmentsBuf = makeBuffer device "lsystem-segments" (float (maxSegments * segmentStride)) storage
        let animatedBuf = makeBuffer device "lsystem-animated" (float (maxSegments * animStride)) storage
        let stackBuf = makeBuffer device "lsystem-stack" (float (maxStack * stackStride)) storage
        let boundsBuf = makeBuffer device "lsystem-bounds" 24. storage

        // -- uniform buffers -------------------------------------------------
        let uniformUsage = GPUBufferUsage.Uniform ||| GPUBufferUsage.CopyDst
        let makeUniformBuffer label shader =
            let size = uniformSize "Uniforms" shader
            let data = Microsoft.FSharp.Collections.Array.zeroCreate<float32> (size / 4)
            let buffer = makeBuffer device label (float size) uniformUsage
            data, buffer

        let buildData, buildParamsBuf = makeUniformBuffer "lsystem-build-params" buildShader
        let animateData, animateParamsBuf = makeUniformBuffer "lsystem-animate-params" animateShader
        let renderData, renderParamsBuf = makeUniformBuffer "lsystem-render-params" renderShader

        let buildFields = fieldsOf "Uniforms" buildShader
        let animateFields = fieldsOf "Uniforms" animateShader
        let renderFields = fieldsOf "Uniforms" renderShader

        // -- compute pipelines -----------------------------------------------
        let mkCompute (label : string) (mod' : GPUShaderModule) (entry : string) =
            let d = createEmpty<GPUComputePipelineDescriptor>
            d.label <- Some label
            d.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let cs = createEmpty<GPUProgrammableStage>
            cs.``module`` <- mod'
            cs.entryPoint <- Some entry
            d.compute <- cs
            device.createComputePipeline d

        let buildPipeline = mkCompute "lsystem-build" buildModule (computeEntry buildShader)
        let animatePipeline = mkCompute "lsystem-animate" animateModule (computeEntry animateShader)

        // -- render pipeline -------------------------------------------------
        let pd = createEmpty<GPURenderPipelineDescriptor>
        pd.label <- Some "lsystem-render"
        pd.layout <- U2.Case2 GPUAutoLayoutMode.Auto

        let vs = createEmpty<GPUVertexState>
        vs.``module`` <- renderModule
        vs.entryPoint <- Some (vertexEntry renderShader)
        let attr = createEmpty<GPUVertexAttribute>
        attr.format <- GPUVertexFormat.Float32x2
        attr.offset <- 0.
        attr.shaderLocation <- 0.
        let vb = createEmpty<GPUVertexBufferLayout>
        vb.arrayStride <- 8.
        vb.stepMode <- Some GPUVertexStepMode.Vertex
        vb.attributes <- ResizeArray [ attr ]
        vs.buffers <- Some (ResizeArray [ vb ])
        pd.vertex <- vs

        let fs = createEmpty<GPUFragmentState>
        fs.``module`` <- renderModule
        fs.entryPoint <- Some (fragmentEntry renderShader)
        let target = createEmpty<GPUColorTargetState>
        target.format <- format
        fs.targets <- ResizeArray [ target ]
        pd.fragment <- Some fs

        let prim = createEmpty<GPUPrimitiveState>
        prim.topology <- Some GPUPrimitiveTopology.TriangleStrip
        pd.primitive <- Some prim
        let renderPipeline = device.createRenderPipeline pd

        // -- one quad per segment: x along the branch, y across it -----------
        let quad = [| 0.0f; -1.0f; 0.0f; 1.0f; 1.0f; -1.0f; 1.0f; 1.0f |]
        let quadBuf = makeBuffer device "lsystem-quad" 32. (GPUBufferUsage.Vertex ||| GPUBufferUsage.CopyDst)
        device.queue.writeBuffer(quadBuf, 0., !!quad)

        // -- bind groups -----------------------------------------------------
        let mkBindGroup (layout : GPUBindGroupLayout) (label : string) (entries : (float * GPUBuffer) list) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.label <- Some label
            d.layout <- layout
            d.entries <- ResizeArray [ for (b, buf) in entries -> bindBuffer b buf ]
            device.createBindGroup d

        let buildBG =
            mkBindGroup (buildPipeline.getBindGroupLayout (uniformGroup "Uniforms" buildShader)) "lsystem-build-bg" [
                uniformBinding "Uniforms" buildShader, buildParamsBuf
                storageBinding "bufA" buildShader, bufA
                storageBinding "meta" buildShader, metaBuf
                storageBinding "segments" buildShader, segmentsBuf
                storageBinding "stack" buildShader, stackBuf
                storageBinding "bounds" buildShader, boundsBuf
            ]

        let animateBG =
            mkBindGroup (animatePipeline.getBindGroupLayout (uniformGroup "Uniforms" animateShader)) "lsystem-animate-bg" [
                uniformBinding "Uniforms" animateShader, animateParamsBuf
                storageBinding "animated" animateShader, animatedBuf
                storageBinding "meta" animateShader, metaBuf
                storageBinding "segments" animateShader, segmentsBuf
                storageBinding "bounds" animateShader, boundsBuf
            ]

        let renderBG =
            mkBindGroup (renderPipeline.getBindGroupLayout (uniformGroup "Uniforms" renderShader)) "lsystem-render-bg" [
                uniformBinding "Uniforms" renderShader, renderParamsBuf
                storageBinding "animated" renderShader, animatedBuf
                storageBinding "bounds" renderShader, boundsBuf
            ]

        // -- control panel ---------------------------------------------------
        let mutable rebuildRequested = true
        let mutable resetGrowth = true

        // -- interactive orthographic camera ---------------------------------
        let mutable camYaw = 0.0
        let mutable camPitch = 0.0
        let mutable panX = 0.0
        let mutable panY = 0.0
        let mutable dragging = 0
        let mutable lastX = 0.0
        let mutable lastY = 0.0

        let hudEl = document.getElementById "hud"
        let showStatus (message: string) = hudEl.textContent <- message
        let reportError (message: string) =
            showStatus ("Grammar error: " + message + " · previous tree kept")
            window?__grammarError <- message

        let defaultPreset = LSystemGrammar.defaultPreset
        let guiParams = createObj []
        guiParams?axiom <- defaultPreset.Axiom
        guiParams?rules <- defaultPreset.Rules
        guiParams?depth <- float defaultPreset.Depth
        guiParams?angle <- defaultPreset.Angle
        guiParams?referenceJitter <- defaultPreset.ReferenceJitter
        guiParams?jitter <- 0.0
        guiParams?threeD <- false
        guiParams?growth <- 1.0
        guiParams?wind <- 0.55
        guiParams?perturbation <- 0.35
        guiParams?zoom <- 1.0
        guiParams?paused <- false
        guiParams?rebuild <- (fun () ->
            rebuildRequested <- true
            resetGrowth <- true)

        let markRebuild () = rebuildRequested <- true

        let gui = makeGui LilGui "L-system"
        let axiomControl =
            addControl gui guiParams "axiom"
            |> named "axiom"
            |> onChangeUnit markRebuild
        let rulesControl =
            addControl gui guiParams "rules"
            |> named "rules"
            |> onChangeUnit markRebuild
        let depthControl =
            addSlider gui guiParams "depth" 1. 7. 1.
            |> named "depth"
            |> onChangeUnit markRebuild
        let angleControl =
            addSlider gui guiParams "angle" 5. 90. 1.
            |> named "angle (°)"
            |> onChangeUnit markRebuild
        let referenceJitterControl =
            addControl gui guiParams "referenceJitter"
            |> named "reference factors"
            |> onChangeUnit markRebuild
        let jitterControl =
            addSlider gui guiParams "jitter" 0. 1. 0.01
            |> named "jitter"
            |> onChangeUnit markRebuild

        let presetNames =
            LSystemGrammar.presets
            |> List.map (fun preset -> preset.Name)
            |> Microsoft.FSharp.Collections.Array.ofList
        guiParams?preset <- defaultPreset.Name
        let applyPreset () =
            let selected : string = guiParams?preset
            match LSystemGrammar.presets |> List.tryFind (fun preset -> preset.Name = selected) with
            | Some preset ->
                guiParams?axiom <- preset.Axiom
                guiParams?rules <- preset.Rules
                guiParams?depth <- float preset.Depth
                guiParams?angle <- preset.Angle
                guiParams?referenceJitter <- preset.ReferenceJitter
                guiParams?jitter <- 0.0
                updateDisplay axiomControl
                updateDisplay rulesControl
                updateDisplay depthControl
                updateDisplay angleControl
                updateDisplay referenceJitterControl
                updateDisplay jitterControl
                rebuildRequested <- true
                resetGrowth <- true
            | None -> ()
        addMenu gui guiParams "preset" presetNames
            |> named "grammar preset"
            |> onChangeUnit applyPreset
            |> ignore

        addControl gui guiParams "threeD" |> named "3D branches" |> onChangeUnit markRebuild |> ignore
        addSlider gui guiParams "growth" 0. 1. 0.01 |> named "growth" |> ignore
        addSlider gui guiParams "wind" 0. 1. 0.01 |> named "wind" |> ignore
        addSlider gui guiParams "perturbation" 0. 1. 0.01 |> named "perturbation" |> ignore
        let zoomControl =
            addSlider gui guiParams "zoom" 0.5 2.5 0.05
            |> named "zoom"
        addControl gui guiParams "paused" |> named "pause" |> ignore
        addControl gui guiParams "rebuild" |> named "replay growth" |> ignore
        window?__params <- guiParams
        window?__grammarError <- ""

        // -- interactive camera (three.js OrbitControls conventions) -----------
        let bumpPitch (delta: float) =
            camPitch <- max -1.45 (min 1.45 (camPitch + delta))

        let bumpZoom (factor: float) =
            let current : float = guiParams?zoom
            guiParams?zoom <- max 0.5 (min 2.5 (current * factor))
            updateDisplay zoomControl

        let resetCamera () =
            camYaw <- 0.0
            camPitch <- 0.0
            panX <- 0.0
            panY <- 0.0
            guiParams?zoom <- 1.0
            updateDisplay zoomControl
        guiParams?resetView <- (fun () -> resetCamera ())
        addControl gui guiParams "resetView" |> named "reset view" |> ignore

        setCursor canvas "grab"
        canvas.addEventListener("pointerdown", fun (e: Event) ->
            let pe = e :?> PointerEvent
            dragging <- (if pe.button = 2 || pe.shiftKey then 2 else 1)
            lastX <- pe.clientX
            lastY <- pe.clientY
            setCursor canvas (if dragging = 2 then "move" else "grabbing")) |> ignore

        window.addEventListener("pointermove", fun (e: Event) ->
            let pe = e :?> PointerEvent
            if dragging <> 0 then
                let dx = pe.clientX - lastX
                let dy = pe.clientY - lastY
                lastX <- pe.clientX
                lastY <- pe.clientY
                if dragging = 1 then
                    camYaw <- camYaw - dx * 0.006
                    bumpPitch (-dy * 0.005)
                else
                    let width = max 1.0 (float canvas.clientWidth)
                    let height = max 1.0 (float canvas.clientHeight)
                    panX <- panX + 2.0 * dx / width
                    panY <- panY - 2.0 * dy / height) |> ignore

        window.addEventListener("pointerup", fun (_: Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        window.addEventListener("pointercancel", fun (_: Event) ->
            dragging <- 0
            setCursor canvas "grab") |> ignore

        canvas.addEventListener("wheel", fun (e: Event) ->
            let we = e :?> WheelEvent
            we.preventDefault()
            bumpZoom (exp (-we.deltaY * 0.0012))) |> ignore

        canvas.addEventListener("contextmenu", fun (e: Event) -> e.preventDefault()) |> ignore

        window.addEventListener("keydown", fun (e: Event) ->
            let ke = e :?> KeyboardEvent
            let t = ke.target :?> HTMLElement
            let onInput =
                not (isNull t)
                && (t.tagName = "INPUT" || t.tagName = "SELECT" || t.tagName = "TEXTAREA")
            if not onInput then
                let step = if ke.shiftKey then 4.0 else 1.0
                let mutable handled = true
                match ke.key with
                | "ArrowLeft" -> camYaw <- camYaw + 0.06 * step
                | "ArrowRight" -> camYaw <- camYaw - 0.06 * step
                | "ArrowUp" -> bumpPitch (0.06 * step)
                | "ArrowDown" -> bumpPitch (-0.06 * step)
                | "+" | "=" -> bumpZoom 1.08
                | "-" | "_" -> bumpZoom 0.92
                | "r" | "R" -> resetCamera ()
                | _ -> handled <- false
                if handled then
                    ke.preventDefault()) |> ignore

        // -- frame loop ------------------------------------------------------
        let mutable currentGrowth = 0.0
        let mutable shaderTime = 0.0
        let mutable lastTime = 0.0
        let mutable frames = 0
        let mutable manual = false

        let mutable frame : float -> unit = fun _ -> ()
        let mutable schedule : unit -> unit = fun () -> ()
        frame <- fun (t : float) ->
            let now = t * 0.001
            let dt = if lastTime = 0.0 then 0.0 else min 0.1 (now - lastTime)
            lastTime <- now

            let paused : bool = guiParams?paused
            let targetGrowth : float = guiParams?growth
            let depth : int = int (float guiParams?depth)
            let angleDeg : float = guiParams?angle
            let referenceJitter : bool = guiParams?referenceJitter
            let jitter : float = guiParams?jitter
            let threeD : bool = guiParams?threeD
            let wind : float = guiParams?wind
            let perturbation : float = guiParams?perturbation
            let zoom : float = guiParams?zoom

            if not paused then shaderTime <- shaderTime + dt

            // Ease the revealed fraction toward the slider (and toward 1 after
            // a rebuild, where currentGrowth is reset to 0).
            currentGrowth <- currentGrowth + (targetGrowth - currentGrowth) * min 1.0 (2.2 * dt)
            if abs (targetGrowth - currentGrowth) < 0.001 then currentGrowth <- targetGrowth

            setField buildData buildFields "angle" (float32 (angleDeg * Math.PI / 180.0))
            setField buildData buildFields "referenceJitter" (if referenceJitter then 1.0f else 0.0f)
            setField buildData buildFields "jitter" (float32 jitter)
            setField buildData buildFields "threeD" (if threeD then 1.0f else 0.0f)
            device.queue.writeBuffer(buildParamsBuf, 0., !!buildData)

            setField animateData animateFields "growth" (float32 currentGrowth)
            setField animateData animateFields "time" (float32 shaderTime)
            setField animateData animateFields "wind" (float32 wind)
            setField animateData animateFields "perturbation" (float32 perturbation)
            setField animateData animateFields "threeD" (if threeD then 1.0f else 0.0f)
            device.queue.writeBuffer(animateParamsBuf, 0., !!animateData)

            setField renderData renderFields "maxDepth" (float32 depth)
            setField renderData renderFields "zoom" (float32 zoom)
            setField renderData renderFields "yaw" (float32 camYaw)
            setField renderData renderFields "pitch" (float32 camPitch)
            setField renderData renderFields "panX" (float32 panX)
            setField renderData renderFields "panY" (float32 panY)
            device.queue.writeBuffer(renderParamsBuf, 0., !!renderData)

            let enc = device.createCommandEncoder()

            if rebuildRequested then
                rebuildRequested <- false
                let axiomText : string = guiParams?axiom
                let rulesText : string = guiParams?rules
                let expanded =
                    match LSystemGrammar.parse axiomText rulesText with
                    | Error message -> Error message
                    | Ok grammar -> LSystemGrammar.expand grammar depth symbolCapacity
                match expanded with
                | Error message -> reportError message
                | Ok symbols ->
                    if symbols.Length > 0 then
                        device.queue.writeBuffer(bufA, 0., !!symbols)
                    let metaData = [| uint32 symbols.Length |]
                    device.queue.writeBuffer(metaBuf, 0., !!metaData)
                    if resetGrowth then
                        resetGrowth <- false
                        currentGrowth <- 0.0
                    let cp = enc.beginComputePass()
                    cp.setPipeline buildPipeline
                    cp.setBindGroup(0., Some buildBG)
                    cp.dispatchWorkgroups(1.)
                    cp.``end``()
                    showStatus (sprintf "L-system: %d symbols · depth %d" symbols.Length depth)
                    window?__grammarError <- ""

            let ap = enc.beginComputePass()
            ap.setPipeline animatePipeline
            ap.setBindGroup(0., Some animateBG)
            ap.dispatchWorkgroups(float (maxSegments / 64))
            ap.``end``()

            let pass =
                enc.beginRenderPass (
                    let d = createEmpty<GPURenderPassDescriptor>
                    let ca = createEmpty<GPURenderPassColorAttachment>
                    ca.view <- U2.Case2 (ctx.getCurrentTexture().createView())
                    ca.clearValue <- Some (U2.Case1 [| 0.043; 0.055; 0.039; 1.0 |])
                    ca.loadOp <- GPULoadOp.Clear
                    ca.storeOp <- GPUStoreOp.Store
                    d.colorAttachments <- ResizeArray [ ca ]
                    d
                )
            pass.setPipeline renderPipeline
            pass.setVertexBuffer(0., Some quadBuf)
            pass.setBindGroup(0., Some renderBG)
            pass.draw(4., float maxSegments)
            pass.``end``()

            device.queue.submit (ResizeArray [ enc.finish() ])
            frames <- frames + 1
            window?__frames <- float frames
            if not manual then schedule ()

        schedule <- fun () ->
            if documentHidden () then
                scheduleTimeout (fun () -> frame (nowMs ())) |> ignore
            else
                window.requestAnimationFrame (fun (t : float) -> frame t) |> ignore

        // Headless capture hook: drive a fixed number of 33 ms frames.
        window?__step <-
            (fun (n : int) ->
                manual <- true
                let mutable t = nowMs ()
                for _ in 1 .. n do
                    t <- t + 33.0
                    frame t)

        schedule ()
}

init () |> ignore
