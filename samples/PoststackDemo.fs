module PoststackDemo

// Poststack: an HDR effects rack over the software ray tracer.
//
// The ray tracer (tools/ShaderGen/Raytrace.fs) now writes linear HDR radiance.
// A copy pass moves it into an rgba16float texture; the post chain then runs
// either as one `Effect.compose`-fused fragment shader (tools/ShaderGen/
// Poststack.fs, constant-folded per chain length) or as a hand-rolled
// ping-pong sequence of single-effect passes over rgba16f / rgba8 textures.
//
// GPU timings come from timestamp queries when the adapter supports
// `timestamp-query`; the merged `Post` uniform layout is shown in the byte-map
// panel. The 4x zoom toggle makes 8-bit banding visible.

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
let private makeGui (cls : obj) (title : string) : obj = jsNative

[<Emit("$0.add($1, $2, $3, $4, $5)")>]
let private addSlider (gui : obj) (target : obj) (prop : string) (mn : float) (mx : float) (step : float) : obj = jsNative

[<Emit("$0.add($1, $2)")>]
let private addControl (gui : obj) (target : obj) (prop : string) : obj = jsNative

[<Emit("$0.add($1, $2, $3)")>]
let private addOptions (gui : obj) (target : obj) (prop : string) (options : obj) : obj = jsNative

[<Emit("$0.addFolder($1)")>]
let private addFolder (gui : obj) (name : string) : obj = jsNative

[<Emit("$0.close()")>]
let private collapse (folder : obj) : unit = jsNative

[<Emit("$1.name($0)")>]
let private named (label : string) (ctrl : obj) : obj = jsNative

// ---------------------------------------------------------------------------
// DOM / timing helpers
// ---------------------------------------------------------------------------

[<Emit("document.hidden")>]
let private documentHidden () : bool = jsNative

[<Emit("performance.now()")>]
let private nowMs () : float = jsNative

let private wallNow () : float = nowMs () * 0.001

[<Emit("window.setTimeout($0, 16)")>]
let private scheduleTimeout (f : unit -> unit) : obj = jsNative

[<Emit("$0.style.cursor = $1")>]
let private setCursor (el : obj) (c : string) : unit = jsNative

[<Emit("$0.style.transform = $1")>]
let private setTransform (el : obj) (v : string) : unit = jsNative

[<Emit("$0.style.imageRendering = $1")>]
let private setImageRendering (el : obj) (v : string) : unit = jsNative

[<Emit("$0.innerHTML = $1")>]
let private setInnerHtml (el : obj) (html : string) : unit = jsNative

[<Emit("$0.textContent = $1")>]
let private setText (el : obj) (text : string) : unit = jsNative

[<Emit("$0.then($1)")>]
let private promiseThen (p : Promise<'T>) (f : 'T -> unit) : unit = jsNative

/// WebGPU timestamps are u64 nanoseconds in the mapped ArrayBuffer.
[<Emit("Number(new BigUint64Array($0)[$1])")>]
let private readTimestamp (buffer : ArrayBuffer) (index : int) : float = jsNative

// ---------------------------------------------------------------------------
// GPU helpers
// ---------------------------------------------------------------------------

let awaitAny (p : 'p) : Task<'T> = unbox p

let makeBuffer (device : GPUDevice) (label : string) (size : float) (usage : GPUBufferUsageFlags) =
    let d = createEmpty<GPUBufferDescriptor>
    d.label <- Some label
    d.size <- size
    d.usage <- usage
    device.createBuffer d

let bindBuffer (binding : float) (buffer : GPUBuffer) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case4 buffer
    e

let bindTexture (binding : float) (view : GPUTextureView) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case3 view
    e

let bindSampler (binding : float) (sampler : GPUSampler) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case1 sampler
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

let private bufferSizeOf scope (uniforms : (string * int * int * int * (string * int) list) list) =
    match List.tryFind (fun (n, _, _, _, _) -> n = scope) uniforms with
    | Some (_, _, _, size, _) -> size
    | None -> failwithf "uniform buffer %s not found" scope

let private bufferSizeOfOpt scope (uniforms : (string * int * int * int * (string * int) list) list) =
    match List.tryFind (fun (n, _, _, _, _) -> n = scope) uniforms with
    | Some (_, _, _, size, _) -> size
    | None -> 0

let private storageBinding name (storage : (string * int * int * string) list) =
    match List.tryFind (fun (n, _, _, _) -> n = name) storage with
    | Some (_, _, binding, _) -> float binding
    | None -> failwithf "storage buffer %s not found" name

let private textureBindingOf (textures : (string * int * int) list) =
    match textures with
    | (_, _, binding) :: _ -> float binding
    | [] -> failwith "post shader has no input texture"

let private samplerBindingOf (samplers : (string * int * int) list) =
    match samplers with
    | (_, _, binding) :: _ -> float binding
    | [] -> failwith "post shader has no input sampler"

let private setField (data : float32[]) (fields : (string * int) list) (name : string) (value : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) -> data.[offset / 4] <- value
    | None -> failwithf "uniform field %s not found" name

/// Optional variant: a fused prefix only contains the fields its effects use.
let private setFieldOpt (data : float32[]) (fields : (string * int) list) (name : string) (value : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) -> data.[offset / 4] <- value
    | None -> ()

let private setVec2Opt (data : float32[]) (fields : (string * int) list) (name : string) (x : float32) (y : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) ->
        data.[offset / 4] <- x
        data.[offset / 4 + 1] <- y
    | None -> ()

// ---------------------------------------------------------------------------
// Constants (must match tools/ShaderGen/Raytrace.fs)
// ---------------------------------------------------------------------------

let maxWidth = 960
let maxHeight = 540
let maxPasses = 2 + 12
let timestampCount = 2 * maxPasses

// ---------------------------------------------------------------------------
// One compiled post variant (fused prefix or single effect)
// ---------------------------------------------------------------------------

type private PostPass =
    {
        variant : PoststackShaders.Variant
        pipelineCanvas : GPURenderPipeline
        pipeline16 : GPURenderPipeline option
        pipeline8 : GPURenderPipeline option
        uniformBuffer : GPUBuffer option
        data : float32[] option
        fields : (string * int) list
    }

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
        let hasTimestamps =
            let mutable found = false
            for f in adapter.features do
                if f = GPUFeatureName.TimestampQuery then found <- true
            found

        let deviceDesc = createEmpty<GPUDeviceDescriptor>
        if hasTimestamps then
            deviceDesc.requiredFeatures <- Some (ResizeArray [ GPUFeatureName.TimestampQuery ])

        let! (device : GPUDevice) = awaitAny (adapter.requestDevice(deviceDesc))
        // Automation / console hook: wait for GPU work after `__step`.
        window?__device <- device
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

        let traceModule = mkModule "raytrace" RaytraceShader.code
        let copyModule = mkModule "poststack-copy" RaytracePresentHdrShader.code

        // -- raytracer buffers ------------------------------------------------
        let pixelCount = maxWidth * maxHeight
        let pixelsBuf =
            makeBuffer device "raytrace-pixels"
                (float (pixelCount * 16))
                (GPUBufferUsage.Storage ||| GPUBufferUsage.CopyDst)

        let uniformUsage = GPUBufferUsage.Uniform ||| GPUBufferUsage.CopyDst
        let traceParamsBuf =
            makeBuffer device "raytrace-params"
                (float (bufferSizeOf "Params" RaytraceShader.uniforms)) uniformUsage
        let copyParamsBuf =
            makeBuffer device "poststack-copy-params"
                (float (bufferSizeOf "Params" RaytracePresentHdrShader.uniforms)) uniformUsage

        let traceData =
            Microsoft.FSharp.Collections.Array.zeroCreate<float32>
                (bufferSizeOf "Params" RaytraceShader.uniforms / 4)
        let copyData =
            Microsoft.FSharp.Collections.Array.zeroCreate<float32>
                (bufferSizeOf "Params" RaytracePresentHdrShader.uniforms / 4)

        let traceFields = fieldsOf "Params" RaytraceShader.uniforms
        let copyFields = fieldsOf "Params" RaytracePresentHdrShader.uniforms

        // -- trace pipeline / bind group --------------------------------------
        let tracePipeline =
            let d = createEmpty<GPUComputePipelineDescriptor>
            d.label <- Some "raytrace"
            d.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let cs = createEmpty<GPUProgrammableStage>
            cs.``module`` <- traceModule
            cs.entryPoint <- Some RaytraceShader.entry
            d.compute <- cs
            device.createComputePipeline d

        let mkBindGroup (layout : GPUBindGroupLayout) (label : string) (entries : GPUBindGroupEntry seq) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.label <- Some label
            d.layout <- layout
            d.entries <- ResizeArray entries
            device.createBindGroup d

        let traceBG =
            mkBindGroup (tracePipeline.getBindGroupLayout 0.) "raytrace-bg" [
                bindBuffer (uniformBinding "Params" RaytraceShader.uniforms) traceParamsBuf
                bindBuffer (storageBinding "pixels" RaytraceShader.storageBuffers) pixelsBuf
            ]

        // -- copy pipeline: HDR storage buffer -> rgba16float texture ---------
        let copyPipeline =
            let d = createEmpty<GPURenderPipelineDescriptor>
            d.label <- Some "poststack-copy"
            d.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- copyModule
            vs.entryPoint <- Some RaytracePresentHdrShader.vertexEntry
            vs.buffers <- Some (ResizeArray [])
            d.vertex <- vs
            let fs = createEmpty<GPUFragmentState>
            fs.``module`` <- copyModule
            fs.entryPoint <- Some RaytracePresentHdrShader.fragmentEntry
            let target = createEmpty<GPUColorTargetState>
            target.format <- GPUTextureFormat.Rgba16Float
            fs.targets <- ResizeArray [ target ]
            d.fragment <- Some fs
            let prim = createEmpty<GPUPrimitiveState>
            prim.topology <- Some GPUPrimitiveTopology.TriangleList
            d.primitive <- Some prim
            device.createRenderPipeline d

        let copyBG =
            mkBindGroup (copyPipeline.getBindGroupLayout 0.) "poststack-copy-bg" [
                bindBuffer (uniformBinding "Params" RaytracePresentHdrShader.uniforms) copyParamsBuf
                bindBuffer (storageBinding "pixels" RaytracePresentHdrShader.storageBuffers) pixelsBuf
            ]

        // -- textures ---------------------------------------------------------
        let mkView (label : string) (fmt : GPUTextureFormat) =
            let d = createEmpty<GPUTextureDescriptor>
            d.label <- Some label
            d.size <- U2.Case1 [| float maxWidth; float maxHeight; 1.0 |]
            d.format <- fmt
            d.usage <- GPUTextureUsage.RenderAttachment ||| GPUTextureUsage.TextureBinding
            (device.createTexture d).createView()

        let hdrView = mkView "post-hdr" GPUTextureFormat.Rgba16Float
        let a16View = mkView "post-a16" GPUTextureFormat.Rgba16Float
        let b16View = mkView "post-b16" GPUTextureFormat.Rgba16Float
        let a8View = mkView "post-a8" GPUTextureFormat.Rgba8Unorm
        let b8View = mkView "post-b8" GPUTextureFormat.Rgba8Unorm

        // Offscreen target for `__grab`: the canvas texture is invalidated by
        // presentation, so the last post pass is replayed into this texture and
        // copied to a buffer instead.
        let readbackTex =
            let d = createEmpty<GPUTextureDescriptor>
            d.label <- Some "poststack-readback"
            d.size <- U2.Case1 [| float maxWidth; float maxHeight; 1.0 |]
            d.format <- format
            d.usage <- GPUTextureUsage.RenderAttachment ||| GPUTextureUsage.CopySrc
            device.createTexture d
        let readbackView = readbackTex.createView()
        window?__readbackTexture <- readbackTex
        window?__readbackView <- readbackView

        let postSampler =
            let d = createEmpty<GPUSamplerDescriptor>
            d.addressModeU <- Some GPUAddressMode.ClampToEdge
            d.addressModeV <- Some GPUAddressMode.ClampToEdge
            d.magFilter <- Some GPUFilterMode.Linear
            d.minFilter <- Some GPUFilterMode.Linear
            device.createSampler d

        // -- post pipelines ---------------------------------------------------
        let mkPostPipeline (label : string) (module_ : GPUShaderModule)
                           (variant : PoststackShaders.Variant) (fmt : GPUTextureFormat) =
            let d = createEmpty<GPURenderPipelineDescriptor>
            d.label <- Some label
            d.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- module_
            vs.entryPoint <- Some variant.vertexEntry
            vs.buffers <- Some (ResizeArray [])
            d.vertex <- vs
            let fs = createEmpty<GPUFragmentState>
            fs.``module`` <- module_
            fs.entryPoint <- Some variant.fragmentEntry
            let target = createEmpty<GPUColorTargetState>
            target.format <- fmt
            fs.targets <- ResizeArray [ target ]
            d.fragment <- Some fs
            let prim = createEmpty<GPUPrimitiveState>
            prim.topology <- Some GPUPrimitiveTopology.TriangleList
            d.primitive <- Some prim
            device.createRenderPipeline d

        let mkPostPass (variant : PoststackShaders.Variant) (withIntermediates : bool) =
            let module_ = mkModule variant.name variant.code
            let pipelineCanvas = mkPostPipeline (variant.name + "-canvas") module_ variant format
            let pipeline16 =
                if withIntermediates then
                    Some (mkPostPipeline (variant.name + "-16f") module_ variant GPUTextureFormat.Rgba16Float)
                else None
            let pipeline8 =
                if withIntermediates then
                    Some (mkPostPipeline (variant.name + "-8") module_ variant GPUTextureFormat.Rgba8Unorm)
                else None
            let uniformBuffer, data, fields =
                match List.tryFind (fun (n, _, _, _, _) -> n = "Post") variant.uniforms with
                | Some (_, _, _, size, fields) ->
                    let buf =
                        makeBuffer device (variant.name + "-uniforms") (float size) uniformUsage
                    Some buf,
                    Some (Microsoft.FSharp.Collections.Array.zeroCreate<float32> (size / 4)),
                    fields
                | None -> None, None, []
            {
                variant = variant
                pipelineCanvas = pipelineCanvas
                pipeline16 = pipeline16
                pipeline8 = pipeline8
                uniformBuffer = uniformBuffer
                data = data
                fields = fields
            }

        let fusedPasses =
            PoststackShaders.fused
            |> Microsoft.FSharp.Collections.Array.map (fun v -> mkPostPass v false)
        let effectPasses =
            PoststackShaders.effects
            |> Microsoft.FSharp.Collections.Array.map (fun v -> mkPostPass v true)

        let makePostBG (pass : PostPass) (pipeline : GPURenderPipeline) (input : GPUTextureView) =
            let entries = ResizeArray<GPUBindGroupEntry>()
            match pass.uniformBuffer with
            | Some buf ->
                entries.Add(bindBuffer (uniformBinding "Post" pass.variant.uniforms) buf)
            | None -> ()
            entries.Add(bindTexture (textureBindingOf pass.variant.textures) input)
            entries.Add(bindSampler (samplerBindingOf pass.variant.samplers) postSampler)
            mkBindGroup (pipeline.getBindGroupLayout 0.) (pass.variant.name + "-bg") entries

        // -- timestamp queries ------------------------------------------------
        let querySet =
            if hasTimestamps then
                let d = createEmpty<GPUQuerySetDescriptor>
                d.label <- Some "poststack-timestamps"
                d.``type`` <- GPUQueryType.Timestamp
                d.count <- float timestampCount
                Some (device.createQuerySet d)
            else None

        let resolveBuf =
            if hasTimestamps then
                Some (makeBuffer device "poststack-resolve"
                        (float (timestampCount * 8))
                        (GPUBufferUsage.QueryResolve ||| GPUBufferUsage.CopySrc))
            else None

        let readbackBuf =
            if hasTimestamps then
                Some (makeBuffer device "poststack-readback"
                        (float (timestampCount * 8))
                        (GPUBufferUsage.MapRead ||| GPUBufferUsage.CopyDst))
            else None

        // -- overlays ---------------------------------------------------------
        let timingText = document.getElementById "timing-text"
        let timingBar = document.getElementById "timing-bar"
        let uboMap = document.getElementById "ubomap"

        let updateUboMap (variant : PoststackShaders.Variant) =
            let fields = fieldsOf "Post" variant.uniforms
            let size = bufferSizeOfOpt "Post" variant.uniforms
            let html =
                if fields.IsEmpty then
                    sprintf "<div class='title'>%s · no Post UBO</div>" variant.name
                else
                    let rows =
                        fields
                        |> List.map (fun (n, off) ->
                            sprintf "<div class='row'><span>%s</span><span>%d</span></div>" n off)
                        |> String.concat ""
                    sprintf "<div class='title'>%s · Post UBO · %d bytes</div>%s" variant.name size rows
            setInnerHtml (box uboMap) html

        let updateTiming (times : ResizeArray<float>) =
            let total = times |> Seq.sum
            let labels = ResizeArray<string>()
            labels.Add "trace"
            labels.Add "copy"
            for i in 1 .. times.Count - 2 do
                labels.Add(sprintf "post%d" i)
            let colors =
                [| "#63b4ed"; "#8a8f98"; "#f6e05e"; "#f6ad55"; "#ed8936";
                   "#9f7aea"; "#68d391"; "#f687b3"; "#4fd1c5"; "#e2e8f0"; "#c6f6d5" |]
            let bar =
                times
                |> Seq.mapi (fun i t ->
                    sprintf "<span style='display:inline-block;height:100%%;width:%.1f%%;background:%s'></span>"
                        (100.0 * t / max total 1e-6) colors.[i % colors.Length])
                |> String.concat ""
            setInnerHtml (box timingBar) bar
            let parts =
                times
                |> Seq.mapi (fun i t -> sprintf "%s %.2f" labels.[i] t)
                |> String.concat " · "
            setText (box timingText) (sprintf "GPU %.2f ms · %s" total parts)

        if not hasTimestamps then
            setText (box timingText) "GPU timing unavailable (timestamp-query)"
            setInnerHtml (box timingBar) ""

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

        // -- control panel ----------------------------------------------------
        let guiParams = createObj []
        guiParams?mode <- 0.0
        guiParams?chain <- 12.0
        guiParams?reorder <- false
        guiParams?magnify <- false
        guiParams?pixelSize <- 32.0
        guiParams?brush <- 1.0
        guiParams?brushLength <- 4.0
        guiParams?brushRough <- 0.5
        guiParams?bloomThreshold <- 0.3
        guiParams?bloomIntensity <- 0.8
        guiParams?saturation <- 1.1
        guiParams?contrast <- 1.05
        guiParams?exposure <- 0.0
        guiParams?aberration <- 0.4
        guiParams?fovWarp <- 0.12
        guiParams?bokehRadius <- 2.0
        guiParams?bokehHighlights <- 2.0
        guiParams?cellBands <- 10.0
        guiParams?cellEdge <- 0.15
        guiParams?cellOutline <- 0.45
        guiParams?scanline <- 0.1
        guiParams?vignette <- 0.3
        guiParams?grain <- 0.05
        guiParams?dither <- 0.5
        guiParams?bounces <- 2.0
        guiParams?lightAzimuth <- 35.0
        guiParams?lightElevation <- 42.0
        guiParams?sphereSpeed <- 1.0
        guiParams?scale <- 1.0
        guiParams?paused <- false
        guiParams?resetView <- (fun () -> resetCamera ())
        // Automation / console hook: mutate the same object the frame loop reads.
        window?__params <- guiParams

        let gui = makeGui LilGui "poststack"
        let modeOptions = createObj []
        modeOptions?fused <- 0.0
        modeOptions?``ping-pong 16f`` <- 1.0
        modeOptions?``ping-pong 8-bit`` <- 2.0
        addOptions gui guiParams "mode" modeOptions |> named "mode" |> ignore
        addSlider gui guiParams "chain" 0. (float effectPasses.Length) 1.
        |> named "chain length" |> ignore
        addControl gui guiParams "reorder" |> named "bloom before pixelate" |> ignore
        addControl gui guiParams "magnify" |> named "4× zoom (banding)" |> ignore
        addControl gui guiParams "paused" |> named "pause" |> ignore
        addControl gui guiParams "resetView" |> named "reset view" |> ignore

        let fx = addFolder gui "effects"
        addSlider fx guiParams "pixelSize" 1. 64. 1. |> named "pixelate cells" |> ignore
        addSlider fx guiParams "brush" 0. 1. 0.01 |> named "brush strokes" |> ignore
        addSlider fx guiParams "brushLength" 1. 8. 0.1 |> named "stroke length (cells)" |> ignore
        addSlider fx guiParams "brushRough" 0. 1. 0.01 |> named "stroke roughness" |> ignore
        addSlider fx guiParams "bloomThreshold" 0. 2. 0.01 |> named "bloom threshold" |> ignore
        addSlider fx guiParams "bloomIntensity" 0. 2. 0.01 |> named "bloom intensity" |> ignore
        addSlider fx guiParams "saturation" 0. 2. 0.01 |> named "saturation" |> ignore
        addSlider fx guiParams "contrast" 0.5 2. 0.01 |> named "contrast" |> ignore
        addSlider fx guiParams "exposure" -3. 3. 0.05 |> named "tone-map exposure" |> ignore
        addSlider fx guiParams "aberration" 0. 10. 0.05 |> named "chromatic aberration" |> ignore
        addSlider fx guiParams "fovWarp" -0.4 0.8 0.01 |> named "fov / lens warp" |> ignore
        addSlider fx guiParams "bokehRadius" 0. 16. 0.5 |> named "bokeh radius (px)" |> ignore
        addSlider fx guiParams "bokehHighlights" 0. 6. 0.1 |> named "bokeh highlights" |> ignore
        addSlider fx guiParams "cellBands" 2. 12. 1. |> named "cell shading bands" |> ignore
        addSlider fx guiParams "cellEdge" 0.02 0.5 0.01 |> named "cell outline threshold" |> ignore
        addSlider fx guiParams "cellOutline" 0. 1. 0.01 |> named "cell outline strength" |> ignore
        addSlider fx guiParams "scanline" 0. 1. 0.01 |> named "scanlines" |> ignore
        addSlider fx guiParams "vignette" 0. 1. 0.01 |> named "vignette" |> ignore
        addSlider fx guiParams "grain" 0. 1. 0.01 |> named "grain" |> ignore
        addSlider fx guiParams "dither" 0. 2. 0.01 |> named "dither" |> ignore

        let rt = addFolder gui "ray tracer"
        addSlider rt guiParams "bounces" 1. 4. 1. |> named "bounces" |> ignore
        addSlider rt guiParams "lightAzimuth" 0. 360. 1. |> named "light azimuth (°)" |> ignore
        addSlider rt guiParams "lightElevation" 5. 89. 1. |> named "light elevation (°)" |> ignore
        addSlider rt guiParams "sphereSpeed" 0. 2. 0.05 |> named "sphere speed" |> ignore
        addSlider rt guiParams "scale" 0.4 1. 0.05 |> named "render scale" |> ignore
        collapse rt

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

        // -- frame loop -------------------------------------------------------
        let mutable shaderTime = 0.0
        let mutable lastTime = 0.0
        let mutable frames = 0
        let mutable timingBusy = false
        let mutable manual = false
        let mutable lastUboIndex = -1
        let mutable lastMagnify = false

        let renderPass (view : GPUTextureView) (tw : GPURenderPassTimestampWrites option) =
            let d = createEmpty<GPURenderPassDescriptor>
            let ca = createEmpty<GPURenderPassColorAttachment>
            ca.view <- U2.Case2 view
            ca.clearValue <- Some (U2.Case1 [| 0.0; 0.0; 0.0; 1.0 |])
            ca.loadOp <- GPULoadOp.Clear
            ca.storeOp <- GPUStoreOp.Store
            d.colorAttachments <- ResizeArray [ ca ]
            d.timestampWrites <- tw
            d

        let computeTW (index : float) =
            match querySet with
            | Some qs ->
                let tw = createEmpty<GPUComputePassTimestampWrites>
                tw.querySet <- qs
                tw.beginningOfPassWriteIndex <- Some index
                tw.endOfPassWriteIndex <- Some (index + 1.0)
                Some tw
            | None -> None

        let renderTW (index : float) =
            match querySet with
            | Some qs ->
                let tw = createEmpty<GPURenderPassTimestampWrites>
                tw.querySet <- qs
                tw.beginningOfPassWriteIndex <- Some index
                tw.endOfPassWriteIndex <- Some (index + 1.0)
                Some tw
            | None -> None

        let rec frame (t : float) =
            let now = t * 0.001
            let dt = if lastTime = 0.0 then 0.0 else min 0.1 (now - lastTime)
            lastTime <- now

            let paused : bool = guiParams?paused
            if not paused then shaderTime <- shaderTime + dt

            if not paused && wallNow () - lastInteract > 2.0 then
                camYaw <- camYaw + dt * 0.16

            let bounces : float = guiParams?bounces
            let lightAzimuth : float = guiParams?lightAzimuth
            let lightElevation : float = guiParams?lightElevation
            let sphereSpeed : float = guiParams?sphereSpeed
            let scale : float = guiParams?scale

            let mode = max 0 (min 2 (int (float guiParams?mode)))
            let chain = max 0 (min effectPasses.Length (int (float guiParams?chain)))
            let reorder : bool = guiParams?reorder
            let magnify : bool = guiParams?magnify
            let order = if reorder then 1 else 0
            let fusedIndex = order * 13 + chain

            let pixelSize : float = guiParams?pixelSize
            let brush : float = guiParams?brush
            let brushLength : float = guiParams?brushLength
            let brushRough : float = guiParams?brushRough
            let bloomThreshold : float = guiParams?bloomThreshold
            let bloomIntensity : float = guiParams?bloomIntensity
            let saturation : float = guiParams?saturation
            let contrast : float = guiParams?contrast
            let exposure : float = guiParams?exposure
            let aberration : float = guiParams?aberration
            let fovWarp : float = guiParams?fovWarp
            let bokehRadius : float = guiParams?bokehRadius
            let bokehHighlights : float = guiParams?bokehHighlights
            let cellBands : float = guiParams?cellBands
            let cellEdge : float = guiParams?cellEdge
            let cellOutline : float = guiParams?cellOutline
            let scanline : float = guiParams?scanline
            let vignette : float = guiParams?vignette
            let grain : float = guiParams?grain
            let dither : float = guiParams?dither

            if magnify <> lastMagnify then
                lastMagnify <- magnify
                if magnify then
                    setTransform canvas "translate(-50%, -50%) scale(4)"
                    setImageRendering canvas "pixelated"
                else
                    setTransform canvas "translate(-50%, -50%)"
                    setImageRendering canvas "auto"

            if fusedIndex <> lastUboIndex then
                lastUboIndex <- fusedIndex
                updateUboMap fusedPasses.[fusedIndex].variant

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

            setField copyData copyFields "height" (float32 height)
            setField copyData copyFields "width" (float32 width)
            device.queue.writeBuffer(copyParamsBuf, 0., !!copyData)

            let writePost (pass : PostPass) =
                match pass.uniformBuffer, pass.data with
                | Some buf, Some data ->
                    let f = pass.fields
                    setFieldOpt data f "pixelSize" (float32 pixelSize)
                    setFieldOpt data f "brush" (float32 brush)
                    setFieldOpt data f "brushLength" (float32 brushLength)
                    setFieldOpt data f "brushRough" (float32 brushRough)
                    setFieldOpt data f "bloomThreshold" (float32 bloomThreshold)
                    setFieldOpt data f "bloomIntensity" (float32 bloomIntensity)
                    setFieldOpt data f "saturation" (float32 saturation)
                    setFieldOpt data f "contrast" (float32 contrast)
                    setFieldOpt data f "exposure" (float32 exposure)
                    setFieldOpt data f "aberration" (float32 aberration)
                    setFieldOpt data f "fovWarp" (float32 fovWarp)
                    setFieldOpt data f "bokehRadius" (float32 bokehRadius)
                    setFieldOpt data f "bokehHighlights" (float32 bokehHighlights)
                    setFieldOpt data f "cellBands" (float32 cellBands)
                    setFieldOpt data f "cellEdge" (float32 cellEdge)
                    setFieldOpt data f "cellOutline" (float32 cellOutline)
                    setFieldOpt data f "scanline" (float32 scanline)
                    setFieldOpt data f "vignette" (float32 vignette)
                    setFieldOpt data f "grain" (float32 grain)
                    setFieldOpt data f "dither" (float32 dither)
                    setFieldOpt data f "time" (float32 shaderTime)
                    setVec2Opt data f "resolution" (float32 maxWidth) (float32 maxHeight)
                    setVec2Opt data f "texelSize" (1.0f / float32 maxWidth) (1.0f / float32 maxHeight)
                    device.queue.writeBuffer(buf, 0., !!data)
                | _ -> ()

            let enc = device.createCommandEncoder()
            let canvasView = ctx.getCurrentTexture().createView()

            // 1. trace linear HDR
            let cpDesc = createEmpty<GPUComputePassDescriptor>
            cpDesc.timestampWrites <- computeTW 0.0
            let cp = enc.beginComputePass cpDesc
            cp.setPipeline tracePipeline
            cp.setBindGroup(0., Some traceBG)
            cp.dispatchWorkgroups(float ((width + 7) / 8), float ((height + 7) / 8), 1.)
            cp.``end``()

            // 2. copy the storage buffer into the HDR texture
            let copyPass = enc.beginRenderPass (renderPass hdrView (renderTW 2.0))
            copyPass.setPipeline copyPipeline
            copyPass.setBindGroup(0., Some copyBG)
            copyPass.draw 3.
            copyPass.``end``()

            // 3. post chain
            let mutable postPassCount = 0
            let mutable queryIndex = 4.0

            if mode = 0 || chain = 0 then
                let pass = fusedPasses.[(if mode = 0 then fusedIndex else order * 10)]
                writePost pass
                let bg = makePostBG pass pass.pipelineCanvas hdrView
                window?__lastPipeline <- pass.pipelineCanvas
                window?__lastBindGroup <- bg
                let rp = enc.beginRenderPass (renderPass canvasView (renderTW queryIndex))
                rp.setPipeline pass.pipelineCanvas
                rp.setBindGroup(0., Some bg)
                rp.draw 3.
                rp.``end``()
                postPassCount <- 1
            else
                let effectOrder =
                    if reorder then [| 1; 0; 2; 3; 4; 5; 6; 7; 8; 9; 10; 11 |]
                    else [| 0 .. effectPasses.Length - 1 |]
                let mutable src = hdrView
                for i in 0 .. chain - 1 do
                    let pass = effectPasses.[effectOrder.[i]]
                    writePost pass
                    let isLast = i = chain - 1
                    let target, pipeline =
                        if isLast then
                            canvasView, pass.pipelineCanvas
                        else
                            let view =
                                if mode = 1 then
                                    if i % 2 = 0 then a16View else b16View
                                else
                                    if i % 2 = 0 then a8View else b8View
                            let pipeline =
                                if mode = 1 then pass.pipeline16.Value
                                else pass.pipeline8.Value
                            view, pipeline
                    let bg = makePostBG pass pipeline src
                    window?__lastPipeline <- pipeline
                    window?__lastBindGroup <- bg
                    let rp = enc.beginRenderPass (renderPass target (renderTW queryIndex))
                    rp.setPipeline pipeline
                    rp.setBindGroup(0., Some bg)
                    rp.draw 3.
                    rp.``end``()
                    if not isLast then src <- target
                    queryIndex <- queryIndex + 2.0
                postPassCount <- chain

            // 4. GPU timings
            let passCount = 2 + postPassCount
            if hasTimestamps && not timingBusy then
                timingBusy <- true
                let qs = querySet.Value
                let res = resolveBuf.Value
                let rb = readbackBuf.Value
                let bytes = 16.0 * float passCount
                enc.resolveQuerySet(qs, 0., float (2 * passCount), res, 0.)
                enc.copyBufferToBuffer(res, 0., rb, 0., bytes)
                device.queue.submit (ResizeArray [ enc.finish() ])
                promiseThen (rb.mapAsync(GPUMapMode.Read)) (fun () ->
                    try
                        let range = rb.getMappedRange()
                        let times = ResizeArray<float>()
                        for i in 0 .. passCount - 1 do
                            let t0 = readTimestamp range (2 * i)
                            let t1 = readTimestamp range (2 * i + 1)
                            times.Add((t1 - t0) * 1e-6)
                        updateTiming times
                    finally
                        rb.unmap()
                        timingBusy <- false)
            else
                device.queue.submit (ResizeArray [ enc.finish() ])

            frames <- frames + 1
            window?__frames <- float frames
            if not manual then schedule ()

        and schedule () =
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

        updateUboMap fusedPasses.[12].variant
        schedule ()
}

init () |> ignore
