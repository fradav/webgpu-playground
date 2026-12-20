module StarryDemo

// Starry night on top of Fable.Browser.WebGPU.
// Shaders are ordinary F# using Wgsl.Dsl. Wgsl.Backend.Assemble.assemble
// assembles WGSL in the browser. tools/ShaderGen still regenerates the
// committed modules in samples/generated for uniform layout metadata.
//
// Physics, after the Nottale correspondence on the fractal star distribution:
//
//  * stars follow a fractal number density n(r) ∝ r^(D-3) between a lower
//    transition scale r₀ and an upper one r₁ (Kolmogorov ↔ integral scale in
//    the turbulence analogy; r₁/r₀ plays the role of the Reynolds number);
//  * above r₁ the distribution becomes homogeneous (standard cosmology);
//  * a log-periodic "harmonic" modulation (1 + a·cos(2π ln(r/r₀)/ln λ))
//    encodes the scale-relativistic, non-scale-invariant distribution;
//  * the sky brightness is the Olbers integral ∫ n(r) dr: it converges for
//    D < 2, is logarithmic at D = 2, and diverges for D > 2 — unless the Big
//    Bang horizon (or the homogeneous tail) bounds it;
//  * turbulence is a K41 swirl field (δv ∝ ℓ^(1/3), three ABC-flow octaves
//    with amplitude ∝ k^(-1/3)), which bends the stars into Van Gogh arcs.
//
// The compute pass samples the fractal branch (resolved stars); the
// homogeneous tail is unresolved light and feeds the background glow, which
// is scaled by the full Olbers integral.

open System
open System.Threading.Tasks
open Fable.Core
open Fable.Core.JS
open Fable.Core.JsInterop
open Browser
open Browser.Types
// Browser.Types defines JS-global values (Array, Math, JSON...) that shadow
// F#'s Array module, so re-open the F# namespace last.
open Microsoft.FSharp.Collections
open ShaderMetadata

// ---------------------------------------------------------------------------
// Scene constants (must match tools/ShaderGen/Starry.fs)
// ---------------------------------------------------------------------------

/// Storage capacity for the star buffer. The GUI samples up to this many.
let maxStarCount = 524288
/// Light-GPU default; the slider can raise it to the buffer capacity.
let defaultStarCount = 196608
/// Star record: dir3 radius color3 lum = 8 floats = 32 bytes.
let starStride = 8

// Default model parameters (also the reference point of the flux meter).
let defaultD = 2.0
let defaultRMin = 0.05
let defaultRMax = 25.0
let defaultHorizon = 200.0
let defaultHarmonic = 0.35
let defaultHomogeneous = true
/// Log-period of the harmonic modulation: λ = 4.
let logLambda = log 4.0
/// Rendering gain: maps the (arbitrary) flux unit to display values.
/// The physics is in the ratios; this constant only sets the exposure.
let displayGain = 4.0e4

// ---------------------------------------------------------------------------
// lil-gui binding. No Fable binding exists upstream, so this is the minimal
// surface we need: construct, add slider/toggle, name, folder.
// ---------------------------------------------------------------------------

[<Import("default", "lil-gui")>]
let private LilGui : obj = jsNative

[<Emit("new $0({ title: $1 })")>]
let private makeGui (cls: obj) (title: string) : obj = jsNative

[<Emit("$0.add($1, $2)")>]
let private addToggle (gui: obj) (target: obj) (prop: string) : obj = jsNative

[<Emit("$0.add($1, $2, $3, $4, $5)")>]
let private addSlider (gui: obj) (target: obj) (prop: string) (mn: float) (mx: float) (step: float) : obj = jsNative

[<Emit("$0.addFolder($1)")>]
let private addFolder (gui: obj) (name: string) : obj = jsNative

// label first so it composes with piping: ctrl |> named "distance"
[<Emit("$1.name($0)")>]
let private named (label: string) (ctrl: obj) : obj = jsNative

[<Emit("$0.close()")>]
let private collapse (folder: obj) : unit = jsNative

[<Emit("$0.updateDisplay()")>]
let private updateDisplay (ctrl: obj) : unit = jsNative

// Browser bindings here are minimal: no window.performance, no Element.style.
[<Emit("performance.now()")>]
let private nowMs () : float = jsNative

[<Emit("document.hidden")>]
let private documentHidden () : bool = jsNative

// requestAnimationFrame is suspended in hidden tabs (and in automation);
// fall back to a timer so the demo still renders one frame at a time.
[<Emit("window.setTimeout($0, 16)")>]
let private scheduleTimeout (f: unit -> unit) : int = jsNative

[<Emit("$0.style.cursor = $1")>]
let private setCursor (el: obj) (c: string) : unit = jsNative

[<Emit("$0.style.width = $1")>]
let private setStyleWidth (el: obj) (v: string) : unit = jsNative

[<Emit("$0.style.background = $1")>]
let private setStyleBackground (el: obj) (v: string) : unit = jsNative

/// Build the lil-gui panel wired to a plain parameter object. Kept outside the
/// init task so a panel failure can never abort rendering. Returns the camera
/// controllers so mouse/keyboard navigation can refresh their displayed values.
let private buildPanel (p: obj) : obj[] =
    try
        let gui = makeGui LilGui "starry night"
        addSlider gui p "dimension" 0.6 3.0 0.01 |> named "fractal dimension D" |> ignore
        addSlider gui p "stars" 16384. (float maxStarCount) 16384. |> named "stars" |> ignore
        addSlider gui p "rMin" 0.02 1.0 0.005 |> named "lower scale r₀" |> ignore
        addSlider gui p "rMax" 1.0 60.0 0.5 |> named "upper scale r₁" |> ignore
        addSlider gui p "horizon" 5.0 400.0 1.0 |> named "Big Bang horizon" |> ignore
        addToggle gui p "homogeneous" |> named "homogeneous beyond r₁" |> ignore
        addSlider gui p "harmonic" 0.0 0.8 0.01 |> named "harmonic modulation" |> ignore
        addSlider gui p "strength" 0.0 1.2 0.01 |> named "turbulence (K41)" |> ignore
        addSlider gui p "exposure" 0.2 8.0 0.01 |> ignore
        addSlider gui p "halo" 0.0 3.0 0.01 |> named "halo strength" |> ignore
        addSlider gui p "orbit" 0.0 1.0 0.01 |> named "auto orbit" |> ignore
        addSlider gui p "spin" 0.0 2.0 0.01 |> named "sky rotation (°/s)" |> ignore
        addToggle gui p "paused" |> named "pause" |> ignore
        let cam = addFolder gui "camera"
        let cFov = addSlider cam p "fov" 25.0 100.0 1.0
        collapse cam
        [| cFov |]
    with ex ->
        console.warn ("control panel unavailable: " + string ex)
        [||]

// ---------------------------------------------------------------------------
// Generated-shader helpers (same conventions as LSystemDemo)
// ---------------------------------------------------------------------------

let private setField (data : float32[]) (fields : (string * int) list) (name : string) (value : float32) =
    match List.tryFind (fun (n, _) -> n = name) fields with
    | Some (_, offset) -> data.[offset / 4] <- value
    | None -> failwithf "uniform field %s not found" name

// ---------------------------------------------------------------------------
// CPU side of the model: the Olbers integral
// ---------------------------------------------------------------------------

/// Fractal + homogeneous-tail model.
///   flux  = ∫ n(r) dr over the resolved range + the unresolved tail
///   nF    = ∫ n(r) r² dr over the resolved range (sample normalisation)
///   nT    = number in the homogeneous tail (unresolved)
type SkyModel =
    { Flux : float
      NF : float
      NT : float }

let skyModel (d: float) (rMin: float) (rMax: float) (horizon: float)
             (harmonic: float) (homogeneous: bool) =
    let steps = 256
    let integrate (f: float -> float) (a: float) (b: float) =
        if b <= a then 0.0
        else
            let h = (b - a) / float steps
            let mutable s = 0.0
            for i in 0 .. steps - 1 do
                let x = a + (float i + 0.5) * h
                s <- s + f x
            s * h
    let hi = min rMax horizon
    let m (r: float) = 1.0 + harmonic * cos (2.0 * Math.PI * log (r / rMin) / logLambda)
    let n (r: float) = (r / rMin) ** (d - 3.0)
    let fluxF = integrate (fun r -> n r * m r) rMin hi
    let nF = integrate (fun r -> n r * m r * r * r) rMin hi
    let hasTail = homogeneous && horizon > rMax
    let nTail = if hasTail then n rMax else 0.0
    let fluxT = nTail * max 0.0 (horizon - rMax)
    let nT = nTail * (max 0.0 (horizon ** 3.0 - rMax ** 3.0)) / 3.0
    { Flux = fluxF + fluxT; NF = nF; NT = nT }

/// Reference flux (default parameters): the meter reads 1.00 there.
let refModel = skyModel defaultD defaultRMin defaultRMax defaultHorizon defaultHarmonic defaultHomogeneous

// ---------------------------------------------------------------------------
// Small 3D math helpers (same conventions as WaterDemo / OceanCube)
// ---------------------------------------------------------------------------

let dot3 (a: float[]) (b: float[]) =
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

let cross3 (a: float[]) (b: float[]) =
    [| a[1] * b[2] - a[2] * b[1]
       a[2] * b[0] - a[0] * b[2]
       a[0] * b[1] - a[1] * b[0] |]

let norm3 (a: float[]) =
    let l = sqrt (dot3 a a)
    [| a[0] / l; a[1] / l; a[2] / l |]

let perspective (fovDeg: float) (aspect: float) (nearZ: float) (farZ: float) =
    let f = 1.0 / tan (fovDeg * 0.5 * Math.PI / 180.0)
    [| f / aspect; 0.; 0.; 0.
       0.; f; 0.; 0.
       0.; 0.; (farZ + nearZ) / (nearZ - farZ); -1.
       0.; 0.; 2.0 * farZ * nearZ / (nearZ - farZ); 0. |]

let lookAt (eye: float[]) (target: float[]) (up: float[]) =
    let z = norm3 [| eye[0] - target[0]; eye[1] - target[1]; eye[2] - target[2] |]
    let x = norm3 (cross3 up z)
    let y = cross3 z x
    [| x[0]; y[0]; z[0]; 0.
       x[1]; y[1]; z[1]; 0.
       x[2]; y[2]; z[2]; 0.
       -(dot3 x eye); -(dot3 y eye); -(dot3 z eye); 1. |]

/// Transpose of a row-major 4x4. The camera sits at the origin, so the view
/// matrix is a pure rotation and its transpose is its inverse.
let transpose4 (m: float[]) =
    [| m[0]; m[4]; m[8];  m[12]
       m[1]; m[5]; m[9];  m[13]
       m[2]; m[6]; m[10]; m[14]
       m[3]; m[7]; m[11]; m[15] |]

// ---------------------------------------------------------------------------
// GL-side helpers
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

let bindTexture (binding: float) (view: GPUTextureView) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case3 view
    e

let bindSampler (binding: float) (sampler: GPUSampler) =
    let e = createEmpty<GPUBindGroupEntry>
    e.binding <- binding
    e.resource <- U6.Case1 sampler
    e

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

let init () = task {
    let canvas: HTMLCanvasElement = unbox (document.getElementById "gpu")
    let ctx: GPUCanvasContext = canvas.getContextWebGPU

    let! (adapterOpt: GPUAdapter option) = awaitAny (gpu.requestAdapter())
    match adapterOpt with
    | None ->
        printfn "WebGPU: no adapter available"
        return ()
    | Some adapter ->
        let! (device: GPUDevice) = awaitAny (adapter.requestDevice())
        device.onuncapturederror <-
            Some(fun (ev: GPUUncapturedErrorEvent) ->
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

        // Assemble the Fable DSL modules and keep their reflection metadata.
        let mkModule (label : string) (code : string) =
            let d = createEmpty<GPUShaderModuleDescriptor>
            d.label <- Some label
            d.code <- code
            device.createShaderModule d

        let assemble (build : unit -> Wgsl.CModule) =
            Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (build ())
        let buildShader = assemble StarryBuild.buildStarryBuild
        let backgroundShader = assemble StarryBackground.buildStarryBackground
        let starShader = assemble StarryStars.buildStarryStars
        let presentShader = assemble StarryPresent.buildStarryPresent
        let buildModule = mkModule "starry-build" buildShader.code
        let backgroundModule = mkModule "starry-background" backgroundShader.code
        let starModule = mkModule "starry-stars" starShader.code
        let presentModule = mkModule "starry-present" presentShader.code

        // -- buffers ----------------------------------------------------------
        let starBytes = float (maxStarCount * starStride * 4)
        let starsBuf =
            makeBuffer device "starry-stars" starBytes
                (GPUBufferUsage.Storage ||| GPUBufferUsage.CopyDst)

        let uniformUsage = GPUBufferUsage.Uniform ||| GPUBufferUsage.CopyDst
        let makeUniformBuffer label shader =
            let size = uniformSize "Uniforms" shader
            let data = Microsoft.FSharp.Collections.Array.zeroCreate<float32> (size / 4)
            let buffer = makeBuffer device label (float size) uniformUsage
            data, buffer

        let genData, genBuf = makeUniformBuffer "starry-generate" buildShader
        let starData, starParamsBuf = makeUniformBuffer "starry-star-params" starShader
        let bgData, bgParamsBuf = makeUniformBuffer "starry-bg-params" backgroundShader
        let presentData, presentParamsBuf = makeUniformBuffer "starry-present-params" presentShader

        let genFields = fieldsOf "Uniforms" buildShader
        let starFields = fieldsOf "Uniforms" starShader
        let bgFields = fieldsOf "Uniforms" backgroundShader
        let presentFields = fieldsOf "Uniforms" presentShader

        // -- pipelines --------------------------------------------------------
        let mkCompute (label : string) (mod' : GPUShaderModule) (entry : string) =
            let d = createEmpty<GPUComputePipelineDescriptor>
            d.label <- Some label
            d.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let cs = createEmpty<GPUProgrammableStage>
            cs.``module`` <- mod'
            cs.entryPoint <- Some entry
            d.compute <- cs
            device.createComputePipeline d

        let generatePipeline = mkCompute "starry-generate" buildModule (computeEntry buildShader)

        let blendState (additive: bool) =
            let bs = createEmpty<GPUBlendState>
            let c = createEmpty<GPUBlendComponent>
            if additive then
                c.srcFactor <- Some GPUBlendFactor.One
                c.dstFactor <- Some GPUBlendFactor.One
            else
                c.srcFactor <- Some GPUBlendFactor.SrcAlpha
                c.dstFactor <- Some GPUBlendFactor.OneMinusSrcAlpha
            let a = createEmpty<GPUBlendComponent>
            a.srcFactor <- Some GPUBlendFactor.One
            a.dstFactor <- Some GPUBlendFactor.OneMinusSrcAlpha
            bs.color <- c
            bs.alpha <- a
            bs

        let mkRender (label : string) (mod' : GPUShaderModule) (vsEntry : string) (fsEntry : string)
                     (quad: bool) (topology: GPUPrimitiveTopology) (additive: bool)
                     (targetFormat: GPUTextureFormat) =
            let pd = createEmpty<GPURenderPipelineDescriptor>
            pd.label <- Some label
            pd.layout <- U2.Case2 GPUAutoLayoutMode.Auto

            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- mod'
            vs.entryPoint <- Some vsEntry
            if quad then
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
            fs.``module`` <- mod'
            fs.entryPoint <- Some fsEntry
            let target = createEmpty<GPUColorTargetState>
            target.format <- targetFormat
            target.blend <- Some (blendState additive)
            fs.targets <- ResizeArray [ target ]
            pd.fragment <- Some fs

            let prim = createEmpty<GPUPrimitiveState>
            prim.topology <- Some topology
            pd.primitive <- Some prim
            device.createRenderPipeline pd

        let hdrFormat = GPUTextureFormat.Rgba16Float
        let backgroundPipeline =
            mkRender "starry-background" backgroundModule
                (vertexEntry backgroundShader) (fragmentEntry backgroundShader)
                false GPUPrimitiveTopology.TriangleList false hdrFormat

        let starPipeline =
            mkRender "starry-stars" starModule
                (vertexEntry starShader) (fragmentEntry starShader)
                true GPUPrimitiveTopology.TriangleStrip true hdrFormat

        let presentPipeline =
            mkRender "starry-present" presentModule
                (vertexEntry presentShader) (fragmentEntry presentShader)
                false GPUPrimitiveTopology.TriangleList false format

        // -- one quad per star (triangle strip) -------------------------------
        let quad = [| -1.0f; -1.0f; 1.0f; -1.0f; -1.0f; 1.0f; 1.0f; 1.0f |]
        let quadBuf = makeBuffer device "starry-quad" 32. (GPUBufferUsage.Vertex ||| GPUBufferUsage.CopyDst)
        device.queue.writeBuffer(quadBuf, 0., !!quad)

        // -- bind groups ------------------------------------------------------
        let mkBindGroup (layout : GPUBindGroupLayout) (label : string) (entries : (float * GPUBuffer) list) =
            let d = createEmpty<GPUBindGroupDescriptor>
            d.label <- Some label
            d.layout <- layout
            d.entries <- ResizeArray [ for (b, buf) in entries -> bindBuffer b buf ]
            device.createBindGroup d

        let generateBG =
            mkBindGroup (generatePipeline.getBindGroupLayout (uniformGroup "Uniforms" buildShader)) "starry-generate-bg" [
                uniformBinding "Uniforms" buildShader, genBuf
                storageBinding "stars" buildShader, starsBuf
            ]

        let backgroundBG =
            mkBindGroup (backgroundPipeline.getBindGroupLayout (uniformGroup "Uniforms" backgroundShader)) "starry-background-bg" [
                uniformBinding "Uniforms" backgroundShader, bgParamsBuf
            ]

        let starBG =
            mkBindGroup (starPipeline.getBindGroupLayout (uniformGroup "Uniforms" starShader)) "starry-stars-bg" [
                uniformBinding "Uniforms" starShader, starParamsBuf
                storageBinding "stars" starShader, starsBuf
            ]

        // -- HDR target + present bind group --------------------------------
        let presentSampler =
            let d = createEmpty<GPUSamplerDescriptor>
            d.label <- Some "starry-present-sampler"
            d.addressModeU <- Some GPUAddressMode.ClampToEdge
            d.addressModeV <- Some GPUAddressMode.ClampToEdge
            d.magFilter <- Some GPUFilterMode.Nearest
            d.minFilter <- Some GPUFilterMode.Nearest
            device.createSampler d

        let mutable hdrTexture : GPUTexture option = None
        let mutable hdrView : GPUTextureView option = None
        let mutable presentBG : GPUBindGroup option = None

        let rebuildTargets () =
            hdrTexture |> Option.iter (fun t -> t.destroy())
            let d = createEmpty<GPUTextureDescriptor>
            d.label <- Some "starry-hdr"
            d.size <- U2.Case1 [| float canvas.width; float canvas.height; 1. |]
            d.format <- hdrFormat
            d.usage <- GPUTextureUsage.RenderAttachment ||| GPUTextureUsage.TextureBinding
            let texture = device.createTexture d
            let view = texture.createView()
            hdrTexture <- Some texture
            hdrView <- Some view

            let bg = createEmpty<GPUBindGroupDescriptor>
            bg.label <- Some "starry-present-bg"
            bg.layout <- presentPipeline.getBindGroupLayout (uniformGroup "Uniforms" presentShader)
            bg.entries <- ResizeArray [
                bindBuffer (uniformBinding "Uniforms" presentShader) presentParamsBuf
                // The ported backend assigns the uniform buffer, texture and
                // sampler bindings in that order: 0, 1, 2.
                bindTexture 1. view
                bindSampler 2. presentSampler
            ]
            presentBG <- Some (device.createBindGroup bg)

        rebuildTargets ()
        window.addEventListener("resize", fun (_: Event) ->
            resize ()
            rebuildTargets ()) |> ignore

        // -- control panel ----------------------------------------------------
        let guiParams = createObj []
        guiParams?paused <- false
        guiParams?dimension <- defaultD
        guiParams?stars <- float defaultStarCount
        guiParams?rMin <- defaultRMin
        guiParams?rMax <- defaultRMax
        guiParams?horizon <- defaultHorizon
        guiParams?homogeneous <- defaultHomogeneous
        guiParams?harmonic <- defaultHarmonic
        guiParams?strength <- 0.0
        guiParams?spin <- 0.25
        guiParams?exposure <- 1.0
        guiParams?halo <- 1.0
        guiParams?orbit <- 0.25
        guiParams?fov <- 68.0
        let camCtrls = buildPanel guiParams
        let syncPanel () = for c in camCtrls do updateDisplay c

        // -- interactive camera -----------------------------------------------
        let mutable yaw = 0.4
        let mutable pitch = 0.12
        let mutable dragging = false
        let mutable lastX = 0.0
        let mutable lastY = 0.0
        let mutable lastInteract = 0.0
        let nowS () = nowMs () * 0.001
        let bumpFov (f: float) =
            let v : float = guiParams?fov
            guiParams?fov <- max 25.0 (min 100.0 (v * f))
        let bumpPitch (d: float) =
            pitch <- max -1.45 (min 1.45 (pitch + d))

        canvas.addEventListener("pointerdown", fun (e: Event) ->
            let pe = e :?> PointerEvent
            dragging <- true
            lastX <- pe.clientX
            lastY <- pe.clientY
            lastInteract <- nowS ()
            setCursor canvas "grabbing") |> ignore

        window.addEventListener("pointermove", fun (e: Event) ->
            let pe = e :?> PointerEvent
            if dragging then
                let dx = pe.clientX - lastX
                let dy = pe.clientY - lastY
                lastX <- pe.clientX
                lastY <- pe.clientY
                lastInteract <- nowS ()
                yaw <- yaw - dx * 0.005
                bumpPitch (-dy * 0.004)) |> ignore

        window.addEventListener("pointerup", fun (_: Event) ->
            dragging <- false
            setCursor canvas "grab") |> ignore

        window.addEventListener("pointercancel", fun (_: Event) ->
            dragging <- false
            setCursor canvas "grab") |> ignore

        canvas.addEventListener("wheel", fun (e: Event) ->
            let we = e :?> WheelEvent
            bumpFov (exp (we.deltaY * 0.0012))
            lastInteract <- nowS ()
            syncPanel ()) |> ignore

        canvas.addEventListener("contextmenu", fun (e: Event) -> e.preventDefault()) |> ignore

        window.addEventListener("keydown", fun (e: Event) ->
            let ke = e :?> KeyboardEvent
            let t = ke.target :?> HTMLElement
            let onInput = not (isNull t) && t.tagName = "INPUT"
            if not onInput then
                let step = if ke.shiftKey then 4.0 else 1.0
                let mutable handled = true
                match ke.key with
                | "ArrowLeft" -> yaw <- yaw + 0.06 * step
                | "ArrowRight" -> yaw <- yaw - 0.06 * step
                | "ArrowUp" -> bumpPitch (0.05 * step)
                | "ArrowDown" -> bumpPitch (-0.05 * step)
                | "+" | "=" -> bumpFov 0.92
                | "-" | "_" -> bumpFov 1.08
                | " " ->
                    let p : bool = guiParams?paused
                    guiParams?paused <- not p
                | "r" | "R" ->
                    yaw <- 0.4
                    pitch <- 0.12
                    guiParams?fov <- 68.0
                | _ -> handled <- false
                if handled then
                    ke.preventDefault ()
                    lastInteract <- nowS ()
                    syncPanel ()) |> ignore

        // -- frame loop -------------------------------------------------------
        let put (arr: float32[]) (i: int) (src: float[]) =
            for k in 0 .. src.Length - 1 do arr[i + k] <- float32 src[k]

        let mutable last = 0.
        let mutable frames = 0
        let mutable simTime = 0.0
        let mutable manual = false

        // Generation parameters changed → resample + re-integrate.
        let mutable genKey : (int * float * float * float * float * float * bool) =
            (-1, 0., 0., 0., 0., 0., false)
        let mutable needGenerate = true
        let mutable starWeight = 1.0
        let mutable fluxNorm = 1.0
        let mutable hudSig = ""

        let hudEl = document.getElementById "hud-text"
        let meterEl = document.getElementById "meter-fill"

        let mutable frame : float -> unit = fun _ -> ()
        let mutable schedule : unit -> unit = fun () -> ()
        frame <- fun (tms: float) ->
            let wall = tms * 0.001
            let rawDt =
                if last = 0. then 0.016
                else max 0.0001 (min 0.033 (wall - last))
            last <- wall
            let paused : bool = guiParams?paused
            let dt = if paused then 0.0 else rawDt
            simTime <- simTime + dt

            let d : float = guiParams?dimension
            let starCount =
                max 4096 (min maxStarCount ((int (float guiParams?stars)) / 64 * 64))
            let rMin : float = guiParams?rMin
            let rMax : float = guiParams?rMax
            let horizon : float = guiParams?horizon
            let harmonic : float = guiParams?harmonic
            let homogeneous : bool = guiParams?homogeneous
            let strength : float = guiParams?strength
            let exposure : float = guiParams?exposure
            let halo : float = guiParams?halo
            let orbit : float = guiParams?orbit
            let spin : float = guiParams?spin
            // Sidereal rotation, wrapped on the host: `spin` is in °/s of
            // simulated time, and the modulo keeps a float32 uniform precise
            // no matter how long the session runs.
            let spinAngle = (simTime * spin * Math.PI / 180.0) % (2.0 * Math.PI)

            // Resample the sky when a distribution parameter changes.
            let key = (starCount, d, rMin, rMax, horizon, harmonic, homogeneous)
            if key <> genKey then
                genKey <- key
                let model = skyModel d rMin rMax horizon harmonic homogeneous
                fluxNorm <- model.Flux / refModel.Flux
                // The compute pass draws the resolved fractal branch only;
                // its sampled luminosity is normalised to the model's NF.
                starWeight <- if starCount > 0 then model.NF / float starCount else 0.0

                setField genData genFields "count" (float32 starCount)
                setField genData genFields "dimension" (float32 d)
                setField genData genFields "rMin" (float32 rMin)
                setField genData genFields "rMax" (float32 (min rMax horizon))
                setField genData genFields "harmonic" (float32 harmonic)
                setField genData genFields "logLambda" (float32 logLambda)
                device.queue.writeBuffer(genBuf, 0., !!genData)
                needGenerate <- true

                // HUD: the Olbers integral and the regime it is in.
                let state =
                    if homogeneous && horizon > rMax then "horizon-limited"
                    elif d < 1.98 then "converges (dark sky)"
                    elif d <= 2.02 then "critical (log)"
                    else "diverges (Olbers)"
                let re = rMax / rMin
                let sig' =
                    sprintf "%d|%.2f|%.0f|%.2f|%s" starCount d re fluxNorm state
                if sig' <> hudSig then
                    hudSig <- sig'
                    hudEl.textContent <-
                        sprintf "%dk stars · D %.2f · scales ×%.0f · sky %.2f · %s · time-lapse 1 s ≈ 10⁶ yr"
                            (starCount / 1000) d re fluxNorm state
                    let l = log10 (max fluxNorm 1e-6)
                    let w = max 0.0 (min 1.0 ((l + 2.0) / 5.0))
                    setStyleWidth meterEl (sprintf "%.1f%%" (w * 100.0))
                    let col =
                        if l < 0.0 then "linear-gradient(90deg,#2b6cb0,#63b4ed)"
                        elif l < 1.0 then "linear-gradient(90deg,#63b4ed,#f6e05e)"
                        else "linear-gradient(90deg,#f6e05e,#ffffff)"
                    setStyleBackground meterEl col

            // Orbit camera: slow yaw drift 2 s after the last interaction.
            if orbit > 0.0 && wall - lastInteract > 2.0 then
                yaw <- yaw + dt * 0.03 * orbit
            let cp = cos pitch
            let forward = [| sin yaw * cp; sin pitch; cos yaw * cp |]
            let view = lookAt [| 0.; 0.; 0. |] forward [| 0.; 1.; 0. |]
            let fov : float = guiParams?fov
            let aspect = float canvas.width / float canvas.height
            let proj = perspective fov aspect 0.01 20000.

            // star uniforms. The generated WGSL multiplies row vectors
            // (`vec4 * mat`), so upload the transposes of the column-major
            // matrices built above (same convention as FlowerDemo).
            put starData (fieldOffset "Uniforms" starShader "view" / 4) (transpose4 view)
            put starData (fieldOffset "Uniforms" starShader "proj" / 4) (transpose4 proj)
            setField starData starFields "time" (float32 simTime)
            setField starData starFields "strength" (float32 strength)
            setField starData starFields "weight" (float32 (starWeight * displayGain))
            setField starData starFields "haloGain" (float32 halo)
            setField starData starFields "spinAngle" (float32 spinAngle)
            starData.[fieldOffset "Uniforms" starShader "pixelNdc" / 4] <- float32 (2.0 / float canvas.width)
            starData.[fieldOffset "Uniforms" starShader "pixelNdc" / 4 + 1] <- float32 (2.0 / float canvas.height)
            device.queue.writeBuffer(starParamsBuf, 0., !!starData)

            // background uniforms. The shader computes `vdir * invView`, i.e.
            // invView-transposed for a column vector; since the camera is at
            // the origin the view matrix is a rotation, so its inverse is its
            // transpose and uploading `view` unchanged is exactly right.
            put bgData (fieldOffset "Uniforms" backgroundShader "invView" / 4) view
            setField bgData bgFields "tanHalfFov" (float32 (tan (fov * 0.5 * Math.PI / 180.0)))
            setField bgData bgFields "aspect" (float32 aspect)
            setField bgData bgFields "time" (float32 simTime)
            setField bgData bgFields "strength" (float32 strength)
            setField bgData bgFields "flux" (float32 fluxNorm)
            setField bgData bgFields "spinAngle" (float32 spinAngle)
            device.queue.writeBuffer(bgParamsBuf, 0., !!bgData)

            setField presentData presentFields "exposure" (float32 exposure)
            device.queue.writeBuffer(presentParamsBuf, 0., !!presentData)

            let enc = device.createCommandEncoder()

            if needGenerate then
                needGenerate <- false
                let cp = enc.beginComputePass()
                cp.setPipeline generatePipeline
                cp.setBindGroup(0., Some generateBG)
                cp.dispatchWorkgroups(float (starCount / 64))
                cp.``end``()

            // Render linear HDR radiance, then tone-map it into the canvas.
            do
                let hdrView, presentBG =
                    match hdrView, presentBG with
                    | Some view, Some bg -> view, bg
                    | _ -> failwith "HDR target is not initialized"

                let hdrPass =
                    enc.beginRenderPass (
                        let d = createEmpty<GPURenderPassDescriptor>
                        let ca = createEmpty<GPURenderPassColorAttachment>
                        ca.view <- U2.Case2 hdrView
                        ca.clearValue <- Some (U2.Case1 [| 0.0; 0.0; 0.0; 1.0 |])
                        ca.loadOp <- GPULoadOp.Clear
                        ca.storeOp <- GPUStoreOp.Store
                        d.colorAttachments <- ResizeArray [ ca ]
                        d
                    )
                hdrPass.setPipeline backgroundPipeline
                hdrPass.setBindGroup(0., Some backgroundBG)
                hdrPass.draw 3.
                hdrPass.setPipeline starPipeline
                hdrPass.setVertexBuffer(0., Some quadBuf)
                hdrPass.setBindGroup(0., Some starBG)
                hdrPass.draw(4., float starCount)
                hdrPass.``end``()

                let presentPass =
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
                presentPass.setPipeline presentPipeline
                presentPass.setBindGroup(0., Some presentBG)
                presentPass.draw 3.
                presentPass.``end``()

            device.queue.submit (ResizeArray [ enc.finish() ])
            frames <- frames + 1
            window?__frames <- float frames
            if not manual then schedule ()

        schedule <- fun () ->
            if documentHidden () then
                scheduleTimeout (fun () -> frame (nowMs ())) |> ignore
            else
                window.requestAnimationFrame (fun (t: float) -> frame t) |> ignore

        // Headless capture hook: drive a fixed number of 33 ms frames.
        window?__step <-
            (fun (n: int) ->
                manual <- true
                let mutable t = nowMs ()
                for _ in 1 .. n do
                    t <- t + 33.0
                    frame t)

        schedule ()
}

init () |> ignore
