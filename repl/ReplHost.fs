// The live-repl editor page (Fable), served by tools/ReplServer.
//
// Left: the editable shader source (repl/ReplShader.fs on disk). Run (button
// or Ctrl/Cmd+Enter) POSTs it to the server, which recompiles repl/Repl.fsproj
// with dotnet fable; on success the page imports the fresh
// /out/ReplShader.js?v=<version>, calls its `build ()` for the WGSL and its
// `host ()` for the uniform layout, and swaps the render pipeline live while
// the animation keeps running. Nothing here references the generator — the
// shader module is the only consumer of Wgsl/Wgsl.Backend, imported at runtime.
module ReplHost

open System
open System.Threading.Tasks
open Fable.Core
open Fable.Core.JS
open Fable.Core.JsInterop
open Browser
open Browser.Types
// Browser.Types defines JS-global values (Array, Math...) that shadow the F#
// modules; reopen the namespace last, like the demos do.
open Microsoft.FSharp.Collections

// ---------------------------------------------------------------------------
// Server access (plain Emit helpers; keeps the host free of binding choices)
// ---------------------------------------------------------------------------

[<Emit("fetch($0).then(function (r) { return r.text(); })")>]
let private fetchText (url : string) : Task<string> = jsNative

[<Emit("fetch('/api/compile', { method: 'POST', body: $0 }).then(function (r) { return r.text().then(function (t) { return { status: r.status, body: t }; }); })")>]
let private postCompile (source : string) : Task<obj> = jsNative

[<Emit("import($0)")>]
let private importJs (url : string) : Task<obj> = jsNative

[<Emit("JSON.parse($0)")>]
let private parseJson<'T> (s : string) : 'T = jsNative

type ShaderDiagnostic = { line : int; col : int; severity : string; message : string }
type CompileReply =
    {
        ok : bool
        version : int
        unchanged : bool
        log : string
        diagnostics : ShaderDiagnostic array
    }

// ---------------------------------------------------------------------------
// CodeMirror editor (vendored CM5 + mllike's text/x-fsharp mode; loaded by
// index.html as classic scripts before this module)
// ---------------------------------------------------------------------------

[<Emit("CodeMirror($0, $1)")>]
let private makeEditor (node : obj) (opts : obj) : obj = jsNative

[<Emit("$0.addLineClass($1, 'background', 'cm-repl-' + $2)")>]
let private markLine (cm : obj) (line : int) (severity : string) : unit = jsNative

[<Emit("$0.removeLineClass($1, 'background', 'cm-repl-' + $2)")>]
let private unmarkLine (cm : obj) (line : int) (severity : string) : unit = jsNative

// ---------------------------------------------------------------------------
// DOM helpers
// ---------------------------------------------------------------------------

let private el (id : string) : HTMLElement = unbox (document.getElementById id)

let private setText (id : string) (s : string) =
    let e = el id
    e?textContent <- s

let private setStatus (bad : bool) (s : string) =
    let e = el "status"
    e?textContent <- s
    let cls = string e?className
    e?className <- if bad then (if cls.Contains "bad" then cls else cls + " bad")
                   else cls.Replace(" bad", "")

let private appendLog (s : string) =
    let p = el "log"
    p?textContent <- string p?textContent + s + "\n"

/// One entry in the error list; `jump` runs on click (0 = nothing to jump to).
let private addErrorItem (severity : string) (loc : string) (msg : string) (jump : unit -> unit) =
    let ul = el "errors"
    let li = document.createElement "li"
    li?className <- severity
    let sevSpan = document.createElement "span"
    sevSpan?className <- "sev"
    sevSpan?textContent <- severity + " "
    li?appendChild sevSpan |> ignore
    let locSpan = document.createElement "span"
    locSpan?className <- "loc"
    locSpan?textContent <- loc + " — "
    li?appendChild locSpan |> ignore
    let msgSpan = document.createElement "span"
    msgSpan?textContent <- msg
    li?appendChild msgSpan |> ignore
    li?addEventListener("click", fun (_ : Event) -> jump (); ()) |> ignore
    ul?appendChild li |> ignore
    let eb = el "errorsbox"
    eb?style?display <- "block"

let private clearErrorList () =
    let ul = el "errors"
    while unbox<bool> (ul?hasChildNodes ()) do
        ul?removeChild (ul?firstChild) |> ignore
    let eb = el "errorsbox"
    eb?style?display <- "none"

// ---------------------------------------------------------------------------
// WebGPU host
// ---------------------------------------------------------------------------

let awaitAny (p : 'p) : Task<'T> = unbox p

type RenderState =
    {
        pipeline : GPURenderPipeline
        bindGroup : GPUBindGroup option
        buffer : GPUBuffer
        data : float32 array
        // name, byte offset, kind (0 = f32, 1 = vec2<f32>) from the shader's
        // own host () export: the assembler decides the offsets, not us.
        fields : (string * int * int) list
    }

let mutable current : RenderState option = None
let mutable mouseX = 0.0
let mutable mouseY = 0.0
let mutable frames = 0

let private init () = task {
    // -- editor first, so it paints before the GPU handshake ------------------
    let mutable trigger = (fun () -> ())
    let opts : obj = createEmpty<obj>
    opts?value <- ""
    opts?mode <- "text/x-fsharp"
    opts?theme <- "material-darker"
    opts?lineNumbers <- true
    opts?indentUnit <- 4
    opts?tabSize <- 4
    opts?matchBrackets <- true
    let keys : obj = createEmpty<obj>
    let onRun (_ : obj) = trigger ()
    keys?("Ctrl-Enter") <- onRun
    keys?("Cmd-Enter") <- onRun
    opts?extraKeys <- keys
    let cm = makeEditor (unbox (el "editor")) opts
    let mutable marked : (int * string) list = []

    let canvas = unbox<HTMLCanvasElement> (el "gpu")
    let ctx : GPUCanvasContext = canvas.getContextWebGPU

    let! adapterOpt = awaitAny (gpu.requestAdapter()) : Task<GPUAdapter option>
    match adapterOpt with
    | None ->
        setStatus true "WebGPU: no adapter available"
        appendLog "WebGPU: no adapter available"
        return ()
    | Some adapter ->
        let! (device : GPUDevice) = awaitAny (adapter.requestDevice())
        device.onuncapturederror <-
            Some(fun (ev : GPUUncapturedErrorEvent) ->
                let msg = ev.error.message
                addErrorItem "webgpu" "device" msg (fun () -> ())
                appendLog ("WebGPU: " + msg)
                box ())

        let format = gpu.getPreferredCanvasFormat()
        let cfg = createEmpty<GPUCanvasConfiguration>
        cfg.device <- device
        cfg.format <- format
        cfg.alphaMode <- Some GPUCanvasAlphaMode.Opaque
        ctx.configure cfg

        let resize () =
            let dpr = window.devicePixelRatio
            let w = int (float canvas.clientWidth * dpr)
            let h = int (float canvas.clientHeight * dpr)
            if canvas.width <> w || canvas.height <> h then
                canvas.width <- w
                canvas.height <- h

        canvas.addEventListener("pointermove", fun (e : Event) ->
            let ev : obj = unbox e
            let rect : obj = canvas?getBoundingClientRect()
            let mx = unbox<float> ev?clientX
            let my = unbox<float> ev?clientY
            mouseX <- (mx - unbox<float> rect?left) / unbox<float> rect?width * 2.0 - 1.0
            mouseY <- 1.0 - (my - unbox<float> rect?top) / unbox<float> rect?height * 2.0
            ()) |> ignore

        // -- one run of the user shader becomes one render state -------------
        let buildState (shader : obj) =
            let code : string = unbox (shader?build ())
            let info : obj = unbox (shader?host ())
            let size : int = int info?size

            let md = createEmpty<GPUShaderModuleDescriptor>
            md.label <- Some "repl"
            md.code <- code
            let modul = device.createShaderModule md

            let pd = createEmpty<GPURenderPipelineDescriptor>
            pd.label <- Some "repl"
            pd.layout <- U2.Case2 GPUAutoLayoutMode.Auto
            let vs = createEmpty<GPUVertexState>
            vs.``module`` <- modul
            vs.entryPoint <- Some "vs_main"
            pd.vertex <- vs
            let fs = createEmpty<GPUFragmentState>
            fs.``module`` <- modul
            fs.entryPoint <- Some "fs_main"
            let target = createEmpty<GPUColorTargetState>
            target.format <- format
            fs.targets <- ResizeArray [ target ]
            pd.fragment <- Some fs
            let prim = createEmpty<GPUPrimitiveState>
            prim.topology <- Some GPUPrimitiveTopology.TriangleList
            pd.primitive <- Some prim
            let pipeline = device.createRenderPipeline pd

            let fields =
                if isNull info?fields then []
                else
                    [ for fld in unbox<obj[]> info?fields ->
                        (string fld?name, int fld?offset, int fld?kind) ]

            let bindGroup =
                if fields.IsEmpty then None
                else
                    let bd = createEmpty<GPUBufferDescriptor>
                    bd.label <- Some "repl-uniforms"
                    bd.size <- float (max size 16)
                    bd.usage <- GPUBufferUsage.Uniform ||| GPUBufferUsage.CopyDst
                    let buffer = device.createBuffer bd
                    let be = createEmpty<GPUBindGroupEntry>
                    be.binding <- 0.
                    be.resource <- U6.Case4 buffer
                    let bgd = createEmpty<GPUBindGroupDescriptor>
                    bgd.layout <- pipeline.getBindGroupLayout 0.
                    bgd.entries <- ResizeArray [ be ]
                    Some (device.createBindGroup bgd, buffer)

            let data =
                match bindGroup with
                | Some (_, b) -> Microsoft.FSharp.Collections.Array.zeroCreate<float32> (int (b.size / 4.0))
                | None -> Microsoft.FSharp.Collections.Array.zeroCreate<float32> 0

            (pipeline, bindGroup, data, fields, code)

        let run () = task {
            setStatus false "compiling…"
            let! raw = postCompile (string (cm?getValue ()))
            let reply = parseJson<CompileReply> (string raw?body)

            // repaint diagnostics: lines in the editor, list under the canvas
            for (ln, sev) in marked do unmarkLine cm (ln - 1) sev
            marked <- []
            clearErrorList ()
            for d in reply.diagnostics do
                marked <- (d.line, d.severity) :: marked
                markLine cm (d.line - 1) d.severity
                addErrorItem d.severity (sprintf "ReplShader.fs:%d:%d" d.line d.col) d.message
                    (fun () ->
                        cm?setCursor(d.line - 1, max 0 (d.col - 1)) |> ignore
                        cm?focus () |> ignore
                        ())

            if not reply.ok then
                setStatus true "compile failed — last good frame kept"
                appendLog reply.log
            else
                try
                    let! shader = importJs (sprintf "/out/ReplShader.js?v=%d" reply.version) : Task<obj>
                    let pipeline, bindGroup, data, fields, code = buildState shader
                    current <-
                        Some
                            {
                                pipeline = pipeline
                                bindGroup = Option.map fst bindGroup
                                buffer = match bindGroup with Some (_, b) -> b | None -> Unchecked.defaultof<GPUBuffer>
                                data = data
                                fields = fields
                            }
                    setText "wgsl" code
                    let wd = el "wgsl-details"
                    ignore (wd?setAttribute("open", ""))
                    let mutable warnCount = 0
                    for d in reply.diagnostics do
                        if d.severity = "warning" then warnCount <- warnCount + 1
                    setStatus false
                        (sprintf "ok · v%d · %s%s" reply.version
                            (if reply.unchanged then "unchanged" else "compiled")
                            (if warnCount > 0 then sprintf " · %d warning(s)" warnCount else ""))
                with e ->
                    setStatus true "shader module failed"
                    addErrorItem "error" "module" (string e.Message) (fun () -> ())
                    appendLog (string e.Message)
                    appendLog reply.log
        }

        // -- frame loop: fill the uniforms by name, draw the triangle ---------
        let mutable frame : unit -> unit = fun () -> ()
        frame <- fun () ->
            resize ()
            match current with
            | None -> ()
            | Some st ->
                frames <- frames + 1
                for (name, off, kind) in st.fields do
                    match name, kind with
                    | "time", 0 -> st.data[off / 4] <- float32 (float frames / 60.0)
                    | "frame", 0 -> st.data[off / 4] <- float32 frames
                    | "mouse", 1 ->
                        st.data[off / 4] <- float32 mouseX
                        st.data[off / 4 + 1] <- float32 mouseY
                    | "resolution", 1 ->
                        st.data[off / 4] <- float32 canvas.width
                        st.data[off / 4 + 1] <- float32 canvas.height
                    | _ -> ()
                if not st.fields.IsEmpty then
                    device.queue.writeBuffer(st.buffer, 0., !!st.data)
                let enc = device.createCommandEncoder()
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
                pass.setPipeline st.pipeline
                match st.bindGroup with
                | Some bg -> pass.setBindGroup(0., Some bg)
                | None -> ()
                pass.draw 3.
                pass.``end``()
                device.queue.submit (ResizeArray [ enc.finish() ])
            window.requestAnimationFrame (fun (_ : float) -> frame ()) |> ignore

        frame ()

        // -- boot: load the on-disk source and run it once --------------------
        let runBtn = el "run"
        runBtn?addEventListener("click", fun (_ : Event) -> run () |> ignore; ()) |> ignore
        trigger <- fun () -> run () |> ignore

        let! src = fetchText "/api/source"
        cm?setValue src |> ignore
        do! run ()
}

init () |> ignore
