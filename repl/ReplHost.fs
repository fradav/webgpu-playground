// The live-repl editor page (Fable), served by tools/ReplServer or as a static
// page (Quarto preview, GitHub Pages).
//
// Left: the editable shader source (repl/ReplShader.fs on disk). Run (button
// or Ctrl/Cmd+Enter) compiles it and swaps the render pipeline live while the
// animation keeps running. With the REPL server, the source is POSTed to
// /api/compile (dotnet fable) and the fresh /out/ReplShader.js is imported;
// on a static host, ReplInterpreter.js evaluates the shader subset in the
// browser and returns the assembled WGSL and uniform layout. Nothing here
// references the generator — the shader module is the only consumer of
// Wgsl/Wgsl.Backend, imported at runtime.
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

/// Fetch text only when the host answers 2xx with text/plain; `null` otherwise.
/// A static host (Quarto preview, GitHub Pages) answers /api/* with an HTML
/// 404 page, which is not the REPL API.
[<Emit("fetch($0).then(function (r) { var ct = r.headers.get('Content-Type') || ''; if (!r.ok || ct.indexOf('text/plain') === -1) return null; return r.text(); }).catch(function () { return null; })")>]
let private tryFetchText (url : string) : Task<obj> = jsNative

/// Same for a JSON endpoint (the static site ships ./ai-prompt.json).
[<Emit("fetch($0).then(function (r) { var ct = r.headers.get('Content-Type') || ''; if (!r.ok || ct.indexOf('json') === -1) return null; return r.text(); }).catch(function () { return null; })")>]
let private tryFetchJson (url : string) : Task<obj> = jsNative

[<Emit("fetch('/api/compile', { method: 'POST', body: $0 }).then(function (r) { return r.text().then(function (t) { return { status: r.status, body: t }; }); })")>]
let private postCompile (source : string) : Task<obj> = jsNative

[<Emit("import($0)")>]
let private importJs (url : string) : Task<obj> = jsNative

[<Emit("JSON.parse($0)")>]
let private parseJson<'T> (s : string) : 'T = jsNative

[<Emit("new URL($0, document.baseURI).href")>]
let private resolveUrl (rel : string) : string = jsNative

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

let private aiStatus (bad : bool) (s : string) =
    let e = el "aistatus"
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
// In-browser LLM prompt (Transformers.js through samples/site/ai.js)
// ---------------------------------------------------------------------------

/// The prompt texts live in repl/ai-prompt.json (served at /api/prompt) so
/// the offline eval harness (tools/ai-eval) and the page use the same text.
type AiPrompt = { system : string; user : string }

let private fetchPrompt () : Task<AiPrompt> = task {
    let! serverText = tryFetchJson "/api/prompt"
    let! text =
        if isNull serverText then fetchText "./ai-prompt.json"
        else task { return string serverText }
    return parseJson<AiPrompt> text
}

/// Split the leading comment block from the code: the model does not need the
/// header documentation and the token budget is small.
let private splitHeader (source : string) =
    let lines = source.Replace("\r\n", "\n").Split('\n')
    let mutable i = 0
    while i < lines.Length && (lines.[i].Trim().StartsWith("//") || lines.[i].Trim() = "") do
        i <- i + 1
    let header = if i = 0 then "" else String.Join("\n", lines.[0 .. i - 1])
    let body = if i >= lines.Length then "" else String.Join("\n", lines.[i ..])
    header, body

let private userPrompt (template : string) (body : string) (request : string) =
    template.Replace("{{request}}", request).Replace("{{code}}", body.TrimEnd())

/// First fenced block of the reply (```...```), or the whole reply when the
/// model did not fence it.
let private extractCode (reply : string) =
    let r = reply.Replace("\r\n", "\n")
    // Thinking mode wraps the reasoning in <think>…</think>; the file is in
    // the answer after the closing tag.
    let closeThink = r.LastIndexOf("</think>")
    let r = if closeThink >= 0 then r.Substring(closeThink + 8) else r
    let start = r.IndexOf("```")
    if start < 0 then r.Trim() + "\n"
    else
        let lineEnd = r.IndexOf('\n', start)
        if lineEnd < 0 then r.Trim() + "\n"
        else
            let close = r.IndexOf("```", lineEnd + 1)
            let code =
                if close < 0 then r.Substring(lineEnd + 1)
                else r.Substring(lineEnd + 1, close - lineEnd - 1)
            code.Trim() + "\n"

/// Put the original header comment back when the model dropped it.
let private withHeader (header : string) (code : string) =
    let trimmed = code.TrimStart()
    if header <> "" && trimmed.StartsWith("module ReplShader") then
        header.TrimEnd() + "\n\n" + trimmed
    else code

/// Collapse whitespace so a reply that only reformats the file still counts as
/// unchanged.
let private normalizeSource (s : string) =
    s.Replace("\r\n", "\n").Split([| ' '; '\t'; '\n' |], StringSplitOptions.RemoveEmptyEntries)
    |> String.concat " "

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
    // The REPL server answers /api/source with the editable shader; a static
    // host (Quarto preview, GitHub Pages) does not, so the page reads the
    // shipped ./repl/ReplShader.fs and compiles edits in the browser.
    let! serverSource = tryFetchText "/api/source"
    let serverMode = not (isNull serverSource)
    if serverMode then (el "server-note")?hidden <- true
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
    (el "aibar")?hidden <- false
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

        // -- one compiled WGSL + uniform layout becomes one render state -----
        let buildState (code : string) (info : obj) =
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

            (pipeline, bindGroup, data, fields)

        let mutable lastGoodSource = ""

        // Install a compiled WGSL + uniform layout as the current pipeline and
        // show its WGSL; shared by the server compile and the in-browser one.
        let activateCode (code : string) (info : obj) =
            let pipeline, bindGroup, data, fields = buildState code info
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

        let activate (shader : obj) =
            let code : string = unbox (shader?build ())
            let info : obj = unbox (shader?host ())
            activateCode code info

        let mutable interpreter : obj option = None
        let getInterpreter () : Task<obj> = task {
            match interpreter with
            | Some m -> return m
            | None ->
                let! m = importJs (resolveUrl "./repl/ReplInterpreter.js") : Task<obj>
                interpreter <- Some m
                return m
        }

        // Static host: evaluate the editor source in the browser, so edits and
        // LLM-generated shaders compile and render without any server.
        let runStatic () : Task<bool> = task {
            let source = string (cm?getValue ())
            setStatus false "compiling…"
            for (ln, sev) in marked do unmarkLine cm (ln - 1) sev
            marked <- []
            clearErrorList ()
            try
                let! interp = getInterpreter ()
                let result : obj = interp?compile source
                if not (unbox<bool> result?ok) then
                    let msg : string = string result?error
                    let line : int = int result?line
                    let loc = if line > 0 then sprintf "ReplShader.fs:%d" line else "ReplShader.fs"
                    if line > 0 then
                        marked <- (line, "error") :: marked
                        markLine cm (line - 1) "error"
                    addErrorItem "error" loc msg (fun () ->
                        if line > 0 then
                            cm?setCursor(line - 1, 0) |> ignore
                            cm?focus () |> ignore
                        ())
                    setStatus true "compile failed — last good frame kept"
                    appendLog ("Compile: " + msg)
                    return false
                else
                    let code : string = unbox result?code
                    let info : obj = unbox result?host
                    activateCode code info
                    lastGoodSource <- source
                    setStatus false "ok · compiled in browser"
                    return true
            with e ->
                setStatus true "compile failed — last good frame kept"
                addErrorItem "error" "interpreter" (string e.Message) (fun () -> ())
                appendLog (string e.Message)
                return false
        }

        let runServer () : Task<bool> = task {
            setStatus false "compiling…"
            let source = string (cm?getValue ())
            let! raw = postCompile source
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
                return false
            else
                try
                    let! shader = importJs (sprintf "/out/ReplShader.js?v=%d" reply.version) : Task<obj>
                    activate shader
                    lastGoodSource <- source
                    let mutable warnCount = 0
                    for d in reply.diagnostics do
                        if d.severity = "warning" then warnCount <- warnCount + 1
                    setStatus false
                        (sprintf "ok · v%d · %s%s" reply.version
                            (if reply.unchanged then "unchanged" else "compiled")
                            (if warnCount > 0 then sprintf " · %d warning(s)" warnCount else ""))
                    return true
                with e ->
                    setStatus true "shader module failed"
                    addErrorItem "error" "module" (string e.Message) (fun () -> ())
                    appendLog (string e.Message)
                    appendLog reply.log
                    return false
        }

        let run () : Task<bool> = task {
            if serverMode then return! runServer ()
            else return! runStatic ()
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

        // -- in-browser LLM: prompt -> edit -> compile -> render --------------
        let generateBtn = el "generate"
        let promptEl = el "prompt"
        let mutable busy = false

        let generate () : Task<unit> = task {
            if not busy then
                let request = (string (promptEl?value)).Trim()
                if request = "" then
                    aiStatus true "llm: type a prompt first"
                else
                    busy <- true
                    generateBtn?disabled <- true
                    try
                        aiStatus false "llm: loading module…"
                        let! ai = importJs (resolveUrl "./ai.js?v=2")
                        // The REPL server serves the local .models/ cache at /models/;
                        // a static host downloads the model from the Hugging Face hub.
                        if not (isNull (ai?setLocalModels)) then
                            ignore (ai?setLocalModels(serverMode))
                        let modelId = string ((el "model")?value)
                        aiStatus false (sprintf "llm: loading %s…" modelId)
                        let onProgress (msg : string) =
                            if not (isNull msg) && msg <> "" then
                                if msg.Contains "failed" then
                                    // keep the status line on the last download progress
                                    appendLog ("LLM: " + msg)
                                else
                                    aiStatus false ("llm: " + msg)
                        do! (awaitAny (ai?ensure(modelId, onProgress)) : Task<unit>)
                        aiStatus false "llm: generating…"
                        setText "aireply" ""
                        let mutable chars = 0
                        let onToken (tok : string) =
                            chars <- chars + tok.Length
                            let pre = el "aireply"
                            pre?textContent <- string pre?textContent + tok
                            aiStatus false (sprintf "llm: generating… %d chars" chars)
                        let header, body = splitHeader (string (cm?getValue ()))
                        let thinking = unbox<bool> ((el "thinking")?``checked``)
                        let! prompt = fetchPrompt ()
                        let! reply = (awaitAny (ai?generate(prompt.system, userPrompt prompt.user body request, onToken, thinking)) : Task<string>)
                        let code = extractCode (string reply)
                        if code.Trim() = "" then
                            aiStatus true "llm: empty reply"
                        elif not (code.Contains "let shader") then
                            // thinking mode can exhaust the token budget inside
                            // its reasoning trace, leaving no code block: never
                            // write a non-shader reply over the editor.
                            aiStatus true "llm: reply had no shader code — last good shader kept"
                        else
                            let candidate = withHeader header code
                            ignore ((el "aireply-details")?setAttribute("open", ""))
                            if normalizeSource candidate = normalizeSource (string (cm?getValue ())) then
                                aiStatus true "llm: reply unchanged — last good shader kept"
                                appendLog "LLM: the model returned the shader unchanged; try a more specific request."
                            else
                                cm?setValue candidate |> ignore
                                aiStatus false "llm: done — compiling…"
                                let! ok = run ()
                                if ok then aiStatus false "llm: done — shader live"
                                else aiStatus true "llm: compile failed — last good shader kept"
                    with e ->
                        aiStatus true ("llm: " + string e.Message)
                        appendLog ("LLM: " + string e.Message)
                    busy <- false
                    generateBtn?disabled <- false
        }

        let revertBtn = el "revert"
        revertBtn?addEventListener("click", fun (_ : Event) ->
            if lastGoodSource <> "" then
                cm?setValue lastGoodSource |> ignore
                run () |> ignore
            ()) |> ignore

        generateBtn?addEventListener("click", fun (_ : Event) -> generate () |> ignore; ()) |> ignore
        promptEl?addEventListener("keydown", fun (e : Event) ->
            let ev : obj = unbox e
            if (unbox<bool> ev?ctrlKey || unbox<bool> ev?metaKey) && string ev?key = "Enter" then
                ev?preventDefault () |> ignore
                generate () |> ignore
            ()) |> ignore

        // -- boot: load the on-disk source and run it once --------------------
        let runBtn = el "run"
        runBtn?addEventListener("click", fun (_ : Event) -> run () |> ignore; ()) |> ignore
        trigger <- fun () -> run () |> ignore

        let! src =
            if serverMode then task { return string serverSource }
            else fetchText "./repl/ReplShader.fs"
        cm?setValue src |> ignore
        let! _ = run ()
        return ()
}

init () |> ignore
