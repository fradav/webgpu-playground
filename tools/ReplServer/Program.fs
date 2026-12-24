// The live-repl server for the shader playground site.
//
// Serves the assembled Quarto site (_site), with source-sample fallback for a
// Repl-only build, the editor page (samples/site/repl.html), the compiled host
// app (_site/samples/js, built by the Fable target), and the user shader's
// compiled output (repl/out). The API routes are:
//   GET  /api/source   -> the current repl/ReplShader.fs text
//   GET  /api/prompt   -> repl/ai-prompt.json (the LLM system/user prompts)
//   POST /api/compile  -> body replaces repl/ReplShader.fs, `dotnet fable`
//                         recompiles repl/Repl.fsproj into repl/out, and the
//                         reply is { ok, version, unchanged, log }.
// The page re-imports repl/out/ReplShader.js?v=<version> after each success.
// `/` serves the assembled site's index when present, and otherwise redirects
// to `/samples/repl.html`; the editor and the rest of the site share one origin
// and need no CORS configuration.
//
// Start it through FAKE: dotnet run --project Build.fsproj -- -t Repl
module ReplServer

open System
open System.IO
open System.Net
open System.Text
open System.Text.Json
open System.Threading

let mutable repoRoot = ""
let shaderSource () = Path.Combine(repoRoot, "repl", "ReplShader.fs")
let replProject () = Path.Combine(repoRoot, "repl", "Repl.fsproj")
let replOutDir () = Path.Combine(repoRoot, "repl", "out")
let staticSiteDir () = Path.Combine(repoRoot, "_site")
let docsRenderDir () = Path.Combine(repoRoot, "samples", "docs", "_render")
let sourceSiteDir () = Path.Combine(repoRoot, "samples", "site")
let hostJsDir () = Path.Combine(repoRoot, "_site", "samples", "js")

let mutable version = 0
let mutable lastOkHash = ""
let compileLock = obj()

/// Strip ANSI escape sequences (dotnet/fable colorize their diagnostics).
let private ansi = Text.RegularExpressions.Regex(@"\x1B\[[0-9;]*[A-Za-z]")
let private stripAnsi (s : string) = ansi.Replace(s, "")

let private sha (s : string) =
    use h = Security.Cryptography.SHA256.Create()
    Convert.ToHexString(h.ComputeHash(Encoding.UTF8.GetBytes s))

/// Walk up from the executable until the repo root is found.
let private findRoot () =
    let rec up (dir : DirectoryInfo) =
        if dir = null then failwith "repl server: repl/Repl.fsproj not found above the executable"
        if File.Exists(Path.Combine(dir.FullName, "repl", "Repl.fsproj")) then dir.FullName
        else up dir.Parent
    up (DirectoryInfo(AppContext.BaseDirectory))

type Diagnostic =
    { line : int; col : int; severity : string; message : string }

/// Diagnostics of the user file only: the library noise (WgslAssemble FS0026)
/// is part of every build and would only train the eye to skip the panel.
let private diagRe = Text.RegularExpressions.Regex(@"ReplShader\.fs\((\d+),(\d+)\):.*?\b(error|warning) FSHARP: (.+)")
let private codeSuffix = Text.RegularExpressions.Regex(@"\s*\(code \d+\)\s*$")
let private wsRun = Text.RegularExpressions.Regex(@"\s+")

let private parseDiagnostics (log : string) =
    diagRe.Matches log
    |> Seq.map (fun m ->
        {
            line = int m.Groups[1].Value
            col = int m.Groups[2].Value
            severity = m.Groups[3].Value
            // Fable encodes soft line breaks inside messages as \x1d; collapse
            // them (and any other run of blanks) to single spaces on one line.
            message =
                m.Groups[4].Value.Trim().Replace('\x1d', ' ')
                |> (fun s -> codeSuffix.Replace(s, ""))
                |> (fun s -> wsRun.Replace(s, " "))
        })
    |> Seq.distinct
    |> Seq.toList

type CompileResult = { ok : bool; version : int; unchanged : bool; log : string; diagnostics : Diagnostic list }

let mutable lastOkDiags : Diagnostic list = []

let private runFable () =
    let psi = Diagnostics.ProcessStartInfo("dotnet", sprintf "fable \"%s\" -o \"%s\"" (replProject ()) (replOutDir ()))
    psi.WorkingDirectory <- repoRoot
    psi.UseShellExecute <- false
    psi.RedirectStandardOutput <- true
    psi.RedirectStandardError <- true
    use p = Diagnostics.Process.Start psi
    let stdout = p.StandardOutput.ReadToEnd()
    let stderr = p.StandardError.ReadToEnd()
    p.WaitForExit()
    p.ExitCode, stripAnsi (stdout + if String.IsNullOrWhiteSpace stderr then "" else "\n" + stderr)

let private compile (source : string) =
    lock compileLock (fun () ->
        let hash = sha source
        // A failed compile leaves the submitted source on disk. Always write
        // before the unchanged fast path so a later valid request restores it.
        File.WriteAllText(shaderSource (), source)
        if hash = lastOkHash && File.Exists(Path.Combine(replOutDir (), "ReplShader.js")) then
            { ok = true; version = version; unchanged = true; log = "unchanged since the last successful compile"; diagnostics = lastOkDiags }
        else
            let exit, raw = runFable ()
            // Fable encodes soft line breaks inside diagnostics as \x1d; keep
            // them for parsing, show them as real newlines in the log panel.
            let log = raw.Replace('\x1d', '\n')
            let diags = parseDiagnostics raw
            if exit = 0 then
                version <- version + 1
                lastOkHash <- hash
                lastOkDiags <- diags
                { ok = true; version = version; unchanged = false; log = log; diagnostics = diags }
            else
                // Fable may emit JS despite errors; do not reuse it as a good compile.
                lastOkHash <- ""
                { ok = false; version = version; unchanged = false; log = log; diagnostics = diags })

let private mime (path : string) =
    match Path.GetExtension path with
    | ".js" | ".mjs" -> "text/javascript; charset=utf-8"
    | ".html" -> "text/html; charset=utf-8"
    | ".css" -> "text/css; charset=utf-8"
    | ".json" -> "application/json; charset=utf-8"
    | ".map" -> "application/json; charset=utf-8"
    | ".svg" -> "image/svg+xml"
    | ".png" -> "image/png"
    | ".jpg" | ".jpeg" -> "image/jpeg"
    | ".gif" -> "image/gif"
    | ".webp" -> "image/webp"
    | ".ico" -> "image/x-icon"
    | ".woff" -> "font/woff"
    | ".woff2" -> "font/woff2"
    | ".ttf" -> "font/ttf"
    | ".otf" -> "font/otf"
    | ".xml" -> "application/xml; charset=utf-8"
    | ".txt" -> "text/plain; charset=utf-8"
    | ".wasm" -> "application/wasm"
    | _ -> "application/octet-stream"

let private resolveIndex (path : string) =
    // Quarto strips `index.html` from links on HTTP; serve directory indexes.
    if Directory.Exists path then Path.Combine(path, "index.html")
    else path

/// Serve <rel> under <root>, refusing anything that escapes it.
let private serveFile (root : string) (rel : string) (resp : HttpListenerResponse) =
    let full = Path.GetFullPath(Path.Combine(root, rel)) |> resolveIndex
    if not (full.StartsWith(root, StringComparison.Ordinal)) || not (File.Exists full) then
        resp.StatusCode <- 404
        resp.Close()
    else
        resp.ContentType <- mime full
        resp.Headers.["Cache-Control"] <- "no-store"
        use fs = File.OpenRead full
        resp.ContentLength64 <- fs.Length
        fs.CopyTo resp.OutputStream
        resp.Close()

/// Serve a rendered docs file first (quarto preview writes samples/docs/_render),
/// then the assembled site, falling back to samples/site when the Repl target
/// has run Fable but Docs has not assembled the HTML yet.
let private serveStatic (rel : string) (resp : HttpListenerResponse) =
    let siteRel = rel.TrimStart('/')
    let rendered = Path.Combine(docsRenderDir (), siteRel) |> resolveIndex
    let assembled = Path.Combine(staticSiteDir (), siteRel) |> resolveIndex
    if File.Exists rendered then
        serveFile (docsRenderDir ()) siteRel resp
    elif File.Exists assembled then
        serveFile (staticSiteDir ()) siteRel resp
    else
        let sourceRel =
            if siteRel.StartsWith("samples/", StringComparison.Ordinal) then
                Path.Combine("samples", "site", siteRel.Substring "samples/".Length)
            else
                siteRel
        serveFile repoRoot sourceRel resp

let private respondText (status : int) (contentType : string) (body : string) (resp : HttpListenerResponse) =
    let bytes = Encoding.UTF8.GetBytes body
    resp.StatusCode <- status
    resp.ContentType <- contentType
    resp.Headers.["Cache-Control"] <- "no-store"
    resp.ContentLength64 <- int64 bytes.Length
    resp.OutputStream.Write(bytes, 0, bytes.Length)
    resp.Close()

let private redirect (location : string) (resp : HttpListenerResponse) =
    resp.StatusCode <- 302
    resp.RedirectLocation <- location
    resp.Close()

let private jsonOptions =
    let o = JsonSerializerOptions()
    o.PropertyNamingPolicy <- JsonNamingPolicy.CamelCase
    o

let private handle (req : HttpListenerRequest) (resp : HttpListenerResponse) =
    let u = req.Url.AbsolutePath
    try
        match req.HttpMethod, u with
        | "GET", "/" ->
            let renderedIndex = Path.Combine(docsRenderDir (), "index.html")
            let assembledIndex = Path.Combine(staticSiteDir (), "index.html")
            if File.Exists renderedIndex then
                serveFile (docsRenderDir ()) "index.html" resp
            elif File.Exists assembledIndex then
                serveFile (staticSiteDir ()) "index.html" resp
            else
                redirect "/samples/repl.html" resp
        | "GET", "/api/source" ->
            respondText 200 "text/plain; charset=utf-8" (File.ReadAllText(shaderSource ())) resp
        | "GET", "/api/prompt" ->
            let p = Path.Combine(repoRoot, "repl", "ai-prompt.json")
            if File.Exists p then
                respondText 200 "application/json; charset=utf-8" (File.ReadAllText p) resp
            else
                respondText 404 "text/plain; charset=utf-8" "missing repl/ai-prompt.json" resp
        | "POST", "/api/compile" ->
            use body = new StreamReader(req.InputStream, req.ContentEncoding)
            let source = body.ReadToEnd()
            let result = compile source
            let json = JsonSerializer.Serialize(result, jsonOptions)
            respondText (if result.ok then 200 else 422) "application/json; charset=utf-8" json resp
        | "GET", _ when u.StartsWith("/js/", StringComparison.Ordinal) ->
            serveFile (hostJsDir ()) (u.Substring 4) resp
        | "GET", _ when u.StartsWith("/out/", StringComparison.Ordinal) ->
            serveFile (replOutDir ()) (u.Substring 5) resp
        | "GET", _ when u.StartsWith("/vendor/", StringComparison.Ordinal) ->
            serveFile (Path.Combine(sourceSiteDir (), "vendor")) (u.Substring 8) resp
        // Optional local model cache for the in-browser LLM (.models/<repo>/...),
        // populated out of band; 404 makes Transformers.js fall back to Hugging Face.
        | "GET", _ when u.StartsWith("/models/", StringComparison.Ordinal) ->
            serveFile (Path.Combine(repoRoot, ".models")) (u.Substring 8) resp
        | "GET", _ ->
            serveStatic (u.Substring 1) resp
        | _ ->
            resp.StatusCode <- 404
            resp.Close()
    with e ->
        printfn "[repl] %s %s -> %s" req.HttpMethod u e.Message
        try resp.Abort() with _ -> ()

[<EntryPoint>]
let main argv =
    repoRoot <- findRoot ()
    let port =
        match argv with
        | [| "--port"; p |] -> int p
        | _ -> 8902
    // Warm the first compile so opening the page is enough to render.
    let first = compile (File.ReadAllText(shaderSource ()))
    printfn "[repl] initial compile %s (version %d)" (if first.ok then "ok" else "FAILED") first.version
    let listener = new HttpListener()
    // Quarto prints and opens localhost. Register both loopback names: an
    // HttpListener prefix for 127.0.0.1 otherwise rejects localhost requests
    // with a 404 before they reach the handler.
    listener.Prefixes.Add(sprintf "http://127.0.0.1:%d/" port)
    listener.Prefixes.Add(sprintf "http://localhost:%d/" port)
    listener.Start()
    printfn "[repl] serving http://localhost:%d/  (root %s, Ctrl+C to stop)" port repoRoot
    let cts = new CancellationTokenSource()
    Console.CancelKeyPress.Add(fun _ -> cts.Cancel(); listener.Stop())
    let token = cts.Token
    while not token.IsCancellationRequested do
        try
            let ctx = listener.GetContext()
            // A slow or stalled client (e.g. the browser stopping mid-download of
            // a large ONNX data file) must not block every other request.
            ThreadPool.QueueUserWorkItem(fun _ ->
                try
                    handle ctx.Request ctx.Response
                    printfn "[repl] %s %s" ctx.Request.HttpMethod ctx.Request.Url.AbsolutePath
                with e ->
                    printfn "[repl] %s %s -> %s" ctx.Request.HttpMethod ctx.Request.Url.AbsolutePath e.Message
                    try ctx.Response.Abort() with _ -> ())
            |> ignore
        with _ when token.IsCancellationRequested -> ()
    0
