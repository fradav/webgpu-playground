open Fake.Core
open Fake.DotNet
open Fake.IO
open Fake.IO.Globbing.Operators
open Fake.Core.TargetOperators
open System
open System.IO

// ——— Context & paths ———
let repoRoot = __SOURCE_DIRECTORY__
let solution = Path.Combine(repoRoot, "src.slnx")
let shaderGenProject = Path.Combine(repoRoot, "tools/ShaderGen/ShaderGen.fsproj")
let sampleProjects =
    [ "OceanCube"; "WaterDemo"; "FlowerDemo"; "LSystemDemo"; "RaytraceDemo"; "StarryDemo"; "TutorialShaders" ]
    |> List.map (fun n -> Path.Combine(repoRoot, sprintf "samples/%s.fsproj" n))

let siteDir = Path.Combine(repoRoot, "_site")
let docsRenderDir = Path.Combine(repoRoot, "samples/docs/_render")
let sampleJsDir = Path.Combine(siteDir, "samples/js")
let replHostProject = Path.Combine(repoRoot, "repl/ReplHost.fsproj")
let replProject = Path.Combine(repoRoot, "repl/Repl.fsproj")
let replServerProject = Path.Combine(repoRoot, "tools/ReplServer/ReplServer.fsproj")

// Optional legacy FShade checkout used only by the explicit ShaderGen target.
// The demos assemble WGSL from samples/shaders at runtime and do not depend on
// samples/generated or on a sibling FShade checkout during a normal build.
let private fshadeWgslProject =
    [ match Environment.GetEnvironmentVariable "FSHADE_ROOT" with
      | null | "" -> ()
      | root -> Path.Combine(root, "src/Libs/FShade.WGSL/FShade.WGSL.fsproj")
      Path.GetFullPath(Path.Combine(repoRoot, "../FShade/src/Libs/FShade.WGSL/FShade.WGSL.fsproj"))
      Path.GetFullPath(Path.Combine(repoRoot, "../../../Dev/dotnet/FSharp/FShade/src/Libs/FShade.WGSL/FShade.WGSL.fsproj")) ]
    |> List.tryFind File.Exists

/// Run a dotnet CLI command from the repo root and fail on a non-zero exit code.
let private dotnet (command : string) (args : string) =
    Trace.log (sprintf "dotnet %s %s" command args)
    let result =
        DotNet.exec (fun p -> { p with WorkingDirectory = repoRoot }) command args
    if not result.OK then
        failwithf "dotnet %s %s failed with exit code %d" command args result.ExitCode
    result

/// Run an external tool from the repo root and fail on a non-zero exit code.
let private run (exe : string) (args : string) =
    Trace.log (sprintf "%s %s" exe args)
    try
        let psi = System.Diagnostics.ProcessStartInfo(exe, args)
        psi.WorkingDirectory <- repoRoot
        psi.UseShellExecute <- false
        let p = System.Diagnostics.Process.Start psi
        p.WaitForExit()
        if p.ExitCode <> 0 then
            failwithf "%s %s failed with exit code %d" exe args p.ExitCode
    with :? System.ComponentModel.Win32Exception ->
        failwithf "could not start '%s'. Is it installed and on PATH?" exe

/// The Transformers.js browser bundle is pinned but not committed (GitHub push
/// protection flags a false-positive secret in the minified file). Fetch it
/// once into samples/site/vendor/transformers/ when the build needs it.
let private ensureTransformers () =
    let dir = Path.Combine(repoRoot, "samples/site/vendor/transformers")
    let file = Path.Combine(dir, "transformers.min.js")
    if not (File.Exists file) then
        let url = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"
        Trace.log (sprintf "Downloading %s" url)
        Directory.CreateDirectory dir |> ignore
        use http = new System.Net.Http.HttpClient()
        let bytes = http.GetByteArrayAsync(url).GetAwaiter().GetResult()
        File.WriteAllBytes(file, bytes)

/// Copy a directory recursively, skipping .NET build artifacts.
let rec private copyDir (src : string) (dst : string) =
    Directory.CreateDirectory dst |> ignore
    for f in Directory.GetFiles src do
        File.Copy(f, Path.Combine(dst, Path.GetFileName f), true)
    for d in Directory.GetDirectories src do
        let name = Path.GetFileName d
        if name <> "bin" && name <> "obj" then
            copyDir d (Path.Combine(dst, name))

// Initialize FAKE execution context (required for dedicated build projects).
// Array.skip 1 drops argv[0] (the Build.dll path) so -t/--target parse correctly.
Context.setExecutionContext (
    Context.RuntimeContext.Fake(
        Context.FakeExecutionContext.Create false "Build.fs" (Environment.GetCommandLineArgs() |> Array.skip 1 |> Array.toList)
    )
)

// ——— Targets ———

Target.create "Clean" (fun _ ->
    dotnet "clean" (sprintf "\"%s\"" solution) |> ignore
    Trace.log "Clean done")

Target.create "ShaderGen" (fun _ ->
    // Optional legacy regeneration of samples/generated/*.fs and
    // _site/samples/js/shaders/*.wgsl from tools/ShaderGen (via FShade.WGSL).
    // This target is not part of the default BuildRelease/Fable/Docs chain.
    match fshadeWgslProject with
    | None ->
        Trace.log
            "Skipping ShaderGen: no FShade checkout found (set FSHADE_ROOT). Using the committed samples/generated/*.fs and _site/samples/js/shaders/*.wgsl."
    | Some _ ->
        dotnet "run" (sprintf "--project \"%s\" -- samples" shaderGenProject) |> ignore
        Trace.log "ShaderGen done")

Target.create "BuildRelease" (fun _ ->
    dotnet "build" (sprintf "\"%s\" -c Release" solution) |> ignore
    Trace.log "BuildRelease done")

Target.create "Fable" (fun _ ->
    ensureTransformers ()
    for proj in sampleProjects @ [ replHostProject ] do
        dotnet "fable" (sprintf "\"%s\" -o \"%s\"" proj sampleJsDir) |> ignore
    // Static preview of the live repl (GitHub Pages, plain Quarto preview):
    // the shader compiled to JS next to the page, served from ./repl/.
    dotnet "fable" (sprintf "\"%s\" -o \"%s\"" replProject (Path.Combine(siteDir, "samples/repl"))) |> ignore
    Trace.log "Fable done")

Target.create "Repl" (fun _ ->
    // The live shader repl (docs chapter 7): serves the editor page, the
    // compiled host and the per-run compile of repl/ReplShader.fs.
    // Resolves the generator through the Fable.Wgsl source packages (paket).
    dotnet "run" (sprintf "--project \"%s\" -c Release" replServerProject) |> ignore)

Target.create "Docs" (fun _ ->
    // Assemble the complete site in _site/:
    //   _site/            - Quarto docs (index.html, chapters, img/, site_libs/)
    //   _site/samples/    - sample pages, Fable output (js/), vendor/, assets/
    //   _site/tools/      - optional legacy ShaderGen sources and REPL sources
    let siteSamples = Path.Combine(siteDir, "samples")
    Directory.CreateDirectory siteSamples |> ignore
    for f in Directory.GetFiles(Path.Combine(repoRoot, "samples/site")) do
        File.Copy(f, Path.Combine(siteSamples, Path.GetFileName f), true)
    // Static preview sources: the editable shader and the shared LLM prompt.
    let replStatic = Path.Combine(siteSamples, "repl")
    Directory.CreateDirectory replStatic |> ignore
    File.Copy(Path.Combine(repoRoot, "repl/ReplShader.fs"), Path.Combine(replStatic, "ReplShader.fs"), true)
    File.Copy(Path.Combine(repoRoot, "repl/ai-prompt.json"), Path.Combine(siteSamples, "ai-prompt.json"), true)
    copyDir (Path.Combine(repoRoot, "samples/site/vendor")) (Path.Combine(siteSamples, "vendor"))
    copyDir (Path.Combine(repoRoot, "samples/site/assets")) (Path.Combine(siteSamples, "assets"))
    copyDir (Path.Combine(repoRoot, "samples/shaders")) (Path.Combine(siteSamples, "shaders"))
    copyDir (Path.Combine(repoRoot, "samples/generated")) (Path.Combine(siteSamples, "generated"))
    for f in Directory.GetFiles(Path.Combine(repoRoot, "samples"), "*.fs") do
        File.Copy(f, Path.Combine(siteSamples, Path.GetFileName f), true)
    copyDir (Path.Combine(repoRoot, "tools/ShaderGen")) (Path.Combine(siteDir, "tools/ShaderGen"))
    // Repl sources for the docs links (chapter 7): the edited shader, the host
    // page, their projects, and the server itself.
    let replSrc = Path.Combine(siteDir, "tools", "Repl")
    Directory.CreateDirectory replSrc |> ignore
    for f in [ "ReplShader.fs"; "ReplInterpreter.fs"; "ReplHost.fs"; "Repl.fsproj"; "ReplHost.fsproj" ] do
        File.Copy(Path.Combine(repoRoot, "repl", f), Path.Combine(replSrc, f), true)
    copyDir (Path.Combine(repoRoot, "tools/ReplServer")) (Path.Combine(siteDir, "tools", "ReplServer"))
    // Render inside the Quarto project (avoiding Quarto's outside-project
    // output-dir warning), then merge the pages into the assembled site.
    run "quarto" "render samples/docs"
    copyDir docsRenderDir siteDir
    for licenseFile in [ "LICENSE"; "LICENSE-CC-BY-4.0" ] do
        File.Copy(Path.Combine(repoRoot, licenseFile), Path.Combine(siteDir, licenseFile), true)
    Trace.log "Docs done")

Target.create "Test" (fun _ ->
    // No test projects yet; runs any that appear under samples/**.
    let tests = !!"samples/**/*.Tests.fsproj" |> Seq.toList
    if tests.IsEmpty then
        Trace.log "No test projects found."
    else
        for proj in tests do
            dotnet "test" (sprintf "\"%s\" -c Debug" proj) |> ignore
    Trace.log "Test done")

Target.create "Sample" ignore
Target.create "Default" ignore

// ——— Dependencies ———
// The default path uses the 100%-Fable shader sources. ShaderGen remains an
// explicit legacy target for regenerating the old committed artifacts.
"BuildRelease" ==> "Fable" ==> "Docs" ==> "Sample" |> ignore
"Sample" ==> "Default" |> ignore
"Clean" ==> "Test" |> ignore
"Fable" ==> "Repl" |> ignore

Target.runOrDefaultWithArguments "Default"
