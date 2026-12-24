module ShaderMetadata

open Wgsl.Backend

let private stageEntry stage (shader : WGSLShader) =
    match shader.iface.stages |> List.tryFind (fun s -> s.stage = stage) with
    | Some s -> s.entry
    | None -> failwithf "shader stage %A not found" stage

let vertexEntry shader = stageEntry ShaderStage.Vertex shader
let fragmentEntry shader = stageEntry ShaderStage.Fragment shader
let computeEntry shader = stageEntry ShaderStage.Compute shader

let private uniform scope (shader : WGSLShader) =
    let buffers = shader.iface.uniformBuffers
    match buffers |> List.tryFind (fun b -> b.scope = Some scope) with
    | Some b -> b
    | None ->
        // The Fable DSL puts its unscoped uniforms in "Uniforms", while the
        // old generated modules called the same single block Params/Globals.
        match buffers with
        | [ b ] -> b
        | _ -> failwithf "uniform buffer %s not found" scope

let private storage name (shader : WGSLShader) =
    // The backend sanitizes reserved WGSL identifiers (for example, `meta`
    // becomes `_meta`). Host code uses the original F# names.
    let sanitized = Keywords.sanitize name
    match shader.iface.storageBuffers |> List.tryFind (fun b -> b.name = sanitized) with
    | Some b -> b
    | None -> failwithf "storage buffer %s not found" name

let fieldsOf scope shader =
    (uniform scope shader).fields
    |> List.map (fun f -> f.name, f.offset)

let fieldOffset scope shader name =
    match (uniform scope shader).fields |> List.tryFind (fun f -> f.name = name) with
    | Some f -> f.offset
    | None -> failwithf "uniform field %s not found" name

let uniformSize scope shader = (uniform scope shader).size
let uniformBinding scope shader = float (uniform scope shader).binding
let uniformGroup scope shader = float (uniform scope shader).group
let storageBinding name shader = float (storage name shader).binding
let storageGroup name shader = float (storage name shader).group
