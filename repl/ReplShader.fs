// ---------------------------------------------------------------------------
// The live-repl shader. Edit this file (or the editor at
// the Quarto preview origin and press Run: with the repl server the file is
// recompiled with `dotnet fable`; on a static host the page evaluates the same
// F# with ReplInterpreter.fs, and the page re-renders either way.
//
// The contract with the host page (repl/ReplHost.fs):
//   * `build () : string` returns the assembled WGSL; do not rename it.
//   * the module needs an entry `vs_main` drawing one fullscreen triangle
//     (id 0/1 -> (-1,-1)/(3,-1)/(-1,3)) writing `Positions : vec4` and
//     `Ndc : vec2`, and an entry `fs_main` reading `Ndc` and writing
//     `out_color : vec4` at @location 0.
//   * the host fills the uniform block by name using the `host ()` export
//     below: it reads the assembled layout (field offsets are decided by the
//     assembler, not by declaration order) and writes `time`, `frame`,
//     `mouse` and `resolution` — anything else it does not recognise stays
//     zeroed. Renaming or adding uniforms is therefore safe; changing their
//     type away from f32/vec2 makes the host skip them (they read as zero).
//
// Authoring notes:
//   * `Wgsl.Dsl` is the eager builder: plain F# runs at compile time and
//     constructs the IR; the assembler is Wgsl.Backend. Every type error is
//     an F# exception, not a dead shader.
//   * statements are flat: `m.Declare` once, then reuse the handle by name;
//     expression sites use the symbolic operators (+, -, *, /).
// ---------------------------------------------------------------------------

module ReplShader

open Wgsl
open Wgsl.Dsl

let shader () : CModule =
    let m = Shader("repl")

    // -- host contract: fullscreen-triangle vertex stage --------------------
    m.Entry("vs_main", fun () ->
        let id = m.Input("VertexId", CType.u32)
        let p =
            m.Declare("p",
                condE (eq id (u 0u))
                    (vec2E (f -1.0) (f -1.0))
                    (condE (eq id (u 1u))
                        (vec2E (f 3.0) (f -1.0))
                        (vec2E (f -1.0) (f 3.0))))
        m.WriteOut("Positions", CType.vec4, vec4E (x p) (y p) (f 0.0) (f 1.0))
        m.WriteOut("Ndc", CType.vec2, p))

    // -- host-provided uniforms (see the buffer layout above) ---------------
    let time = m.Uniform("time", CType.f32)
    let frame = m.Uniform("frame", CType.f32)
    let mouse = m.Uniform("mouse", CType.vec2)
    let resolution = m.Uniform("resolution", CType.vec2)

    // -- the part you actually rewrite --------------------------------------
    m.Entry("fs_main", fun () ->
        let ndc = m.Input("Ndc", CType.vec2)
        let aspect = m.Declare("aspect", x resolution / y resolution)
        let p = m.Declare("p", vec2E (x ndc * aspect) (y ndc))

        // warp the plane with a slow circular drift
        let q =
            m.Declare("q",
                p + vec2E (sin (y p * (f 10.0) + time)) (cos (x p * (f 2.0) - time * (f 0.7)))
                    * (f 0.35))

        let d = m.Declare("d", length (p - mouse))
        let bands =
            m.Declare("bands",
                sin (x q * (f 5.0) + time)
                + sin (y q * (f 4.0) - time * (f 1.3))
                + sin ((x q + y q) * (f 3.0) + time * (f 0.5)))

        // iq cosine palette over the band field
        let t = m.Declare("t", bands * (f 0.5) + time * (f 0.4))
        let col =
            m.Declare("col",
                vec3E
                    (f 0.5 + f 0.5 * sin t)
                    (f 0.5 + f 0.5 * sin (t + f 2.094))
                    (f 0.5 + f 0.5 * sin (t + f 4.189)))

        let vig = m.Declare("vig", smoothstep (f 2.0) (f 0.3) (length p))
        let glow = m.Declare("glow", f 0.06 / (d * d + f 0.02))
        let finalCol =
            m.Declare("finalCol",
                col * vig * (f 0.8) + vec3E (f 1.0) (f 0.85) (f 0.55) * glow)

        m.WriteOut("out_color", CType.vec4,
            vec4E (x finalCol) (y finalCol) (z finalCol) (f 1.0)))

    m.Build()

/// The host page imports this: the assembled WGSL text of the module above.
let build () : string =
    (Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (shader ())).code

/// The host page imports this too: how to fill the uniform buffer. Returns
/// `{ size : int; fields : { name : string; offset : int; kind : int }[] }`
/// where kind 0 = f32, kind 1 = vec2<f32>, kind -1 = the host cannot fill it.
let host () : obj =
    let sh = Wgsl.Backend.Assemble.assemble Wgsl.Backend.Config.defaultConfig (shader ())
    match sh.iface.uniformBuffers with
    | [] ->
        {| size = 0; fields = Array.empty |} :> obj
    | b :: _ ->
        let fields =
            b.fields
            |> List.map (fun fld ->
                let kind =
                    if fld.ctype = CType.f32 then 0
                    elif fld.ctype = CType.vec2 then 1
                    else -1
                {| name = fld.name; offset = fld.offset; kind = kind |})
            |> Array.ofList
        {| size = b.size; fields = fields |} :> obj
