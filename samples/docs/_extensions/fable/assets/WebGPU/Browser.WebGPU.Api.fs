namespace Browser

open Fable.Core
open Fable.Core.JS
open Browser.Types

[<AutoOpen>]
module WebGPU =
    /// The `navigator.gpu` object: entry point for WebGPU access.
    /// (Typing `navigator` itself as `NavigatorGPU` gives you `.gpu` as well.)
    let [<Global("navigator.gpu")>] gpu: GPU = jsNative

[<AutoOpen>]
module WebGPUCanvasExtensions =
    type HTMLCanvasElement with
        /// Returns the WebGPU rendering context for this canvas
        /// (`canvas.getContext("webgpu")`).
        member canvas.getContextWebGPU: GPUCanvasContext = unbox (canvas.getContext("webgpu"))

    type OffscreenCanvas with
        /// Returns the WebGPU rendering context for this offscreen canvas
        /// (`offscreenCanvas.getContext("webgpu")`).
        member canvas.getContextWebGPU: GPUCanvasContext = unbox (canvas.getContext("webgpu"))

// ---------------------------------------------------------------------------
// Bit-flag constants. Values are fixed by the WebGPU spec and safe to combine
// with the standard operators, e.g.:
//   GPUBufferUsage.CopyDst ||| GPUBufferUsage.Vertex
// ---------------------------------------------------------------------------

/// Bit flags for buffer mapping mode (GPUMapMode).
[<RequireQualifiedAccess>]
module GPUMapMode =
    [<Literal>]
    let Read: uint32 = 1u
    [<Literal>]
    let Write: uint32 = 2u

/// Bit flags for shader stages (GPUShaderStage).
[<RequireQualifiedAccess>]
module GPUShaderStage =
    [<Literal>]
    let Vertex: uint32 = 1u
    [<Literal>]
    let Fragment: uint32 = 2u
    [<Literal>]
    let Compute: uint32 = 4u

/// Bit flags for buffer usage (GPUBufferUsage).
[<RequireQualifiedAccess>]
module GPUBufferUsage =
    [<Literal>]
    let MapRead: uint32 = 1u
    [<Literal>]
    let MapWrite: uint32 = 2u
    [<Literal>]
    let CopySrc: uint32 = 4u
    [<Literal>]
    let CopyDst: uint32 = 8u
    [<Literal>]
    let Index: uint32 = 16u
    [<Literal>]
    let Vertex: uint32 = 32u
    [<Literal>]
    let Uniform: uint32 = 64u
    [<Literal>]
    let Storage: uint32 = 128u
    [<Literal>]
    let Indirect: uint32 = 256u
    [<Literal>]
    let QueryResolve: uint32 = 512u

/// Bit flags for texture usage (GPUTextureUsage).
[<RequireQualifiedAccess>]
module GPUTextureUsage =
    [<Literal>]
    let CopySrc: uint32 = 1u
    [<Literal>]
    let CopyDst: uint32 = 2u
    [<Literal>]
    let TextureBinding: uint32 = 4u
    [<Literal>]
    let StorageBinding: uint32 = 8u
    [<Literal>]
    let RenderAttachment: uint32 = 16u
    /// Experimental transient-attachment flag; not supported by all implementations.
    [<Literal>]
    let TransientAttachment: uint32 = 32u

/// Bit flags for color write masks (GPUColorWrite).
[<RequireQualifiedAccess>]
module GPUColorWrite =
    [<Literal>]
    let Red: uint32 = 1u
    [<Literal>]
    let Green: uint32 = 2u
    [<Literal>]
    let Blue: uint32 = 4u
    [<Literal>]
    let Alpha: uint32 = 8u
    [<Literal>]
    let All: uint32 = 15u
