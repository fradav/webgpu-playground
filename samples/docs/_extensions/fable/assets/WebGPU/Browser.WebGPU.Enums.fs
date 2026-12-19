namespace rec Browser.Types

open Fable.Core

// ---------------------------------------------------------------------------
// Scalar and numeric aliases (from @webgpu/types typedefs)
// ---------------------------------------------------------------------------

/// Label for a WebGPU object, at most 256 UTF-16 code units long.
type GPULabel = string
/// Coordinate within an integer-based extent (x, y, z of a texture region).
type GPUIntegerCoordinate = float
/// Coordinate returned by WebGPU getters (same numeric domain as GPUIntegerCoordinate).
type GPUIntegerCoordinateOut = float
/// Byte offset into a buffer for a dynamic binding.
type GPUBufferDynamicOffset = float
/// Raw value of a JS bit-flag constant.
type GPUFlagsConstant = uint32
/// Bit flag: a combination of [GPUMapMode] values.
type GPUMapModeFlags = uint32
/// Bit flag: a combination of [GPUShaderStage] values.
type GPUShaderStageFlags = uint32
/// Bit flag: a combination of [GPUBufferUsage] values.
type GPUBufferUsageFlags = uint32
/// Bit flag: a combination of [GPUTextureUsage] values.
type GPUTextureUsageFlags = uint32
/// Bit flag: a combination of [GPUColorWrite] values.
type GPUColorWriteFlags = uint32
/// Stencil reference value.
type GPUStencilValue = float
/// Sample mask value.
type GPUSampleMask = float
/// Depth bias value.
type GPUDepthBias = float
/// f32 pipeline constant value.
type GPUPipelineConstantValue = float
/// Set of feature names supported or required by an adapter/device.
type GPUSupportedFeatures = ResizeArray<GPUFeatureName>

// ---------------------------------------------------------------------------
// String enums (GPU* types defined as string literal unions in the spec)
// ---------------------------------------------------------------------------

/// Texture addressing mode used outside [0, 1) texture coordinates.
[<StringEnum; RequireQualifiedAccess>]
type GPUAddressMode =
    | [<CompiledName "clamp-to-edge">] ClampToEdge
    | [<CompiledName "repeat">] Repeat
    | [<CompiledName "mirror-repeat">] MirrorRepeat

/// Bind group layout mode where layouts are derived automatically from pipeline descriptors.
[<StringEnum; RequireQualifiedAccess>]
type GPUAutoLayoutMode =
    | [<CompiledName "auto">] Auto

/// Blending factor multiplying source or destination color in a blend operation.
[<StringEnum; RequireQualifiedAccess>]
type GPUBlendFactor =
    | [<CompiledName "zero">] Zero
    | [<CompiledName "one">] One
    | [<CompiledName "src">] Src
    | [<CompiledName "one-minus-src">] OneMinusSrc
    | [<CompiledName "src-alpha">] SrcAlpha
    | [<CompiledName "one-minus-src-alpha">] OneMinusSrcAlpha
    | [<CompiledName "dst">] Dst
    | [<CompiledName "one-minus-dst">] OneMinusDst
    | [<CompiledName "dst-alpha">] DstAlpha
    | [<CompiledName "one-minus-dst-alpha">] OneMinusDstAlpha
    | [<CompiledName "src-alpha-saturated">] SrcAlphaSaturated
    | [<CompiledName "constant">] Constant
    | [<CompiledName "one-minus-constant">] OneMinusConstant
    | [<CompiledName "src1">] Src1
    | [<CompiledName "one-minus-src1">] OneMinusSrc1
    | [<CompiledName "src1-alpha">] Src1Alpha
    | [<CompiledName "one-minus-src1-alpha">] OneMinusSrc1Alpha

/// Color channel blending operation.
[<StringEnum; RequireQualifiedAccess>]
type GPUBlendOperation =
    | [<CompiledName "add">] Add
    | [<CompiledName "subtract">] Subtract
    | [<CompiledName "reverse-subtract">] ReverseSubtract
    | [<CompiledName "min">] Min
    | [<CompiledName "max">] Max

/// How a uniform/storage buffer binding is read by shaders.
[<StringEnum; RequireQualifiedAccess>]
type GPUBufferBindingType =
    | [<CompiledName "uniform">] Uniform
    | [<CompiledName "storage">] Storage
    | [<CompiledName "read-only-storage">] ReadOnlyStorage

/// Observable mapping state of a GPUBuffer.
[<StringEnum; RequireQualifiedAccess>]
type GPUBufferMapState =
    | [<CompiledName "unmapped">] Unmapped
    | [<CompiledName "pending">] Pending
    | [<CompiledName "mapped">] Mapped

/// Transparency handling of the canvas framebuffer.
[<StringEnum; RequireQualifiedAccess>]
type GPUCanvasAlphaMode =
    | [<CompiledName "opaque">] Opaque
    | [<CompiledName "premultiplied">] Premultiplied

/// Tone mapping mode of the canvas context.
[<StringEnum; RequireQualifiedAccess>]
type GPUCanvasToneMappingMode =
    | [<CompiledName "standard">] Standard
    | [<CompiledName "extended">] Extended

/// Comparison operator used for depth and stencil tests.
[<StringEnum; RequireQualifiedAccess>]
type GPUCompareFunction =
    | [<CompiledName "never">] Never
    | [<CompiledName "less">] Less
    | [<CompiledName "equal">] Equal
    | [<CompiledName "less-equal">] LessEqual
    | [<CompiledName "greater">] Greater
    | [<CompiledName "not-equal">] NotEqual
    | [<CompiledName "greater-equal">] GreaterEqual
    | [<CompiledName "always">] Always

/// Severity of a shader compilation message.
[<StringEnum; RequireQualifiedAccess>]
type GPUCompilationMessageType =
    | [<CompiledName "error">] Error
    | [<CompiledName "warning">] Warning
    | [<CompiledName "info">] Info

/// Face culling mode for triangles.
[<StringEnum; RequireQualifiedAccess>]
type GPUCullMode =
    | [<CompiledName "none">] None
    | [<CompiledName "front">] Front
    | [<CompiledName "back">] Back

/// Reason a device was lost.
[<StringEnum; RequireQualifiedAccess>]
type GPUDeviceLostReason =
    | [<CompiledName "unknown">] Unknown
    | [<CompiledName "destroyed">] Destroyed

/// Error scope filter used by push/popErrorScope.
[<StringEnum; RequireQualifiedAccess>]
type GPUErrorFilter =
    | [<CompiledName "validation">] Validation
    | [<CompiledName "out-of-memory">] OutOfMemory
    | [<CompiledName "internal">] Internal

/// Name of a WebGPU feature.
[<StringEnum; RequireQualifiedAccess>]
type GPUFeatureName =
    | [<CompiledName "core-features-and-limits">] CoreFeaturesAndLimits
    | [<CompiledName "depth-clip-control">] DepthClipControl
    | [<CompiledName "depth32float-stencil8">] Depth32FloatStencil8
    | [<CompiledName "texture-compression-bc">] TextureCompressionBc
    | [<CompiledName "texture-compression-bc-sliced-3d">] TextureCompressionBcSliced3D
    | [<CompiledName "texture-compression-etc2">] TextureCompressionEtc2
    | [<CompiledName "texture-compression-astc">] TextureCompressionAstc
    | [<CompiledName "texture-compression-astc-sliced-3d">] TextureCompressionAstcSliced3D
    | [<CompiledName "timestamp-query">] TimestampQuery
    | [<CompiledName "indirect-first-instance">] IndirectFirstInstance
    | [<CompiledName "shader-f16">] ShaderF16
    | [<CompiledName "rg11b10ufloat-renderable">] Rg11b10ufloatRenderable
    | [<CompiledName "bgra8unorm-storage">] Bgra8unormStorage
    | [<CompiledName "float32-filterable">] Float32Filterable
    | [<CompiledName "float32-blendable">] Float32Blendable
    | [<CompiledName "clip-distances">] ClipDistances
    | [<CompiledName "dual-source-blending">] DualSourceBlending
    | [<CompiledName "subgroups">] Subgroups
    | [<CompiledName "texture-formats-tier1">] TextureFormatsTier1
    | [<CompiledName "texture-formats-tier2">] TextureFormatsTier2
    | [<CompiledName "primitive-index">] PrimitiveIndex
    | [<CompiledName "texture-component-swizzle">] TextureComponentSwizzle
    | [<CompiledName "subgroup-size-control">] SubgroupSizeControl
    | [<CompiledName "texture-compression-unaligned">] TextureCompressionUnaligned
    | [<CompiledName "atomic-vec2u-min-max">] AtomicVec2uMinMax

/// Minification/magnification filter for sampled textures.
[<StringEnum; RequireQualifiedAccess>]
type GPUFilterMode =
    | [<CompiledName "nearest">] Nearest
    | [<CompiledName "linear">] Linear

/// Winding order considered to be a front-facing triangle.
[<StringEnum; RequireQualifiedAccess>]
type GPUFrontFace =
    | [<CompiledName "ccw">] Ccw
    | [<CompiledName "cw">] Cw

/// Element type of an index buffer.
[<StringEnum; RequireQualifiedAccess>]
type GPUIndexFormat =
    | [<CompiledName "uint16">] Uint16
    | [<CompiledName "uint32">] Uint32

/// Action taken when a render or compute pass loads an attachment.
[<StringEnum; RequireQualifiedAccess>]
type GPULoadOp =
    | [<CompiledName "load">] Load
    | [<CompiledName "clear">] Clear

/// Filter used between mipmap levels.
[<StringEnum; RequireQualifiedAccess>]
type GPUMipmapFilterMode =
    | [<CompiledName "nearest">] Nearest
    | [<CompiledName "linear">] Linear

/// Reason a GPU pipeline failed.
[<StringEnum; RequireQualifiedAccess>]
type GPUPipelineErrorReason =
    | [<CompiledName "validation">] Validation
    | [<CompiledName "internal">] Internal

/// Hint for adapter selection by power characteristics.
[<StringEnum; RequireQualifiedAccess>]
type GPUPowerPreference =
    | [<CompiledName "low-power">] LowPower
    | [<CompiledName "high-performance">] HighPerformance

/// Topology of primitives drawn by a pipeline.
[<StringEnum; RequireQualifiedAccess>]
type GPUPrimitiveTopology =
    | [<CompiledName "point-list">] PointList
    | [<CompiledName "line-list">] LineList
    | [<CompiledName "line-strip">] LineStrip
    | [<CompiledName "triangle-list">] TriangleList
    | [<CompiledName "triangle-strip">] TriangleStrip

/// Kind of query handled by a GPUQuerySet.
[<StringEnum; RequireQualifiedAccess>]
type GPUQueryType =
    | [<CompiledName "occlusion">] Occlusion
    | [<CompiledName "timestamp">] Timestamp

/// Sampling semantics of a sampled texture / sampler binding.
[<StringEnum; RequireQualifiedAccess>]
type GPUSamplerBindingType =
    | [<CompiledName "filtering">] Filtering
    | [<CompiledName "non-filtering">] NonFiltering
    | [<CompiledName "comparison">] Comparison

/// Per-sample action applied by the stencil test.
[<StringEnum; RequireQualifiedAccess>]
type GPUStencilOperation =
    | [<CompiledName "keep">] Keep
    | [<CompiledName "zero">] Zero
    | [<CompiledName "replace">] Replace
    | [<CompiledName "invert">] Invert
    | [<CompiledName "increment-clamp">] IncrementClamp
    | [<CompiledName "decrement-clamp">] DecrementClamp
    | [<CompiledName "increment-wrap">] IncrementWrap
    | [<CompiledName "decrement-wrap">] DecrementWrap

/// Access mode of a storage texture binding.
[<StringEnum; RequireQualifiedAccess>]
type GPUStorageTextureAccess =
    | [<CompiledName "write-only">] WriteOnly
    | [<CompiledName "read-only">] ReadOnly
    | [<CompiledName "read-write">] ReadWrite

/// Action taken when a render or compute pass ends an attachment.
[<StringEnum; RequireQualifiedAccess>]
type GPUStoreOp =
    | [<CompiledName "store">] Store
    | [<CompiledName "discard">] Discard

/// Plane of a depth/stencil texture selected for a texture view.
[<StringEnum; RequireQualifiedAccess>]
type GPUTextureAspect =
    | [<CompiledName "all">] All
    | [<CompiledName "stencil-only">] StencilOnly
    | [<CompiledName "depth-only">] DepthOnly

/// Dimensionality of a GPUTexture.
[<StringEnum; RequireQualifiedAccess>]
type GPUTextureDimension =
    | [<CompiledName "1d">] Dim1D
    | [<CompiledName "2d">] Dim2D
    | [<CompiledName "3d">] Dim3D

/// Pixel format of a GPUTexture (WebGPU spec format strings).
[<StringEnum; RequireQualifiedAccess>]
type GPUTextureFormat =
    // 8-bit channel formats
    | [<CompiledName "r8unorm">] R8Unorm
    | [<CompiledName "r8snorm">] R8Snorm
    | [<CompiledName "r8uint">] R8Uint
    | [<CompiledName "r8sint">] R8Sint
    // 16-bit channel formats
    | [<CompiledName "r16unorm">] R16Unorm
    | [<CompiledName "r16snorm">] R16Snorm
    | [<CompiledName "r16uint">] R16Uint
    | [<CompiledName "r16sint">] R16Sint
    | [<CompiledName "r16float">] R16Float
    | [<CompiledName "rg8unorm">] Rg8Unorm
    | [<CompiledName "rg8snorm">] Rg8Snorm
    | [<CompiledName "rg8uint">] Rg8Uint
    | [<CompiledName "rg8sint">] Rg8Sint
    // 32-bit channel formats
    | [<CompiledName "r32uint">] R32Uint
    | [<CompiledName "r32sint">] R32Sint
    | [<CompiledName "r32float">] R32Float
    | [<CompiledName "rg16unorm">] Rg16Unorm
    | [<CompiledName "rg16snorm">] Rg16Snorm
    | [<CompiledName "rg16uint">] Rg16Uint
    | [<CompiledName "rg16sint">] Rg16Sint
    | [<CompiledName "rg16float">] Rg16Float
    | [<CompiledName "rgba8unorm">] Rgba8Unorm
    | [<CompiledName "rgba8unorm-srgb">] Rgba8UnormSrgb
    | [<CompiledName "rgba8snorm">] Rgba8Snorm
    | [<CompiledName "rgba8uint">] Rgba8Uint
    | [<CompiledName "rgba8sint">] Rgba8Sint
    | [<CompiledName "bgra8unorm">] Bgra8Unorm
    | [<CompiledName "bgra8unorm-srgb">] Bgra8UnormSrgb
    // Packed 32-bit formats
    | [<CompiledName "rgb9e5ufloat">] Rgb9e5Ufloat
    | [<CompiledName "rgb10a2uint">] Rgb10a2Uint
    | [<CompiledName "rgb10a2unorm">] Rgb10a2Unorm
    | [<CompiledName "rg11b10ufloat">] Rg11b10Ufloat
    // 64-bit channel formats
    | [<CompiledName "rg32uint">] Rg32Uint
    | [<CompiledName "rg32sint">] Rg32Sint
    | [<CompiledName "rg32float">] Rg32Float
    | [<CompiledName "rgba16unorm">] Rgba16Unorm
    | [<CompiledName "rgba16snorm">] Rgba16Snorm
    | [<CompiledName "rgba16uint">] Rgba16Uint
    | [<CompiledName "rgba16sint">] Rgba16Sint
    | [<CompiledName "rgba16float">] Rgba16Float
    // 128-bit channel formats
    | [<CompiledName "rgba32uint">] Rgba32Uint
    | [<CompiledName "rgba32sint">] Rgba32Sint
    | [<CompiledName "rgba32float">] Rgba32Float
    // Depth/stencil formats
    | [<CompiledName "stencil8">] Stencil8
    | [<CompiledName "depth16unorm">] Depth16Unorm
    | [<CompiledName "depth24plus">] Depth24plus
    | [<CompiledName "depth24plus-stencil8">] Depth24plusStencil8
    | [<CompiledName "depth32float">] Depth32Float
    | [<CompiledName "depth32float-stencil8">] Depth32FloatStencil8
    // BC compressed formats
    | [<CompiledName "bc1-rgba-unorm">] Bc1RgbaUnorm
    | [<CompiledName "bc1-rgba-unorm-srgb">] Bc1RgbaUnormSrgb
    | [<CompiledName "bc2-rgba-unorm">] Bc2RgbaUnorm
    | [<CompiledName "bc2-rgba-unorm-srgb">] Bc2RgbaUnormSrgb
    | [<CompiledName "bc3-rgba-unorm">] Bc3RgbaUnorm
    | [<CompiledName "bc3-rgba-unorm-srgb">] Bc3RgbaUnormSrgb
    | [<CompiledName "bc4-r-unorm">] Bc4RUnorm
    | [<CompiledName "bc4-r-snorm">] Bc4RSnorm
    | [<CompiledName "bc5-rg-unorm">] Bc5RgUnorm
    | [<CompiledName "bc5-rg-snorm">] Bc5RgSnorm
    | [<CompiledName "bc6h-rgb-ufloat">] Bc6hRgbUfloat
    | [<CompiledName "bc6h-rgb-float">] Bc6hRgbFloat
    | [<CompiledName "bc7-rgba-unorm">] Bc7RgbaUnorm
    | [<CompiledName "bc7-rgba-unorm-srgb">] Bc7RgbaUnormSrgb
    // ETC2/EAC compressed formats
    | [<CompiledName "etc2-rgb8unorm">] Etc2Rgb8Unorm
    | [<CompiledName "etc2-rgb8unorm-srgb">] Etc2Rgb8UnormSrgb
    | [<CompiledName "etc2-rgb8a1unorm">] Etc2Rgb8a1Unorm
    | [<CompiledName "etc2-rgb8a1unorm-srgb">] Etc2Rgb8a1UnormSrgb
    | [<CompiledName "etc2-rgba8unorm">] Etc2Rgba8Unorm
    | [<CompiledName "etc2-rgba8unorm-srgb">] Etc2Rgba8UnormSrgb
    | [<CompiledName "eac-r11unorm">] EacR11Unorm
    | [<CompiledName "eac-r11snorm">] EacR11Snorm
    | [<CompiledName "eac-rg11unorm">] EacRg11Unorm
    | [<CompiledName "eac-rg11snorm">] EacRg11Snorm
    // ASTC compressed formats
    | [<CompiledName "astc-4x4-unorm">] Astc4x4Unorm
    | [<CompiledName "astc-4x4-unorm-srgb">] Astc4x4UnormSrgb
    | [<CompiledName "astc-5x4-unorm">] Astc5x4Unorm
    | [<CompiledName "astc-5x4-unorm-srgb">] Astc5x4UnormSrgb
    | [<CompiledName "astc-5x5-unorm">] Astc5x5Unorm
    | [<CompiledName "astc-5x5-unorm-srgb">] Astc5x5UnormSrgb
    | [<CompiledName "astc-6x5-unorm">] Astc6x5Unorm
    | [<CompiledName "astc-6x5-unorm-srgb">] Astc6x5UnormSrgb
    | [<CompiledName "astc-6x6-unorm">] Astc6x6Unorm
    | [<CompiledName "astc-6x6-unorm-srgb">] Astc6x6UnormSrgb
    | [<CompiledName "astc-8x5-unorm">] Astc8x5Unorm
    | [<CompiledName "astc-8x5-unorm-srgb">] Astc8x5UnormSrgb
    | [<CompiledName "astc-8x6-unorm">] Astc8x6Unorm
    | [<CompiledName "astc-8x6-unorm-srgb">] Astc8x6UnormSrgb
    | [<CompiledName "astc-8x8-unorm">] Astc8x8Unorm
    | [<CompiledName "astc-8x8-unorm-srgb">] Astc8x8UnormSrgb
    | [<CompiledName "astc-10x5-unorm">] Astc10x5Unorm
    | [<CompiledName "astc-10x5-unorm-srgb">] Astc10x5UnormSrgb
    | [<CompiledName "astc-10x6-unorm">] Astc10x6Unorm
    | [<CompiledName "astc-10x6-unorm-srgb">] Astc10x6UnormSrgb
    | [<CompiledName "astc-10x8-unorm">] Astc10x8Unorm
    | [<CompiledName "astc-10x8-unorm-srgb">] Astc10x8UnormSrgb
    | [<CompiledName "astc-10x10-unorm">] Astc10x10Unorm
    | [<CompiledName "astc-10x10-unorm-srgb">] Astc10x10UnormSrgb
    | [<CompiledName "astc-12x10-unorm">] Astc12x10Unorm
    | [<CompiledName "astc-12x10-unorm-srgb">] Astc12x10UnormSrgb
    | [<CompiledName "astc-12x12-unorm">] Astc12x12Unorm
    | [<CompiledName "astc-12x12-unorm-srgb">] Astc12x12UnormSrgb

/// Interpretation of texel components by the shader sampling model.
[<StringEnum; RequireQualifiedAccess>]
type GPUTextureSampleType =
    | [<CompiledName "float">] Float
    | [<CompiledName "unfilterable-float">] UnfilterableFloat
    | [<CompiledName "depth">] Depth
    | [<CompiledName "sint">] Sint
    | [<CompiledName "uint">] Uint

/// Dimensionality of a texture view as seen by shaders.
[<StringEnum; RequireQualifiedAccess>]
type GPUTextureViewDimension =
    | [<CompiledName "1d">] Dim1D
    | [<CompiledName "2d">] Dim2D
    | [<CompiledName "2d-array">] Dim2DArray
    | [<CompiledName "cube">] Cube
    | [<CompiledName "cube-array">] CubeArray
    | [<CompiledName "3d">] Dim3D

/// Component type and layout of a vertex attribute.
[<StringEnum; RequireQualifiedAccess>]
type GPUVertexFormat =
    | [<CompiledName "uint8">] Uint8
    | [<CompiledName "uint8x2">] Uint8x2
    | [<CompiledName "uint8x4">] Uint8x4
    | [<CompiledName "sint8">] Sint8
    | [<CompiledName "sint8x2">] Sint8x2
    | [<CompiledName "sint8x4">] Sint8x4
    | [<CompiledName "unorm8">] Unorm8
    | [<CompiledName "unorm8x2">] Unorm8x2
    | [<CompiledName "unorm8x4">] Unorm8x4
    | [<CompiledName "snorm8">] Snorm8
    | [<CompiledName "snorm8x2">] Snorm8x2
    | [<CompiledName "snorm8x4">] Snorm8x4
    | [<CompiledName "uint16">] Uint16
    | [<CompiledName "uint16x2">] Uint16x2
    | [<CompiledName "uint16x4">] Uint16x4
    | [<CompiledName "sint16">] Sint16
    | [<CompiledName "sint16x2">] Sint16x2
    | [<CompiledName "sint16x4">] Sint16x4
    | [<CompiledName "unorm16">] Unorm16
    | [<CompiledName "unorm16x2">] Unorm16x2
    | [<CompiledName "unorm16x4">] Unorm16x4
    | [<CompiledName "snorm16">] Snorm16
    | [<CompiledName "snorm16x2">] Snorm16x2
    | [<CompiledName "snorm16x4">] Snorm16x4
    | [<CompiledName "float16">] Float16
    | [<CompiledName "float16x2">] Float16x2
    | [<CompiledName "float16x4">] Float16x4
    | [<CompiledName "float32">] Float32
    | [<CompiledName "float32x2">] Float32x2
    | [<CompiledName "float32x3">] Float32x3
    | [<CompiledName "float32x4">] Float32x4
    | [<CompiledName "uint32">] Uint32
    | [<CompiledName "uint32x2">] Uint32x2
    | [<CompiledName "uint32x3">] Uint32x3
    | [<CompiledName "uint32x4">] Uint32x4
    | [<CompiledName "sint32">] Sint32
    | [<CompiledName "sint32x2">] Sint32x2
    | [<CompiledName "sint32x3">] Sint32x3
    | [<CompiledName "sint32x4">] Sint32x4
    | [<CompiledName "unorm10-10-10-2">] Unorm10_10_10_2
    | [<CompiledName "unorm8x4-bgra">] Unorm8x4Bgra
    | [<CompiledName "snorm10-10-10-2">] Snorm10_10_10_2

/// Granularity at which vertex attributes advance between invocations.
[<StringEnum; RequireQualifiedAccess>]
type GPUVertexStepMode =
    | [<CompiledName "vertex">] Vertex
    | [<CompiledName "instance">] Instance
