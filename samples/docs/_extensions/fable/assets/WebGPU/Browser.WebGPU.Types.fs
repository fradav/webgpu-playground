namespace rec Browser.Types

// Merged dictionary and object interfaces for WebGPU.
// A single file is required: forward references between these types are cyclic,
// and this is handled by the recursive namespace scope (which does not span files).

open Fable.Core
open Fable.Core.JS

type GPUIndex32 = float
/// uint32 size value (counts, byte sizes clamped to 32 bits).
type GPUSize32 = float
/// uint64 size value (byte offsets and sizes).
type GPUSize64 = float

// ---------------------------------------------------------------------------
// DOM placeholder types not yet provided by Fable.Browser packages.
// ---------------------------------------------------------------------------

/// Placeholder for the DOM ImageBitmap type (not yet in Fable.Browser).
[<AllowNullLiteral; Global>]
type ImageBitmap =
    abstract width: float with get
    abstract height: float with get
    abstract close: unit -> unit

/// Placeholder for the DOM OffscreenCanvas type (not yet in Fable.Browser).
[<AllowNullLiteral; Global>]
type OffscreenCanvas =
    abstract width: int with get, set
    abstract height: int with get, set
    abstract getContext: contextId: string * ?contextAttributes: obj -> obj
    abstract transferToImageBitmap: unit -> ImageBitmap

/// Placeholder for the WebCodecs VideoFrame type (not yet in Fable.Browser).
[<AllowNullLiteral; Global>]
type VideoFrame =
    abstract width: float with get
    abstract height: float with get
    abstract timestamp: float with get
    abstract close: unit -> unit

// ---------------------------------------------------------------------------
// Union aliases (specs encode these as TypeScript union types).
// ---------------------------------------------------------------------------

/// Texel color: either an array of 4 floats or a [GPUColorDict].
type GPUColor = U2<float[], GPUColorDict>
/// 3D extent: either an array of 3 integers or a [GPUExtent3DDict].
type GPUExtent3D = U2<GPUIntegerCoordinate[], GPUExtent3DDict>
/// 2D origin: either an array of 2 integers or a [GPUOrigin2DDict].
type GPUOrigin2D = U2<GPUIntegerCoordinate[], GPUOrigin2DDict>
/// 3D origin: either an array of 3 integers or a [GPUOrigin3DDict].
type GPUOrigin3D = U2<GPUIntegerCoordinate[], GPUOrigin3DDict>
/// Buffer source that may also be a SharedArrayBuffer (typedef maps to U3<ArrayBuffer, ArrayBufferView, obj>).
type GPUAllowSharedBufferSource = U3<ArrayBuffer, ArrayBufferView, obj>
/// Resource bindable in a bind group entry: sampler, texture, texture view, buffer, buffer binding, or external texture.
type GPUBindingResource = U6<GPUSampler, GPUTexture, GPUTextureView, GPUBuffer, GPUBufferBinding, GPUExternalTexture>
/// Image source accepted by copyExternalImageToTexture; a VideoFrame also passes through the trailing obj slot.
type GPUCopyExternalImageSource = U6<ImageBitmap, ImageData, HTMLImageElement, HTMLVideoElement, OffscreenCanvas, obj>

// ---------------------------------------------------------------------------
// Deprecated GPUImage* aliases from @webgpu/types (kept for compatibility).
// ---------------------------------------------------------------------------

/// Deprecated: use [GPUTexelCopyBufferLayout].
type GPUImageDataLayout = GPUTexelCopyBufferLayout
/// Deprecated: use [GPUTexelCopyBufferInfo].
type GPUImageCopyBuffer = GPUTexelCopyBufferInfo
/// Deprecated: use [GPUTexelCopyTextureInfo].
type GPUImageCopyTexture = GPUTexelCopyTextureInfo
/// Deprecated: use [GPUCopyExternalImageDestInfo].
type GPUImageCopyTextureTagged = GPUCopyExternalImageDestInfo
/// Deprecated: use [GPUCopyExternalImageSourceInfo].
type GPUImageCopyExternalImage = GPUCopyExternalImageSourceInfo
/// Deprecated: use [GPUCopyExternalImageSource].
type GPUImageCopyExternalImageSource = GPUCopyExternalImageSource

// ---------------------------------------------------------------------------
// Descriptor / dictionary interfaces (@webgpu/types dicts).
// Inherited members are flattened into each interface; JS dictionaries are
// built as plain objects, so interface inheritance would not survive emit.
// ---------------------------------------------------------------------------

/// Descriptor for [GPUBindGroup::createBindGroup].
type [<AllowNullLiteral>] GPUBindGroupDescriptor =
    /// Initial label of the bind group.
    abstract label: string option with get, set
    /// The [GPUBindGroupLayout] the entries of this bind group conform to.
    abstract layout: GPUBindGroupLayout with get, set
    ///Entries describing the resources exposed to the shader for each binding of the layout.
    abstract entries: ResizeArray<GPUBindGroupEntry> with get, set

/// One resource binding within a bind group.
type [<AllowNullLiteral>] GPUBindGroupEntry =
    /// Unique binding identifier, matching a [GPUBindGroupLayoutEntry] binding and a @binding attribute in the shader module.
    abstract binding: GPUIndex32 with get, set
    /// The resource to bind (sampler, texture, texture view, buffer, buffer binding, or external texture).
    abstract resource: GPUBindingResource with get, set

/// Descriptor for [GPUBindGroupLayout::createBindGroupLayout].
type [<AllowNullLiteral>] GPUBindGroupLayoutDescriptor =
    /// Initial label of the bind group layout.
    abstract label: string option with get, set
    /// Entries describing the shader resource bindings for a bind group.
    abstract entries: ResizeArray<GPUBindGroupLayoutEntry> with get, set

/// One shader resource binding slot in a bind group layout.
type [<AllowNullLiteral>] GPUBindGroupLayoutEntry =
    /// Unique binding identifier, matching a [GPUBindGroupEntry] binding and a @binding attribute in the shader module.
    abstract binding: GPUIndex32 with get, set
    /// Bitset of [GPUShaderStage] flags; each set bit makes the resource accessible from that stage.
    abstract visibility: GPUShaderStageFlags with get, set
    /// Buffer binding options; exactly one of buffer/sampler/texture/storageTexture/externalTexture must be set.
    abstract buffer: GPUBufferBindingLayout option with get, set
    /// Sampler binding options; exactly one of buffer/sampler/texture/storageTexture/externalTexture must be set.
    abstract sampler: GPUSamplerBindingLayout option with get, set
    /// Texture binding options; exactly one of buffer/sampler/texture/storageTexture/externalTexture must be set.
    abstract texture: GPUTextureBindingLayout option with get, set
    /// Storage texture binding options; exactly one of buffer/sampler/texture/storageTexture/externalTexture must be set.
    abstract storageTexture: GPUStorageTextureBindingLayout option with get, set
    /// External texture binding options; exactly one of buffer/sampler/texture/storageTexture/externalTexture must be set.
    abstract externalTexture: GPUExternalTextureBindingLayout option with get, set

/// Blend state for one color component of a render target.
type [<AllowNullLiteral>] GPUBlendComponent =
    /// [GPUBlendOperation] used to combine source and destination values. Defaults to `add`.
    abstract operation: GPUBlendOperation option with get, set
    /// [GPUBlendFactor] applied to the fragment shader (source) values. Defaults to `one`.
    abstract srcFactor: GPUBlendFactor option with get, set
    /// [GPUBlendFactor] applied to the render target (destination) values. Defaults to `zero`.
    abstract dstFactor: GPUBlendFactor option with get, set

/// Blend state of a render target: color channels plus alpha channel.
type [<AllowNullLiteral>] GPUBlendState =
    /// Blending behavior for the color channels.
    abstract color: GPUBlendComponent with get, set
    /// Blending behavior for the alpha channel.
    abstract alpha: GPUBlendComponent with get, set

/// A range of a [GPUBuffer] exposed to the shader through a bind group.
type [<AllowNullLiteral>] GPUBufferBinding =
    /// The [GPUBuffer] to bind.
    abstract buffer: GPUBuffer with get, set
    /// Byte offset from the start of the buffer. Defaults to `0`.
    abstract offset: GPUSize64 option with get, set
    /// Byte size of the binding; defaults to the rest of the buffer from `offset`.
    abstract size: GPUSize64 option with get, set

/// Binding layout options for buffers bound to this slot.
type [<AllowNullLiteral>] GPUBufferBindingLayout =
    /// Type required for buffers bound to this binding (not set on uniform-only layouts in early drafts). Defaults to non-dynamic.
    abstract ``type``: GPUBufferBindingType option with get, set
    /// Whether this binding requires a dynamic offset. Defaults to `false`.
    abstract hasDynamicOffset: bool option with get, set
    /// Minimum binding size used for validation at draw/dispatch time; `0` disables the check.
    abstract minBindingSize: GPUSize64 option with get, set

/// Descriptor for [GPUDevice::createBuffer].
type [<AllowNullLiteral>] GPUBufferDescriptor =
    /// Initial label of the buffer.
    abstract label: string option with get, set
    /// Size of the buffer in bytes.
    abstract size: GPUSize64 with get, set
    /// Allowed usages for the buffer.
    abstract usage: GPUBufferUsageFlags with get, set
    /// Create the buffer already mapped so [GPUBuffer::getMappedRange] can be called immediately, useful to set initial data.
    abstract mappedAtCreation: bool option with get, set

/// Configuration of the canvas context returned by [GPUCanvasContext::configure].
type [<AllowNullLiteral>] GPUCanvasConfiguration =
    /// Device that textures returned by [GPUCanvasContext::getCurrentTexture] are compatible with.
    abstract device: GPUDevice with get, set
    /// Format of textures returned by [GPUCanvasContext::getCurrentTexture]; must be a supported context format.
    abstract format: GPUTextureFormat with get, set
    /// Usage of textures returned by [GPUCanvasContext::getCurrentTexture]; defaults to `render-attachment` but must be included explicitly when set.
    abstract usage: GPUTextureUsageFlags option with get, set
    /// Formats that views created from current textures may use. Defaults to `[format]`.
    abstract viewFormats: ResizeArray<GPUTextureFormat> option with get, set
    /// Color space values written into current textures are displayed with (a PREDEFINED_COLOR_SPACE DOM string).
    abstract colorSpace: string option with get, set
    /// How current textures are tone mapped. Feature-detected: user agents without HDR support should not expose this member.
    abstract toneMapping: GPUCanvasToneMapping option with get, set
    /// Effect alpha values have when current textures are read, displayed, or used as an image source. Defaults to `opaque`.
    abstract alphaMode: GPUCanvasAlphaMode option with get, set

/// Runtime-completed view of a configured canvas context: fields optional in [GPUCanvasConfiguration] are always present here.
type GPUCanvasConfigurationOut = GPUCanvasConfiguration

/// Tone mapping applied to canvas-context textures.
type [<AllowNullLiteral>] GPUCanvasToneMapping =
    /// Tone mapping mode to apply. Defaults to `standard`.
    abstract mode: GPUCanvasToneMappingMode option with get, set

/// RGBA color with four float components.
type [<AllowNullLiteral>] GPUColorDict =
    /// Red channel value.
    abstract r: float with get, set
    /// Green channel value.
    abstract g: float with get, set
    /// Blue channel value.
    abstract b: float with get, set
    /// Alpha channel value.
    abstract a: float with get, set

/// Fragment output state for one color attachment of a render pipeline.
type [<AllowNullLiteral>] GPUColorTargetState =
    /// [GPUTextureFormat] of this target; the pipeline is only compatible with passes using a view of this format.
    abstract format: GPUTextureFormat with get, set
    /// Blending behavior for this target; when not set, blending is disabled.
    abstract blend: GPUBlendState option with get, set
    /// Bitmask of channels written when drawing to this target. Defaults to all channels (`all`).
    abstract writeMask: GPUColorWriteFlags option with get, set

/// Descriptor for [GPUDevice::createCommandBuffer]; carries only a label.
type GPUCommandBufferDescriptor = GPUObjectDescriptorBase

/// Descriptor for [GPUDevice::createCommandEncoder]; carries only a label.
type GPUCommandEncoderDescriptor = GPUObjectDescriptorBase

/// Descriptor for [GPUCommandEncoder::beginComputePass].
type [<AllowNullLiteral>] GPUComputePassDescriptor =
    /// Initial label of the compute pass.
    abstract label: string option with get, set
    /// Timestamp values written for this pass and where to write them.
    abstract timestampWrites: GPUComputePassTimestampWrites option with get, set

/// Where timestamp query results of a compute pass are written.
type [<AllowNullLiteral>] GPUComputePassTimestampWrites =
    /// Timestamp [GPUQuerySet] the results are written to.
    abstract querySet: GPUQuerySet with get, set
    /// Query index receiving the timestamp at the start of the pass.
    abstract beginningOfPassWriteIndex: GPUSize32 option with get, set
    /// Query index receiving the timestamp at the end of the pass.
    abstract endOfPassWriteIndex: GPUSize32 option with get, set

/// Descriptor for [GPUDevice::createComputePipeline].
type [<AllowNullLiteral>] GPUComputePipelineDescriptor =
    /// Initial label of the pipeline.
    abstract label: string option with get, set
    /// [GPUPipelineLayout] for this pipeline, or `auto` to derive it automatically (then it cannot be shared with other pipelines).
    abstract layout: U2<GPUPipelineLayout, GPUAutoLayoutMode> with get, set
    /// Compute shader entry point of the pipeline.
    abstract compute: GPUProgrammableStage with get, set

/// Destination description for copying external images into a texture.
type [<AllowNullLiteral>] GPUCopyExternalImageDestInfo =
    /// Texture to copy the external image into.
    abstract texture: GPUTexture with get, set
    /// Mip-map level to copy into. Defaults to `0`.
    abstract mipLevel: GPUIntegerCoordinate option with get, set
    /// Minimum corner of the destination sub-region; together with copySize defines the full region.
    abstract origin: GPUOrigin3D option with get, set
    /// Texture aspects to copy into. Defaults to `all`.
    abstract aspect: GPUTextureAspect option with get, set
    /// Color space and encoding of the destination data; may write values outside [0, 1] when the format allows, otherwise clamped. Elided when it matches the source.
    abstract colorSpace: string option with get, set
    /// Whether written RGB channels are premultiplied by alpha; when it matches the source, conversion may be elided.
    abstract premultipliedAlpha: bool option with get, set

/// Source description passed to [GPUQueue::copyExternalImageToTexture].
type [<AllowNullLiteral>] GPUCopyExternalImageSourceInfo =
    /// The image source (bitmap, image, video, canvas, or external image); data is captured when the copy is issued.
    abstract source: GPUCopyExternalImageSource with get, set
    /// Minimum (top-left) corner of the source sub-region; together with copySize defines the full region.
    abstract origin: GPUOrigin2D option with get, set
    /// Set to `true` to flip the copy vertically; the origin stays relative to the top-left corner.
    abstract flipY: bool option with get, set

/// Depth-stencil state of a render pipeline.
type [<AllowNullLiteral>] GPUDepthStencilState =
    /// Format of the depth-stencil attachment the pipeline is compatible with.
    abstract format: GPUTextureFormat with get, set
    /// Whether the pipeline may modify depth values of the attachment.
    abstract depthWriteEnabled: bool option with get, set
    /// Comparison used to test fragment depths against attachment depth values.
    abstract depthCompare: GPUCompareFunction option with get, set
    /// Stencil comparison and operations for front-facing primitives.
    abstract stencilFront: GPUStencilFaceState option with get, set
    /// Stencil comparison and operations for back-facing primitives.
    abstract stencilBack: GPUStencilFaceState option with get, set
    /// Bitmask of stencil bits read during comparison tests. Defaults to all bits.
    abstract stencilReadMask: GPUStencilValue option with get, set
    /// Bitmask of stencil bits written during stencil operations. Defaults to all bits.
    abstract stencilWriteMask: GPUStencilValue option with get, set
    /// Constant depth bias added to each fragment.
    abstract depthBias: GPUDepthBias option with get, set
    /// Depth bias scaling with the fragment's slope.
    abstract depthBiasSlopeScale: float option with get, set
    /// Maximum depth bias of a fragment.
    abstract depthBiasClamp: float option with get, set

/// Descriptor for [GPUAdapter::requestDevice].
type [<AllowNullLiteral>] GPUDeviceDescriptor =
    /// Initial label of the device.
    abstract label: string option with get, set
    /// Features required by the request; fails if the adapter cannot provide exactly this set.
    abstract requiredFeatures: ResizeArray<GPUFeatureName> option with get, set
    /// Limits required by the request; each non-`undefined` key must name a supported limit (spec Record object).
    abstract requiredLimits: obj option with get, set
    /// Descriptor for the device's default queue.
    abstract defaultQueue: GPUQueueDescriptor option with get, set

/// Width/height/depth-or-layer-count of a 3D extent.
type [<AllowNullLiteral>] GPUExtent3DDict =
    /// Width of the extent.
    abstract width: GPUIntegerCoordinate with get, set
    /// Height of the extent. Defaults to `1`.
    abstract height: GPUIntegerCoordinate option with get, set
    /// Depth of the extent for 3D textures, or the number of array layers for 2D textures. Defaults to `1`.
    abstract depthOrArrayLayers: GPUIntegerCoordinate option with get, set

/// Binding layout options for external textures; declares no members (may be an empty object).
[<AllowNullLiteral>]
type GPUExternalTextureBindingLayout =
    interface end

/// Descriptor for importing an external video/frame source as a texture.
type [<AllowNullLiteral>] GPUExternalTextureDescriptor =
    /// Initial label of the external texture.
    abstract label: string option with get, set
    /// Video source to import from (an HTMLVideoElement or a WebCodecs VideoFrame).
    abstract source: U2<HTMLVideoElement, VideoFrame> with get, set
    /// Color space the source contents are converted into when reading (a PREDEFINED_COLOR_SPACE DOM string).
    abstract colorSpace: string option with get, set

/// Fragment shader output state of a render pipeline.
type [<AllowNullLiteral>] GPUFragmentState =
    /// [GPUShaderModule] with the fragment shader code executed by this stage.
    abstract ``module``: GPUShaderModule with get, set
    /// Name of the entry point function; when omitted the spec's "get the entry point" rules apply.
    abstract entryPoint: string option with get, set
    /// Values of pipeline-overridable constants keyed by constant identifier (a Record object; failed conversion yields a validation error).
    abstract constants: obj option with get, set
    /// Formats and behaviors of the color targets this pipeline writes to; entries may be null at runtime.
    abstract targets: ResizeArray<GPUColorTargetState> with get, set

/// Multisampling state of a render pipeline.
type [<AllowNullLiteral>] GPUMultisampleState =
    /// Samples per pixel; the pipeline only matches attachments with the same sample count.
    abstract count: GPUSize32 option with get, set
    /// Mask determining which samples are written to. Defaults to all samples.
    abstract mask: GPUSampleMask option with get, set
    /// When `true`, fragment alpha generates the sample coverage mask.
    abstract alphaToCoverageEnabled: bool option with get, set

/// Base descriptor carrying only an optional label for WebGPU objects.
type [<AllowNullLiteral>] GPUObjectDescriptorBase =
    /// Initial label of the object.
    abstract label: string option with get, set

/// (x, y) origin of a 2D sub-region.
type [<AllowNullLiteral>] GPUOrigin2DDict =
    /// X coordinate; defaults to `0`.
    abstract x: GPUIntegerCoordinate option with get, set
    /// Y coordinate; defaults to `0`.
    abstract y: GPUIntegerCoordinate option with get, set

/// (x, y, z) origin of a 3D sub-region.
type [<AllowNullLiteral>] GPUOrigin3DDict =
    /// X coordinate; defaults to `0`.
    abstract x: GPUIntegerCoordinate option with get, set
    /// Y coordinate; defaults to `0`.
    abstract y: GPUIntegerCoordinate option with get, set
    /// Z coordinate; defaults to `0`.
    abstract z: GPUIntegerCoordinate option with get, set

/// Base descriptor shared by pipeline creation: label plus layout.
type [<AllowNullLiteral>] GPUPipelineDescriptorBase =
    /// Initial label of the pipeline.
    abstract label: string option with get, set
    /// [GPUPipelineLayout] for this pipeline, or `auto` to derive it automatically (then it cannot be shared with other pipelines).
    abstract layout: U2<GPUPipelineLayout, GPUAutoLayoutMode> with get, set

/// Initialization object for the [GPUPipelineError] constructor.
type [<AllowNullLiteral>] GPUPipelineErrorInit =
    /// Why pipeline creation failed (one of the [GPUPipelineErrorReason] values).
    abstract reason: GPUPipelineErrorReason with get, set

/// Descriptor for [GPUDevice::createPipelineLayout].
type [<AllowNullLiteral>] GPUPipelineLayoutDescriptor =
    /// Initial label of the pipeline layout.
    abstract label: string option with get, set
    /// Optional [GPUBindGroupLayout]s the pipeline will use; element N corresponds to @group(N) in the shader (entries may be null at runtime).
    abstract bindGroupLayouts: ResizeArray<GPUBindGroupLayout> with get, set
    /// Size in bytes of the immediate data range used by the pipeline.
    abstract immediateSize: GPUSize32 option with get, set

/// Primitive assembly state of a render pipeline.
type [<AllowNullLiteral>] GPUPrimitiveState =
    /// Type of primitive constructed from vertex inputs. Defaults to `list-list` triangle topology value `triangle-list`.
    abstract topology: GPUPrimitiveTopology option with get, set
    /// Index buffer format and restart value for strip topologies; required for indexed draws with strip topologies, forbidden otherwise.
    abstract stripIndexFormat: GPUIndexFormat option with get, set
    /// Which polygons are considered front-facing. Defaults to `counter-clockwise`.
    abstract frontFace: GPUFrontFace option with get, set
    /// Which polygon orientation is culled, if any. Defaults to `none`.
    abstract cullMode: GPUCullMode option with get, set
    /// When `true`, depth clipping is disabled; requires the `depth-clip-control` feature.
    abstract unclippedDepth: bool option with get, set

/// One programmable stage of a pipeline: module, entry point, and constant overrides.
type [<AllowNullLiteral>] GPUProgrammableStage =
    /// [GPUShaderModule] whose code this stage executes.
    abstract ``module``: GPUShaderModule with get, set
    /// Entry point function name; when omitted the spec's "get the entry point" rules apply.
    abstract entryPoint: string option with get, set
    /// Values of pipeline-overridable constants keyed by constant identifier (a Record object; failed conversion yields a validation error).
    abstract constants: obj option with get, set

/// Descriptor for [GPUDevice::createQuerySet].
type [<AllowNullLiteral>] GPUQuerySetDescriptor =
    /// Initial label of the query set.
    abstract label: string option with get, set
    /// Type of queries managed by the query set.
    abstract ``type``: GPUQueryType with get, set
    /// Number of queries managed by the query set.
    abstract count: GPUSize32 with get, set

/// Descriptor for [GPUDevice::createQueue]; carries only a label.
type GPUQueueDescriptor = GPUObjectDescriptorBase

/// Descriptor for [GPUDevice::createRenderBundle]; carries only a label.
type GPURenderBundleDescriptor = GPUObjectDescriptorBase

/// Descriptor for [GPUDevice::createRenderBundleEncoder] / [GPURenderBundleEncoder].
type [<AllowNullLiteral>] GPURenderBundleEncoderDescriptor =
    /// Initial label of the render bundle encoder.
    abstract label: string option with get, set
    /// Formats of the color attachments for the bundle; entries may be null at runtime.
    abstract colorFormats: ResizeArray<GPUTextureFormat> with get, set
    /// Format of the depth-stencil attachment for the bundle.
    abstract depthStencilFormat: GPUTextureFormat option with get, set
    /// Samples per pixel of the attachments. Defaults to `1`.
    abstract sampleCount: GPUSize32 option with get, set
    /// Bundle does not modify the depth component of any pass it executes in (read-only depth-stencil).
    abstract depthReadOnly: bool option with get, set
    /// Bundle does not modify the stencil component of any pass it executes in (read-only depth-stencil).
    abstract stencilReadOnly: bool option with get, set

/// One color attachment of a render pass.
type [<AllowNullLiteral>] GPURenderPassColorAttachment =
    /// Texture subresource written to for this attachment (a [GPUTexture] or [GPUTextureView]).
    abstract view: U2<GPUTexture, GPUTextureView> with get, set
    /// Depth slice written to when the view is a 3D texture.
    abstract depthSlice: GPUIntegerCoordinate option with get, set
    /// Resolved output when the view is multisampled (a [GPUTexture] or [GPUTextureView]); required for multisampled views.
    abstract resolveTarget: U2<GPUTexture, GPUTextureView> option with get, set
    /// Value the view is cleared to before the pass, defaulting to `{r: 0, g: 0, b: 0, a: 0}`; ignored unless loadOp is `clear`.
    abstract clearValue: GPUColor option with get, set
    /// Load operation performed on the view before the pass; prefer `clear` where possible.
    abstract loadOp: GPULoadOp with get, set
    /// Store operation performed on the view after the pass.
    abstract storeOp: GPUStoreOp with get, set

/// Depth-stencil attachment of a render pass.
type [<AllowNullLiteral>] GPURenderPassDepthStencilAttachment =
    /// Texture subresource written to and read from for this attachment (a [GPUTexture] or [GPUTextureView]).
    abstract view: U2<GPUTexture, GPUTextureView> with get, set
    /// Depth value cleared to before the pass, within [0, 1]; ignored unless depthLoadOp is `clear`.
    abstract depthClearValue: float option with get, set
    /// Load operation on the depth component before the pass; prefer `clear` where possible.
    abstract depthLoadOp: GPULoadOp option with get, set
    /// Store operation on the depth component after the pass.
    abstract depthStoreOp: GPUStoreOp option with get, set
    /// Depth component is only read, never written, during the pass.
    abstract depthReadOnly: bool option with get, set
    /// Stencil value cleared to before the pass, truncated to the stencil aspect's width; ignored unless stencilLoadOp is `clear`.
    abstract stencilClearValue: GPUStencilValue option with get, set
    /// Load operation on the stencil component before the pass; prefer `clear` where possible.
    abstract stencilLoadOp: GPULoadOp option with get, set
    /// Store operation on the stencil component after the pass.
    abstract stencilStoreOp: GPUStoreOp option with get, set
    /// Stencil component is only read, never written, during the pass.
    abstract stencilReadOnly: bool option with get, set

/// Descriptor for [GPUCommandEncoder::beginRenderPass].
type [<AllowNullLiteral>] GPURenderPassDescriptor =
    /// Initial label of the render pass.
    abstract label: string option with get, set
    /// Color attachments written to during the pass; no attachment may alias another or any resource used in the pass (entries may be null at runtime).
    abstract colorAttachments: ResizeArray<GPURenderPassColorAttachment> with get, set
    /// Depth-stencil attachment written to and tested against during the pass; must not alias other resources.
    abstract depthStencilAttachment: GPURenderPassDepthStencilAttachment option with get, set
    /// Query set storing this pass's occlusion query results.
    abstract occlusionQuerySet: GPUQuerySet option with get, set
    /// Timestamp values written for this pass and where to write them.
    abstract timestampWrites: GPURenderPassTimestampWrites option with get, set
    /// Expected maximum number of draw calls, used by implementations to size pre-pass work; keep the default unless more draws are known.
    abstract maxDrawCount: GPUSize64 option with get, set

/// Color/depth formats and sample count of a render pass or bundle.
type [<AllowNullLiteral>] GPURenderPassLayout =
    /// Initial label of the render pass layout.
    abstract label: string option with get, set
    /// Formats of the color attachments for this pass or bundle; entries may be null at runtime.
    abstract colorFormats: ResizeArray<GPUTextureFormat> with get, set
    /// Format of the depth-stencil attachment for this pass or bundle.
    abstract depthStencilFormat: GPUTextureFormat option with get, set
    /// Samples per pixel of the attachments. Defaults to `1`.
    abstract sampleCount: GPUSize32 option with get, set

/// Where timestamp query results of a render pass are written.
type [<AllowNullLiteral>] GPURenderPassTimestampWrites =
    /// Timestamp [GPUQuerySet] the results are written to.
    abstract querySet: GPUQuerySet with get, set
    /// Query index receiving the timestamp at the start of the pass.
    abstract beginningOfPassWriteIndex: GPUSize32 option with get, set
    /// Query index receiving the timestamp at the end of the pass.
    abstract endOfPassWriteIndex: GPUSize32 option with get, set

/// Descriptor for [GPUDevice::createRenderPipeline].
type [<AllowNullLiteral>] GPURenderPipelineDescriptor =
    /// Initial label of the pipeline.
    abstract label: string option with get, set
    /// [GPUPipelineLayout] for this pipeline, or `auto` to derive it automatically (then it cannot be shared with other pipelines).
    abstract layout: U2<GPUPipelineLayout, GPUAutoLayoutMode> with get, set
    /// Vertex shader entry point and its input buffer layouts.
    abstract vertex: GPUVertexState with get, set
    /// Primitive assembly properties.
    abstract primitive: GPUPrimitiveState option with get, set
    /// Depth-stencil testing, operations, and bias.
    abstract depthStencil: GPUDepthStencilState option with get, set
    /// Multi-sampling properties.
    abstract multisample: GPUMultisampleState option with get, set
    /// Fragment shader entry point and output colors; when absent the no-color-output mode is enabled.
    abstract fragment: GPUFragmentState option with get, set

/// Options passed to [GPU::requestAdapter].
type [<AllowNullLiteral>] GPURequestAdapterOptions =
    /// Requested feature level (`"core"` or `"compatibility"`); requestAdapter returns null if unsupported. Use the lowest level you support and inspect the adapter for more.
    abstract featureLevel: string option with get, set
    /// Hint about which class of adapter to pick (e.g. which GPU on a multi-GPU system); must not influence whether an adapter is returned.
    abstract powerPreference: GPUPowerPreference option with get, set
    /// When `true`, only a fallback adapter may be returned; resolves to null if no fallback exists.
    abstract forceFallbackAdapter: bool option with get, set
    /// Hint that the adapter may be used for XR presentation.
    abstract xrCompatible: bool option with get, set

/// Binding layout options for samplers bound to this slot.
type [<AllowNullLiteral>] GPUSamplerBindingLayout =
    /// Required type of a sampler bound to this binding. Defaults to `non-filtering`.
    abstract ``type``: GPUSamplerBindingType option with get, set

/// Descriptor for [GPUDevice::createSampler].
type [<AllowNullLiteral>] GPUSamplerDescriptor =
    /// Initial label of the sampler.
    abstract label: string option with get, set
    /// Addressing mode for the texture width coordinate. Defaults to `repeat`.
    abstract addressModeU: GPUAddressMode option with get, set
    /// Addressing mode for the texture height coordinate. Defaults to `repeat`.
    abstract addressModeV: GPUAddressMode option with get, set
    /// Addressing mode for the texture depth coordinate. Defaults to `repeat`.
    abstract addressModeW: GPUAddressMode option with get, set
    /// Sampling behavior when the sampled area is at most one texel. Defaults to `nearest`.
    abstract magFilter: GPUFilterMode option with get, set
    /// Sampling behavior when the sampled area is larger than one texel. Defaults to `nearest`.
    abstract minFilter: GPUFilterMode option with get, set
    /// Behavior when sampling between mip-map levels. Defaults to `linear`.
    abstract mipmapFilter: GPUMipmapFilterMode option with get, set
    /// Minimum level of detail used when sampling. Defaults to `0`.
    abstract lodMinClamp: float option with get, set
    /// Maximum level of detail used when sampling. Defaults to `1000`.
    abstract lodMaxClamp: float option with get, set
    /// Makes the sampler a comparison sampler with this compare function; filtering results are implementation-dependent.
    abstract compare: GPUCompareFunction option with get, set
    /// Maximum anisotropy clamp; anisotropic filtering applies when above 1 and supported, typically up to 16 and clamped by the platform.
    abstract maxAnisotropy: float option with get, set

/// Hint associating a shader module entry point with a future pipeline's layout.
type [<AllowNullLiteral>] GPUShaderModuleCompilationHint =
    /// Entry point name the hint describes.
    abstract entryPoint: string with get, set
    /// Layout the module's entry point may be used with; `auto` uses the default layout for that entry point.
    abstract layout: U2<GPUPipelineLayout, GPUAutoLayoutMode> option with get, set

/// Descriptor for [GPUDevice::createShaderModule].
type [<AllowNullLiteral>] GPUShaderModuleDescriptor =
    /// Initial label of the shader module.
    abstract label: string option with get, set
    /// WGSL source code for the shader module.
    abstract code: string with get, set
    /// Compilation hints; permitting early compilation work, not validated observably, and only applied to entry points they name.
    abstract compilationHints: ResizeArray<GPUShaderModuleCompilationHint> option with get, set

/// Stencil comparison and operations for one face orientation.
type [<AllowNullLiteral>] GPUStencilFaceState =
    /// Compare function applied against the fragment's stencil reference and attachment values.
    abstract compare: GPUCompareFunction option with get, set
    /// Operation performed when the stencil comparison fails.
    abstract failOp: GPUStencilOperation option with get, set
    /// Operation performed when the depth comparison fails.
    abstract depthFailOp: GPUStencilOperation option with get, set
    /// Operation performed when the stencil comparison passes.
    abstract passOp: GPUStencilOperation option with get, set

/// Binding layout options for storage textures bound to this slot.
type [<AllowNullLiteral>] GPUStorageTextureBindingLayout =
    /// Access mode of the binding (readable/writable). Defaults to `read-write`.
    abstract access: GPUStorageTextureAccess option with get, set
    /// Required format of texture views bound to this binding.
    abstract format: GPUTextureFormat with get, set
    /// Required dimension of texture views bound to this binding. Defaults to `2d`.
    abstract viewDimension: GPUTextureViewDimension option with get, set

/// Buffer carrying texel data to copy from or to.
type [<AllowNullLiteral>] GPUTexelCopyBufferInfo =
    /// Byte offset from the start of the source to the texel data. Defaults to `0`.
    abstract offset: GPUSize64 option with get, set
    /// Byte stride between texel block rows; required when there is more than one row.
    abstract bytesPerRow: GPUSize32 option with get, set
    /// Texel block rows per texel image; rowsPerImage x bytesPerRow is the stride between texel images. Required when depth is more than one.
    abstract rowsPerImage: GPUSize32 option with get, set
    /// Buffer containing (or receiving) the texel data.
    abstract buffer: GPUBuffer with get, set

/// Stride layout of texel data inside a [GPUBuffer].
type [<AllowNullLiteral>] GPUTexelCopyBufferLayout =
    /// Byte offset from the start of the source to the texel data. Defaults to `0`.
    abstract offset: GPUSize64 option with get, set
    /// Byte stride between texel block rows; required when there is more than one row.
    abstract bytesPerRow: GPUSize32 option with get, set
    /// Texel block rows per texel image; rowsPerImage x bytesPerRow is the stride between texel images. Required when depth is more than one.
    abstract rowsPerImage: GPUSize32 option with get, set

/// Texture sub-region to copy texels to or from.
type [<AllowNullLiteral>] GPUTexelCopyTextureInfo =
    /// Texture to copy to or from.
    abstract texture: GPUTexture with get, set
    /// Mip-map level involved in the copy. Defaults to `0`.
    abstract mipLevel: GPUIntegerCoordinate option with get, set
    /// Minimum corner of the texture sub-region; together with copySize defines the full region.
    abstract origin: GPUOrigin3D option with get, set
    /// Texture aspects involved in the copy. Defaults to `all`.
    abstract aspect: GPUTextureAspect option with get, set

/// Binding layout options for regular textures bound to this slot.
type [<AllowNullLiteral>] GPUTextureBindingLayout =
    /// Sample type required of views bound to this binding. Defaults to `float`.
    abstract sampleType: GPUTextureSampleType option with get, set
    /// Required dimension of views bound to this binding. Defaults to `2d` (or `1d` for 1D-binding layouts).
    abstract viewDimension: GPUTextureViewDimension option with get, set
    /// Whether bound views must be multisampled. Defaults to `false`.
    abstract multisampled: bool option with get, set

/// Descriptor for [GPUDevice::createTexture].
type [<AllowNullLiteral>] GPUTextureDescriptor =
    /// Initial label of the texture.
    abstract label: string option with get, set
    /// Width, height, and depth or layer count. (The spec's stricter GPUExtent3DStrict typedef is typed here as [GPUExtent3D].)
    abstract size: GPUExtent3D with get, set
    /// Number of mip levels the texture contains. Defaults to `1`.
    abstract mipLevelCount: GPUIntegerCoordinate option with get, set
    /// Sample count; above `1` makes the texture multisampled. Defaults to `1`.
    abstract sampleCount: GPUSize32 option with get, set
    /// Whether the texture is 1D, an array of 2D layers, or 3D. Defaults to the view dimension implied by size.
    abstract dimension: GPUTextureDimension option with get, set
    /// Format of the texture.
    abstract format: GPUTextureFormat with get, set
    /// Allowed usages for the texture.
    abstract usage: GPUTextureUsageFlags with get, set
    /// Extra view formats allowed by [GPUTexture::createView], each texture-view-format compatible with the texture format; may hurt performance.
    abstract viewFormats: ResizeArray<GPUTextureFormat> option with get, set
    /// Dimension views must have on devices without the core-features-and-limits feature; ignored with the feature.
    abstract textureBindingViewDimension: GPUTextureViewDimension option with get, set

/// Descriptor for [GPUTexture::createView].
type [<AllowNullLiteral>] GPUTextureViewDescriptor =
    /// Initial label of the texture view.
    abstract label: string option with get, set
    /// View format; must be the texture's format or one of its viewFormats.
    abstract format: GPUTextureFormat option with get, set
    /// Dimension to view the texture as. Defaults to the texture's own dimension.
    abstract dimension: GPUTextureViewDimension option with get, set
    /// Allowed usages, a subset of the texture's usage flags; `0` defaults to the texture's full usage set.
    abstract usage: GPUTextureUsageFlags option with get, set
    /// Texture aspects accessible to the view. Defaults to `all`.
    abstract aspect: GPUTextureAspect option with get, set
    /// First (most detailed) mip level accessible to the view. Defaults to `0`.
    abstract baseMipLevel: GPUIntegerCoordinate option with get, set
    /// Number of mip levels accessible to the view, starting at baseMipLevel. Defaults to the remainder.
    abstract mipLevelCount: GPUIntegerCoordinate option with get, set
    /// Index of the first array layer accessible to the view. Defaults to `0`.
    abstract baseArrayLayer: GPUIntegerCoordinate option with get, set
    /// Number of array layers accessible to the view, starting at baseArrayLayer. Defaults to the remainder.
    abstract arrayLayerCount: GPUIntegerCoordinate option with get, set
    /// Four-character swizzle string ("r"/"g"/"b"/"a"/"0"/"1" per channel); requires the `texture-component-swizzle` feature.
    abstract swizzle: string option with get, set

/// Initialization object for the uncaptured error event fired on [GPUDevice].
type [<AllowNullLiteral>] GPUUncapturedErrorEventInit =
    inherit EventInit
    /// The error that was thrown.
    abstract error: GPUError with get, set

/// One vertex attribute within a vertex buffer element.
type [<AllowNullLiteral>] GPUVertexAttribute =
    /// [GPUVertexFormat] of the attribute data.
    abstract format: GPUVertexFormat with get, set
    /// Byte offset from the start of the element to the attribute data.
    abstract offset: GPUSize64 with get, set
    /// Numeric @location associated with the attribute in the shader module.
    abstract shaderLocation: GPUIndex32 with get, set

/// Layout of vertex attribute data within one vertex buffer.
type [<AllowNullLiteral>] GPUVertexBufferLayout =
    /// Byte stride between elements of the array.
    abstract arrayStride: GPUSize64 with get, set
    /// Whether elements are per-vertex or per-instance data.
    abstract stepMode: GPUVertexStepMode option with get, set
    /// Layout of the vertex attributes within each element.
    abstract attributes: ResizeArray<GPUVertexAttribute> with get, set

/// Vertex shader stage of a render pipeline: module, entry point, constants, and buffer layouts.
type [<AllowNullLiteral>] GPUVertexState =
    /// [GPUShaderModule] whose code this stage executes.
    abstract ``module``: GPUShaderModule with get, set
    /// Entry point function name; when omitted the spec's "get the entry point" rules apply.
    abstract entryPoint: string option with get, set
    /// Values of pipeline-overridable constants keyed by constant identifier (a Record object; failed conversion yields a validation error).
    abstract constants: obj option with get, set
    /// Vertex buffer layouts used by this pipeline; entries may be null at runtime.
    abstract buffers: ResizeArray<GPUVertexBufferLayout> option with get, set


type [<AllowNullLiteral>] GPUBindingCommandsMixin =
    /// Sets the current [GPUBindGroup] at `index` for subsequent render or compute commands. `dynamicOffsets` gives the buffer offsets in bytes for each entry marked as having a dynamic offset.
    abstract setBindGroup: index: GPUIndex32 * bindGroup: GPUBindGroup option * ?dynamicOffsets: GPUBufferDynamicOffset seq -> unit
    /// Same as the iterable [GPUBindingCommandsMixin::setBindGroup] overload, but reads the dynamic offsets from a sub-range of a `Uint32Array`: `dynamicOffsetsDataStart` is the element offset where the data begins and `dynamicOffsetsDataLength` how many offsets to read.
    abstract setBindGroup: index: GPUIndex32 * bindGroup: GPUBindGroup option * dynamicOffsetsData: uint32[] * dynamicOffsetsDataStart: GPUSize64 * dynamicOffsetsDataLength: GPUSize32 -> unit
    /// Sets immediate data for subsequent render or compute commands. `rangeOffset` is the byte offset into the immediate data range to begin writing at; `dataOffset` and `dataSize` locate the content to write from `data`, given in elements for typed arrays and bytes otherwise.
    abstract setImmediates: rangeOffset: GPUSize32 * data: GPUAllowSharedBufferSource * ?dataOffset: GPUSize64 * ?dataSize: GPUSize64 -> unit

/// Marker mixin: command-recording methods shared by encoders. Empty in the type definitions.
type [<AllowNullLiteral>] GPUCommandsMixin =
    interface end

/// Debug grouping and marker commands shared by encoders and render passes.
type [<AllowNullLiteral>] GPUDebugCommandsMixin =
    /// Begins a labeled debug group containing subsequent commands.
    abstract pushDebugGroup: groupLabel: string -> unit
    /// Ends the labeled debug group most recently started by [GPUDebugCommandsMixin::pushDebugGroup].
    abstract popDebugGroup: unit -> unit
    /// Marks a point in a stream of commands with a label.
    abstract insertDebugMarker: markerLabel: string -> unit

/// Base interface for every named WebGPU object.
type [<AllowNullLiteral>] GPUObjectBase =
    /// Initial label of the object.
    abstract label: string option with get, set

/// Shared members of pipeline objects: bind group layout introspection.
type [<AllowNullLiteral>] GPUPipelineBase =
    /// Gets a [GPUBindGroupLayout] compatible with this pipeline's bind group layout at `index`.
    abstract getBindGroupLayout: index: float -> GPUBindGroupLayout

/// Drawing commands shared by render passes and render bundle encoders.
type [<AllowNullLiteral>] GPURenderCommandsMixin =
    /// Sets the current [GPURenderPipeline] used for subsequent drawing commands.
    abstract setPipeline: pipeline: GPURenderPipeline -> unit
    /// Sets the current index buffer. `indexFormat` is the format of the index data in `buffer`; `offset` defaults to `0` and `size` defaults to the size of the buffer minus the offset.
    abstract setIndexBuffer: buffer: GPUBuffer * indexFormat: GPUIndexFormat * ?offset: GPUSize64 * ?size: GPUSize64 -> unit
    /// Sets the current vertex buffer for the given slot. `offset` defaults to `0` and `size` defaults to the size of the buffer minus the offset.
    abstract setVertexBuffer: slot: GPUIndex32 * buffer: GPUBuffer option * ?offset: GPUSize64 * ?size: GPUSize64 -> unit
    /// Draws primitives. See the rendering operations section of the WebGPU specification for details.
    abstract draw: vertexCount: GPUSize32 * ?instanceCount: GPUSize32 * ?firstVertex: GPUSize32 * ?firstInstance: GPUSize32 -> unit
    /// Draws indexed primitives. `baseVertex` is added to each index value before indexing into the vertex buffers. See the rendering operations section of the WebGPU specification for details.
    abstract drawIndexed: indexCount: GPUSize32 * ?instanceCount: GPUSize32 * ?firstIndex: GPUSize32 * ?baseVertex: float * ?firstInstance: GPUSize32 -> unit
    /// Draws primitives using parameters read from a packed block of four 32-bit unsigned integer values (16 bytes total) in `indirectBuffer`, starting at `indirectOffset`. See the rendering operations section of the WebGPU specification for details.
    abstract drawIndirect: indirectBuffer: GPUBuffer * indirectOffset: GPUSize64 -> unit
    /// Draws indexed primitives using parameters read from a packed block of five 32-bit unsigned integer values (20 bytes total) in `indirectBuffer`, starting at `indirectOffset`. See the rendering operations section of the WebGPU specification for details.
    abstract drawIndexedIndirect: indirectBuffer: GPUBuffer * indirectOffset: GPUSize64 -> unit

// ---------------------------------------------------------------------------
// Global entry points and object interfaces.
// ---------------------------------------------------------------------------

/// The WebGPU entry point reachable as `navigator.gpu`.
type [<AllowNullLiteral; Global>] NavigatorGPU =
    /// A global singleton providing top-level entry points like [GPU::requestAdapter].
    abstract gpu: GPU

/// Global WebGPU namespace object (`GPU` in JavaScript).
type [<AllowNullLiteral; Global>] GPU =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Requests an adapter from the user agent, chosen according to `options`. The user agent decides whether to return one; resolves `null` when nothing matches.
    abstract requestAdapter: ?options: GPURequestAdapterOptions -> Promise<GPUAdapter option>
    /// Returns an optimal [GPUTextureFormat] for displaying 8-bit standard-dynamic-range content on this system; always `"rgba8unorm"` or `"bgra8unorm"`. Pass it as `GPUCanvasConfiguration.format` so the canvas can display its contents efficiently.
    abstract getPreferredCanvasFormat: unit -> GPUTextureFormat
    /// WGSL language features supported by the user agent.
    abstract wgslLanguageFeatures: ResizeArray<string>

/// A WebGPU adapter: a baseline of hardware/driver capabilities from which devices are requested.
type [<AllowNullLiteral; Global>] GPUAdapter =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Features supported by the underlying adapter.
    abstract features: GPUSupportedFeatures with get
    /// Limits supported by the underlying adapter.
    abstract limits: GPUSupportedLimits with get
    /// Information about the physical adapter underlying this adapter. The values are constant over time and the same [GPUAdapterInfo] object is returned each time.
    abstract info: GPUAdapterInfo with get
    /// Requests a device from the adapter. One-time action: once a device is returned successfully the adapter becomes consumed.
    abstract requestDevice: ?descriptor: GPUDeviceDescriptor -> Promise<GPUDevice>

/// Information about a WebGPU adapter's vendor, architecture, and device identity.
type [<AllowNullLiteral; Global>] GPUAdapterInfo =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Name of the vendor of the adapter, if available; empty string otherwise.
    abstract vendor: string with get
    /// Name of the family or class of GPUs the adapter belongs to, if available; empty string otherwise.
    abstract architecture: string with get
    /// Vendor-specific identifier for the adapter (e.g. a PCI device ID), if available; empty string otherwise. It represents the type of adapter, not a unique piece of hardware.
    abstract device: string with get
    /// Human-readable description of the adapter as reported by the driver, if available; empty string otherwise. No formatting is applied, so parsing it is not recommended — rely on the other fields when possible.
    abstract description: string with get
    /// When the "subgroups" feature is supported, the minimum supported subgroup size. Temporarily optional until all browsers have implemented it; check support before using.
    abstract subgroupMinSize: float option with get
    /// When the "subgroups" feature is supported, the maximum supported subgroup size. Temporarily optional until all browsers have implemented it; check support before using.
    abstract subgroupMaxSize: float option with get
    /// Whether the adapter is a fallback adapter.
    abstract isFallbackAdapter: bool with get

/// A bindable collection of resources and samplers.
type [<AllowNullLiteral; Global>] GPUBindGroup =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Interface describing the bindings of a [GPUBindGroup] and its compatibility with pipelines.
type [<AllowNullLiteral; Global>] GPUBindGroupLayout =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// A buffer of data: the fundamental GPU memory object.
type [<AllowNullLiteral; Global>] GPUBuffer =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Size in bytes of the buffer.
    abstract size: GPUSize64 with get
    /// Allowed usages of the buffer.
    abstract usage: GPUFlagsConstant with get
    /// Current mapping state of the buffer.
    abstract mapState: GPUBufferMapState with get
    /// Maps the given range of the buffer and resolves the returned Promise when its content is ready to be accessed with [GPUBuffer::getMappedRange]. Resolution only indicates the mapping completed; it does not imply completion of other queue operations, except that it implies completion of [GPUBuffer::mapAsync] calls made prior to `onSubmittedWorkDone` on buffers last used exclusively on that queue.
    abstract mapAsync: mode: GPUMapModeFlags * ?offset: GPUSize64 * ?size: GPUSize64 -> Promise<unit>
    /// Returns an [ArrayBuffer] with the contents of the buffer in the given mapped range.
    abstract getMappedRange: ?offset: GPUSize64 * ?size: GPUSize64 -> ArrayBuffer
    /// Unmaps the mapped range of the buffer and makes its contents available for use by the GPU again.
    abstract unmap: unit -> unit
    /// Destroys the buffer. Valid to call multiple times; since no further operations can be enqueued with it, implementations can free resource allocations, including memory that was just unmapped.
    abstract destroy: unit -> unit

/// Context that presents WebGPU-rendered content through a canvas.
type [<AllowNullLiteral; Global>] GPUCanvasContext =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// The canvas this context was created from.
    abstract canvas: U2<HTMLCanvasElement, OffscreenCanvas> with get
    /// Configures the context for this canvas. This clears the drawing buffer to transparent black. See [GPUCanvasContext::getConfiguration] for information on feature detection.
    abstract configure: configuration: GPUCanvasConfiguration -> unit
    /// Removes the context configuration and destroys any textures produced while configured.
    abstract unconfigure: unit -> unit
    /// Returns the context configuration, or `null` if the context is not configured. Exists primarily for feature detection of members of [GPUCanvasConfiguration]; for supported members it returns the originally-supplied values.
    abstract getConfiguration: unit -> GPUCanvasConfigurationOut option
    /// The [GPUTexture] that will be composited to the document next. The same object is returned by every call until the current texture is expired, even if it has been destroyed, failed validation, or failed to allocate.
    abstract getCurrentTexture: unit -> GPUTexture

/// A completed, immutable record of GPU commands.
type [<AllowNullLiteral; Global>] GPUCommandBuffer =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Records commands into a [GPUCommandBuffer].
type [<AllowNullLiteral; Global>] GPUCommandEncoder =
    inherit GPUObjectBase
    inherit GPUCommandsMixin
    inherit GPUDebugCommandsMixin
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Begins encoding a render pass described by `descriptor`.
    abstract beginRenderPass: descriptor: GPURenderPassDescriptor -> GPURenderPassEncoder
    /// Begins encoding a compute pass described by `descriptor`.
    abstract beginComputePass: ?descriptor: GPUComputePassDescriptor -> GPUComputePassEncoder
    /// Shorthand equivalent to the full [GPUCommandEncoder::copyBufferToBuffer] overload: copies `size` bytes (defaulting to the size of `source`) from `source` to `destination`.
    abstract copyBufferToBuffer: source: GPUBuffer * destination: GPUBuffer * ?size: GPUSize64 -> unit
    /// Copies data from a sub-region of `source` (starting at `sourceOffset`, `size` bytes defaulting to the remainder) to a sub-region of `destination` (starting at `destinationOffset`).
    abstract copyBufferToBuffer: source: GPUBuffer * sourceOffset: GPUSize64 * destination: GPUBuffer * destinationOffset: GPUSize64 * ?size: GPUSize64 -> unit
    /// Copies data from a sub-region of a buffer, defined by `source` combined with `copySize`, to a sub-region of a texture subresource defined by `destination` and `copySize`.
    abstract copyBufferToTexture: source: GPUTexelCopyBufferInfo * destination: GPUTexelCopyTextureInfo * copySize: GPUExtent3D -> unit
    /// Copies data from one or multiple continuous texture subresources, defined by `source` combined with `copySize`, to a sub-region of a buffer defined by `destination` and `copySize`.
    abstract copyTextureToBuffer: source: GPUTexelCopyTextureInfo * destination: GPUTexelCopyBufferInfo * copySize: GPUExtent3D -> unit
    /// Copies data between sub-regions of one or multiple continuous texture subresources: `source` and `destination` combined with `copySize` define each region.
    abstract copyTextureToTexture: source: GPUTexelCopyTextureInfo * destination: GPUTexelCopyTextureInfo * copySize: GPUExtent3D -> unit
    /// Fills a sub-region of `buffer` with zeros. `offset` defaults to `0` and `size` defaults to the size of the buffer minus the offset.
    abstract clearBuffer: buffer: GPUBuffer * ?offset: GPUSize64 * ?size: GPUSize64 -> unit
    /// Resolves `queryCount` queries from `querySet`, starting at `firstQuery`, out into a range of `destination` starting at `destinationOffset`.
    abstract resolveQuerySet: querySet: GPUQuerySet * firstQuery: GPUSize32 * queryCount: GPUSize32 * destination: GPUBuffer * destinationOffset: GPUSize64 -> unit
    /// Completes recording of the command sequence and returns a corresponding [GPUCommandBuffer].
    abstract finish: ?descriptor: GPUCommandBufferDescriptor -> GPUCommandBuffer

/// Compilation messages produced by a shader module.
type [<AllowNullLiteral; Global>] GPUCompilationInfo =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Messages generated during shader compilation.
    abstract messages: ResizeArray<GPUCompilationMessage> with get

/// One message produced during shader compilation.
type [<AllowNullLiteral; Global>] GPUCompilationMessage =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Human-readable, localizable text for this compilation message.
    abstract message: string with get
    /// Severity level of the message; `"error"` corresponds to a shader-creation error.
    abstract ``type``: GPUCompilationMessageType with get
    /// One-based line number in the shader code the message corresponds to; `0` when the message does not correspond to any specific point.
    abstract lineNum: float with get
    /// One-based offset, in UTF-16 code units, from the beginning of `lineNum` to the point (or start of the substring) the message corresponds to; `0` when not tied to a specific point.
    abstract linePos: float with get
    /// Offset from the beginning of the shader code, in UTF-16 code units, to the point the message corresponds to; must reference the same position as `lineNum` and `linePos`; `0` when not tied to a specific point.
    abstract offset: float with get
    /// Number of UTF-16 code units in the substring the message corresponds to; `0` when it does not correspond to a substring.
    abstract length: float with get

/// Records compute commands.
type [<AllowNullLiteral; Global>] GPUComputePassEncoder =
    inherit GPUObjectBase
    inherit GPUCommandsMixin
    inherit GPUDebugCommandsMixin
    inherit GPUBindingCommandsMixin
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Sets the current [GPUComputePipeline] used for subsequent dispatch commands.
    abstract setPipeline: pipeline: GPUComputePipeline -> unit
    /// Dispatches work to be performed with the current [GPUComputePipeline] on a grid of workgroups of the given dimension counts.
    abstract dispatchWorkgroups: workgroupCountX: GPUSize32 * ?workgroupCountY: GPUSize32 * ?workgroupCountZ: GPUSize32 -> unit
    /// Dispatches work using parameters read from a packed block of three 32-bit unsigned integer values (12 bytes total) in `indirectBuffer`, starting at `indirectOffset`.
    abstract dispatchWorkgroupsIndirect: indirectBuffer: GPUBuffer * indirectOffset: GPUSize64 -> unit
    /// Completes recording of the compute pass command sequence.
    abstract ``end``: unit -> unit

/// A pipeline state object for compute shaders.
type [<AllowNullLiteral; Global>] GPUComputePipeline =
    inherit GPUObjectBase
    inherit GPUPipelineBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// The device: the object through which resources are created and commands executed.
type [<AllowNullLiteral; Global>] GPUDevice =
    inherit EventTarget
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Features supported by the device (the ones it was created with).
    abstract features: GPUSupportedFeatures with get
    /// Limits supported by the device (exactly the ones it was created with).
    abstract limits: GPUSupportedLimits with get
    /// Information about the physical adapter which created this device; constant over time.
    abstract adapterInfo: GPUAdapterInfo with get
    /// The primary [GPUQueue] for this device.
    abstract queue: GPUQueue with get
    /// Destroys the device, preventing further operations on it; outstanding asynchronous operations will fail. Valid to call multiple times; implementations can abort outstanding operations and free allocations immediately.
    abstract destroy: unit -> unit
    /// Creates a [GPUBuffer].
    abstract createBuffer: descriptor: GPUBufferDescriptor -> GPUBuffer
    /// Creates a [GPUTexture].
    abstract createTexture: descriptor: GPUTextureDescriptor -> GPUTexture
    /// Creates a [GPUSampler].
    abstract createSampler: ?descriptor: GPUSamplerDescriptor -> GPUSampler
    /// Creates a [GPUExternalTexture] wrapping the provided image source.
    abstract importExternalTexture: descriptor: GPUExternalTextureDescriptor -> GPUExternalTexture
    /// Creates a [GPUBindGroupLayout].
    abstract createBindGroupLayout: descriptor: GPUBindGroupLayoutDescriptor -> GPUBindGroupLayout
    /// Creates a [GPUPipelineLayout].
    abstract createPipelineLayout: descriptor: GPUPipelineLayoutDescriptor -> GPUPipelineLayout
    /// Creates a [GPUBindGroup].
    abstract createBindGroup: descriptor: GPUBindGroupDescriptor -> GPUBindGroup
    /// Creates a [GPUShaderModule].
    abstract createShaderModule: descriptor: GPUShaderModuleDescriptor -> GPUShaderModule
    /// Creates a [GPUComputePipeline] using immediate pipeline creation.
    abstract createComputePipeline: descriptor: GPUComputePipelineDescriptor -> GPUComputePipeline
    /// Creates a [GPURenderPipeline] using immediate pipeline creation.
    abstract createRenderPipeline: descriptor: GPURenderPipelineDescriptor -> GPURenderPipeline
    /// Creates a [GPUComputePipeline] using async pipeline creation. The returned Promise resolves when the pipeline is ready to be used without additional delay, and rejects with a [GPUPipelineError] if creation fails (no [GPUError] is dispatched to the device). Preferred whenever possible: it keeps the queue timeline from blocking on compilation.
    abstract createComputePipelineAsync: descriptor: GPUComputePipelineDescriptor -> Promise<GPUComputePipeline>
    /// Creates a [GPURenderPipeline] using async pipeline creation. The returned Promise resolves when the pipeline is ready to be used without additional delay, and rejects with a [GPUPipelineError] if creation fails (no [GPUError] is dispatched to the device). Preferred whenever possible: it keeps the queue timeline from blocking on compilation.
    abstract createRenderPipelineAsync: descriptor: GPURenderPipelineDescriptor -> Promise<GPURenderPipeline>
    /// Creates a [GPUCommandEncoder].
    abstract createCommandEncoder: ?descriptor: GPUCommandEncoderDescriptor -> GPUCommandEncoder
    /// Creates a [GPURenderBundleEncoder].
    abstract createRenderBundleEncoder: descriptor: GPURenderBundleEncoderDescriptor -> GPURenderBundleEncoder
    /// Creates a [GPUQuerySet].
    abstract createQuerySet: descriptor: GPUQuerySetDescriptor -> GPUQuerySet
    /// A promise created with the device which remains pending for the lifetime of the device, then resolves when the device is lost.
    abstract lost: Promise<GPUDeviceLostInfo> with get
    /// Pushes a new GPU error scope onto the device; `filter` selects which class of errors the scope observes.
    abstract pushErrorScope: filter: GPUErrorFilter -> unit
    /// Pops a GPU error scope off the device and resolves to any [GPUError] observed by the scope, or `null` if none. No ordering guarantee on promise resolution.
    abstract popErrorScope: unit -> Promise<GPUError option>
    /// Event handler for the `uncapturederror` event type.
    abstract onuncapturederror: (GPUUncapturedErrorEvent -> obj) option with get, set

/// Information about why a device was lost.
type [<AllowNullLiteral; Global>] GPUDeviceLostInfo =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Reason the device was lost.
    abstract reason: GPUDeviceLostReason with get
    /// Human-readable, localizable message about the loss.
    abstract message: string with get

/// Base class of all WebGPU errors.
type [<AllowNullLiteral; Global>] GPUError =
    /// Human-readable, localizable text message providing information about the error. Intended for developers debugging applications and capturing debug reports, not for end users; it should not include machine-parsable details such as free system memory.
    abstract message: string with get

/// A texture imported from a platform image source.
type [<AllowNullLiteral; Global>] GPUExternalTexture =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Error raised when an internal (non-validation) error occurs.
type [<AllowNullLiteral; Global>] GPUInternalError =
    inherit GPUError
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Error raised when the device runs out of memory.
type [<AllowNullLiteral; Global>] GPUOutOfMemoryError =
    inherit GPUError
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Error raised when pipeline creation fails, either at validation or internally.
type [<AllowNullLiteral; Global>] GPUPipelineError =
    inherit DOMException
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// The kind of error encountered in pipeline creation: `"validation"` or `"internal"`.
    abstract reason: GPUPipelineErrorReason with get

/// Describes the bind group layouts compatible with a pipeline.
type [<AllowNullLiteral; Global>] GPUPipelineLayout =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// A collection of queries of one type.
type [<AllowNullLiteral; Global>] GPUQuerySet =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Destroys the query set.
    abstract destroy: unit -> unit
    /// The type of the queries managed by this query set.
    abstract ``type``: GPUQueryType with get
    /// The number of queries managed by this query set.
    abstract count: GPUSize32 with get

/// Queues command buffers for execution and writes data into resources.
type [<AllowNullLiteral; Global>] GPUQueue =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Schedules the execution of the command buffers by the GPU on this queue. Submitted command buffers cannot be used again.
    abstract submit: commandBuffers: GPUCommandBuffer seq -> unit
    /// Returns a Promise that resolves once this queue finishes processing all work submitted up to this moment. Resolution implies completion of [GPUBuffer::mapAsync] calls made prior to it, on buffers last used exclusively on that queue.
    abstract onSubmittedWorkDone: unit -> Promise<unit>
    /// Writes the provided data into `buffer` starting at `bufferOffset`. `dataOffset` and `size` locate the content in `data`, given in elements for typed arrays and bytes otherwise.
    abstract writeBuffer: buffer: GPUBuffer * bufferOffset: GPUSize64 * data: GPUAllowSharedBufferSource * ?dataOffset: GPUSize64 * ?size: GPUSize64 -> unit
    /// Writes the provided data into a texture subresource: `destination` gives the subresource and origin, `dataLayout` the layout of the content in `data`, and `size` its extents.
    abstract writeTexture: destination: GPUTexelCopyTextureInfo * data: GPUAllowSharedBufferSource * dataLayout: GPUTexelCopyBufferLayout * size: GPUExtent3D -> unit
    /// Copies the contents of a platform image or canvas into the destination texture, performing color encoding according to `GPUCopyExternalImageDestInfo`. Copying into an `-srgb` texture results in the same texture bytes (not the same decoded values) as copying into the corresponding non-`-srgb` format, so sampling results differ by format even when all else is unchanged.
    abstract copyExternalImageToTexture: source: GPUCopyExternalImageSourceInfo * destination: GPUCopyExternalImageDestInfo * copySize: GPUExtent3D -> unit

/// A pre-recorded, reusable set of render commands.
type [<AllowNullLiteral; Global>] GPURenderBundle =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Records a [GPURenderBundle].
type [<AllowNullLiteral; Global>] GPURenderBundleEncoder =
    inherit GPUObjectBase
    inherit GPUCommandsMixin
    inherit GPUDebugCommandsMixin
    inherit GPUBindingCommandsMixin
    inherit GPURenderCommandsMixin
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Completes recording of the render bundle command sequence.
    abstract finish: ?descriptor: GPURenderBundleDescriptor -> GPURenderBundle

/// Records render commands within a render pass.
type [<AllowNullLiteral; Global>] GPURenderPassEncoder =
    inherit GPUObjectBase
    inherit GPUCommandsMixin
    inherit GPUDebugCommandsMixin
    inherit GPUBindingCommandsMixin
    inherit GPURenderCommandsMixin
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Sets the viewport used during rasterization, linearly mapping from normalized device coordinates to viewport coordinates given by the rectangle and depth range.
    abstract setViewport: x: float * y: float * width: float * height: float * minDepth: float * maxDepth: float -> unit
    /// Sets the scissor rectangle used during rasterization; after transformation into viewport coordinates, fragments falling outside it are discarded.
    abstract setScissorRect: x: GPUIntegerCoordinate * y: GPUIntegerCoordinate * width: GPUIntegerCoordinate * height: GPUIntegerCoordinate -> unit
    /// Sets the constant blend color and alpha values used with the `"constant"` and `"one-minus-constant"` blend factors.
    abstract setBlendConstant: color: GPUColor -> unit
    /// Sets the stencil reference value used during stencil tests with the `"replace"` stencil operation.
    abstract setStencilReference: reference: GPUStencilValue -> unit
    /// Begins recording into the occlusion query at `queryIndex` in the query set.
    abstract beginOcclusionQuery: queryIndex: GPUSize32 -> unit
    /// Ends the current occlusion query recording.
    abstract endOcclusionQuery: unit -> unit
    /// Executes the commands previously recorded into the given render bundles as part of this render pass. Executed bundles do not inherit the pass's pipeline, bind groups, or vertex/index buffers; after execution the pass's pipeline, bind group, and vertex/index buffer state is cleared to its initial empty values — cleared, not restored — even when zero bundles are executed.
    abstract executeBundles: bundles: GPURenderBundle seq -> unit
    /// Completes recording of the render pass command sequence.
    abstract ``end``: unit -> unit

/// A pipeline state object for render shaders.
type [<AllowNullLiteral; Global>] GPURenderPipeline =
    inherit GPUObjectBase
    inherit GPUPipelineBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Object describing how textures are sampled.
type [<AllowNullLiteral; Global>] GPUSampler =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// A shader module: compiled program code for a pipeline stage.
type [<AllowNullLiteral; Global>] GPUShaderModule =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Returns the messages generated during compilation of this module. Locations, order, and contents are implementation-defined; messages are not necessarily ordered by `lineNum`.
    abstract getCompilationInfo: unit -> Promise<GPUCompilationInfo>

/// Limits supported by a device or adapter.
type [<AllowNullLiteral; Global>] GPUSupportedLimits =
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    abstract maxTextureDimension1D: float with get
    abstract maxTextureDimension2D: float with get
    abstract maxTextureDimension3D: float with get
    abstract maxTextureArrayLayers: float with get
    abstract maxBindGroups: float with get
    abstract maxBindGroupsPlusVertexBuffers: float with get
    abstract maxBindingsPerBindGroup: float with get
    abstract maxDynamicUniformBuffersPerPipelineLayout: float with get
    abstract maxDynamicStorageBuffersPerPipelineLayout: float with get
    abstract maxSampledTexturesPerShaderStage: float with get
    abstract maxSamplersPerShaderStage: float with get
    abstract maxStorageBuffersPerShaderStage: float with get
    /// Temporarily optional until all browsers have implemented it; check support before using.
    abstract maxStorageBuffersInVertexStage: float option with get
    /// Temporarily optional until all browsers have implemented it; check support before using.
    abstract maxStorageBuffersInFragmentStage: float option with get
    abstract maxStorageTexturesPerShaderStage: float with get
    /// Temporarily optional until all browsers have implemented it; check support before using.
    abstract maxStorageTexturesInVertexStage: float option with get
    /// Temporarily optional until all browsers have implemented it; check support before using.
    abstract maxStorageTexturesInFragmentStage: float option with get
    abstract maxUniformBuffersPerShaderStage: float with get
    abstract maxUniformBufferBindingSize: float with get
    abstract maxStorageBufferBindingSize: float with get
    abstract minUniformBufferOffsetAlignment: float with get
    abstract minStorageBufferOffsetAlignment: float with get
    abstract maxVertexBuffers: float with get
    abstract maxBufferSize: float with get
    abstract maxVertexAttributes: float with get
    abstract maxVertexBufferArrayStride: float with get
    abstract maxInterStageShaderVariables: float with get
    abstract maxColorAttachments: float with get
    abstract maxColorAttachmentBytesPerSample: float with get
    abstract maxComputeWorkgroupStorageSize: float with get
    abstract maxComputeInvocationsPerWorkgroup: float with get
    abstract maxComputeWorkgroupSizeX: float with get
    abstract maxComputeWorkgroupSizeY: float with get
    abstract maxComputeWorkgroupSizeZ: float with get
    abstract maxComputeWorkgroupsPerDimension: float with get
    abstract maxImmediateSize: float with get

/// A texture: a container for texel data of one format and dimensionality.
type [<AllowNullLiteral; Global>] GPUTexture =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// Creates a [GPUTextureView] of this texture.
    abstract createView: ?descriptor: GPUTextureViewDescriptor -> GPUTextureView
    /// Destroys the texture.
    abstract destroy: unit -> unit
    /// Width of this texture in texels.
    abstract width: GPUIntegerCoordinateOut with get
    /// Height of this texture in texels.
    abstract height: GPUIntegerCoordinateOut with get
    /// Depth or layer count of this texture.
    abstract depthOrArrayLayers: GPUIntegerCoordinateOut with get
    /// Number of mip levels of this texture.
    abstract mipLevelCount: GPUIntegerCoordinateOut with get
    /// Sample count of this texture.
    abstract sampleCount: GPUSize32 with get
    /// Dimension of the set of texels for each subresource of this texture.
    abstract dimension: GPUTextureDimension with get
    /// Format of this texture.
    abstract format: GPUTextureFormat with get
    /// Allowed usages for this texture.
    abstract usage: GPUFlagsConstant with get
    /// On devices without the core-features-and-limits feature, views created from this texture must have this dimension; with the feature it is undefined and there is no such restriction. Temporarily optional: safe to access on any browser (returns `undefined` when not implemented), but `undefined` is valid even on browsers implementing it.
    abstract textureBindingViewDimension: GPUTextureViewDimension option with get

/// A view into a [GPUTexture] subresource with a chosen format and dimensionality.
type [<AllowNullLiteral; Global>] GPUTextureView =
    inherit GPUObjectBase
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string

/// Event dispatched on a device when an error is not captured by any error scope.
type [<AllowNullLiteral; Global>] GPUUncapturedErrorEvent =
    inherit Event
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string
    /// The error that was uncaptured; same type as errors returned by [GPUDevice::popErrorScope].
    abstract error: GPUError with get

/// Error raised when shader or API usage fails validation.
type [<AllowNullLiteral; Global>] GPUValidationError =
    inherit GPUError
    /// **Internal:** Workaround for nominal typing.
    abstract __brand: string