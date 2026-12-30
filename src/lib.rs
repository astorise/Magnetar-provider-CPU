//! Reference CPU Provider: a correctness-first, host-memory execution baseline
//! for portable Operators. It is not required to be fast; it exists to prove
//! portable semantics before optimized Providers (CUDA, Metal, OpenVINO, QNN,
//! WebGPU) define behavior.
//!
//! Tensor storage is Provider-owned and opaque to the rest of the Runtime, the
//! same way any other Provider's device buffers would be: the Kernel Contract
//! and Memory Manager only see resource identity and accounting, never raw
//! bytes. [`ReferenceCpuExecutor`] keeps the actual host-visible [`HostTensor`]
//! data behind [`TensorResourceId`] keys.
//!
//! # Versus an optimized CPU Provider
//!
//! An optimized CPU Provider (SIMD-vectorized, multi-threaded, quantization-
//! aware, kernel-fused) would advertise the same portable Operators but with
//! richer `KernelPrecisionMetadata`/`KernelDeterminism` (approximate math,
//! fused semantics, hardware-feature-dependent determinism) and would beat
//! Reference CPU on `estimated_cost` during Kernel candidate ranking.
//! Reference CPU exists to define what "correct" means first, independent of
//! any such optimization; it advertises `approximate_math: false` and
//! `deterministic: true` by leaving `KernelPrecisionMetadata`/`KernelDeterminism`
//! at their conservative defaults, and never advertises fused or quantized
//! kernels.
//!
//! # Versus CUDA/Metal/OpenVINO/QNN Providers
//!
//! Hardware-accelerated Providers execute on a different [`DeviceType`]
//! (`Gpu`/`Npu`) with device-resident memory classes and Provider-specific
//! ABI/dynamic-loading concerns (`ProviderAbiDescriptor`, `ProviderLoader::
//! load_dynamic`) that Reference CPU has no need for: it is always built-in
//! (`REFERENCE_CPU_BUILT_IN`), never dynamically loaded, and only ever
//! targets `DeviceType::Cpu`/`KernelMemoryClass::Host`. Reference CPU's
//! numeric outputs are meant to be the correctness baseline those Providers'
//! outputs get compared against within a declared tolerance profile (see the
//! Conformance capability), not a competing execution target.
//!
//! # Versus Model Component
//!
//! A Model Component owns model-level concerns (weights, tokenizer,
//! architecture, generation policy) and is Provider-agnostic; it never picks
//! a Provider or Device directly. Reference CPU sits one layer below: it is
//! one of the Providers a Model Component's execution graph might ultimately
//! be dispatched to (via Runtime-owned resolution), advertising Kernels for
//! individual portable Operators (matmul, attention, ...), never model-level
//! concepts. Reference CPU has no knowledge of Model Components at all — the
//! dependency only ever points from higher layers down to Kernel Contract
//! Providers like this one.
//!
//! # DType support
//!
//! Reference CPU only ever stores `f32` elements. Every advertised kernel
//! declares `Float32` as its only supported input/output dtype; any other
//! portable dtype (or a requested `accumulation_dtype` other than `f32`, for
//! `matmul`) is rejected explicitly via [`dtype_conversion`] and
//! `reference-cpu-dtype-unsupported` rather than silently converted.
//!
//! # Layout support
//!
//! Reference CPU only stores contiguous, row-major tensors. [`TensorLayoutKind::Strided`]
//! targets get a distinct "defined placeholder, not yet implemented" rejection from
//! [`layout_conversion`]; blocked, paged, and other provider-opaque layouts get the
//! generic `reference-cpu-layout-unsupported` rejection. Nothing is ever silently
//! reinterpreted into a different layout.
//!
//! # Attention baseline
//!
//! [`attention`] implements causal or unmasked scaled dot-product attention.
//! It supports grouped-query attention (`kv_head_count` dividing `head_count`,
//! each group of query heads sharing one key/value head) and sliding-window
//! attention (`window_size` restricting each query to its most recent keys).
//! Paged KV cache is not implemented: the `paged-attention` Operator is never
//! advertised, so Runtime never assumes Reference CPU can serve it.
//!
//! # RoPE baseline
//!
//! [`rope`] implements real rotary position embedding (not a stub): it
//! rotates consecutive element pairs within the first `dimension` elements of
//! each row using `position = row index`, `base`, and `scale`. Base and scale
//! must both be finite and positive.
//!
//! # RMSNorm baseline
//!
//! [`rmsnorm`] implements RMSNorm with `f32` accumulation: each row is scaled
//! by `1 / sqrt(mean(x^2) + epsilon)`, then multiplied element-wise by the
//! weight vector. `epsilon` must be positive and the weight width must match
//! the row width.
//!
//! # Browser limitations
//!
//! The Provider, Device, and Kernel contracts here are platform-neutral and
//! build cleanly on `wasm32-unknown-unknown` (`std::thread::available_parallelism`
//! and `std::env::consts::ARCH` both work there). Nothing in this module
//! requires native dynamic-library loading. `reference-cpu-browser-feature-unsupported`
//! is defined in the error model for future use if a browser-specific limitation
//! is identified; none is known today.

use magnetar_core::ProviderError;
use magnetar_core::{
    ComputeDType, DTypeDescriptor, ShapeDescriptor, TensorDescriptor, TensorDescriptorLimits,
    TensorResourceDescriptor, TensorResourceId,
};
use magnetar_core::{
    DeviceBinding, FallbackClass, ProviderBinding, ProviderHealth, ProviderPressureLevel,
    ProviderStatusSnapshot, ResourceAffinity,
};
use magnetar_core::{
    ProviderExecutionError, ProviderExecutionErrorCode, ProviderExecutionPhase,
    ScheduledOperationId,
};
use magnetar_core::{capability::CapabilityId, capability::CapabilityVersion};
use magnetar_core::{
    device::Device, device::DeviceDescriptor, device::DeviceExecutionLimits, device::DeviceId,
    device::DeviceMetadata, device::DeviceType,
};
use magnetar_core::{
    operator::ACTIVATION_RELU_SQUARED_FEATURE, operator::ATTENTION_BY_ROW_LEADING_INPUTS,
    operator::ATTENTION_LATENT_KV_FEATURE, operator::ATTENTION_SCALE_FEATURE,
    operator::ATTENTION_TOKEN_SELECTION_FEATURE, operator::ATTENTION_TURBOQUANT_KV_FEATURE,
    operator::ATTENTION_VALUE_HEAD_DIMENSION_FEATURE,
    operator::ATTENTION_VALUE_HEAD_STRIDE_FEATURE, operator::CONCAT_HEADS_FEATURE,
    operator::ConcatAxis, operator::EMBEDDING_SCALE_FEATURE,
    operator::GATED_DELTA_SIGMOID_GATE_FEATURE, operator::GATED_DELTA_TILED_VALUE_HEADS_FEATURE,
    operator::KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE, operator::KV_WRITE_TURBOQUANT_FEATURE,
    operator::MOE_EXPERTS_ACTIVATION_FEATURE, operator::MOE_PER_EXPERT_SCALE_FEATURE,
    operator::MOE_RELU_SQUARED_FEATURE, operator::MOE_SIGMOID_ROUTING_FEATURE,
    operator::NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE, operator::OperatorAttributeValue,
    operator::OperatorFamily, operator::OperatorId, operator::OperatorSpec,
    operator::RMSNORM_PER_HEAD_FEATURE, operator::RMSNORM_WEIGHT_OFFSET_FEATURE,
    operator::RMSNORM_WITHOUT_WEIGHT_FEATURE, operator::ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
    operator::ROPE_PARTIAL_ROTARY_FEATURE, operator::ROPE_YARN_FREQUENCY_SCALING_FEATURE,
    operator::RopeBandedFrequencyScaling, operator::RopeYarnFrequencyScaling,
    operator::SPLIT_PER_HEAD_FEATURE, operator::TensorLayoutKind, operator::TensorRole,
    operator::concat_axis,
};
use magnetar_graph::{
    memory::MemoryAllocationClass, memory::MemoryAllocationId, memory::MemoryAllocationOwner,
    memory::MemoryAllocationRequest, memory::MemoryError, memory::MemoryManager,
    memory::MemoryPlacement, memory::TensorResidency,
};
use magnetar_kernel::{
    kernel::KernelAdvertisement, kernel::KernelCancellationSupport, kernel::KernelError,
    kernel::KernelId, kernel::KernelImplementationFamily, kernel::KernelInvocation,
    kernel::KernelKvCacheMetadata, kernel::KernelMemoryClass, kernel::KernelObservation,
    kernel::KernelObservationKind, kernel::KernelOperatorVersionRange, kernel::KernelResult,
    kernel::KernelResultStatus, kernel::KernelWorkspaceRequirements,
};
use magnetar_provider_api::operator_semantics::{
    self, AttentionByRow, MoeExpertActivation, MoeExpertOptions, MoeRouting, batched_matmul,
    moe_local_experts, row_positions, row_scale, sigmoid, value_heads,
};
use magnetar_provider_api::{
    ExecutionPlanId, HostTensor, KvStorePrecision, ReferenceCpuError, ReferenceCpuErrorCode,
    TurboQuantStoreState,
};
use magnetar_provider_api::{
    PROVIDER_API_VERSION, Provider, ProviderExecutionApi, ProviderMetadata, ProviderRegistry,
    TensorValue, TensorValueAdmissionError,
};
use magnetar_provider_api::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionId,
    ProviderExecutionRequest, ProviderExecutionResult, ProviderExecutionStatus, SchedulingState,
};
use magnetar_provider_api::{
    tensor::TensorLifecycleState, tensor::TensorReadiness, tensor::TensorResource,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};
use turboquant_store::TurboQuantKvStore;

/// Stable, package-qualified Reference CPU Provider identity.
pub const REFERENCE_CPU_PROVIDER_NAME: &str = "magnetar:provider/reference-cpu";

/// How many recent Kernel observations an executor keeps.
pub const KERNEL_OBSERVATION_LOG_CAPACITY: usize = 4096;
pub const REFERENCE_CPU_PROVIDER_VERSION: &str = "0.1.0";
pub const REFERENCE_CPU_PROVIDER_VENDOR: &str = "magnetar";
pub const REFERENCE_CPU_DEVICE_ID: &str = "reference-cpu:host:0";
pub const REFERENCE_CPU_CONFORMANCE_PROFILE: &str = "reference-cpu-conformance-v1";
pub const REFERENCE_CPU_KERNEL_FAMILY: KernelImplementationFamily =
    KernelImplementationFamily::CpuScalar;

/// Reference CPU always ships built into the Runtime binary; it is never
/// loaded as an external dynamic library.
pub const REFERENCE_CPU_BUILT_IN: bool = true;

/// Runtime Provider ABI version range this build of Reference CPU was
/// validated against, expressed as `(min, max)` over [`PROVIDER_API_VERSION`].
pub const REFERENCE_CPU_SUPPORTED_RUNTIME_VERSION_RANGE: (u32, u32) =
    (PROVIDER_API_VERSION, PROVIDER_API_VERSION);

/// Explicit, non-default feature toggles for the Reference CPU Provider.
///
/// Registration decisions must be explicit (never an implicit default), so
/// callers construct flags deliberately rather than relying on `Default`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceCpuFeatureFlags {
    pub attention: bool,
    pub rope: bool,
    pub quantization: bool,
}

impl ReferenceCpuFeatureFlags {
    /// The correctness baseline: attention and RoPE implemented, quantization
    /// explicitly unsupported.
    pub const fn baseline() -> Self {
        Self {
            attention: true,
            rope: true,
            quantization: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Error model
// ---------------------------------------------------------------------------

// `ReferenceCpuError`/`ReferenceCpuErrorCode` are also imported from
// `magnetar_provider_api` rather than redefined here, for the same reason as
// `HostTensor` above: `HostTensor::new`/`HostTensor::rows_cols` (defined in
// `magnetar_provider_api`, since inherent impls must live in the crate that
// defines the type) already return `magnetar_provider_api::ReferenceCpuError`,
// so every kernel below that constructs or inspects a `HostTensor` is
// already working in terms of that type. A locally redefined
// `ReferenceCpuError` would also be unable to carry magnetar-runtime's own
// `impl From<ReferenceCpuError> for KernelError` conversion (used pervasively
// by [`ReferenceCpuExecutor`] below): Rust's orphan rule forbids
// `impl From<Local> for Foreign` just as much as `impl From<Foreign> for
// Foreign`, since `KernelError` is foreign to this crate either way -- that
// conversion can only be written once, in `magnetar_provider_api`, against its
// own canonical `ReferenceCpuError`, and is already available here via
// `.into()`/`?` because the imported type is literally that same type.

// ---------------------------------------------------------------------------
// Host tensor storage (Provider-owned, opaque)
// ---------------------------------------------------------------------------

// `HostTensor` is defined in `magnetar_provider_api` itself (re-exported at its
// crate root), not here: `ProviderExecutionApi::write_tensor`/`read_tensor`/
// `write_tensor_admitted` (in `magnetar-runtime/src/provider.rs`) are typed
// directly against it, as the trait's provisional host-tensor-shaped
// transport ahead of the fully Resource-based rewrite tracked separately
// (task group 5 / Correctif 5). Redefining a same-named, unrelated local
// struct here would not satisfy that trait -- Reference CPU must produce
// and consume the one canonical type the Runtime's generic contract already
// commits to. Imported at the top of this file alongside `ReferenceCpuError`.

fn same_shape(a: &HostTensor, b: &HostTensor) -> Result<(), ReferenceCpuError> {
    if a.shape != b.shape {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("shape mismatch: {:?} vs {:?}", a.shape, b.shape),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Correctness-first numeric kernels (pure functions, independently testable)
// ---------------------------------------------------------------------------

/// Correctness-first matmul: `a @ b` with optional logical transpose of
/// either operand and an explicit accumulation dtype (always `f32` here).
pub fn matmul(
    a: &HostTensor,
    b: &HostTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> Result<HostTensor, ReferenceCpuError> {
    let (a_rows, a_cols) = a.rows_cols()?;
    let (b_rows, b_cols) = b.rows_cols()?;
    let (m, k) = if transpose_a {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let (k2, n) = if transpose_b {
        (b_cols, b_rows)
    } else {
        (b_rows, b_cols)
    };
    if k != k2 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("matmul inner dimension mismatch: {k} vs {k2}"),
        ));
    }
    let (m, k, n) = (m as usize, k as usize, n as usize);
    // Both operands are row-major, so a logical transpose is just a swap of
    // the row and column strides. Hoisting them turns what was a per-element
    // branch inside the innermost loop into two values computed once.
    let (a_row_stride, a_inner_stride) = if transpose_a {
        (1, a_cols as usize)
    } else {
        (a_cols as usize, 1)
    };
    let (b_inner_stride, b_col_stride) = if transpose_b {
        (1, b_cols as usize)
    } else {
        (b_cols as usize, 1)
    };
    let mut out = vec![0.0_f32; m * n];
    // row -> inner -> col keeps the write row and, when b is untransposed, the
    // b row contiguous. The classic row -> col -> inner order walks b with
    // stride n on the innermost loop, which is the cache-hostile direction.
    for row in 0..m {
        let out_row = &mut out[row * n..(row + 1) * n];
        for inner in 0..k {
            // No zero-skip: this kernel is the correctness oracle other
            // Providers are checked against, and skipping a zero would drop
            // the NaN that 0.0 * NaN must produce.
            let a_value = a.data[row * a_row_stride + inner * a_inner_stride];
            let b_base = inner * b_inner_stride;
            for (col, out_value) in out_row.iter_mut().enumerate() {
                *out_value += a_value * b.data[b_base + col * b_col_stride];
            }
        }
    }
    HostTensor::new([m as u64, n as u64], out)
}

/// Correctness-first embedding lookup: `ids` select rows out of `table`.
pub fn embedding_lookup(
    table: &HostTensor,
    ids: &HostTensor,
) -> Result<HostTensor, ReferenceCpuError> {
    let (vocab, dim) = table.rows_cols()?;
    let mut out = Vec::with_capacity(ids.data.len() * dim as usize);
    for &raw_id in &ids.data {
        if raw_id < 0.0 || raw_id.fract() != 0.0 {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ShapeUnsupported,
                format!("token id {raw_id} is not a non-negative integer"),
            ));
        }
        let id = raw_id as u64;
        if id >= vocab {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ShapeUnsupported,
                format!("token id {id} exceeds vocabulary size {vocab}"),
            ));
        }
        let start = (id * dim) as usize;
        out.extend_from_slice(&table.data[start..start + dim as usize]);
    }
    HostTensor::new([ids.data.len() as u64, dim], out)
}

/// The two halves of each of `head_count` equal blocks of the last
/// dimension: the first halves in order, then the second halves.
fn split_heads_in_half(
    input: &HostTensor,
    head_count: u64,
) -> Result<[HostTensor; 2], KernelError> {
    let invalid = |reason: String| KernelError::KernelExecutionFailed { reason };
    let Some((&width, outer)) = input.shape.split_last() else {
        return Err(invalid("split needs at least one dimension".into()));
    };
    if head_count == 0 || width == 0 || !width.is_multiple_of(2 * head_count) {
        return Err(invalid(format!(
            "split of width {width} across {head_count} head(s) needs a multiple of {}",
            2 * head_count
        )));
    }
    let block = (width / head_count) as usize;
    let half = block / 2;
    let mut left = Vec::with_capacity(input.data.len() / 2);
    let mut right = Vec::with_capacity(input.data.len() / 2);
    for chunk in input.data.chunks_exact(block) {
        left.extend_from_slice(&chunk[..half]);
        right.extend_from_slice(&chunk[half..]);
    }
    let mut shape = outer.to_vec();
    shape.push(width / 2);
    let tensor = |data: Vec<f32>| {
        HostTensor::new(shape.clone(), data).map_err(|error| invalid(error.to_string()))
    };
    Ok([tensor(left)?, tensor(right)?])
}

/// Correctness-first RMSNorm with `f32` accumulation.
pub fn rmsnorm(
    input: &HostTensor,
    weight: &HostTensor,
    epsilon: f32,
) -> Result<HostTensor, ReferenceCpuError> {
    let cols = *input.shape.last().ok_or_else(|| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm expects at least one dimension",
        )
    })?;
    if cols == 0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm hidden dimension must be non-zero",
        ));
    }
    if !input.data.len().is_multiple_of(cols as usize) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RMSNorm data length {} is not divisible by hidden dimension {cols}",
                input.data.len()
            ),
        ));
    }
    let rows = input.data.len() / cols as usize;
    let row_weight_stride = if weight.shape == [cols] || weight.shape == [1, cols] {
        0
    } else if weight.shape == input.shape || weight.shape == [rows as u64, cols] {
        cols as usize
    } else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RMSNorm weight shape must be [{cols}], [1, {cols}], input shape {:?}, or [{rows}, {cols}], got {:?}",
                input.shape, weight.shape
            ),
        ));
    };
    if epsilon <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RMSNorm epsilon must be positive",
        ));
    }
    let mut out = vec![0.0_f32; input.data.len()];
    for row in 0..rows {
        let slice = &input.data[row * cols as usize..(row + 1) * cols as usize];
        let weight_base = row * row_weight_stride;
        let weight_values = &weight.data[weight_base..weight_base + cols as usize];
        let mean_square = slice.iter().map(|value| value * value).sum::<f32>() / cols as f32;
        let scale = 1.0 / (mean_square + epsilon).sqrt();
        for (col, value) in slice.iter().enumerate() {
            out[row * cols as usize + col] = value * scale * weight_values[col];
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// Rotary position embedding. Each row divides into `head_count` equal-width
/// blocks of `head_width = cols / head_count` columns; within each block
/// independently, the first `dimension` columns (`dimension <= head_width`,
/// partial RoPE is legal) are rotated in consecutive pairs, using the same
/// per-pair rotation formula for every block. Columns outside a rotated
/// range (partial RoPE's tail, if any) are left unchanged, not zeroed.
///
/// `head_count = 1` reproduces the single-block behavior this function had
/// before `make-first-native-cuda-hot-path-device-resident` exactly:
/// `head_width` becomes `cols`, so this is not a separate code path, just
/// the general case's `head_count = 1` instance.
///
/// The absolute position of row `r` is `position_offset + r`, the same for
/// every block in that row (RoPE's position dimension is per-token, not
/// per-head). The offset is an explicit parameter rather than a default
/// because a decode step passes a single row whose true position is
/// however many tokens precede it: deriving position from the row index
/// alone would rotate every generated token as if it were the first, which
/// is silently wrong rather than an error.
pub fn rope(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_with_pairing(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        RopePairing::Interleaved,
    )
}

/// Which elements of a RoPE head block form each rotated pair, from the
/// portable `rope` Operator's `rotation_pairing` attribute
/// (`fix-rope-rotation-pairing`). Independently maintained, like the rest
/// of this crate's kernels, rather than imported from `magnetar-runtime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    /// Pairs `(2i, 2i + 1)`; the default when the attribute is absent.
    Interleaved,
    /// Pairs `(i, i + dimension / 2)`: Hugging Face `rotate_half`.
    HalfSplit,
}

impl RopePairing {
    /// `None` for an unknown value, which callers reject.
    pub fn from_attribute(value: &str) -> Option<Self> {
        match value {
            "interleaved" => Some(Self::Interleaved),
            "half_split" => Some(Self::HalfSplit),
            _ => None,
        }
    }
}

/// [`rope`] with an explicit [`RopePairing`]: the same angle per pair
/// index, applied to adjacent columns (`Interleaved`) or to columns
/// `dimension / 2` apart (`HalfSplit`).
pub fn rope_with_pairing(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_with_frequency_scaling(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        None,
    )
}

/// [`rope_with_pairing`] with optional banded frequency scaling applied to
/// each pair's inverse frequency ([`RopeBandedFrequencyScaling::scale_frequency`]).
#[allow(clippy::too_many_arguments)]
pub fn rope_with_frequency_scaling(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequency_scaling: Option<&RopeBandedFrequencyScaling>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_partial(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        frequency_scaling,
        None,
    )
}

/// [`rope_with_frequency_scaling`] where only `floor(partial_rotary_factor
/// * dimension / 2)` pairs rotate when the factor is set
/// (`rope.partial_rotary_factor`, `extend-portable-operator-attributes`):
/// the other pairs have frequency 0 and are left unchanged. The pairing
/// and the frequency denominator still span the whole `dimension`.
#[allow(clippy::too_many_arguments)]
pub fn rope_partial(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequency_scaling: Option<&RopeBandedFrequencyScaling>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_scaled(
        input,
        base,
        scale,
        dimension,
        position_offset,
        head_count,
        pairing,
        RopeFrequencies::from_banded(frequency_scaling),
        partial_rotary_factor,
    )
}

/// The per-pair frequency scaling of a `rope` invocation.
#[derive(Clone, Copy, Debug, Default)]
pub enum RopeFrequencies<'a> {
    /// `base^(-2i/dimension)` unchanged.
    #[default]
    Unscaled,
    Banded(&'a RopeBandedFrequencyScaling),
    /// YaRN (`express-latent-attention-forms`), which also multiplies `cos`
    /// and `sin` by its `attention_factor`.
    Yarn(&'a RopeYarnFrequencyScaling),
}

impl<'a> RopeFrequencies<'a> {
    pub fn from_banded(scaling: Option<&'a RopeBandedFrequencyScaling>) -> Self {
        scaling.map_or(Self::Unscaled, Self::Banded)
    }

    fn validate(&self) -> Result<(), ReferenceCpuError> {
        let invalid =
            |reason| ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason);
        match self {
            Self::Unscaled => Ok(()),
            Self::Banded(scaling) => scaling.validate().map_err(invalid),
            Self::Yarn(scaling) => scaling.validate().map_err(invalid),
        }
    }

    /// Each of the `pairs` first rotated pairs' frequency, in `f32` as every
    /// Kernel computes it.
    fn table(&self, base: f32, dimension: u64, pairs: usize) -> Vec<f32> {
        let range = match self {
            Self::Yarn(scaling) => Some(scaling.correction_range(dimension, base)),
            _ => None,
        };
        (0..pairs)
            .map(|pair| {
                let frequency = base.powf(-2.0 * (pair as f32) / dimension as f32);
                match (self, range) {
                    (Self::Banded(scaling), _) => scaling.scale_frequency(frequency),
                    (Self::Yarn(scaling), Some(range)) => {
                        scaling.scale_frequency(frequency, pair, range)
                    }
                    _ => frequency,
                }
            })
            .collect()
    }

    /// The factor on `cos` and `sin`.
    fn amplitude(&self) -> f32 {
        match self {
            Self::Yarn(scaling) => scaling.attention_factor as f32,
            _ => 1.0,
        }
    }
}

/// [`rope_partial`] with any [`RopeFrequencies`].
#[allow(clippy::too_many_arguments)]
pub fn rope_scaled(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_offset: u64,
    head_count: u64,
    pairing: RopePairing,
    frequencies: RopeFrequencies<'_>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    rope_at(
        input,
        base,
        scale,
        dimension,
        |row| position_offset as usize + row,
        head_count,
        pairing,
        frequencies,
        partial_rotary_factor,
    )
}

/// [`rope_scaled`] whose row `row` stands at `position_of(row)`: the rows of
/// one sequence, or one row of as many sequences (`rope-by-row`).
#[allow(clippy::too_many_arguments)]
fn rope_at(
    input: &HostTensor,
    base: f32,
    scale: f32,
    dimension: u64,
    position_of: impl Fn(usize) -> usize,
    head_count: u64,
    pairing: RopePairing,
    frequencies: RopeFrequencies<'_>,
    partial_rotary_factor: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    if partial_rotary_factor
        .is_some_and(|factor| !(factor.is_finite() && factor > 0.0 && factor <= 1.0))
    {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE partial_rotary_factor must lie in (0, 1]",
        ));
    }
    frequencies.validate()?;
    let (rows, cols) = input.rows_cols()?;
    if head_count == 0 || !cols.is_multiple_of(head_count) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RoPE head_count {head_count} must be positive and evenly divide the row width {cols}"
            ),
        ));
    }
    let head_width = cols / head_count;
    if dimension == 0 || !dimension.is_multiple_of(2) || dimension > head_width {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "RoPE dimension {dimension} must be positive, even, and at most the head width {head_width}"
            ),
        ));
    }
    if !base.is_finite() || base <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE base must be finite and positive",
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "RoPE scale must be finite and positive",
        ));
    }
    let mut out = input.data.clone();
    let half = (dimension / 2) as usize;
    let rotated_pairs = partial_rotary_factor.map_or(half, |factor| {
        (factor as f64 * dimension as f64 / 2.0).floor() as usize
    });
    let head_width = head_width as usize;
    let table = frequencies.table(base, dimension, rotated_pairs.min(half));
    let amplitude = frequencies.amplitude();
    // A row's rotations depend on its position and the pair, not the head:
    // computed once per row for every head.
    let mut rotations = Vec::with_capacity(table.len());
    for row in 0..rows as usize {
        let position = (position_of(row) as f32) * scale;
        let row_start = row * cols as usize;
        rotations.clear();
        rotations.extend(table.iter().map(|&frequency| {
            let angle = position * frequency;
            let (sin, cos) = angle.sin_cos();
            (sin * amplitude, cos * amplitude)
        }));
        for head in 0..head_count as usize {
            let col_base = row_start + head * head_width;
            for (pair, &(sin, cos)) in rotations.iter().enumerate() {
                let (first, second) = match pairing {
                    RopePairing::Interleaved => (col_base + 2 * pair, col_base + 2 * pair + 1),
                    RopePairing::HalfSplit => (col_base + pair, col_base + pair + half),
                };
                let a = input.data[first];
                let b = input.data[second];
                out[first] = a * cos - b * sin;
                out[second] = a * sin + b * cos;
            }
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// Numerically stable softmax, applied per row (subtracts the row max before
/// exponentiating).
pub fn softmax_rows(input: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    let (rows, cols) = input.rows_cols()?;
    let mut out = vec![0.0_f32; input.data.len()];
    for row in 0..rows as usize {
        let slice = &input.data[row * cols as usize..(row + 1) * cols as usize];
        let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // A fully masked row (every entry -inf) would make `value - max`
        // NaN for every column and silently poison the output with Ok.
        // Reject it explicitly instead, matching how the other Reference CPU
        // kernels refuse cases they cannot represent.
        if !max.is_finite() {
            return Err(ReferenceCpuError::new(
                ReferenceCpuErrorCode::ExecutionFailed,
                format!("softmax row {row} has no finite entry to normalize"),
            ));
        }
        let exponentials = slice
            .iter()
            .map(|value| (value - max).exp())
            .collect::<Vec<_>>();
        let sum: f32 = exponentials.iter().sum();
        for (col, value) in exponentials.into_iter().enumerate() {
            out[row * cols as usize + col] = value / sum;
        }
    }
    HostTensor::new(input.shape.clone(), out)
}

/// The `attention` Kernel feature advertised when it honours the `key_count`
/// attribute (`append-kv-history-in-place`).
pub const KEY_COUNT_FEATURE: &str = "key-count";

/// The first `count` rows of a rank-2 tensor.
pub fn leading_rows(tensor: &HostTensor, count: u64) -> Result<HostTensor, ReferenceCpuError> {
    let (rows, cols) = tensor.rows_cols()?;
    if count > rows {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("key_count {count} exceeds the {rows} rows of K/V"),
        ));
    }
    HostTensor::new(
        [count, cols],
        tensor.data[..(count * cols) as usize].to_vec(),
    )
    .map_err(|error| {
        ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, error.to_string())
    })
}

/// Writes `rows` over `store`'s rows `row_offset..row_offset + rows`, in
/// place (`kv-write`). Rows outside that range are unchanged.
pub fn kv_write_in_place(
    store: &mut HostTensor,
    rows: &HostTensor,
    row_offset: u64,
) -> Result<(), ReferenceCpuError> {
    let (capacity, width) = store.rows_cols()?;
    let (count, row_width) = rows.rows_cols()?;
    if row_width != width {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("kv-write rows have width {row_width}, the store {width}"),
        ));
    }
    if row_offset
        .checked_add(count)
        .is_none_or(|end| end > capacity)
    {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("kv-write of {count} rows at {row_offset} exceeds the store's {capacity} rows"),
        ));
    }
    let start = (row_offset * width) as usize;
    store.data[start..start + rows.data.len()].copy_from_slice(&rows.data);
    Ok(())
}

/// Simple causal (or unmasked) scaled dot-product attention over `head_count`
/// query heads of `head_dimension` each. `q` has shape
/// `[sequence_length, head_count * head_dimension]`; `k`/`v` have shape
/// `[sequence_length, kv_head_count * head_dimension]`, where `kv_head_count`
/// defaults to `head_count` (standard multi-head attention) but may be
/// smaller as long as it evenly divides `head_count` (grouped-query
/// attention: each group of `head_count / kv_head_count` query heads shares
/// one key/value head). `window_size`, when set, additionally restricts each
/// query to the last `window_size` keys (sliding-window attention).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
) -> Result<HostTensor, ReferenceCpuError> {
    attention_scaled(
        q,
        k,
        v,
        head_count,
        head_dimension,
        kv_head_count,
        window_size,
        causal,
        None,
    )
}

/// [`attention`] whose scores are scaled by `score_scale` instead of
/// `1/sqrt(head_dimension)` when set (`attention.scale`,
/// `extend-portable-operator-attributes`).
#[allow(clippy::too_many_arguments)]
pub fn attention_scaled(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
    score_scale: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    attention_with_value_width(
        q,
        k,
        v,
        head_count,
        head_dimension,
        head_dimension,
        kv_head_count,
        window_size,
        causal,
        score_scale,
    )
}

/// [`attention_scaled`] whose V rows and output are `value_head_dimension`
/// wide per head while Q and K rows are `head_dimension` wide
/// (`attention.value_head_dimension`, `express-latent-attention-forms`).
/// The output is `[T, head_count * value_head_dimension]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_with_value_width(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    value_head_dimension: u64,
    kv_head_count: Option<u64>,
    window_size: Option<u64>,
    causal: bool,
    score_scale: Option<f32>,
) -> Result<HostTensor, ReferenceCpuError> {
    if score_scale.is_some_and(|scale| !scale.is_finite()) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "attention scale must be finite",
        ));
    }
    if value_head_dimension == head_dimension {
        same_shape(k, v)?;
    }
    let kv_head_count = kv_head_count.unwrap_or(head_count);
    if head_count == 0 || head_dimension == 0 || kv_head_count == 0 || value_head_dimension == 0 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "head_count, kv_head_count, and head_dimension must all be positive",
        ));
    }
    if !head_count.is_multiple_of(kv_head_count) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "head_count {head_count} must be an exact multiple of kv_head_count {kv_head_count}"
            ),
        ));
    }
    if window_size == Some(0) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "window_size must be positive; a zero window admits no keys",
        ));
    }
    // The sliding window is anchored at the query position and bounds only the
    // oldest admissible key, which is a complete description of the mask only
    // when the newest admissible key is already the query itself. Bidirectional
    // attention has no such anchor, so the combination has no single defined
    // meaning here and is rejected rather than silently given one.
    if window_size.is_some() && !causal {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "window_size is only defined for causal attention",
        ));
    }
    let (seq_len, q_model_dim) = q.rows_cols()?;
    let (kv_seq_len, kv_model_dim) = k.rows_cols()?;
    if seq_len > kv_seq_len {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!("q sequence length {seq_len} cannot exceed k/v sequence length {kv_seq_len}"),
        ));
    }
    if head_count * head_dimension != q_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "head_count * head_dimension must equal q row width {q_model_dim}, got {head_count} * {head_dimension}"
            ),
        ));
    }
    if kv_head_count * head_dimension != kv_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "kv_head_count * head_dimension must equal k/v row width {kv_model_dim}, got {kv_head_count} * {head_dimension}"
            ),
        ));
    }
    let (v_rows, v_model_dim) = v.rows_cols()?;
    if v_rows != kv_seq_len || kv_head_count * value_head_dimension != v_model_dim {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "v must be [{kv_seq_len}, {kv_head_count} * {value_head_dimension}], got {:?}",
                v.shape
            ),
        ));
    }
    let group_size = (head_count / kv_head_count) as usize;
    let seq_len = seq_len as usize;
    let kv_seq_len = kv_seq_len as usize;
    let q_model_dim = q_model_dim as usize;
    let kv_model_dim = kv_model_dim as usize;
    let head_dimension = head_dimension as usize;
    let value_head_dimension = value_head_dimension as usize;
    let v_model_dim = v_model_dim as usize;
    let out_model_dim = head_count as usize * value_head_dimension;
    let scale = score_scale.unwrap_or(1.0 / (head_dimension as f32).sqrt());
    // Queries are the *last* `seq_len` positions of the sequence the keys
    // cover. For prefill the two lengths match and this offset is zero; for a
    // decode step against a populated cache it is what places the new token at
    // its true position, so causal masking and the sliding window bound the
    // right keys instead of treating the token as if it were at position 0.
    let query_position_offset = kv_seq_len - seq_len;
    let mut out = vec![0.0_f32; seq_len * out_model_dim];
    // Both scratch buffers are rewritten from scratch for every (head, query)
    // pair and carry nothing between iterations, so they are allocated once
    // here instead of twice per pair. Only the admitted key window is ever
    // read, so they are sized to the widest window rather than pre-filled with
    // a sentinel the code never consumes.
    let mut scores = Vec::with_capacity(seq_len);
    let mut exponentials = Vec::with_capacity(seq_len);
    for head in 0..head_count as usize {
        let kv_head = head / group_size;
        let q_offset = head * head_dimension;
        let kv_offset = kv_head * head_dimension;
        for query_index in 0..seq_len {
            let query_position = query_position_offset + query_index;
            let key_upper = if causal {
                query_position + 1
            } else {
                kv_seq_len
            };
            let key_lower = window_size
                .map(|window| query_position.saturating_sub((window as usize).saturating_sub(1)))
                .unwrap_or(0)
                .min(key_upper);
            let query_base = query_index * q_model_dim + q_offset;
            scores.clear();
            for key_index in key_lower..key_upper {
                let key_base = key_index * kv_model_dim + kv_offset;
                let mut dot = 0.0_f32;
                for dim in 0..head_dimension {
                    dot += q.data[query_base + dim] * k.data[key_base + dim];
                }
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            exponentials.clear();
            exponentials.extend(scores.iter().map(|value| (value - max).exp()));
            let sum: f32 = exponentials.iter().sum();
            let value_offset = kv_head * value_head_dimension;
            let out_base = query_index * out_model_dim + head * value_head_dimension;
            for dim in 0..value_head_dimension {
                let mut accumulator = 0.0_f32;
                for (offset, weight) in exponentials.iter().enumerate() {
                    let key_index = key_lower + offset;
                    accumulator +=
                        (weight / sum) * v.data[key_index * v_model_dim + value_offset + dim];
                }
                out[out_base + dim] = accumulator;
            }
        }
    }
    HostTensor::new(vec![seq_len as u64, out_model_dim as u64], out)
}

/// SiLU activation: `x * sigmoid(x)`.
pub fn silu(input: &HostTensor) -> HostTensor {
    let data = input
        .data
        .iter()
        .map(|&x| x * (1.0 / (1.0 + (-x).exp())))
        .collect::<Vec<_>>();
    HostTensor {
        shape: input.shape.clone(),
        data,
    }
}

/// GELU activation using the tanh approximation.
pub fn gelu(input: &HostTensor) -> HostTensor {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let data = input
        .data
        .iter()
        .map(|&x| 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh()))
        .collect::<Vec<_>>();
    HostTensor {
        shape: input.shape.clone(),
        data,
    }
}

/// `a + b`, element-wise. `b` may either exactly match `a`'s shape, or --
/// mirroring `rmsnorm`'s existing row-broadcast convention -- be a single
/// row (`b.shape == [cols]` or `[1, cols]` where `cols` is `a`'s last
/// dimension) broadcast across every row of `a` (real Qwen2/2.5 QKV
/// projection bias: `[seq, dim] + [dim] -> [seq, dim]`). Purely additive
/// over the prior same-shape-only behavior: every call that used to
/// succeed still produces the same result; this only turns some
/// previously-rejected shape pairs into a real, well-defined broadcast.
pub fn add(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    if a.shape == b.shape {
        let data = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| x + y)
            .collect::<Vec<_>>();
        return Ok(HostTensor {
            shape: a.shape.clone(),
            data,
        });
    }
    let cols = *a.shape.last().ok_or_else(|| {
        ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "add expects at least one dimension",
        )
    })?;
    if b.shape != [cols] && b.shape != [1, cols] {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "add expects b to match a's shape {:?} or broadcast as [{cols}]/[1, {cols}], got {:?}",
                a.shape, b.shape
            ),
        ));
    }
    if !a.data.len().is_multiple_of(cols as usize) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "add data length {} is not divisible by broadcast dimension {cols}",
                a.data.len()
            ),
        ));
    }
    let data = a
        .data
        .iter()
        .enumerate()
        .map(|(index, value)| value + b.data[index % cols as usize])
        .collect::<Vec<_>>();
    Ok(HostTensor {
        shape: a.shape.clone(),
        data,
    })
}

pub fn mul(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    same_shape(a, b)?;
    let data = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| x * y)
        .collect::<Vec<_>>();
    Ok(HostTensor {
        shape: a.shape.clone(),
        data,
    })
}

/// Row-wise concatenation: `a` and `b` must share the same trailing
/// (column) dimensions; the result stacks `a`'s rows above `b`'s rows.
/// KV-history concatenation's exact contract
/// (`implement-device-resident-multi-step-cuda-decode`): `a` is the
/// previous steps' historical K/V, `b` is this step's newly computed K/V.
/// Identical to `magnetar-runtime`'s own in-crate copy of this function.
pub fn concat(a: &HostTensor, b: &HostTensor) -> Result<HostTensor, ReferenceCpuError> {
    let Some((&a_rows, a_rest)) = a.shape.split_first() else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "concat expects a to have at least one dimension",
        ));
    };
    let Some((&b_rows, b_rest)) = b.shape.split_first() else {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            "concat expects b to have at least one dimension",
        ));
    };
    if a_rest != b_rest {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::ShapeUnsupported,
            format!(
                "concat expects a and b to share trailing dimensions, got {:?} and {:?}",
                a.shape, b.shape
            ),
        ));
    }
    let mut shape = Vec::with_capacity(a.shape.len());
    shape.push(a_rows + b_rows);
    shape.extend_from_slice(a_rest);
    let mut data = Vec::with_capacity(a.data.len() + b.data.len());
    data.extend_from_slice(&a.data);
    data.extend_from_slice(&b.data);
    Ok(HostTensor { shape, data })
}

pub fn residual_add(
    input: &HostTensor,
    residual: &HostTensor,
) -> Result<HostTensor, ReferenceCpuError> {
    add(input, residual)
}

/// Reference CPU only stores `f32`; any other portable dtype requires an
/// explicit conversion step and is never converted silently.
pub fn dtype_conversion(
    input: &HostTensor,
    from: ComputeDType,
    to: ComputeDType,
) -> Result<HostTensor, ReferenceCpuError> {
    if from != ComputeDType::Float32 || to != ComputeDType::Float32 {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::DTypeUnsupported,
            format!("Reference CPU only supports explicit f32; requested {from:?} -> {to:?}"),
        ));
    }
    Ok(input.clone())
}

/// Reference CPU only stores contiguous, row-major layouts. Any other target
/// layout is explicitly rejected rather than silently reinterpreted. Strided
/// targets get a distinct, clearly-labeled placeholder rejection (strided
/// support is defined but not yet implemented); blocked, paged, and other
/// provider-opaque layouts get the generic unsupported-layout rejection.
pub fn layout_conversion(
    input: &HostTensor,
    from: TensorLayoutKind,
    to: TensorLayoutKind,
) -> Result<HostTensor, ReferenceCpuError> {
    if from == TensorLayoutKind::Contiguous && to == TensorLayoutKind::Contiguous {
        return Ok(input.clone());
    }
    if to == TensorLayoutKind::Strided || from == TensorLayoutKind::Strided {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::LayoutUnsupported,
            format!(
                "strided layout conversion is a defined placeholder, not yet implemented (requested {from:?} -> {to:?})"
            ),
        ));
    }
    Err(ReferenceCpuError::new(
        ReferenceCpuErrorCode::LayoutUnsupported,
        format!("Reference CPU only supports contiguous layout; requested {from:?} -> {to:?}"),
    ))
}

/// Quantized formats are not implemented; this always fails explicitly.
pub fn dequantize_placeholder() -> ReferenceCpuError {
    ReferenceCpuError::new(
        ReferenceCpuErrorCode::DTypeUnsupported,
        "Reference CPU has no quantized kernel implementation",
    )
}

/// Quantization mirrors [`dequantize_placeholder`]: Reference CPU declares
/// the operation explicitly rather than silently accepting a quantized
/// output, but does not implement it in the first scope.
pub fn quantize_placeholder() -> ReferenceCpuError {
    ReferenceCpuError::new(
        ReferenceCpuErrorCode::DTypeUnsupported,
        "Reference CPU has no quantized kernel implementation",
    )
}

// ---------------------------------------------------------------------------
// Fallback policy
// ---------------------------------------------------------------------------

/// Policy inputs that decide whether Reference CPU fallback is permitted for
/// one candidate resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FallbackPolicyContext {
    pub policy_allows_fallback: bool,
    pub dtype_conversion_required: bool,
    pub dtype_conversion_allowed: bool,
    pub layout_conversion_required: bool,
    pub layout_conversion_allowed: bool,
}

impl FallbackPolicyContext {
    /// The strictest default: fallback itself, and any conversion it would
    /// require, must each be explicitly permitted.
    pub const fn new(policy_allows_fallback: bool) -> Self {
        Self {
            policy_allows_fallback,
            dtype_conversion_required: false,
            dtype_conversion_allowed: false,
            layout_conversion_required: false,
            layout_conversion_allowed: false,
        }
    }

    pub const fn with_dtype_conversion(mut self, required: bool, allowed: bool) -> Self {
        self.dtype_conversion_required = required;
        self.dtype_conversion_allowed = allowed;
        self
    }

    pub const fn with_layout_conversion(mut self, required: bool, allowed: bool) -> Self {
        self.layout_conversion_required = required;
        self.layout_conversion_allowed = allowed;
        self
    }
}

/// Whether Reference CPU fallback is permitted for one candidate resource.
///
/// Fallback is denied unless the caller explicitly permits it, is always
/// denied when Resource Affinity forbids host movement, and is denied when it
/// would require a dtype or layout conversion that policy does not allow.
pub fn evaluate_fallback(
    affinity: &ResourceAffinity,
    context: &FallbackPolicyContext,
) -> Result<(), ReferenceCpuError> {
    if !context.policy_allows_fallback {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "Runtime policy does not permit Reference CPU fallback",
        ));
    }
    if matches!(affinity.fallback(), FallbackClass::ProviderPinned) {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "Resource Affinity forbids host movement",
        ));
    }
    if context.dtype_conversion_required && !context.dtype_conversion_allowed {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "fallback would require a dtype conversion that policy forbids",
        ));
    }
    if context.layout_conversion_required && !context.layout_conversion_allowed {
        return Err(ReferenceCpuError::new(
            ReferenceCpuErrorCode::FallbackDenied,
            "fallback would require a layout conversion that policy forbids",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Provider identity, Device, Kernel advertisement
// ---------------------------------------------------------------------------

pub fn reference_cpu_provider_metadata() -> ProviderMetadata {
    ProviderMetadata::new(
        REFERENCE_CPU_PROVIDER_NAME,
        REFERENCE_CPU_PROVIDER_VERSION,
        REFERENCE_CPU_PROVIDER_VENDOR,
        "Correctness-first, host-memory reference implementation of portable Operators",
    )
}

/// Runtime-detected SIMD feature ids, expressed as [`CapabilityId`]s under the
/// `magnetar:cpu-feature/*` namespace so they use the same extensibility
/// point as any other Device execution capability.
#[cfg(target_arch = "x86_64")]
fn detected_simd_capabilities() -> Vec<CapabilityId> {
    let mut features = Vec::new();
    if std::is_x86_feature_detected!("sse4.2") {
        features.push(CapabilityId::new("magnetar:cpu-feature/sse4.2"));
    }
    if std::is_x86_feature_detected!("avx2") {
        features.push(CapabilityId::new("magnetar:cpu-feature/avx2"));
    }
    if std::is_x86_feature_detected!("fma") {
        features.push(CapabilityId::new("magnetar:cpu-feature/fma"));
    }
    features
}

#[cfg(not(target_arch = "x86_64"))]
fn detected_simd_capabilities() -> Vec<CapabilityId> {
    Vec::new()
}

pub fn reference_cpu_device() -> DeviceDescriptor {
    let mut metadata = DeviceMetadata::new(
        DeviceId::new(REFERENCE_CPU_DEVICE_ID),
        "Reference CPU",
        DeviceType::Cpu,
        REFERENCE_CPU_PROVIDER_NAME,
    );
    metadata.vendor = REFERENCE_CPU_PROVIDER_VENDOR.into();
    metadata.architecture = std::env::consts::ARCH.into();
    metadata.compute_units = std::thread::available_parallelism()
        .map(|count| count.get() as u32)
        .unwrap_or(1);
    metadata
        .execution_capabilities
        .extend(detected_simd_capabilities());
    // Mirrors the dtype/layout/memory-class support already advertised at
    // Kernel granularity (see `baseline_advertisement`): Reference CPU only
    // ever executes `f32`, contiguous, host-resident tensors.
    metadata.dtype_support = [ComputeDType::Float32].into_iter().collect();
    metadata.layout_support = [TensorLayoutKind::Contiguous].into_iter().collect();
    metadata.memory_class_support = [KernelMemoryClass::Host].into_iter().collect();
    metadata.execution_limits = DeviceExecutionLimits {
        max_concurrent_operations: Some(metadata.compute_units),
        max_workspace_bytes: Some(1 << 20),
    };
    metadata.pressure = ProviderPressureLevel::Low;
    DeviceDescriptor::new(metadata)
}

fn reference_cpu_kernel_id(operator: OperatorId, name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        name,
        CapabilityVersion::new(1, 0, 0),
        operator,
        KernelOperatorVersionRange::exact(1),
        REFERENCE_CPU_KERNEL_FAMILY,
    )
    .with_conformance_profile(REFERENCE_CPU_CONFORMANCE_PROFILE)
}

fn baseline_advertisement(name: &str, family: OperatorFamily) -> KernelAdvertisement {
    let operator = OperatorId::magnetar(name, 1, family);
    let id = reference_cpu_kernel_id(operator, name);
    let mut advertisement = KernelAdvertisement::new(id)
        .with_dtypes(TensorRole::Input, [ComputeDType::Float32])
        .with_dtypes(TensorRole::Output, [ComputeDType::Float32])
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::Host])
        .with_devices([DeviceBinding::new(DeviceId::new(REFERENCE_CPU_DEVICE_ID))]);
    // Reference CPU executes synchronously and cannot cooperatively cancel
    // mid-kernel, but it does honor a deadline that has already elapsed
    // before dispatch starts (see `execute_invocation`).
    advertisement.cancellation = KernelCancellationSupport::TimeoutOnly;
    // Kernels whose tensors are always rank-2 in this implementation advertise
    // that constraint explicitly; kernels that mix ranks across resources
    // (e.g. embedding's rank-1 ids against its rank-2 table, or RMSNorm's
    // vector/full-shape weights against rank-2 activations) or accept
    // arbitrary rank (elementwise, activations, conversions) are left
    // unconstrained.
    if matches!(name, "matmul" | "rope" | "attention" | "softmax") {
        advertisement.shape.rank = Some(2);
    }
    advertisement
}

/// The initial, correctness-first Reference CPU kernel set. Kernels that are
/// not implemented (quantized formats) are intentionally absent: unsupported
/// Operators are never assumed available just because Reference CPU exists.
pub fn reference_cpu_kernel_advertisements() -> Vec<KernelAdvertisement> {
    let mut attention = baseline_advertisement("attention", OperatorFamily::Attention);
    attention.id.features.insert(KEY_COUNT_FEATURE.to_string());
    // Attention is the one Kernel that genuinely needs scratch space (the
    // per-query score buffer), so it requests it through the Memory
    // Manager rather than allocating it invisibly to the Runtime. It is
    // also not advertised as browser-compatible: Host-class workspace
    // allocation is not meaningful against browser linear memory (see
    // `run_invocation`, which explicitly rejects it on `wasm32`).
    attention.workspace =
        KernelWorkspaceRequirements::required(1 << 20, KernelMemoryClass::Host, 4);
    attention.browser_compatible = false;
    // No incremental/paged KV cache is implemented; state that explicitly
    // rather than leaving the metadata slot silently absent.
    attention.kv_cache = Some(KernelKvCacheMetadata {
        layouts: BTreeSet::new(),
        paged_cache: false,
        append: false,
        read: false,
        dtypes: BTreeSet::new(),
        memory_classes: BTreeSet::new(),
        affinity: None,
    });
    // Honours `scale`, `value_head_dimension` and `value_head_stride`
    // (`cache-latent-attention-history`) and `latent_kv_width`
    // (`chunk-latent-prefills`); reads TurboQuant stores, which hold f32
    // values (`turboquant-kv-history`).
    attention.id.features.extend([
        ATTENTION_SCALE_FEATURE.to_string(),
        ATTENTION_VALUE_HEAD_DIMENSION_FEATURE.to_string(),
        ATTENTION_VALUE_HEAD_STRIDE_FEATURE.to_string(),
        ATTENTION_LATENT_KV_FEATURE.to_string(),
        ATTENTION_TURBOQUANT_KV_FEATURE.to_string(),
        // The keys each query reads (`token_selection`,
        // `support-qwen38-flash-next`).
        ATTENTION_TOKEN_SELECTION_FEATURE.to_string(),
    ]);
    let with_features = |operator: &str, family: OperatorFamily, features: &[&str]| {
        let mut advertisement = baseline_advertisement(operator, family);
        advertisement
            .id
            .features
            .extend(features.iter().map(|feature| feature.to_string()));
        advertisement
    };
    // Every optional form of the layered-model and latent-attention
    // attributes, as the Runtime's own Reference CPU computes them.
    let embedding = with_features(
        "embedding",
        OperatorFamily::Tensor,
        &[EMBEDDING_SCALE_FEATURE],
    );
    let rmsnorm = with_features(
        "rmsnorm",
        OperatorFamily::Normalization,
        &[
            RMSNORM_PER_HEAD_FEATURE,
            RMSNORM_WITHOUT_WEIGHT_FEATURE,
            RMSNORM_WEIGHT_OFFSET_FEATURE,
        ],
    );
    let moe_experts = with_features(
        "moe-experts",
        OperatorFamily::LinearAlgebra,
        &[
            MOE_EXPERTS_ACTIVATION_FEATURE,
            MOE_PER_EXPERT_SCALE_FEATURE,
            MOE_SIGMOID_ROUTING_FEATURE,
            MOE_RELU_SQUARED_FEATURE,
        ],
    );
    let rope = with_features(
        "rope",
        OperatorFamily::PositionEncoding,
        &[
            ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
            ROPE_PARTIAL_ROTARY_FEATURE,
            ROPE_YARN_FREQUENCY_SCALING_FEATURE,
        ],
    );
    // The decode step of several sessions in one pass
    // (`decode-sessions-in-one-pass`). A row of either operator has the bits
    // of its session's own `rope` or `attention` step. A whole pass need not:
    // the vector kernels may round a dense product of several rows and one of
    // a single row differently.
    let rope_by_row = with_features(
        "rope-by-row",
        OperatorFamily::PositionEncoding,
        &[
            ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
            ROPE_PARTIAL_ROTARY_FEATURE,
            ROPE_YARN_FREQUENCY_SCALING_FEATURE,
        ],
    );
    let mut attention_by_row =
        baseline_advertisement("attention-by-row", OperatorFamily::Attention);
    attention_by_row.workspace = attention.workspace.clone();
    attention_by_row.browser_compatible = false;
    let concat = with_features("concat", OperatorFamily::Tensor, &[CONCAT_HEADS_FEATURE]);

    // No `gated-matmul`: the Runtime fuses into it only for a Provider
    // advertising it, and two packed matmuls are what the optimized CPU
    // Provider computes from.
    vec![
        baseline_advertisement("matmul", OperatorFamily::LinearAlgebra),
        baseline_advertisement("matmul-bias", OperatorFamily::LinearAlgebra),
        baseline_advertisement("matmul-residual", OperatorFamily::LinearAlgebra),
        baseline_advertisement("silu-mul", OperatorFamily::Activation),
        baseline_advertisement("gated-matmul", OperatorFamily::LinearAlgebra),
        baseline_advertisement("batched-matmul", OperatorFamily::LinearAlgebra),
        moe_experts,
        baseline_advertisement("row-scale", OperatorFamily::Tensor),
        embedding,
        rmsnorm,
        rope,
        rope_by_row,
        attention,
        attention_by_row,
        baseline_advertisement("encoder-attention", OperatorFamily::Attention),
        baseline_advertisement("differential-attention", OperatorFamily::Attention),
        baseline_advertisement(
            "projected-differential-attention",
            OperatorFamily::Attention,
        ),
        baseline_advertisement("mamba2-mixer", OperatorFamily::LinearAlgebra),
        // Honours `output_gate_type` (Qwen4-Exp's sigmoid gate) and
        // `value_head_order` (the llama.cpp export's tiled value heads).
        with_features(
            "gated-delta-mixer",
            OperatorFamily::LinearAlgebra,
            &[
                GATED_DELTA_SIGMOID_GATE_FEATURE,
                GATED_DELTA_TILED_VALUE_HEADS_FEATURE,
            ],
        ),
        with_features("split", OperatorFamily::Tensor, &[SPLIT_PER_HEAD_FEATURE]),
        baseline_advertisement("gated-residual", OperatorFamily::LinearAlgebra),
        baseline_advertisement("gated-residual-final", OperatorFamily::LinearAlgebra),
        baseline_advertisement("gated-residual-inject", OperatorFamily::Tensor),
        baseline_advertisement("repeat-features", OperatorFamily::Tensor),
        baseline_advertisement("qsa-select", OperatorFamily::Tensor),
        // Honours `gathered_rows` (the n-gram table is read by row).
        with_features(
            "ngram-embedding",
            OperatorFamily::Tensor,
            &[NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE],
        ),
        baseline_advertisement("ngram-ple", OperatorFamily::LinearAlgebra),
        baseline_advertisement("mamba3-mimo", OperatorFamily::LinearAlgebra),
        baseline_advertisement("mamba3-mixer", OperatorFamily::LinearAlgebra),
        baseline_advertisement("token-shift", OperatorFamily::Tensor),
        baseline_advertisement("affine-layernorm", OperatorFamily::Normalization),
        baseline_advertisement("gelu-exact", OperatorFamily::Activation),
        baseline_advertisement("slice-last", OperatorFamily::Tensor),
        baseline_advertisement("remainder-scalar", OperatorFamily::Tensor),
        baseline_advertisement("softmax", OperatorFamily::Activation),
        baseline_advertisement("silu", OperatorFamily::Activation),
        baseline_advertisement("gelu", OperatorFamily::Activation),
        with_features(
            "activation",
            OperatorFamily::Activation,
            &[ACTIVATION_RELU_SQUARED_FEATURE],
        ),
        baseline_advertisement("add", OperatorFamily::Tensor),
        concat,
        // Creates and writes TurboQuant stores (`turboquant-kv-history`),
        // with an exact head (`keep-turboquant-kv-head-exact`).
        with_features(
            "kv-write",
            OperatorFamily::Tensor,
            &[
                KV_WRITE_TURBOQUANT_FEATURE,
                KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE,
            ],
        ),
        baseline_advertisement("mul", OperatorFamily::Tensor),
        baseline_advertisement("residual-add", OperatorFamily::Tensor),
        baseline_advertisement("geodesic-residual", OperatorFamily::Tensor),
        baseline_advertisement("dtype-conversion", OperatorFamily::Tensor),
        baseline_advertisement("layout-conversion", OperatorFamily::Layout),
    ]
}

/// One check within a [`ReferenceCpuConformanceReport`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCpuConformanceCheck {
    pub name: &'static str,
    pub passed: bool,
    pub detail: Option<String>,
}

/// Reference CPU's own conformance report: a small, fixed set of
/// known-input/known-output checks against its Kernel functions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCpuConformanceReport {
    pub profile: &'static str,
    pub checks: Vec<ReferenceCpuConformanceCheck>,
}

impl ReferenceCpuConformanceReport {
    pub fn is_conformant(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }
}

/// Validates the Tensor Resource and Layout contract for the host
/// contiguous case Reference CPU supports: a valid `TensorDescriptor`
/// (shape, dtype, contiguous layout), a lifecycle walk from `Declared` to
/// `Ready`, and a readiness state Kernels can dispatch against, all
/// without touching raw pointers or Provider handles.
fn reference_cpu_tensor_resource_conformance_check() -> ReferenceCpuConformanceCheck {
    let descriptor = TensorDescriptor::materialized(
        ShapeDescriptor::new([2, 2]),
        DTypeDescriptor::portable(ComputeDType::Float32),
    );
    let descriptor_valid = descriptor
        .validate(&TensorDescriptorLimits::default())
        .is_ok();
    let residency = TensorResidency::new(
        TensorResourceId::new("conformance-tensor-resource"),
        MemoryPlacement::HostOrdinary,
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    let host_visible = residency.is_host_visible();
    let mut resource = TensorResource::new(
        TensorResourceId::new("conformance-tensor-resource"),
        descriptor,
        residency,
    );
    let lifecycle_ok = resource
        .transition_to(TensorLifecycleState::Planned)
        .is_ok()
        && resource
            .transition_to(TensorLifecycleState::Allocating)
            .is_ok()
        && resource.mark_ready().is_ok();
    let ready = resource.ensure_usable().is_ok() && resource.readiness == TensorReadiness::Ready;
    let passed = descriptor_valid && host_visible && lifecycle_ok && ready;
    ReferenceCpuConformanceCheck {
        name: "tensor-resource-metadata-and-readiness",
        passed,
        detail: (!passed).then(|| {
            format!(
                "descriptor_valid={descriptor_valid} host_visible={host_visible} lifecycle_ok={lifecycle_ok} ready={ready}"
            )
        }),
    }
}

// ---------------------------------------------------------------------------
// Executor: opaque host storage + ProviderExecutionApi + KernelInvocation execution
// ---------------------------------------------------------------------------

/// What an executor holds under one resource id.
#[derive(Clone, Debug)]
enum StoredTensor {
    Host(HostTensor),
    /// A KV store created in a TurboQuant precision, held as its codes, its
    /// offsets and its exact rows: the Provider's real allocation, which its
    /// `kv_store_stored_bytes` report counts exactly.
    Compact(TurboQuantKvStore),
}

impl StoredTensor {
    /// The f32 values held as they are; `None` for a compact store.
    fn host(&self) -> Option<&HostTensor> {
        match self {
            Self::Host(tensor) => Some(tensor),
            Self::Compact(_) => None,
        }
    }

    fn shape(&self) -> Vec<u64> {
        match self {
            Self::Host(tensor) => tensor.shape.clone(),
            Self::Compact(store) => store.shape().to_vec(),
        }
    }

    /// The f32 values: a compact store goes through its codec.
    fn read_back(&self) -> Option<HostTensor> {
        match self {
            Self::Host(tensor) => Some(tensor.clone()),
            Self::Compact(store) => store.read_back(),
        }
    }
}

/// An `attention-by-row` whose K and V rows are in their stores.
struct RowsWritten<'a> {
    config: AttentionByRow,
    q: HostTensor,
    /// The rows each session held before this one.
    held: Vec<u64>,
    /// The K then the V store of each row.
    stores: &'a [magnetar_kernel::kernel::KernelResource],
    storage: MutexGuard<'a, BTreeMap<TensorResourceId, StoredTensor>>,
}

impl RowsWritten<'_> {
    /// The K and V values row `row` attends to: its session's rows, the one
    /// just written last.
    fn history(&self, row: usize) -> [&[f32]; 2] {
        let len = ((self.held[row] + 1) * self.config.kv_width()) as usize;
        [0, 1].map(|store| {
            let id = &self.stores[2 * row + store].resource.id;
            let tensor = self.storage.get(id).and_then(StoredTensor::host);
            &tensor.expect("checked before the rows were written").data[..len]
        })
    }
}

/// Reference CPU's execution boundary. Holds Provider-owned, opaque tensor
/// storage keyed by [`TensorResourceId`]; the Runtime only ever references
/// resources by identity.
pub struct ReferenceCpuExecutor {
    /// One map for f32 tensors and compact KV stores, so that a write of one
    /// kind replaces the other in a single step: a store of a given id is
    /// either compact or f32, never both.
    storage: Mutex<BTreeMap<TensorResourceId, StoredTensor>>,
    observations: Mutex<Vec<KernelObservation>>,
    submitted: Mutex<BTreeMap<ProviderExecutionId, ProviderExecutionRequest>>,
    /// Results of Kernel invocations submitted through
    /// [`Self::submit_kernel_invocation`], keyed by the
    /// [`ProviderExecutionHandle`] returned at submission time and removed
    /// on the first [`Self::complete_kernel_invocation`] call that consumes
    /// them (single-consumption; task 5.3/Correctif 2 causality).
    kernel_executions: Mutex<BTreeMap<ProviderExecutionId, KernelResult>>,
    /// The current `MemoryManager` allocation backing each resource id
    /// written through [`Self::write_tensor_admitted`], so a later write
    /// to the *same* resource id can release the allocation it replaces
    /// instead of leaving it accounted forever. Resources written through
    /// plain [`Self::write_tensor`] are never tracked here -- that path
    /// remains genuinely unadmitted, unchanged.
    resource_allocations: Mutex<BTreeMap<TensorResourceId, MemoryAllocationId>>,
    /// The f32 KV stores created in a block-codec precision (`bf16`, `q8_0`,
    /// `q4_0`, `q2_0`), with their head width: `kv-write` stores their rows
    /// as their round trip. A TurboQuant store is not here: it is held
    /// compactly in `storage`.
    rounded_stores: Mutex<BTreeMap<TensorResourceId, TurboQuantStoreState>>,
    next_execution_ordinal: AtomicU64,
    /// The Provider identity this executor reports in handles and memory
    /// placements: the Reference CPU's, or the optimized CPU Provider's
    /// when it wraps this executor ([`native`]).
    provider_name: &'static str,
    /// Packed weights and their kernels, when the optimized CPU Provider
    /// wraps this executor; never set for the Reference CPU Provider.
    packed: Option<Arc<dyn native::PackedWeights>>,
}

impl Default for ReferenceCpuExecutor {
    fn default() -> Self {
        Self {
            storage: Mutex::new(BTreeMap::new()),
            observations: Mutex::new(Vec::new()),
            submitted: Mutex::new(BTreeMap::new()),
            kernel_executions: Mutex::new(BTreeMap::new()),
            resource_allocations: Mutex::new(BTreeMap::new()),
            rounded_stores: Mutex::new(BTreeMap::new()),
            next_execution_ordinal: AtomicU64::new(0),
            provider_name: REFERENCE_CPU_PROVIDER_NAME,
            packed: None,
        }
    }
}

impl ReferenceCpuExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_tensor(&self, id: TensorResourceId, tensor: HostTensor) {
        // A tensor written whole is f32, whatever the id held before.
        self.rounded_stores.lock().unwrap().remove(&id);
        self.storage
            .lock()
            .unwrap()
            .insert(id, StoredTensor::Host(tensor));
    }

    /// [`Self::write_tensor`] under a borrowed id: a Kernel's output slot,
    /// rewritten every step, keeps its key instead of a copy of it.
    fn write_tensor_at(&self, id: &TensorResourceId, tensor: HostTensor) {
        // As in `write_tensor`: a tensor written over a block-codec store is
        // f32, and that store's rounding ends.
        self.rounded_stores.lock().unwrap().remove(id);
        let mut storage = self.storage.lock().unwrap();
        match storage.get_mut(id) {
            Some(slot) => *slot = StoredTensor::Host(tensor),
            None => {
                storage.insert(id.clone(), StoredTensor::Host(tensor));
            }
        }
    }

    pub fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        if let Some(stored) = self.storage.lock().unwrap().get(id) {
            return stored.read_back();
        }
        self.packed.as_ref()?.materialize(id)
    }

    /// The bytes this executor persists for `id`, measured from the buffers
    /// it holds (the f32 values, the codes, the offsets and the exact rows),
    /// never from the layout formula. `None` when it does not hold `id`.
    #[cfg(test)]
    pub(crate) fn actual_allocation_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        let storage = self.storage.lock().unwrap();
        let tensor = match storage.get(id)? {
            StoredTensor::Compact(store) => return Some(store.byte_len()),
            StoredTensor::Host(tensor) => tensor,
        };
        let offsets = self
            .rounded_stores
            .lock()
            .unwrap()
            .get(id)
            .map_or(0, |state| state.offsets.len());
        Some(((tensor.data.len() + offsets) * std::mem::size_of::<f32>()) as u64)
    }

    /// Drops a tensor from this executor's opaque storage. Returns `true`
    /// if `id` was present and removed, `false` if it was already absent.
    pub fn release_tensor(&self, id: &TensorResourceId) -> bool {
        self.rounded_stores.lock().unwrap().remove(id);
        self.storage.lock().unwrap().remove(id).is_some()
    }

    /// See [`ProviderExecutionApi::write_zeroed_kv_store`]: a store of zeros
    /// whose `kv-write` rows are stored as their round trip in `precision`;
    /// a TurboQuant store is held as its codes, offsets and exact rows
    /// (`turboquant-kv-history`), the others as f32 values. `false` for a
    /// shape that is not `[capacity, whole heads]` or an unsupported head
    /// width.
    pub fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> bool {
        self.write_zeroed_kv_store_with_exact_head(id, shape, precision, head_dimension, 0)
    }

    /// See [`ProviderExecutionApi::write_zeroed_kv_store_with_exact_head`]:
    /// [`Self::write_zeroed_kv_store`] whose first `exact_rows` rows stay
    /// exact (`keep-turboquant-kv-head-exact`).
    pub fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> bool {
        let [capacity, width] = shape else {
            return false;
        };
        if !precision.supports_head_dimension(head_dimension)
            || !width.is_multiple_of(head_dimension)
        {
            return false;
        }
        if precision.is_turboquant() {
            // Held as its codes, offsets and exact rows: no f32 buffer.
            let Some(store) =
                TurboQuantKvStore::new(precision, head_dimension, *capacity, *width, exact_rows)
            else {
                return false;
            };
            self.rounded_stores.lock().unwrap().remove(id);
            self.storage
                .lock()
                .unwrap()
                .insert(id.clone(), StoredTensor::Compact(store));
            return true;
        }
        let Ok(zeros) = HostTensor::new(
            [*capacity, *width],
            vec![0.0; (*capacity * *width) as usize],
        ) else {
            return false;
        };
        self.write_tensor(id.clone(), zeros);
        if precision != KvStorePrecision::F32 {
            self.rounded_stores.lock().unwrap().insert(
                id.clone(),
                TurboQuantStoreState::new(precision, head_dimension, *width)
                    .with_exact_rows(exact_rows),
            );
        }
        true
    }

    /// The precision a KV store was created in, with its head width, when
    /// it is not f32.
    pub fn kv_store_precision(&self, id: &TensorResourceId) -> Option<(KvStorePrecision, u64)> {
        if let Some(StoredTensor::Compact(store)) = self.storage.lock().unwrap().get(id) {
            return Some((store.precision(), store.head_dimension()));
        }
        self.rounded_stores
            .lock()
            .unwrap()
            .get(id)
            .map(|store| (store.precision, store.head_dimension))
    }

    /// See [`ProviderExecutionApi::release_admitted_tensor`]: releases the
    /// `MemoryManager` allocation this executor tracked for `id` (from a
    /// prior [`Self::write_tensor_admitted`] call), if any, then drops `id`
    /// from storage exactly like [`Self::release_tensor`].
    pub fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> bool {
        if let Some(allocation) = self.resource_allocations.lock().unwrap().remove(id) {
            let _ = memory.release(allocation);
        }
        self.release_tensor(id)
    }

    /// See [`ProviderExecutionApi::write_tensor_admitted`]: admits `tensor`
    /// through `memory` before writing it, and releases whatever allocation
    /// this executor previously admitted for the same `id`, if any.
    pub fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        let byte_size = tensor.data.len() as u64 * std::mem::size_of::<f32>() as u64;
        let allocation = memory.allocate(MemoryAllocationRequest::new(
            class,
            byte_size,
            MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(self.provider_name)),
            owner,
        ))?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(id.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.write_tensor(id, tensor);
        Ok(())
    }

    /// See [`ProviderExecutionApi::read_tensor_value`]: always
    /// [`TensorValue::Host`] -- Reference CPU never declines host
    /// materialization.
    pub fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.read_tensor(id).map(TensorValue::Host)
    }

    /// See [`ProviderExecutionApi::resident_shape`].
    pub fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        if let Some(stored) = self.storage.lock().unwrap().get(id) {
            return Some(stored.shape());
        }
        self.packed.as_ref()?.shape(id)
    }

    /// See [`ProviderExecutionApi::copy_tensor_admitted`]: a `HostTensor`
    /// clone under the new id, admitted with the same admit-then-store
    /// shape [`Self::write_tensor_admitted`] uses, but returning the
    /// allocation id (`write_tensor_admitted`'s own signature predates
    /// this need and stays unchanged for its existing callers). A KV store
    /// keeps its precision and offsets, which the admission counts.
    pub fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        // A compact store is copied as it is held, its codes and offsets
        // admitted at their own size, not expanded to f32.
        let held = self.storage.lock().unwrap().get(from).cloned();
        let tensor = match held {
            Some(tensor) => tensor,
            None => StoredTensor::Host(self.read_tensor(from).ok_or_else(|| {
                TensorValueAdmissionError::Memory(MemoryError::AllocationDenied {
                    reason: format!("copy_tensor_admitted: source resource '{from}' not found"),
                })
            })?),
        };
        let store = self.rounded_stores.lock().unwrap().get(from).cloned();
        let byte_size = match &tensor {
            StoredTensor::Compact(compact) => compact.byte_len(),
            StoredTensor::Host(host) => {
                let offsets = store.as_ref().map_or(0, |store| store.offsets.len());
                ((host.data.len() + offsets) * std::mem::size_of::<f32>()) as u64
            }
        };
        let allocation = memory
            .allocate(MemoryAllocationRequest::new(
                class,
                byte_size,
                MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(self.provider_name)),
                owner,
            ))
            .map_err(TensorValueAdmissionError::Memory)?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(to.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.rounded_stores.lock().unwrap().remove(&to);
        self.storage.lock().unwrap().insert(to.clone(), tensor);
        if let Some(store) = store {
            self.rounded_stores.lock().unwrap().insert(to, store);
        }
        Ok(allocation.id)
    }

    /// See [`ProviderExecutionApi::write_tensor_value`]. Reference CPU only
    /// ever receives [`TensorValue::Host`]; an [`TensorValue::Opaque`] write
    /// (which would mean "store this, but I have no bytes for it") is not
    /// meaningful for a host-visible-only Provider, so it is a documented
    /// no-op rather than a panic. Reference CPU's own storage write is
    /// genuinely infallible (an in-memory map insert), so this always
    /// returns `Ok`; the `Result` shape exists for the trait's general
    /// contract (`generalize-first-native-provider-dispatch`), not because
    /// this Provider can fail here.
    pub fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        if let TensorValue::Host(tensor) = value {
            self.write_tensor(id, tensor);
        }
        Ok(())
    }

    /// See [`ProviderExecutionApi::write_tensor_value_admitted`]. Same
    /// `Opaque`-is-a-no-op reasoning as [`Self::write_tensor_value`]; an
    /// `Opaque` write admits nothing and succeeds trivially, since there is
    /// no byte size to account for it. The `Host` case delegates to
    /// [`Self::write_tensor_admitted`], which already has the correct
    /// admit-then-write shape; wrapped in `TensorValueAdmissionError::Memory`
    /// since that delegate's own failure is always a Memory Manager
    /// admission failure for this Provider (its write is infallible).
    pub fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        match value {
            TensorValue::Host(tensor) => self
                .write_tensor_admitted(memory, id, tensor, class, owner)
                .map_err(TensorValueAdmissionError::Memory),
            TensorValue::Opaque => Ok(()),
        }
    }

    /// The most recent Kernel observations, oldest first, at most
    /// `KERNEL_OBSERVATION_LOG_CAPACITY` of them.
    pub fn observations(&self) -> Vec<KernelObservation> {
        let observations = self.observations.lock().unwrap();
        let start = observations
            .len()
            .saturating_sub(KERNEL_OBSERVATION_LOG_CAPACITY);
        observations[start..].to_vec()
    }

    fn observe(&self, observation: KernelObservation) {
        let mut observations = self.observations.lock().unwrap();
        // Bounded like the Runtime's own observation logs: a resident model
        // records two observations per dispatched Kernel for as long as it
        // serves. Dropping the oldest half at twice the capacity keeps the
        // cost per observation amortized O(1).
        if observations.len() >= 2 * KERNEL_OBSERVATION_LOG_CAPACITY {
            observations.drain(..KERNEL_OBSERVATION_LOG_CAPACITY);
        }
        observations.push(observation);
    }

    /// Runs a small, fixed set of known-input/known-output checks against
    /// this Provider's own correctness-first Kernel functions and records
    /// the result as a Kernel observation. This is Reference CPU's own
    /// conformance report; it is distinct from the shared
    /// `ProviderConformanceSuite` (which exercises Provider/Device/Kernel
    /// contract structure generically, not per-Operator numeric semantics).
    pub fn run_conformance_checks(&self) -> ReferenceCpuConformanceReport {
        let close = |a: &[f32], b: &[f32]| -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
        };
        let mut checks = Vec::new();

        let matmul_result = matmul(
            &HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap(),
            &HostTensor::new([2, 2], [5.0, 6.0, 7.0, 8.0]).unwrap(),
            false,
            false,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "matmul-known-output",
            passed: matches!(&matmul_result, Ok(output) if close(&output.data, &[19.0, 22.0, 43.0, 50.0])),
            detail: matmul_result.err().map(|error| error.to_string()),
        });

        let embedding_result = embedding_lookup(
            &HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap(),
            &HostTensor::new([1], [1.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "embedding-known-output",
            passed: matches!(&embedding_result, Ok(output) if close(&output.data, &[3.0, 4.0])),
            detail: embedding_result.err().map(|error| error.to_string()),
        });

        let rmsnorm_result = rmsnorm(
            &HostTensor::new([1, 2], [3.0, 4.0]).unwrap(),
            &HostTensor::new([2], [1.0, 1.0]).unwrap(),
            1e-6,
        );
        // mean_square = (3^2 + 4^2) / 2 = 12.5; scale = 1 / sqrt(12.5).
        let rmsnorm_scale = 1.0_f32 / 12.5_f32.sqrt();
        checks.push(ReferenceCpuConformanceCheck {
            name: "rmsnorm-known-output",
            passed: matches!(&rmsnorm_result, Ok(output) if close(&output.data, &[3.0 * rmsnorm_scale, 4.0 * rmsnorm_scale])),
            detail: rmsnorm_result.err().map(|error| error.to_string()),
        });

        let rope_result = rope(
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            10000.0,
            1.0,
            2,
            0,
            1,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "rope-baseline-known-output",
            passed: matches!(&rope_result, Ok(output) if close(&output.data, &[1.0, 0.0])),
            detail: rope_result.err().map(|error| error.to_string()),
        });

        let attention_result = attention(
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            &HostTensor::new([1, 2], [1.0, 0.0]).unwrap(),
            &HostTensor::new([1, 2], [5.0, 6.0]).unwrap(),
            1,
            2,
            None,
            None,
            true,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "attention-single-token-known-output",
            passed: matches!(&attention_result, Ok(output) if close(&output.data, &[5.0, 6.0])),
            detail: attention_result.err().map(|error| error.to_string()),
        });

        let softmax_result = softmax_rows(&HostTensor::new([1, 2], [0.0, 0.0]).unwrap());
        checks.push(ReferenceCpuConformanceCheck {
            name: "softmax-uniform-input",
            passed: matches!(&softmax_result, Ok(output) if close(&output.data, &[0.5, 0.5])),
            detail: softmax_result.err().map(|error| error.to_string()),
        });

        let silu_result = silu(&HostTensor::new([1], [0.0]).unwrap());
        checks.push(ReferenceCpuConformanceCheck {
            name: "silu-zero-input",
            passed: close(&silu_result.data, &[0.0]),
            detail: None,
        });

        let add_result = add(
            &HostTensor::new([2], [1.0, 2.0]).unwrap(),
            &HostTensor::new([2], [3.0, 4.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "add-known-output",
            passed: matches!(&add_result, Ok(output) if close(&output.data, &[4.0, 6.0])),
            detail: add_result.err().map(|error| error.to_string()),
        });

        let mul_result = mul(
            &HostTensor::new([2], [2.0, 3.0]).unwrap(),
            &HostTensor::new([2], [4.0, 5.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "mul-known-output",
            passed: matches!(&mul_result, Ok(output) if close(&output.data, &[8.0, 15.0])),
            detail: mul_result.err().map(|error| error.to_string()),
        });

        let residual_add_result = residual_add(
            &HostTensor::new([2], [1.0, 2.0]).unwrap(),
            &HostTensor::new([2], [10.0, 20.0]).unwrap(),
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "residual-add-known-output",
            passed: matches!(&residual_add_result, Ok(output) if close(&output.data, &[11.0, 22.0])),
            detail: residual_add_result.err().map(|error| error.to_string()),
        });

        let dtype_conversion_result = dtype_conversion(
            &HostTensor::new([1], [1.0]).unwrap(),
            ComputeDType::Float32,
            ComputeDType::Float32,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "dtype-conversion-f32-explicit",
            passed: matches!(&dtype_conversion_result, Ok(output) if close(&output.data, &[1.0])),
            detail: dtype_conversion_result.err().map(|error| error.to_string()),
        });

        let layout_conversion_result = layout_conversion(
            &HostTensor::new([1], [1.0]).unwrap(),
            TensorLayoutKind::Contiguous,
            TensorLayoutKind::Contiguous,
        );
        checks.push(ReferenceCpuConformanceCheck {
            name: "layout-conversion-contiguous-explicit",
            passed: matches!(&layout_conversion_result, Ok(output) if close(&output.data, &[1.0])),
            detail: layout_conversion_result
                .err()
                .map(|error| error.to_string()),
        });

        checks.push(reference_cpu_tensor_resource_conformance_check());

        let report = ReferenceCpuConformanceReport {
            profile: REFERENCE_CPU_CONFORMANCE_PROFILE,
            checks,
        };
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelConformanceResult)
                .with_redacted_metadata("profile", report.profile)
                .with_redacted_metadata("passed", report.is_conformant().to_string())
                .with_redacted_metadata("checks", report.checks.len().to_string()),
        );
        report
    }

    fn attribute_float(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: f32,
    ) -> f32 {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Float(value)) => *value as f32,
            _ => default,
        }
    }

    fn attribute_float_opt(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Option<f32> {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Float(value)) => Some(*value as f32),
            _ => None,
        }
    }

    fn attribute_integer(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Option<u64> {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Integer(value)) if *value >= 0 => Some(*value as u64),
            _ => None,
        }
    }

    fn attribute_bool(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: bool,
    ) -> bool {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Boolean(value)) => *value,
            _ => default,
        }
    }

    /// Evaluates [`evaluate_fallback`] and records the decision as a Kernel
    /// observation (considered, then used or failed) so fallback use is
    /// observable rather than silent.
    pub fn evaluate_fallback_observed(
        &self,
        kernel: &KernelId,
        affinity: &ResourceAffinity,
        context: &FallbackPolicyContext,
    ) -> Result<(), ReferenceCpuError> {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelFallbackConsidered)
                .with_kernel(kernel),
        );
        match evaluate_fallback(affinity, context) {
            Ok(()) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelFallbackUsed)
                        .with_kernel(kernel),
                );
                Ok(())
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelFallbackFailed)
                        .with_kernel(kernel)
                        .with_redacted_metadata("error", error.id()),
                );
                Err(error)
            }
        }
    }

    /// Requests scratch-space workspace through the Runtime's
    /// [`MemoryManager`] (used by Kernels, such as `attention`, that
    /// advertise a required workspace) and returns the allocation to attach
    /// to the [`KernelInvocation`] via `with_workspace`.
    pub fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        let provider = ProviderBinding::new(self.provider_name);
        let request = MemoryAllocationRequest::new(
            MemoryAllocationClass::TemporaryWorkspace,
            size_bytes,
            MemoryPlacement::HostOrdinary,
            MemoryAllocationOwner::Provider(provider),
        );
        memory.allocate(request).map(|allocation| allocation.id)
    }

    /// Admits Runtime memory for every declared output of one
    /// [`KernelInvocation`] *before* dispatching it, then executes it and
    /// records tensor residency through the Runtime's [`MemoryManager`], so
    /// Provider materialization can never precede Runtime admission.
    ///
    /// If admission for any output is denied, the Kernel is never dispatched
    /// (`self.execute_invocation` is not called) and no bytes are written
    /// into Provider-owned storage. Reservations already admitted for this
    /// invocation are released before returning.
    pub fn execute_invocation_with_memory_manager(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> KernelResult {
        let provider = ProviderBinding::new(self.provider_name);
        let mut admitted: Vec<(TensorResourceId, MemoryAllocationId)> =
            Vec::with_capacity(invocation.outputs.len());
        // Resource ids a caller already admitted before submission
        // (`MemoryManager::admit_kernel_output`,
        // `unify-provider-output-admission-and-residency`) -- this
        // Provider never self-admitted them (`resource_allocations` has no
        // entry), yet `memory` already has a residency record for them.
        // Honored as-is: no second, Provider-owned allocation, no
        // overwriting the caller's own residency/placement/ownership
        // choice.
        let mut preadmitted: std::collections::BTreeSet<TensorResourceId> =
            std::collections::BTreeSet::new();
        for output in &invocation.outputs {
            let resource = &output.resource;
            // Pre-admitted whenever the residency record names an
            // allocation other than the one this Provider tracks for the
            // id: the caller admitted it, or re-admitted it after this
            // Provider's own last write of the same id (an edge both
            // pre-admitted per step and explicitly written). Self-admitting
            // over it would overwrite the caller's residency record and
            // orphan the caller's allocation once per step
            // (`bound-memory-manager-bookkeeping`); instead the caller's
            // record stays authoritative and this Provider's stale
            // tracking entry for the id is dropped.
            let tracked = self
                .resource_allocations
                .lock()
                .unwrap()
                .get(&resource.id)
                .copied();
            let resident = memory
                .tensor_residency(&resource.id)
                .and_then(|residency| residency.allocation);
            if memory.tensor_residency(&resource.id).is_some() && resident != tracked {
                if let Some(stale) = self
                    .resource_allocations
                    .lock()
                    .unwrap()
                    .remove(&resource.id)
                {
                    let _ = memory.release(stale);
                }
                preadmitted.insert(resource.id.clone());
                continue;
            }
            let byte_size = match resource.descriptor.byte_size() {
                Ok(byte_size) => byte_size,
                Err(error) => {
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "cannot admit output {}: invalid tensor descriptor ({error:?})",
                                resource.id
                            ),
                        },
                    );
                }
            };
            let request = MemoryAllocationRequest::new(
                MemoryAllocationClass::Tensor,
                byte_size,
                MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
                MemoryAllocationOwner::Provider(provider.clone()),
            )
            .with_affinity(resource.affinity.clone());
            match memory.allocate(request) {
                Ok(allocation) => admitted.push((resource.id.clone(), allocation.id)),
                Err(error) => {
                    self.observe(
                        KernelObservation::new(
                            KernelObservationKind::KernelMemoryFeasibilityFailed,
                        )
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                    );
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "memory admission denied for output {}: {error:?}",
                                resource.id
                            ),
                        },
                    );
                }
            }
        }

        let result = self.execute_invocation(advertisement, operator, invocation);
        if result.status != KernelResultStatus::Succeeded {
            for (_, allocation_id) in &admitted {
                let _ = memory.release(*allocation_id);
            }
            return result;
        }
        for resource in &result.updated_resources {
            if preadmitted.contains(&resource.id) {
                // The caller's own residency record is already
                // authoritative -- do not overwrite it with a
                // Provider-chosen placement/affinity, and this Provider
                // does not own its lifecycle (no entry to add to
                // `resource_allocations`).
                continue;
            }
            let Some((_, allocation_id)) = admitted
                .iter()
                .find(|(resource_id, _)| *resource_id == resource.id)
                .map(|(resource_id, allocation_id)| (resource_id.clone(), *allocation_id))
            else {
                continue;
            };
            let _ = memory.record_tensor_residency(
                TensorResidency::new(
                    resource.id.clone(),
                    MemoryPlacement::ProviderOwnedOpaque(provider.clone()),
                    resource.affinity.clone(),
                )
                .with_allocation(allocation_id),
            );
            // Replace-and-release whatever this same resource id's previous
            // Kernel invocation admitted, mirroring `write_tensor_admitted`'s
            // own pattern (`enable-device-resident-kernel-chaining`'s
            // discovered leak fix): a Kernel-internal output id (e.g.
            // `{operation_id}.out`) is stable across every generation step
            // that dispatches the same graph node, so without this, every
            // single node dispatch would admit a fresh `MemoryAllocationId`
            // that nothing ever releases -- an unbounded Memory Manager
            // ledger leak over a long-running session.
            let previous = self
                .resource_allocations
                .lock()
                .unwrap()
                .insert(resource.id.clone(), allocation_id);
            if let Some(previous) = previous {
                let _ = memory.release(previous);
            }
        }
        result
    }

    fn next_provider_execution_id(&self, label: &str) -> ProviderExecutionId {
        let ordinal = self.next_execution_ordinal.fetch_add(1, Ordering::Relaxed);
        ProviderExecutionId::new(format!("{}:{label}:{ordinal}", self.provider_name))
    }

    /// Submits one Runtime-created [`KernelInvocation`] for execution and
    /// returns the [`ProviderExecutionHandle`] that causally identifies it:
    /// since Reference CPU is a synchronous Provider, the numerical work
    /// (via [`Self::execute_invocation_with_memory_manager`]) runs as part
    /// of this call, and the resulting [`KernelResult`] is stored under the
    /// returned handle for a later, single [`Self::complete_kernel_invocation`]
    /// call to observe. No [`ProviderExecutionHandle`] is ever constructed
    /// without a corresponding submission (Correctif 2: Provider submit and
    /// complete are causal, not post-hoc evidence).
    pub fn submit_kernel_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> ProviderExecutionHandle {
        let provider = ProviderBinding::new(self.provider_name);
        let execution_id = self.next_provider_execution_id(invocation.id.as_str());
        let handle = ProviderExecutionHandle {
            id: execution_id.clone(),
            operation: ScheduledOperationId::new(
                self.next_execution_ordinal.load(Ordering::Relaxed),
            ),
            plan: ExecutionPlanId::new(invocation.id.as_str().to_string()),
            provider,
            device: None,
        };
        let result = self.execute_invocation_with_memory_manager(
            advertisement,
            operator,
            invocation,
            memory,
        );
        self.kernel_executions
            .lock()
            .unwrap()
            .insert(execution_id, result);
        handle
    }

    /// Observes the result of a Kernel invocation previously submitted
    /// through [`Self::submit_kernel_invocation`]. Fails with a structured
    /// error if `handle` was never returned by that method, or has already
    /// been completed once (single consumption: the stored result is
    /// removed on success).
    pub fn complete_kernel_invocation(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.kernel_executions
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no Kernel execution is associated with this handle: it was never \
                     submitted through submit_kernel_invocation, or has already been \
                     completed once",
                )
            })
    }

    /// Executes one Runtime-created [`KernelInvocation`] against this
    /// Provider's advertised Kernel, dispatching to the matching pure kernel
    /// function and recording its output(s) in opaque host storage.
    pub fn execute_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
    ) -> KernelResult {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelDispatchStarted)
                .with_kernel(&invocation.kernel)
                .with_invocation(invocation.id.clone()),
        );
        if invocation.deadline_millis == Some(0) {
            let error = KernelError::KernelTimeout;
            self.observe(
                KernelObservation::new(KernelObservationKind::KernelTimeout)
                    .with_kernel(&invocation.kernel)
                    .with_invocation(invocation.id.clone()),
            );
            return KernelResult::failure(invocation.id.clone(), error);
        }
        match advertisement
            .validate_invocation(operator, invocation)
            .and_then(|()| self.run_invocation(invocation))
        {
            Ok(result) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchCompleted)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                );
                result
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchFailed)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone())
                        .with_redacted_metadata("error", error.id()),
                );
                KernelResult::failure(invocation.id.clone(), error)
            }
        }
    }

    fn input_tensor(
        &self,
        invocation: &KernelInvocation,
        index: usize,
    ) -> Result<HostTensor, KernelError> {
        let resource =
            invocation
                .inputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing input at index {index}"),
                })?;
        self.read_tensor(&resource.resource.id)
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: format!(
                    "no materialized data for input resource {}",
                    resource.resource.id
                ),
            })
    }

    fn store_output<'a>(
        &self,
        invocation: &'a KernelInvocation,
        index: usize,
        tensor: HostTensor,
    ) -> Result<&'a TensorResourceDescriptor, KernelError> {
        let resource =
            invocation
                .outputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing output at index {index}"),
                })?;
        self.write_tensor_at(&resource.resource.id, tensor);
        Ok(&resource.resource)
    }

    /// Calls `run` with the `indices` inputs of `invocation`, each borrowed
    /// where it is stored or materialized when it is a packed weight: the
    /// values [`Self::input_tensor`] reads, without copying stored ones.
    /// `run` holds the storage lock, so it must not read or write storage.
    fn with_inputs<R>(
        &self,
        invocation: &KernelInvocation,
        indices: &[usize],
        run: impl FnOnce(&[&HostTensor]) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        let storage = self.storage.lock().unwrap();
        let mut materialized = Vec::new();
        for &index in indices {
            let id = &invocation
                .inputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing input at index {index}"),
                })?
                .resource
                .id;
            let tensor = match storage.get(id) {
                Some(StoredTensor::Host(_)) => continue,
                // A compact store is expanded for this use alone.
                Some(compact) => compact.read_back(),
                None => self
                    .packed
                    .as_ref()
                    .and_then(|packed| packed.materialize(id)),
            }
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: format!("no materialized data for input resource {id}"),
            })?;
            materialized.push((index, tensor));
        }
        let inputs: Vec<&HostTensor> = indices
            .iter()
            .map(|&index| {
                let id = &invocation.inputs[index].resource.id;
                storage
                    .get(id)
                    .and_then(StoredTensor::host)
                    .unwrap_or_else(|| {
                        &materialized
                            .iter()
                            .find(|(at, _)| *at == index)
                            .expect("materialized above")
                            .1
                    })
            })
            .collect();
        run(&inputs)
    }

    /// `matmul` and `matmul-bias` accumulate in f32 only; any other
    /// requested `accumulation_dtype` is rejected rather than ignored.
    fn require_f32_accumulation(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<(), KernelError> {
        if let Some(OperatorAttributeValue::DType(dtype)) = attributes.get("accumulation_dtype")
            && *dtype != ComputeDType::Float32
        {
            return Err(KernelError::KernelDTypeUnsupported {
                dtype: format!("Reference CPU only accumulates in f32; requested {dtype:?}"),
            });
        }
        Ok(())
    }

    /// `kv-write` (`append-kv-history-in-place`): writes the rows into the
    /// store's own storage in place when the output is the store, as it is
    /// for a KV history; otherwise into a copy stored under the output.
    fn run_kv_write(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<TensorResourceDescriptor, KernelError> {
        let mut rows = self.input_tensor(invocation, 1)?;
        let row_offset =
            Self::attribute_integer(&invocation.attributes, "row_offset").ok_or_else(|| {
                KernelError::KernelAttributeUnsupported {
                    attribute: "row_offset".into(),
                }
            })?;
        let store_id = &invocation
            .inputs
            .first()
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: "missing input at index 0".into(),
            })?
            .resource
            .id;
        let output =
            invocation
                .outputs
                .first()
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: "missing output at index 0".into(),
                })?;
        // A block-codec store holds each row as its round trip.
        let rounded = self
            .rounded_stores
            .lock()
            .unwrap()
            .get_mut(store_id)
            .map(|state| {
                (
                    state.write(&rows.data, row_offset),
                    state.precision,
                    state.head_dimension,
                )
            });
        if let Some((stored, precision, head_dimension)) = rounded {
            rows.data = stored.ok_or_else(|| KernelError::KernelAttributeUnsupported {
                attribute: format!(
                    "kv-write rows of {:?} into a {} store of {head_dimension}-wide heads",
                    rows.shape,
                    precision.as_str()
                ),
            })?;
        }
        let mut storage = self.storage.lock().unwrap();
        let store =
            storage
                .get_mut(store_id)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("no materialized data for input resource {store_id}"),
                })?;
        let in_place = output.resource.id == *store_id;
        match store {
            StoredTensor::Host(store) if in_place => {
                kv_write_in_place(store, &rows, row_offset).map_err(KernelError::from)?;
            }
            StoredTensor::Host(store) => {
                let mut copy = store.clone();
                kv_write_in_place(&mut copy, &rows, row_offset).map_err(KernelError::from)?;
                storage.insert(output.resource.id.clone(), StoredTensor::Host(copy));
            }
            // A TurboQuant store persists the rows as codes: in place, or into
            // a compact copy stored under the output, the input keeping its
            // own values. Every check runs before any byte changes.
            StoredTensor::Compact(store) => {
                let [_, width] = store.shape();
                if !rows.data.len().is_multiple_of(width as usize) {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!(
                            "kv-write rows of {:?} into a {} store of {}-wide heads",
                            rows.shape,
                            store.precision().as_str(),
                            store.head_dimension()
                        ),
                    });
                }
                if in_place {
                    store.write_rows(&rows, row_offset)?;
                } else {
                    let mut copy = store.clone();
                    copy.write_rows(&rows, row_offset)?;
                    storage.insert(output.resource.id.clone(), StoredTensor::Compact(copy));
                    drop(storage);
                    self.rounded_stores
                        .lock()
                        .unwrap()
                        .remove(&output.resource.id);
                }
            }
        }
        Ok(output.resource.clone())
    }

    /// The first half of `attention-by-row`: checks the whole invocation,
    /// then writes each row of K and V after the rows its session holds. The
    /// stores stay locked for the attention over them.
    fn write_rows_by_row<'a>(
        &'a self,
        invocation: &'a KernelInvocation,
    ) -> Result<RowsWritten<'a>, KernelError> {
        let failed = |reason: String| KernelError::KernelExecutionFailed { reason };
        let shapes: Vec<&[u64]> = invocation
            .inputs
            .iter()
            .map(|input| &input.resource.descriptor.shape.dimensions[..])
            .collect();
        let config =
            AttentionByRow::new(&invocation.attributes, &shapes).map_err(KernelError::from)?;
        let (leading, stores) = invocation.inputs.split_at(ATTENTION_BY_ROW_LEADING_INPUTS);
        let output = invocation
            .outputs
            .first()
            .ok_or_else(|| failed("missing output at index 0".into()))?;
        let mut ids = BTreeSet::new();
        if !stores.iter().all(|store| ids.insert(&store.resource.id)) {
            return Err(failed("two rows of attention-by-row share a store".into()));
        }
        if leading
            .iter()
            .map(|input| &input.resource.id)
            .chain([&output.resource.id])
            .any(|id| ids.contains(id))
        {
            return Err(failed(
                "attention-by-row stores must be distinct from its other operands".into(),
            ));
        }
        let operand = |index: usize| {
            let tensor = self.input_tensor(invocation, index)?;
            if tensor.shape != shapes[index] {
                return Err(failed(format!(
                    "'{}' holds {:?} where {:?} is declared",
                    leading[index].resource.id, tensor.shape, shapes[index]
                )));
            }
            Ok(tensor)
        };
        let (q, k, v) = (operand(0)?, operand(1)?, operand(2)?);
        let held = row_positions(&operand(3)?, config.rows).map_err(KernelError::from)?;

        let mut storage = self.storage.lock().unwrap();
        {
            // A block-codec store holds rounded rows, which only `kv-write`
            // rounds.
            let rounded = self.rounded_stores.lock().unwrap();
            for (index, store) in stores.iter().enumerate() {
                let (id, shape) = (&store.resource.id, shapes[leading.len() + index]);
                config
                    .check_room(index / 2, held[index / 2], shape[0])
                    .map_err(KernelError::from)?;
                let plain = !rounded.contains_key(id)
                    && storage
                        .get(id)
                        .and_then(StoredTensor::host)
                        .is_some_and(|tensor| tensor.shape == shape);
                if !plain {
                    return Err(failed(format!(
                        "'{id}' is not an f32 KV store of the shape given"
                    )));
                }
            }
        }
        let width = config.kv_width() as usize;
        for (index, store) in stores.iter().enumerate() {
            let (row, rows) = (index / 2, if index % 2 == 0 { &k } else { &v });
            let Some(StoredTensor::Host(tensor)) = storage.get_mut(&store.resource.id) else {
                unreachable!("checked above, under the same lock");
            };
            tensor.data[held[row] as usize * width..][..width]
                .copy_from_slice(&rows.data[row * width..][..width]);
        }
        Ok(RowsWritten {
            config,
            q,
            held,
            stores,
            storage,
        })
    }

    /// `attention-by-row`: each row of Q attends to its own session's rows as
    /// a lone `attention` does.
    fn attention_by_row(&self, invocation: &KernelInvocation) -> Result<HostTensor, KernelError> {
        let written = self.write_rows_by_row(invocation)?;
        let config = written.config;
        let q_width = written.q.data.len() / written.held.len();
        let mut output = Vec::with_capacity(written.q.data.len());
        for (row, query) in written.q.data.chunks_exact(q_width).enumerate() {
            let query = HostTensor::new([1, q_width as u64], query.to_vec())?;
            let rows = written.held[row] + 1;
            let [k, v] = written.history(row);
            let k = HostTensor::new([rows, config.kv_width()], k.to_vec())?;
            let v = HostTensor::new([rows, config.kv_width()], v.to_vec())?;
            let attended = attention_scaled(
                &query,
                &k,
                &v,
                config.head_count,
                config.head_dimension,
                Some(config.kv_head_count),
                config.window_size,
                true,
                config.scale,
            )
            .map_err(KernelError::from)?;
            output.extend(attended.data);
        }
        HostTensor::new(written.q.shape, output).map_err(KernelError::from)
    }

    fn run_invocation(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        self.run_invocation_recording(invocation, true)
    }

    /// Runs `invocation` without building its [`KernelResult`]: a replayed
    /// step's invocations, whose results nothing reads.
    pub(crate) fn run_invocation_unrecorded(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<(), KernelError> {
        self.run_invocation_recording(invocation, false).map(|_| ())
    }

    /// [`Self::run_invocation`]; with `record` false, the result lists no
    /// output (no copies of the output descriptors and ids).
    fn run_invocation_recording(
        &self,
        invocation: &KernelInvocation,
        record: bool,
    ) -> Result<KernelResult, KernelError> {
        let name = invocation.kernel.name.as_str();
        if matches!(
            name,
            "affine-layernorm" | "gelu-exact" | "slice-last" | "remainder-scalar"
        ) && invocation.outputs.iter().any(|output| {
            invocation
                .inputs
                .iter()
                .any(|input| input.resource.id == output.resource.id)
        }) {
            return Err(KernelError::KernelAliasingUnsupported);
        }
        let mut result = KernelResult::success(invocation.id.clone());
        if name == "kv-write" {
            let descriptor = self.run_kv_write(invocation)?;
            if record {
                result
                    .output_readiness
                    .insert(descriptor.id.to_string(), true);
                result.updated_resources.push(descriptor);
            }
            return Ok(result);
        }
        if let Some(packed) = &self.packed
            && let Some(outputs) = packed.run_multi(self, invocation)
        {
            // Every output distinct from the inputs and from each other, as
            // the Reference kernels require.
            let ids: Vec<_> = invocation.outputs.iter().map(|o| &o.resource.id).collect();
            if ids.iter().enumerate().any(|(index, id)| {
                ids[..index].contains(id)
                    || invocation
                        .inputs
                        .iter()
                        .any(|input| &input.resource.id == *id)
            }) {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("{name} outputs must be distinct from all inputs and outputs"),
                });
            }
            let outputs = outputs?;
            if outputs.len() != invocation.outputs.len()
                || outputs
                    .iter()
                    .zip(&invocation.outputs)
                    .any(|(tensor, resource)| {
                        resource.resource.descriptor.shape.dimensions != tensor.shape
                    })
            {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("{name} output descriptor does not match computed shape"),
                });
            }
            for (index, tensor) in outputs.into_iter().enumerate() {
                let descriptor = self.store_output(invocation, index, tensor)?;
                if record {
                    result
                        .output_readiness
                        .insert(descriptor.id.to_string(), true);
                    result.updated_resources.push(descriptor.clone());
                }
            }
            return Ok(result);
        }
        if let Some(packed) = &self.packed
            && let Some(output) = packed.run(self, invocation)
        {
            let descriptor = self.store_output(invocation, 0, output?)?;
            if record {
                result
                    .output_readiness
                    .insert(descriptor.id.to_string(), true);
                result.updated_resources.push(descriptor.clone());
            }
            return Ok(result);
        }
        let output = match name {
            "matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?
            }
            // The Runtime's fused `matmul(a, b) + bias` (`graph_fusion`):
            // exactly the `matmul` and row-broadcast `add` it replaces.
            "matmul-bias" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let bias = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let product =
                    matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?;
                add(&product, &bias).map_err(KernelError::from)?
            }
            // The Runtime's fused `residual + matmul(a, b)`: the matmul, then
            // the `residual-add` it replaces.
            "matmul-residual" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let residual = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let product =
                    matmul(&a, &b, transpose_a, transpose_b).map_err(KernelError::from)?;
                residual_add(&residual, &product).map_err(KernelError::from)?
            }
            // The Runtime's fused `silu(gate) * up`: `silu`, then the `mul`
            // it replaces.
            "silu-mul" => {
                let gate = self.input_tensor(invocation, 0)?;
                let up = self.input_tensor(invocation, 1)?;
                mul(&silu(&gate), &up).map_err(KernelError::from)?
            }
            // `graph_fusion::fuse_gated_matmul`: both matmuls, then the
            // `silu-mul` they fed, as the Runtime's Reference CPU kernel.
            "gated-matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let gate = self.input_tensor(invocation, 1)?;
                let up = self.input_tensor(invocation, 2)?;
                let transpose_a =
                    Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                Self::require_f32_accumulation(&invocation.attributes)?;
                let gate =
                    matmul(&a, &gate, transpose_a, transpose_b).map_err(KernelError::from)?;
                let up = matmul(&a, &up, transpose_a, transpose_b).map_err(KernelError::from)?;
                mul(&silu(&gate), &up).map_err(KernelError::from)?
            }
            "geodesic-residual" => {
                let layer_index = Self::attribute_integer(&invocation.attributes, "layer_index")
                    .and_then(|index| u32::try_from(index).ok())
                    .filter(|index| *index != u32::MAX)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "layer_index".into(),
                    })?;
                magnetar_provider_api::operator_semantics::geodesic_residual(
                    &self.input_tensor(invocation, 0)?,
                    &self.input_tensor(invocation, 1)?,
                    &self.input_tensor(invocation, 2)?,
                    &self.input_tensor(invocation, 3)?,
                    layer_index,
                )
                .map_err(KernelError::from)?
            }
            "batched-matmul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                let groups = Self::attribute_integer(&invocation.attributes, "group_count")
                    .filter(|groups| *groups > 0)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "group_count".into(),
                    })?;
                let transpose_b =
                    Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                batched_matmul(&a, &b, groups, transpose_b).map_err(KernelError::from)?
            }
            "moe-experts" => {
                let h = self.input_tensor(invocation, 0)?;
                let logits = self.input_tensor(invocation, 1)?;
                let gate = self.input_tensor(invocation, 2)?;
                let integer = |name: &str| {
                    Self::attribute_integer(&invocation.attributes, name)
                        .filter(|value| *value > 0)
                        .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: name.into(),
                        })
                };
                let normalize =
                    Self::attribute_bool(&invocation.attributes, "normalize_top_k", false);
                let routing = MoeRouting {
                    experts: integer("experts")?,
                    top_k: integer("top_k")?,
                    normalize,
                };
                let (first, count) = moe_local_experts(&invocation.attributes, routing.experts);
                let activation = match invocation.attributes.get("activation") {
                    None => MoeExpertActivation::Silu,
                    Some(OperatorAttributeValue::String(name)) => {
                        MoeExpertActivation::from_attribute(name).ok_or_else(|| {
                            KernelError::KernelAttributeUnsupported {
                                attribute: format!("moe-experts activation '{name}'"),
                            }
                        })?
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "moe-experts activation must be a string".into(),
                        });
                    }
                };
                let ungated = activation == MoeExpertActivation::ReluSquared;
                let up = if ungated {
                    None
                } else {
                    Some(self.input_tensor(invocation, 3)?)
                };
                let down = self.input_tensor(invocation, if ungated { 3 } else { 4 })?;
                let sigmoid = operator_semantics::sigmoid_routing_from_attributes(
                    &invocation.attributes,
                    routing.top_k,
                )
                .map_err(KernelError::from)?;
                let (bias, per_expert_scale) =
                    match (ungated, sigmoid.is_some(), invocation.inputs.len()) {
                        (false, false, 5) => (None, None),
                        (false, false, 6) => (None, Some(self.input_tensor(invocation, 5)?)),
                        (false, true, 6) => (Some(self.input_tensor(invocation, 5)?), None),
                        (false, true, 7) => (
                            Some(self.input_tensor(invocation, 5)?),
                            Some(self.input_tensor(invocation, 6)?),
                        ),
                        (true, true, 5) => (Some(self.input_tensor(invocation, 4)?), None),
                        (true, true, 6) => (
                            Some(self.input_tensor(invocation, 4)?),
                            Some(self.input_tensor(invocation, 5)?),
                        ),
                        _ => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "moe-experts input count does not match routing".into(),
                            });
                        }
                    };
                let options = MoeExpertOptions {
                    activation,
                    per_expert_scale: per_expert_scale.as_ref(),
                };
                let output = if let (Some(sigmoid), Some(bias)) = (sigmoid, bias.as_ref()) {
                    operator_semantics::moe_experts_local_sigmoid_with(
                        &h,
                        &logits,
                        [&gate, up.as_ref().unwrap_or(&gate), &down],
                        routing,
                        first,
                        count,
                        operator_semantics::MoeSigmoidExpertOptions {
                            experts: options,
                            routing: sigmoid,
                            selection_bias: bias,
                        },
                    )
                } else {
                    operator_semantics::moe_experts_local_with(
                        &h,
                        &logits,
                        [&gate, up.as_ref().unwrap_or(&gate), &down],
                        routing,
                        first,
                        count,
                        options,
                    )
                };
                output.map_err(KernelError::from)?
            }
            "row-scale" => {
                let x = self.input_tensor(invocation, 0)?;
                let scale = self.input_tensor(invocation, 1)?;
                row_scale(&x, &scale).map_err(KernelError::from)?
            }
            "embedding" => {
                let table = self.input_tensor(invocation, 0)?;
                let ids = self.input_tensor(invocation, 1)?;
                let rows = embedding_lookup(&table, &ids).map_err(KernelError::from)?;
                match Self::attribute_float_opt(&invocation.attributes, "scale") {
                    Some(factor) => {
                        operator_semantics::scale(&rows, factor).map_err(KernelError::from)?
                    }
                    None => rows,
                }
            }
            "rmsnorm" => {
                let epsilon = Self::attribute_float(&invocation.attributes, "epsilon", 1e-6);
                // Present head attributes must both be positive integers:
                // a malformed one is refused, never read as absent.
                let head = |name: &str| match invocation.attributes.get(name) {
                    None => Ok(None),
                    Some(OperatorAttributeValue::Integer(value)) if *value > 0 => {
                        Ok(Some(*value as u64))
                    }
                    Some(other) => Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!("rmsnorm {name} {other:?} must be a positive integer"),
                    }),
                };
                let heads = match (head("head_count")?, head("head_dimension")?) {
                    (Some(count), Some(dimension)) => Some((count, dimension)),
                    (None, None) => None,
                    _ => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "rmsnorm head_count and head_dimension go together".into(),
                        });
                    }
                };
                let weighted = invocation.inputs.len() != 1;
                if let Some(OperatorAttributeValue::Boolean(with_scale)) =
                    invocation.attributes.get("with_scale")
                    && *with_scale != weighted
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!(
                            "rmsnorm with_scale {with_scale} contradicts its {} input(s)",
                            invocation.inputs.len()
                        ),
                    });
                }
                // Zero-centered norms scale by `weight_offset + weight`
                // (`support-qwen38-flash-next`).
                let offset = match invocation.attributes.get("weight_offset") {
                    None => None,
                    Some(OperatorAttributeValue::Float(offset)) if offset.is_finite() => {
                        Some(*offset as f32)
                    }
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("rmsnorm weight_offset {other:?}"),
                        });
                    }
                };
                if offset.is_some() && !weighted {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: "rmsnorm weight_offset needs a weight".into(),
                    });
                }
                // The input and weight read where they are stored.
                let indices: &[usize] = if weighted { &[0, 1] } else { &[0] };
                self.with_inputs(invocation, indices, |inputs| {
                    let shifted;
                    let (input, weight) = match (inputs.get(1).copied(), offset) {
                        (Some(weight), Some(offset)) => {
                            shifted = HostTensor::new(
                                weight.shape.clone(),
                                weight
                                    .data
                                    .iter()
                                    .map(|value| value + offset)
                                    .collect::<Vec<_>>(),
                            )
                            .map_err(|error| {
                                KernelError::KernelExecutionFailed {
                                    reason: error.to_string(),
                                }
                            })?;
                            (inputs[0], Some(&shifted))
                        }
                        (weight, _) => (inputs[0], weight),
                    };
                    match (weight, heads) {
                        // Today's form keeps its own weight shapes.
                        (Some(weight), None) => {
                            rmsnorm(input, weight, epsilon).map_err(KernelError::from)
                        }
                        _ => operator_semantics::rmsnorm_blocks(input, weight, epsilon, heads)
                            .map_err(KernelError::from),
                    }
                })?
            }
            "rope" | "rope-by-row" => {
                let base = Self::attribute_float(&invocation.attributes, "base", 10000.0);
                let scale = Self::attribute_float(&invocation.attributes, "scale", 1.0);
                let dimension = Self::attribute_integer(&invocation.attributes, "dimension")
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "dimension".into(),
                    })?;
                // The portable `rope` Operator's attribute schema defines an
                // optional `position_mode` string. Reference CPU only
                // implements the default sequential mode (positions advance by
                // one per row from the offset below); anything else is
                // explicitly rejected rather than silently treated as
                // sequential.
                if let Some(OperatorAttributeValue::String(mode)) =
                    invocation.attributes.get("position_mode")
                    && mode != "sequential"
                {
                    return Err(KernelError::KernelAttributeUnsupported {
                        attribute: format!("position_mode '{mode}' is not implemented"),
                    });
                }
                // Absolute position of the first row. Absent for prefill,
                // where the sequence starts at zero; a decode step carries the
                // number of tokens already in the cache.
                // Read raw rather than through `attribute_integer`, which maps a
                // negative value to `None`. That would make a negative offset
                // indistinguishable from an absent one and silently rotate at
                // position zero, which is the exact failure this attribute
                // exists to prevent.
                let position_offset = match invocation.attributes.get("position_offset") {
                    None => 0,
                    Some(OperatorAttributeValue::Integer(offset)) if *offset >= 0 => *offset as u64,
                    Some(OperatorAttributeValue::Integer(offset)) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("position_offset {offset} must not be negative"),
                        });
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "position_offset must be an integer".into(),
                        });
                    }
                };
                // `make-first-native-cuda-hot-path-device-resident`:
                // absent means single-block, identical to this Kernel's
                // behavior before `head_count` existed.
                let head_count =
                    Self::attribute_integer(&invocation.attributes, "head_count").unwrap_or(1);
                // `fix-rope-rotation-pairing`: absent means interleaved,
                // this Kernel's behavior before the attribute existed.
                let pairing = match invocation.attributes.get("rotation_pairing") {
                    None => RopePairing::Interleaved,
                    Some(OperatorAttributeValue::String(value)) => {
                        RopePairing::from_attribute(value).ok_or_else(|| {
                            KernelError::KernelAttributeUnsupported {
                                attribute: format!("rotation_pairing '{value}' is not implemented"),
                            }
                        })?
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "rotation_pairing must be a string".into(),
                        });
                    }
                };
                let unsupported = |attribute| KernelError::KernelAttributeUnsupported { attribute };
                let yarn = RopeYarnFrequencyScaling::from_attributes(&invocation.attributes)
                    .map_err(unsupported)?;
                let banded = match yarn {
                    Some(_) => None,
                    None => RopeBandedFrequencyScaling::from_attributes(&invocation.attributes)
                        .map_err(unsupported)?,
                };
                let frequencies = match (&yarn, &banded) {
                    (Some(yarn), _) => RopeFrequencies::Yarn(yarn),
                    (None, banded) => RopeFrequencies::from_banded(banded.as_ref()),
                };
                let partial_rotary_factor =
                    Self::attribute_float_opt(&invocation.attributes, "partial_rotary_factor");
                // The input, and each row's position for `rope-by-row`, read
                // where they are stored.
                let indices: &[usize] = if name == "rope-by-row" { &[0, 1] } else { &[0] };
                self.with_inputs(invocation, indices, |inputs| {
                    let input = inputs[0];
                    let positions = match inputs.get(1) {
                        Some(positions) => {
                            let (rows, _) = input.rows_cols().map_err(KernelError::from)?;
                            Some(row_positions(positions, rows).map_err(KernelError::from)?)
                        }
                        None => None,
                    };
                    rope_at(
                        input,
                        base,
                        scale,
                        dimension,
                        |row| match &positions {
                            Some(positions) => positions[row] as usize,
                            None => position_offset as usize + row,
                        },
                        head_count,
                        pairing,
                        frequencies,
                        partial_rotary_factor,
                    )
                    .map_err(KernelError::from)
                })?
            }
            "attention-by-row" => {
                if cfg!(target_arch = "wasm32") {
                    return Err(KernelError::KernelBrowserFeatureUnsupported {
                        feature: "reference-cpu-attention-workspace".into(),
                    });
                }
                self.attention_by_row(invocation)?
            }
            // Each of `head_count` (default 1) blocks of the last dimension
            // splits in half (`split-per-head`, `support-qwen38-flash-next`).
            "split" => {
                if invocation.outputs.len() != 2 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "split requires exactly two outputs".into(),
                    });
                }
                let head_count = match invocation.attributes.get("head_count") {
                    None => 1,
                    Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("split head_count {other:?}"),
                        });
                    }
                };
                let input = self.input_tensor(invocation, 0)?;
                for (index, tensor) in split_heads_in_half(&input, head_count)?
                    .into_iter()
                    .enumerate()
                {
                    if invocation.outputs[index]
                        .resource
                        .descriptor
                        .shape
                        .dimensions
                        != tensor.shape
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: "split output descriptor does not match computed shape".into(),
                        });
                    }
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    if record {
                        result
                            .output_readiness
                            .insert(descriptor.id.to_string(), true);
                        result.updated_resources.push(descriptor.clone());
                    }
                }
                return Ok(result);
            }
            // Qwen4-Exp's blocks (`support-qwen38-flash-next` lot 3), through
            // the shared semantics.
            name @ ("gated-residual"
            | "gated-residual-final"
            | "gated-residual-inject"
            | "repeat-features"
            | "qsa-select"
            | "ngram-embedding"
            | "ngram-ple") => {
                let outputs = &invocation.outputs;
                for (i, output) in outputs.iter().enumerate() {
                    if outputs[..i]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = operator_semantics::hyper_stream_operator(
                    name,
                    &inputs,
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                if outputs.len() != computed.len()
                    || outputs.iter().zip(&computed).any(|(resource, tensor)| {
                        resource.resource.descriptor.shape.dimensions != tensor.shape
                    })
                {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    if record {
                        result
                            .output_readiness
                            .insert(descriptor.id.to_string(), true);
                        result.updated_resources.push(descriptor.clone());
                    }
                }
                return Ok(result);
            }
            name @ ("mamba2-mixer" | "gated-delta-mixer") => {
                if invocation.outputs.len() != 3 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} requires exactly three outputs"),
                    });
                }
                let outputs = &invocation.outputs;
                for (i, output) in outputs.iter().enumerate() {
                    if outputs[..i]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = if name == "mamba2-mixer" {
                    let config =
                        operator_semantics::mamba2_mixer_from_attributes(&invocation.attributes)
                            .map_err(KernelError::from)?;
                    operator_semantics::mamba2_mixer(&inputs, config)
                } else {
                    let config = operator_semantics::gated_delta_mixer_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                    operator_semantics::gated_delta_mixer(&inputs, config)
                }
                .map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    if record {
                        result
                            .output_readiness
                            .insert(descriptor.id.to_string(), true);
                        result.updated_resources.push(descriptor.clone());
                    }
                }
                return Ok(result);
            }
            name @ ("mamba3-mimo" | "mamba3-mixer" | "projected-differential-attention") => {
                if invocation.outputs.len() != 5 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} requires exactly five outputs"),
                    });
                }
                let outputs = &invocation.outputs;
                for (index, output) in outputs.iter().enumerate() {
                    if outputs[..index]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: format!(
                                "{name} outputs must be distinct from all inputs and outputs"
                            ),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed = if name == "mamba3-mimo" {
                    let config =
                        operator_semantics::mamba3_mimo_from_attributes(&invocation.attributes)
                            .map_err(KernelError::from)?;
                    operator_semantics::mamba3_mimo(&inputs, config)
                } else if name == "mamba3-mixer" {
                    let config =
                        operator_semantics::mamba3_mixer_from_attributes(&invocation.attributes)
                            .map_err(KernelError::from)?;
                    operator_semantics::mamba3_mixer(&inputs, config)
                } else {
                    let config =
                        operator_semantics::projected_differential_attention_from_attributes(
                            &invocation.attributes,
                        )
                        .map_err(KernelError::from)?;
                    operator_semantics::projected_differential_attention(&inputs, config)
                }
                .map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} output descriptor does not match computed shape"),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    if record {
                        result
                            .output_readiness
                            .insert(descriptor.id.to_string(), true);
                        result.updated_resources.push(descriptor.clone());
                    }
                }
                return Ok(result);
            }
            "token-shift" => {
                if invocation.inputs.len() != 4 || invocation.outputs.len() != 2 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "token-shift requires four inputs and two outputs".into(),
                    });
                }
                let outputs = &invocation.outputs;
                for (index, output) in outputs.iter().enumerate() {
                    if outputs[..index]
                        .iter()
                        .any(|other| other.resource.id == output.resource.id)
                        || invocation
                            .inputs
                            .iter()
                            .any(|input| input.resource.id == output.resource.id)
                    {
                        return Err(KernelError::KernelExecutionFailed {
                            reason:
                                "token-shift outputs must be distinct from all inputs and outputs"
                                    .into(),
                        });
                    }
                }
                let inputs = (0..invocation.inputs.len())
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                let computed =
                    operator_semantics::token_shift(&inputs).map_err(KernelError::from)?;
                if outputs.iter().zip(&computed).any(|(resource, tensor)| {
                    resource.resource.descriptor.shape.dimensions != tensor.shape
                }) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "token-shift output descriptor does not match computed shape"
                            .into(),
                    });
                }
                for (index, tensor) in computed.into_iter().enumerate() {
                    let descriptor = self.store_output(invocation, index, tensor)?;
                    if record {
                        result
                            .output_readiness
                            .insert(descriptor.id.to_string(), true);
                        result.updated_resources.push(descriptor.clone());
                    }
                }
                return Ok(result);
            }
            "affine-layernorm" => {
                if !(2..=3).contains(&invocation.inputs.len()) {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "affine-layernorm expects scale and optional bias".into(),
                    });
                }
                let epsilon = operator_semantics::affine_layernorm_epsilon(&invocation.attributes)
                    .map_err(KernelError::from)?;
                let input = self.input_tensor(invocation, 0)?;
                let scale = self.input_tensor(invocation, 1)?;
                let bias = if invocation.inputs.len() == 3 {
                    Some(self.input_tensor(invocation, 2)?)
                } else {
                    None
                };
                operator_semantics::affine_layernorm(&input, &scale, bias.as_ref(), epsilon)
                    .map_err(KernelError::from)?
            }
            "gelu-exact" => operator_semantics::gelu_exact(&self.input_tensor(invocation, 0)?)
                .map_err(KernelError::from)?,
            "remainder-scalar" => {
                let divisor = operator_semantics::remainder_scalar_divisor(&invocation.attributes)
                    .map_err(KernelError::from)?;
                operator_semantics::remainder_scalar(&self.input_tensor(invocation, 0)?, divisor)
                    .map_err(KernelError::from)?
            }
            "slice-last" => {
                let (start, width) =
                    operator_semantics::slice_last_attributes(&invocation.attributes)
                        .map_err(KernelError::from)?;
                operator_semantics::slice_last(&self.input_tensor(invocation, 0)?, start, width)
                    .map_err(KernelError::from)?
            }
            "differential-attention" => {
                if invocation.inputs.len() != 4
                    || invocation.outputs.len() != 1
                    || invocation
                        .inputs
                        .iter()
                        .any(|input| input.resource.id == invocation.outputs[0].resource.id)
                {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "differential-attention needs four inputs and a distinct output"
                            .into(),
                    });
                }
                let config = operator_semantics::differential_attention_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                let inputs = (0..4)
                    .map(|index| self.input_tensor(invocation, index))
                    .collect::<Result<Vec<_>, _>>()?;
                operator_semantics::differential_attention(&inputs, config)
                    .map_err(KernelError::from)?
            }
            "encoder-attention" => {
                let config =
                    operator_semantics::encoder_attention_from_attributes(&invocation.attributes)
                        .map_err(KernelError::from)?;
                operator_semantics::encoder_attention(
                    &self.input_tensor(invocation, 0)?,
                    &self.input_tensor(invocation, 1)?,
                    &self.input_tensor(invocation, 2)?,
                    &self.input_tensor(invocation, 3)?,
                    config,
                )
                .map_err(KernelError::from)?
            }
            "attention" => {
                if cfg!(target_arch = "wasm32") {
                    // Attention requires a Memory-Manager-backed workspace
                    // (see the `Host` workspace requirement on its
                    // advertisement); Host-class workspace allocation is not
                    // meaningful against browser linear memory, so this
                    // Kernel is explicitly unsupported there rather than
                    // silently degraded.
                    return Err(KernelError::KernelBrowserFeatureUnsupported {
                        feature: "reference-cpu-attention-workspace".into(),
                    });
                }
                let q = self.input_tensor(invocation, 0)?;
                let k = self.input_tensor(invocation, 1)?;
                let v = self.input_tensor(invocation, 2)?;
                let head_count = Self::attribute_integer(&invocation.attributes, "head_count")
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "head_count".into(),
                    })?;
                let head_dimension =
                    Self::attribute_integer(&invocation.attributes, "head_dimension").ok_or_else(
                        || KernelError::KernelAttributeUnsupported {
                            attribute: "head_dimension".into(),
                        },
                    )?;
                let kv_head_count =
                    Self::attribute_integer(&invocation.attributes, "kv_head_count");
                let window_size = Self::attribute_integer(&invocation.attributes, "window_size");
                let causal = Self::attribute_bool(&invocation.attributes, "causal", false);
                // `attention_mask_kind` is a portable Operator attribute
                // already in the shared schema. Reference CPU supports the
                // two mask kinds expressible without a dedicated mask
                // tensor input (arity is fixed at q/k/v by the shared
                // Operator schema): "causal" and "bidirectional", and
                // requires them to agree with the `causal` boolean.
                if let Some(OperatorAttributeValue::String(mask_kind)) =
                    invocation.attributes.get("attention_mask_kind")
                {
                    let expected_causal = match mask_kind.as_str() {
                        "causal" => true,
                        "bidirectional" => false,
                        other => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "attention_mask_kind '{other}' is not implemented"
                                ),
                            });
                        }
                    };
                    if expected_causal != causal {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!(
                                "attention_mask_kind '{mask_kind}' is inconsistent with causal={causal}"
                            ),
                        });
                    }
                }
                // Only the first `key_count` rows of K and V are the key
                // sequence (`append-kv-history-in-place`).
                let (k, v) = match Self::attribute_integer(&invocation.attributes, "key_count") {
                    None => (k, v),
                    Some(key_count) => (
                        leading_rows(&k, key_count).map_err(KernelError::from)?,
                        leading_rows(&v, key_count).map_err(KernelError::from)?,
                    ),
                };
                // K and V are latent rows, each head's keys and values
                // expanded by the fourth and fifth inputs
                // (`chunk-latent-prefills`).
                let (k, v) = match invocation.attributes.get("latent_kv_width") {
                    None => (k, v),
                    Some(OperatorAttributeValue::Integer(width)) if *width > 0 => {
                        let w_k = self.input_tensor(invocation, 3)?;
                        let w_v = self.input_tensor(invocation, 4)?;
                        (
                            operator_semantics::latent_keys(&k, &w_k, *width as u64, head_count)
                                .map_err(KernelError::from)?,
                            operator_semantics::latent_values(&v, &w_v, *width as u64)
                                .map_err(KernelError::from)?,
                        )
                    }
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "latent_kv_width must be a positive integer".into(),
                        });
                    }
                };
                // V rows and the output may be narrower or wider than Q/K
                // rows (`value_head_dimension`).
                let value_head_dimension = match invocation.attributes.get("value_head_dimension") {
                    None => head_dimension,
                    Some(OperatorAttributeValue::Integer(width)) if *width > 0 => *width as u64,
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "value_head_dimension must be a positive integer".into(),
                        });
                    }
                };
                // V's heads may be wider than the value, which is their
                // leading values (`value_head_stride`).
                let v = match invocation.attributes.get("value_head_stride") {
                    None => v,
                    Some(OperatorAttributeValue::Integer(stride)) if *stride > 0 => value_heads(
                        &v,
                        kv_head_count.unwrap_or(head_count),
                        *stride as u64,
                        value_head_dimension,
                    )
                    .map_err(KernelError::from)?,
                    Some(_) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "value_head_stride must be a positive integer".into(),
                        });
                    }
                };
                // The fourth input lists the key positions each query reads
                // (`token_selection`, `support-qwen38-flash-next`).
                if Self::attribute_bool(&invocation.attributes, "token_selection", false) {
                    for unsupported in [
                        "latent_kv_width",
                        "value_head_dimension",
                        "value_head_stride",
                    ] {
                        if invocation.attributes.contains_key(unsupported) {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "token_selection does not combine with {unsupported}"
                                ),
                            });
                        }
                    }
                    let selection = self.input_tensor(invocation, 3)?;
                    operator_semantics::attention_over_selection(
                        &q,
                        &k,
                        &v,
                        &selection,
                        head_count,
                        head_dimension,
                        kv_head_count,
                        window_size,
                        causal,
                        Self::attribute_float_opt(&invocation.attributes, "scale"),
                    )
                    .map_err(KernelError::from)?
                } else {
                    attention_with_value_width(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        value_head_dimension,
                        kv_head_count,
                        window_size,
                        causal,
                        Self::attribute_float_opt(&invocation.attributes, "scale"),
                    )
                    .map_err(KernelError::from)?
                }
            }
            "softmax" => {
                let input = self.input_tensor(invocation, 0)?;
                softmax_rows(&input).map_err(KernelError::from)?
            }
            "silu" => silu(&self.input_tensor(invocation, 0)?),
            "gelu" => {
                // The portable `gelu` is the tanh approximation.
                match invocation.attributes.get("approximate") {
                    None => {}
                    Some(OperatorAttributeValue::String(value)) if value == "tanh" => {}
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("gelu approximate {other:?} is not implemented"),
                        });
                    }
                }
                gelu(&self.input_tensor(invocation, 0)?)
            }
            "activation" => {
                let input = self.input_tensor(invocation, 0)?;
                let kind = match invocation.attributes.get("kind") {
                    Some(OperatorAttributeValue::String(kind)) => kind.as_str(),
                    _ => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "kind".into(),
                        });
                    }
                };
                let float = |name: &str| {
                    Self::attribute_float_opt(&invocation.attributes, name).ok_or_else(|| {
                        KernelError::KernelAttributeUnsupported {
                            attribute: format!("activation kind '{kind}' needs '{name}'"),
                        }
                    })
                };
                match kind {
                    "silu" => silu(&input),
                    "gelu" => gelu(&input),
                    "sigmoid" => sigmoid(&input),
                    "relu_squared" => {
                        operator_semantics::relu_squared(&input).map_err(KernelError::from)?
                    }
                    "softcap" => operator_semantics::softcap(&input, float("cap")?)
                        .map_err(KernelError::from)?,
                    "scale" => operator_semantics::scale(&input, float("factor")?)
                        .map_err(KernelError::from)?,
                    other => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("activation kind '{other}' is not implemented"),
                        });
                    }
                }
            }
            "add" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                add(&a, &b).map_err(KernelError::from)?
            }
            "mul" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                operator_semantics::mul_broadcast(&a, &b).map_err(KernelError::from)?
            }
            "concat" => {
                let a = self.input_tensor(invocation, 0)?;
                let b = self.input_tensor(invocation, 1)?;
                match concat_axis(&invocation.attributes) {
                    Some(ConcatAxis::Rows) => concat(&a, &b).map_err(KernelError::from)?,
                    // `express-latent-attention-forms`: head by head.
                    Some(ConcatAxis::Heads) => {
                        let head_count =
                            Self::attribute_integer(&invocation.attributes, "head_count")
                                .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                    attribute: "head_count".into(),
                                })?;
                        let second_head_count =
                            Self::attribute_integer(&invocation.attributes, "second_head_count")
                                .unwrap_or(head_count);
                        operator_semantics::concat_heads(&a, &b, head_count, second_head_count)
                            .map_err(KernelError::from)?
                    }
                    None => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: "concat axis must be 'rows' or 'heads'".into(),
                        });
                    }
                }
            }
            "residual-add" => {
                let input = self.input_tensor(invocation, 0)?;
                let residual = self.input_tensor(invocation, 1)?;
                residual_add(&input, &residual).map_err(KernelError::from)?
            }
            "dtype-conversion" => {
                let input = self.input_tensor(invocation, 0)?;
                dtype_conversion(&input, ComputeDType::Float32, ComputeDType::Float32)
                    .map_err(KernelError::from)?
            }
            "layout-conversion" => {
                let input = self.input_tensor(invocation, 0)?;
                layout_conversion(
                    &input,
                    TensorLayoutKind::Contiguous,
                    TensorLayoutKind::Contiguous,
                )
                .map_err(KernelError::from)?
            }
            "quantize" | "dequantize" => return Err(dequantize_placeholder().into()),
            other => {
                return Err(KernelError::KernelNotFound {
                    kernel: other.into(),
                });
            }
        };
        if matches!(
            name,
            "affine-layernorm"
                | "gelu-exact"
                | "slice-last"
                | "remainder-scalar"
                | "differential-attention"
        ) && invocation
            .outputs
            .first()
            .is_none_or(|resource| resource.resource.descriptor.shape.dimensions != output.shape)
        {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!("{name} output descriptor does not match computed shape"),
            });
        }
        let descriptor = self.store_output(invocation, 0, output)?;
        if record {
            result
                .output_readiness
                .insert(descriptor.id.to_string(), true);
            result.updated_resources.push(descriptor.clone());
        }
        Ok(result)
    }
}

impl ProviderExecutionApi for ReferenceCpuExecutor {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = ProviderExecutionHandle::new(
            request.operation,
            request.plan.id.clone(),
            request.provider.clone(),
            request.device.clone(),
        );
        self.submitted
            .lock()
            .unwrap()
            .insert(handle.id.clone(), request);
        Ok(handle)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        if !self.submitted.lock().unwrap().contains_key(&handle.id) {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Observe,
                handle.provider.clone(),
                handle.device.clone(),
                "no submission is associated with this handle: it was never submitted, \
                 or has already been completed and released",
            ));
        }
        Ok(ProviderExecutionStatus::new(
            handle.clone(),
            SchedulingState::Completed,
        ))
    }

    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        Ok(ProviderCancellationOutcome::Unsupported)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        // Single consumption: a handle's submission is removed the first
        // time it is completed, so a second `complete()` call on the same
        // handle -- or a handle that was never `submit()`-ted -- is
        // rejected rather than silently echoed back as evidence of work
        // that never causally happened.
        self.submitted
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no submission is associated with this handle: it was never \
                     submitted, or has already been completed once",
                )
            })?;
        Ok(ProviderExecutionResult::completed(
            handle.clone(),
            Vec::new(),
        ))
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.submitted.lock().unwrap().remove(&handle.id);
        Ok(())
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        Ok(self.submit_kernel_invocation(advertisement, operator, invocation, memory))
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.complete_kernel_invocation(handle)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        // In-memory `Mutex<BTreeMap>` storage: genuinely infallible in
        // practice, unlike a real device Provider's write, but still
        // returns the trait's `Result` shape rather than a bare `()`.
        ReferenceCpuExecutor::write_tensor(self, id, tensor);
        Ok(())
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        ReferenceCpuExecutor::read_tensor(self, id)
    }

    /// Four bytes a value: every weight is kept as `f32`. A compact KV store
    /// is not a weight.
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        let storage = self.storage.lock().unwrap();
        let tensor = storage.get(id)?.host()?;
        Some(std::mem::size_of_val(tensor.data.as_slice()) as u64)
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::release_tensor(self, id))
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::release_admitted_tensor(
            self, memory, id,
        ))
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        ReferenceCpuExecutor::write_tensor_admitted(self, memory, resource_id, tensor, class, owner)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        ReferenceCpuExecutor::read_tensor_value(self, id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        ReferenceCpuExecutor::resident_shape(self, id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        ReferenceCpuExecutor::write_tensor_value(self, id, value)
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        ReferenceCpuExecutor::write_tensor_value_admitted(
            self,
            memory,
            resource_id,
            value,
            class,
            owner,
        )
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        ReferenceCpuExecutor::copy_tensor_admitted(self, memory, from, to, class, owner)
    }

    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::write_zeroed_kv_store(
            self,
            id,
            shape,
            precision,
            head_dimension,
        ))
    }

    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(ReferenceCpuExecutor::write_zeroed_kv_store_with_exact_head(
            self,
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        ))
    }

    /// What a store holds. A TurboQuant store is its codes, one f32 offset a
    /// column and its exact rows as f32 (the default adds the exact rows to
    /// the codes; the offsets are added here). A `bf16`, `q8_0`, `q4_0` or
    /// `q2_0` store is still its f32 values and one offset a column, and an f32
    /// store its f32 values.
    ///
    /// For those two, `_exact_rows` is deliberately not counted: they keep
    /// every row in the f32 buffer `write_zeroed_kv_store_with_exact_head`
    /// allocates, and an exact head is a TurboQuant one.
    fn kv_store_stored_bytes(
        &self,
        precision: KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        if precision.is_turboquant() {
            return precision
                .stored_bytes_with_head(capacity, width, head_dimension, exact_rows)?
                .checked_add(width.checked_mul(f32_bytes)?);
        }
        precision.stored_bytes(capacity, width, head_dimension)?;
        let offsets = u64::from(precision != KvStorePrecision::F32);
        capacity
            .checked_add(offsets)?
            .checked_mul(width)?
            .checked_mul(f32_bytes)
    }

    fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        ReferenceCpuExecutor::allocate_workspace(self, memory, size_bytes)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        ReferenceCpuExecutor::observations(self)
    }
}

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

/// The Reference CPU Provider itself: correctness baseline for portable
/// Operator semantics, enabled explicitly by policy (development, test,
/// conformance, local-runtime, fallback-policy).
pub struct ReferenceCpuProvider {
    metadata: ProviderMetadata,
    device: Arc<DeviceDescriptor>,
    executor: Arc<ReferenceCpuExecutor>,
    features: ReferenceCpuFeatureFlags,
    pressure: Mutex<ProviderPressureLevel>,
}

impl ReferenceCpuProvider {
    pub fn new() -> Self {
        Self::with_features(ReferenceCpuFeatureFlags::baseline())
    }

    pub fn with_features(features: ReferenceCpuFeatureFlags) -> Self {
        Self {
            metadata: reference_cpu_provider_metadata(),
            device: Arc::new(reference_cpu_device()),
            executor: Arc::new(ReferenceCpuExecutor::new()),
            features,
            pressure: Mutex::new(ProviderPressureLevel::Low),
        }
    }

    pub fn features(&self) -> ReferenceCpuFeatureFlags {
        self.features
    }

    pub fn executor(&self) -> Arc<ReferenceCpuExecutor> {
        self.executor.clone()
    }

    /// Reports this Provider's current pressure. Reference CPU has no
    /// automatic load model of its own (it executes synchronously with no
    /// queue), so pressure is reported explicitly by whoever observes real
    /// load (e.g. the Runtime, from concurrent invocation counts) rather
    /// than silently defaulting to `Low` regardless of actual usage.
    pub fn report_pressure(&self, level: ProviderPressureLevel) {
        *self.pressure.lock().unwrap() = level;
    }
}

impl Default for ReferenceCpuProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for ReferenceCpuProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        // Device registration is performed by the Runtime/ProviderLoader via
        // `devices()`; registering here too would double-register them.
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        ProviderHealth::Available
    }

    fn status_snapshot(&self) -> ProviderStatusSnapshot {
        let mut snapshot = ProviderStatusSnapshot::from_health_report(self.health_report());
        snapshot.pressure = *self.pressure.lock().unwrap();
        snapshot
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        vec![self.device.clone()]
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        let mut advertisements = reference_cpu_kernel_advertisements();
        if !self.features.attention {
            advertisements.retain(|advertisement| {
                !matches!(
                    advertisement.id.name.as_str(),
                    "attention" | "attention-by-row"
                )
            });
        }
        if !self.features.rope {
            advertisements.retain(|advertisement| {
                !matches!(advertisement.id.name.as_str(), "rope" | "rope-by-row")
            });
        }
        advertisements
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        // No Runtime-wide provider/device registration observability channel
        // exists yet for any Provider (see `design.md`), so these are
        // recorded on this Provider's own executor, inspectable by tests and
        // by any caller holding the executor handle.
        self.executor.observe(
            KernelObservation::new(KernelObservationKind::ProviderRegistered)
                .with_redacted_metadata("provider", REFERENCE_CPU_PROVIDER_NAME),
        );
        self.executor.observe(
            KernelObservation::new(KernelObservationKind::DeviceDetected)
                .with_redacted_metadata("device", REFERENCE_CPU_DEVICE_ID),
        );
        Ok(())
    }

    fn shutdown(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        Some(self.executor.clone())
    }
}

#[cfg(all(target_pointer_width = "64", not(target_arch = "wasm32")))]
pub mod cpu_kernel_abi;
pub mod native;
mod turboquant_store;

#[cfg(test)]
mod tests;
