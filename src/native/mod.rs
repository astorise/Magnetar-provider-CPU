//! The optimized CPU Provider (`execute-quantized-weights-on-cpu`): a
//! Provider identity of its own, beside the unchanged Reference CPU
//! Provider, that keeps packed weights in their checkpoint encoding and
//! multiplies them with int8 activations across a persistent thread pool
//! ([`quant`]). Every operator it does not optimize runs the Reference
//! CPU kernels, through a [`ReferenceCpuExecutor`] it wraps.
//!
//! Controls (read once per Provider):
//! - [`PACKED_WEIGHTS_ENV`] `=0` declines packed weights (f32 at load);
//! - [`INT8_ACTIVATIONS_ENV`] `=0` keeps f32 activations;
//! - [`THREADS_ENV`] bounds the worker pool;
//! - [`DECODE_THREADS_ENV`] runs one-row Kernels (a decode step) on a pool
//!   of their own, of that many threads (`cores`: one per physical core);
//! - [`SIMD_ENV`] `=scalar` disables the vector kernels;
//! - [`COMPACT_WEIGHTS_ENV`] `=0` keeps every dense weight f32 instead of
//!   storing an exact bfloat16 or F16 one as its 2-byte bits ([`dense`]);
//! - [`STEP_CAPTURE_ENV`] `=0` declines step capture ([`capture`]).

mod capture;
mod dense;
mod pool;
pub mod quant;
mod topology;

use super::*;
use magnetar_provider_api::{
    ExpertTable, ExpertTableWrite, packed_weight::PackedWeight, packed_weight::PackedWeightWrite,
};
use std::sync::OnceLock;

/// Stable, package-qualified optimized CPU Provider identity.
pub use magnetar_provider_api::NATIVE_CPU_PROVIDER_NAME;
pub const NATIVE_CPU_DEVICE_ID: &str = "cpu-native:host:0";
pub const NATIVE_CPU_PROVIDER_VERSION: &str = "0.1.0";
pub const PACKED_WEIGHTS_ENV: &str = "MAGNETAR_CPU_PACKED_WEIGHTS";
pub const INT8_ACTIVATIONS_ENV: &str = "MAGNETAR_CPU_INT8_ACTIVATIONS";
pub const THREADS_ENV: &str = "MAGNETAR_CPU_THREADS";
/// A positive count runs one-row Kernels (a decode step, memory-bound) on
/// a pool of their own of that many threads, `cores` on one thread per
/// physical core ([`topology`]), while Kernels of several rows (a prefill,
/// compute-bound) keep [`THREADS_ENV`]'s pool: a core's second hardware
/// thread helps a prefill and can slow a decode step.
pub const DECODE_THREADS_ENV: &str = "MAGNETAR_CPU_DECODE_THREADS";
pub const SIMD_ENV: &str = "MAGNETAR_CPU_SIMD";
pub const COMPACT_WEIGHTS_ENV: &str = "MAGNETAR_CPU_COMPACT_WEIGHTS";
pub const STEP_CAPTURE_ENV: &str = "MAGNETAR_CPU_STEP_CAPTURE";
/// The capture attribute a replayed bucketed prefill advances by its
/// padding row count (`replay-bucketed-prefill`), as the Runtime and the
/// CUDA Provider name it: row matmuls skip that many trailing rows.
pub const PADDING_ROWS_ATTRIBUTE: &str = "padding_rows";
/// Dense weights at least this large are stored compact when every value
/// is exactly a bfloat16 value, or every value exactly a finite F16 value;
/// smaller ones (biases, norm weights) stay f32.
pub const COMPACT_WEIGHT_MIN_ELEMENTS: usize = 1 << 16;
/// Set to `1` to time every Kernel by name and print the totals when the
/// executor drops (a diagnostic).
pub const PROFILE_ENV: &str = "MAGNETAR_CPU_PROFILE";

/// The vector instruction level the kernels use.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum SimdLevel {
    Scalar,
    Avx2,
}

/// Keep the scalar path on hosts missing any instruction used by a packed
/// kernel. A cap can only reduce the detected set.
fn select_simd(cap: Option<&str>, avx2: bool, fma: bool, f16c: bool) -> SimdLevel {
    if cap != Some("scalar") && avx2 && fma && f16c {
        SimdLevel::Avx2
    } else {
        SimdLevel::Scalar
    }
}

/// The detected level, capped by [`SIMD_ENV`] at first use in this process.
pub fn simd_level() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        let features = (
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("f16c"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let features = (false, false, false);
        select_simd(
            std::env::var(SIMD_ENV).ok().as_deref(),
            features.0,
            features.1,
            features.2,
        )
    })
}

/// What a [`ReferenceCpuExecutor`] wrapped by the optimized CPU Provider
/// consults: packed weights by resource id and the kernels that read them.
pub(crate) trait PackedWeights: Send + Sync {
    /// Runs `invocation` if it reads a packed weight this Provider computes
    /// from directly; `None` lets the Reference CPU kernel run.
    fn run(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<HostTensor, KernelError>>;
    /// Runs `invocation` when it has several outputs this Provider
    /// computes itself (the gated-delta mixer), returning them in order;
    /// `None` lets the Reference CPU kernel run.
    fn run_multi(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<Vec<HostTensor>, KernelError>> {
        let _ = (executor, invocation);
        None
    }
    /// A packed weight's logical values, for a kernel without a packed path.
    fn materialize(&self, id: &TensorResourceId) -> Option<HostTensor>;
    fn shape(&self, id: &TensorResourceId) -> Option<Vec<u64>>;
}

/// How a [`CompactWeight`]'s 16 bits encode its values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Encoding {
    Bf16,
    F16,
}

impl Encoding {
    fn view(self, bits: &[u16]) -> dense::Values<'_> {
        match self {
            Self::Bf16 => dense::Values::Bf16(bits),
            Self::F16 => dense::Values::F16(bits),
        }
    }
}

/// A dense weight whose every value is exactly a bfloat16 value, or exactly
/// a finite F16 value, held as those values' bits
/// (`speed-up-dense-cpu-matmuls`): half the bytes of f32, every value
/// unchanged.
///
/// A weight with more rows than columns is held transposed, so its stored
/// rows are its longer dimension: a decode step's matmul streams a few
/// stored rows side by side, and rows of a few kilobytes (a `[4864, 896]`
/// down projection, a `[151936, 896]` embedding table a tied LM head reads
/// transposed) kept the hardware prefetchers from reaching the bandwidth
/// longer rows reach (locally 21 against 43 GB/s for the down projection,
/// 25 against 46 for such an LM head).
struct CompactWeight {
    /// The logical shape.
    rows: usize,
    cols: usize,
    /// Whether `bits` holds the transpose: `cols` rows of `rows` values.
    transposed: bool,
    /// What `bits` holds; read them through [`Self::values`].
    encoding: Encoding,
    bits: Vec<u16>,
}

impl CompactWeight {
    /// `tensor` compact, when it is a matrix of at least
    /// [`COMPACT_WEIGHT_MIN_ELEMENTS`] exact bfloat16 values, or else of
    /// exact finite F16 values.
    fn of(tensor: &HostTensor) -> Option<Self> {
        let (rows, cols) = tensor.rows_cols().ok()?;
        if tensor.shape.len() != 2 || tensor.data.len() < COMPACT_WEIGHT_MIN_ELEMENTS {
            return None;
        }
        // Each attempt stops at its first inexact value.
        fn encode(values: &[f32], exact: impl Fn(f32) -> Option<u16>) -> Option<Vec<u16>> {
            values.iter().map(|&value| exact(value)).collect()
        }
        let (encoding, bits) = match encode(&tensor.data, dense::exact_bf16_bits) {
            Some(bits) => (Encoding::Bf16, bits),
            None => (Encoding::F16, encode(&tensor.data, dense::exact_f16_bits)?),
        };
        let (rows, cols) = (rows as usize, cols as usize);
        let transposed = rows > cols;
        let bits = if transposed {
            transpose(&bits, rows, cols)
        } else {
            bits
        };
        Some(Self {
            rows,
            cols,
            transposed,
            encoding,
            bits,
        })
    }

    /// The values in their stored order: the only reading of `bits`.
    fn values(&self) -> dense::Values<'_> {
        self.encoding.view(&self.bits)
    }

    /// The stored shape: the logical one, or its transpose.
    fn stored_shape(&self) -> [usize; 2] {
        if self.transposed {
            [self.cols, self.rows]
        } else {
            [self.rows, self.cols]
        }
    }

    /// The logical value at `[row, col]`.
    fn get(&self, row: usize, col: usize) -> f32 {
        let index = if self.transposed {
            col * self.rows + row
        } else {
            row * self.cols + col
        };
        self.values().get(index)
    }

    fn expand(&self) -> HostTensor {
        let bits = if self.transposed {
            std::borrow::Cow::Owned(transpose(&self.bits, self.cols, self.rows))
        } else {
            std::borrow::Cow::Borrowed(&self.bits[..])
        };
        let logical = self.encoding.view(&bits);
        let values: Vec<f32> = (0..bits.len()).map(|index| logical.get(index)).collect();
        HostTensor::new([self.rows as u64, self.cols as u64], values)
            .expect("a compact weight's shape holds its values")
    }
}

/// The transpose of the row-major `rows x cols` matrix `values`, by tiles
/// that keep both sides' reads and writes within a few cache lines.
fn transpose(values: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    const TILE: usize = 64;
    let mut out = vec![0_u16; values.len()];
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    out[c * rows + r] = values[r * cols + c];
                }
            }
        }
    }
    out
}

struct NativeState {
    packed: Mutex<BTreeMap<TensorResourceId, Arc<PackedWeight>>>,
    /// Routed experts kept in the artifact and read by expert
    /// (`support-qwen38-flash-next`, design D11): one projection of every
    /// expert of a layer, never expanded.
    experts: Mutex<BTreeMap<TensorResourceId, Arc<ExpertTable>>>,
    compact: Mutex<BTreeMap<TensorResourceId, Arc<CompactWeight>>>,
    /// While a bucketed prefill replays, its padding row count: row
    /// matmuls of more rows compute only the leading ones, whose results
    /// are the only ones read (`capture-cpu-steps`).
    padding_rows: std::sync::atomic::AtomicUsize,
    pool: pool::Pool,
    /// The pool one-row Kernels run on, when it is not `pool`
    /// ([`DECODE_THREADS_ENV`]).
    decode_pool: Option<pool::Pool>,
    int8_activations: bool,
    /// Packed weights expanded to f32 for a caller or Kernel without a
    /// packed path: count and seconds (reported with [`PROFILE_ENV`]).
    materialized: Mutex<(u64, f64)>,
    /// Where the table-reading `moe-experts` spent its time since the last
    /// [`NativeCpuExecutor::take_profile`].
    expert_times: Mutex<ExpertTimes>,
}

/// Where the `moe-experts` that reads experts from tables spent its time
/// (`support-qwen38-flash-next` task 4.1): the router's choice and the
/// hints, reading the chosen experts' bytes out of their tables (one serial
/// copy per matrix), and the three packed matmuls with the activation and
/// the combine.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpertTimes {
    /// `moe-experts` invocations.
    pub calls: u64,
    /// Experts run, summed over the invocations.
    pub experts: u64,
    /// Bytes read out of the tables.
    pub bytes_read: u64,
    pub route_seconds: f64,
    pub read_seconds: f64,
    pub compute_seconds: f64,
}

/// What [`NativeCpuExecutor::take_profile`] hands back, and resets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuProfile {
    /// Per Kernel name: invocations and seconds, longest first.
    pub kernels: Vec<(String, u64, f64)>,
    /// Packed weights expanded to f32 for a Kernel without a packed path:
    /// count and seconds.
    pub expanded: (u64, f64),
    pub experts: ExpertTimes,
}

/// A dot product in eight independent lanes, so it vectorizes.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// `*mut f32` shared across pool tasks that write disjoint elements.
struct SharedOut(*mut f32);
// SAFETY: every task writes a disjoint set of output elements.
unsafe impl Sync for SharedOut {}

/// How the pool shares out a dense product.
#[derive(Clone, Copy)]
enum Split {
    /// `tasks` blocks of `block` whole rows of an input-major weight, each
    /// summed by its task into its own partial product.
    Rows { tasks: usize, block: usize },
    /// `tasks` blocks of `chunk` output columns.
    Columns { tasks: usize, chunk: usize },
}

impl Split {
    fn tasks(self) -> usize {
        match self {
            Split::Rows { tasks, .. } | Split::Columns { tasks, .. } => tasks,
        }
    }

    /// The partial products a task run leaves to sum: one per row block.
    fn tasks_summed(self) -> usize {
        match self {
            Split::Rows { tasks, .. } => tasks,
            Split::Columns { .. } => 1,
        }
    }
}

/// A dense product `a x W` of `m x k` activations by a weight of `n`
/// outputs, as the pool runs it.
#[derive(Clone, Copy)]
struct DenseProduct<'w> {
    values: dense::Values<'w>,
    m: usize,
    k: usize,
    n: usize,
    /// Whether the weight is stored output-major.
    transpose_b: bool,
    split: Split,
}

/// A dense product after its pool run: `parts` partial products of
/// `m x n` values each, summed in order.
struct Computed {
    values: Vec<f32>,
    parts: usize,
}

impl Computed {
    /// Element `index` of the product, its partial products summed in
    /// order.
    #[inline]
    fn get(&self, len: usize, index: usize) -> f32 {
        let mut sum = self.values[index];
        for part in 1..self.parts {
            sum += self.values[part * len + index];
        }
        sum
    }

    /// The product: its `len` values, its partial products summed in order.
    fn into_sum(mut self, len: usize) -> Vec<f32> {
        let (first, rest) = self.values.split_at_mut(len);
        for partial in rest.chunks_exact(len).take(self.parts - 1) {
            for (out, &value) in first.iter_mut().zip(partial) {
                *out += value;
            }
        }
        self.values.truncate(len);
        self.values
    }
}

impl NativeState {
    /// The pool a Kernel over `rows` rows of activations runs on.
    fn pool_for(&self, rows: usize) -> &pool::Pool {
        match &self.decode_pool {
            Some(pool) if rows == 1 => pool,
            _ => &self.pool,
        }
    }

    fn weight(&self, id: &TensorResourceId) -> Option<Arc<PackedWeight>> {
        self.packed.lock().unwrap().get(id).cloned()
    }

    fn expert_table(&self, id: &TensorResourceId) -> Option<Arc<ExpertTable>> {
        self.experts.lock().unwrap().get(id).cloned()
    }

    fn compact(&self, id: &TensorResourceId) -> Option<Arc<CompactWeight>> {
        self.compact.lock().unwrap().get(id).cloned()
    }

    /// `a`'s rows a row matmul computes, when not all of them: all but a
    /// replayed prefill's padding rows. Every row of a one-row product (a
    /// prefill's LM head reads the one gathered row), or of one no longer
    /// than the padding, is computed.
    fn live_rows(&self, a: &HostTensor) -> Option<HostTensor> {
        let padding = self.padding_rows.load(std::sync::atomic::Ordering::Relaxed);
        let (m, k) = a.rows_cols().ok()?;
        let (m, k) = (m as usize, k as usize);
        if padding == 0 || m <= 1 || padding >= m || a.shape.len() != 2 {
            return None;
        }
        let live = m - padding;
        HostTensor::new([live as u64, k as u64], a.data[..live * k].to_vec()).ok()
    }

    /// A product of `a`'s live rows, back to `rows` rows: the padding rows'
    /// values are zero (never read).
    fn with_padding_rows(product: HostTensor, rows: u64) -> Result<HostTensor, KernelError> {
        let (live, n) = product.rows_cols().map_err(KernelError::from)?;
        if live == rows {
            return Ok(product);
        }
        let mut data = product.data;
        data.resize((rows * n) as usize, 0.0);
        HostTensor::new([rows, n], data).map_err(KernelError::from)
    }

    /// A matmul-family Kernel's sum or residual, after its product.
    fn finish_matmul(
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        mut product: HostTensor,
    ) -> Result<HostTensor, KernelError> {
        let name = invocation.kernel.name.as_str();
        if !matches!(name, "matmul-bias" | "matmul-residual") {
            return Ok(product);
        }
        // Added into the product in place, read where it is stored: the
        // Reference sums value for value (an f32 sum does not depend on
        // its operands' order) without copying either operand.
        let id = &invocation
            .inputs
            .get(2)
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: "missing input at index 2".into(),
            })?
            .resource
            .id;
        {
            let storage = executor.storage.lock().unwrap();
            if let Some(addend) = storage.get(id).and_then(StoredTensor::host)
                && let Some(&cols) = product.shape.last()
            {
                let cols = cols as usize;
                let same = addend.shape == product.shape;
                let row = name == "matmul-bias"
                    && cols > 0
                    && (addend.shape == [cols as u64] || addend.shape == [1, cols as u64]);
                if same {
                    for (value, &term) in product.data.iter_mut().zip(&addend.data) {
                        *value += term;
                    }
                    return Ok(product);
                }
                if row && product.data.len().is_multiple_of(cols) {
                    for values in product.data.chunks_exact_mut(cols) {
                        for (value, &term) in values.iter_mut().zip(&addend.data) {
                            *value += term;
                        }
                    }
                    return Ok(product);
                }
            }
        }
        let addend = executor.input_tensor(invocation, 2)?;
        match name {
            "matmul-bias" => add(&product, &addend),
            _ => residual_add(&addend, &product),
        }
        .map_err(KernelError::from)
    }

    /// A matmul-family Kernel whose weight (input 1) is dense: compact or
    /// f32 (`speed-up-dense-cpu-matmuls`), across the pool. `None` hands
    /// any form it does not handle (a transposed `a`, mismatched shapes) to
    /// the Reference CPU kernel, which reports any error.
    fn dense_matmul(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        id: &TensorResourceId,
    ) -> Option<Result<HostTensor, KernelError>> {
        if cfg!(target_arch = "wasm32")
            || ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_a", false)
            || ReferenceCpuExecutor::require_f32_accumulation(&invocation.attributes).is_err()
        {
            return None;
        }
        let transpose_b =
            ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_b", false);
        let a = match executor.input_tensor(invocation, 0) {
            Ok(a) => a,
            Err(error) => return Some(Err(error)),
        };
        let rows = *a.shape.first()?;
        let a = self.live_rows(&a).unwrap_or(a);
        let product = match self.compact(id) {
            // A weight held transposed is used the other way round.
            Some(weight) => self.dense_product(
                &a,
                weight.values(),
                weight.stored_shape(),
                transpose_b != weight.transposed,
            )?,
            None => {
                let storage = executor.storage.lock().unwrap();
                let b = storage.get(id)?.host()?;
                let (rows, cols) = b.rows_cols().ok()?;
                if b.shape.len() != 2 {
                    return None;
                }
                self.dense_product(
                    &a,
                    dense::Values::F32(&b.data),
                    [rows as usize, cols as usize],
                    transpose_b,
                )?
            }
        };
        Some(product.and_then(|product| {
            Self::finish_matmul(
                executor,
                invocation,
                Self::with_padding_rows(product, rows)?,
            )
        }))
    }

    /// `a x b` for a dense `b` of stored shape `[rows, cols]`: logically
    /// `[k, n]`, or `[n, k]` used transposed.
    fn dense_product(
        &self,
        a: &HostTensor,
        values: dense::Values<'_>,
        shape: [usize; 2],
        transpose_b: bool,
    ) -> Option<Result<HostTensor, KernelError>> {
        let product = self.dense_plan(a, values, shape, transpose_b)?;
        let (m, n) = (product.m, product.n);
        let out = self
            .run_products(&a.data, &[product])
            .pop()?
            .into_sum(m * n);
        Some(HostTensor::new([m as u64, n as u64], out).map_err(KernelError::from))
    }

    /// How the pool shares out `a x b`, for a dense `b` of stored shape
    /// `[rows, cols]`; `None` for mismatched shapes.
    fn dense_plan<'w>(
        &self,
        a: &HostTensor,
        values: dense::Values<'w>,
        shape: [usize; 2],
        transpose_b: bool,
    ) -> Option<DenseProduct<'w>> {
        let (m, k) = a.rows_cols().ok()?;
        let (m, k) = (m as usize, k as usize);
        if a.shape.len() != 2 {
            return None;
        }
        let [rows, cols] = shape;
        let (inner, n) = if transpose_b {
            (cols, rows)
        } else {
            (rows, cols)
        };
        if inner != k || m == 0 || n == 0 || k == 0 {
            return None;
        }
        let threads = self.pool_for(m).threads();
        // An input-major weight narrower than twice `INPUT_MAJOR_COLUMNS`
        // per thread is shared out by blocks of whole rows (contiguous
        // reads), each task summing its block into a partial product (of
        // at most a few megabytes): a block of a few hundred columns per
        // row would read short strided runs, and one of a few thousand
        // left a thread with a smaller share than another (three column
        // blocks of a 4864-column weight across two threads).
        const INPUT_MAJOR_COLUMNS: usize = 2048;
        let split = if !transpose_b
            && threads > 1
            && n < 2 * threads * INPUT_MAJOR_COLUMNS
            && m * n * threads <= 1 << 20
        {
            let tasks = threads.min(k.div_ceil(64)).max(1);
            Split::Rows {
                tasks,
                block: k.div_ceil(tasks),
            }
        } else {
            // Output-major: about eight tasks per thread, of whole groups
            // of sixteen outputs (the decode kernels take them sixteen at
            // a time). Input-major: one wide column block per thread, two
            // when they stay wider than `WIDE_COLUMNS`: a task reads each
            // row's run of its columns, and runs of a few thousand columns
            // (a 151936-column LM head in 2000-column blocks) left the
            // prefetchers behind (locally 27 against 47 GB/s).
            const WIDE_COLUMNS: usize = 16384;
            let chunk = if transpose_b {
                n.div_ceil(16).div_ceil(threads * 8) * 16
            } else {
                let blocks = if n >= 2 * threads * WIDE_COLUMNS {
                    2 * threads
                } else {
                    threads
                };
                n.div_ceil(blocks).next_multiple_of(16)
            };
            Split::Columns {
                tasks: n.div_ceil(chunk),
                chunk,
            }
        };
        Some(DenseProduct {
            values,
            m,
            k,
            n,
            transpose_b,
            split,
        })
    }

    /// `products` of the same activations `a`, in one pool run: each
    /// one's tasks as it would run alone, so each product's values do not
    /// depend on what it ran with.
    fn run_products(&self, a: &[f32], products: &[DenseProduct<'_>]) -> Vec<Computed> {
        let level = simd_level();
        let mut buffers: Vec<Vec<f32>> = products
            .iter()
            .map(|product| vec![0.0_f32; product.split.tasks_summed() * product.m * product.n])
            .collect();
        let shared: Vec<SharedOut> = buffers
            .iter_mut()
            .map(|buffer| SharedOut(buffer.as_mut_ptr()))
            .collect();
        let shared = &shared;
        let total = products.iter().map(|product| product.split.tasks()).sum();
        let rows = products.first().map_or(1, |product| product.m);
        self.pool_for(rows).run(total, &|mut task| {
            let mut index = 0;
            while task >= products[index].split.tasks() {
                task -= products[index].split.tasks();
                index += 1;
            }
            let product = &products[index];
            let (m, k, n) = (product.m, product.k, product.n);
            let out = &shared[index];
            match product.split {
                Split::Rows { block, .. } => {
                    let rows = (task * block).min(k)..((task + 1) * block).min(k);
                    // SAFETY: partial `task` belongs to this task only.
                    let partial =
                        unsafe { std::slice::from_raw_parts_mut(out.0.add(task * m * n), m * n) };
                    dense::input_major(level, a, m, k, rows, product.values, n, 0, n, partial);
                }
                Split::Columns { chunk, .. } => {
                    let first = task * chunk;
                    let count = chunk.min(n - first);
                    let run = |values: &mut [f32]| {
                        if product.transpose_b {
                            dense::output_major(
                                level,
                                a,
                                m,
                                k,
                                product.values,
                                first,
                                count,
                                values,
                            );
                        } else {
                            dense::input_major(
                                level,
                                a,
                                m,
                                k,
                                0..k,
                                product.values,
                                n,
                                first,
                                count,
                                values,
                            );
                        }
                    };
                    if m == 1 {
                        // SAFETY: columns `first..first + count` of the one
                        // row belong to this task only.
                        run(unsafe { std::slice::from_raw_parts_mut(out.0.add(first), count) });
                    } else {
                        let mut local = vec![0.0_f32; m * count];
                        run(&mut local);
                        for r in 0..m {
                            for c in 0..count {
                                // SAFETY: column `first + c` belongs to this
                                // task only.
                                unsafe { *out.0.add(r * n + first + c) = local[r * count + c] };
                            }
                        }
                    }
                }
            }
        });
        buffers
            .into_iter()
            .zip(products)
            .map(|(values, product)| Computed {
                values,
                parts: product.split.tasks_summed(),
            })
            .collect()
    }

    /// The `embedding` Kernel over a compact table: each gathered row's
    /// values, exactly.
    fn compact_embedding(
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        table: &CompactWeight,
    ) -> Result<HostTensor, KernelError> {
        let ids = executor.input_tensor(invocation, 1)?;
        let (vocab, dim) = (table.rows as u64, table.cols);
        let mut out = Vec::with_capacity(ids.data.len() * dim);
        for &raw_id in &ids.data {
            if raw_id < 0.0 || raw_id.fract() != 0.0 || raw_id as u64 >= vocab {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("token id {raw_id} is not below the vocabulary size {vocab}"),
                });
            }
            let token = raw_id as usize;
            if table.transposed {
                // A table held transposed (a vocabulary is taller than
                // wide): the token's values are a column, one per stored
                // row.
                out.extend((0..dim).map(|col| table.get(token, col)));
            } else {
                let start = token * dim;
                let values = table.values();
                out.extend((start..start + dim).map(|index| values.get(index)));
            }
        }
        HostTensor::new([ids.data.len() as u64, dim as u64], out).map_err(KernelError::from)
    }

    /// `a x W` for a packed `W` whose stored rows are the output columns.
    fn packed_matmul(
        &self,
        a: &HostTensor,
        weight: &PackedWeight,
    ) -> Result<HostTensor, KernelError> {
        let (m, k) = a.rows_cols().map_err(KernelError::from)?;
        let (m, k) = (m as usize, k as usize);
        let n = weight.stored_rows() as usize;
        if k == 0 || k != weight.stored_cols() as usize || !k.is_multiple_of(quant::RUN) {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!(
                    "packed matmul: activations have {k} columns, the weight's stored rows {}",
                    weight.stored_cols()
                ),
            });
        }
        // Long prefills amortize one panel expansion over many rows. Keep
        // their activations in f32, including the tail of the final panel.
        const ROW_TILE: usize = 64;
        const PANEL_COLUMNS: usize = 64;
        let quantized =
            (self.int8_activations && m <= ROW_TILE).then(|| quant::quantize_rows(&a.data));
        let reader = quant::RunReader::new(weight);
        let activations = quant::Activations {
            rows: &a.data,
            quantized: quantized.as_ref(),
            m,
            k,
        };
        let mut out = vec![0.0_f32; m * n];
        let pool = self.pool_for(m);
        let chunk = n.div_ceil(pool.threads() * 4).max(8);
        let chunk = if quantized.is_none() {
            chunk.min(PANEL_COLUMNS)
        } else {
            chunk
        };
        let tasks = n.div_ceil(chunk);
        let shared = SharedOut(out.as_mut_ptr());
        let shared = &shared;
        pool.run(tasks, &|task| {
            let first = task * chunk;
            let count = chunk.min(n - first);
            let mut local = vec![0.0_f32; m * count];
            if quantized.is_some() {
                quant::matmul_columns(&reader, &activations, first, count, &mut local);
            } else {
                let mut panel = vec![0.0; count * k];
                for (offset, row) in panel.chunks_exact_mut(k).enumerate() {
                    quant::dequantize_row(&reader, first + offset, k, row);
                }
                dense::output_major(
                    simd_level(),
                    &a.data,
                    m,
                    k,
                    dense::Values::F32(&panel),
                    0,
                    count,
                    &mut local,
                );
            }
            for r in 0..m {
                for c in 0..count {
                    // SAFETY: column `first + c` belongs to this task only.
                    unsafe { *shared.0.add(r * n + first + c) = local[r * count + c] };
                }
            }
        });
        HostTensor::new([m as u64, n as u64], out).map_err(KernelError::from)
    }

    /// `a x W` for a packed `W` whose stored rows are the input rows.
    fn packed_axpy(
        &self,
        a: &HostTensor,
        weight: &PackedWeight,
    ) -> Result<HostTensor, KernelError> {
        let (m, k) = a.rows_cols().map_err(KernelError::from)?;
        let (m, k) = (m as usize, k as usize);
        let n = weight.stored_cols() as usize;
        if k != weight.stored_rows() as usize {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!(
                    "packed matmul: activations have {k} columns, the weight {} stored rows",
                    weight.stored_rows()
                ),
            });
        }
        let reader = quant::RunReader::new(weight);
        let runs = n / quant::RUN;
        let pool = self.pool_for(m);
        let chunk = runs.div_ceil(pool.threads() * 4).max(1);
        let tasks = runs.div_ceil(chunk);
        let mut out = vec![0.0_f32; m * n];
        let shared = SharedOut(out.as_mut_ptr());
        let shared = &shared;
        pool.run(tasks, &|task| {
            let first_run = task * chunk;
            let run_count = chunk.min(runs - first_run);
            let width = run_count * quant::RUN;
            let mut local = vec![0.0_f32; m * width];
            quant::axpy_columns(&reader, &a.data, m, k, first_run, run_count, &mut local);
            for r in 0..m {
                for c in 0..width {
                    // SAFETY: these output columns belong to this task only.
                    unsafe {
                        *shared.0.add(r * n + first_run * quant::RUN + c) = local[r * width + c]
                    };
                }
            }
        });
        HostTensor::new([m as u64, n as u64], out).map_err(KernelError::from)
    }

    /// A packed weight's logical f32 values, counted as a materialization.
    fn expand(&self, weight: &PackedWeight) -> HostTensor {
        let started = std::time::Instant::now();
        let tensor = weight.dequantize();
        let mut materialized = self.materialized.lock().unwrap();
        materialized.0 += 1;
        materialized.1 += started.elapsed().as_secs_f64();
        tensor
    }

    fn matmul(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        weight: &PackedWeight,
    ) -> Result<HostTensor, KernelError> {
        let a = executor.input_tensor(invocation, 0)?;
        let transpose_a =
            ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_a", false);
        let transpose_b =
            ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_b", false);
        ReferenceCpuExecutor::require_f32_accumulation(&invocation.attributes)?;
        // The stored rows are the output columns when the logical `[k, n]`
        // weight is stored transposed, or an untransposed `[n, k]` one
        // (a tied embedding table) is used transposed.
        let product = if transpose_a {
            matmul(&a, &self.expand(weight), transpose_a, transpose_b).map_err(KernelError::from)?
        } else {
            let live = self.live_rows(&a);
            let rows = a.shape[0];
            let a = live.as_ref().unwrap_or(&a);
            let product = if weight.transposed() != transpose_b {
                self.packed_matmul(a, weight)?
            } else {
                self.packed_axpy(a, weight)?
            };
            Self::with_padding_rows(product, rows)?
        };
        Self::finish_matmul(executor, invocation, product)
    }

    fn f32_embedding(
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        id: &TensorResourceId,
    ) -> Result<HostTensor, KernelError> {
        let ids = executor.input_tensor(invocation, 1)?;
        let storage = executor.storage.lock().unwrap();
        let stored = storage
            .get(id)
            .ok_or_else(|| KernelError::KernelExecutionFailed {
                reason: format!("no materialized data for input resource {id}"),
            })?;
        // A compact store is read back whole, as the Reference CPU reads any
        // input (`read_tensor`); an f32 table is gathered where it is held.
        let expanded;
        let table = match stored.host() {
            Some(table) => table,
            None => {
                expanded =
                    stored
                        .read_back()
                        .ok_or_else(|| KernelError::KernelExecutionFailed {
                            reason: format!("no materialized data for input resource {id}"),
                        })?;
                &expanded
            }
        };
        let (vocab, dim) = table.rows_cols().map_err(KernelError::from)?;
        let dim = dim as usize;
        let mut out = Vec::with_capacity(ids.data.len() * dim);
        for &raw_id in &ids.data {
            if raw_id < 0.0 || raw_id.fract() != 0.0 || raw_id as u64 >= vocab {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("token id {raw_id} is not below the vocabulary size {vocab}"),
                });
            }
            let start = raw_id as usize * dim;
            out.extend_from_slice(&table.data[start..start + dim]);
        }
        HostTensor::new([ids.data.len() as u64, dim as u64], out).map_err(KernelError::from)
    }

    /// Rows `first..last` of a stored K or V (`width` values a row): borrowed
    /// where they are stored, or expanded across the pool from a compact
    /// store's codes into a buffer the caller frees.
    fn live_rows_of<'a>(
        &self,
        stored: &'a StoredTensor,
        first: usize,
        last: usize,
        width: usize,
        pool: &pool::Pool,
    ) -> Option<std::borrow::Cow<'a, [f32]>> {
        let store = match stored {
            StoredTensor::Host(tensor) => {
                return Some(std::borrow::Cow::Borrowed(
                    tensor.data.get(first * width..last * width)?,
                ));
            }
            StoredTensor::Compact(store) => store,
        };
        let rows = last.checked_sub(first)?;
        let mut data = vec![0.0_f32; rows * width];
        let chunk = rows.div_ceil(pool.threads() * 4).max(1);
        let shared = SharedOut(data.as_mut_ptr());
        let shared = &shared;
        let failed = std::sync::atomic::AtomicBool::new(false);
        pool.run(rows.div_ceil(chunk), &|task| {
            let (from, to) = (task * chunk, ((task + 1) * chunk).min(rows));
            // SAFETY: each task expands its own rows, disjoint from the others'.
            let out = unsafe {
                std::slice::from_raw_parts_mut(shared.0.add(from * width), (to - from) * width)
            };
            if store.decode_rows_into((first + from) as u64, out).is_none() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        (!failed.load(std::sync::atomic::Ordering::Relaxed))
            .then_some(std::borrow::Cow::Owned(data))
    }

    /// The `attention` Kernel, multithreaded and reading K and V in place
    /// (the Reference CPU kernel copies both whole caches per call): every
    /// (head, query) pair is independent, so the pool shares them out.
    /// `None` hands any case it does not handle, or that the Reference CPU
    /// kernel rejects, to that kernel, which reports the error.
    fn attention(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<HostTensor, KernelError>> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        let attributes = &invocation.attributes;
        let head_count = ReferenceCpuExecutor::attribute_integer(attributes, "head_count")?;
        let head_dimension = ReferenceCpuExecutor::attribute_integer(attributes, "head_dimension")?;
        let kv_head_count = ReferenceCpuExecutor::attribute_integer(attributes, "kv_head_count")
            .unwrap_or(head_count);
        let window = ReferenceCpuExecutor::attribute_integer(attributes, "window_size");
        let causal = ReferenceCpuExecutor::attribute_bool(attributes, "causal", false);
        match attributes.get("attention_mask_kind") {
            None => {}
            Some(OperatorAttributeValue::String(kind))
                if (kind == "causal" && causal) || (kind == "bidirectional" && !causal) => {}
            Some(_) => return None,
        }
        // V rows of another width than Q/K rows, V heads wider than the
        // value, or latent K and V: the Reference CPU kernel.
        if ReferenceCpuExecutor::attribute_integer(attributes, "value_head_dimension")
            .is_some_and(|width| width != head_dimension)
            || attributes.contains_key("value_head_stride")
            || attributes.contains_key("latent_kv_width")
            // The keys each query reads: the shared semantics.
            || attributes.contains_key("token_selection")
        {
            return None;
        }
        let score_scale = ReferenceCpuExecutor::attribute_float_opt(attributes, "scale");
        if score_scale.is_some_and(|scale| !scale.is_finite())
            || head_count == 0
            || head_dimension == 0
            || kv_head_count == 0
            || !head_count.is_multiple_of(kv_head_count)
            || window == Some(0)
            || (window.is_some() && !causal)
        {
            return None;
        }
        let q = match executor.input_tensor(invocation, 0) {
            Ok(q) => q,
            Err(error) => return Some(Err(error)),
        };
        let storage = executor.storage.lock().unwrap();
        let k = storage.get(&invocation.inputs.get(1)?.resource.id)?;
        let v = storage.get(&invocation.inputs.get(2)?.resource.id)?;
        let (seq_len, q_width) = q.rows_cols().ok()?;
        let &[k_rows, kv_width] = k.shape().as_slice() else {
            return None;
        };
        if v.shape() != k.shape() {
            return None;
        }
        let kv_len = match ReferenceCpuExecutor::attribute_integer(attributes, "key_count") {
            Some(count) if count <= k_rows => count,
            Some(_) => return None,
            None => k_rows,
        };
        if seq_len > kv_len
            || head_count * head_dimension != q_width
            || kv_head_count * head_dimension != kv_width
        {
            return None;
        }
        let (seq_len, kv_len) = (seq_len as usize, kv_len as usize);
        let (q_width, kv_width, dim) =
            (q_width as usize, kv_width as usize, head_dimension as usize);
        let group = (head_count / kv_head_count) as usize;
        let scale = score_scale.unwrap_or(1.0 / (dim as f32).sqrt());
        let offset = kv_len - seq_len;
        let pairs = head_count as usize * seq_len;
        let mut out = vec![0.0_f32; seq_len * q_width];
        let pool = self.pool_for(seq_len);
        let chunk = pairs.div_ceil(pool.threads() * 4).max(1);
        let shared = SharedOut(out.as_mut_ptr());
        let shared = &shared;
        // A compact store is expanded for this use alone, and only the rows
        // the queries read (a sliding window reads the last ones): the codes
        // stay what the store holds, and the expansion is freed with the call.
        let first = window.map_or(0, |window| offset.saturating_sub(window as usize - 1));
        let (k, v) = (
            self.live_rows_of(k, first, kv_len, kv_width, pool)?,
            self.live_rows_of(v, first, kv_len, kv_width, pool)?,
        );
        let (q, k, v) = (&q.data, &k[..], &v[..]);
        pool.run(pairs.div_ceil(chunk), &|task| {
            let mut weights = Vec::with_capacity(kv_len);
            let mut row = vec![0.0_f32; dim];
            for pair in task * chunk..((task + 1) * chunk).min(pairs) {
                let (head, query) = (pair / seq_len, pair % seq_len);
                let kv_offset = (head / group) * dim;
                let position = offset + query;
                let upper = if causal { position + 1 } else { kv_len };
                let lower = window
                    .map(|window| position.saturating_sub((window as usize).saturating_sub(1)))
                    .unwrap_or(0)
                    .min(upper);
                let query_row = &q[query * q_width + head * dim..][..dim];
                let keys = (lower - first) * kv_width..(upper - first) * kv_width;
                let (k, v) = (&k[keys.clone()], &v[keys]);
                attend(
                    query_row,
                    k,
                    v,
                    kv_width,
                    kv_offset,
                    scale,
                    &mut weights,
                    &mut row,
                );
                for (d, &value) in row.iter().enumerate() {
                    // SAFETY: element (query, head * dim + d) belongs to
                    // this pair only.
                    unsafe { *shared.0.add(query * q_width + head * dim + d) = value };
                }
            }
        });
        drop(storage);
        Some(HostTensor::new([seq_len as u64, q_width as u64], out).map_err(KernelError::from))
    }

    /// `attention-by-row`: each row is its session's own decode step, one
    /// query over the rows held and the one just written, computed as
    /// [`Self::attention`] computes it. The pool shares out every row's
    /// heads together.
    fn attention_by_row(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Result<HostTensor, KernelError> {
        let written = executor.write_rows_by_row(invocation)?;
        let config = written.config;
        let rows = written.held.len();
        let (heads, dim) = (config.head_count as usize, config.head_dimension as usize);
        let (q_width, kv_width) = (heads * dim, config.kv_width() as usize);
        let group = (config.head_count / config.kv_head_count) as usize;
        let scale = config.scale.unwrap_or(1.0 / (dim as f32).sqrt());
        let history: Vec<[&[f32]; 2]> = (0..rows).map(|row| written.history(row)).collect();
        // A sliding window reads the last rows only.
        let keys: Vec<[&[f32]; 2]> = history
            .iter()
            .zip(&written.held)
            .map(|(history, &held)| {
                let lower = config
                    .window_size
                    .map_or(0, |window| held.saturating_sub(window - 1));
                history.map(|values| &values[lower as usize * kv_width..])
            })
            .collect();
        let q = &written.q.data[..];
        let mut out = vec![0.0_f32; rows * q_width];
        let pool = self.pool_for(rows);
        let pairs = rows * heads;
        let chunk = pairs.div_ceil(pool.threads() * 4).max(1);
        let shared = SharedOut(out.as_mut_ptr());
        let shared = &shared;
        pool.run(pairs.div_ceil(chunk), &|task| {
            let mut weights = Vec::new();
            let mut attended = vec![0.0_f32; dim];
            for pair in task * chunk..((task + 1) * chunk).min(pairs) {
                let (row, head) = (pair / heads, pair % heads);
                let at = row * q_width + head * dim;
                let [k, v] = keys[row];
                attend(
                    &q[at..][..dim],
                    k,
                    v,
                    kv_width,
                    (head / group) * dim,
                    scale,
                    &mut weights,
                    &mut attended,
                );
                for (d, &value) in attended.iter().enumerate() {
                    // SAFETY: element (row, head * dim + d) belongs to this
                    // pair only.
                    unsafe { *shared.0.add(at + d) = value };
                }
            }
        });
        HostTensor::new(written.q.shape.clone(), out).map_err(KernelError::from)
    }

    fn embedding(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        table: &PackedWeight,
    ) -> Result<HostTensor, KernelError> {
        let ids = executor.input_tensor(invocation, 1)?;
        let [vocab, dim] = table.logical_shape();
        let dim = dim as usize;
        let reader = quant::RunReader::new(table);
        let mut out = vec![0.0_f32; ids.data.len() * dim];
        for (&raw_id, row) in ids.data.iter().zip(out.chunks_exact_mut(dim)) {
            if raw_id < 0.0 || raw_id.fract() != 0.0 || raw_id as u64 >= vocab {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("token id {raw_id} is not below the vocabulary size {vocab}"),
                });
            }
            let token = raw_id as usize;
            if table.transposed() {
                // Stored `[dim][vocab]`: the token's value in every stored row.
                for (j, value) in row.iter_mut().enumerate() {
                    *value = quant::element(&reader, j, token);
                }
            } else {
                quant::dequantize_row(&reader, token, dim, row);
            }
        }
        HostTensor::new([ids.data.len() as u64, dim as u64], out).map_err(KernelError::from)
    }
}

/// One query head over the keys it reads: `k` and `v` hold those rows,
/// `kv_width` values each, the head's starting at `kv_offset`. `weights` is
/// scratch, and `out` takes the head's `query.len()` values.
#[allow(clippy::too_many_arguments)]
fn attend(
    query: &[f32],
    k: &[f32],
    v: &[f32],
    kv_width: usize,
    kv_offset: usize,
    scale: f32,
    weights: &mut Vec<f32>,
    out: &mut [f32],
) {
    let dim = query.len();
    weights.clear();
    weights.extend(
        k.chunks_exact(kv_width)
            .map(|key| dot(query, &key[kv_offset..][..dim]) * scale),
    );
    let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for weight in weights.iter_mut() {
        *weight = (*weight - max).exp();
        sum += *weight;
    }
    out.iter_mut().for_each(|value| *value = 0.0);
    for (value, &weight) in v.chunks_exact(kv_width).zip(weights.iter()) {
        let weight = weight / sum;
        for (out, &x) in out.iter_mut().zip(&value[kv_offset..][..dim]) {
            *out += weight * x;
        }
    }
}

/// `silu(gate) * up`, elementwise, into `gate`'s values: the Reference CPU
/// `silu` then `mul`, value for value.
fn silu_times(mut gate: HostTensor, up: &HostTensor) -> Result<HostTensor, KernelError> {
    if gate.shape != up.shape {
        return Err(KernelError::KernelExecutionFailed {
            reason: format!(
                "gated-matmul products differ in shape: {:?} and {:?}",
                gate.shape, up.shape
            ),
        });
    }
    for (g, &u) in gate.data.iter_mut().zip(&up.data) {
        *g = silu_times_value(*g, u);
    }
    Ok(gate)
}

/// The first column of `scores` holding the highest finite score outside
/// `excluded`, each score divided by `temperature` unless it is 0 (the
/// first allowed column when none is higher); `None` when no column is
/// allowed. Scanned by blocks whose highest score is taken first, which
/// compilers turn into vector code, then searched in a block only when
/// it holds a higher score: the column a one-by-one scan keeping the first
/// strictly higher score picks.
fn greedy_column(
    scores: &[f32],
    excluded: &[std::ops::Range<u64>],
    temperature: f32,
) -> Option<u64> {
    let columns = scores.len();
    let mut cuts: Vec<(usize, usize)> = excluded
        .iter()
        .map(|range| {
            let clamp =
                |bound: u64| usize::try_from(bound).map_or(columns, |bound| bound.min(columns));
            (clamp(range.start), clamp(range.end))
        })
        .filter(|(start, end)| start < end)
        .collect();
    cuts.sort_unstable();
    let mut segments = Vec::with_capacity(cuts.len() + 1);
    let mut at = 0;
    for (start, end) in cuts {
        if start > at {
            segments.push(at..start);
        }
        at = at.max(end);
    }
    if at < columns {
        segments.push(at..columns);
    }
    let scaled = |score: f32| {
        if temperature == 0.0 {
            score
        } else {
            score / temperature
        }
    };
    const BLOCK: usize = 512;
    let mut best: Option<(f32, usize)> = None;
    for segment in segments {
        let mut first = segment.start;
        while first < segment.end {
            let block = first..(first + BLOCK).min(segment.end);
            let values = &scores[block.clone()];
            // The block's highest finite scaled score, and whether it has
            // a finite score at all.
            let (high, finite) = if temperature == 0.0 {
                block_high(values, |score| score)
            } else {
                block_high(values, |score| score / temperature)
            };
            if finite {
                let candidate = match best {
                    None => true,
                    Some((value, _)) => high > value,
                };
                if candidate {
                    // The first finite column at the high score, else (a
                    // block whose every finite score scales to a value no
                    // comparison orders) the first finite column.
                    let mut found = None;
                    let mut first_finite = None;
                    for (offset, &score) in values.iter().enumerate() {
                        if !score.is_finite() {
                            continue;
                        }
                        first_finite.get_or_insert(offset);
                        if scaled(score) == high {
                            found = Some(offset);
                            break;
                        }
                    }
                    let offset = found.or(first_finite)?;
                    best = Some((scaled(values[offset]), block.start + offset));
                }
            }
            first = block.end;
        }
    }
    best.map(|(_, column)| column as u64)
}

/// The highest `scale(score)` of `values`' finite scores (negative
/// infinity when none is higher), and whether any score is finite. Kept
/// in sixteen independent lanes, which compilers turn into vector code (a
/// single running maximum, an ordered reduction, they do not), then
/// combined: the same highest value, whichever lane holds it.
#[inline(always)]
fn block_high(values: &[f32], scale: impl Fn(f32) -> f32) -> (f32, bool) {
    const LANES: usize = 16;
    let mut highs = [f32::NEG_INFINITY; LANES];
    let mut finites = [0_u32; LANES];
    let (chunks, rest) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for lane in 0..LANES {
            let score = chunk[lane];
            let is_finite = score.is_finite();
            let value = scale(score);
            finites[lane] |= u32::from(is_finite);
            highs[lane] = if is_finite && value > highs[lane] {
                value
            } else {
                highs[lane]
            };
        }
    }
    let mut high = f32::NEG_INFINITY;
    let mut finite = false;
    for lane in 0..LANES {
        finite |= finites[lane] != 0;
        if highs[lane] > high {
            high = highs[lane];
        }
    }
    for &score in rest {
        let is_finite = score.is_finite();
        let value = scale(score);
        finite |= is_finite;
        if is_finite && value > high {
            high = value;
        }
    }
    (high, finite)
}

/// `silu(g) * u`, as the Reference CPU `silu` then `mul` compute it.
#[inline]
fn silu_times_value(g: f32, u: f32) -> f32 {
    g * (1.0 / (1.0 + (-g).exp())) * u
}

impl NativeState {
    /// `moe-experts` over expert tables (design D11): each token's experts are
    /// routed as the shared semantics route them, then the tokens that chose
    /// an expert are gathered and run through it together, so a step reads an
    /// expert's bytes once however many tokens chose it (a prefill chunk
    /// touches nearly every expert of a layer; a decode token ten of 512).
    /// `None` when the gate, up and down are not all tables (the Reference
    /// kernel then runs).
    fn moe_experts(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<HostTensor, KernelError>> {
        let tables: Vec<Arc<ExpertTable>> = (2..5)
            .map(|index| self.expert_table(&invocation.inputs.get(index)?.resource.id))
            .collect::<Option<_>>()?;
        // Only the plain form is read from tables: SiLU experts, softmax
        // routing, every expert on this Device, no per-expert scale. Any other
        // goes to the dense kernel, which finds the whole tables through
        // `materialize`.
        let experts = ReferenceCpuExecutor::attribute_integer(&invocation.attributes, "experts")
            .filter(|experts| *experts > 0)?;
        let top_k = ReferenceCpuExecutor::attribute_integer(&invocation.attributes, "top_k")
            .filter(|top_k| *top_k > 0)?;
        let silu = match invocation.attributes.get("activation") {
            None => true,
            Some(OperatorAttributeValue::String(name)) => name == "silu",
            Some(_) => false,
        };
        let plain_routing =
            operator_semantics::sigmoid_routing_from_attributes(&invocation.attributes, top_k)
                .is_ok_and(|sigmoid| sigmoid.is_none());
        if invocation.inputs.len() != 5
            || !silu
            || !plain_routing
            || operator_semantics::moe_local_experts(&invocation.attributes, experts)
                != (0, experts)
        {
            return None;
        }
        Some((|| {
            let integer = |name: &str| {
                ReferenceCpuExecutor::attribute_integer(&invocation.attributes, name)
                    .filter(|value| *value > 0)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: name.into(),
                    })
            };
            let routing = operator_semantics::MoeRouting {
                experts: integer("experts")?,
                top_k: integer("top_k")?,
                normalize: ReferenceCpuExecutor::attribute_bool(
                    &invocation.attributes,
                    "normalize_top_k",
                    false,
                ),
            };
            let hidden_states = executor.input_tensor(invocation, 0)?;
            let logits = executor.input_tensor(invocation, 1)?;
            let (tokens, hidden) = hidden_states.rows_cols().map_err(KernelError::from)?;
            let (tokens, hidden) = (tokens as usize, hidden as usize);
            if logits.shape != [tokens as u64, routing.experts] {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!(
                        "moe-experts expects [{tokens}, {}] logits, got {:?}",
                        routing.experts, logits.shape
                    ),
                });
            }
            let [gate, up, down] = [&tables[0], &tables[1], &tables[2]];
            let intermediate = gate.rows_per_expert();
            let shapes_fit = tables
                .iter()
                .all(|table| table.experts() == routing.experts)
                && [gate, up].iter().all(|table| {
                    table.stored_cols() == hidden as u64 && table.rows_per_expert() == intermediate
                })
                && down.stored_cols() == intermediate
                && down.rows_per_expert() == hidden as u64;
            if !shapes_fit {
                return Err(KernelError::KernelExecutionFailed {
                    reason: "moe-experts' expert tables do not fit its hidden width and \
                             experts"
                        .into(),
                });
            }
            let route_started = std::time::Instant::now();
            // Each chosen expert with the tokens that chose it and the weight
            // each gave it.
            let mut chosen: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
            for token in 0..tokens {
                let row = &logits.data
                    [token * routing.experts as usize..(token + 1) * routing.experts as usize];
                for (expert, weight) in
                    operator_semantics::moe_route(row, routing.top_k as usize, routing.normalize)
                {
                    chosen.entry(expert).or_default().push((token, weight));
                }
            }
            let selected: Vec<u64> = chosen.keys().map(|&expert| expert as u64).collect();
            for table in &tables {
                table.prefetch(&selected);
            }
            let read_failed = |reason: String| KernelError::KernelExecutionFailed { reason };
            let route_seconds = route_started.elapsed().as_secs_f64();
            let loop_started = std::time::Instant::now();
            let (mut read_seconds, mut bytes_read) = (0.0_f64, 0_u64);
            // Reads one chosen matrix out of its table, timed.
            let mut read =
                |table: &ExpertTable, expert: u64| -> Result<PackedWeight, KernelError> {
                    let started = std::time::Instant::now();
                    let weight = table.expert(expert).map_err(read_failed)?;
                    read_seconds += started.elapsed().as_secs_f64();
                    bytes_read += weight.bytes().len() as u64;
                    Ok(weight)
                };
            let mut out = vec![0.0_f32; tokens * hidden];
            for (expert, routed) in &chosen {
                let expert = *expert as u64;
                let rows: Vec<f32> = routed
                    .iter()
                    .flat_map(|(token, _)| {
                        &hidden_states.data[token * hidden..(token + 1) * hidden]
                    })
                    .copied()
                    .collect();
                let x = HostTensor::new([routed.len() as u64, hidden as u64], rows)
                    .map_err(KernelError::from)?;
                let gated = self.packed_matmul(&x, &read(gate, expert)?)?;
                let upped = self.packed_matmul(&x, &read(up, expert)?)?;
                let activated = silu_times(gated, &upped)?;
                let projected = self.packed_matmul(&activated, &read(down, expert)?)?;
                for (row, (token, weight)) in routed.iter().enumerate() {
                    let target = &mut out[token * hidden..(token + 1) * hidden];
                    for (slot, value) in target
                        .iter_mut()
                        .zip(&projected.data[row * hidden..(row + 1) * hidden])
                    {
                        *slot += weight * value;
                    }
                }
            }
            let loop_seconds = loop_started.elapsed().as_secs_f64();
            let mut times = self.expert_times.lock().unwrap();
            times.calls += 1;
            times.experts += chosen.len() as u64;
            times.bytes_read += bytes_read;
            times.route_seconds += route_seconds;
            times.read_seconds += read_seconds;
            times.compute_seconds += loop_seconds - read_seconds;
            drop(times);
            HostTensor::new([tokens as u64, hidden as u64], out).map_err(KernelError::from)
        })())
    }

    /// The compact weight a matmul-family invocation this Provider runs
    /// as a dense product reads, if it is one.
    fn product_weight(&self, invocation: &KernelInvocation) -> Option<Arc<CompactWeight>> {
        if cfg!(target_arch = "wasm32")
            || !matches!(
                invocation.kernel.name.as_str(),
                "matmul" | "matmul-bias" | "matmul-residual"
            )
            || ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_a", false)
            || ReferenceCpuExecutor::require_f32_accumulation(&invocation.attributes).is_err()
            || invocation.outputs.len() != 1
        {
            return None;
        }
        self.compact(&invocation.inputs.get(1)?.resource.id)
    }

    /// A replay's steps for a recorded step's `invocations`: each one
    /// alone, except dense products of one input on compact weights (a
    /// layer's query, key and value projections), which run as one group
    /// at the first one's place. A later product joins the group only when
    /// no invocation it moves ahead of writes what it reads, or reads or
    /// writes what it writes, and no member of the group writes what a
    /// member reads: the group then leaves what running the invocations in
    /// their recorded order leaves.
    fn schedule(&self, invocations: &[&KernelInvocation]) -> Vec<capture::Scheduled> {
        /// How far ahead a product may be moved.
        const WINDOW: usize = 8;
        let ids = |resources: &[magnetar_kernel::kernel::KernelResource]| -> Vec<TensorResourceId> {
            resources
                .iter()
                .map(|resource| resource.resource.id.clone())
                .collect()
        };
        let reads: Vec<Vec<TensorResourceId>> = invocations
            .iter()
            .map(|invocation| ids(&invocation.inputs))
            .collect();
        let writes: Vec<Vec<TensorResourceId>> = invocations
            .iter()
            .map(|invocation| ids(&invocation.outputs))
            .collect();
        let meets =
            |a: &[TensorResourceId], b: &[TensorResourceId]| a.iter().any(|id| b.contains(id));
        let mut taken = vec![false; invocations.len()];
        let mut steps = Vec::new();
        for index in 0..invocations.len() {
            if taken[index] {
                continue;
            }
            taken[index] = true;
            let mut members = vec![index];
            if self.product_weight(invocations[index]).is_some() {
                let input = &reads[index][0];
                let mut passed: Vec<usize> = Vec::new();
                for next in index + 1..(index + 1 + WINDOW).min(invocations.len()) {
                    if taken[next] {
                        continue;
                    }
                    let joins = reads[next].first() == Some(input)
                        && self.product_weight(invocations[next]).is_some()
                        && passed.iter().all(|&between| {
                            !meets(&writes[between], &reads[next])
                                && !meets(&reads[between], &writes[next])
                                && !meets(&writes[between], &writes[next])
                        })
                        && {
                            let mut group = members.clone();
                            group.push(next);
                            group.iter().all(|&member| {
                                group
                                    .iter()
                                    .all(|&other| !meets(&writes[other], &reads[member]))
                            })
                        };
                    if joins {
                        taken[next] = true;
                        members.push(next);
                    } else {
                        passed.push(next);
                    }
                }
            }
            steps.push(capture::Scheduled {
                invocations: members,
            });
        }
        steps
    }

    /// Runs a [`Self::schedule`] group: its products in one pool run
    /// (each with the tasks it runs alone, so with the values it has
    /// alone), then each finished and stored in order. `None`, having run
    /// nothing, for a group whose products cannot be planned.
    fn run_product_group<I: std::borrow::Borrow<KernelInvocation>>(
        &self,
        executor: &ReferenceCpuExecutor,
        group: &[I],
    ) -> Option<Result<(), KernelError>> {
        let group: Vec<&KernelInvocation> = group.iter().map(I::borrow).collect();
        let weights = group
            .iter()
            .map(|invocation| self.product_weight(invocation))
            .collect::<Option<Vec<_>>>()?;
        let a = executor.input_tensor(group[0], 0).ok()?;
        let rows = *a.shape.first()?;
        let a = self.live_rows(&a).unwrap_or(a);
        let products = weights
            .iter()
            .zip(&group)
            .map(|(weight, invocation)| {
                let transpose_b = ReferenceCpuExecutor::attribute_bool(
                    &invocation.attributes,
                    "transpose_b",
                    false,
                );
                self.dense_plan(
                    &a,
                    weight.values(),
                    weight.stored_shape(),
                    transpose_b != weight.transposed,
                )
            })
            .collect::<Option<Vec<_>>>()?;
        let computed = self.run_products(&a.data, &products);
        for ((computed, product), invocation) in computed.into_iter().zip(&products).zip(group) {
            let (m, n) = (product.m, product.n);
            let stored = HostTensor::new([m as u64, n as u64], computed.into_sum(m * n))
                .map_err(KernelError::from)
                .and_then(|product| Self::with_padding_rows(product, rows))
                .and_then(|product| Self::finish_matmul(executor, invocation, product))
                .and_then(|output| executor.store_output(invocation, 0, output).map(|_| ()));
            if let Err(error) = stored {
                return Some(Err(error));
            }
        }
        Some(Ok(()))
    }

    /// `gated-matmul` on two compact weights of one shape: both products
    /// in one pool run, then their partial sums and the activation across
    /// the pool. Each product's tasks are those it runs alone, its sums
    /// are in the same order and the activation is [`silu_times`]', so the
    /// values are those of the two products then `silu_times`. `None`
    /// for any other form.
    fn gated_dense(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<HostTensor, KernelError>> {
        if cfg!(target_arch = "wasm32")
            || ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_a", false)
            || ReferenceCpuExecutor::require_f32_accumulation(&invocation.attributes).is_err()
        {
            return None;
        }
        let transpose_b =
            ReferenceCpuExecutor::attribute_bool(&invocation.attributes, "transpose_b", false);
        let gate = self.compact(&invocation.inputs.get(1)?.resource.id)?;
        let up = self.compact(&invocation.inputs.get(2)?.resource.id)?;
        let a = executor.input_tensor(invocation, 0).ok()?;
        let rows = *a.shape.first()?;
        let a = self.live_rows(&a).unwrap_or(a);
        fn plan<'w>(
            state: &NativeState,
            a: &HostTensor,
            weight: &'w CompactWeight,
            transpose_b: bool,
        ) -> Option<DenseProduct<'w>> {
            state.dense_plan(
                a,
                weight.values(),
                weight.stored_shape(),
                transpose_b != weight.transposed,
            )
        }
        let products = [
            plan(self, &a, &gate, transpose_b)?,
            plan(self, &a, &up, transpose_b)?,
        ];
        let (m, n) = (products[0].m, products[0].n);
        if products[1].n != n {
            return None;
        }
        let computed = self.run_products(&a.data, &products);
        let (gate, up) = (&computed[0], &computed[1]);
        let len = m * n;
        let mut out = vec![0.0_f32; len];
        let pool = self.pool_for(m);
        let chunk = len.div_ceil(pool.threads()).next_multiple_of(64);
        let shared = SharedOut(out.as_mut_ptr());
        let shared = &shared;
        pool.run(len.div_ceil(chunk), &|task| {
            for index in task * chunk..((task + 1) * chunk).min(len) {
                let g = gate.get(len, index);
                let u = up.get(len, index);
                // SAFETY: element `index` belongs to this task only.
                unsafe { *shared.0.add(index) = silu_times_value(g, u) };
            }
        });
        Some(
            HostTensor::new([m as u64, n as u64], out)
                .map_err(KernelError::from)
                .and_then(|product| Self::with_padding_rows(product, rows)),
        )
    }

    /// `a x W` for a matmul-family invocation whose weight is `id`: packed,
    /// compact or f32; `None` for a form only the Reference CPU kernel takes.
    fn weight_product(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
        id: &TensorResourceId,
    ) -> Option<Result<HostTensor, KernelError>> {
        match self.weight(id) {
            Some(weight) => Some(self.matmul(executor, invocation, &weight)),
            None => self.dense_matmul(executor, invocation, id),
        }
    }

    /// `a x wᵀ` for a weight `w` in checkpoint `[out, in]` order, packed,
    /// compact or f32, across the pool; `None` for mismatched shapes.
    fn project(
        &self,
        executor: &ReferenceCpuExecutor,
        a: &HostTensor,
        id: &TensorResourceId,
    ) -> Option<Result<HostTensor, KernelError>> {
        // A packed weight: `[out, in]` rows are the output columns of one
        // packed matmul; a weight stored the other way round accumulates its
        // rows instead (`packed_axpy`).
        if let Some(weight) = self.weight(id) {
            return Some(if weight.transposed() {
                self.packed_axpy(a, &weight)
            } else {
                self.packed_matmul(a, &weight)
            });
        }
        match self.compact(id) {
            // A weight held transposed is used the other way round.
            Some(weight) => self.dense_product(
                a,
                weight.values(),
                weight.stored_shape(),
                !weight.transposed,
            ),
            None => {
                let storage = executor.storage.lock().unwrap();
                let w = storage.get(id)?.host()?;
                let (rows, cols) = w.rows_cols().ok()?;
                if w.shape.len() != 2 {
                    return None;
                }
                self.dense_product(
                    a,
                    dense::Values::F32(&w.data),
                    [rows as usize, cols as usize],
                    true,
                )
            }
        }
    }

    /// `gated-residual` (Qwen4-Exp's hyper-connection mix,
    /// `support-qwen38-flash-next`): the normalization and everything
    /// elementwise as the shared semantics compute them, its projections (the
    /// low-rank down and up, and the injection) as this Provider's dense
    /// matmuls reading the weights in place across the pool, where the
    /// Reference kernel expands each of them to f32 for every call (96 times a
    /// decode step, 14 ms each, on the real export's `[10240, 320]` weights).
    fn gated_residual(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<Vec<HostTensor>, KernelError>> {
        if cfg!(target_arch = "wasm32") || !(4..=5).contains(&invocation.inputs.len()) {
            return None;
        }
        let id = |index: usize| &invocation.inputs[index].resource.id;
        Some((|| {
            let config = operator_semantics::gated_residual_from_attributes(&invocation.attributes)
                .map_err(KernelError::from)?;
            let shape_error = || KernelError::KernelExecutionFailed {
                reason: "gated-residual projection weight does not match its input".into(),
            };
            let residual = executor.input_tensor(invocation, 0)?;
            let norm = executor.input_tensor(invocation, 1)?;
            let normed = operator_semantics::gated_residual_normalize(&residual, &norm, config)
                .map_err(KernelError::from)?;
            let mut low = self
                .project(executor, &normed, id(2))
                .ok_or_else(shape_error)??;
            operator_semantics::gated_residual_activate(&mut low.data, config);
            let up = self
                .project(executor, &low, id(3))
                .ok_or_else(shape_error)??;
            let mixed = operator_semantics::gated_residual_mix(&normed, &up, config)
                .map_err(KernelError::from)?;
            let mut outputs = vec![mixed];
            if invocation.inputs.len() == 5 {
                let injected = self
                    .project(executor, &normed, id(4))
                    .ok_or_else(shape_error)??;
                if injected.shape != [normed.shape[0], config.hc_count as u64] {
                    return Err(shape_error());
                }
                outputs.push(operator_semantics::gated_residual_write_weights(
                    &injected, config,
                ));
            }
            Ok(outputs)
        })())
    }

    /// `ngram-ple` (Qwen4-Exp's per-layer n-gram embedding,
    /// `support-qwen38-flash-next`): its key `[hc * H, E]` and value `[H, E]`
    /// projections of the embeddings as this Provider's dense matmuls,
    /// reading the weights in place across the pool, everything else (the
    /// norms, the gate and the convolution over its history) as the shared
    /// semantics compute it (`ngram_ple_from_projections`). The Reference
    /// kernel expanded both projections to f32 and multiplied them on one
    /// thread: 192 ms a call on the real export's `[10240, 2560]` key
    /// projection.
    fn ngram_ple(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<Vec<HostTensor>, KernelError>> {
        if cfg!(target_arch = "wasm32") || invocation.inputs.len() != 9 {
            return None;
        }
        let id = |index: usize| &invocation.inputs[index].resource.id;
        Some((|| {
            let config = operator_semantics::ngram_ple_from_attributes(&invocation.attributes)
                .map_err(KernelError::from)?;
            let shape_error = || KernelError::KernelExecutionFailed {
                reason: "ngram-ple projection weight does not match the embeddings".into(),
            };
            let hidden = executor.input_tensor(invocation, 0)?;
            let embeddings = executor.input_tensor(invocation, 1)?;
            let key = self
                .project(executor, &embeddings, id(2))
                .ok_or_else(shape_error)??;
            let value = self
                .project(executor, &embeddings, id(3))
                .ok_or_else(shape_error)??;
            let norms = [4, 5, 6].map(|index| executor.input_tensor(invocation, index));
            let [norm_key, norm_query, norm_conv] = norms;
            let convolution = executor.input_tensor(invocation, 7)?;
            let history = executor.input_tensor(invocation, 8)?;
            let outputs = operator_semantics::ngram_ple_from_projections(
                &hidden,
                [&key.data, &value.data],
                [&norm_key?, &norm_query?, &norm_conv?],
                &convolution,
                &history,
                config,
            )
            .map_err(KernelError::from)?;
            Ok(outputs.into())
        })())
    }

    /// `gated-delta-mixer` (`support-qwen38-flash-next`): the four input
    /// projections and the output projection as this Provider's dense
    /// matmuls (packed or compact weights read in place, across the pool),
    /// everything between them as the shared semantics compute it
    /// (`gated_delta_mixer_from_projections`).
    fn gated_delta_mixer(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<Vec<HostTensor>, KernelError>> {
        if cfg!(target_arch = "wasm32") || !(12..=13).contains(&invocation.inputs.len()) {
            return None;
        }
        let id = |index: usize| &invocation.inputs[index].resource.id;
        Some((|| {
            let config =
                operator_semantics::gated_delta_mixer_from_attributes(&invocation.attributes)
                    .map_err(KernelError::from)?;
            let mut x = executor.input_tensor(invocation, 0)?;
            let [tokens, hidden] = x.shape[..] else {
                return Err(KernelError::KernelExecutionFailed {
                    reason: "gated-delta hidden input must be rank two".into(),
                });
            };
            // A masked token's input is zero, so are its projections.
            if invocation.inputs.len() == 13 {
                let mask = executor.input_tensor(invocation, 12)?;
                if mask.shape != [tokens]
                    || mask.data.iter().any(|&value| value != 0.0 && value != 1.0)
                {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "gated-delta mask must be [tokens] zeros and ones".into(),
                    });
                }
                for (row, &keep) in x.data.chunks_exact_mut(hidden as usize).zip(&mask.data) {
                    if keep == 0.0 {
                        row.fill(0.0);
                    }
                }
            }
            let shape_error = || KernelError::KernelExecutionFailed {
                reason: "gated-delta projection weight does not match its input".into(),
            };
            let mut projections = Vec::with_capacity(4);
            for index in 3..=6 {
                let product = self
                    .project(executor, &x, id(index))
                    .ok_or_else(shape_error)??;
                projections.push(product.data);
            }
            // The recurrence's 48 value heads share no state: the pool runs
            // them side by side (what a decode step spent half its time on,
            // on one thread), with the sequential values bit for bit. The
            // states and the small weights are borrowed where they are
            // stored (the recurrent state is 3 MB a layer: copying it showed
            // in the call); the pool's tasks never read the storage, which
            // the borrow holds.
            let pool = self.pool_for(tokens as usize);
            let [normalized, convolution_state, recurrent_state] =
                executor.with_inputs(invocation, &[1, 2, 7, 8, 9, 10], |inputs| {
                    operator_semantics::gated_delta_mixer_from_projections_across(
                        [
                            &projections[0],
                            &projections[1],
                            &projections[2],
                            &projections[3],
                        ],
                        tokens,
                        [inputs[0], inputs[1]],
                        [inputs[2], inputs[3], inputs[4], inputs[5]],
                        config,
                        &|tasks, task| pool.run(tasks, task),
                    )
                    .map_err(KernelError::from)
                })?;
            let output = self
                .project(executor, &normalized, id(11))
                .ok_or_else(shape_error)??;
            if output.shape != [tokens, hidden] {
                return Err(shape_error());
            }
            Ok(vec![output, convolution_state, recurrent_state])
        })())
    }
}

impl PackedWeights for NativeState {
    fn run_multi(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<Vec<HostTensor>, KernelError>> {
        match invocation.kernel.name.as_str() {
            "gated-delta-mixer" => self.gated_delta_mixer(executor, invocation),
            "gated-residual" => self.gated_residual(executor, invocation),
            "ngram-ple" => self.ngram_ple(executor, invocation),
            _ => None,
        }
    }

    fn run(
        &self,
        executor: &ReferenceCpuExecutor,
        invocation: &KernelInvocation,
    ) -> Option<Result<HostTensor, KernelError>> {
        match invocation.kernel.name.as_str() {
            "matmul" | "matmul-bias" | "matmul-residual" => {
                self.weight_product(executor, invocation, &invocation.inputs.get(1)?.resource.id)
            }
            // `silu(a x gate) * (a x up)`: both products as the matmul
            // family computes them, then the activation in place, with no
            // intermediate resource and no separate `silu-mul` Kernel.
            "gated-matmul" => {
                if let Some(product) = self.gated_dense(executor, invocation) {
                    return Some(product);
                }
                let gate = self.weight_product(
                    executor,
                    invocation,
                    &invocation.inputs.get(1)?.resource.id,
                )?;
                let up = self.weight_product(
                    executor,
                    invocation,
                    &invocation.inputs.get(2)?.resource.id,
                )?;
                Some(gate.and_then(|gate| up.and_then(|up| silu_times(gate, &up))))
            }
            "attention" => self.attention(executor, invocation),
            "attention-by-row" if !cfg!(target_arch = "wasm32") => {
                Some(self.attention_by_row(executor, invocation))
            }
            "moe-experts" => self.moe_experts(executor, invocation),
            "embedding" => {
                let id = &invocation.inputs.first()?.resource.id;
                let rows = match (self.weight(id), self.compact(id)) {
                    (Some(table), _) => self.embedding(executor, invocation, &table),
                    (None, Some(table)) => Self::compact_embedding(executor, invocation, &table),
                    // An f32 table (one this Provider received dequantized):
                    // gather its rows in place instead of the Reference
                    // CPU kernel's copy of the whole table per lookup.
                    (None, None) => Self::f32_embedding(executor, invocation, id),
                };
                // `scale` multiplies every gathered row.
                let scale =
                    ReferenceCpuExecutor::attribute_float_opt(&invocation.attributes, "scale");
                Some(rows.and_then(|rows| match scale {
                    Some(factor) => {
                        operator_semantics::scale(&rows, factor).map_err(KernelError::from)
                    }
                    None => Ok(rows),
                }))
            }
            _ => None,
        }
    }

    fn materialize(&self, id: &TensorResourceId) -> Option<HostTensor> {
        if let Some(weight) = self.weight(id) {
            return Some(self.expand(&weight));
        }
        // A Kernel that does not read experts by expert (another form of
        // `moe-experts`, or any other reader of the stacked tensor) gets what
        // staging the tensor would have given it: the whole table, kept packed
        // from now on, then expanded as a packed weight is.
        if let Some(table) = self.expert_table(id) {
            let whole = Arc::new(table.whole().ok()?);
            self.packed
                .lock()
                .unwrap()
                .insert(id.clone(), Arc::clone(&whole));
            return Some(self.expand(&whole));
        }
        let weight = self.compact(id)?;
        let started = std::time::Instant::now();
        let tensor = weight.expand();
        let mut materialized = self.materialized.lock().unwrap();
        materialized.0 += 1;
        materialized.1 += started.elapsed().as_secs_f64();
        Some(tensor)
    }

    fn shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        if let Some(weight) = self.weight(id) {
            return Some(weight.logical_shape().to_vec());
        }
        if let Some(table) = self.expert_table(id) {
            return Some(vec![
                table.stored_cols(),
                table.experts() * table.rows_per_expert(),
            ]);
        }
        self.compact(id)
            .map(|weight| vec![weight.rows as u64, weight.cols as u64])
    }
}

/// The optimized CPU Provider's executor: a [`ReferenceCpuExecutor`]
/// reporting this Provider's identity, with packed weights and their
/// kernels.
pub struct NativeCpuExecutor {
    inner: Arc<ReferenceCpuExecutor>,
    state: Arc<NativeState>,
    packed_weights: bool,
    /// Whether exact bfloat16 or F16 dense weights are stored compact.
    compact_weights: bool,
    /// Whether steps are captured and replayed ([`capture`]).
    step_capture: bool,
    capture: Mutex<capture::CaptureState>,
    /// Per-Kernel invocation counts and seconds, when [`PROFILE_ENV`] is set.
    profile: Option<Mutex<BTreeMap<String, (u64, f64)>>>,
}

impl Drop for NativeCpuExecutor {
    fn drop(&mut self) {
        let Some(profile) = &self.profile else {
            return;
        };
        let (count, seconds) = *self.state.materialized.lock().unwrap();
        eprintln!(
            "[cpu-native profile] packed weights expanded to f32: {count}, {:.1} ms",
            seconds * 1e3
        );
        let profile = profile.lock().unwrap();
        let mut rows: Vec<_> = profile.iter().collect();
        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        for (name, (count, seconds)) in rows {
            eprintln!(
                "[cpu-native profile] {name}: {count} calls, {:.1} ms total, {:.3} ms each",
                seconds * 1e3,
                seconds * 1e3 / *count as f64
            );
        }
    }
}

impl Default for NativeCpuExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeCpuExecutor {
    /// An executor configured from the environment controls.
    pub fn new() -> Self {
        let threads = std::env::var(THREADS_ENV)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .unwrap_or_else(|| {
                // Every logical CPU: on the 2-core, 4-thread benchmark
                // runners one thread per physical core was slower (TTFT
                // 81.3 against 71.5 ms, TPOT 35.8 against 34.8 ms, run
                // 45343428878).
                std::thread::available_parallelism()
                    .map(|count| count.get())
                    .unwrap_or(1)
            });
        Self::from_environment(threads)
    }

    /// [`Self::new`] with at most `threads` threads, whatever [`THREADS_ENV`] says:
    /// every other control still comes from the environment (measuring how
    /// a run scales with its threads).
    pub fn with_threads(threads: usize) -> Self {
        Self::from_environment(threads.max(1))
    }

    fn from_environment(threads: usize) -> Self {
        let decode_threads = std::env::var(DECODE_THREADS_ENV)
            .ok()
            .and_then(|value| match value.as_str() {
                "cores" => Some(topology::one_per_core()),
                _ => value.parse::<usize>().ok(),
            })
            .filter(|&decode| decode > 0 && decode != threads);
        let mut executor = Self::with_pools(
            std::env::var(PACKED_WEIGHTS_ENV).as_deref() != Ok("0"),
            std::env::var(INT8_ACTIVATIONS_ENV).as_deref() != Ok("0"),
            threads,
            decode_threads,
        );
        executor.compact_weights = std::env::var(COMPACT_WEIGHTS_ENV).as_deref() != Ok("0");
        executor.step_capture = std::env::var(STEP_CAPTURE_ENV).as_deref() != Ok("0");
        executor
    }

    /// This executor, with per-Kernel profiling on as [`PROFILE_ENV`] has it
    /// (read it with [`Self::take_profile`] rather than at drop).
    pub fn profiled(mut self) -> Self {
        self.profile = Some(Mutex::new(BTreeMap::new()));
        self
    }

    /// The profile since the last call, and a fresh one: per-Kernel
    /// invocations and seconds when profiling is on ([`Self::profiled`],
    /// [`PROFILE_ENV`]), and where the table-reading `moe-experts` spent its
    /// time, always.
    pub fn take_profile(&self) -> CpuProfile {
        let mut kernels: Vec<(String, u64, f64)> = match &self.profile {
            Some(profile) => std::mem::take(&mut *profile.lock().unwrap())
                .into_iter()
                .map(|(name, (count, seconds))| (name, count, seconds))
                .collect(),
            None => Vec::new(),
        };
        kernels.sort_by(|a, b| b.2.total_cmp(&a.2));
        CpuProfile {
            kernels,
            expanded: std::mem::take(&mut *self.state.materialized.lock().unwrap()),
            experts: std::mem::take(&mut *self.state.expert_times.lock().unwrap()),
        }
    }

    /// An executor with explicit controls (tests, embedders).
    pub fn with_settings(packed_weights: bool, int8_activations: bool, threads: usize) -> Self {
        Self::with_pools(packed_weights, int8_activations, threads, None)
    }

    /// [`Self::with_settings`], one-row Kernels running on a pool of
    /// `decode_threads` threads of their own when it is given
    /// ([`DECODE_THREADS_ENV`]).
    pub fn with_pools(
        packed_weights: bool,
        int8_activations: bool,
        threads: usize,
        decode_threads: Option<usize>,
    ) -> Self {
        // Both explicit and environment-driven requests are upper bounds.
        // Each pool includes its caller. Avoid a redundant second pool when
        // applying the process quota makes their widths identical.
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = threads.clamp(1, available);
        let decode_threads = decode_threads
            .map(|requested| requested.min(threads))
            .filter(|&width| width > 0 && width < threads);
        let state = Arc::new(NativeState {
            packed: Mutex::new(BTreeMap::new()),
            experts: Mutex::new(BTreeMap::new()),
            compact: Mutex::new(BTreeMap::new()),
            padding_rows: std::sync::atomic::AtomicUsize::new(0),
            pool: pool::Pool::new(threads),
            decode_pool: decode_threads.map(pool::Pool::new),
            int8_activations,
            materialized: Mutex::new((0, 0.0)),
            expert_times: Mutex::new(ExpertTimes::default()),
        });
        let inner = ReferenceCpuExecutor {
            provider_name: NATIVE_CPU_PROVIDER_NAME,
            packed: Some(state.clone()),
            ..ReferenceCpuExecutor::default()
        };
        Self {
            inner: Arc::new(inner),
            state,
            packed_weights,
            compact_weights: true,
            step_capture: true,
            capture: Mutex::new(capture::CaptureState::default()),
            profile: (std::env::var(PROFILE_ENV).as_deref() == Ok("1"))
                .then(|| Mutex::new(BTreeMap::new())),
        }
    }

    /// The wrapped executor (Reference CPU kernels, storage, observations).
    pub fn reference(&self) -> &ReferenceCpuExecutor {
        &self.inner
    }

    pub fn threads(&self) -> usize {
        self.state.pool.threads()
    }

    /// Runs a replay's invocations, in order.
    fn run_recorded(
        &self,
        recording: &capture::Recording,
        invocations: &[std::borrow::Cow<'_, KernelInvocation>],
    ) -> Result<(), magnetar_provider_api::StepReplayError> {
        let invocations: Vec<&KernelInvocation> = invocations
            .iter()
            .map(|invocation| invocation.as_ref())
            .collect();
        let schedule = recording
            .schedule
            .get_or_init(|| self.state.schedule(&invocations));
        for step in schedule {
            let members: Vec<&KernelInvocation> = step
                .invocations
                .iter()
                .map(|&index| invocations[index])
                .collect();
            if members.len() > 1 {
                // Dense products of one input in one pool run.
                let started = self.profile.as_ref().map(|_| std::time::Instant::now());
                let ran = self.state.run_product_group(&self.inner, &members);
                self.profile("grouped products", started);
                match ran {
                    Some(Ok(())) => continue,
                    Some(Err(error)) => {
                        return Err(capture::replay_failed(format!(
                            "replaying grouped {}: {error:?}",
                            members[0].kernel.name
                        )));
                    }
                    // One by one, in the step's order.
                    None => {}
                }
            }
            for invocation in members {
                let started = self.profile.as_ref().map(|_| std::time::Instant::now());
                let ran = self.inner.run_invocation_unrecorded(invocation);
                self.profile(&invocation.kernel.name, started);
                if let Err(error) = ran {
                    return Err(capture::replay_failed(format!(
                        "replaying {}: {error:?}",
                        invocation.kernel.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn captured_step(
        &self,
        id: &magnetar_provider_api::StepCaptureId,
    ) -> Result<Arc<capture::Recording>, magnetar_provider_api::StepReplayError> {
        let captures = &self.capture.lock().unwrap().captures;
        captures.get(id).cloned().ok_or_else(|| {
            magnetar_provider_api::StepReplayError::Invalidated {
                reason: format!("no capture {}", id.as_str()),
            }
        })
    }

    /// Fails the step capture in progress, if any: `what` writes host data
    /// a replay would not write again.
    fn poison_capture(&self, what: &str) {
        self.capture.lock().unwrap().poison(what);
    }

    /// Adds `seconds` of Kernel `name` to the profile, when profiling.
    fn profile(&self, name: &str, started: Option<std::time::Instant>) {
        if let (Some(profile), Some(started)) = (&self.profile, started) {
            let mut profile = profile.lock().unwrap();
            let entry = profile.entry(name.to_string()).or_default();
            entry.0 += 1;
            entry.1 += started.elapsed().as_secs_f64();
        }
    }

    /// Whether `id` is held packed, or compact.
    pub fn is_packed(&self, id: &TensorResourceId) -> bool {
        self.state.weight(id).is_some() || self.is_compact(id)
    }

    /// Whether `id` is held as compact bfloat16 or F16 bits.
    pub fn is_compact(&self, id: &TensorResourceId) -> bool {
        self.state.compact(id).is_some()
    }

    /// Forgets a packed or compact weight `id`, which is being replaced.
    fn forget_packed(&self, id: &TensorResourceId) -> bool {
        let packed = self.state.packed.lock().unwrap().remove(id).is_some();
        let compact = self.state.compact.lock().unwrap().remove(id).is_some();
        let experts = self.state.experts.lock().unwrap().remove(id).is_some();
        packed || compact || experts
    }
}

impl ProviderExecutionApi for NativeCpuExecutor {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        ProviderExecutionApi::submit(&*self.inner, request)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        ProviderExecutionApi::status(&*self.inner, handle)
    }

    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        ProviderExecutionApi::cancel(&*self.inner, handle)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        ProviderExecutionApi::complete(&*self.inner, handle)
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        ProviderExecutionApi::release(&*self.inner, handle)
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let started = self.profile.as_ref().map(|_| std::time::Instant::now());
        let handle = ProviderExecutionApi::submit_kernel(
            &*self.inner,
            advertisement,
            operator,
            invocation,
            memory,
        );
        self.profile(&invocation.kernel.name, started);
        let mut state = self.capture.lock().unwrap();
        if let Some(recording) = &mut state.recording {
            match &handle {
                Ok(_) => recording.invocations.push(invocation.clone()),
                Err(_) => {
                    recording
                        .failure
                        .get_or_insert_with(|| "a submission failed".into());
                }
            }
        }
        drop(state);
        handle
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        ProviderExecutionApi::complete_kernel(&*self.inner, handle)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.poison_capture("a host tensor write");
        self.forget_packed(&id);
        ProviderExecutionApi::write_tensor(&*self.inner, id, tensor)
    }

    /// A weight whose every value is exactly a bfloat16 value, or exactly a
    /// finite F16 value, is stored as those values' bits
    /// (`speed-up-dense-cpu-matmuls`); any other one as f32.
    fn write_weight_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        self.poison_capture("a weight write");
        let compact = self
            .compact_weights
            .then(|| CompactWeight::of(&tensor))
            .flatten();
        let Some(compact) = compact else {
            return self.write_tensor(id, tensor);
        };
        self.forget_packed(&id);
        self.inner.storage.lock().unwrap().remove(&id);
        self.state
            .compact
            .lock()
            .unwrap()
            .insert(id, Arc::new(compact));
        Ok(())
    }

    fn reads_expert_tables(&self) -> bool {
        self.packed_weights
    }

    fn write_expert_table(
        &self,
        id: TensorResourceId,
        table: ExpertTable,
    ) -> Result<ExpertTableWrite, ProviderExecutionError> {
        self.poison_capture("an expert table write");
        if !self.packed_weights {
            return Ok(ExpertTableWrite::Declined);
        }
        self.forget_packed(&id);
        self.inner.storage.lock().unwrap().remove(&id);
        self.state
            .experts
            .lock()
            .unwrap()
            .insert(id, Arc::new(table));
        Ok(ExpertTableWrite::Stored)
    }

    fn write_packed_weight_tensor(
        &self,
        id: TensorResourceId,
        weight: PackedWeight,
    ) -> Result<PackedWeightWrite, ProviderExecutionError> {
        self.poison_capture("a packed weight write");
        if !self.packed_weights {
            return Ok(PackedWeightWrite::Declined);
        }
        self.forget_packed(&id);
        self.inner.storage.lock().unwrap().remove(&id);
        self.state
            .packed
            .lock()
            .unwrap()
            .insert(id, Arc::new(weight));
        Ok(PackedWeightWrite::Stored)
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        ProviderExecutionApi::read_tensor(&*self.inner, id)
    }

    /// Packed blocks are held once, as encoded (no Kernel keeps a repacked
    /// copy), compact weights as their 16 bits, the others as f32. Summed,
    /// so that nothing held under `id` goes uncounted.
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        let packed = self.state.weight(id).map(|w| w.bytes().len() as u64);
        let compact = self
            .state
            .compact(id)
            .map(|w| std::mem::size_of_val(w.bits.as_slice()) as u64);
        let dense = ProviderExecutionApi::stored_weight_bytes(&*self.inner, id);
        [packed, compact, dense]
            .into_iter()
            .flatten()
            .reduce(|total, held| total + held)
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        let packed = self.forget_packed(id);
        Ok(ProviderExecutionApi::release_tensor(&*self.inner, id)? || packed)
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        let packed = self.forget_packed(id);
        Ok(ProviderExecutionApi::release_admitted_tensor(&*self.inner, memory, id)? || packed)
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        self.poison_capture("a host tensor write");
        // A packed weight is replaced only once its replacement is admitted
        // and stored: a denied admission leaves it resident.
        ProviderExecutionApi::write_tensor_admitted(
            &*self.inner,
            memory,
            resource_id.clone(),
            tensor,
            class,
            owner,
        )?;
        self.forget_packed(&resource_id);
        Ok(())
    }

    /// Like the CUDA Provider, never copies a resource out to answer this
    /// (the Runtime reads every node's inputs through it): resident
    /// resources are `Opaque`, and callers that need host values read them
    /// through [`Self::read_tensor`].
    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        (self.is_packed(id)
            || self.state.expert_table(id).is_some()
            || self.inner.storage.lock().unwrap().contains_key(id))
        .then_some(TensorValue::Opaque)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        ProviderExecutionApi::resident_shape(&*self.inner, id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        // Writing back an `Opaque` value (what `read_tensor_value` returns)
        // stores nothing, so a packed weight stays resident.
        let replaces = !matches!(value, TensorValue::Opaque);
        if replaces {
            self.poison_capture("a host tensor write");
        }
        ProviderExecutionApi::write_tensor_value(&*self.inner, id.clone(), value)?;
        if replaces {
            self.forget_packed(&id);
        }
        Ok(())
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        let replaces = !matches!(value, TensorValue::Opaque);
        if replaces {
            self.poison_capture("a host tensor write");
        }
        ProviderExecutionApi::write_tensor_value_admitted(
            &*self.inner,
            memory,
            resource_id.clone(),
            value,
            class,
            owner,
        )?;
        if replaces {
            self.forget_packed(&resource_id);
        }
        Ok(())
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        self.poison_capture("a tensor copy");
        let allocation = ProviderExecutionApi::copy_tensor_admitted(
            &*self.inner,
            memory,
            from,
            to.clone(),
            class,
            owner,
        )?;
        // The copy replaces whatever `to` held, a packed weight included.
        self.forget_packed(&to);
        Ok(allocation)
    }

    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.poison_capture("a KV store reset");
        // The store replaces whatever `id` held, a packed weight included.
        self.forget_packed(id);
        Ok(self
            .inner
            .write_zeroed_kv_store(id, shape, precision, head_dimension))
    }

    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.poison_capture("a KV store reset");
        // The store replaces whatever `id` held, a packed weight included.
        self.forget_packed(id);
        Ok(self.inner.write_zeroed_kv_store_with_exact_head(
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        ))
    }

    fn kv_store_stored_bytes(
        &self,
        precision: KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        self.inner
            .kv_store_stored_bytes(precision, capacity, width, head_dimension, exact_rows)
    }

    fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        ProviderExecutionApi::allocate_workspace(&*self.inner, memory, size_bytes)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        ProviderExecutionApi::observations(&*self.inner)
    }

    fn supports_step_capture(&self) -> bool {
        self.step_capture && !cfg!(target_arch = "wasm32")
    }

    fn begin_step_capture(
        &self,
        request: &magnetar_provider_api::StepCaptureRequest,
    ) -> Result<(), ProviderExecutionError> {
        let mut state = self.capture.lock().unwrap();
        if !self.supports_step_capture() || state.recording.is_some() {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::UnsupportedOperation,
                ProviderExecutionPhase::Submit,
                ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
                None,
                "step capture is off or already in progress",
            ));
        }
        state.recording = Some(capture::Recording {
            advancing: request.advancing_attributes.clone(),
            ..capture::Recording::default()
        });
        Ok(())
    }

    fn end_step_capture(
        &self,
    ) -> Result<magnetar_provider_api::StepCaptureId, ProviderExecutionError> {
        let mut state = self.capture.lock().unwrap();
        let failed = |reason: String| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::UnsupportedOperation,
                ProviderExecutionPhase::Complete,
                ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
                None,
                reason,
            )
        };
        let recording = state
            .recording
            .take()
            .ok_or_else(|| failed("no step capture in progress".into()))?;
        if let Some(reason) = recording.failure {
            return Err(failed(reason));
        }
        let id = magnetar_provider_api::StepCaptureId::new(format!("cpu-step:{}", state.next));
        state.next += 1;
        state.captures.insert(id.clone(), Arc::new(recording));
        Ok(id)
    }

    fn abort_step_capture(&self) {
        self.capture.lock().unwrap().recording = None;
    }

    fn replay_step(
        &self,
        id: &magnetar_provider_api::StepCaptureId,
        offset: u64,
        inputs: Vec<(TensorResourceId, HostTensor)>,
    ) -> Result<(), magnetar_provider_api::StepReplayError> {
        let recording = self.captured_step(id)?;
        // Every attribute advanced first: an offset that does not fit runs
        // nothing.
        let invocations = recording
            .invocations
            .iter()
            .map(|invocation| capture::advanced(invocation, &recording.advancing, offset))
            .collect::<Result<Vec<_>, _>>()?;
        for (id, tensor) in inputs {
            self.forget_packed(&id);
            self.inner.write_tensor(id, tensor);
        }
        // A replayed bucketed prefill: its row matmuls skip the padding.
        let padding = if recording
            .advancing
            .iter()
            .any(|name| name == PADDING_ROWS_ATTRIBUTE)
        {
            usize::try_from(offset).unwrap_or(0)
        } else {
            0
        };
        self.state
            .padding_rows
            .store(padding, std::sync::atomic::Ordering::Relaxed);
        let ran = self.run_recorded(&recording, &invocations);
        self.state
            .padding_rows
            .store(0, std::sync::atomic::Ordering::Relaxed);
        ran
    }

    fn replays_on_other_stores(&self) -> bool {
        self.supports_step_capture()
    }

    fn replay_step_on(
        &self,
        id: &magnetar_provider_api::StepCaptureId,
        inputs: Vec<(TensorResourceId, HostTensor)>,
        stores: &[(TensorResourceId, TensorResourceId)],
    ) -> Result<(), magnetar_provider_api::StepReplayError> {
        let recording = self.captured_step(id)?;
        // A block-codec store holds rounded rows, which `attention-by-row`
        // does not write.
        let held = |id: &TensorResourceId| {
            let storage = self.inner.storage.lock().unwrap();
            let rounded = self.inner.rounded_stores.lock().unwrap();
            let store = storage.get(id)?.host()?;
            (!rounded.contains_key(id)).then(|| store.shape.clone())
        };
        let replay = recording
            .row_stores()
            .replay_on(&inputs, stores, held)
            .map_err(|reason| magnetar_provider_api::StepReplayError::Invalidated { reason })?;
        let invocations: Vec<_> = (recording.invocations.iter())
            .map(|invocation| capture::over_other_stores(invocation, &replay.stores))
            .collect();
        for (id, tensor) in inputs {
            self.forget_packed(&id);
            self.inner.write_tensor(id, tensor);
        }
        self.run_recorded(&recording, &invocations)
    }

    fn release_step_capture(&self, id: &magnetar_provider_api::StepCaptureId) {
        self.capture.lock().unwrap().captures.remove(id);
    }

    /// The highest-scoring column of `logits`' row `row` outside
    /// `excluded`, each score divided by `temperature` unless it is 0,
    /// read in place.
    fn select_greedy_column(
        &self,
        logits: &TensorResourceId,
        row: u64,
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Option<u64> {
        let storage = self.inner.storage.lock().unwrap();
        let tensor = storage.get(logits)?.host()?;
        let columns = *tensor.shape.last()? as usize;
        let start = usize::try_from(row).ok()?.checked_mul(columns)?;
        let scores = tensor.data.get(start..start.checked_add(columns)?)?;
        greedy_column(scores, excluded, temperature)
    }
}

pub fn native_cpu_provider_metadata() -> ProviderMetadata {
    ProviderMetadata::new(
        NATIVE_CPU_PROVIDER_NAME,
        NATIVE_CPU_PROVIDER_VERSION,
        REFERENCE_CPU_PROVIDER_VENDOR,
        "Optimized host CPU implementation: packed quantized weights, int8 activations, \
         vector kernels and worker threads",
    )
}

pub fn native_cpu_device() -> DeviceDescriptor {
    let reference = reference_cpu_device();
    let mut metadata = DeviceMetadata::new(
        DeviceId::new(NATIVE_CPU_DEVICE_ID),
        "Optimized CPU",
        DeviceType::Cpu,
        NATIVE_CPU_PROVIDER_NAME,
    );
    let base = reference.metadata();
    metadata.vendor = base.vendor.clone();
    metadata.architecture = base.architecture.clone();
    metadata.compute_units = base.compute_units;
    metadata.execution_capabilities = base.execution_capabilities.clone();
    // Device metadata describes hardware, independently of the dispatch cap.
    #[cfg(target_arch = "x86_64")]
    for (name, available) in [
        ("avx512f", std::is_x86_feature_detected!("avx512f")),
        ("avx512vnni", std::is_x86_feature_detected!("avx512vnni")),
        ("avxvnni", std::is_x86_feature_detected!("avxvnni")),
    ] {
        if available {
            metadata
                .execution_capabilities
                .insert(CapabilityId::new(format!("magnetar:cpu-feature/{name}")));
        }
    }
    #[cfg(target_arch = "aarch64")]
    for (name, available) in [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        (
            "dotprod",
            std::arch::is_aarch64_feature_detected!("dotprod"),
        ),
    ] {
        if available {
            metadata
                .execution_capabilities
                .insert(CapabilityId::new(format!("magnetar:cpu-feature/{name}")));
        }
    }
    metadata.dtype_support = base.dtype_support.clone();
    metadata.layout_support = base.layout_support.clone();
    metadata.memory_class_support = base.memory_class_support.clone();
    metadata.execution_limits = base.execution_limits;
    metadata.pressure = ProviderPressureLevel::Low;
    DeviceDescriptor::new(metadata)
}

/// The Reference CPU kernel set under this Provider's identity: packed
/// weights reach the matmul and embedding kernels through their resource
/// ids, with no change to the operators advertised.
pub fn native_cpu_kernel_advertisements() -> Vec<KernelAdvertisement> {
    let family = if simd_level() > SimdLevel::Scalar {
        KernelImplementationFamily::CpuVector
    } else {
        KernelImplementationFamily::CpuScalar
    };
    reference_cpu_kernel_advertisements()
        .into_iter()
        .map(|mut advertisement| {
            advertisement.id.provider = ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME);
            advertisement.id.family = family;
            advertisement.devices = [DeviceBinding::new(DeviceId::new(NATIVE_CPU_DEVICE_ID))]
                .into_iter()
                .collect();
            advertisement
        })
        .collect()
}

/// The optimized CPU Provider.
pub struct NativeCpuProvider {
    device: Arc<DeviceDescriptor>,
    executor: Arc<NativeCpuExecutor>,
    pressure: Mutex<ProviderPressureLevel>,
}

impl Default for NativeCpuProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeCpuProvider {
    pub fn new() -> Self {
        Self::with_executor(NativeCpuExecutor::new())
    }

    pub fn with_executor(executor: NativeCpuExecutor) -> Self {
        Self {
            device: Arc::new(native_cpu_device()),
            executor: Arc::new(executor),
            pressure: Mutex::new(ProviderPressureLevel::Low),
        }
    }

    pub fn executor(&self) -> Arc<NativeCpuExecutor> {
        self.executor.clone()
    }

    pub fn report_pressure(&self, level: ProviderPressureLevel) {
        *self.pressure.lock().unwrap() = level;
    }
}

impl Provider for NativeCpuProvider {
    fn metadata(&self) -> ProviderMetadata {
        native_cpu_provider_metadata()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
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
        native_cpu_kernel_advertisements()
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        self.executor.inner.observe(
            KernelObservation::new(KernelObservationKind::ProviderRegistered)
                .with_redacted_metadata("provider", NATIVE_CPU_PROVIDER_NAME),
        );
        self.executor.inner.observe(
            KernelObservation::new(KernelObservationKind::DeviceDetected)
                .with_redacted_metadata("device", NATIVE_CPU_DEVICE_ID),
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

#[cfg(test)]
mod by_row_tests;

#[cfg(test)]
mod kv_store_tests;

#[cfg(test)]
mod tests;
