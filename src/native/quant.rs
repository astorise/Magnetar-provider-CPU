//! Packed-weight matmul kernels of the optimized CPU Provider
//! (`execute-quantized-weights-on-cpu`).
//!
//! Every packed format is read as runs of 32 values, the checkpoint's own
//! bytes decoded per run into signed 8-bit values `q` and, per 16-value
//! half, a scale `s` and a min `m` (`value = s * q - m`). A matmul
//! quantizes its activation rows per 32-value block (`d = max |x| / 127`,
//! round to nearest even, as the CUDA Provider does) and accumulates
//! integer half-dot products, then `d (s0 dot0 + s1 dot1 - m0 sum0 - m1
//! sum1)`. Without int8 activations the same runs are applied to the f32
//! activations.

use magnetar_provider_api::{
    IQ4_NL_VALUES, Q4_0_VALUES, f16_to_f32, iq_grids, iq_signs, iq4_xs_scales, q3_k_scales,
};
use magnetar_provider_api::{packed_weight::PackedWeight, packed_weight::PackedWeightFormat};

/// Values per run.
pub const RUN: usize = 32;

/// A decoded run: its 32 signed values and, per 16-value half, the scale
/// and min that turn them into weight values.
#[derive(Clone, Copy, Debug, Default)]
pub struct Run {
    pub q: [i8; RUN],
    pub scale: [f32; 2],
    pub min: [f32; 2],
}

/// Every `f16` bit pattern's exact `f32` value (256 KiB, built once): a
/// table lookup per block scale instead of the bit-by-bit conversion.
fn half_table() -> &'static [f32] {
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(f16_to_f32).collect())
}

#[inline(always)]
fn half(bytes: &[u8], at: usize) -> f32 {
    half_table()[usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))]
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

/// `ggml-quants.c`'s `get_scale_min_k4`: sub-block `j`'s 6-bit scale and
/// min in a `Q4_K` super-block's twelve scale bytes.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Eight grid values with their signs applied.
fn signed_grid(grid: u64, signs: u8, out: &mut [i8]) {
    for (j, value) in out.iter_mut().enumerate().take(8) {
        let magnitude = ((grid >> (8 * j)) & 0xFF) as i8;
        *value = if (signs >> j) & 1 == 1 {
            -magnitude
        } else {
            magnitude
        };
    }
}

/// Every packed format, indexed by the code the kernels are specialized on.
const FORMATS: [PackedWeightFormat; 17] = [
    PackedWeightFormat::Q8_0,
    PackedWeightFormat::Q4K,
    PackedWeightFormat::Q6K,
    PackedWeightFormat::Q2K,
    PackedWeightFormat::Q3K,
    PackedWeightFormat::Iq4Nl,
    PackedWeightFormat::Iq4Xs,
    PackedWeightFormat::Iq2Xxs,
    PackedWeightFormat::Iq2Xs,
    PackedWeightFormat::Iq2S,
    PackedWeightFormat::Iq3Xxs,
    PackedWeightFormat::Iq3S,
    PackedWeightFormat::Q5K,
    PackedWeightFormat::Q4_0,
    PackedWeightFormat::Iq1M,
    PackedWeightFormat::Q2_0,
    PackedWeightFormat::Q4Zp,
];

fn format_code(format: PackedWeightFormat) -> u8 {
    FORMATS
        .iter()
        .position(|&known| known == format)
        .expect("every packed format has a code") as u8
}

/// Decodes run `run` (counted from 0 within its block) of one block;
/// inlined into kernels specialized on a constant `format`, so the format
/// dispatch folds away.
#[inline(always)]
fn decode(format: PackedWeightFormat, block: &[u8], run: usize, out: &mut Run) {
    match format {
        PackedWeightFormat::Q8_0 => {
            let d = half(block, 0);
            for (q, &byte) in out.q.iter_mut().zip(&block[2..34]) {
                *q = byte as i8;
            }
            out.scale = [d, d];
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Q4K => {
            let d = half(block, 0);
            let dmin = half(block, 2);
            let (sc, m) = scale_min_k4(run, &block[4..16]);
            let chunk = run / 2;
            let shift = 4 * (run % 2);
            for (q, &byte) in out.q.iter_mut().zip(&block[16 + 32 * chunk..][..32]) {
                *q = ((byte >> shift) & 0xF) as i8;
            }
            out.scale = [d * f32::from(sc); 2];
            out.min = [dmin * f32::from(m); 2];
        }
        PackedWeightFormat::Q5K => {
            let d = half(block, 0);
            let dmin = half(block, 2);
            let (sc, m) = scale_min_k4(run, &block[4..16]);
            let chunk = run / 2;
            let shift = 4 * (run % 2);
            let low = &block[48 + 32 * chunk..][..32];
            let high = &block[16..48];
            for ((q, &low), &high) in out.q.iter_mut().zip(low).zip(high) {
                *q = (((low >> shift) & 0xF) | (((high >> run) & 1) << 4)) as i8;
            }
            out.scale = [d * f32::from(sc); 2];
            out.min = [dmin * f32::from(m); 2];
        }
        PackedWeightFormat::Q6K => {
            let d = half(block, 208);
            let h = run / 4;
            let g = run % 4;
            let low = &block[64 * h + 32 * (g % 2)..][..32];
            let high = &block[128 + 32 * h..][..32];
            let (low_shift, high_shift) = (4 * (g / 2), 2 * g);
            for ((q, &low), &high) in out.q.iter_mut().zip(low).zip(high) {
                *q = (((low >> low_shift) & 0xF) | (((high >> high_shift) & 3) << 4)) as i8 - 32;
            }
            let sc = |i: usize| d * f32::from(block[192 + 8 * h + 2 * g + i] as i8);
            out.scale = [sc(0), sc(1)];
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Q2K => {
            let d = half(block, 80);
            let dmin = half(block, 82);
            let h = run / 4;
            let j = run % 4;
            for (q, &byte) in out.q.iter_mut().zip(&block[16 + 32 * h..][..32]) {
                *q = ((byte >> (2 * j)) & 3) as i8;
            }
            for p in 0..2 {
                let sc = block[8 * h + 2 * j + p];
                out.scale[p] = d * f32::from(sc & 0xF);
                out.min[p] = dmin * f32::from(sc >> 4);
            }
        }
        PackedWeightFormat::Q3K => {
            let d = half(block, 108);
            let scales = q3_k_scales(&block[96..108]);
            let h = run / 4;
            let j = run % 4;
            let quants = &block[32 + 32 * h..][..32];
            let mask = &block[..32];
            let bit = 4 * h + j;
            for ((q, &byte), &high) in out.q.iter_mut().zip(quants).zip(mask) {
                *q = (((byte >> (2 * j)) & 3) | (((high >> bit) & 1) << 2)) as i8 - 4;
            }
            for p in 0..2 {
                out.scale[p] = d * f32::from(scales[8 * h + 2 * j + p] - 32);
            }
            out.min = [0.0, 0.0];
        }
        // `Q4_0` is laid out like `IQ4_NL`, its quants standing for `q - 8`.
        PackedWeightFormat::Iq4Nl | PackedWeightFormat::Q4_0 => {
            let table = if format == PackedWeightFormat::Q4_0 {
                &Q4_0_VALUES
            } else {
                &IQ4_NL_VALUES
            };
            let d = half(block, 0);
            for l in 0..16 {
                let byte = block[2 + l];
                out.q[l] = table[usize::from(byte & 0xF)];
                out.q[l + 16] = table[usize::from(byte >> 4)];
            }
            out.scale = [d, d];
            out.min = [0.0, 0.0];
        }
        // `Q4_0`'s codes after a zero point of the block's own: `q - z`.
        PackedWeightFormat::Q4Zp => {
            let d = half(block, 0);
            let zero = block[2] as i8;
            for l in 0..16 {
                let byte = block[4 + l];
                out.q[l] = (byte & 0xF) as i8 - zero;
                out.q[l + 16] = (byte >> 4) as i8 - zero;
            }
            out.scale = [d, d];
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq4Xs => {
            let d = half(block, 0);
            let scale = d * f32::from(iq4_xs_scales(&block[2..8])[run]);
            for l in 0..16 {
                let byte = block[8 + 16 * run + l];
                out.q[l] = IQ4_NL_VALUES[usize::from(byte & 0xF)];
                out.q[l + 16] = IQ4_NL_VALUES[usize::from(byte >> 4)];
            }
            out.scale = [scale, scale];
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq2Xxs => {
            let d = half(block, 0);
            let grids = word(block, 2 + 8 * run);
            let aux = word(block, 6 + 8 * run);
            for l in 0..4 {
                let grid = iq_grids::IQ2XXS_GRID[((grids >> (8 * l)) & 0xFF) as usize];
                signed_grid(grid, iq_signs(aux >> (7 * l)), &mut out.q[8 * l..]);
            }
            let scale = d * (0.5 + (aux >> 28) as f32) * 0.25;
            out.scale = [scale, scale];
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq2Xs => {
            let d = half(block, 0);
            for l in 0..4 {
                let at = 2 + 2 * (4 * run + l);
                let code = u32::from(u16::from_le_bytes([block[at], block[at + 1]]));
                let grid = iq_grids::IQ2XS_GRID[(code & 511) as usize];
                signed_grid(grid, iq_signs(code >> 9), &mut out.q[8 * l..]);
            }
            for (p, scale) in out.scale.iter_mut().enumerate() {
                let sc = (block[66 + run] >> (4 * p)) & 0xF;
                *scale = d * (0.5 + f32::from(sc)) * 0.25;
            }
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq2S => {
            let d = half(block, 0);
            for l in 0..4 {
                let index = usize::from(block[2 + 4 * run + l])
                    | ((usize::from(block[66 + run]) >> (2 * l)) & 3) << 8;
                signed_grid(
                    iq_grids::IQ2S_GRID[index],
                    block[34 + 4 * run + l],
                    &mut out.q[8 * l..],
                );
            }
            for (p, scale) in out.scale.iter_mut().enumerate() {
                let sc = (block[74 + run] >> (4 * p)) & 0xF;
                *scale = d * (0.5 + f32::from(sc)) * 0.25;
            }
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq3Xxs => {
            let d = half(block, 0);
            let aux = word(block, 66 + 4 * run);
            for l in 0..4 {
                let low = iq_grids::IQ3XXS_GRID[usize::from(block[2 + 8 * run + 2 * l])];
                let high = iq_grids::IQ3XXS_GRID[usize::from(block[3 + 8 * run + 2 * l])];
                let grid = u64::from(low) | (u64::from(high) << 32);
                signed_grid(grid, iq_signs(aux >> (7 * l)), &mut out.q[8 * l..]);
            }
            let scale = d * (0.5 + (aux >> 28) as f32) * 0.5;
            out.scale = [scale, scale];
            out.min = [0.0, 0.0];
        }
        // `Q2_0`: two-bit codes standing for `code - 1`, two runs per block.
        PackedWeightFormat::Q2_0 => {
            let d = half(block, 0);
            for (j, q) in out.q.iter_mut().enumerate() {
                let code = (block[2 + 8 * run + j / 4] >> (2 * (j % 4))) & 3;
                *q = code as i8 - 1;
            }
            out.scale = [d, d];
            out.min = [0.0, 0.0];
        }
        // `IQ1_M`: a run is one 32-value sub-block, four 8-value groups. A
        // group's value is `dl * (grid + delta)` with `delta = +-1/8`, so
        // with `q = 8 * grid +- 1` and a scale of `dl / 8` it is an integer
        // run like the others, and exactly the same product.
        PackedWeightFormat::Iq1M => {
            let (qs, rest) = block.split_at(32);
            let (qh, scales) = rest.split_at(16);
            let word = |i: usize| u16::from_le_bytes([scales[2 * i], scales[2 * i + 1]]);
            let d_bits = (word(0) >> 12)
                | ((word(1) >> 8) & 0x00f0)
                | ((word(2) >> 4) & 0x0f00)
                | (word(3) & 0xf000);
            let d = f16_to_f32(d_bits);
            let scale_word = word(run / 2) >> (6 * (run % 2));
            for (p, scale) in out.scale.iter_mut().enumerate() {
                *scale = d * f32::from(2 * ((scale_word >> (3 * p)) & 7) + 1) * 0.125;
            }
            let qs = &qs[4 * run..4 * run + 4];
            let qh = &qh[2 * run..2 * run + 2];
            for l in 0..4 {
                let high = qh[l / 2] >> (4 * (l % 2));
                let index = usize::from(qs[l]) | (usize::from(high & 7) << 8);
                let delta: i8 = if high & 8 == 0 { 1 } else { -1 };
                let grid = iq_grids::IQ1S_GRID[index];
                for j in 0..8 {
                    out.q[8 * l + j] = 8 * ((grid >> (8 * j)) as u8 as i8) + delta;
                }
            }
            out.min = [0.0, 0.0];
        }
        PackedWeightFormat::Iq3S => {
            let d = half(block, 0);
            let index = |i: usize| {
                usize::from(block[2 + 8 * run + i]) | ((usize::from(block[66 + run]) >> i) & 1) << 8
            };
            for l in 0..4 {
                let low = iq_grids::IQ3S_GRID[index(2 * l)];
                let high = iq_grids::IQ3S_GRID[index(2 * l + 1)];
                let grid = u64::from(low) | (u64::from(high) << 32);
                signed_grid(grid, block[74 + 4 * run + l], &mut out.q[8 * l..]);
            }
            let sc = (block[106 + run / 2] >> (4 * (run % 2))) & 0xF;
            let scale = d * f32::from(1 + 2 * sc);
            out.scale = [scale, scale];
            out.min = [0.0, 0.0];
        }
    }
}

/// A packed weight read as runs: stored row `r` (one output column of a
/// projection) holds `stored_cols / 32` runs.
pub struct RunReader<'a> {
    format: PackedWeightFormat,
    code: u8,
    bytes: &'a [u8],
    row_bytes: usize,
    block_bytes: usize,
    runs_per_block: usize,
}

impl<'a> RunReader<'a> {
    pub fn new(weight: &'a PackedWeight) -> Self {
        let format = weight.format();
        let block_elements = format.block_elements() as usize;
        let block_bytes = format.block_bytes() as usize;
        Self {
            format,
            code: format_code(format),
            bytes: weight.bytes(),
            row_bytes: weight.stored_cols() as usize / block_elements * block_bytes,
            block_bytes,
            runs_per_block: block_elements / RUN,
        }
    }

    /// Decodes run `run` of stored row `row`.
    pub fn read(&self, row: usize, run: usize, out: &mut Run) {
        let block = run / self.runs_per_block;
        let start = row * self.row_bytes + block * self.block_bytes;
        decode(
            self.format,
            &self.bytes[start..start + self.block_bytes],
            run % self.runs_per_block,
            out,
        );
    }

    /// The block holding run `run` of stored row `row`, and the run's
    /// index within it.
    #[inline(always)]
    fn block(&self, row: usize, run: usize) -> (&[u8], usize) {
        let block = run / self.runs_per_block;
        let start = row * self.row_bytes + block * self.block_bytes;
        (
            &self.bytes[start..start + self.block_bytes],
            run % self.runs_per_block,
        )
    }

    /// [`Self::read`] for a reader of format code `F`.
    #[inline(always)]
    fn read_as<const F: u8>(&self, row: usize, run: usize, out: &mut Run) {
        let (block, run) = self.block(row, run);
        decode(FORMATS[F as usize], block, run, out);
    }
}

/// Activation rows quantized per 32-value block: values, one scale per
/// block and each 16-value half's sum.
pub struct QuantizedRows {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    pub sums: Vec<[i32; 2]>,
}

/// Quantizes `rows` (row-major, each `k` long, `k` a multiple of 32) as
/// the CUDA Provider's `quantize_activations_q8_kernel` does.
pub fn quantize_rows(rows: &[f32]) -> QuantizedRows {
    let blocks = rows.len() / RUN;
    let mut quantized = QuantizedRows {
        values: vec![0; rows.len()],
        scales: Vec::with_capacity(blocks),
        sums: Vec::with_capacity(blocks),
    };
    for (block, out) in rows
        .as_chunks::<RUN>()
        .0
        .iter()
        .zip(quantized.values.as_chunks_mut::<RUN>().0.iter_mut())
    {
        let amax = block.iter().fold(0.0_f32, |max, x| max.max(x.abs()));
        let d = amax / 127.0;
        let mut sums = [0_i32; 2];
        for (i, (x, q)) in block.iter().zip(out.iter_mut()).enumerate() {
            *q = if amax == 0.0 {
                0
            } else {
                (x / d).round_ties_even() as i8
            };
            sums[i / 16] += i32::from(*q);
        }
        quantized.scales.push(d);
        quantized.sums.push(sums);
    }
    quantized
}

/// The two 16-value integer dot products of a run with its activations
/// (the scalar oracle).
pub fn dot_halves_scalar(q: &[i8; RUN], a: &[i8]) -> [i32; 2] {
    let mut dots = [0_i32; 2];
    for (i, (&w, &x)) in q.iter().zip(a).enumerate() {
        dots[i / 16] += i32::from(w) * i32::from(x);
    }
    dots
}

/// [`dot_halves_scalar`] with AVX2: both operands widened to 16 bits (exact for
/// any signed byte, including -128) and multiplied pairwise with
/// `vpmaddwd`.
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dot_halves_avx2(q: &[i8; RUN], a: &[i8]) -> [i32; 2] {
    use std::arch::x86_64::*;
    debug_assert!(a.len() >= RUN);
    // SAFETY: both slices hold at least 32 bytes; unaligned loads.
    unsafe {
        let w = _mm256_loadu_si256(q.as_ptr().cast());
        let x = _mm256_loadu_si256(a.as_ptr().cast());
        let w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
        let w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
        let x0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x));
        let x1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1));
        let p0 = _mm256_madd_epi16(w0, x0);
        let p1 = _mm256_madd_epi16(w1, x1);
        let sum = |v: __m256i| {
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
            _mm_cvtsi128_si32(s)
        };
        [sum(p0), sum(p1)]
    }
}

/// A matmul's activations: `m` rows of `k` f32 values and, with int8
/// activations, their quantized form.
pub struct Activations<'a> {
    pub rows: &'a [f32],
    pub quantized: Option<&'a QuantizedRows>,
    pub m: usize,
    pub k: usize,
}

/// `out[r][c - first]` for columns `first..first + count` of `a x W`,
/// `W` packed with its stored rows the output columns: int8 activations
/// when quantized, else the f32 rows.
pub fn matmul_columns(
    reader: &RunReader<'_>,
    activations: &Activations<'_>,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    macro_rules! dispatch {
        ($($code:literal),*) => {
            match reader.code {
                $($code => columns::<$code>(reader, activations, first, count, out),)*
                _ => unreachable!("format codes are below 17"),
            }
        };
    }
    dispatch!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
}

/// [`matmul_columns`] through the generic AVX2 kernel, which decodes each run
/// and is what a format without a specialized kernel runs: the oracle of the
/// specialized kernels and the "before" of a benchmark. The caller checked
/// AVX2, FMA and F16C (`simd_level`) and quantized the activations.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn matmul_columns_generic(
    reader: &RunReader<'_>,
    activations: &Activations<'_>,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    let quantized = activations
        .quantized
        .expect("the generic AVX2 kernel reads int8 activations");
    macro_rules! dispatch {
        ($($code:literal),*) => {
            match reader.code {
                // SAFETY: the caller checked AVX2, FMA and F16C.
                $($code => unsafe {
                    columns_avx2::<$code>(
                        reader,
                        quantized,
                        activations.m,
                        activations.k,
                        first,
                        count,
                        out,
                    )
                },)*
                _ => unreachable!("format codes are below 17"),
            }
        };
    }
    dispatch!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
}

/// [`matmul_columns`] for format code `F`.
fn columns<const F: u8>(
    reader: &RunReader<'_>,
    activations: &Activations<'_>,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(quantized) = activations.quantized
        && super::simd_level() >= super::SimdLevel::Avx2
        && FORMATS[F as usize] == PackedWeightFormat::Q4K
    {
        // SAFETY: AVX2, FMA and F16C were detected at run time.
        unsafe {
            columns_q4k_avx2(
                reader,
                quantized,
                activations.m,
                activations.k,
                first,
                count,
                out,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(quantized) = activations.quantized
        && super::simd_level() >= super::SimdLevel::Avx2
    {
        let (m, k) = (activations.m, activations.k);
        // SAFETY: AVX2, FMA and F16C were detected at run time.
        let done = unsafe {
            match FORMATS[F as usize] {
                PackedWeightFormat::Q2K => {
                    columns_q2k_avx2(reader, quantized, m, k, first, count, out);
                    true
                }
                PackedWeightFormat::Q3K => {
                    columns_q3k_avx2(reader, quantized, m, k, first, count, out);
                    true
                }
                PackedWeightFormat::Q5K => {
                    columns_q5k_avx2(reader, quantized, m, k, first, count, out);
                    true
                }
                PackedWeightFormat::Iq4Xs => {
                    columns_iq4xs_avx2(reader, quantized, m, k, first, count, out);
                    true
                }
                PackedWeightFormat::Iq4Nl => {
                    columns_iq4nl_avx2::<false>(
                        reader,
                        quantized,
                        m,
                        k,
                        first,
                        count,
                        out,
                        &IQ4_NL_VALUES,
                    );
                    true
                }
                PackedWeightFormat::Q4_0 => {
                    columns_iq4nl_avx2::<false>(
                        reader,
                        quantized,
                        m,
                        k,
                        first,
                        count,
                        out,
                        &Q4_0_VALUES,
                    );
                    true
                }
                PackedWeightFormat::Q4Zp => {
                    columns_iq4nl_avx2::<true>(
                        reader, quantized, m, k, first, count, out, &[0; 16],
                    );
                    true
                }
                PackedWeightFormat::Q2_0 => {
                    let mask = techniques::mask();
                    if mask & techniques::Q2_0_UNSIGNED != 0 {
                        columns_q20_unsigned_avx2(
                            reader,
                            quantized,
                            m,
                            k,
                            first,
                            count,
                            out,
                            mask & techniques::PREFETCH != 0,
                        );
                    } else {
                        columns_q20_avx2(reader, quantized, m, k, first, count, out);
                    }
                    true
                }
                PackedWeightFormat::Iq2Xxs
                | PackedWeightFormat::Iq2Xs
                | PackedWeightFormat::Iq2S
                | PackedWeightFormat::Iq3Xxs
                | PackedWeightFormat::Iq3S => {
                    let mask = techniques::mask();
                    let (prefetch, scalar) = (
                        mask & techniques::PREFETCH != 0,
                        mask & techniques::SCALAR_GRID != 0,
                    );
                    if mask & techniques::IQ_Q8K != 0
                        && matches!(
                            FORMATS[F as usize],
                            PackedWeightFormat::Iq2Xxs | PackedWeightFormat::Iq2S
                        )
                    {
                        if m == 1 && mask & techniques::REGISTERS != 0 {
                            columns_iq_q8k_row1_avx2::<F>(
                                reader,
                                activations.rows,
                                k,
                                first,
                                count,
                                out,
                                prefetch,
                                scalar,
                            );
                        } else {
                            columns_iq_q8k_avx2::<F>(
                                reader,
                                activations.rows,
                                m,
                                k,
                                first,
                                count,
                                out,
                                prefetch,
                                scalar,
                            );
                        }
                    } else if m == 1 && mask & techniques::REGISTERS_EXACT != 0 {
                        columns_iq_grid_row1_avx2::<F>(
                            reader, quantized, k, first, count, out, prefetch, scalar,
                        );
                    } else {
                        columns_iq_grid_avx2::<F>(
                            reader, quantized, m, k, first, count, out, prefetch, scalar,
                        );
                    }
                    true
                }
                _ => false,
            }
        };
        if done {
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(quantized) = activations.quantized
        && super::simd_level() >= super::SimdLevel::Avx2
        && FORMATS[F as usize] == PackedWeightFormat::Q6K
    {
        // SAFETY: AVX2, FMA and F16C were detected at run time.
        unsafe {
            columns_q6k_avx2(
                reader,
                quantized,
                activations.m,
                activations.k,
                first,
                count,
                out,
            )
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(quantized) = activations.quantized
        && super::simd_level() >= super::SimdLevel::Avx2
    {
        // SAFETY: AVX2 and FMA were detected at run time (`simd_level`).
        unsafe {
            columns_avx2::<F>(
                reader,
                quantized,
                activations.m,
                activations.k,
                first,
                count,
                out,
            )
        };
        return;
    }
    let Activations {
        rows: a,
        quantized,
        m,
        k,
    } = *activations;
    let runs = k / RUN;
    let mut run = Run::default();
    let mut acc = vec![0.0_f32; m];
    for c in 0..count {
        acc.iter_mut().for_each(|value| *value = 0.0);
        for u in 0..runs {
            reader.read_as::<F>(first + c, u, &mut run);
            for (r, value) in acc.iter_mut().enumerate() {
                let block = r * runs + u;
                match quantized {
                    Some(quantized) => {
                        let dots = dot_halves_scalar(&run.q, &quantized.values[block * RUN..]);
                        let sums = quantized.sums[block];
                        let d = quantized.scales[block];
                        *value += d
                            * (run.scale[0] * dots[0] as f32 + run.scale[1] * dots[1] as f32
                                - run.min[0] * sums[0] as f32
                                - run.min[1] * sums[1] as f32);
                    }
                    None => {
                        let x = &a[block * RUN..block * RUN + RUN];
                        for (i, (&q, &x)) in run.q.iter().zip(x).enumerate() {
                            let p = i / 16;
                            *value += (run.scale[p] * f32::from(q) - run.min[p]) * x;
                        }
                    }
                }
            }
        }
        for (r, value) in acc.iter().enumerate() {
            out[r * count + c] = *value;
        }
    }
}

/// [`columns`] with int8 activations on AVX2 and FMA: each run's values are
/// widened once and multiplied with every row's activations by
/// `vpmaddwd`; the products stay in eight f32 lanes per row, scaled by the
/// run's half scales, and are summed horizontally once per column.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_avx2<const F: u8>(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let runs = k / RUN;
    let mut run = Run::default();
    let mut cache = BlockCache::default();
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut mins = vec![0.0_f32; m];
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        mins.iter_mut().for_each(|value| *value = 0.0);
        for u in 0..runs {
            // SAFETY: AVX2 is enabled for this function.
            let w = unsafe { vector_run::<F>(reader, first + c, u, &mut run, &mut cache) };
            let has_min = run.min[0] != 0.0 || run.min[1] != 0.0;
            // `vpmaddubsw` takes unsigned times signed bytes: the weights'
            // magnitudes (|-128| reads as an unsigned 128) against the
            // activations carrying the weights' signs, exact since the
            // activations stay within +-127.
            let magnitudes = _mm256_sign_epi8(w, w);
            for r in 0..m {
                let block = r * runs + u;
                // SAFETY: each quantized block holds 32 values.
                let x = unsafe {
                    _mm256_loadu_si256(quantized.values.as_ptr().add(block * RUN).cast())
                };
                let pairs = _mm256_maddubs_epi16(magnitudes, _mm256_sign_epi8(x, w));
                // Lanes 0-3 sum the first 16 values, lanes 4-7 the others.
                let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
                let d = quantized.scales[block];
                let scales =
                    _mm256_set_m128(_mm_set1_ps(d * run.scale[1]), _mm_set1_ps(d * run.scale[0]));
                acc[r] = _mm256_fmadd_ps(sums, scales, acc[r]);
                if has_min {
                    let sums = quantized.sums[block];
                    mins[r] += d * (run.min[0] * sums[0] as f32 + run.min[1] * sums[1] as f32);
                }
            }
        }
        for r in 0..m {
            let lanes = acc[r];
            let half = _mm_add_ps(
                _mm256_castps256_ps128(lanes),
                _mm256_extractf128_ps(lanes, 1),
            );
            let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
            let half = _mm_add_ss(half, _mm_shuffle_ps(half, half, 0b01));
            out[r * count + c] = _mm_cvtss_f32(half) - mins[r];
        }
    }
}

/// [`columns_avx2`] specialized for `Q4_K`: one pass per super-block (its
/// `d`, `dmin` and eight scale/min pairs decoded once), each 32-byte quant
/// chunk loaded once for its two runs (low and high nibbles), and the
/// unsigned nibbles multiplied with the signed activations by
/// `vpmaddubsw` directly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q4k_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 144;
    let runs = k / RUN;
    let blocks = k / 256;
    debug_assert_eq!(reader.row_bytes, blocks * BLOCK);
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut mins = vec![0.0_f32; m];
    let low_mask = _mm256_set1_epi8(0xF);
    let ones = _mm256_set1_epi16(1);
    let values = quantized.values.as_ptr();
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        mins.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let d = half_f16c(block, 0);
            let dmin = half_f16c(block, 2);
            let mut scale = [0.0_f32; 8];
            let mut min = [0.0_f32; 8];
            for j in 0..8 {
                let (sc, mn) = scale_min_k4(j, &block[4..16]);
                scale[j] = d * f32::from(sc);
                min[j] = dmin * f32::from(mn);
            }
            for chunk in 0..4 {
                // SAFETY: a Q4_K super-block holds four 32-byte quant chunks.
                let bytes =
                    unsafe { _mm256_loadu_si256(block.as_ptr().add(16 + 32 * chunk).cast()) };
                let nibbles = [
                    _mm256_and_si256(bytes, low_mask),
                    _mm256_and_si256(_mm256_srli_epi16(bytes, 4), low_mask),
                ];
                for (half, w) in nibbles.into_iter().enumerate() {
                    let j = 2 * chunk + half;
                    let u = b * 8 + j;
                    for r in 0..m {
                        let index = r * runs + u;
                        // SAFETY: each quantized block holds 32 values.
                        let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
                        let sums =
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones));
                        let da = quantized.scales[index];
                        acc[r] = _mm256_fmadd_ps(sums, _mm256_set1_ps(da * scale[j]), acc[r]);
                        let [s0, s1] = quantized.sums[index];
                        mins[r] += da * min[j] * (s0 + s1) as f32;
                    }
                }
            }
        }
        for r in 0..m {
            let lanes = acc[r];
            let half = _mm_add_ps(
                _mm256_castps256_ps128(lanes),
                _mm256_extractf128_ps(lanes, 1),
            );
            let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
            let half = _mm_add_ss(half, _mm_shuffle_ps(half, half, 0b01));
            out[r * count + c] = _mm_cvtss_f32(half) - mins[r];
        }
    }
}

/// Specialized `Q5_K`: [`columns_q4k_avx2`] with each super-block's
/// 32-byte high-bit plane loaded once and bit `j` of each byte added as
/// run `j`'s fifth bit; values stay unsigned (0..31), mins through the
/// activation sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q5k_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 176;
    let (runs, blocks) = (k / RUN, k / 256);
    debug_assert_eq!(reader.row_bytes, blocks * BLOCK);
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut mins = vec![0.0_f32; m];
    let (low_mask, one) = (_mm256_set1_epi8(0xF), _mm256_set1_epi8(1));
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        mins.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let d = half_f16c(block, 0);
            let dmin = half_f16c(block, 2);
            // SAFETY: a Q5_K super-block holds a 32-byte high-bit plane.
            let high = unsafe { _mm256_loadu_si256(block.as_ptr().add(16).cast()) };
            for chunk in 0..4 {
                // SAFETY: a Q5_K super-block holds four 32-byte quant chunks.
                let bytes =
                    unsafe { _mm256_loadu_si256(block.as_ptr().add(48 + 32 * chunk).cast()) };
                let nibbles = [
                    _mm256_and_si256(bytes, low_mask),
                    _mm256_and_si256(_mm256_srli_epi16(bytes, 4), low_mask),
                ];
                for (part, low) in nibbles.into_iter().enumerate() {
                    let j = 2 * chunk + part;
                    let bit =
                        _mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(j as i32)), one);
                    let w = _mm256_or_si256(low, _mm256_slli_epi16(bit, 4));
                    let (sc, mn) = scale_min_k4(j, &block[4..16]);
                    let (scale, min) = (d * f32::from(sc), dmin * f32::from(mn));
                    accumulate_unsigned(
                        w,
                        [scale, scale],
                        [min, min],
                        quantized,
                        runs,
                        b * 8 + j,
                        &mut acc,
                        &mut mins,
                    );
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]) - mins[r];
        }
    }
}

/// [`columns_avx2`] specialized for `Q6_K`: one pass per super-block, each
/// half's two low-nibble chunks and high-bit chunk loaded once for its four
/// runs, the six-bit values kept unsigned (0..63) for `vpmaddubsw` and their
/// -32 offset applied through the activation sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q6k_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 210;
    let runs = k / RUN;
    let blocks = k / 256;
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut offsets = vec![0.0_f32; m];
    let low_mask = _mm256_set1_epi8(0xF);
    let high_mask = _mm256_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    let values = quantized.values.as_ptr();
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        offsets.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let d = half_f16c(block, 208);
            for h in 0..2 {
                // SAFETY: a Q6_K half holds two 32-byte low chunks and one
                // 32-byte high chunk.
                let (low_a, low_b, high) = unsafe {
                    (
                        _mm256_loadu_si256(block.as_ptr().add(64 * h).cast()),
                        _mm256_loadu_si256(block.as_ptr().add(64 * h + 32).cast()),
                        _mm256_loadu_si256(block.as_ptr().add(128 + 32 * h).cast()),
                    )
                };
                let high_bits = [
                    high,
                    _mm256_srli_epi16(high, 2),
                    _mm256_srli_epi16(high, 4),
                    _mm256_srli_epi16(high, 6),
                ];
                let low = [
                    low_a,
                    low_b,
                    _mm256_srli_epi16(low_a, 4),
                    _mm256_srli_epi16(low_b, 4),
                ];
                for g in 0..4 {
                    let w = _mm256_or_si256(
                        _mm256_and_si256(low[g], low_mask),
                        _mm256_slli_epi16(_mm256_and_si256(high_bits[g], high_mask), 4),
                    );
                    let j = 4 * h + g;
                    let sc0 = d * f32::from(block[192 + 8 * h + 2 * g] as i8);
                    let sc1 = d * f32::from(block[192 + 8 * h + 2 * g + 1] as i8);
                    let u = b * 8 + j;
                    for r in 0..m {
                        let index = r * runs + u;
                        // SAFETY: each quantized block holds 32 values.
                        let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
                        let sums =
                            _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones));
                        let da = quantized.scales[index];
                        let scales = _mm256_set_m128(_mm_set1_ps(da * sc1), _mm_set1_ps(da * sc0));
                        acc[r] = _mm256_fmadd_ps(sums, scales, acc[r]);
                        let [s0, s1] = quantized.sums[index];
                        offsets[r] += 32.0 * da * (sc0 * s0 as f32 + sc1 * s1 as f32);
                    }
                }
            }
        }
        for r in 0..m {
            let lanes = acc[r];
            let half = _mm_add_ps(
                _mm256_castps256_ps128(lanes),
                _mm256_extractf128_ps(lanes, 1),
            );
            let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
            let half = _mm_add_ss(half, _mm_shuffle_ps(half, half, 0b01));
            out[r * count + c] = _mm_cvtss_f32(half) - offsets[r];
        }
    }
}

/// Experimental kernel techniques (a diagnostic, read from
/// `MAGNETAR_CPU_KERNEL_TECHNIQUES` once; 0, the default, is the kernels as
/// they were). The bits, each a technique of Strata's CPU kernels that the
/// `s1_expert_matrix_costs` benchmark measures one by one:
///
/// * `1`: `Q2_0` codes used unsigned (0 to 3) against the activations, the
///   `-1` offset taken out at the end from the activation sums, instead of
///   made signed code by code;
/// * `2`: `IQ2_XXS` and `IQ2_S` with the sub-block scales applied in integers
///   and one float step a 256-value block, over activations quantized by 256
///   values (one scale a block) instead of 32. This one changes the values
///   (the activations are rounded more coarsely), so it is a measurement
///   until the tolerance of a CPU lane is declared;
/// * `4`: the next rows of a weight prefetched a fixed distance ahead;
/// * `8`: the `IQ2_XXS`/`IQ2_S` grid entries read with scalar loads, not a
///   hardware gather;
/// * `16`: with `2`, one activation row (a decode step's token) runs in a
///   kernel that keeps its accumulators in registers, reads `IQ2_S` signs
///   and scales without the generic per-run decoder and applies the signs
///   with one `vpsignb`;
/// * `32`: the per-32 kernel (the activations' own quantization, so the same
///   bits as without) keeps one activation row's accumulator in a register.
#[cfg(target_arch = "x86_64")]
pub mod techniques {
    use std::cell::Cell;
    use std::sync::OnceLock;

    pub const Q2_0_UNSIGNED: u32 = 1;
    pub const IQ_Q8K: u32 = 2;
    pub const PREFETCH: u32 = 4;
    pub const SCALAR_GRID: u32 = 8;
    pub const REGISTERS: u32 = 16;
    pub const REGISTERS_EXACT: u32 = 32;

    thread_local! {
        static OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    }

    /// The techniques in force on this thread.
    pub fn mask() -> u32 {
        if let Some(mask) = OVERRIDE.with(Cell::get) {
            return mask;
        }
        static MASK: OnceLock<u32> = OnceLock::new();
        *MASK.get_or_init(|| {
            std::env::var("MAGNETAR_CPU_KERNEL_TECHNIQUES")
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0)
        })
    }

    /// Runs `body` with `mask` in force on this thread (for tests).
    pub fn with<R>(mask: u32, body: impl FnOnce() -> R) -> R {
        let before = OVERRIDE.with(|cell| cell.replace(Some(mask)));
        let result = body();
        OVERRIDE.with(|cell| cell.set(before));
        result
    }
}

/// How far ahead of the row being read the next ones are prefetched, in
/// bytes.
#[cfg(target_arch = "x86_64")]
const PREFETCH_AHEAD: usize = 2048;

/// The sum of an AVX2 register's eight f32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum(lanes: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let half = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps(lanes, 1),
    );
    let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps(half, half, 0b01)))
}

/// Accumulates one run of unsigned weight values `w` (as bytes) for every
/// row: lanes 0-3 of the products scaled by `scale[0]`, lanes 4-7 by
/// `scale[1]`, and each half's activation sum times `offset[p]`
/// subtracted (a min, or a constant offset of the encoding times its
/// scale).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_unsigned(
    w: std::arch::x86_64::__m256i,
    scale: [f32; 2],
    offset: [f32; 2],
    quantized: &QuantizedRows,
    runs: usize,
    u: usize,
    acc: &mut [std::arch::x86_64::__m256],
    offsets: &mut [f32],
) {
    use std::arch::x86_64::*;
    let values = quantized.values.as_ptr();
    for (r, (lanes, total)) in acc.iter_mut().zip(offsets.iter_mut()).enumerate() {
        let index = r * runs + u;
        // SAFETY: each quantized block holds 32 values.
        let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(
            _mm256_maddubs_epi16(w, x),
            _mm256_set1_epi16(1),
        ));
        let da = quantized.scales[index];
        let scales = _mm256_set_m128(_mm_set1_ps(da * scale[1]), _mm_set1_ps(da * scale[0]));
        *lanes = _mm256_fmadd_ps(sums, scales, *lanes);
        let [s0, s1] = quantized.sums[index];
        *total += da * (offset[0] * s0 as f32 + offset[1] * s1 as f32);
    }
}

/// [`accumulate_unsigned`] for signed weight values (one scale per run):
/// `vpmaddubsw` on their magnitudes against the activations carrying their
/// signs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
fn accumulate_signed(
    w: std::arch::x86_64::__m256i,
    scale: f32,
    quantized: &QuantizedRows,
    runs: usize,
    u: usize,
    acc: &mut [std::arch::x86_64::__m256],
) {
    use std::arch::x86_64::*;
    let values = quantized.values.as_ptr();
    let magnitudes = _mm256_sign_epi8(w, w);
    for (r, lanes) in acc.iter_mut().enumerate() {
        let index = r * runs + u;
        // SAFETY: each quantized block holds 32 values.
        let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(
            _mm256_maddubs_epi16(magnitudes, _mm256_sign_epi8(x, w)),
            _mm256_set1_epi16(1),
        ));
        let da = quantized.scales[index];
        *lanes = _mm256_fmadd_ps(sums, _mm256_set1_ps(da * scale), *lanes);
    }
}

/// [`iq_signs`] for every 7-bit index, computed at compile time: the
/// kernels look a sign byte up instead of computing its parity (a
/// `count_ones` the kernels' target features do not make a single
/// instruction).
static IQ_SIGNS: [u8; 128] = {
    let mut table = [0_u8; 128];
    let mut index = 0;
    while index < 128 {
        table[index] = iq_signs(index as u32);
        index += 1;
    }
    table
};

/// One IQ2/IQ3 run's four sign bytes (bit `i` negates value `i` of its
/// 8-value group) and its two 16-value scales, read as [`decode`] does.
#[inline(always)]
fn iq_signs_scale(
    format: PackedWeightFormat,
    block: &[u8],
    run: usize,
    d: f32,
) -> ([u8; 4], [f32; 2]) {
    let mut signs = [0_u8; 4];
    let scale = match format {
        PackedWeightFormat::Iq2Xxs => {
            let aux = word(block, 6 + 8 * run);
            for (l, sign) in signs.iter_mut().enumerate() {
                *sign = IQ_SIGNS[((aux >> (7 * l)) & 0x7F) as usize];
            }
            let scale = d * (0.5 + (aux >> 28) as f32) * 0.25;
            [scale, scale]
        }
        PackedWeightFormat::Iq2Xs => {
            for (l, sign) in signs.iter_mut().enumerate() {
                let at = 2 + 2 * (4 * run + l);
                *sign = IQ_SIGNS[usize::from(block[at + 1] >> 1)];
            }
            let sc = block[66 + run];
            [
                d * (0.5 + f32::from(sc & 0xF)) * 0.25,
                d * (0.5 + f32::from(sc >> 4)) * 0.25,
            ]
        }
        PackedWeightFormat::Iq2S => {
            signs.copy_from_slice(&block[34 + 4 * run..38 + 4 * run]);
            let sc = block[74 + run];
            [
                d * (0.5 + f32::from(sc & 0xF)) * 0.25,
                d * (0.5 + f32::from(sc >> 4)) * 0.25,
            ]
        }
        PackedWeightFormat::Iq3Xxs => {
            let aux = word(block, 66 + 4 * run);
            for (l, sign) in signs.iter_mut().enumerate() {
                *sign = IQ_SIGNS[((aux >> (7 * l)) & 0x7F) as usize];
            }
            let scale = d * (0.5 + (aux >> 28) as f32) * 0.5;
            [scale, scale]
        }
        _ => {
            signs.copy_from_slice(&block[74 + 4 * run..78 + 4 * run]);
            let sc = (block[106 + run / 2] >> (4 * (run % 2))) & 0xF;
            let scale = d * f32::from(1 + 2 * sc);
            [scale, scale]
        }
    };
    (signs, scale)
}

/// The grids as statics, so the gathers read one fixed table each.
static IQ2XXS_GRID: [u64; 256] = iq_grids::IQ2XXS_GRID;
static IQ2XS_GRID: [u64; 512] = iq_grids::IQ2XS_GRID;
static IQ2S_GRID: [u64; 1024] = iq_grids::IQ2S_GRID;
static IQ3XXS_GRID: [u32; 256] = iq_grids::IQ3XXS_GRID;
static IQ3S_GRID: [u32; 512] = iq_grids::IQ3S_GRID;

/// One IQ2/IQ3 run's 32 grid magnitudes, fetched with one AVX2 gather from
/// indices computed in vector registers (the scalar path of
/// a scalar decoder loads and assembles four or eight entries one by one).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iq_grid_gather(
    format: PackedWeightFormat,
    block: &[u8],
    run: usize,
    scalar: bool,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    if scalar {
        // Four scalar loads into one register, as ggml and Strata read the
        // grids, instead of the hardware gather.
        match format {
            PackedWeightFormat::Iq2Xxs => {
                let at = 2 + 8 * run;
                let g = |l: usize| IQ2XXS_GRID[usize::from(block[at + l])] as i64;
                return _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            }
            PackedWeightFormat::Iq2S => {
                let high = u32::from(block[66 + run]);
                let g = |l: usize| {
                    let index = usize::from(block[2 + 4 * run + l])
                        | (((high >> (2 * l)) & 3) << 8) as usize;
                    IQ2S_GRID[index] as i64
                };
                return _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            }
            _ => {}
        }
    }
    let bytes4 =
        |at: usize| _mm_cvtsi32_si128(i32::from_le_bytes(block[at..at + 4].try_into().unwrap()));
    let bytes8 =
        |at: usize| _mm_cvtsi64_si128(i64::from_le_bytes(block[at..at + 8].try_into().unwrap()));
    // SAFETY (all gathers): every index is masked to its table's length.
    unsafe {
        match format {
            PackedWeightFormat::Iq2Xxs => _mm256_i32gather_epi64::<8>(
                IQ2XXS_GRID.as_ptr().cast(),
                _mm_cvtepu8_epi32(bytes4(2 + 8 * run)),
            ),
            PackedWeightFormat::Iq2Xs => {
                let codes = _mm_cvtepu16_epi32(bytes8(2 + 8 * run));
                _mm256_i32gather_epi64::<8>(
                    IQ2XS_GRID.as_ptr().cast(),
                    _mm_and_si128(codes, _mm_set1_epi32(511)),
                )
            }
            PackedWeightFormat::Iq2S => {
                let low = _mm_cvtepu8_epi32(bytes4(2 + 4 * run));
                let high = _mm_srlv_epi32(
                    _mm_set1_epi32(i32::from(block[66 + run])),
                    _mm_setr_epi32(0, 2, 4, 6),
                );
                let high = _mm_slli_epi32(_mm_and_si128(high, _mm_set1_epi32(3)), 8);
                _mm256_i32gather_epi64::<8>(IQ2S_GRID.as_ptr().cast(), _mm_or_si128(low, high))
            }
            PackedWeightFormat::Iq3Xxs => _mm256_i32gather_epi32::<4>(
                IQ3XXS_GRID.as_ptr().cast(),
                _mm256_cvtepu8_epi32(bytes8(2 + 8 * run)),
            ),
            _ => {
                let low = _mm256_cvtepu8_epi32(bytes8(2 + 8 * run));
                let high = _mm256_srlv_epi32(
                    _mm256_set1_epi32(i32::from(block[66 + run])),
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                );
                let high = _mm256_slli_epi32(_mm256_and_si256(high, _mm256_set1_epi32(1)), 8);
                _mm256_i32gather_epi32::<4>(IQ3S_GRID.as_ptr().cast(), _mm256_or_si256(low, high))
            }
        }
    }
}

/// Specialized IQ2/IQ3: each run's four grid entries gathered into one
/// register and their signs applied as a byte mask (a shuffle, an AND and a
/// compare instead of a branch per value), then multiplied with
/// `vpmaddubsw` on magnitudes against sign-carrying activations, the two
/// 16-value scales applied per half register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_iq_grid_avx2<const F: u8>(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    prefetch: bool,
    scalar_grid: bool,
) {
    use std::arch::x86_64::*;
    let format = FORMATS[F as usize];
    let block_bytes = format.block_bytes() as usize;
    let (runs, blocks) = (k / RUN, k / 256);
    let values = quantized.values.as_ptr();
    let mut acc = vec![_mm256_setzero_ps(); m];
    // Byte `8 g + i` of a run takes sign byte `g` and tests bit `i`.
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let ones = _mm256_set1_epi16(1);
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * block_bytes..][..block_bytes];
            if prefetch {
                // A prefetch hint never faults, whatever the address.
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(PREFETCH_AHEAD).cast());
            }
            let d = half_f16c(block, 0);
            for run in 0..8 {
                let (signs, scale) = iq_signs_scale(format, block, run, d);
                // SAFETY: AVX2 is enabled for this function.
                let magnitudes = unsafe { iq_grid_gather(format, block, run, scalar_grid) };
                let sign_bytes =
                    _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(signs)), spread);
                // 0xFF where the value is negative, 0 elsewhere.
                let negative = _mm256_cmpeq_epi8(_mm256_and_si256(sign_bytes, bits), bits);
                // The activations carry the weights' signs; the grid values
                // are the (non-negative) magnitudes.
                let u = b * 8 + run;
                // IQ2_XS and IQ2_S scale each half of a run on its own.
                let scales =
                    if matches!(format, PackedWeightFormat::Iq2Xs | PackedWeightFormat::Iq2S) {
                        _mm256_set_m128(_mm_set1_ps(scale[1]), _mm_set1_ps(scale[0]))
                    } else {
                        _mm256_set1_ps(scale[0])
                    };
                for (r, lanes) in acc.iter_mut().enumerate() {
                    let index = r * runs + u;
                    // SAFETY: each quantized block holds 32 values.
                    let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
                    let x = _mm256_sub_epi8(_mm256_xor_si256(x, negative), negative);
                    let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(magnitudes, x),
                        ones,
                    ));
                    let da = _mm256_set1_ps(quantized.scales[index]);
                    *lanes = _mm256_fmadd_ps(sums, _mm256_mul_ps(scales, da), *lanes);
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]);
        }
    }
}

/// [`columns_iq_grid_avx2`] for one activation row, with the same floating
/// point operations in the same order (so the same bits): the accumulator is
/// one register, not an element of a `Vec` that a run of 32 values turns into
/// a store and a load on the dependent chain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_iq_grid_row1_avx2<const F: u8>(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    prefetch: bool,
    scalar_grid: bool,
) {
    use std::arch::x86_64::*;
    let format = FORMATS[F as usize];
    let block_bytes = format.block_bytes() as usize;
    let (runs, blocks) = (k / RUN, k / 256);
    let values = quantized.values.as_ptr();
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let ones = _mm256_set1_epi16(1);
    debug_assert!(quantized.scales.len() >= runs);
    for c in 0..count {
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks {
            let block = &row[b * block_bytes..][..block_bytes];
            if prefetch {
                // A prefetch hint never faults, whatever the address.
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(PREFETCH_AHEAD).cast());
            }
            let d = half_f16c(block, 0);
            for run in 0..8 {
                let (signs, scale) = iq_signs_scale(format, block, run, d);
                // SAFETY: AVX2 is enabled for this function.
                let magnitudes = unsafe { iq_grid_gather(format, block, run, scalar_grid) };
                let sign_bytes =
                    _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(signs)), spread);
                let negative = _mm256_cmpeq_epi8(_mm256_and_si256(sign_bytes, bits), bits);
                let u = b * 8 + run;
                let scales =
                    if matches!(format, PackedWeightFormat::Iq2Xs | PackedWeightFormat::Iq2S) {
                        _mm256_set_m128(_mm_set1_ps(scale[1]), _mm_set1_ps(scale[0]))
                    } else {
                        _mm256_set1_ps(scale[0])
                    };
                // SAFETY: each quantized block holds 32 values.
                let x = unsafe { _mm256_loadu_si256(values.add(u * RUN).cast()) };
                let x = _mm256_sub_epi8(_mm256_xor_si256(x, negative), negative);
                let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(magnitudes, x),
                    ones,
                ));
                let da = _mm256_set1_ps(quantized.scales[u]);
                acc = _mm256_fmadd_ps(sums, _mm256_mul_ps(scales, da), acc);
            }
        }
        out[c] = hsum(acc);
    }
}

/// Specialized `Q2_0` (every routed expert's down projection of the
/// Qwen3.8-Flash-Next export): a block is 64 values in 18 bytes, an `f16`
/// scale then 16 bytes of 2-bit codes, value `j` in byte `j / 4` at bit
/// `2 (j % 4)` and meaning `(code - 1) d`. A block's 16 code bytes are split
/// into their four bit planes and interleaved back into two runs of signed
/// bytes with unpacks, instead of the decoder's 32 scalar extractions a run;
/// the products are those of the signed accumulator the other grids use.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q20_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 18;
    let runs = k / RUN;
    let mut acc = vec![_mm256_setzero_ps(); m];
    let three = _mm_set1_epi8(3);
    let one = _mm256_set1_epi8(1);
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for (b, block) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
            let d = half_f16c(block, 0);
            // SAFETY: a block holds its 16 code bytes after the scale.
            let bytes = unsafe { _mm_loadu_si128(block.as_ptr().add(2).cast()) };
            let plane0 = _mm_and_si128(bytes, three);
            let plane1 = _mm_and_si128(_mm_srli_epi16::<2>(bytes), three);
            let plane2 = _mm_and_si128(_mm_srli_epi16::<4>(bytes), three);
            let plane3 = _mm_and_si128(_mm_srli_epi16::<6>(bytes), three);
            // The planes interleaved in pairs (`p0 p1` and `p2 p3` for each
            // code byte), then the pairs: four consecutive codes per code
            // byte, in value order. The low halves are run 0 (code bytes 0
            // to 7), the high halves run 1.
            let low01 = _mm_unpacklo_epi8(plane0, plane1);
            let high01 = _mm_unpackhi_epi8(plane0, plane1);
            let low23 = _mm_unpacklo_epi8(plane2, plane3);
            let high23 = _mm_unpackhi_epi8(plane2, plane3);
            let run0 = _mm256_set_m128i(
                _mm_unpackhi_epi16(low01, low23),
                _mm_unpacklo_epi16(low01, low23),
            );
            let run1 = _mm256_set_m128i(
                _mm_unpackhi_epi16(high01, high23),
                _mm_unpacklo_epi16(high01, high23),
            );
            accumulate_signed(
                _mm256_sub_epi8(run0, one),
                d,
                quantized,
                runs,
                2 * b,
                &mut acc,
            );
            accumulate_signed(
                _mm256_sub_epi8(run1, one),
                d,
                quantized,
                runs,
                2 * b + 1,
                &mut acc,
            );
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]);
        }
    }
}

/// `Q2_0` with the codes kept unsigned (0 to 3): `vpmaddubsw` takes them
/// against the signed activations as they are, and the `-1` offset of every
/// code comes out at the end as `d * scale * sum(activations)` of each run
/// (the sums `quantize_rows` keeps), where [`columns_q20_avx2`] subtracts 1
/// from every code byte and takes a sign pass over every run. The products
/// are exact in `i16` (a pair is at most `2 * 3 * 127`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_q20_unsigned_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    prefetch: bool,
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 18;
    let runs = k / RUN;
    let values = quantized.values.as_ptr();
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut offset = vec![0.0_f32; m];
    let three = _mm_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        offset.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for (b, block) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
            if prefetch {
                // A prefetch hint never faults, whatever the address.
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(PREFETCH_AHEAD).cast());
            }
            let d = half_f16c(block, 0);
            // SAFETY: a block holds its 16 code bytes after the scale.
            let bytes = unsafe { _mm_loadu_si128(block.as_ptr().add(2).cast()) };
            let plane0 = _mm_and_si128(bytes, three);
            let plane1 = _mm_and_si128(_mm_srli_epi16::<2>(bytes), three);
            let plane2 = _mm_and_si128(_mm_srli_epi16::<4>(bytes), three);
            let plane3 = _mm_and_si128(_mm_srli_epi16::<6>(bytes), three);
            let low01 = _mm_unpacklo_epi8(plane0, plane1);
            let high01 = _mm_unpackhi_epi8(plane0, plane1);
            let low23 = _mm_unpacklo_epi8(plane2, plane3);
            let high23 = _mm_unpackhi_epi8(plane2, plane3);
            let run0 = _mm256_set_m128i(
                _mm_unpackhi_epi16(low01, low23),
                _mm_unpacklo_epi16(low01, low23),
            );
            let run1 = _mm256_set_m128i(
                _mm_unpackhi_epi16(high01, high23),
                _mm_unpacklo_epi16(high01, high23),
            );
            for (u, codes) in [(2 * b, run0), (2 * b + 1, run1)] {
                for (r, lanes) in acc.iter_mut().enumerate() {
                    let index = r * runs + u;
                    // SAFETY: each quantized block holds 32 values.
                    let x = unsafe { _mm256_loadu_si256(values.add(index * RUN).cast()) };
                    let sums =
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(codes, x), ones));
                    let scale = d * quantized.scales[index];
                    *lanes = _mm256_fmadd_ps(sums, _mm256_set1_ps(scale), *lanes);
                    let [low, high] = quantized.sums[index];
                    offset[r] += scale * (low + high) as f32;
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]) - offset[r];
        }
    }
}

/// `IQ2_XXS` and `IQ2_S` as Strata's CPU kernels read them: the activations
/// quantized by 256 values (one scale a block, `quantize_q8k`), the grid
/// magnitudes times the sign-carrying activations by `vpmaddubsw`, the
/// sub-block scales (`2 s + 1`, in 16-bit lanes) applied by `vpmaddwd` and
/// added in integers over the block's eight runs, and one float step a block
/// (`d * 0.125 * activation scale`) where [`columns_iq_grid_avx2`] takes one
/// a run of 32. The accumulated integers stay far inside `i32` (at most
/// `8 * 2 * 2 * 43 * 127 * 31`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_iq_q8k_avx2<const F: u8>(
    reader: &RunReader<'_>,
    rows: &[f32],
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    prefetch: bool,
    scalar_grid: bool,
) {
    use std::arch::x86_64::*;
    let format = FORMATS[F as usize];
    let block_bytes = format.block_bytes() as usize;
    let blocks = k / 256;
    let (values, scales) = quantize_q8k(rows, k);
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut sums = vec![_mm256_setzero_si256(); m];
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * block_bytes..][..block_bytes];
            if prefetch {
                // A prefetch hint never faults, whatever the address.
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(PREFETCH_AHEAD).cast());
            }
            let d = half_f16c(block, 0);
            sums.iter_mut()
                .for_each(|lanes| *lanes = _mm256_setzero_si256());
            for run in 0..8 {
                let (signs, _) = iq_signs_scale(format, block, run, d);
                let (low, high) = match format {
                    PackedWeightFormat::Iq2Xxs => {
                        let scale = (word(block, 6 + 8 * run) >> 28) as i16 * 2 + 1;
                        (scale, scale)
                    }
                    _ => {
                        let packed = block[74 + run];
                        (
                            i16::from(packed & 0xF) * 2 + 1,
                            i16::from(packed >> 4) * 2 + 1,
                        )
                    }
                };
                // SAFETY: AVX2 is enabled for this function.
                let magnitudes = unsafe { iq_grid_gather(format, block, run, scalar_grid) };
                let sign_bytes =
                    _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(signs)), spread);
                let negative = _mm256_cmpeq_epi8(_mm256_and_si256(sign_bytes, bits), bits);
                let weights = _mm256_set_m128i(_mm_set1_epi16(high), _mm_set1_epi16(low));
                for (r, lanes) in sums.iter_mut().enumerate() {
                    let at = r * k + b * 256 + run * RUN;
                    // SAFETY: the quantized row holds `k` values.
                    let x = unsafe { _mm256_loadu_si256(values.as_ptr().add(at).cast()) };
                    let x = _mm256_sub_epi8(_mm256_xor_si256(x, negative), negative);
                    let products = _mm256_maddubs_epi16(magnitudes, x);
                    *lanes = _mm256_add_epi32(*lanes, _mm256_madd_epi16(products, weights));
                }
            }
            for (r, lanes) in acc.iter_mut().enumerate() {
                let scale = d * 0.125 * scales[r * blocks + b];
                *lanes =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[r]), _mm256_set1_ps(scale), *lanes);
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]);
        }
    }
}

/// Both 16-value scales of a half run as `2 s + 1` in 16-bit lanes, indexed by
/// the scale byte (low nibble: lanes 0-7, high nibble: lanes 8-15).
#[cfg(target_arch = "x86_64")]
static SCALE_LANES: [[i16; 16]; 256] = scale_lanes();

#[cfg(target_arch = "x86_64")]
const fn scale_lanes() -> [[i16; 16]; 256] {
    let mut table = [[0_i16; 16]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut lane = 0;
        while lane < 8 {
            table[byte][lane] = (2 * (byte & 15) + 1) as i16;
            table[byte][lane + 8] = (2 * (byte >> 4) + 1) as i16;
            lane += 1;
        }
        byte += 1;
    }
    table
}

/// [`columns_iq_q8k_avx2`] for one activation row: the block's integer sum
/// and the float accumulator live in registers (the general kernel keeps one
/// per activation row in a `Vec`, which a run of 32 values makes a store and
/// a load on the dependent chain), `IQ2_S` signs and both scales are read
/// straight from the block, the scales from a table, and the signs are
/// applied to the activations by one `vpsignb`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_iq_q8k_row1_avx2<const F: u8>(
    reader: &RunReader<'_>,
    rows: &[f32],
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    prefetch: bool,
    scalar_grid: bool,
) {
    use std::arch::x86_64::*;
    let format = FORMATS[F as usize];
    let block_bytes = format.block_bytes() as usize;
    let blocks = k / 256;
    let (values, scales) = quantize_q8k(rows, k);
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let ones = _mm256_set1_epi8(1);
    for c in 0..count {
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks {
            let block = &row[b * block_bytes..][..block_bytes];
            if prefetch {
                // A prefetch hint never faults, whatever the address.
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(PREFETCH_AHEAD).cast());
            }
            let d = half_f16c(block, 0);
            let mut sum = _mm256_setzero_si256();
            for run in 0..8 {
                let (signs, scale_byte) = match format {
                    PackedWeightFormat::Iq2S => (
                        [
                            block[34 + 4 * run],
                            block[35 + 4 * run],
                            block[36 + 4 * run],
                            block[37 + 4 * run],
                        ],
                        usize::from(block[74 + run]),
                    ),
                    _ => {
                        let (signs, _) = iq_signs_scale(format, block, run, d);
                        // The one scale of an `IQ2_XXS` run in both nibbles.
                        (signs, ((word(block, 6 + 8 * run) >> 28) as usize) * 17)
                    }
                };
                // SAFETY: AVX2 is enabled for this function.
                let magnitudes = unsafe { iq_grid_gather(format, block, run, scalar_grid) };
                let sign_bytes =
                    _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(signs)), spread);
                let negative = _mm256_cmpeq_epi8(_mm256_and_si256(sign_bytes, bits), bits);
                // -1 where the weight is negative, +1 elsewhere.
                let sign = _mm256_or_si256(negative, ones);
                // SAFETY: the quantized row holds `k` values and the table
                // 16 lanes a byte.
                let x =
                    unsafe { _mm256_loadu_si256(values.as_ptr().add(b * 256 + run * RUN).cast()) };
                let weights =
                    unsafe { _mm256_loadu_si256(SCALE_LANES[scale_byte].as_ptr().cast()) };
                let products = _mm256_maddubs_epi16(magnitudes, _mm256_sign_epi8(x, sign));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(products, weights));
            }
            let scale = d * 0.125 * scales[b];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(scale), acc);
        }
        out[c] = hsum(acc);
    }
}

/// `rows` (row-major, each `k` long, `k` a multiple of 256) quantized by
/// blocks of 256 values with one scale each: the values and the scales.
/// Values round to nearest, ties to even, as the format's reference quantizer
/// (`quantize_row_q8_K`) does and as `quantize_rows` does.
#[cfg(target_arch = "x86_64")]
pub(crate) fn quantize_q8k(rows: &[f32], k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut values = vec![0_i8; rows.len()];
    let mut scales = Vec::with_capacity(rows.len() / 256);
    for (block, out) in rows
        .as_chunks::<256>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<256>().0.iter_mut())
    {
        let amax = block.iter().fold(0.0_f32, |max, x| max.max(x.abs()));
        let d = amax / 127.0;
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (value, slot) in block.iter().zip(out.iter_mut()) {
            *slot = (value * inverse).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        scales.push(d);
    }
    debug_assert_eq!(rows.len() % k.max(1), 0);
    (values, scales)
}

/// Specialized `Q2_K`: each half's 32 quant bytes loaded once for its four
/// runs (bits `2 j`), unsigned 0..3 against the activations, mins through
/// the activation sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q2k_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 84;
    let (runs, blocks) = (k / RUN, k / 256);
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut mins = vec![0.0_f32; m];
    let mask = _mm256_set1_epi8(3);
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        mins.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let d = half_f16c(block, 80);
            let dmin = half_f16c(block, 82);
            for h in 0..2 {
                // SAFETY: a Q2_K half holds 32 quant bytes.
                let bytes = unsafe { _mm256_loadu_si256(block.as_ptr().add(16 + 32 * h).cast()) };
                let shifted = [
                    bytes,
                    _mm256_srli_epi16(bytes, 2),
                    _mm256_srli_epi16(bytes, 4),
                    _mm256_srli_epi16(bytes, 6),
                ];
                for (j, bits) in shifted.into_iter().enumerate() {
                    let (sc0, sc1) = (block[8 * h + 2 * j], block[8 * h + 2 * j + 1]);
                    accumulate_unsigned(
                        _mm256_and_si256(bits, mask),
                        [d * f32::from(sc0 & 0xF), d * f32::from(sc1 & 0xF)],
                        [dmin * f32::from(sc0 >> 4), dmin * f32::from(sc1 >> 4)],
                        quantized,
                        runs,
                        b * 8 + 4 * h + j,
                        &mut acc,
                        &mut mins,
                    );
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]) - mins[r];
        }
    }
}

/// A `Q3_K` super-block's sixteen sub-block scales as `d * (scale - 32)`,
/// unpacked from their twelve bytes with SSE (low nibbles from bytes 0..8,
/// high two bits from bytes 8..12), not one at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn q3k_scales_avx2(block: &[u8], d: f32) -> [f32; 16] {
    use std::arch::x86_64::*;
    let packed = &block[96..108];
    let low8 = u64::from_le_bytes(packed[..8].try_into().unwrap());
    let high4 = u32::from_le_bytes(packed[8..12].try_into().unwrap());
    let nibble = _mm_set1_epi8(0xF);
    let low = _mm_cvtsi64_si128(low8 as i64);
    // Scale i's low nibble: byte i % 8's low (i < 8) or high (i >= 8) one.
    let low = _mm_unpacklo_epi64(
        _mm_and_si128(low, nibble),
        _mm_and_si128(_mm_srli_epi16(low, 4), nibble),
    );
    // Scale i's high two bits: bits 2 (i / 4) of byte 8 + i % 4.
    let high = _mm_srlv_epi32(_mm_set1_epi32(high4 as i32), _mm_setr_epi32(0, 2, 4, 6));
    let high = _mm_slli_epi16(_mm_and_si128(high, _mm_set1_epi8(3)), 4);
    let scales = _mm_sub_epi8(_mm_or_si128(low, high), _mm_set1_epi8(32));
    let d = _mm_set1_ps(d);
    let mut out = [0.0_f32; 16];
    for (q, chunk) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let bytes = match q {
            0 => scales,
            1 => _mm_srli_si128(scales, 4),
            2 => _mm_srli_si128(scales, 8),
            _ => _mm_srli_si128(scales, 12),
        };
        let values = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(bytes)), d);
        // SAFETY: `chunk` holds four f32s.
        unsafe { _mm_storeu_ps(chunk.as_mut_ptr(), values) };
    }
    out
}

/// Specialized `Q3_K`: each half's 32 quant bytes and the 32 mask bytes
/// loaded once and shifted by constants from run to run (each run's high
/// bit moved straight to bit 2), values kept
/// unsigned (0..7) and their -4 offset applied through the activation
/// sums; the sixteen scales unpacked with SSE once per super-block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_q3k_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 110;
    let (runs, blocks) = (k / RUN, k / 256);
    let mut acc = vec![_mm256_setzero_ps(); m];
    let mut offsets = vec![0.0_f32; m];
    let (low_mask, bit2) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        offsets.iter_mut().for_each(|value| *value = 0.0);
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let scales = q3k_scales_avx2(block, half_f16c(block, 108));
            // SAFETY: a Q3_K block starts with 32 mask bytes.
            let mask = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            for h in 0..2 {
                // SAFETY: a Q3_K half holds 32 quant bytes.
                let mut bytes =
                    unsafe { _mm256_loadu_si256(block.as_ptr().add(32 + 32 * h).cast()) };
                for j in 0..4 {
                    // Run `n`'s high bit (bit `n` of each mask byte) moved
                    // to bit 2: within each byte, as only bit 2 is kept.
                    let high = match 4 * h + j {
                        0 => _mm256_slli_epi16(mask, 2),
                        1 => _mm256_slli_epi16(mask, 1),
                        2 => mask,
                        3 => _mm256_srli_epi16(mask, 1),
                        4 => _mm256_srli_epi16(mask, 2),
                        5 => _mm256_srli_epi16(mask, 3),
                        6 => _mm256_srli_epi16(mask, 4),
                        _ => _mm256_srli_epi16(mask, 5),
                    };
                    let w = _mm256_or_si256(
                        _mm256_and_si256(bytes, low_mask),
                        _mm256_and_si256(high, bit2),
                    );
                    let scale = [scales[8 * h + 2 * j], scales[8 * h + 2 * j + 1]];
                    accumulate_unsigned(
                        w,
                        scale,
                        [4.0 * scale[0], 4.0 * scale[1]],
                        quantized,
                        runs,
                        b * 8 + 4 * h + j,
                        &mut acc,
                        &mut offsets,
                    );
                    bytes = _mm256_srli_epi16(bytes, 2);
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]) - offsets[r];
        }
    }
}

/// Two 16-byte runs' worth of packed nibbles as their 4-bit codes, one byte
/// each: `(first run, second run)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn nibble_pair(
    bytes: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0xF);
    let low = _mm256_and_si256(bytes, mask);
    let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
    (
        _mm256_permute2x128_si256(low, high, 0x20),
        _mm256_permute2x128_si256(low, high, 0x31),
    )
}

/// `table`'s values for the two runs of [`nibble_pair`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn iq4_pair(
    bytes: std::arch::x86_64::__m256i,
    table: &[i8; 16],
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let (first, second) = nibble_pair(bytes);
    // SAFETY: the table holds 16 bytes.
    let table = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
    let table = _mm256_set_m128i(table, table);
    (
        _mm256_shuffle_epi8(table, first),
        _mm256_shuffle_epi8(table, second),
    )
}

/// Specialized `IQ4_XS`: scales decoded once per super-block, two runs'
/// index bytes loaded together and mapped through the table by
/// `vpshufb`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn columns_iq4xs_avx2(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BLOCK: usize = 136;
    let (runs, blocks) = (k / RUN, k / 256);
    let mut acc = vec![_mm256_setzero_ps(); m];
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        for b in 0..blocks {
            let block = &row[b * BLOCK..][..BLOCK];
            let d = half_f16c(block, 0);
            let scales = iq4_xs_scales(&block[2..8]);
            for pair in 0..4 {
                // SAFETY: two IQ4_XS runs hold 32 index bytes.
                let bytes = unsafe { _mm256_loadu_si256(block.as_ptr().add(8 + 32 * pair).cast()) };
                let (w0, w1) = iq4_pair(bytes, &IQ4_NL_VALUES);
                for (i, w) in [(0, w0), (1, w1)] {
                    let j = 2 * pair + i;
                    accumulate_signed(
                        w,
                        d * f32::from(scales[j]),
                        quantized,
                        runs,
                        b * 8 + j,
                        &mut acc,
                    );
                }
            }
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]);
        }
    }
}

/// Specialized `IQ4_NL`, and `Q4_0` laid out alike: two consecutive
/// blocks' index bytes gathered into one register and mapped through
/// `table` by `vpshufb`. With `ZP`, `Q4Zp` blocks: each block's zero point
/// is subtracted from its codes and `table` is not read.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn columns_iq4nl_avx2<const ZP: bool>(
    reader: &RunReader<'_>,
    quantized: &QuantizedRows,
    m: usize,
    k: usize,
    first: usize,
    count: usize,
    out: &mut [f32],
    table: &[i8; 16],
) {
    use std::arch::x86_64::*;
    // A block is an `f16` scale, for `ZP` a zero point and a zero byte,
    // then 16 bytes of codes.
    let (size, codes) = if ZP { (20, 4) } else { (18, 2) };
    let runs = k / RUN;
    let mut acc = vec![_mm256_setzero_ps(); m];
    for c in 0..count {
        acc.iter_mut()
            .for_each(|lanes| *lanes = _mm256_setzero_ps());
        let row = &reader.bytes[(first + c) * reader.row_bytes..][..reader.row_bytes];
        let mut u = 0;
        while u < runs {
            let pair = u + 1 < runs;
            let block0 = &row[u * size..][..size];
            // SAFETY: each block holds 16 code bytes from `codes`.
            let low = unsafe { _mm_loadu_si128(block0.as_ptr().add(codes).cast()) };
            let high = if pair {
                // SAFETY: as above, for the next block.
                unsafe { _mm_loadu_si128(row.as_ptr().add((u + 1) * size + codes).cast()) }
            } else {
                _mm_setzero_si128()
            };
            let bytes = _mm256_set_m128i(high, low);
            let (w0, w1) = if ZP {
                let (q0, q1) = nibble_pair(bytes);
                let zero0 = _mm256_set1_epi8(block0[2] as i8);
                let zero1 = _mm256_set1_epi8(if pair {
                    row[(u + 1) * size + 2] as i8
                } else {
                    0
                });
                (_mm256_sub_epi8(q0, zero0), _mm256_sub_epi8(q1, zero1))
            } else {
                iq4_pair(bytes, table)
            };
            accumulate_signed(w0, half_f16c(block0, 0), quantized, runs, u, &mut acc);
            if pair {
                let d1 = half_f16c(&row[(u + 1) * size..][..size], 0);
                accumulate_signed(w1, d1, quantized, runs, u + 1, &mut acc);
            }
            u += 2;
        }
        for r in 0..m {
            out[r * count + c] = hsum(acc[r]);
        }
    }
}

/// A block's per-run half scales and mins, computed once per block
/// (k-quant and IQ4_XS super-blocks hold eight runs).
#[derive(Default)]
struct BlockCache {
    start: usize,
    scales: [[f32; 2]; 8],
    mins: [[f32; 2]; 8],
}

/// An `f16`'s value through the F16C conversion instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
fn half_f16c(bytes: &[u8], at: usize) -> f32 {
    use std::arch::x86_64::*;
    let bits = i32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
}

/// Fills `cache` for `block` of format `format` (k-quants and IQ4_XS).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
fn fill_block_cache(format: PackedWeightFormat, block: &[u8], cache: &mut BlockCache) {
    match format {
        PackedWeightFormat::Q4K => {
            let d = half_f16c(block, 0);
            let dmin = half_f16c(block, 2);
            for run in 0..8 {
                let (sc, m) = scale_min_k4(run, &block[4..16]);
                cache.scales[run] = [d * f32::from(sc); 2];
                cache.mins[run] = [dmin * f32::from(m); 2];
            }
        }
        PackedWeightFormat::Q6K => {
            let d = half_f16c(block, 208);
            for run in 0..8 {
                let (h, g) = (run / 4, run % 4);
                let sc = |i: usize| d * f32::from(block[192 + 8 * h + 2 * g + i] as i8);
                cache.scales[run] = [sc(0), sc(1)];
                cache.mins[run] = [0.0, 0.0];
            }
        }
        PackedWeightFormat::Iq4Xs => {
            let d = half_f16c(block, 0);
            for (run, scale) in iq4_xs_scales(&block[2..8]).into_iter().enumerate() {
                cache.scales[run] = [d * f32::from(scale); 2];
                cache.mins[run] = [0.0, 0.0];
            }
        }
        _ => {}
    }
}

/// A run's 32 signed values as one AVX2 register, its scales and mins in
/// `run`: decoded straight from the block bytes for `Q8_0` (a load),
/// `Q4_K` (a shift and a mask), `Q6_K` (shifts, masks and a subtraction)
/// and the IQ4 formats (`vpshufb` through the non-linear table), with
/// block scales computed once per block; through [`decode`] for the others.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn vector_run<const F: u8>(
    reader: &RunReader<'_>,
    row: usize,
    index: usize,
    run: &mut Run,
    cache: &mut BlockCache,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let (block, local) = reader.block(row, index);
    let format = FORMATS[F as usize];
    if matches!(
        format,
        PackedWeightFormat::Q4K | PackedWeightFormat::Q6K | PackedWeightFormat::Iq4Xs
    ) {
        let start = block.as_ptr() as usize;
        if cache.start != start {
            fill_block_cache(format, block, cache);
            cache.start = start;
        }
        run.scale = cache.scales[local];
        run.min = cache.mins[local];
    }
    let nibbles = |bytes: __m128i| {
        let low = _mm_and_si128(bytes, _mm_set1_epi8(0xF));
        let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0xF));
        _mm256_set_m128i(high, low)
    };
    let iq4 = |indices: __m256i, table: &[i8; 16]| {
        // SAFETY: the table holds 16 bytes.
        let table = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
        _mm256_shuffle_epi8(_mm256_set_m128i(table, table), indices)
    };
    match FORMATS[F as usize] {
        PackedWeightFormat::Q8_0 => {
            let d = half_f16c(block, 0);
            run.scale = [d, d];
            run.min = [0.0, 0.0];
            // SAFETY: a Q8_0 block holds 32 quants after its scale.
            unsafe { _mm256_loadu_si256(block.as_ptr().add(2).cast()) }
        }
        PackedWeightFormat::Q4K => {
            // SAFETY: each Q4_K chunk holds 32 quant bytes.
            let bytes =
                unsafe { _mm256_loadu_si256(block.as_ptr().add(16 + 32 * (local / 2)).cast()) };
            let bytes = if local % 2 == 0 {
                bytes
            } else {
                _mm256_srli_epi16(bytes, 4)
            };
            _mm256_and_si256(bytes, _mm256_set1_epi8(0xF))
        }
        PackedWeightFormat::Q6K => {
            let (h, g) = (local / 4, local % 4);
            // SAFETY: the low and high quant bytes of a run are 32 each.
            let (low, high) = unsafe {
                (
                    _mm256_loadu_si256(block.as_ptr().add(64 * h + 32 * (g % 2)).cast()),
                    _mm256_loadu_si256(block.as_ptr().add(128 + 32 * h).cast()),
                )
            };
            let low = if g < 2 {
                low
            } else {
                _mm256_srli_epi16(low, 4)
            };
            let low = _mm256_and_si256(low, _mm256_set1_epi8(0xF));
            let high = match g {
                0 => high,
                1 => _mm256_srli_epi16(high, 2),
                2 => _mm256_srli_epi16(high, 4),
                _ => _mm256_srli_epi16(high, 6),
            };
            let high = _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4);
            _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(32))
        }
        PackedWeightFormat::Iq4Nl | PackedWeightFormat::Q4_0 => {
            let d = half_f16c(block, 0);
            run.scale = [d, d];
            run.min = [0.0, 0.0];
            let table = if format == PackedWeightFormat::Q4_0 {
                &Q4_0_VALUES
            } else {
                &IQ4_NL_VALUES
            };
            // SAFETY: an IQ4_NL or Q4_0 block holds 16 index bytes after
            // its scale.
            iq4(
                nibbles(unsafe { _mm_loadu_si128(block.as_ptr().add(2).cast()) }),
                table,
            )
        }
        PackedWeightFormat::Q4Zp => {
            let d = half_f16c(block, 0);
            run.scale = [d, d];
            run.min = [0.0, 0.0];
            // SAFETY: a Q4Zp block holds 16 code bytes after its four
            // header bytes.
            let codes = nibbles(unsafe { _mm_loadu_si128(block.as_ptr().add(4).cast()) });
            _mm256_sub_epi8(codes, _mm256_set1_epi8(block[2] as i8))
        }
        PackedWeightFormat::Iq4Xs => {
            // SAFETY: each IQ4_XS run holds 16 index bytes.
            iq4(
                nibbles(unsafe { _mm_loadu_si128(block.as_ptr().add(8 + 16 * local).cast()) }),
                &IQ4_NL_VALUES,
            )
        }
        format => {
            decode(format, block, local, run);
            // SAFETY: `run.q` holds 32 bytes.
            unsafe { _mm256_loadu_si256(run.q.as_ptr().cast()) }
        }
    }
}

/// `out[r][c - 32 first_run]` for the output columns of runs
/// `first_run..first_run + run_count` of `a x W`, `W` packed with its stored
/// rows the *input* rows (an untransposed `[k, n]` weight, or a tied
/// embedding table read transposed): each stored row `j` adds `a[r][j]`
/// times its decoded values. f32 activations; every weight value is
/// decoded once.
pub fn axpy_columns(
    reader: &RunReader<'_>,
    a: &[f32],
    m: usize,
    k: usize,
    first_run: usize,
    run_count: usize,
    out: &mut [f32],
) {
    let width = run_count * RUN;
    let mut run = Run::default();
    let mut values = [0.0_f32; RUN];
    for j in 0..k {
        for u in 0..run_count {
            reader.read(j, first_run + u, &mut run);
            for (i, value) in values.iter_mut().enumerate() {
                let p = i / 16;
                *value = run.scale[p] * f32::from(run.q[i]) - run.min[p];
            }
            for r in 0..m {
                let weight = a[r * k + j];
                if weight == 0.0 {
                    continue;
                }
                let row = &mut out[r * width + u * RUN..r * width + u * RUN + RUN];
                for (o, &value) in row.iter_mut().zip(&values) {
                    *o += weight * value;
                }
            }
        }
    }
}

/// Element `index` of stored row `row`.
pub fn element(reader: &RunReader<'_>, row: usize, index: usize) -> f32 {
    let mut run = Run::default();
    reader.read(row, index / RUN, &mut run);
    let i = index % RUN;
    let p = i / 16;
    run.scale[p] * f32::from(run.q[i]) - run.min[p]
}

/// Stored row `row` of a packed weight as f32 values (an embedding row of
/// an untransposed table).
pub fn dequantize_row(reader: &RunReader<'_>, row: usize, cols: usize, out: &mut [f32]) {
    let mut run = Run::default();
    for u in 0..cols / RUN {
        reader.read(row, u, &mut run);
        for (i, value) in out[u * RUN..u * RUN + RUN].iter_mut().enumerate() {
            let p = i / 16;
            *value = run.scale[p] * f32::from(run.q[i]) - run.min[p];
        }
    }
}
