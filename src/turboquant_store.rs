//! A `[capacity, width]` KV store in a TurboQuant precision (`tq4`, `tq3`),
//! held as what the codec produces and no f32 mirror of it
//! (`CPU Providers Report TurboQuant KV Stores At The Size They Hold`), the
//! way the Reference CPU of the Runtime holds it.
//!
//! The store keeps, for each head of each row, its packed codes and its f32
//! norm; one f32 offset per column, set by the write at row 0; and its first
//! rows exact as f32 when it was created with an exact head. Reads dequantize
//! it, bit for bit like [`TurboQuantStoreState::write`]'s round trip.

use magnetar_provider_api::{
    HostTensor, KvStorePrecision, ReferenceCpuError, ReferenceCpuErrorCode, turboquant_codebook,
    turboquant_pack, turboquant_quantize_head, turboquant_rotate_back, turboquant_signs,
    turboquant_store_offsets,
};

/// The norm of a head nothing has been written to since its store's history
/// started. A written head's norm is the root of a sum of squares, never
/// `-0.0`.
const UNWRITTEN_HEAD_NORM: f32 = -0.0;

#[derive(Clone, Debug)]
pub(crate) struct TurboQuantKvStore {
    precision: KvStorePrecision,
    head_dimension: u64,
    capacity: u64,
    /// One a column, set by the write at row 0; zeros before it.
    offsets: Vec<f32>,
    /// `capacity` rows of a record a head: its packed indices, then its norm.
    codes: Vec<u8>,
    /// The first rows, kept exact beside their codes
    /// (`keep-turboquant-kv-head-exact`).
    exact: Vec<f32>,
}

impl TurboQuantKvStore {
    /// A store nothing has been written to. `None` for another kind of
    /// precision, an unsupported geometry, or sizes that overflow.
    pub(crate) fn new(
        precision: KvStorePrecision,
        head_dimension: u64,
        capacity: u64,
        width: u64,
        exact_rows: u64,
    ) -> Option<Self> {
        if !precision.is_turboquant()
            || width == 0
            || !precision.supports_head_dimension(head_dimension)
            || !width.is_multiple_of(head_dimension)
        {
            return None;
        }
        let size = |bytes: Option<u64>| usize::try_from(bytes?).ok();
        let mut store = Self {
            precision,
            head_dimension,
            capacity,
            offsets: vec![0.0; size(Some(width))?],
            codes: vec![0; size(precision.stored_bytes(capacity, width, head_dimension))?],
            exact: vec![0.0; size(exact_rows.min(capacity).checked_mul(width))?],
        };
        store.forget();
        Some(store)
    }

    pub(crate) fn precision(&self) -> KvStorePrecision {
        self.precision
    }

    pub(crate) fn head_dimension(&self) -> u64 {
        self.head_dimension
    }

    /// `[capacity, width]`.
    pub(crate) fn shape(&self) -> [u64; 2] {
        [self.capacity, self.width() as u64]
    }

    fn width(&self) -> usize {
        self.offsets.len()
    }

    fn record_bytes(&self) -> usize {
        self.precision.head_row_bytes(self.head_dimension) as usize
    }

    fn bits(&self) -> u32 {
        self.precision.bits().expect("a TurboQuant precision")
    }

    /// Makes every row one that was never written.
    fn forget(&mut self) {
        let record = self.record_bytes();
        for head in self.codes.chunks_exact_mut(record) {
            let (indices, norm) = head.split_at_mut(record - 4);
            indices.fill(0);
            norm.copy_from_slice(&UNWRITTEN_HEAD_NORM.to_le_bytes());
        }
        self.exact.fill(0.0);
    }

    /// The bytes of the buffers this store holds: its codes, its offsets and
    /// its exact rows.
    pub(crate) fn byte_len(&self) -> u64 {
        let f32_values = self.offsets.len() + self.exact.len();
        (self.codes.len() + f32_values * std::mem::size_of::<f32>()) as u64
    }

    /// Expands the rows from `first` on into `out`, which holds a whole number
    /// of rows: the f32 values attention computes with. `None` when `out`
    /// reaches past the store or the persisted bytes are not whole records.
    pub(crate) fn decode_rows_into(&self, first: u64, out: &mut [f32]) -> Option<()> {
        let (width, dimension) = (self.width(), self.head_dimension as usize);
        let first = usize::try_from(first).ok()?;
        if !out.len().is_multiple_of(width) || first + out.len() / width > self.capacity as usize {
            return None;
        }
        let (signs, codebook) = (
            turboquant_signs(self.head_dimension),
            turboquant_codebook(self.head_dimension, self.bits()),
        );
        let heads_per_row = width / dimension;
        let first_head = first * heads_per_row;
        let record = self.record_bytes();
        let exact = self.exact.len();
        out.fill(0.0);
        let kept = exact.saturating_sub(first * width).min(out.len());
        if kept > 0 {
            out[..kept].copy_from_slice(&self.exact[first * width..first * width + kept]);
        }
        let mut scratch = vec![0.0_f32; dimension];
        let heads = out
            .chunks_exact_mut(dimension)
            .zip(self.codes.chunks_exact(record).skip(first_head))
            .enumerate()
            // Heads below the exact rows were copied above.
            .skip(kept / dimension);
        for (at, (values, record)) in heads {
            let (indices, norm) = record.split_at(record.len() - 4);
            let norm = f32::from_le_bytes(norm.try_into().ok()?);
            if norm.to_bits() == UNWRITTEN_HEAD_NORM.to_bits() {
                continue;
            }
            // The head's dequantization (`turboquant_dequantize_head`) without
            // its allocations: centroids, rotated back, scaled by the norm.
            let bits = self.bits() as usize;
            let mask = (1u16 << bits) - 1;
            if norm == 0.0 {
                scratch.fill(0.0);
            } else {
                for (position, value) in scratch.iter_mut().enumerate() {
                    let bit = position * bits;
                    let low = u16::from(indices[bit / 8]);
                    let high = indices.get(bit / 8 + 1).copied().map_or(0, u16::from);
                    let index = ((low | (high << 8)) >> (bit % 8)) & mask;
                    *value = codebook.centroids[index as usize];
                }
                turboquant_rotate_back(&mut scratch, &signs);
                scratch.iter_mut().for_each(|value| *value *= norm);
            }
            let column = (first_head + at) * dimension % width;
            for ((value, stored), offset) in values
                .iter_mut()
                .zip(scratch.iter())
                .zip(&self.offsets[column..])
            {
                *value = stored + offset;
            }
        }
        Some(())
    }

    /// The first `rows` rows (at most `capacity`) as f32 values.
    pub(crate) fn decode_rows(&self, rows: u64) -> Option<Vec<f32>> {
        let rows = rows.min(self.capacity) as usize;
        let mut data = vec![0.0_f32; rows * self.width()];
        self.decode_rows_into(0, &mut data)?;
        Some(data)
    }

    /// The whole store as f32 values.
    pub(crate) fn read_back(&self) -> Option<HostTensor> {
        let data = self.decode_rows(self.capacity)?;
        HostTensor::new([self.capacity, self.width() as u64], data).ok()
    }

    /// Persists `rows` written at `row_offset`. Every check runs before any
    /// byte is mutated: a write that fails leaves the store as it was.
    pub(crate) fn write_rows(
        &mut self,
        rows: &HostTensor,
        row_offset: u64,
    ) -> Result<(), ReferenceCpuError> {
        let unsupported = |reason: String| {
            ReferenceCpuError::new(ReferenceCpuErrorCode::ShapeUnsupported, reason)
        };
        let (width, dimension) = (self.width(), self.head_dimension as usize);
        let (count, row_width) = rows.rows_cols()?;
        if row_width != width as u64 {
            return Err(unsupported(format!(
                "kv-write rows have width {row_width}, the store {width}"
            )));
        }
        if row_offset
            .checked_add(count)
            .is_none_or(|end| end > self.capacity)
        {
            return Err(unsupported(format!(
                "kv-write of {count} rows at {row_offset} exceeds the store's {} rows",
                self.capacity
            )));
        }
        if count == 0 {
            return Ok(());
        }
        if row_offset == 0 {
            self.forget();
            self.offsets = turboquant_store_offsets(&rows.data, width);
        }
        let (signs, codebook) = (
            turboquant_signs(self.head_dimension),
            turboquant_codebook(self.head_dimension, self.bits()),
        );
        let (bits, record_bytes) = (self.bits(), self.record_bytes());
        let first = row_offset as usize * width;
        let records = self.codes.chunks_exact_mut(record_bytes);
        for ((head, record), values) in records
            .enumerate()
            .skip(first / dimension)
            .zip(rows.data.chunks_exact(dimension))
        {
            let column = head * dimension % width;
            let centered: Vec<f32> = values
                .iter()
                .zip(&self.offsets[column..])
                .map(|(value, offset)| value - offset)
                .collect();
            let quantized = turboquant_quantize_head(&centered, &signs, &codebook);
            let (indices, norm) = record.split_at_mut(record_bytes - 4);
            indices.copy_from_slice(&turboquant_pack(&quantized.indices, bits));
            norm.copy_from_slice(&quantized.norm.to_le_bytes());
        }
        if let Some(exact) = self.exact.get_mut(first..) {
            let kept = exact.len().min(rows.data.len());
            exact[..kept].copy_from_slice(&rows.data[..kept]);
        }
        Ok(())
    }
}
