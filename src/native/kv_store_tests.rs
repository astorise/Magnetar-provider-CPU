//! A TurboQuant KV store is held as codes plus per-column offsets and exact
//! rows, on both executors (`CPU Providers Report TurboQuant KV Stores At The
//! Size They Hold`). The sizes are counted from the buffers the executors hold
//! (`actual_allocation_bytes`), never from the layout formula, and values are
//! compared with the f32 mirror the stores used to be (`TurboQuantStoreState`).

use super::*;
use magnetar_core::operator::OperatorAttributeValue as Value;
use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};

const CAPACITY: u64 = 16;
const WIDTH: u64 = 128;
const HEAD: u64 = 64;
const F32: u64 = std::mem::size_of::<f32>() as u64;

const TURBOQUANT: [KvStorePrecision; 2] = [KvStorePrecision::Tq4, KvStorePrecision::Tq3];

fn rows(count: u64, seed: u32) -> HostTensor {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let data: Vec<f32> = (0..count * WIDTH)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 2001) as f32 / 1000.0 - 0.8
        })
        .collect();
    HostTensor::new([count, WIDTH], data).unwrap()
}

fn resource(id: &TensorResourceId, shape: &[u64]) -> KernelResource {
    KernelResource::new(
        TensorResourceDescriptor::new(
            id.clone(),
            TensorDescriptor::materialized(
                ShapeDescriptor::new(shape.to_vec()),
                DTypeDescriptor::portable(ComputeDType::Float32),
            ),
            ResourceAffinity::new(FallbackClass::Transparent),
        ),
        KernelMemoryClass::Host,
    )
}

fn invocation(kernel: &str) -> KernelInvocation {
    let advertisement = native_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == kernel)
        .unwrap();
    KernelInvocation::new(
        KernelInvocationId::new("test"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
}

/// `kv-write` of `rows` into `store` at `row_offset`, as the Runtime does it.
fn kv_write(executor: &ReferenceCpuExecutor, store: &TensorResourceId, rows: &HostTensor, at: u64) {
    let source = TensorResourceId::new("rows");
    executor.write_tensor(source.clone(), rows.clone());
    let invocation = invocation("kv-write")
        .with_input(resource(store, &[CAPACITY, WIDTH]))
        .with_input(resource(&source, &rows.shape))
        .with_output(resource(store, &[CAPACITY, WIDTH]))
        .with_attributes(BTreeMap::from([(
            "row_offset".to_string(),
            Value::Integer(at as i64),
        )]));
    let result = executor.run_invocation(&invocation).unwrap();
    assert_eq!(result.status, KernelResultStatus::Succeeded);
}

/// The f32 mirror a store used to be: zeros, rows written as their round trip.
struct Mirror {
    state: TurboQuantStoreState,
    values: HostTensor,
}

impl Mirror {
    fn new(precision: KvStorePrecision, exact_rows: u64) -> Self {
        Self {
            state: TurboQuantStoreState::new(precision, HEAD, WIDTH).with_exact_rows(exact_rows),
            values: HostTensor::new([CAPACITY, WIDTH], vec![0.0; (CAPACITY * WIDTH) as usize])
                .unwrap(),
        }
    }

    fn write(&mut self, rows: &HostTensor, at: u64) {
        let stored = self.state.write(&rows.data, at).unwrap();
        let stored = HostTensor::new(rows.shape.clone(), stored).unwrap();
        kv_write_in_place(&mut self.values, &stored, at).unwrap();
    }
}

fn both_executors() -> (ReferenceCpuExecutor, NativeCpuExecutor) {
    (
        ReferenceCpuExecutor::new(),
        NativeCpuExecutor::with_settings(true, true, 2),
    )
}

/// What a store of `precision` holds: its codes, one offset per column, and
/// its exact rows as f32.
fn compact_bytes(precision: KvStorePrecision, exact_rows: u64) -> u64 {
    let bits = u64::from(precision.bits().unwrap());
    let record = HEAD * bits / 8 + 4;
    CAPACITY * (WIDTH / HEAD) * record + WIDTH * F32 + exact_rows * WIDTH * F32
}

/// The size a store is reported at is the number of bytes the executor holds
/// for it: codes, offsets and exact rows for TurboQuant, the f32 values for
/// f32, on both executors, whatever the exact rows.
#[test]
fn the_reported_kv_store_size_is_the_bytes_held() {
    let (reference, native) = both_executors();
    let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
        [(&reference, &reference), (&native, native.reference())];
    for (api, held_by) in executors {
        for precision in [
            KvStorePrecision::F32,
            KvStorePrecision::Tq4,
            KvStorePrecision::Tq3,
        ] {
            for exact_rows in [0, 3] {
                let id = TensorResourceId::new("store");
                assert!(
                    api.write_zeroed_kv_store_with_exact_head(
                        &id,
                        &[CAPACITY, WIDTH],
                        precision,
                        HEAD,
                        exact_rows
                    )
                    .unwrap()
                );
                let reported = api
                    .kv_store_stored_bytes(precision, CAPACITY, WIDTH, HEAD, exact_rows)
                    .unwrap();
                let held = held_by.actual_allocation_bytes(&id).unwrap();
                assert_eq!(reported, held, "{precision:?}, {exact_rows} exact rows");
                let expected = if precision == KvStorePrecision::F32 {
                    CAPACITY * WIDTH * F32
                } else {
                    compact_bytes(precision, exact_rows)
                };
                assert_eq!(held, expected, "{precision:?}, {exact_rows} exact rows");
            }
        }
    }
}

/// At the size the history is admitted at, a `tq4` or `tq3` store takes a
/// fraction of its f32 values (head 64: 36 or 28 bytes a head row against 256).
#[test]
fn a_compact_kv_store_is_far_below_its_f32_size() {
    let (reference, native) = both_executors();
    let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
        [(&reference, &reference), (&native, native.reference())];
    let capacity = 1024;
    for (api, held_by) in executors {
        for precision in TURBOQUANT {
            let id = TensorResourceId::new("store");
            assert!(
                api.write_zeroed_kv_store(&id, &[capacity, WIDTH], precision, HEAD)
                    .unwrap()
            );
            let held = held_by.actual_allocation_bytes(&id).unwrap();
            let f32_bytes = capacity * WIDTH * F32;
            assert!(held * 6 < f32_bytes, "{precision:?}: {held} of {f32_bytes}");
            let per_head_row = precision.head_row_bytes(HEAD);
            assert_eq!(
                per_head_row,
                if precision == KvStorePrecision::Tq4 {
                    36
                } else {
                    28
                }
            );
            assert_eq!(
                api.kv_store_stored_bytes(precision, capacity, WIDTH, HEAD, 0),
                Some(held)
            );
        }
    }
}

/// Rows written through `kv-write` read back as the f32 mirror holds them, on
/// both executors, with and without exact rows, across a prefill and decode
/// writes.
#[test]
fn a_compact_kv_store_reads_back_like_the_f32_mirror() {
    let (reference, native) = both_executors();
    for held_by in [&reference, native.reference()] {
        for precision in TURBOQUANT {
            for exact_rows in [0, 3] {
                let id = TensorResourceId::new("store");
                assert!(held_by.write_zeroed_kv_store_with_exact_head(
                    &id,
                    &[CAPACITY, WIDTH],
                    precision,
                    HEAD,
                    exact_rows
                ));
                let mut mirror = Mirror::new(precision, exact_rows);
                assert_eq!(
                    held_by.read_tensor(&id).unwrap(),
                    mirror.values,
                    "{precision:?}: a store nothing was written to reads as zeros"
                );
                for (count, at, seed) in [(5, 0, 11), (1, 5, 12), (1, 6, 13)] {
                    let rows = rows(count, seed);
                    kv_write(held_by, &id, &rows, at);
                    mirror.write(&rows, at);
                    assert_eq!(
                        held_by.read_tensor(&id).unwrap(),
                        mirror.values,
                        "{precision:?}, {exact_rows} exact rows, {count} rows at {at}"
                    );
                }
                assert_eq!(held_by.kv_store_precision(&id), Some((precision, HEAD)));
                // The shape is the store's, not the codes'.
                assert_eq!(held_by.resident_shape(&id), Some(vec![CAPACITY, WIDTH]));
            }
        }
    }
}

/// A write at row 0 starts a new history: the rows past the written range are
/// forgotten and read back as zeros, as the Reference CPU forgets them
/// (`turboquant_store.rs`, `write_rows`), on both executors, with and without
/// exact rows.
#[test]
fn a_second_write_at_row_zero_forgets_the_rows_past_it() {
    let (reference, native) = both_executors();
    let width = WIDTH as usize;
    for held_by in [&reference, native.reference()] {
        for precision in TURBOQUANT {
            for exact_rows in [0, 3] {
                let id = TensorResourceId::new("store");
                assert!(held_by.write_zeroed_kv_store_with_exact_head(
                    &id,
                    &[CAPACITY, WIDTH],
                    precision,
                    HEAD,
                    exact_rows
                ));
                kv_write(held_by, &id, &rows(4, 31), 0);
                let first_history = held_by.read_tensor(&id).unwrap();
                assert!(
                    first_history.data[width..4 * width]
                        .iter()
                        .any(|value| *value != 0.0),
                    "{precision:?}: rows 1..3 of the first history hold values"
                );
                kv_write(held_by, &id, &rows(1, 32), 0);
                let read = held_by.read_tensor(&id).unwrap();
                assert!(
                    read.data[width..4 * width]
                        .iter()
                        .all(|value| *value == 0.0),
                    "{precision:?}, {exact_rows} exact rows: rows 1..3 of the new history \
                     are zeros, not the first history's"
                );
            }
        }
    }
}

/// Attention over compact stores gives what attention over the f32 mirrors
/// gives, on both executors (the optimized one reads only the `key_count` live
/// rows), a prefill and a decode step.
#[test]
fn attention_over_compact_kv_stores_matches_the_f32_mirror() {
    let (heads, kv_heads) = (4_u64, 2_u64);
    let (reference, native) = both_executors();
    for held_by in [&reference, native.reference()] {
        for precision in TURBOQUANT {
            for exact_rows in [0, 3] {
                let [k, v, q] = ["k", "v", "q"].map(TensorResourceId::new);
                let mut mirrors = Vec::new();
                for (id, seed) in [(&k, 21), (&v, 22)] {
                    assert!(held_by.write_zeroed_kv_store_with_exact_head(
                        id,
                        &[CAPACITY, WIDTH],
                        precision,
                        HEAD,
                        exact_rows
                    ));
                    let mut mirror = Mirror::new(precision, exact_rows);
                    for (count, at, seed) in [(5, 0, seed), (1, 5, seed + 10), (1, 6, seed + 20)] {
                        let rows = rows(count, seed);
                        kv_write(held_by, id, &rows, at);
                        mirror.write(&rows, at);
                    }
                    mirrors.push(mirror);
                }
                for (queries, key_count, window) in [
                    (1_u64, 6_u64, None),
                    (6, 6, None),
                    (1, 7, Some(3_u64)),
                    (3, 7, Some(4)),
                    (2, 7, None),
                ] {
                    let query = HostTensor::new(
                        [queries, heads * HEAD],
                        (0..queries * heads * HEAD)
                            .map(|index| ((index * 7919) % 2003) as f32 / 1000.0 - 1.0)
                            .collect::<Vec<f32>>(),
                    )
                    .unwrap();
                    held_by.write_tensor(q.clone(), query.clone());
                    let mut attributes = BTreeMap::from([
                        ("head_count".to_string(), Value::Integer(heads as i64)),
                        ("head_dimension".to_string(), Value::Integer(HEAD as i64)),
                        ("kv_head_count".to_string(), Value::Integer(kv_heads as i64)),
                        ("key_count".to_string(), Value::Integer(key_count as i64)),
                        ("causal".to_string(), Value::Boolean(true)),
                    ]);
                    if let Some(window) = window {
                        attributes.insert("window_size".into(), Value::Integer(window as i64));
                    }
                    let out = TensorResourceId::new("out");
                    let attention_invocation = invocation("attention")
                        .with_input(resource(&q, &query.shape))
                        .with_input(resource(&k, &[CAPACITY, WIDTH]))
                        .with_input(resource(&v, &[CAPACITY, WIDTH]))
                        .with_output(resource(&out, &[queries, heads * HEAD]))
                        .with_attributes(attributes);
                    let result = held_by.run_invocation(&attention_invocation).unwrap();
                    assert_eq!(result.status, KernelResultStatus::Succeeded);
                    let actual = held_by.read_tensor(&out).unwrap();
                    let expected = attention(
                        &query,
                        &leading_rows(&mirrors[0].values, key_count).unwrap(),
                        &leading_rows(&mirrors[1].values, key_count).unwrap(),
                        heads,
                        HEAD,
                        Some(kv_heads),
                        window,
                        true,
                    )
                    .unwrap();
                    assert_eq!(actual.shape, expected.shape);
                    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
                        assert!(
                            (a - e).abs() <= 2e-5,
                            "{precision:?}, {exact_rows} exact rows, {queries} queries, window {window:?}: \
                             index {index}: {a} vs {e}"
                        );
                    }
                }
            }
        }
    }
}

/// A copy keeps the codes it was made from, at the bytes it holds, and writing
/// to the copy leaves the original as it was; releasing and replacing leave
/// nothing of the store under its id.
#[test]
fn a_compact_kv_store_is_copied_released_and_replaced_as_held() {
    let owner = || MemoryAllocationOwner::Session("test-session".into());
    let [store, copy] = ["store", "copy"].map(TensorResourceId::new);
    for precision in TURBOQUANT {
        let (reference, native) = both_executors();
        let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
            [(&reference, &reference), (&native, native.reference())];
        for (api, held_by) in executors {
            assert!(
                api.write_zeroed_kv_store_with_exact_head(
                    &store,
                    &[CAPACITY, WIDTH],
                    precision,
                    HEAD,
                    2
                )
                .unwrap()
            );
            let mut mirror = Mirror::new(precision, 2);
            let first = rows(4, 31);
            kv_write(held_by, &store, &first, 0);
            mirror.write(&first, 0);
            let mut memory = MemoryManager::default();
            let allocation = api
                .copy_tensor_admitted(
                    &mut memory,
                    &store,
                    copy.clone(),
                    MemoryAllocationClass::Tensor,
                    owner(),
                )
                .unwrap();
            let admitted = memory
                .allocations()
                .find(|admitted| admitted.id == allocation)
                .unwrap()
                .request
                .size_bytes;
            assert_eq!(admitted, compact_bytes(precision, 2), "{precision:?}");
            assert_eq!(Some(admitted), held_by.actual_allocation_bytes(&copy));
            assert_eq!(held_by.kv_store_precision(&copy), Some((precision, HEAD)));
            assert_eq!(held_by.read_tensor(&copy).unwrap(), mirror.values);
            // Writing to the copy leaves the store as it was.
            kv_write(held_by, &copy, &rows(1, 32), 4);
            assert_eq!(held_by.read_tensor(&store).unwrap(), mirror.values);
            assert_ne!(held_by.read_tensor(&copy).unwrap(), mirror.values);

            assert!(api.release_admitted_tensor(&mut memory, &copy).unwrap());
            assert_eq!(held_by.kv_store_precision(&copy), None);
            assert_eq!(held_by.actual_allocation_bytes(&copy), None);
            assert_eq!(held_by.read_tensor(&copy), None);

            // An f32 tensor written over the store replaces it whole.
            let replacement = rows(CAPACITY, 33);
            api.write_tensor_admitted(
                &mut memory,
                store.clone(),
                replacement.clone(),
                MemoryAllocationClass::Tensor,
                owner(),
            )
            .unwrap();
            assert_eq!(held_by.kv_store_precision(&store), None);
            assert_eq!(held_by.read_tensor(&store).unwrap(), replacement);
            assert_eq!(
                held_by.actual_allocation_bytes(&store),
                Some(CAPACITY * WIDTH * F32)
            );
            // And a store created over an f32 tensor replaces that.
            assert!(
                api.write_zeroed_kv_store(&store, &[CAPACITY, WIDTH], precision, HEAD)
                    .unwrap()
            );
            assert_eq!(
                held_by.actual_allocation_bytes(&store),
                Some(compact_bytes(precision, 0))
            );
            assert!(held_by.release_tensor(&store));
            assert_eq!(held_by.actual_allocation_bytes(&store), None);
        }
    }
}

/// A `kv-write` whose output is another resource writes into a copy of a
/// compact store; the input keeps its values.
#[test]
fn a_kv_write_to_another_resource_leaves_the_compact_input_alone() {
    let (reference, native) = both_executors();
    for held_by in [&reference, native.reference()] {
        let [store, output] = ["store", "output"].map(TensorResourceId::new);
        assert!(held_by.write_zeroed_kv_store(
            &store,
            &[CAPACITY, WIDTH],
            KvStorePrecision::Tq4,
            HEAD
        ));
        let first = rows(3, 41);
        kv_write(held_by, &store, &first, 0);
        let before = held_by.read_tensor(&store).unwrap();
        let second = rows(1, 42);
        held_by.write_tensor(TensorResourceId::new("rows"), second.clone());
        let invocation = invocation("kv-write")
            .with_input(resource(&store, &[CAPACITY, WIDTH]))
            .with_input(resource(&TensorResourceId::new("rows"), &second.shape))
            .with_output(resource(&output, &[CAPACITY, WIDTH]))
            .with_attributes(BTreeMap::from([(
                "row_offset".to_string(),
                Value::Integer(3),
            )]));
        held_by.run_invocation(&invocation).unwrap();
        assert_eq!(held_by.read_tensor(&store).unwrap(), before);
        let mut mirror = Mirror::new(KvStorePrecision::Tq4, 0);
        mirror.write(&first, 0);
        mirror.write(&second, 3);
        assert_eq!(held_by.read_tensor(&output).unwrap(), mirror.values);
        assert_eq!(
            held_by.actual_allocation_bytes(&output),
            held_by.actual_allocation_bytes(&store)
        );
    }
}

/// A compact TurboQuant store read as an embedding table gives the rows the
/// Reference CPU gives, which reads the store back whole (`read_tensor`).
#[test]
fn a_compact_store_is_gathered_as_an_embedding_table_like_the_reference() {
    let native = NativeCpuExecutor::with_settings(true, true, 1);
    let executor = native.reference();
    for precision in TURBOQUANT {
        let (table, ids_id) = (TensorResourceId::new("table"), TensorResourceId::new("ids"));
        assert!(executor.write_zeroed_kv_store(&table, &[CAPACITY, WIDTH], precision, HEAD));
        kv_write(executor, &table, &rows(5, 41), 0);
        let ids = HostTensor::new([3], vec![4.0, 0.0, 2.0]).unwrap();
        executor.write_tensor(ids_id.clone(), ids.clone());
        let expected = embedding_lookup(&executor.read_tensor(&table).unwrap(), &ids).unwrap();
        let invocation = invocation("embedding")
            .with_input(resource(&table, &[CAPACITY, WIDTH]))
            .with_input(resource(&ids_id, &[3]));
        let actual = NativeState::f32_embedding(executor, &invocation, &table).unwrap();
        assert_eq!(actual, expected, "{precision:?}");
    }
}

/// A `bf16`, `q8_0`, `q4_0` or `q2_0` store is outside the compact size
/// parity: it is held as f32 values and one offset per column, and reported
/// at those bytes on both executors.
#[test]
fn a_block_codec_store_is_reported_at_its_f32_values_and_offsets() {
    let (reference, native) = both_executors();
    let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
        [(&reference, &reference), (&native, native.reference())];
    let expected = (CAPACITY + 1) * WIDTH * F32;
    for (api, held_by) in executors {
        for precision in [
            KvStorePrecision::Bf16,
            KvStorePrecision::Q8_0,
            KvStorePrecision::Q4_0,
            KvStorePrecision::Q2_0,
        ] {
            let id = TensorResourceId::new("store");
            assert!(
                api.write_zeroed_kv_store(&id, &[CAPACITY, WIDTH], precision, HEAD)
                    .unwrap()
            );
            assert_eq!(
                api.kv_store_stored_bytes(precision, CAPACITY, WIDTH, HEAD, 0),
                Some(expected),
                "{precision:?}"
            );
            assert_eq!(
                held_by.actual_allocation_bytes(&id),
                Some(expected),
                "{precision:?}"
            );
        }
    }
}

/// A kernel output written over a block-codec store replaces its values as
/// f32: the store is no longer rounded, so a `kv-write` into it keeps its rows
/// exact.
#[test]
fn a_kernel_output_over_a_block_codec_store_drops_its_rounding() {
    let executor = ReferenceCpuExecutor::new();
    let (store, source) = (
        TensorResourceId::new("store"),
        TensorResourceId::new("source"),
    );
    assert!(executor.write_zeroed_kv_store(
        &store,
        &[CAPACITY, WIDTH],
        KvStorePrecision::Bf16,
        HEAD
    ));
    executor.write_tensor(source.clone(), rows(CAPACITY, 51));
    let invocation = invocation("gelu-exact")
        .with_input(resource(&source, &[CAPACITY, WIDTH]))
        .with_output(resource(&store, &[CAPACITY, WIDTH]));
    let result = executor.run_invocation(&invocation).unwrap();
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(
        executor.kv_store_precision(&store),
        None,
        "the kernel output is f32, not a bf16 store"
    );
    let fresh = rows(1, 52);
    kv_write(&executor, &store, &fresh, 0);
    let read = executor.read_tensor(&store).unwrap();
    assert_eq!(
        read.data[..WIDTH as usize],
        fresh.data[..],
        "a row written to an f32 store is not rounded to bf16"
    );
}
