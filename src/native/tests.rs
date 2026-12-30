//! Tests of the optimized CPU Provider against the Reference CPU kernels.

use super::*;
use magnetar_graph::memory::MemoryManagerConfig;
use magnetar_provider_api::Q4_ZP_MAX_ZERO_POINT;
use magnetar_provider_api::f16_to_f32;
use magnetar_provider_api::packed_weight::PackedWeightFormat;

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

#[test]
fn native_provider_advertises_and_executes_scalar_remainder() {
    use magnetar_core::operator::OperatorAttributeValue;
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let advertisements = native_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "remainder-scalar")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let executor = NativeCpuExecutor::with_settings(false, false, 1);
    let resource = |id: &str| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                TensorResourceId::new(id),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(vec![2, 2]),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        )
    };
    executor
        .write_tensor(
            TensorResourceId::new("input"),
            HostTensor::new([2, 2], vec![-7.0, -1.0, 1.0, 7.0]).unwrap(),
        )
        .unwrap();
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("remainder"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("input"))
    .with_output(resource("output"))
    .with_attributes(BTreeMap::from([(
        "divisor".into(),
        OperatorAttributeValue::Float(3.0),
    )]));
    let mut memory = MemoryManager::default();
    let invocation =
        invocation.with_workspace(executor.allocate_workspace(&mut memory, 4096).unwrap());
    let handle = executor
        .submit_kernel(advertisement, operator, &invocation, &mut memory)
        .unwrap();
    assert_eq!(
        executor.complete_kernel(&handle).unwrap().status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("output"))
            .unwrap()
            .data,
        [2.0, 2.0, 1.0, 1.0]
    );
}

/// Byte offsets of each block's `f16` scale fields.
fn half_offsets(format: PackedWeightFormat) -> &'static [usize] {
    match format {
        PackedWeightFormat::Q4K | PackedWeightFormat::Q5K => &[0, 2],
        PackedWeightFormat::Q6K => &[208],
        PackedWeightFormat::Q2K => &[80, 82],
        PackedWeightFormat::Q3K => &[108],
        PackedWeightFormat::Iq1M => &[48],
        _ => &[0],
    }
}

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// A random packed matrix: random bytes, small positive f16 scales.
fn packed(
    format: PackedWeightFormat,
    rows: u64,
    cols: u64,
    transposed: bool,
    seed: u32,
) -> PackedWeight {
    let mut rng = Rng(seed.wrapping_mul(2_654_435_761).wrapping_add(1));
    let block_bytes = format.block_bytes() as usize;
    let blocks = (rows * cols / format.block_elements()) as usize;
    let mut bytes = Vec::with_capacity(blocks * block_bytes);
    for index in 0..blocks {
        let mut block: Vec<u8> = (0..block_bytes).map(|_| (rng.next() % 256) as u8).collect();
        for &at in half_offsets(format) {
            let exponent = 3 + (rng.next() % 5) as u16;
            let bits = (exponent << 10) | (rng.next() % 1024) as u16;
            if format == PackedWeightFormat::Iq1M {
                // `IQ1_M`'s `f16` scale is the top nibbles of the four
                // `u16` words at its end (`at` is the first word).
                for word in 0..4 {
                    let at = at + 2 * word;
                    let word_bits = u16::from_le_bytes([block[at], block[at + 1]]);
                    let nibble = (bits >> (4 * word)) & 0xF;
                    block[at..at + 2]
                        .copy_from_slice(&((word_bits & 0x0FFF) | (nibble << 12)).to_le_bytes());
                }
            } else {
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        if format == PackedWeightFormat::Q4Zp {
            // Both extreme zero points, then any.
            block[2] = match index {
                0 => 0,
                1 => Q4_ZP_MAX_ZERO_POINT,
                _ => (rng.next() % u32::from(Q4_ZP_MAX_ZERO_POINT + 1)) as u8,
            };
            block[3] = 0;
        }
        bytes.extend(block);
    }
    PackedWeight::new(format, rows, cols, transposed, bytes).unwrap()
}

fn activations(rows: u64, cols: u64, seed: u32) -> HostTensor {
    let mut rng = Rng(seed.wrapping_add(7));
    let data: Vec<f32> = (0..rows * cols)
        .map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    HostTensor::new([rows, cols], data).unwrap()
}

/// Set to `1` to make a test that needs a SIMD level it cannot get fail, even
/// on a developer machine, instead of skipping it. Read by the helpers below.
pub const REQUIRE_SIMD_ENV: &str = "MAGNETAR_REQUIRE_SIMD";

/// Whether a runner that lacks the SIMD level a test needs may skip it. It may
/// not when `required` (`MAGNETAR_REQUIRE_SIMD=1`), and under CI it may not
/// (the kernels would go unseen on a runner that cannot run them), unless the
/// level was pinned lower on purpose with [`SIMD_ENV`]: the `simd (scalar)` job
/// runs the suite on the scalar fallback and relies on the AVX2 job, which
/// fails when the runner has no AVX2, for the kernels.
fn may_skip_missing_simd_level(pinned: bool, ci: bool, required: bool) -> bool {
    !required && (pinned || !ci)
}

/// Prints the SIMD level this process runs once, so every test log names the
/// kernels it ran (`cargo test -- --nocapture` shows it).
fn announce_simd_level() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("detected SIMD level: {:?}", simd_level()));
}

/// Whether a test that needs `level` must return without running; it panics,
/// naming the level, where the runner lacks it and the run may not skip it.
fn lacks_simd_level(level: SimdLevel) -> bool {
    announce_simd_level();
    if simd_level() >= level {
        return false;
    }
    assert!(
        may_skip_missing_simd_level(
            std::env::var_os(SIMD_ENV).is_some(),
            std::env::var_os("CI").is_some(),
            std::env::var(REQUIRE_SIMD_ENV).as_deref() == Ok("1")
        ),
        "{level:?} kernels untested (CI or {REQUIRE_SIMD_ENV}=1): SIMD level {:?}",
        simd_level()
    );
    eprintln!("SKIP {level:?}: requires the {level:?} SIMD level");
    true
}

/// A runner that lacks a level fails the tests that need it under CI or when
/// `MAGNETAR_REQUIRE_SIMD=1`; a level pinned lower on purpose (the scalar job)
/// and a developer machine skip them.
#[test]
fn a_missing_simd_level_fails_when_required_or_under_ci() {
    assert!(!may_skip_missing_simd_level(false, true, false));
    assert!(may_skip_missing_simd_level(true, true, false));
    assert!(may_skip_missing_simd_level(false, false, false));
    assert!(may_skip_missing_simd_level(true, false, false));
    assert!(!may_skip_missing_simd_level(false, false, true));
    assert!(!may_skip_missing_simd_level(true, false, true));
    assert!(!may_skip_missing_simd_level(false, true, true));
}

/// Prints the SIMD level this runner detects: `cargo test -- --nocapture`
/// shows which kernels the tests below ran.
#[test]
fn print_the_detected_simd_level() {
    announce_simd_level();
    println!("detected SIMD level: {:?}", simd_level());
}

/// The activations as int8 activations see them.
fn int8_rounded(a: &HostTensor) -> HostTensor {
    let quantized = quant::quantize_rows(&a.data);
    let data: Vec<f32> = quantized
        .values
        .as_chunks::<{ quant::RUN }>()
        .0
        .iter()
        .zip(&quantized.scales)
        .flat_map(|(block, &d)| block.iter().map(move |&q| f32::from(q) * d))
        .collect();
    HostTensor::new(a.shape.clone(), data).unwrap()
}

pub(super) fn assert_close(actual: &HostTensor, expected: &HostTensor, what: &str) {
    assert_eq!(actual.shape, expected.shape, "{what}");
    let scale = expected
        .data
        .iter()
        .fold(1.0_f32, |max, e| max.max(e.abs()));
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 2e-5 * scale,
            "{what}: index {index}: {a} vs {e} (scale {scale})"
        );
    }
}

fn state(int8: bool, threads: usize) -> NativeState {
    announce_simd_level();
    NativeState {
        packed: Mutex::new(BTreeMap::new()),
        experts: Mutex::new(BTreeMap::new()),
        compact: Mutex::new(BTreeMap::new()),
        padding_rows: std::sync::atomic::AtomicUsize::new(0),
        pool: pool::Pool::new(threads),
        decode_pool: None,
        int8_activations: int8,
        materialized: Mutex::new((0, 0.0)),
        expert_times: Mutex::new(ExpertTimes::default()),
    }
}

#[test]
fn activation_rounding_and_half_block_sums() {
    let mut input = [0.0; 64];
    input[..5].copy_from_slice(&[127.0, 0.5, 1.5, 2.5, -1.5]);
    input[16] = -3.5;
    let q = quant::quantize_rows(&input);
    assert_eq!(&q.values[..5], &[127, 0, 2, 2, -2]);
    assert_eq!(q.scales, [1.0, 0.0]);
    assert_eq!(q.sums, [[129, -4], [0, 0]]);
    assert!(q.values[32..].iter().all(|&x| x == 0));
}

#[test]
fn native_controls_in_fresh_processes() {
    // SIMD is cached at first use. Isolate environment changes from peers.
    const CHILD: &str = "MAGNETAR_TEST_NATIVE_CONTROLS";
    if let Ok(mode) = std::env::var(CHILD) {
        let executor = NativeCpuExecutor::new();
        assert_eq!(executor.threads(), 1);
        assert!(executor.state.decode_pool.is_none());
        assert_eq!(executor.packed_weights, mode != "scalar");
        assert_eq!(executor.state.int8_activations, mode != "scalar");
        if mode == "scalar" {
            assert_eq!(simd_level(), SimdLevel::Scalar);
        } else if simd_level() != SimdLevel::Avx2 {
            // GitHub Actions sets `CI` in every step, and the reusable CI
            // workflow runs `cargo test` there: a runner without AVX2 must fail,
            // not skip the paired kernels unseen.
            assert!(
                may_skip_missing_simd_level(
                    false,
                    std::env::var_os("CI").is_some(),
                    std::env::var(REQUIRE_SIMD_ENV).as_deref() == Ok("1")
                ),
                "AVX2 kernels untested (CI or {REQUIRE_SIMD_ENV}=1): SIMD level {:?}",
                simd_level()
            );
            eprintln!("SKIP AVX2: requires x86_64 AVX2, FMA and F16C");
            return;
        }
        let a = activations(3, 256, 21);
        let rounded = int8_rounded(&a);
        let state = state(true, 1);
        for format in FORMATS {
            let w = packed(format, 7, 256, true, 12);
            let actual = state.packed_matmul(&a, &w).unwrap();
            let expected = matmul(&rounded, &w.dequantize(), false, false).unwrap();
            assert_close(&actual, &expected, &format!("{format:?} {mode}"));
        }
        return;
    }
    for (mode, enabled) in [("scalar", "0"), ("avx2", "1")] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native::tests::native_controls_in_fresh_processes",
                "--nocapture",
            ])
            .env(CHILD, mode)
            .env(SIMD_ENV, mode)
            .env(PACKED_WEIGHTS_ENV, enabled)
            .env(INT8_ACTIVATIONS_ENV, enabled)
            .env(THREADS_ENV, "1")
            .env(DECODE_THREADS_ENV, "8")
            .status()
            .unwrap();
        assert!(status.success(), "native controls failed for {mode}");
    }
}

/// `Q4Zp` blocks with negative scales (the sign bit of each `f16` scale
/// set, which `packed()` never draws): the packed matmuls match the
/// Reference CPU over the dequantized values, on both activation paths.
#[test]
fn q4_zp_negative_scales_match_the_reference_cpu() {
    let (k, n) = (256_u64, 9_u64);
    let mut bytes = packed(PackedWeightFormat::Q4Zp, n, k, true, 61)
        .bytes()
        .to_vec();
    for block in bytes.as_chunks_mut::<20>().0 {
        // `f16` scale, little endian: its sign is the top bit of the second byte.
        block[1] |= 0x80;
    }
    let weight = PackedWeight::new(PackedWeightFormat::Q4Zp, n, k, true, bytes).unwrap();
    let dense = weight.dequantize();
    assert!(dense.data.iter().any(|&value| value < 0.0));
    for (int8, threads) in [(true, 1), (false, 2)] {
        let state = state(int8, threads);
        for m in [1_u64, 3] {
            let a = activations(m, k, 62 + m as u32);
            let expected = if int8 {
                matmul(&int8_rounded(&a), &dense, false, false).unwrap()
            } else {
                matmul(&a, &dense, false, false).unwrap()
            };
            let actual = state.packed_matmul(&a, &weight).unwrap();
            assert_close(
                &actual,
                &expected,
                &format!("Q4Zp negative scales, int8 {int8}, m {m}"),
            );
        }
    }
}

/// `Q4Zp` blocks whose `f16` scale is NaN or infinite are refused by the
/// constructor every packed weight goes through, whatever the block's other
/// bytes hold: `packed()` only ever draws positive finite scales.
#[test]
fn q4_zp_non_finite_scales_are_refused() {
    let (k, n) = (256_u64, 9_u64);
    for (name, bits) in [
        ("NaN", 0x7E00_u16),
        ("+infinity", 0x7C00),
        ("-infinity", 0xFC00),
    ] {
        let mut bytes = packed(PackedWeightFormat::Q4Zp, n, k, true, 63)
            .bytes()
            .to_vec();
        for block in bytes.as_chunks_mut::<20>().0 {
            // The `f16` scale is the block's first two bytes, little endian.
            block[..2].copy_from_slice(&bits.to_le_bytes());
        }
        let error = PackedWeight::new(PackedWeightFormat::Q4Zp, n, k, true, bytes).expect_err(name);
        assert!(error.contains("NaN or infinite scale"), "{name}: {error}");
    }
}

/// Every format's runs decode to the Runtime's dequantization.
#[test]
fn runs_decode_like_the_runtime() {
    for format in FORMATS {
        let weight = packed(format, 3, 512, true, 11);
        let expected = weight.dequantize_stored();
        let reader = quant::RunReader::new(&weight);
        let mut row = vec![0.0_f32; 512];
        for r in 0..3 {
            quant::dequantize_row(&reader, r, 512, &mut row);
            for (c, (&a, &e)) in row.iter().zip(&expected[r * 512..]).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-6 * e.abs().max(1e-3),
                    "{format:?} row {r} col {c}: {a} vs {e}"
                );
            }
        }
    }
}

/// Packed matmuls match the Reference CPU on the int8-rounded activations,
/// and on the f32 activations without int8 activations, for every format,
/// one and several rows, one and several threads.
#[test]
fn packed_matmuls_match_the_reference_cpu() {
    let (k, n) = (512_u64, 37_u64);
    for format in FORMATS {
        let weight = packed(format, n, k, true, 21);
        let dense = weight.dequantize();
        for (int8, threads) in [(true, 1), (true, 4), (false, 3)] {
            let state = state(int8, threads);
            for m in [1_u64, 3, 9, 65] {
                let a = activations(m, k, m as u32);
                let seen = if int8 && m <= 64 {
                    int8_rounded(&a)
                } else {
                    a.clone()
                };
                let expected = matmul(&seen, &dense, false, false).unwrap();
                let actual = state.packed_matmul(&a, &weight).unwrap();
                assert_close(&actual, &expected, &format!("{format:?} int8 {int8} m {m}"));
            }
        }
    }
}

/// 32-value block formats whose row holds an odd number of runs take the
/// paired kernels' single-run tail.
#[test]
fn odd_run_counts_match_the_reference_cpu() {
    let (k, n) = (96_u64, 5_u64);
    for format in [
        PackedWeightFormat::Q8_0,
        PackedWeightFormat::Iq4Nl,
        PackedWeightFormat::Q4_0,
        PackedWeightFormat::Q4Zp,
    ] {
        let weight = packed(format, n, k, true, 23);
        let dense = weight.dequantize();
        let state = state(true, 1);
        let a = activations(2, k, 7);
        let expected = matmul(&int8_rounded(&a), &dense, false, false).unwrap();
        let actual = state.packed_matmul(&a, &weight).unwrap();
        assert_close(&actual, &expected, &format!("{format:?} odd runs"));
    }
}

/// `Q4Zp` at the largest products its codes allow: values of -15 or 15
/// against activations that all quantize to 127, through the paired kernel
/// (and its single-run tail) and the generic one.
#[test]
fn q4_zp_extreme_values_do_not_saturate() {
    let (k, n) = (96_usize, 3_usize);
    // (zero point, code byte) of the three stored rows: -15, 15, and both
    // in turn from one block to the next.
    let rows: [[(u8, u8); 3]; 3] = [
        [(Q4_ZP_MAX_ZERO_POINT, 0x00); 3],
        [(0, 0xFF); 3],
        [
            (Q4_ZP_MAX_ZERO_POINT, 0x00),
            (0, 0xFF),
            (Q4_ZP_MAX_ZERO_POINT, 0x00),
        ],
    ];
    let bytes: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|&(zero, code)| {
            // A scale of 1.
            let mut block = vec![0x00, 0x3C, zero, 0];
            block.extend([code; 16]);
            block
        })
        .collect();
    let weight =
        PackedWeight::new(PackedWeightFormat::Q4Zp, n as u64, k as u64, true, bytes).unwrap();
    let a = HostTensor::new([2, k as u64], [vec![1.0; k], vec![-1.0; k]].concat()).unwrap();
    let expected = matmul(&int8_rounded(&a), &weight.dequantize(), false, false).unwrap();
    assert_eq!(expected.data[..3], [-1440.0, 1440.0, -480.0]);
    let actual = state(true, 1).packed_matmul(&a, &weight).unwrap();
    assert_close(&actual, &expected, "extremes");
    #[cfg(target_arch = "x86_64")]
    if simd_level() >= SimdLevel::Avx2 {
        let quantized = quant::quantize_rows(&a.data);
        let reader = quant::RunReader::new(&weight);
        let activations = quant::Activations {
            rows: &a.data,
            quantized: Some(&quantized),
            m: 2,
            k,
        };
        let mut generic = vec![0.0_f32; 2 * n];
        quant::matmul_columns_generic(&reader, &activations, 0, n, &mut generic);
        let generic = HostTensor::new([2, n as u64], generic).unwrap();
        assert_close(&generic, &expected, "extremes, generic");
    }
}

/// A packed untransposed table serves embedding lookups, and its tied use
/// as an output head (`transpose_b`) reads it packed.
#[test]
fn packed_tables_serve_lookups_and_tied_heads() {
    let table = packed(PackedWeightFormat::Q8_0, 50, 64, false, 31);
    let dense = table.dequantize();
    let reader = quant::RunReader::new(&table);
    let mut row = vec![0.0_f32; 64];
    quant::dequantize_row(&reader, 7, 64, &mut row);
    let expected = embedding_lookup(&dense, &HostTensor::new([1], vec![7.0]).unwrap()).unwrap();
    assert_close(&HostTensor::new([1, 64], row).unwrap(), &expected, "row 7");
    let state = state(false, 2);
    let a = activations(2, 64, 3);
    let expected = matmul(&a, &dense, false, true).unwrap();
    let actual = state.packed_matmul(&a, &table).unwrap();
    assert_close(&actual, &expected, "tied head");
}

/// A weight whose stored rows are its input rows (an untransposed `[k,
/// n]` weight, or a tied table stored transposed) multiplies through the
/// axpy path, for every format.
#[test]
fn input_major_weights_multiply_packed() {
    for format in FORMATS {
        let weight = packed(format, 64, 256, false, 61);
        let dense = weight.dequantize();
        let state = state(false, 3);
        for m in [1_u64, 4] {
            let a = activations(m, 64, 62);
            let expected = matmul(&a, &dense, false, false).unwrap();
            let actual = state.packed_axpy(&a, &weight).unwrap();
            assert_close(&actual, &expected, &format!("{format:?} axpy m {m}"));
        }
    }
}

/// The AVX2 half-dot products equal the scalar ones, including -128.
#[test]
fn vector_dots_equal_scalar_dots() {
    let mut rng = Rng(5);
    for _ in 0..1000 {
        let mut q = [0_i8; quant::RUN];
        let mut a = [0_i8; quant::RUN];
        for i in 0..quant::RUN {
            q[i] = (rng.next() % 256) as u8 as i8;
            a[i] = (rng.next() % 256) as u8 as i8;
        }
        q[0] = -128;
        let scalar = quant::dot_halves_scalar(&q, &a);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected.
            assert_eq!(unsafe { quant::dot_halves_avx2(&q, &a) }, scalar);
        }
        let _ = scalar;
    }
}

/// The pool runs every task once and returns after the last.
#[test]
fn pool_runs_every_task_once() {
    let pool = pool::Pool::new(4);
    for tasks in [0, 1, 3, 100] {
        let counts: Vec<AtomicU64> = (0..tasks).map(|_| AtomicU64::new(0)).collect();
        pool.run(tasks, &|i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(
            counts
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1)
        );
    }
}

/// The executor stores packed weights (or declines them under the
/// control), reads them back dequantized and releases them.
#[test]
fn executor_stores_packed_weights() {
    let id = TensorResourceId::new("w");
    let weight = packed(PackedWeightFormat::Q4K, 4, 256, true, 41);
    let executor = NativeCpuExecutor::with_settings(true, true, 2);
    assert_eq!(
        executor
            .write_packed_weight_tensor(id.clone(), weight.clone())
            .unwrap(),
        PackedWeightWrite::Stored
    );
    assert!(executor.is_packed(&id));
    assert_eq!(executor.read_tensor(&id).unwrap(), weight.dequantize());
    assert_eq!(executor.resident_shape(&id).unwrap(), vec![256, 4]);
    assert!(executor.release_tensor(&id).unwrap());
    assert!(!executor.is_packed(&id));
    let declining = NativeCpuExecutor::with_settings(false, true, 1);
    assert_eq!(
        declining.write_packed_weight_tensor(id, weight).unwrap(),
        PackedWeightWrite::Declined
    );
}

/// A weight with values that are not exact in either compact format is held
/// as f32 (4 bytes a value) when written as a weight, not kept compact with
/// rounded values; reading it back does not change that.
#[test]
fn an_inexact_weight_is_held_as_f32() {
    let id = TensorResourceId::new("inexact");
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    // [320, 256]: above the compact minimum, and every value (k / 1000 - 1)
    // is inexact in bfloat16 and in F16.
    let weight = activations(320, 256, 93);
    executor.write_weight_tensor(id.clone(), weight).unwrap();
    assert_eq!(executor.stored_weight_bytes(&id), Some(320 * 256 * 4));
    executor.read_tensor(&id).unwrap();
    assert_eq!(executor.stored_weight_bytes(&id), Some(320 * 256 * 4));
}

/// Each storage form reports the bytes it holds, worked out here from the
/// shape and the block layout; reading a compact weight back expands it for
/// that use only, and a rewrite as f32 is reported at the next call.
#[test]
fn every_weight_form_reports_the_bytes_it_holds() {
    let id = TensorResourceId::new("w");
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let held = || executor.stored_weight_bytes(&id);
    assert_eq!(held(), None);

    // [4, 512]: 2,048 values, in blocks of 32, 64 or 256.
    for format in FORMATS {
        let blocks = 2048 / format.block_elements();
        let weight = packed(format, 4, 512, true, 47);
        executor
            .write_packed_weight_tensor(id.clone(), weight)
            .unwrap();
        assert_eq!(held(), Some(blocks * format.block_bytes()), "{format:?}");
    }
    assert!(executor.release_tensor(&id).unwrap());
    assert_eq!(held(), None);

    for encoding in ENCODINGS {
        // More rows than columns: held transposed, still once.
        let weight = compact_values(encoding, 320, 256, 91);
        executor.write_weight_tensor(id.clone(), weight).unwrap();
        assert_eq!(held(), Some(320 * 256 * 2), "{encoding:?}");
        executor.read_tensor(&id).unwrap();
        assert_eq!(held(), Some(320 * 256 * 2), "{encoding:?}");
        executor
            .write_tensor(id.clone(), activations(320, 256, 92))
            .unwrap();
        assert_eq!(held(), Some(320 * 256 * 4), "{encoding:?}");
    }
    assert!(executor.release_tensor(&id).unwrap());
    assert_eq!(held(), None);

    let weight = packed(PackedWeightFormat::Q8_0, 4, 64, true, 311);
    let table = ExpertTable::new(
        Arc::new(MemoryExperts {
            bytes: weight.bytes().to_vec(),
            reads: Mutex::new(Vec::new()),
            hints: Mutex::new(Vec::new()),
        }),
        PackedWeightFormat::Q8_0,
        2,
        2,
        64,
    )
    .unwrap();
    assert_eq!(
        executor.write_expert_table(id.clone(), table).unwrap(),
        ExpertTableWrite::Stored
    );
    assert_eq!(held(), None);
}

/// Writing back the `Opaque` value a packed weight reads as keeps it, and
/// a copy onto a packed weight's identity replaces it for execution too.
#[test]
fn packed_weights_survive_opaque_writes_and_yield_to_copies() {
    let id = TensorResourceId::new("w");
    let weight = packed(PackedWeightFormat::Q8_0, 2, 32, true, 43);
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    executor
        .write_packed_weight_tensor(id.clone(), weight)
        .unwrap();
    let value = executor.read_tensor_value(&id).unwrap();
    executor.write_tensor_value(id.clone(), value).unwrap();
    assert!(executor.is_packed(&id));
    let mut memory = MemoryManager::default();
    let owner = || MemoryAllocationOwner::Session("test-session".into());
    let source = TensorResourceId::new("source");
    let replacement = HostTensor::new(vec![32, 2], vec![0.5; 64]).unwrap();
    executor
        .write_tensor_admitted(
            &mut memory,
            source.clone(),
            replacement.clone(),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .unwrap();
    executor
        .copy_tensor_admitted(
            &mut memory,
            &source,
            id.clone(),
            MemoryAllocationClass::Tensor,
            owner(),
        )
        .unwrap();
    assert!(!executor.is_packed(&id));
    assert_eq!(executor.read_tensor(&id).unwrap(), replacement);
}

/// The Runtime admits a KV store at the size its Provider reports, so that
/// size is the one the store holds (`quantize-kv-history` 1.2): both executors
/// keep f32 values and a non-f32 store's offsets, counted here from their
/// buffers.
#[test]
fn a_kv_store_is_reported_at_the_bytes_it_holds() {
    let (capacity, width, head) = (8u64, 128u64, 64u64);
    let reference = ReferenceCpuExecutor::new();
    let native = NativeCpuExecutor::with_settings(true, true, 1);
    let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
        [(&reference, &reference), (&native, &native.inner)];
    for (api, held_by) in executors {
        for precision in [
            KvStorePrecision::F32,
            KvStorePrecision::Tq4,
            KvStorePrecision::Tq3,
        ] {
            for exact_rows in [0, 3] {
                let id = TensorResourceId::new("store");
                let created = api
                    .write_zeroed_kv_store_with_exact_head(
                        &id,
                        &[capacity, width],
                        precision,
                        head,
                        exact_rows,
                    )
                    .unwrap();
                assert!(created);
                assert_eq!(
                    api.kv_store_stored_bytes(precision, capacity, width, head, exact_rows),
                    held_by.actual_allocation_bytes(&id),
                    "{precision:?}, {exact_rows} exact rows"
                );
            }
        }
        // Heads a precision cannot hold have no size, and no store either:
        // 48 is not a power of two, which `tq4` requires.
        assert_eq!(
            api.kv_store_stored_bytes(KvStorePrecision::Tq4, capacity, 96, 48, 0),
            None
        );
        let id = TensorResourceId::new("unsupported-head");
        assert!(
            !api.write_zeroed_kv_store_with_exact_head(
                &id,
                &[capacity, 96],
                KvStorePrecision::Tq4,
                48,
                0
            )
            .unwrap()
        );
    }
}

/// A TurboQuant store holds its exact rows beside its codes, as f32, so its
/// size grows by exactly those rows; an f32 store has no separate head. Either
/// way the reported size equals the buffers held.
#[test]
fn exact_rows_add_only_their_own_values_to_the_reported_kv_store_size() {
    let (capacity, width, head) = (8u64, 128u64, 64u64);
    let reference = ReferenceCpuExecutor::new();
    let native = NativeCpuExecutor::with_settings(true, true, 1);
    let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
        [(&reference, &reference), (&native, &native.inner)];
    for (api, held_by) in executors {
        for precision in [
            KvStorePrecision::F32,
            KvStorePrecision::Tq4,
            KvStorePrecision::Tq3,
        ] {
            let mut reported = Vec::new();
            for exact_rows in [0, 3] {
                let id = TensorResourceId::new("store");
                assert!(
                    api.write_zeroed_kv_store_with_exact_head(
                        &id,
                        &[capacity, width],
                        precision,
                        head,
                        exact_rows,
                    )
                    .unwrap()
                );
                let bytes = api
                    .kv_store_stored_bytes(precision, capacity, width, head, exact_rows)
                    .unwrap();
                assert_eq!(
                    Some(bytes),
                    held_by.actual_allocation_bytes(&id),
                    "{precision:?}, {exact_rows} exact rows: the size is the buffers it holds"
                );
                reported.push(bytes);
            }
            if precision == KvStorePrecision::F32 {
                assert_eq!(
                    reported[0], reported[1],
                    "{precision:?}: an f32 store has no separate exact head"
                );
            } else {
                // The exact rows are held beside the codes, as f32, and
                // counted: 3 rows of the store's width.
                assert_eq!(
                    reported[1] - reported[0],
                    3 * width * 4,
                    "{precision:?}: exact rows add their own f32 values"
                );
            }
        }
    }
}

/// The bytes of the buffers an executor holds under `id`.
fn held_bytes(executor: &ReferenceCpuExecutor, id: &TensorResourceId) -> u64 {
    executor.actual_allocation_bytes(id).unwrap()
}

/// A TurboQuant history takes its codes and its offsets of the budget, not its
/// f32 size: a budget that fits them admits it, and one a byte short refuses it.
#[test]
fn a_turboquant_history_is_admitted_at_its_compact_size() {
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let api: &dyn ProviderExecutionApi = &executor;
    let (capacity, width, head) = (256, 128, 64);
    let size = |precision: KvStorePrecision| {
        api.kv_store_stored_bytes(precision, capacity, width, head, 0)
            .unwrap()
    };
    let admitted = |precision, budget| {
        MemoryManager::new(MemoryManagerConfig {
            max_runtime_bytes: Some(budget),
            allow_pending_allocations: false,
            ..MemoryManagerConfig::default()
        })
        .admit_kernel_output_bytes(
            TensorResourceId::new("store"),
            size(precision),
            MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME)),
            MemoryAllocationOwner::Session("test-session".into()),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .is_ok()
    };
    let f32_bytes = capacity * width * 4;
    for precision in [KvStorePrecision::Tq4, KvStorePrecision::Tq3] {
        let compact = precision.stored_bytes(capacity, width, head).unwrap() + width * 4;
        let reported = size(precision);
        assert!(
            5 * reported < f32_bytes,
            "{precision:?} reports {reported} bytes, which is not under a fifth of the \
             {f32_bytes} bytes of its f32 values"
        );
        assert_eq!(reported, compact, "{precision:?}");
        assert!(admitted(precision, compact), "{precision:?}");
        assert!(!admitted(precision, compact - 1), "{precision:?}");
    }
    assert!(admitted(KvStorePrecision::F32, f32_bytes));
    assert!(!admitted(KvStorePrecision::F32, f32_bytes - 1));
}

/// A copy of a KV store is admitted at the bytes it holds, and keeps its
/// precision; releasing a store, or writing a tensor over it, leaves nothing of
/// its precision under its id.
#[test]
fn a_copied_released_or_replaced_kv_store_is_accounted_for() {
    let owner = || MemoryAllocationOwner::Session("test-session".into());
    let [store, copy] = ["store", "copy"].map(TensorResourceId::new);
    for precision in [
        KvStorePrecision::F32,
        KvStorePrecision::Tq4,
        KvStorePrecision::Tq3,
    ] {
        let reference = ReferenceCpuExecutor::new();
        let native = NativeCpuExecutor::with_settings(true, true, 1);
        let executors: [(&dyn ProviderExecutionApi, &ReferenceCpuExecutor); 2] =
            [(&reference, &reference), (&native, &native.inner)];
        for (api, held_by) in executors {
            assert!(
                api.write_zeroed_kv_store_with_exact_head(&store, &[8, 128], precision, 64, 0)
                    .unwrap()
            );
            let kept = (precision != KvStorePrecision::F32).then_some((precision, 64));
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
            assert_eq!(held_by.kv_store_precision(&copy), kept);
            let admitted = memory
                .allocations()
                .find(|admitted| admitted.id == allocation)
                .unwrap();
            assert_eq!(
                admitted.request.size_bytes,
                held_bytes(held_by, &copy),
                "{precision:?}"
            );
            assert!(api.release_admitted_tensor(&mut memory, &copy).unwrap());
            assert_eq!(held_by.kv_store_precision(&copy), None);
            api.write_tensor_admitted(
                &mut memory,
                store.clone(),
                HostTensor::new([8, 128], vec![0.0; 1024]).unwrap(),
                MemoryAllocationClass::Tensor,
                owner(),
            )
            .unwrap();
            assert_eq!(held_by.kv_store_precision(&store), None);
        }
    }
}

/// The Provider has its own identity, Device and advertisements.
#[test]
fn provider_identity_is_distinct() {
    let provider =
        NativeCpuProvider::with_executor(NativeCpuExecutor::with_settings(true, true, 1));
    assert_eq!(provider.metadata().name, NATIVE_CPU_PROVIDER_NAME);
    assert_ne!(provider.metadata().name, REFERENCE_CPU_PROVIDER_NAME);
    let advertisements = provider.kernel_advertisements();
    assert!(
        advertisements
            .iter()
            .any(|advertisement| advertisement.id.name == "matmul")
    );
    assert!(advertisements.iter().all(|advertisement| {
        advertisement.id.provider == ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME)
    }));
}

/// Decode-step bandwidth on Mistral 7B shapes per format (diagnostic: run
/// with `--ignored --nocapture`).
#[test]
#[ignore = "timing diagnostic"]
fn packed_matmul_bandwidth() {
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let state = state(true, threads);
    println!("{threads} threads, {:?}", simd_level());
    for format in [
        PackedWeightFormat::Q8_0,
        PackedWeightFormat::Q4K,
        PackedWeightFormat::Q6K,
        PackedWeightFormat::Iq4Xs,
        PackedWeightFormat::Q2K,
        PackedWeightFormat::Q3K,
        PackedWeightFormat::Q5K,
        PackedWeightFormat::Iq4Nl,
        PackedWeightFormat::Q4_0,
        PackedWeightFormat::Q4Zp,
        PackedWeightFormat::Iq2Xxs,
        PackedWeightFormat::Iq2Xs,
        PackedWeightFormat::Iq2S,
        PackedWeightFormat::Iq3Xxs,
        PackedWeightFormat::Iq3S,
    ] {
        for (k, n) in [(4096_u64, 14_336_u64), (14_336, 4096)] {
            let weight = packed(format, n, k, true, 51);
            let a = activations(1, k, 52);
            state.packed_matmul(&a, &weight).unwrap();
            let repeats = 10;
            let start = std::time::Instant::now();
            for _ in 0..repeats {
                state.packed_matmul(&a, &weight).unwrap();
            }
            let seconds = start.elapsed().as_secs_f64() / f64::from(repeats);
            let bytes = weight.bytes().len() as f64;
            println!(
                "{format:?} [1, {k}] x [{k}, {n}]: {:.2} ms ({:.1} GB/s over {:.1} MB)",
                seconds * 1e3,
                bytes / seconds / 1e9,
                bytes / 1e6
            );
        }
    }
}

/// An f32 embedding table (a k-quant table expanded at load) is gathered
/// in place, equal to the Reference CPU lookup.
#[test]
fn f32_tables_are_gathered_in_place() {
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let table = activations(10, 64, 71);
    let id = TensorResourceId::new("table");
    executor.reference().write_tensor(id.clone(), table.clone());
    let ids = HostTensor::new([3], vec![2.0, 9.0, 0.0]).unwrap();
    let ids_id = TensorResourceId::new("ids");
    executor
        .reference()
        .write_tensor(ids_id.clone(), ids.clone());
    let invocation = invocation_reading("embedding", &[&id, &ids_id]);
    let actual = NativeState::f32_embedding(executor.reference(), &invocation, &id).unwrap();
    assert_eq!(actual, embedding_lookup(&table, &ids).unwrap());
}

/// A `KernelInvocation` of `kernel` reading `inputs`, for direct kernel
/// calls.
fn invocation_reading(kernel: &str, inputs: &[&TensorResourceId]) -> KernelInvocation {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let advertisement = native_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == kernel)
        .unwrap();
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("test"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for id in inputs {
        invocation = invocation.with_input(KernelResource::new(
            TensorResourceDescriptor::new(
                (*id).clone(),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(vec![1]),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        ));
    }
    invocation
}

/// The SSE unpacking of a `Q3_K` super-block's sixteen scales matches the
/// Runtime's scalar one.
#[test]
#[cfg(target_arch = "x86_64")]
fn q3k_scales_unpack_like_the_runtime() {
    if lacks_simd_level(SimdLevel::Avx2) {
        return;
    }
    let mut block = [0u8; 110];
    for (i, b) in block.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let reference: Vec<f32> = magnetar_provider_api::q3_k_scales(&block[96..108])
        .iter()
        .map(|&s| f32::from(s - 32))
        .collect();
    // SAFETY: AVX2 was detected above.
    let simd = unsafe { quant::q3k_scales_avx2(&block, 1.0) };
    assert_eq!(simd.to_vec(), reference);
}

/// (queries, cached rows, key_count, window, causal).
type AttentionCase = (u64, u64, Option<u64>, Option<u64>, bool);

/// The multithreaded attention matches the Reference CPU kernel for
/// multi-head and grouped-query attention, causal prefill, a decode step
/// reading only `key_count` cached rows, a sliding window and bidirectional
/// attention, on one and several threads.
#[test]
fn attention_matches_the_reference_cpu() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    let (heads, kv_heads, dim) = (4_u64, 2_u64, 16_u64);
    let cases: [AttentionCase; 5] = [
        // (queries, cached rows, key_count, window, causal)
        (6, 6, None, None, true),
        (1, 9, Some(7), None, true),
        (5, 5, None, Some(3), true),
        (4, 4, None, None, false),
        (1, 7, None, None, true),
    ];
    for (threads, (queries, rows, key_count, window, causal)) in [1_usize, 4]
        .into_iter()
        .flat_map(|t| cases.into_iter().map(move |c| (t, c)))
    {
        let executor = NativeCpuExecutor::with_settings(true, true, threads);
        let q = activations(queries, heads * dim, 61);
        let k = activations(rows, kv_heads * dim, 62);
        let v = activations(rows, kv_heads * dim, 63);
        let ids = ["q", "k", "v"].map(TensorResourceId::new);
        for (id, tensor) in ids.iter().zip([&q, &k, &v]) {
            executor
                .reference()
                .write_tensor(id.clone(), tensor.clone());
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("head_count".into(), Value::Integer(heads as i64));
        attributes.insert("head_dimension".into(), Value::Integer(dim as i64));
        attributes.insert("kv_head_count".into(), Value::Integer(kv_heads as i64));
        attributes.insert("causal".into(), Value::Boolean(causal));
        if let Some(count) = key_count {
            attributes.insert("key_count".into(), Value::Integer(count as i64));
        }
        if let Some(window) = window {
            attributes.insert("window_size".into(), Value::Integer(window as i64));
        }
        let invocation = invocation_reading("attention", &[&ids[0], &ids[1], &ids[2]])
            .with_attributes(attributes);
        let actual = executor
            .state
            .attention(executor.reference(), &invocation)
            .expect("handled natively")
            .unwrap();
        let (k, v) = match key_count {
            Some(count) => (
                leading_rows(&k, count).unwrap(),
                leading_rows(&v, count).unwrap(),
            ),
            None => (k, v),
        };
        let expected = attention(&q, &k, &v, heads, dim, Some(kv_heads), window, causal).unwrap();
        assert_close(
            &actual,
            &expected,
            &format!("{threads} threads, {queries} queries over {rows} rows"),
        );
    }
}

/// The optimized CPU Provider's own attention and embedding honour the
/// optional forms they read: an attention `scale` replaces
/// `1/sqrt(head_dimension)`, V rows of another width than Q/K rows are left
/// to the Reference CPU kernel, and an embedding `scale` multiplies the
/// gathered rows.
#[test]
fn attention_and_embedding_honour_their_optional_forms() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    let (heads, dim) = (2_u64, 8_u64);
    let executor = NativeCpuExecutor::with_settings(true, true, 2);
    let q = activations(3, heads * dim, 81);
    let k = activations(3, heads * dim, 82);
    let v = activations(3, heads * dim, 83);
    let ids = ["q", "k", "v"].map(TensorResourceId::new);
    for (id, tensor) in ids.iter().zip([&q, &k, &v]) {
        executor
            .reference()
            .write_tensor(id.clone(), tensor.clone());
    }
    let attributes = BTreeMap::from([
        ("head_count".to_string(), Value::Integer(heads as i64)),
        ("head_dimension".to_string(), Value::Integer(dim as i64)),
        ("causal".to_string(), Value::Boolean(true)),
        ("scale".to_string(), Value::Float(1.0)),
    ]);
    let invocation = invocation_reading("attention", &[&ids[0], &ids[1], &ids[2]])
        .with_attributes(attributes.clone());
    let actual = executor
        .state
        .attention(executor.reference(), &invocation)
        .expect("handled natively")
        .unwrap();
    let expected = attention_scaled(&q, &k, &v, heads, dim, None, None, true, Some(1.0)).unwrap();
    assert_close(&actual, &expected, "attention with scale 1");
    let unscaled = attention(&q, &k, &v, heads, dim, None, None, true).unwrap();
    assert!(
        actual
            .data
            .iter()
            .zip(&unscaled.data)
            .any(|(a, b)| (a - b).abs() > 1e-3),
        "the scale changes the result"
    );

    let mut wider_values = attributes.clone();
    wider_values.insert("value_head_dimension".into(), Value::Integer(4));
    let invocation =
        invocation_reading("attention", &[&ids[0], &ids[1], &ids[2]]).with_attributes(wider_values);
    assert!(
        executor
            .state
            .attention(executor.reference(), &invocation)
            .is_none(),
        "another V width runs the Reference CPU kernel"
    );
    let mut strided_values = attributes;
    strided_values.insert("value_head_stride".into(), Value::Integer(dim as i64));
    let invocation = invocation_reading("attention", &[&ids[0], &ids[1], &ids[2]])
        .with_attributes(strided_values);
    assert!(
        executor
            .state
            .attention(executor.reference(), &invocation)
            .is_none(),
        "V heads read with a stride run the Reference CPU kernel"
    );

    let table = activations(10, 64, 84);
    let table_id = TensorResourceId::new("table");
    executor
        .reference()
        .write_tensor(table_id.clone(), table.clone());
    let lookup = HostTensor::new([2], vec![3.0, 7.0]).unwrap();
    let lookup_id = TensorResourceId::new("ids");
    executor
        .reference()
        .write_tensor(lookup_id.clone(), lookup.clone());
    let invocation = invocation_reading("embedding", &[&table_id, &lookup_id])
        .with_attributes(BTreeMap::from([("scale".to_string(), Value::Float(2.5))]));
    let actual = executor
        .state
        .run(executor.reference(), &invocation)
        .expect("handled natively")
        .unwrap();
    let expected = embedding_lookup(&table, &lookup).unwrap();
    assert_eq!(
        actual.data,
        expected
            .data
            .iter()
            .map(|value| value * 2.5)
            .collect::<Vec<_>>()
    );
}

/// Decode-step attention on Mistral 7B shapes (32 heads, 8 KV heads of 128,
/// a 2048-row cache holding `key_count` keys) against the Reference CPU
/// kernel (diagnostic: run with `--ignored --nocapture`).
#[test]
#[ignore = "timing diagnostic"]
fn attention_decode_time() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let executor = NativeCpuExecutor::with_settings(true, true, threads);
    let (heads, kv_heads, dim, rows) = (32_u64, 8_u64, 128_u64, 2048_u64);
    let ids = ["q", "k", "v"].map(TensorResourceId::new);
    let tensors = [
        activations(1, heads * dim, 1),
        activations(rows, kv_heads * dim, 2),
        activations(rows, kv_heads * dim, 3),
    ];
    for (id, tensor) in ids.iter().zip(&tensors) {
        executor
            .reference()
            .write_tensor(id.clone(), tensor.clone());
    }
    for key_count in [64_u64, 512, 2048] {
        let mut attributes = BTreeMap::new();
        attributes.insert("head_count".into(), Value::Integer(heads as i64));
        attributes.insert("head_dimension".into(), Value::Integer(dim as i64));
        attributes.insert("kv_head_count".into(), Value::Integer(kv_heads as i64));
        attributes.insert("causal".into(), Value::Boolean(true));
        attributes.insert("key_count".into(), Value::Integer(key_count as i64));
        let invocation = invocation_reading("attention", &[&ids[0], &ids[1], &ids[2]])
            .with_attributes(attributes);
        let time = |run: &dyn Fn()| {
            run();
            let start = std::time::Instant::now();
            for _ in 0..20 {
                run();
            }
            start.elapsed().as_secs_f64() * 1e3 / 20.0
        };
        let native = time(&|| {
            executor
                .state
                .attention(executor.reference(), &invocation)
                .unwrap()
                .unwrap();
        });
        // What the Reference CPU kernel does: copy the inputs, then attend.
        let reference = time(&|| {
            let read = |i| executor.reference().input_tensor(&invocation, i).unwrap();
            let (q, k, v) = (read(0), read(1), read(2));
            let k = leading_rows(&k, key_count).unwrap();
            let v = leading_rows(&v, key_count).unwrap();
            attention(&q, &k, &v, heads, dim, Some(kv_heads), None, true).unwrap();
        });
        println!(
            "{key_count} keys: native {native:.3} ms ({threads} threads), reference {reference:.3} ms"
        );
    }
}

/// A `rows x cols` matrix of exact bfloat16 values in [-2, 2].
fn bf16_values(rows: u64, cols: u64, seed: u32) -> HostTensor {
    let data: Vec<f32> = activations(rows, cols, seed)
        .data
        .iter()
        .map(|&value| f32::from_bits((value * 2.0).to_bits() & 0xffff_0000))
        .collect();
    HostTensor::new([rows, cols], data).unwrap()
}

/// A `rows x cols` matrix of exact F16 values that are not all bfloat16
/// ones: most in [-2, 2], with subnormals of both signs, -0.0, and the
/// largest finite value of either sign in two corners. The subnormals are
/// multiples of 2^-21, so a scale of 1/8 keeps every value exact.
fn f16_values(rows: u64, cols: u64, seed: u32) -> HostTensor {
    let unit = f32::from_bits(0x3380_0000); // 2^-24
    let mut data: Vec<f32> = activations(rows, cols, seed)
        .data
        .iter()
        .map(|&value| f32::from_bits((value * 2.0).to_bits() & 0xffff_e000))
        .collect();
    for (index, value) in data.iter_mut().enumerate() {
        match index % 97 {
            1 => *value = 24.0 * unit,
            2 => *value = -1016.0 * unit,
            3 => *value = -0.0,
            _ => {}
        }
    }
    let last = data.len() - 1;
    data[0] = 65504.0;
    data[last] = -65504.0;
    HostTensor::new([rows, cols], data).unwrap()
}

/// The encodings a compact weight can have.
const ENCODINGS: [Encoding; 2] = [Encoding::Bf16, Encoding::F16];

fn compact_values(encoding: Encoding, rows: u64, cols: u64, seed: u32) -> HostTensor {
    match encoding {
        Encoding::Bf16 => bf16_values(rows, cols, seed),
        Encoding::F16 => f16_values(rows, cols, seed),
    }
}

/// The compact bits of values exact in `encoding`.
fn compact_bits(encoding: Encoding, values: &[f32]) -> Vec<u16> {
    let exact = match encoding {
        Encoding::Bf16 => dense::exact_bf16_bits,
        Encoding::F16 => dense::exact_f16_bits,
    };
    values.iter().map(|&value| exact(value).unwrap()).collect()
}

/// [`assert_close`], large values compared relative to themselves so that
/// the products of the largest F16 values do not widen the others'
/// tolerance.
fn assert_close_each(actual: &HostTensor, expected: &HostTensor, what: &str) {
    const LARGE: f32 = 100.0;
    assert_eq!(actual.shape, expected.shape, "{what}");
    let scale = expected
        .data
        .iter()
        .map(|e| e.abs())
        .filter(|&e| e <= LARGE)
        .fold(1.0_f32, f32::max);
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        let scale = if e.abs() > LARGE { e.abs() } else { scale };
        assert!(
            (a - e).abs() <= 2e-5 * scale,
            "{what}: index {index}: {a} vs {e} (scale {scale})"
        );
    }
}

fn assert_same_bits(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{what}: index {index}: {a} vs {e}"
        );
    }
}

/// Every F16 pattern is recognised from its value, the non-finite ones are
/// refused, and so are the f32 values around each exact one.
#[test]
fn every_f16_pattern_round_trips() {
    for bits in 0..=u16::MAX {
        let value = f16_to_f32(bits);
        if !value.is_finite() {
            assert_eq!(dense::exact_f16_bits(value), None, "{bits:#06x}");
            continue;
        }
        assert_eq!(dense::exact_f16_bits(value), Some(bits), "{bits:#06x}");
        // One f32 step either way, and the lowest bit a normal F16 lacks.
        for near in [
            value.to_bits().wrapping_add(1),
            value.to_bits().wrapping_sub(1),
            value.to_bits() ^ 0x1000,
        ] {
            let near = f32::from_bits(near);
            // For a subnormal, that bit can be a whole step of 2^-24.
            if let Some(found) = dense::exact_f16_bits(near) {
                assert_eq!(f16_to_f32(found).to_bits(), near.to_bits(), "{near:e}");
                assert!(
                    value.abs() < 2.0_f32.powi(-14),
                    "{near:e} beside {bits:#06x}"
                );
            }
        }
    }
    for value in [
        65505.0,
        65520.0,
        65536.0,
        f32::MAX,
        2.0_f32.powi(-25),
        3.0 * 2.0_f32.powi(-25),
        f32::MIN_POSITIVE,
        f32::from_bits(1),
    ] {
        assert_eq!(dense::exact_f16_bits(value), None, "{value:e}");
        assert_eq!(dense::exact_f16_bits(-value), None, "-{value:e}");
    }
}

/// `speed-up-dense-cpu-matmuls`: dense products against compact and f32
/// weights, used transposed or not, match the Reference CPU matmul, with
/// and without the vector kernels, for decode and prefill row counts and
/// inner sizes off a multiple of the vector width.
#[test]
fn dense_matmuls_match_the_reference_cpu() {
    for threads in [1, 3] {
        let state = state(false, threads);
        for (m, k, n) in [
            (1, 64, 37),
            (1, 37, 41),
            (1, 300, 70),
            (3, 70, 200),
            (8, 96, 33),
            (5, 9, 8),
        ] {
            for (transpose_b, encoding) in [false, true]
                .into_iter()
                .flat_map(|transpose_b| ENCODINGS.map(|encoding| (transpose_b, encoding)))
            {
                let a = activations(m, k, 81 + m as u32);
                let shape = if transpose_b { [n, k] } else { [k, n] };
                let b = compact_values(encoding, shape[0], shape[1], 83 + n as u32);
                let expected = matmul(&a, &b, false, transpose_b).unwrap();
                let bits = compact_bits(encoding, &b.data);
                let what = format!("{encoding:?} {m}x{k}x{n}, transposed {transpose_b}");
                let pooled = |values| {
                    state
                        .dense_product(
                            &a,
                            values,
                            [shape[0] as usize, shape[1] as usize],
                            transpose_b,
                        )
                        .expect("handled natively")
                        .unwrap()
                };
                let kernel = |level, values| {
                    let count = n as usize;
                    let mut out = vec![0.0_f32; m as usize * count];
                    if transpose_b {
                        dense::output_major(
                            level, &a.data, m as usize, k as usize, values, 0, count, &mut out,
                        );
                    } else {
                        dense::input_major(
                            level,
                            &a.data,
                            m as usize,
                            k as usize,
                            0..k as usize,
                            values,
                            count,
                            0,
                            count,
                            &mut out,
                        );
                    }
                    HostTensor::new([m, n], out).unwrap()
                };
                let wide = dense::Values::F32(&b.data);
                let compact = encoding.view(&bits);
                // The compact kernels are the f32 ones but for the load.
                assert_close_each(&pooled(wide), &expected, &what);
                assert_same_bits(
                    &pooled(compact).data,
                    &pooled(wide).data,
                    &format!("{what}, {threads} thread(s)"),
                );
                for level in [SimdLevel::Scalar, simd_level()] {
                    let f32s = kernel(level, wide);
                    assert_close_each(&f32s, &expected, &format!("{what}, {level:?}"));
                    assert_same_bits(
                        &kernel(level, compact).data,
                        &f32s.data,
                        &format!("{what}, {level:?}"),
                    );
                }
            }
        }
    }
}

/// A product of many rows takes them in tiles over blocks of the weight: a
/// row's bits are the ones a product of two rows, one tile over the weight,
/// gives it. All of them are close to the Reference CPU's.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_row_of_a_dense_product_does_not_depend_on_the_rows_beside_it() {
    if simd_level() != SimdLevel::Avx2 {
        return;
    }
    let product = |wide: bool,
                   a: &[f32],
                   m,
                   [k, n]: [usize; 2],
                   values: dense::Values<'_>,
                   transpose_b: bool| {
        let mut out = vec![0.0_f32; m * n];
        // SAFETY: the level above has AVX2 and FMA, and `wide` AVX-512F.
        unsafe {
            match (wide, transpose_b) {
                (false, true) => dense::avx2::output_major(a, m, k, values, 0, n, &mut out),
                (true, true) => dense::avx512::output_major(a, m, k, values, 0, n, &mut out),
                (false, false) => {
                    dense::avx2::input_major(a, m, k, 0..k, values, n, 0, n, &mut out)
                }
                (true, false) => {
                    dense::avx512::input_major(a, m, k, 0..k, values, n, 0, n, &mut out)
                }
            }
        }
        out
    };
    let wides: &[bool] = if dense::avx512() {
        &[false, true]
    } else {
        &[false]
    };
    // More rows than a tile and than a pass over the weight, and outputs of
    // several blocks (a weight row of 4099 values takes 16 KiB).
    for (m, k, n) in [(7, 4099, 37), (13, 4099, 70), (50, 83, 205), (97, 24, 131)] {
        let a = activations(m as u64, k as u64, 181);
        let values = compact_values(Encoding::Bf16, n as u64, k as u64, 182);
        let bits = compact_bits(Encoding::Bf16, &values.data);
        let weights = [dense::Values::F32(&values.data), dense::Values::Bf16(&bits)];
        for (wide, transpose_b, weight) in wides.iter().flat_map(|&wide| {
            [true, false]
                .into_iter()
                .flat_map(move |transposed| weights.map(|weight| (wide, transposed, weight)))
        }) {
            let together = product(wide, &a.data, m, [k, n], weight, transpose_b);
            let what = format!("{m}x{k}x{n}, wide {wide}, transposed {transpose_b}");
            let shape = if transpose_b { [n, k] } else { [k, n] }.map(|size| size as u64);
            let b = HostTensor::new(shape, values.data.clone()).unwrap();
            let expected = matmul(&a, &b, false, transpose_b).unwrap();
            let shaped = HostTensor::new([m as u64, n as u64], together.clone()).unwrap();
            assert_close_each(&shaped, &expected, &what);
            for r in 0..m {
                let row = &a.data[r * k..(r + 1) * k];
                let pair = product(wide, &[row, row].concat(), 2, [k, n], weight, transpose_b);
                assert_same_bits(
                    &together[r * n..(r + 1) * n],
                    &pair[..n],
                    &format!("row {r} of {what}"),
                );
            }
        }
    }
}

/// A Model Instance weight of exact bfloat16 or F16 values is stored compact
/// and reads back unchanged; an inexact or small one, or any with compact
/// weights off, stays f32; a later write replaces a compact weight.
#[test]
fn exact_bfloat16_and_f16_weights_are_stored_compact() {
    for encoding in ENCODINGS {
        let id = TensorResourceId::new("w");
        // More rows than columns: held transposed.
        let weight = compact_values(encoding, 320, 256, 91);
        let executor = NativeCpuExecutor::with_settings(true, true, 2);
        executor
            .write_weight_tensor(id.clone(), weight.clone())
            .unwrap();
        assert_eq!(executor.state.compact(&id).unwrap().encoding, encoding);
        assert!(
            !executor
                .reference()
                .storage
                .lock()
                .unwrap()
                .contains_key(&id)
        );
        let read = executor.read_tensor(&id).unwrap();
        assert_eq!(read.shape, weight.shape);
        assert_same_bits(&read.data, &weight.data, &format!("{encoding:?}"));
        assert_eq!(executor.resident_shape(&id).unwrap(), vec![320, 256]);
        assert!(matches!(
            executor.read_tensor_value(&id),
            Some(TensorValue::Opaque)
        ));
        // Writing back the `Opaque` value keeps it; a new value replaces it.
        executor
            .write_tensor_value(id.clone(), TensorValue::Opaque)
            .unwrap();
        assert!(executor.is_compact(&id));
        let replacement = activations(320, 256, 92);
        executor
            .write_tensor(id.clone(), replacement.clone())
            .unwrap();
        assert!(!executor.is_compact(&id));
        assert_eq!(executor.read_tensor(&id).unwrap(), replacement);

        let small = TensorResourceId::new("small");
        executor
            .write_weight_tensor(small.clone(), compact_values(encoding, 4, 64, 94))
            .unwrap();
        assert!(!executor.is_compact(&small));
        let mut off = NativeCpuExecutor::with_settings(true, true, 1);
        off.compact_weights = false;
        off.write_weight_tensor(id.clone(), weight).unwrap();
        assert!(!off.is_compact(&id));
    }

    // One value neither type holds, after values the type does, keeps f32:
    // an F16 value's neighbour, an infinity among F16 values, and a value
    // only bfloat16 holds among values only F16 holds.
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let spoiled = |value: f32| {
        let mut weight = f16_values(256, 256, 93);
        weight.data[40_000] = value;
        weight
    };
    for (name, weight) in [
        ("random", activations(256, 256, 93)),
        ("neighbour", spoiled(f32::from_bits(1.5_f32.to_bits() + 1))),
        ("infinity", spoiled(f32::INFINITY)),
        ("bfloat16 only", spoiled(2.0_f32.powi(100))),
    ] {
        let id = TensorResourceId::new(name);
        executor.write_weight_tensor(id.clone(), weight).unwrap();
        assert!(!executor.is_compact(&id), "{name}");
        assert!(executor.release_tensor(&id).unwrap(), "{name}");
    }
}

/// The matmul family and the embedding lookup read compact weights in
/// place, with the Reference CPU kernels' results: a weight with more rows
/// than columns (held transposed) and one with fewer, each used transposed
/// and not.
#[test]
fn matmul_kernels_and_lookups_read_compact_weights() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    for (rows, cols) in [(640_u64, 128_u64), (128, 640)] {
        for transpose_b in [true, false] {
            for m in [1_u64, 3] {
                for encoding in ENCODINGS {
                    compact_weight_reads(encoding, rows, cols, transpose_b, m);
                }
            }
        }
    }

    fn compact_weight_reads(encoding: Encoding, rows: u64, cols: u64, transpose_b: bool, m: u64) {
        let what = format!("{encoding:?} [{rows}, {cols}], transposed {transpose_b}, {m} row(s)");
        let executor = NativeCpuExecutor::with_settings(true, true, 2);
        let (k, n) = if transpose_b {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let weight = compact_values(encoding, rows, cols, 101);
        let ids = ["a", "w", "bias", "residual", "ids"].map(TensorResourceId::new);
        executor
            .write_weight_tensor(ids[1].clone(), weight.clone())
            .unwrap();
        assert!(executor.is_compact(&ids[1]));
        assert_eq!(executor.read_tensor(&ids[1]).unwrap(), weight, "{what}");
        assert_eq!(executor.resident_shape(&ids[1]).unwrap(), vec![rows, cols]);
        let a = activations(m, k, 102);
        let bias = activations(1, n, 103);
        let bias = HostTensor::new([n], bias.data).unwrap();
        let residual = activations(m, n, 104);
        for (id, tensor) in [(&ids[0], &a), (&ids[2], &bias), (&ids[3], &residual)] {
            executor
                .reference()
                .write_tensor(id.clone(), tensor.clone());
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("transpose_b".into(), Value::Boolean(transpose_b));
        let product = matmul(&a, &weight, false, transpose_b).unwrap();
        for (kernel, extra, expected) in [
            ("matmul", None, product.clone()),
            ("matmul-bias", Some(&ids[2]), add(&product, &bias).unwrap()),
            (
                "matmul-residual",
                Some(&ids[3]),
                residual_add(&residual, &product).unwrap(),
            ),
        ] {
            let mut inputs = vec![&ids[0], &ids[1]];
            inputs.extend(extra);
            let invocation =
                invocation_reading(kernel, &inputs).with_attributes(attributes.clone());
            let actual = executor
                .state
                .run(executor.reference(), &invocation)
                .expect("handled natively")
                .unwrap();
            assert_close_each(&actual, &expected, &format!("{kernel}, {what}"));
        }
        // The weight as an embedding table: rows gathered exactly.
        let tokens = HostTensor::new([3], vec![5.0, 0.0, (rows - 1) as f32]).unwrap();
        executor
            .reference()
            .write_tensor(ids[4].clone(), tokens.clone());
        let invocation = invocation_reading("embedding", &[&ids[1], &ids[4]]);
        let actual = executor
            .state
            .run(executor.reference(), &invocation)
            .expect("handled natively")
            .unwrap();
        let expected = embedding_lookup(&weight, &tokens).unwrap();
        assert_eq!(actual.shape, expected.shape, "{what}");
        assert_same_bits(&actual.data, &expected.data, &what);
        // Nothing but the read-back above was expanded to f32.
        assert_eq!(executor.state.materialized.lock().unwrap().0, 1, "{what}");
    }
}

/// Diagnostic: a decode-step dense matmul's best time and weight bandwidth,
/// the same values stored compact and f32, for bfloat16 and F16 values,
/// output-major (a transposed checkpoint weight) and input-major.
/// `MAGNETAR_CPU_BENCH_ROWS` sets the activation rows and
/// `MAGNETAR_CPU_BENCH_THREADS` the threads.
#[test]
#[ignore = "timing diagnostic"]
fn dense_matmul_bandwidth() {
    let setting = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(default)
    };
    let available = std::thread::available_parallelism().map_or(1, |count| count.get());
    let threads = setting("MAGNETAR_CPU_BENCH_THREADS", available);
    let rows = setting("MAGNETAR_CPU_BENCH_ROWS", 1) as u64;
    let state = state(false, threads);
    println!("{threads} threads, {:?}", simd_level());
    for (k, n) in [(896_u64, 4864_u64), (4864, 896), (896, 151_936)] {
        let a = activations(rows, k, 111);
        for (transpose_b, encoding) in [true, false]
            .into_iter()
            .flat_map(|transpose_b| ENCODINGS.map(|encoding| (transpose_b, encoding)))
        {
            let shape = if transpose_b { [n, k] } else { [k, n] };
            let b = compact_values(encoding, shape[0], shape[1], 112);
            let bits = compact_bits(encoding, &b.data);
            for (values, bytes, what) in [
                (dense::Values::F32(&b.data), b.data.len() * 4, "f32"),
                (encoding.view(&bits), bits.len() * 2, "compact"),
            ] {
                let shape = [shape[0] as usize, shape[1] as usize];
                state.dense_product(&a, values, shape, transpose_b);
                let mut best = f64::MAX;
                for _ in 0..40 {
                    let start = std::time::Instant::now();
                    std::hint::black_box(state.dense_product(&a, values, shape, transpose_b));
                    best = best.min(start.elapsed().as_secs_f64());
                }
                println!(
                    "{encoding:?} values as {what} [{rows}, {k}] x [{k}, {n}] transposed \
                     {transpose_b}: {:.3} ms ({:.1} GB/s)",
                    best * 1e3,
                    bytes as f64 / best / 1e9
                );
            }
        }
    }
}

/// Diagnostic: what one pool run of trivial tasks costs (the fixed cost
/// every pooled Kernel pays), and a decode-sized matmul against weights
/// streamed from memory rather than cache.
#[test]
#[ignore = "timing diagnostic"]
fn pool_and_streamed_matmul_costs() {
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let state = state(false, threads);
    let repeats = 2000;
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        state.pool.run(threads * 4, &|_| {});
    }
    println!(
        "pool run of {} empty tasks: {:.1} us",
        threads * 4,
        start.elapsed().as_secs_f64() / f64::from(repeats) * 1e6
    );
    // Distinct bfloat16 weights of each decode shape of a Qwen2.5-0.5B
    // layer (about 400 MB of each): each read once per pass, as a decode
    // step reads its layers', in both stored layouts.
    let rows = std::env::var("MAGNETAR_CPU_BENCH_ROWS")
        .ok()
        .and_then(|rows| rows.parse::<u64>().ok())
        .unwrap_or(1);
    for (k, n) in [(896_u64, 4864_u64), (4864, 896), (896, 896), (896, 128)] {
        let a = activations(rows, k, 121);
        let count = (400_000_000 / (n * k * 2)).clamp(4, 256);
        for (encoding, transpose_b) in ENCODINGS
            .into_iter()
            .flat_map(|encoding| [(encoding, true), (encoding, false)])
        {
            let weights: Vec<Vec<u16>> = (0..count)
                .map(|seed| {
                    let values = compact_values(encoding, n, k, 122 + seed as u32);
                    compact_bits(encoding, &values.data)
                })
                .collect();
            let shape = if transpose_b {
                [n as usize, k as usize]
            } else {
                [k as usize, n as usize]
            };
            let mut best = f64::MAX;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                for bits in &weights {
                    state.dense_product(&a, encoding.view(bits), shape, transpose_b);
                }
                best = best.min(start.elapsed().as_secs_f64() / count as f64);
            }
            println!(
                "streamed {encoding:?} [{rows}, {k}] x [{k}, {n}] {}: {:.3} ms ({:.1} GB/s)",
                if transpose_b {
                    "output-major"
                } else {
                    "input-major"
                },
                best * 1e3,
                (n * k * 2) as f64 / best / 1e9
            );
        }
    }
}

/// Diagnostic: llama.cpp's pattern for a one-row product, beside
/// `pool_and_streamed_matmul_costs`: every weight stored output-major,
/// each task a contiguous range of output rows, one dot product at a time
/// (each row read in order). Run on 4 and 2 tasks (ggml's default thread
/// count is the physical cores), so each runner's CPU says whether this
/// pattern streams faster than the kernels the Provider uses.
#[test]
#[ignore = "diagnostic: streams about 400 MB per shape"]
fn row_streamed_matmul_costs() {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_rows(
        a: &[f32],
        bits: &[u16],
        k: usize,
        rows: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        for (value, row) in out.iter_mut().zip(rows) {
            let w = &bits[row * k..(row + 1) * k];
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            unsafe {
                while i + 32 <= k {
                    for (j, acc) in acc.iter_mut().enumerate() {
                        let half = _mm_loadu_si128(w.as_ptr().add(i + 8 * j) as *const __m128i);
                        let weights = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(
                            _mm256_cvtepu16_epi32(half),
                        ));
                        let x = _mm256_loadu_ps(a.as_ptr().add(i + 8 * j));
                        *acc = _mm256_fmadd_ps(x, weights, *acc);
                    }
                    i += 32;
                }
                let sum =
                    _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
                let mut lanes = [0.0_f32; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
                let mut total: f32 = lanes.iter().sum();
                for t in i..k {
                    total += a[t] * f32::from_bits(u32::from(w[t]) << 16);
                }
                *value = total;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
        let state = state(false, threads);
        for (k, n) in [(896_usize, 4864_usize), (4864, 896), (896, 896), (896, 128)] {
            let a = activations(1, k as u64, 121);
            let count = (400_000_000 / (n * k * 2)).clamp(4, 256);
            let weights: Vec<Vec<u16>> = (0..count)
                .map(|seed| {
                    bf16_values(n as u64, k as u64, 122 + seed as u32)
                        .data
                        .iter()
                        .map(|v| (v.to_bits() >> 16) as u16)
                        .collect()
                })
                .collect();
            for tasks in [threads, 2.min(threads)] {
                let mut out = vec![0.0_f32; n];
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let start = std::time::Instant::now();
                    for bits in &weights {
                        let shared = SharedOut(out.as_mut_ptr());
                        let shared = &shared;
                        state.pool.run(tasks, &|task| {
                            let rows = task * n / tasks..(task + 1) * n / tasks;
                            // SAFETY: rows `rows` of the output belong to this task only.
                            let slice = unsafe {
                                std::slice::from_raw_parts_mut(shared.0.add(rows.start), rows.len())
                            };
                            // SAFETY: AVX2 and FMA were detected above.
                            unsafe { dot_rows(&a.data, bits, k, rows, slice) };
                        });
                    }
                    best = best.min(start.elapsed().as_secs_f64() / count as f64);
                }
                std::hint::black_box(&out);
                println!(
                    "streamed bf16 [1, {k}] x [{k}, {n}] row-at-a-time, {tasks} tasks: {:.3} ms ({:.1} GB/s)",
                    best * 1e3,
                    (n * k * 2) as f64 / best / 1e9
                );
            }
        }
    }
}

/// Diagnostic: the matmuls of a Qwen2.5-0.5B decode step in their order,
/// on distinct bfloat16 then F16 weights in their stored layouts (24 layers and a
/// tied LM head, about 1 GB), so each reads its weight from memory as in a
/// real step: one product at a time (the gated MLP's two then their
/// activation), against the query, key and value projections in one pool
/// run and the gated MLP's two products in another, without and with the
/// one-row kernels reading the next rows ahead, alternating step by step.
/// Prints each class's time and the steps' totals.
#[test]
#[ignore = "diagnostic: allocates about 1 GB"]
fn decode_step_matmul_costs() {
    for encoding in ENCODINGS {
        decode_step_costs(encoding);
    }
}

fn decode_step_costs(encoding: Encoding) {
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let state = state(false, threads);
    let mut seed = 0x9e37_79b9_u32;
    let mut weight = |rows: usize, cols: usize| -> CompactWeight {
        let bits = (0..rows * cols)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                // A bfloat16 of magnitude below 2 (an F16 in [1, 2)),
                // either sign.
                0x3c00 | (seed as u16 & 0x83ff)
            })
            .collect();
        // Stored as `CompactWeight::of` stores it: transposed when it has
        // more rows than columns.
        CompactWeight {
            rows,
            cols,
            transposed: rows > cols,
            encoding,
            bits,
        }
    };
    struct Layer {
        q: CompactWeight,
        k: CompactWeight,
        v: CompactWeight,
        o: CompactWeight,
        gate: CompactWeight,
        up: CompactWeight,
        down: CompactWeight,
    }
    // Logical `[k, n]` weights.
    let layers: Vec<Layer> = (0..24)
        .map(|_| Layer {
            q: weight(896, 896),
            k: weight(896, 128),
            v: weight(896, 128),
            o: weight(896, 896),
            gate: weight(896, 4864),
            up: weight(896, 4864),
            down: weight(4864, 896),
        })
        .collect();
    let head = weight(896, 151936);
    let narrow = activations(1, 896, 301);
    let wide = activations(1, 4864, 302);
    fn plan<'w>(state: &NativeState, a: &HostTensor, w: &'w CompactWeight) -> DenseProduct<'w> {
        state
            .dense_plan(a, w.values(), w.stored_shape(), w.transposed)
            .unwrap()
    }
    let plan = |a: &HostTensor, w| plan(&state, a, w);
    let product = |a: &HostTensor, w: &CompactWeight| {
        state
            .dense_product(a, w.values(), w.stored_shape(), w.transposed)
            .unwrap()
            .unwrap()
    };
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut add = |key: String, begin: std::time::Instant, measured: bool| {
        if measured {
            *totals.entry(key).or_default() += begin.elapsed().as_secs_f64();
        }
    };
    let steps = 16;
    for step in 0..steps {
        for (variant, grouped, ahead) in [
            ("apart", false, false),
            ("grouped", true, false),
            ("grouped+prefetch", true, true),
        ] {
            dense::SOFTWARE_PREFETCH.store(ahead, std::sync::atomic::Ordering::Relaxed);
            let measured = step >= 2;
            let start = std::time::Instant::now();
            for layer in &layers {
                let begin = std::time::Instant::now();
                if grouped {
                    let products = [
                        plan(&narrow, &layer.q),
                        plan(&narrow, &layer.k),
                        plan(&narrow, &layer.v),
                    ];
                    let computed = state.run_products(&narrow.data, &products);
                    for (computed, product) in computed.into_iter().zip(&products) {
                        std::hint::black_box(computed.into_sum(product.m * product.n));
                    }
                } else {
                    for w in [&layer.q, &layer.k, &layer.v] {
                        std::hint::black_box(product(&narrow, w));
                    }
                }
                add(format!("{variant} qkv"), begin, measured);
                let begin = std::time::Instant::now();
                std::hint::black_box(product(&narrow, &layer.o));
                add(format!("{variant} o"), begin, measured);
                let begin = std::time::Instant::now();
                if grouped {
                    let products = [plan(&narrow, &layer.gate), plan(&narrow, &layer.up)];
                    let computed = state.run_products(&narrow.data, &products);
                    let len = products[0].n;
                    let out: Vec<f32> = (0..len)
                        .map(|i| silu_times_value(computed[0].get(len, i), computed[1].get(len, i)))
                        .collect();
                    std::hint::black_box(out);
                } else {
                    let gate = product(&narrow, &layer.gate);
                    let up = product(&narrow, &layer.up);
                    std::hint::black_box(silu_times(gate, &up).unwrap());
                }
                add(format!("{variant} gate-up"), begin, measured);
                let begin = std::time::Instant::now();
                std::hint::black_box(product(&wide, &layer.down));
                add(format!("{variant} down"), begin, measured);
            }
            let begin = std::time::Instant::now();
            std::hint::black_box(product(&narrow, &head));
            add(format!("{variant} lm-head"), begin, measured);
            add(format!("{variant} step"), start, measured);
        }
    }
    dense::SOFTWARE_PREFETCH.store(true, std::sync::atomic::Ordering::Relaxed);
    let measured = (steps - 2) as f64;
    for (key, seconds) in &totals {
        println!(
            "decode step {encoding:?} {key}: {:.3} ms per step",
            seconds / measured * 1e3
        );
    }
}

/// A replayed step runs dense products of one input (a layer's query,
/// key and value projections) in one pool run, moving a later one ahead
/// of invocations that neither write what it reads nor read or write what
/// it writes: each output is the one running the invocations one by one
/// gives, bit for bit, and a product writing what the group reads runs
/// after it.
#[test]
fn replayed_product_groups_match_products_run_one_by_one() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    use magnetar_provider_api::StepCaptureRequest;
    let advertisements = native_cpu_kernel_advertisements();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let find = |name: &str| {
        advertisements
            .iter()
            .find(|advertisement| advertisement.id.name == name)
            .unwrap()
            .clone()
    };
    let resource = |id: &str, shape: Vec<u64>| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                TensorResourceId::new(id),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(shape),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        )
    };
    let id = |name: &str| TensorResourceId::new(name);
    // Every weight past `COMPACT_WEIGHT_MIN_ELEMENTS`.
    let k = 1024_u64;
    for (m, encoding) in [1_u64, 3]
        .into_iter()
        .flat_map(|m| ENCODINGS.map(|encoding| (m, encoding)))
    {
        // (kernel, output, input, input width, outputs, third input): a
        // query projection held input-major, a key projection held
        // transposed (more rows than columns), a product of the query
        // (another input), a value projection that moves ahead of it, then
        // a product that overwrites the shared input.
        let steps = [
            ("matmul-bias", "q", "x", k, 1280_u64, Some("q_bias")),
            ("matmul-bias", "k", "x", k, 64, Some("k_bias")),
            ("matmul", "qq", "q", 1280, 64, None),
            ("matmul", "v", "x", k, 64, None),
            ("matmul-residual", "x", "x", k, k, Some("x")),
        ];
        let invocations: Vec<KernelInvocation> = steps
            .iter()
            .map(|&(kernel, output, input, width, n, third)| {
                let advertisement = find(kernel);
                let mut invocation = KernelInvocation::new(
                    KernelInvocationId::new(output),
                    advertisement.implemented_operator.clone(),
                    advertisement.id.clone(),
                    ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
                    ResourceAffinity::new(FallbackClass::Transparent),
                )
                .with_input(resource(input, vec![m, width]))
                .with_input(resource(&format!("w_{output}"), vec![width, n]));
                if let Some(third) = third {
                    invocation = invocation
                        .with_input(resource(third, vec![if third == "x" { m } else { 1 }, n]));
                }
                invocation.with_output(resource(output, vec![m, n]))
            })
            .collect();
        let setup = |executor: &NativeCpuExecutor, x: &HostTensor| {
            for (seed, &(_, output, _, width, n, third)) in steps.iter().enumerate() {
                let weight = id(&format!("w_{output}"));
                let values = compact_values(encoding, width, n, 140 + seed as u32);
                executor
                    .write_weight_tensor(weight.clone(), values)
                    .unwrap();
                assert_eq!(executor.state.compact(&weight).unwrap().encoding, encoding);
                if let Some(third) = third.filter(|third| *third != "x") {
                    executor
                        .write_tensor(id(third), activations(1, n, 150 + seed as u32))
                        .unwrap();
                }
            }
            executor.write_tensor(id("x"), x.clone()).unwrap();
        };
        let run = |executor: &NativeCpuExecutor| {
            let mut memory = MemoryManager::default();
            for invocation in &invocations {
                let advertisement = find(&invocation.kernel.name);
                let operator = catalog.get(&advertisement.implemented_operator).unwrap();
                let handle = executor
                    .submit_kernel(&advertisement, operator, invocation, &mut memory)
                    .unwrap();
                assert_eq!(
                    executor.complete_kernel(&handle).unwrap().status,
                    KernelResultStatus::Succeeded
                );
            }
        };
        let (x0, x1) = (activations(m, k, 160), activations(m, k, 161));
        let replayed = NativeCpuExecutor::with_settings(true, true, 3);
        setup(&replayed, &x0);
        let references: Vec<&KernelInvocation> = invocations.iter().collect();
        let schedule: Vec<Vec<usize>> = replayed
            .state
            .schedule(&references)
            .into_iter()
            .map(|step| step.invocations)
            .collect();
        assert_eq!(schedule, [vec![0, 1, 3], vec![2], vec![4]]);
        replayed
            .begin_step_capture(&StepCaptureRequest {
                advancing_attributes: Vec::new(),
            })
            .unwrap();
        run(&replayed);
        let capture = replayed.end_step_capture().unwrap();
        replayed
            .replay_step(&capture, 0, vec![(id("x"), x1.clone())])
            .unwrap();
        let one_by_one = NativeCpuExecutor::with_settings(true, true, 3);
        setup(&one_by_one, &x1);
        run(&one_by_one);
        for output in ["q", "k", "qq", "v", "x"] {
            let (got, want) = (
                replayed.read_tensor(&id(output)).unwrap(),
                one_by_one.read_tensor(&id(output)).unwrap(),
            );
            assert_eq!(got.shape, want.shape, "{output}, {m} row(s), {encoding:?}");
            assert!(
                got.data
                    .iter()
                    .zip(&want.data)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{output}, {m} row(s), {encoding:?}: the grouped replay's values differ"
            );
        }
    }
}

/// `capture-cpu-steps`: a captured step ran as it was captured, and a
/// replay writes its inputs and runs its invocations again with every
/// advancing attribute increased by the offset; an offset off a store
/// fails the replay, a host write during a capture fails the capture, a
/// released capture no longer replays, and capture can be turned off.
#[test]
fn captured_steps_replay_with_advanced_attributes() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    use magnetar_provider_api::{StepCaptureRequest, StepReplayError};
    let executor = NativeCpuExecutor::with_settings(true, true, 2);
    assert!(executor.supports_step_capture());
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let advertisements = native_cpu_kernel_advertisements();
    let find = |name: &str| {
        advertisements
            .iter()
            .find(|advertisement| advertisement.id.name == name)
            .unwrap()
            .clone()
    };
    let resource = |id: &str, shape: Vec<u64>| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                TensorResourceId::new(id),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(shape),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        )
    };
    let invocation = |advertisement: &KernelAdvertisement, id: &str| {
        KernelInvocation::new(
            KernelInvocationId::new(id),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
    };
    let (k, n, rows) = (16_u64, 8_u64, 6_u64);
    let w = activations(k, n, 131);
    let x0 = activations(1, k, 132);
    let id = |name: &str| TensorResourceId::new(name);
    executor.write_tensor(id("w"), w.clone()).unwrap();
    executor
        .write_tensor(
            id("kv"),
            HostTensor::new([rows, n], vec![0.0; (rows * n) as usize]).unwrap(),
        )
        .unwrap();
    executor.write_tensor(id("x"), x0.clone()).unwrap();
    let (matmul_kernel, kv_write) = (find("matmul"), find("kv-write"));
    let project = invocation(&matmul_kernel, "project")
        .with_input(resource("x", vec![1, k]))
        .with_input(resource("w", vec![k, n]))
        .with_output(resource("h", vec![1, n]));
    let write = invocation(&kv_write, "write")
        .with_input(resource("kv", vec![rows, n]))
        .with_input(resource("h", vec![1, n]))
        .with_output(resource("kv", vec![rows, n]))
        .with_attributes(BTreeMap::from([(
            "row_offset".to_string(),
            Value::Integer(1),
        )]));
    let mut memory = MemoryManager::default();
    let request = StepCaptureRequest {
        advancing_attributes: vec!["row_offset".into()],
    };
    executor.begin_step_capture(&request).unwrap();
    for (advertisement, invocation) in [(&matmul_kernel, &project), (&kv_write, &write)] {
        let operator = catalog.get(&advertisement.implemented_operator).unwrap();
        let handle = executor
            .submit_kernel(advertisement, operator, invocation, &mut memory)
            .unwrap();
        assert_eq!(
            executor.complete_kernel(&handle).unwrap().status,
            KernelResultStatus::Succeeded
        );
    }
    let capture = executor.end_step_capture().unwrap();
    let row = |store: &HostTensor, r: u64| {
        HostTensor::new(
            [1, n],
            store.data[(r * n) as usize..((r + 1) * n) as usize].to_vec(),
        )
        .unwrap()
    };
    let x1 = activations(1, k, 133);
    executor
        .replay_step(&capture, 3, vec![(id("x"), x1.clone())])
        .unwrap();
    let kv = executor.read_tensor(&id("kv")).unwrap();
    assert_close(
        &row(&kv, 1),
        &matmul(&x0, &w, false, false).unwrap(),
        "captured row",
    );
    assert_close(
        &row(&kv, 4),
        &matmul(&x1, &w, false, false).unwrap(),
        "replayed row",
    );
    assert!(row(&kv, 2).data.iter().all(|&value| value == 0.0));
    assert!(matches!(
        executor.replay_step(&capture, 5, Vec::new()),
        Err(StepReplayError::Failed(_))
    ));
    executor.begin_step_capture(&request).unwrap();
    executor.write_tensor(id("x"), x1).unwrap();
    assert!(executor.end_step_capture().is_err());
    executor.release_step_capture(&capture);
    assert!(matches!(
        executor.replay_step(&capture, 0, Vec::new()),
        Err(StepReplayError::Invalidated { .. })
    ));
    let mut off = NativeCpuExecutor::with_settings(true, true, 1);
    off.step_capture = false;
    assert!(!off.supports_step_capture());
    assert!(off.begin_step_capture(&request).is_err());
}

/// Greedy selection on the Provider reads the logits row in place and
/// honours exclusions and the temperature, like host sampling.
#[test]
fn greedy_columns_are_selected_in_place() {
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let logits = TensorResourceId::new("logits");
    let values = vec![0.5, 9.0, 1.0, 3.0, f32::NAN, 0.0, 2.0, 7.0];
    executor
        .write_tensor(logits.clone(), HostTensor::new([2, 4], values).unwrap())
        .unwrap();
    assert_eq!(executor.select_greedy_column(&logits, 0, &[], 0.0), Some(1));
    assert_eq!(
        executor.select_greedy_column(&logits, 0, std::slice::from_ref(&(1..2)), 0.5),
        Some(3)
    );
    assert_eq!(executor.select_greedy_column(&logits, 1, &[], 0.0), Some(3));
    assert_eq!(executor.select_greedy_column(&logits, 2, &[], 0.0), None);
}

/// While a bucketed prefill replays, row matmuls compute only the rows
/// before its padding (the padding rows are zero); a one-row product, or
/// one no longer than the padding, is computed whole.
#[test]
fn replayed_prefills_skip_their_padding_rows() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    let executor = NativeCpuExecutor::with_settings(true, true, 2);
    let (k, n) = (128_u64, 512_u64);
    let ids = ["a", "w"].map(TensorResourceId::new);
    let attributes = BTreeMap::from([("transpose_b".to_string(), Value::Boolean(true))]);
    let invocation = invocation_reading("matmul", &[&ids[0], &ids[1]]).with_attributes(attributes);
    for (encoding, (rows, padding, live)) in ENCODINGS.into_iter().flat_map(|encoding| {
        [(8_u64, 3_usize, 5_u64), (1, 3, 1), (3, 3, 3)].map(|case| (encoding, case))
    }) {
        let weight = compact_values(encoding, n, k, 141);
        executor
            .write_weight_tensor(ids[1].clone(), weight.clone())
            .unwrap();
        let a = activations(rows, k, 142);
        executor.reference().write_tensor(ids[0].clone(), a.clone());
        executor
            .state
            .padding_rows
            .store(padding, std::sync::atomic::Ordering::Relaxed);
        let actual = executor
            .state
            .run(executor.reference(), &invocation)
            .expect("handled natively")
            .unwrap();
        executor
            .state
            .padding_rows
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let expected = matmul(&a, &weight, false, true).unwrap();
        assert_eq!(actual.shape, expected.shape);
        let split = (live * n) as usize;
        assert_close_each(
            &HostTensor::new([live, n], actual.data[..split].to_vec()).unwrap(),
            &HostTensor::new([live, n], expected.data[..split].to_vec()).unwrap(),
            &format!("{encoding:?}, {rows} rows, padding {padding}"),
        );
        assert!(actual.data[split..].iter().all(|&value| value == 0.0));
    }
}

/// Both vector widths of the dense kernels (AVX2, and AVX-512F where the
/// host has it) match the Reference CPU matmul, for decode and prefill row
/// counts, inner and outer sizes off a multiple of either width, both
/// layouts, f32 weights and both compact encodings.
#[test]
#[cfg(target_arch = "x86_64")]
fn both_vector_widths_match_the_reference_cpu() {
    if simd_level() != SimdLevel::Avx2 {
        return;
    }
    let wide = std::is_x86_feature_detected!("avx512f");
    for (m, k, n) in [
        (1, 64, 48),
        (1, 200, 37),
        (1, 37, 41),
        (1, 300, 70),
        (3, 70, 200),
        (8, 136, 40),
        (5, 9, 17),
    ] {
        for (transpose_b, encoding) in [false, true]
            .into_iter()
            .flat_map(|transpose_b| ENCODINGS.map(|encoding| (transpose_b, encoding)))
        {
            let a = activations(m, k, 151 + m as u32);
            let shape = if transpose_b { [n, k] } else { [k, n] };
            let b = compact_values(encoding, shape[0], shape[1], 152 + n as u32);
            let expected = matmul(&a, &b, false, transpose_b).unwrap();
            let bits = compact_bits(encoding, &b.data);
            let (m, k, n) = (m as usize, k as usize, n as usize);
            for width in [256, 512].into_iter().filter(|&width| width == 256 || wide) {
                let run = |values| {
                    let mut out = vec![0.0_f32; m * n];
                    // SAFETY: AVX2 and FMA are present (`simd_level`), and
                    // AVX-512F where width 512 runs.
                    unsafe {
                        match (width, transpose_b) {
                            (256, true) => {
                                dense::avx2::output_major(&a.data, m, k, values, 0, n, &mut out)
                            }
                            (256, false) => dense::avx2::input_major(
                                &a.data,
                                m,
                                k,
                                0..k,
                                values,
                                n,
                                0,
                                n,
                                &mut out,
                            ),
                            (_, true) => {
                                dense::avx512::output_major(&a.data, m, k, values, 0, n, &mut out)
                            }
                            (_, false) => dense::avx512::input_major(
                                &a.data,
                                m,
                                k,
                                0..k,
                                values,
                                n,
                                0,
                                n,
                                &mut out,
                            ),
                        }
                    }
                    HostTensor::new([m as u64, n as u64], out).unwrap()
                };
                let what =
                    format!("{encoding:?} {m}x{k}x{n}, transposed {transpose_b}, width {width}");
                let f32s = run(dense::Values::F32(&b.data));
                assert_close_each(&f32s, &expected, &what);
                assert_same_bits(&run(encoding.view(&bits)).data, &f32s.data, &what);
            }
        }
    }
}

/// Diagnostic: what one invocation of a decode step's small Kernels costs
/// through the executor (input reads, the Kernel, the output write), next
/// to the same Kernel's arithmetic alone.
#[test]
#[ignore = "timing diagnostic"]
fn small_kernel_invocation_costs() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    let executor = NativeCpuExecutor::new();
    let ids = ["gate", "up", "x", "norm", "w", "bias", "out"].map(TensorResourceId::new);
    let gate = activations(1, 4864, 201);
    let up = activations(1, 4864, 202);
    let x = activations(1, 896, 203);
    let norm = activations(1, 896, 204);
    let norm = HostTensor::new([896], norm.data).unwrap();
    let bias = HostTensor::new([128], activations(1, 128, 206).data).unwrap();
    for (id, tensor) in [
        (&ids[0], &gate),
        (&ids[1], &up),
        (&ids[2], &x),
        (&ids[3], &norm),
        (&ids[5], &bias),
    ] {
        executor
            .reference()
            .write_tensor(id.clone(), tensor.clone());
    }
    executor
        .write_weight_tensor(ids[4].clone(), bf16_values(896, 128, 205))
        .unwrap();
    let time = |what: &str, invocation: &KernelInvocation| {
        for _ in 0..200 {
            executor.reference().run_invocation(invocation).unwrap();
        }
        let repeats = 5000;
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            executor.reference().run_invocation(invocation).unwrap();
        }
        println!(
            "{what}: {:.1} us per invocation",
            start.elapsed().as_secs_f64() / f64::from(repeats) * 1e6
        );
    };
    let with_output = |invocation: KernelInvocation| invocation_writing(invocation, &ids[6]);
    time(
        "silu-mul [1, 4864]",
        &with_output(invocation_reading("silu-mul", &[&ids[0], &ids[1]])),
    );
    let mut attributes = BTreeMap::new();
    attributes.insert("epsilon".into(), Value::Float(1e-6));
    time(
        "rmsnorm [1, 896]",
        &with_output(
            invocation_reading("rmsnorm", &[&ids[2], &ids[3]]).with_attributes(attributes),
        ),
    );
    time(
        "matmul-bias [1, 896] x [896, 128]",
        &with_output(invocation_reading(
            "matmul-bias",
            &[&ids[2], &ids[4], &ids[5]],
        )),
    );
    // The arithmetic alone.
    let repeats = 5000;
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        std::hint::black_box(crate::mul(&crate::silu(&gate), &up).unwrap());
    }
    println!(
        "silu then mul alone: {:.1} us",
        start.elapsed().as_secs_f64() / f64::from(repeats) * 1e6
    );
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        std::hint::black_box(executor.reference().read_tensor(&ids[0]).unwrap());
    }
    println!(
        "one [1, 4864] read: {:.1} us",
        start.elapsed().as_secs_f64() / f64::from(repeats) * 1e6
    );
}

/// `invocation` writing its output to `id`.
fn invocation_writing(invocation: KernelInvocation, id: &TensorResourceId) -> KernelInvocation {
    use magnetar_kernel::kernel::KernelResource;
    invocation.with_output(KernelResource::new(
        TensorResourceDescriptor::new(
            id.clone(),
            TensorDescriptor::materialized(
                ShapeDescriptor::new(vec![1]),
                DTypeDescriptor::portable(ComputeDType::Float32),
            ),
            ResourceAffinity::new(FallbackClass::Transparent),
        ),
        KernelMemoryClass::Host,
    ))
}

/// `gated-matmul` against compact, f32 and packed weights, for one and
/// several rows, is the Reference CPU `silu(a x gate) * (a x up)`, and the
/// optimized CPU Provider advertises it, so the Runtime fuses it there.
#[test]
fn gated_matmuls_match_the_reference_cpu() {
    assert!(
        native_cpu_kernel_advertisements()
            .iter()
            .any(|advertisement| advertisement.id.name == "gated-matmul")
    );
    // An input-major weight (shared out by row blocks), then one held
    // transposed (by column blocks).
    for (k, n, m, kind) in [(256_u64, 640_u64), (640, 256)]
        .into_iter()
        .flat_map(|(k, n)| {
            [1_u64, 5].into_iter().flat_map(move |m| {
                ["bf16", "f16", "f32", "packed"]
                    .into_iter()
                    .map(move |kind| (k, n, m, kind))
            })
        })
    {
        {
            let executor = NativeCpuExecutor::with_settings(true, false, 2);
            let ids = ["a", "gate", "up", "out"].map(TensorResourceId::new);
            let (gate, up) = match kind {
                "packed" => {
                    let gate = packed(PackedWeightFormat::Q8_0, n, k, true, 301);
                    let up = packed(PackedWeightFormat::Q8_0, n, k, true, 302);
                    let dense = (gate.dequantize(), up.dequantize());
                    executor
                        .write_packed_weight_tensor(ids[1].clone(), gate)
                        .unwrap();
                    executor
                        .write_packed_weight_tensor(ids[2].clone(), up)
                        .unwrap();
                    dense
                }
                _ => {
                    let weight = |seed| match kind {
                        "bf16" => bf16_values(k, n, seed),
                        "f16" => f16_values(k, n, seed),
                        _ => activations(k, n, seed),
                    };
                    let (gate, up) = (weight(303), weight(304));
                    executor
                        .write_weight_tensor(ids[1].clone(), gate.clone())
                        .unwrap();
                    executor
                        .write_weight_tensor(ids[2].clone(), up.clone())
                        .unwrap();
                    assert_eq!(executor.is_compact(&ids[1]), kind != "f32");
                    (gate, up)
                }
            };
            let a = activations(m, k, 305);
            executor.reference().write_tensor(ids[0].clone(), a.clone());
            let expected = crate::mul(
                &crate::silu(&matmul(&a, &gate, false, false).unwrap()),
                &matmul(&a, &up, false, false).unwrap(),
            )
            .unwrap();
            let invocation = invocation_writing(
                invocation_reading("gated-matmul", &[&ids[0], &ids[1], &ids[2]]),
                &ids[3],
            );
            let actual = executor
                .state
                .run(executor.reference(), &invocation)
                .expect("handled natively")
                .unwrap();
            assert_close_each(
                &actual,
                &expected,
                &format!("{kind}, {m} row(s), [{k}, {n}]"),
            );
            if matches!(kind, "bf16" | "f16") {
                // One pool run for both products: the values of the two
                // products run apart, then `silu_times`, bit for bit.
                let product = |weight: &TensorResourceId| {
                    let invocation = invocation_writing(
                        invocation_reading("matmul", &[&ids[0], weight]),
                        &ids[3],
                    );
                    executor
                        .state
                        .run(executor.reference(), &invocation)
                        .unwrap()
                        .unwrap()
                };
                let apart = silu_times(product(&ids[1]), &product(&ids[2])).unwrap();
                assert_eq!(actual.shape, apart.shape);
                assert!(
                    actual
                        .data
                        .iter()
                        .zip(&apart.data)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{m} row(s), [{k}, {n}]: the fused run's values differ"
                );
            }
        }
    }
}

/// The greedy column scan picks what a one-by-one scan keeping the first
/// strictly higher score picks: ties, non-finite scores, excluded ranges
/// (overlapping, unsorted, past the end), temperatures that overflow.
#[test]
fn greedy_columns_match_a_one_by_one_scan() {
    fn one_by_one(
        scores: &[f32],
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Option<u64> {
        let mut best: Option<(f32, u64)> = None;
        for (column, &score) in scores.iter().enumerate() {
            let column = column as u64;
            if !score.is_finite() || excluded.iter().any(|range| range.contains(&column)) {
                continue;
            }
            let score = if temperature == 0.0 {
                score
            } else {
                score / temperature
            };
            if best.is_none_or(|(value, _)| score > value) {
                best = Some((score, column));
            }
        }
        best.map(|(_, column)| column)
    }
    let mut rng = Rng(77);
    for case in 0..400 {
        let len = 1 + (rng.next() % 3000) as usize;
        let levels = 1 + rng.next() % 50;
        let scores: Vec<f32> = (0..len)
            .map(|_| match rng.next() % 40 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::MAX,
                4 => -f32::MAX,
                _ => (rng.next() % levels) as f32 - 20.0,
            })
            .collect();
        let excluded: Vec<std::ops::Range<u64>> = (0..rng.next() % 4)
            .map(|_| {
                let start = u64::from(rng.next()) % (len as u64 + 10);
                start..start + u64::from(rng.next()) % 700
            })
            .collect();
        for temperature in [0.0_f32, 0.7, 1.0, 1e-38, -1.0, f32::NAN] {
            assert_eq!(
                greedy_column(&scores, &excluded, temperature),
                one_by_one(&scores, &excluded, temperature),
                "case {case}, temperature {temperature}"
            );
        }
    }
    assert_eq!(greedy_column(&[1.0, 2.0], &[0..1, 1..5], 0.0), None);
    assert_eq!(greedy_column(&[], &[], 0.0), None);
    assert_eq!(greedy_column(&[f32::NAN, f32::INFINITY], &[], 0.0), None);
}

/// `MAGNETAR_CPU_DECODE_THREADS`: one-row Kernels run on the decode pool,
/// Kernels of several rows on the main pool, both with the Reference
/// values.
#[test]
fn one_row_kernels_run_on_the_decode_pool() {
    let executor = NativeCpuExecutor::with_pools(true, false, 4, Some(2));
    let limit = std::thread::available_parallelism().map_or(1, usize::from);
    assert_eq!(executor.state.pool_for(1).threads(), 2.min(limit));
    assert_eq!(executor.state.pool_for(3).threads(), 4.min(limit));
    assert_eq!(
        NativeCpuExecutor::with_settings(true, false, 4)
            .state
            .pool_for(1)
            .threads(),
        4.min(limit)
    );
    let (k, n) = (256_u64, 640_u64);
    let ids = ["a", "gate", "up", "out"].map(TensorResourceId::new);
    let (gate, up) = (bf16_values(k, n, 311), bf16_values(k, n, 312));
    executor
        .write_weight_tensor(ids[1].clone(), gate.clone())
        .unwrap();
    executor
        .write_weight_tensor(ids[2].clone(), up.clone())
        .unwrap();
    for m in [1_u64, 3] {
        let a = activations(m, k, 313);
        executor.reference().write_tensor(ids[0].clone(), a.clone());
        let product = executor
            .state
            .run(
                executor.reference(),
                &invocation_writing(invocation_reading("matmul", &[&ids[0], &ids[1]]), &ids[3]),
            )
            .expect("handled natively")
            .unwrap();
        assert_close(
            &product,
            &matmul(&a, &gate, false, false).unwrap(),
            &format!("matmul, {m} row(s)"),
        );
        let gated = executor
            .state
            .run(
                executor.reference(),
                &invocation_writing(
                    invocation_reading("gated-matmul", &[&ids[0], &ids[1], &ids[2]]),
                    &ids[3],
                ),
            )
            .expect("handled natively")
            .unwrap();
        let expected = crate::mul(
            &crate::silu(&matmul(&a, &gate, false, false).unwrap()),
            &matmul(&a, &up, false, false).unwrap(),
        )
        .unwrap();
        assert_close(&gated, &expected, &format!("gated-matmul, {m} row(s)"));
    }
}

#[test]
fn cpu_lists_parse_as_linux_writes_them() {
    let list =
        |text| super::topology::cpu_list(text).map(|cpus| cpus.into_iter().collect::<Vec<_>>());
    assert_eq!(list("0-3"), Some(vec![0, 1, 2, 3]));
    assert_eq!(list("0,2"), Some(vec![0, 2]));
    assert_eq!(list("0-1,4,6-7"), Some(vec![0, 1, 4, 6, 7]));
    assert_eq!(list(""), Some(vec![]));
    assert_eq!(list("3-1"), None);
    assert_eq!(list("a"), None);
}

/// One thread per physical core: at least one, never more than the
/// logical CPUs.
#[test]
fn one_thread_per_core_never_exceeds_the_logical_cpus() {
    let logical = std::thread::available_parallelism().map_or(1, |count| count.get());
    let threads = super::topology::one_per_core();
    assert!((1..=logical).contains(&threads), "{threads} of {logical}");
}

/// `support-qwen38-flash-next` 2.5: the gated-delta mixer on this
/// Provider (projections as its dense matmuls over compact weights read in
/// place, the rest as the shared semantics) matches the Reference mixer: a
/// masked five-token prefill from non-zero states, then a decode step from
/// the states it returned, every output compared. The output projection
/// `[512, 128]` is held transposed, the input projections are not.
#[test]
fn gated_delta_mixer_reads_compact_weights() {
    for encoding in ENCODINGS {
        mixer_reads_compact_weights(encoding);
    }
}

fn mixer_reads_compact_weights(encoding: Encoding) {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use operator_semantics::{gated_delta_mixer, gated_delta_mixer_from_attributes};
    let (key_heads, value_heads, key_dim, value_dim, conv_kernel, hidden) =
        (2_u64, 4_u64, 32_u64, 32_u64, 4_u64, 512_u64);
    let channels = 2 * key_heads * key_dim + value_heads * value_dim;
    let value_width = value_heads * value_dim;
    let mut attributes = BTreeMap::new();
    for (name, value) in [
        ("key_heads", key_heads),
        ("value_heads", value_heads),
        ("key_dim", key_dim),
        ("value_dim", value_dim),
        ("conv_kernel", conv_kernel),
    ] {
        attributes.insert(name.to_string(), Value::Integer(value as i64));
    }
    attributes.insert("epsilon".into(), Value::Float(1e-6));
    // Exact values of `encoding` (an exact power-of-two scale keeps them so).
    let weight = |rows: u64, cols: u64, seed: u32| {
        let values = compact_values(encoding, rows, cols, seed);
        let data: Vec<f32> = values.data.iter().map(|value| value * 0.125).collect();
        HostTensor::new([rows, cols], data).unwrap()
    };
    let vector = |len: u64, seed: u32, scale: f32| {
        let data: Vec<f32> = activations(1, len, seed)
            .data
            .iter()
            .map(|value| value * scale)
            .collect();
        HostTensor::new([len], data).unwrap()
    };
    let scaled = |tensor: HostTensor, shape: Vec<u64>, scale: f32| {
        let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
        HostTensor::new(shape, data).unwrap()
    };
    // Inputs 3..=11.
    let weights = [
        weight(channels, hidden, 201),
        weight(value_width, hidden, 202),
        weight(value_heads, hidden, 203),
        weight(value_heads, hidden, 204),
        scaled(
            activations(channels, conv_kernel, 205),
            vec![channels, conv_kernel],
            0.5,
        ),
        vector(value_heads, 206, 0.5),
        vector(value_heads, 207, 0.5),
        vector(value_dim, 208, 0.2),
        weight(hidden, value_width, 209),
    ];
    let executor = NativeCpuExecutor::with_settings(true, true, 3);
    let ids: Vec<TensorResourceId> = (0..13)
        .map(|index| TensorResourceId::new(format!("mixer.{index}")))
        .collect();
    for (offset, tensor) in weights.iter().enumerate() {
        let id = ids[3 + offset].clone();
        if tensor.shape.len() == 2 {
            executor.write_weight_tensor(id, tensor.clone()).unwrap();
        } else {
            executor.reference().write_tensor(id, tensor.clone());
        }
    }
    for index in [3, 4, 11] {
        let held = executor.state.compact(&ids[index]).map(|w| w.encoding);
        assert_eq!(held, Some(encoding), "input {index}");
    }
    for (gate, order) in [(None, None), (Some("sigmoid"), None), (None, Some("tiled"))] {
        let mut attributes = attributes.clone();
        if let Some(gate) = gate {
            attributes.insert("output_gate_type".into(), Value::String(gate.into()));
        }
        if let Some(order) = order {
            attributes.insert("value_head_order".into(), Value::String(order.into()));
        }
        let config = gated_delta_mixer_from_attributes(&attributes).unwrap();
        let mut states = [
            scaled(
                activations(channels, conv_kernel, 210),
                vec![channels, conv_kernel],
                0.5,
            ),
            scaled(
                activations(value_heads, key_dim * value_dim, 211),
                vec![value_heads, key_dim, value_dim],
                0.2,
            ),
        ];
        for (tokens, mask) in [(5_u64, Some(vec![1.0, 1.0, 0.0, 1.0, 1.0])), (1, None)] {
            let hidden_states = activations(tokens, hidden, 212 + tokens as u32);
            let mut host = vec![hidden_states, states[0].clone(), states[1].clone()];
            host.extend(weights.iter().cloned());
            if let Some(mask) = &mask {
                host.push(HostTensor::new([tokens], mask.clone()).unwrap());
            }
            for index in [0, 1, 2, 12] {
                if let Some(tensor) = host.get(index) {
                    executor
                        .reference()
                        .write_tensor(ids[index].clone(), tensor.clone());
                }
            }
            let expected = gated_delta_mixer(&host, config).unwrap();
            let inputs: Vec<&TensorResourceId> = ids[..host.len()].iter().collect();
            let invocation = invocation_reading("gated-delta-mixer", &inputs)
                .with_attributes(attributes.clone());
            let actual = executor
                .state
                .run_multi(executor.reference(), &invocation)
                .expect("handled natively")
                .unwrap();
            assert_eq!(actual.len(), 3);
            for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_close_each(
                    actual,
                    expected,
                    &format!(
                        "{encoding:?}, {gate:?} gate, {order:?} order, {tokens} token(s), \
                         output {output}"
                    ),
                );
            }
            states = [expected[1].clone(), expected[2].clone()];
        }
    }
    // No compact weight was expanded to f32.
    assert_eq!(executor.state.materialized.lock().unwrap().0, 0);
}

/// `gated-delta-mixer` with its five projection weights held packed (the
/// real export's `IQ4_XS` and `IQ3_S` ones: stored `[out, in]`, so the packed
/// matmul reads their rows) matches the shared semantics on the same weights
/// dequantized, and expands none of them: before it, a packed projection sent
/// the whole mixer to the Reference kernel, 300 ms a layer.
#[test]
fn gated_delta_mixer_reads_packed_projections() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use operator_semantics::{gated_delta_mixer, gated_delta_mixer_from_attributes};
    let (key_heads, value_heads, key_dim, value_dim, conv_kernel, hidden) =
        (2_u64, 4_u64, 32_u64, 32_u64, 4_u64, 512_u64);
    let channels = 2 * key_heads * key_dim + value_heads * value_dim;
    let value_width = value_heads * value_dim;
    let mut attributes = BTreeMap::new();
    for (name, value) in [
        ("key_heads", key_heads),
        ("value_heads", value_heads),
        ("key_dim", key_dim),
        ("value_dim", value_dim),
        ("conv_kernel", conv_kernel),
    ] {
        attributes.insert(name.to_string(), Value::Integer(value as i64));
    }
    attributes.insert("epsilon".into(), Value::Float(1e-6));
    let config = gated_delta_mixer_from_attributes(&attributes).unwrap();
    let scaled = |tensor: HostTensor, shape: Vec<u64>, scale: f32| {
        let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
        HostTensor::new(shape, data).unwrap()
    };
    let vector =
        |len: u64, seed: u32, scale: f32| scaled(activations(1, len, seed), vec![len], scale);
    // Whether each projection is stored `[out, in]` (false) or `[in, out]`
    // (true: the weight accumulates its rows). The two small gates' outputs
    // are not a whole block, so they are always stored `[out, in]`.
    for (format, flipped) in [
        (PackedWeightFormat::Q8_0, false),
        (PackedWeightFormat::Q4_0, true),
    ] {
        let projection = |out: u64, input: u64, seed: u32, flip: bool| {
            if flip {
                packed(format, input, out, true, seed)
            } else {
                packed(format, out, input, false, seed)
            }
        };
        let packed_weights = [
            projection(channels, hidden, 401, flipped),
            projection(value_width, hidden, 402, flipped),
            projection(value_heads, hidden, 403, false),
            projection(value_heads, hidden, 404, false),
        ];
        let out_projection = projection(hidden, value_width, 405, flipped);
        let small = [
            scaled(
                activations(channels, conv_kernel, 406),
                vec![channels, conv_kernel],
                0.5,
            ),
            vector(value_heads, 407, 0.5),
            vector(value_heads, 408, 0.5),
            vector(value_dim, 409, 0.2),
        ];
        // f32 activations: int8 ones would differ from the f32 semantics.
        let executor = NativeCpuExecutor::with_settings(true, false, 3);
        let ids: Vec<TensorResourceId> = (0..13)
            .map(|index| TensorResourceId::new(format!("mixer.{index}")))
            .collect();
        for (offset, weight) in packed_weights.iter().enumerate() {
            executor
                .write_packed_weight_tensor(ids[3 + offset].clone(), weight.clone())
                .unwrap();
        }
        executor
            .write_packed_weight_tensor(ids[11].clone(), out_projection.clone())
            .unwrap();
        for (offset, tensor) in small.iter().enumerate() {
            executor
                .reference()
                .write_tensor(ids[7 + offset].clone(), tensor.clone());
        }
        let mut states = [
            scaled(
                activations(channels, conv_kernel, 410),
                vec![channels, conv_kernel],
                0.5,
            ),
            scaled(
                activations(value_heads, key_dim * value_dim, 411),
                vec![value_heads, key_dim, value_dim],
                0.2,
            ),
        ];
        for tokens in [5_u64, 1] {
            let hidden_states = activations(tokens, hidden, 412 + tokens as u32);
            let mask = HostTensor::new([tokens], vec![1.0; tokens as usize]).unwrap();
            let mut host = vec![hidden_states, states[0].clone(), states[1].clone()];
            host.extend(packed_weights.iter().map(PackedWeight::dequantize));
            host.extend(small.iter().cloned());
            host.push(out_projection.dequantize());
            host.push(mask);
            for index in [0, 1, 2, 12] {
                executor
                    .reference()
                    .write_tensor(ids[index].clone(), host[index].clone());
            }
            let expected = gated_delta_mixer(&host, config).unwrap();
            let inputs: Vec<&TensorResourceId> = ids.iter().collect();
            let invocation = invocation_reading("gated-delta-mixer", &inputs)
                .with_attributes(attributes.clone());
            let actual = executor
                .state
                .run_multi(executor.reference(), &invocation)
                .expect("handled natively")
                .unwrap();
            for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_close(
                    actual,
                    expected,
                    &format!("{format:?}, flipped {flipped}, {tokens} token(s), output {output}"),
                );
            }
            states = [expected[1].clone(), expected[2].clone()];
        }
        assert_eq!(
            executor.state.materialized.lock().unwrap().0,
            0,
            "{format:?}: no packed projection was expanded"
        );
    }
}

/// `gated-residual` reads its weights in place, compact or packed, and
/// matches the shared semantics on the same weights as f32 (with and without
/// the injection projection), expanding none of them.
#[test]
fn gated_residual_reads_its_weights_in_place() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use operator_semantics::{GatedResidual, gated_residual};
    let (hc, hidden, rank, tokens) = (4_u64, 256_u64, 64_u64, 3_u64);
    let width = hc * hidden;
    let config = GatedResidual {
        hc_count: hc as usize,
        epsilon: 1e-6,
        weight_offset: 1.0,
    };
    let attributes = BTreeMap::from([
        ("hc_count".to_string(), Value::Integer(hc as i64)),
        ("epsilon".to_string(), Value::Float(1e-6)),
        ("weight_offset".to_string(), Value::Float(1.0)),
    ]);
    let scaled = |tensor: HostTensor, scale: f32| {
        let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
        HostTensor::new(tensor.shape.clone(), data).unwrap()
    };
    let residual = activations(tokens, width, 501);
    let norm = HostTensor::new([width], scaled(activations(1, width, 502), 0.2).data).unwrap();
    for packed_weights in [false, true] {
        // The down projection `[rank, width]`, the up one `[width, rank]` and
        // the injection `[hc, width]`, in checkpoint `[out, in]` order.
        let shapes = [[rank, width], [width, rank], [hc, width]];
        let executor = NativeCpuExecutor::with_settings(true, false, 3);
        let ids: Vec<TensorResourceId> = (0..5)
            .map(|index| TensorResourceId::new(format!("residual.{index}")))
            .collect();
        let mut host = vec![residual.clone(), norm.clone()];
        for (offset, [rows, cols]) in shapes.into_iter().enumerate() {
            let id = ids[2 + offset].clone();
            if packed_weights {
                let weight = packed(
                    PackedWeightFormat::Q8_0,
                    rows,
                    cols,
                    false,
                    510 + offset as u32,
                );
                host.push(weight.dequantize());
                executor.write_packed_weight_tensor(id, weight).unwrap();
            } else {
                // Exact bfloat16 values, so the Provider keeps them compact.
                let weight = scaled(bf16_values(rows, cols, 510 + offset as u32), 0.125);
                host.push(weight.clone());
                executor.write_weight_tensor(id.clone(), weight).unwrap();
                // The two projections of the stream width are big enough to be
                // kept compact; the injection's four rows are not.
                assert_eq!(executor.is_compact(&id), offset < 2, "weight {offset}");
            }
        }
        for index in [0, 1] {
            executor
                .reference()
                .write_tensor(ids[index].clone(), host[index].clone());
        }
        for inputs in [4_usize, 5] {
            let expected = gated_residual(&host[..inputs], config).unwrap();
            let used: Vec<&TensorResourceId> = ids[..inputs].iter().collect();
            let invocation =
                invocation_reading("gated-residual", &used).with_attributes(attributes.clone());
            let actual = executor
                .state
                .run_multi(executor.reference(), &invocation)
                .expect("handled natively")
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_close(
                    actual,
                    expected,
                    &format!("packed {packed_weights}, {inputs} inputs, output {output}"),
                );
            }
        }
        assert_eq!(
            executor.state.materialized.lock().unwrap().0,
            0,
            "packed {packed_weights}: no weight was expanded"
        );
    }
}

/// Design D8: the optimized Provider advertises the gathered form of the
/// n-gram embedding, so the Runtime may send it the rows it read by itself.
#[test]
fn the_native_provider_advertises_the_gathered_ngram_rows() {
    let advertisements = native_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "ngram-embedding")
        .unwrap();
    assert!(
        advertisement.id.features.iter().any(
            |feature| feature == magnetar_core::operator::NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE
        )
    );
}

/// `support-qwen38-flash-next`: an attention reading a selection (its
/// fourth input, with `token_selection`) is advertised as a feature, runs
/// through the Reference CPU kernel on the optimized Provider, and
/// computes what the shared semantics compute, for grouped-query heads, a
/// window and a padded selection.
#[test]
fn selected_attention_runs_the_reference_form_on_the_native_provider() {
    use magnetar_core::operator::{
        ATTENTION_TOKEN_SELECTION_FEATURE, OperatorAttributeValue as Value,
    };
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let advertisements = native_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "attention")
        .unwrap();
    assert!(
        advertisement
            .id
            .features
            .iter()
            .any(|feature| feature == ATTENTION_TOKEN_SELECTION_FEATURE),
        "the optimized Provider advertises the selection form"
    );
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let (heads, kv_heads, dim) = (4_u64, 2_u64, 8_u64);
    let (queries, rows) = (5_u64, 6_u64);
    // Ascending positions, `-1` where a row reads fewer keys; the last
    // query reads every earlier key.
    let selection = HostTensor::new(
        [queries, 3],
        vec![
            0.0, -1.0, -1.0, //
            0.0, 1.0, -1.0, //
            0.0, 2.0, -1.0, //
            1.0, 2.0, 3.0, //
            0.0, 3.0, 4.0,
        ],
    )
    .unwrap();
    let q = activations(queries, heads * dim, 171);
    let k = activations(rows, kv_heads * dim, 172);
    let v = activations(rows, kv_heads * dim, 173);
    let resource = |id: &str, shape: Vec<u64>| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                TensorResourceId::new(id),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(shape),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        )
    };
    for (window, scale) in [(None, None), (Some(3_u64), Some(0.5_f32))] {
        let executor = NativeCpuExecutor::with_settings(true, true, 2);
        for (name, tensor) in [("q", &q), ("k", &k), ("v", &v), ("s", &selection)] {
            executor
                .write_tensor(TensorResourceId::new(name), tensor.clone())
                .unwrap();
        }
        let mut attributes = BTreeMap::from([
            ("head_count".to_string(), Value::Integer(heads as i64)),
            ("head_dimension".to_string(), Value::Integer(dim as i64)),
            ("kv_head_count".to_string(), Value::Integer(kv_heads as i64)),
            ("causal".to_string(), Value::Boolean(true)),
            ("token_selection".to_string(), Value::Boolean(true)),
        ]);
        if let Some(window) = window {
            attributes.insert("window_size".into(), Value::Integer(window as i64));
        }
        if let Some(scale) = scale {
            attributes.insert("scale".into(), Value::Float(f64::from(scale)));
        }
        let invocation = KernelInvocation::new(
            KernelInvocationId::new("selected"),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        )
        .with_input(resource("q", vec![queries, heads * dim]))
        .with_input(resource("k", vec![rows, kv_heads * dim]))
        .with_input(resource("v", vec![rows, kv_heads * dim]))
        .with_input(resource("s", vec![queries, 3]))
        .with_output(resource("out", vec![queries, heads * dim]))
        .with_attributes(attributes);
        assert!(
            executor
                .state
                .attention(executor.reference(), &invocation)
                .is_none(),
            "the selection form runs the Reference CPU kernel"
        );
        let mut memory = MemoryManager::default();
        let invocation =
            invocation.with_workspace(executor.allocate_workspace(&mut memory, 4096).unwrap());
        let handle = executor
            .submit_kernel(advertisement, operator, &invocation, &mut memory)
            .unwrap();
        let result = executor.complete_kernel(&handle).unwrap();
        assert_eq!(result.status, KernelResultStatus::Succeeded, "{result:?}");
        let actual = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
        let expected = magnetar_provider_api::attention_over_selection(
            &q,
            &k,
            &v,
            &selection,
            heads,
            dim,
            Some(kv_heads),
            window,
            true,
            scale,
        )
        .unwrap();
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.data, expected.data, "window {window:?}");
        // The selection matters: dense attention over every earlier key
        // differs.
        let dense = attention(&q, &k, &v, heads, dim, Some(kv_heads), window, true).unwrap();
        if window.is_none() && scale.is_none() {
            assert!(
                actual
                    .data
                    .iter()
                    .zip(&dense.data)
                    .any(|(a, d)| (a - d).abs() > 1e-3),
                "a selection that skips keys changes the output"
            );
        }
    }
}

/// A table over bytes in memory, counting what is read and hinted: what a
/// mapping of the artifact's file gives the Provider.
#[derive(Debug)]
struct MemoryExperts {
    bytes: Vec<u8>,
    reads: Mutex<Vec<u64>>,
    hints: Mutex<Vec<(u64, u64)>>,
}

impl magnetar_provider_api::ExpertBytes for MemoryExperts {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        self.reads.lock().unwrap().push(offset);
        let start = offset as usize;
        out.copy_from_slice(
            self.bytes
                .get(start..start + out.len())
                .ok_or("past the end")?,
        );
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        self.hints.lock().unwrap().extend_from_slice(spans);
    }
}

/// `support-qwen38-flash-next`, design D11: `moe-experts` reading its experts
/// from tables matches the Reference kernel on the same experts dequantized,
/// for every packed format, and reads from each table only the experts the
/// step's router chose, each once, hinted first.
#[test]
fn moe_experts_read_from_tables_match_the_reference_kernel() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use magnetar_provider_api::{ExpertTable, ExpertTableWrite, ProviderExecutionApi};
    use operator_semantics::{MoeExpertOptions, MoeRouting, moe_experts_local_with};
    let (experts, top_k, tokens) = (6_u64, 2_u64, 5_u64);
    let (hidden, intermediate) = (256_u64, 256_u64);
    for format in FORMATS {
        let gate = packed(format, experts * intermediate, hidden, true, 301);
        let up = packed(format, experts * intermediate, hidden, true, 302);
        let down = packed(format, experts * hidden, intermediate, true, 303);
        let h = activations(tokens, hidden, 304);
        // Logits that send tokens to a few experts only (1 and 4 never).
        let mut logits = HostTensor::new(
            [tokens, experts],
            (0..tokens * experts)
                .map(|i| match i % experts {
                    1 | 4 => -9.0,
                    other => other as f32 * 0.3 + (i / experts) as f32 * 0.1,
                })
                .collect::<Vec<f32>>(),
        )
        .unwrap();
        logits.data[0] = 5.0;
        let expected = moe_experts_local_with(
            &h,
            &logits,
            [&gate.dequantize(), &up.dequantize(), &down.dequantize()],
            MoeRouting {
                experts,
                top_k,
                normalize: true,
            },
            0,
            experts,
            MoeExpertOptions::default(),
        )
        .unwrap();

        let executor = NativeCpuExecutor::with_settings(true, false, 2);
        let ids: Vec<TensorResourceId> = (0..5)
            .map(|index| TensorResourceId::new(format!("moe.{index}")))
            .collect();
        let mut memories = Vec::new();
        for (index, (weight, rows)) in [(&gate, intermediate), (&up, intermediate), (&down, hidden)]
            .into_iter()
            .enumerate()
        {
            let memory = Arc::new(MemoryExperts {
                bytes: weight.bytes().to_vec(),
                reads: Mutex::new(Vec::new()),
                hints: Mutex::new(Vec::new()),
            });
            let table =
                ExpertTable::new(memory.clone(), format, experts, rows, weight.stored_cols())
                    .unwrap();
            assert_eq!(
                executor
                    .write_expert_table(ids[2 + index].clone(), table)
                    .unwrap(),
                ExpertTableWrite::Stored,
                "{format:?}"
            );
            memories.push(memory);
        }
        assert!(executor.reads_expert_tables());
        for (id, tensor) in [(&ids[0], &h), (&ids[1], &logits)] {
            executor
                .reference()
                .write_tensor(id.clone(), tensor.clone());
        }
        let inputs: Vec<&TensorResourceId> = ids.iter().collect();
        let attributes = BTreeMap::from([
            ("experts".to_string(), Value::Integer(experts as i64)),
            ("top_k".to_string(), Value::Integer(top_k as i64)),
            ("normalize_top_k".to_string(), Value::Boolean(true)),
        ]);
        let invocation = invocation_reading("moe-experts", &inputs).with_attributes(attributes);
        let actual = executor
            .state
            .run(executor.reference(), &invocation)
            .expect("handled natively")
            .unwrap();
        assert_close(&actual, &expected, &format!("{format:?} from tables"));

        // Only the chosen experts were read, once each, after one hint.
        let mut chosen: Vec<u64> = (0..tokens as usize)
            .flat_map(|token| {
                let row = &logits.data[token * experts as usize..(token + 1) * experts as usize];
                operator_semantics::moe_route(row, top_k as usize, true)
                    .into_iter()
                    .map(|(expert, _)| expert as u64)
            })
            .collect();
        chosen.sort_unstable();
        chosen.dedup();
        assert!(
            chosen.len() < experts as usize && chosen.len() > top_k as usize,
            "the logits choose some experts but not all: {chosen:?}"
        );
        for (table, memory) in memories.iter().enumerate() {
            let expert_bytes = memory.bytes.len() as u64 / experts;
            let mut read: Vec<u64> = memory
                .reads
                .lock()
                .unwrap()
                .iter()
                .map(|offset| offset / expert_bytes)
                .collect();
            read.sort_unstable();
            assert_eq!(read, chosen, "{format:?} table {table}");
            assert_eq!(
                memory.hints.lock().unwrap().len(),
                chosen.len(),
                "{format:?} table {table}: one hint per chosen expert"
            );
        }
        // A packed expert never expands the table.
        assert_eq!(
            executor.state.materialized.lock().unwrap().0,
            0,
            "{format:?}"
        );
        // The profile counts the experts and the bytes read, once, and a
        // second call finds nothing.
        let profile = executor.take_profile();
        assert_eq!(profile.experts.calls, 1, "{format:?}");
        assert_eq!(profile.experts.experts, chosen.len() as u64, "{format:?}");
        let table_bytes: u64 = memories
            .iter()
            .map(|memory| memory.bytes.len() as u64)
            .sum();
        assert_eq!(
            profile.experts.bytes_read,
            table_bytes / experts * chosen.len() as u64,
            "{format:?}: the chosen experts' bytes of the three tables"
        );
        assert!(profile.experts.read_seconds >= 0.0 && profile.experts.compute_seconds > 0.0);
        assert_eq!(executor.take_profile(), CpuProfile::default(), "{format:?}");
    }
}

/// A form of `moe-experts` the table kernel does not read (GELU experts here)
/// is left to the dense kernel, and any other reader of the stacked tensor
/// gets what staging it would have given: the whole table, kept packed from
/// then on.
#[test]
fn another_reader_of_an_expert_table_gets_the_whole_table() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use magnetar_provider_api::{ExpertTable, ProviderExecutionApi};
    let (experts, rows, cols) = (3_u64, 4_u64, 64_u64);
    let weight = packed(PackedWeightFormat::Q8_0, experts * rows, cols, true, 321);
    let executor = NativeCpuExecutor::with_settings(true, false, 1);
    let ids: Vec<TensorResourceId> = (0..5)
        .map(|index| TensorResourceId::new(format!("moe.{index}")))
        .collect();
    for id in &ids[2..] {
        let memory = Arc::new(MemoryExperts {
            bytes: weight.bytes().to_vec(),
            reads: Mutex::new(Vec::new()),
            hints: Mutex::new(Vec::new()),
        });
        let table =
            ExpertTable::new(memory, PackedWeightFormat::Q8_0, experts, rows, cols).unwrap();
        executor.write_expert_table(id.clone(), table).unwrap();
    }
    let inputs: Vec<&TensorResourceId> = ids.iter().collect();
    for (name, value) in [
        ("activation", Value::String("gelu".into())),
        ("routing_scoring", Value::String("sigmoid".into())),
    ] {
        let attributes = BTreeMap::from([
            ("experts".to_string(), Value::Integer(experts as i64)),
            ("top_k".to_string(), Value::Integer(2)),
            (name.to_string(), value),
        ]);
        let invocation = invocation_reading("moe-experts", &inputs).with_attributes(attributes);
        assert!(
            executor
                .state
                .run(executor.reference(), &invocation)
                .is_none(),
            "{name}: left to the dense kernel"
        );
    }
    assert!(executor.state.weight(&ids[2]).is_none());
    let tensor = executor
        .state
        .materialize(&ids[2])
        .expect("the whole table");
    let staged = weight.dequantize();
    assert_eq!(tensor.shape, staged.shape);
    assert_eq!(tensor.data, staged.data);
    assert!(
        executor.state.weight(&ids[2]).is_some(),
        "kept packed from then on"
    );
    assert!(executor.state.expert_table(&ids[2]).is_some());
    assert_eq!(executor.state.materialized.lock().unwrap().0, 1);
}

/// The largest difference of two same-shaped tensors, against the larger
/// of their largest magnitudes (1 at least): how far apart two runs of the
/// same product are.
fn relative_difference(a: &HostTensor, b: &HostTensor) -> f32 {
    assert_eq!(a.shape, b.shape);
    let scale = a
        .data
        .iter()
        .chain(&b.data)
        .fold(1.0_f32, |max, x| max.max(x.abs()));
    a.data
        .iter()
        .zip(&b.data)
        .fold(0.0_f32, |max, (x, y)| max.max((x - y).abs()))
        / scale
}

/// Every way a packed product's values differ between thread counts, for
/// weights `[n, k]` (and `[k, n]` stored input-major, where `n` is a whole
/// number of blocks of every format) with `m` activation rows: the products
/// split their output columns over the pool, and where they split them must
/// not show in the values.
fn packed_thread_failures(k: u64, widths: &[u64], rows: &[u64], threads: &[usize]) -> Vec<String> {
    let mut failures = Vec::new();
    for int8 in [false, true] {
        for format in FORMATS {
            for &n in widths {
                let weight = packed(format, n, k, false, 701);
                let input_major = (n % 256 == 0).then(|| packed(format, k, n, true, 702));
                for &m in rows {
                    let a = activations(m, k, 703 + m as u32);
                    let outputs: Vec<(usize, HostTensor, Option<HostTensor>)> = threads
                        .iter()
                        .map(|&threads| {
                            let state = state(int8, threads);
                            (
                                threads,
                                state.packed_matmul(&a, &weight).unwrap(),
                                input_major
                                    .as_ref()
                                    .map(|weight| state.packed_axpy(&a, weight).unwrap()),
                            )
                        })
                        .collect();
                    let (_, matmul_one, axpy_one) = &outputs[0];
                    for (threads, matmul, axpy) in &outputs[1..] {
                        let mut kinds = vec![("matmul", relative_difference(matmul_one, matmul))];
                        if let (Some(one), Some(many)) = (axpy_one, axpy) {
                            kinds.push(("axpy", relative_difference(one, many)));
                        }
                        for (kind, difference) in kinds {
                            if difference > 1e-5 {
                                failures.push(format!(
                                    "{format:?} {kind} int8 {int8} n {n} m {m}: {threads} threads \
                                     differ from {} by {difference:.2e}",
                                    outputs[0].0
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    failures
}

/// A small version of the differential test below, for every run.
#[test]
fn packed_products_do_not_depend_on_the_thread_count() {
    let failures = packed_thread_failures(1024, &[48, 640, 1024], &[1, 6], &[1, 2, 3, 5]);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The packed products at the shapes of the real Qwen3.8-Flash-Next export
/// (`[640, 2560]` experts, `[10240, 2560]` mixer input, 48-row gates): the
/// real export's logits moved by 1 % between 3 and 1 threads. Slow in a debug
/// build; run with `--release -- --ignored`.
#[test]
#[ignore = "slow at the real shapes; run with --release"]
fn packed_products_at_the_real_exports_shapes_do_not_depend_on_the_thread_count() {
    let failures = packed_thread_failures(2560, &[48, 640, 10240], &[1, 6, 17], &[1, 2, 3, 5, 8]);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every way a dense product (bfloat16, F16 and f32 weights, used transposed
/// or not) differs between thread counts: `shapes` are `(m, k, n)`.
fn dense_thread_failures(shapes: &[(u64, u64, u64)], threads: &[usize]) -> Vec<String> {
    let mut failures = Vec::new();
    for &(m, k, n) in shapes {
        for transpose_b in [false, true] {
            let a = activations(m, k, 801 + m as u32);
            let shape = if transpose_b { [n, k] } else { [k, n] };
            let b = bf16_values(shape[0], shape[1], 803 + n as u32);
            let bits = compact_bits(Encoding::Bf16, &b.data);
            let halves = f16_values(shape[0], shape[1], 803 + n as u32);
            let halves = compact_bits(Encoding::F16, &halves.data);
            for (kind, values) in [
                ("f32", dense::Values::F32(&b.data)),
                ("bf16", dense::Values::Bf16(&bits)),
                ("f16", dense::Values::F16(&halves)),
            ] {
                let run = |threads: usize| {
                    state(false, threads)
                        .dense_product(
                            &a,
                            values,
                            [shape[0] as usize, shape[1] as usize],
                            transpose_b,
                        )
                        .expect("handled natively")
                        .unwrap()
                };
                let first = run(threads[0]);
                for &other in &threads[1..] {
                    let difference = relative_difference(&first, &run(other));
                    if difference > 1e-5 {
                        failures.push(format!(
                            "{kind} {m}x{k}x{n} transposed {transpose_b}: {other} threads differ \
                             from {} by {difference:.2e}",
                            threads[0]
                        ));
                    }
                }
            }
        }
    }
    failures
}

/// A small version of the differential test below, for every run.
#[test]
fn dense_products_do_not_depend_on_the_thread_count() {
    let failures = dense_thread_failures(
        &[(1, 512, 320), (6, 512, 48), (1, 320, 512), (17, 256, 1024)],
        &[1, 2, 3, 5],
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The dense products at the real Qwen3.8-Flash-Next export's shapes: the
/// residual streams' mixers (`[320, 10240]`, `[10240, 320]`, `[4, 10240]`),
/// the gates (`[48, 2560]`, the router `[512, 2560]`), the n-gram embedding's
/// `[10240, 2560]` and the mixer's `[2560, 6144]`. Run with `--release`.
#[test]
#[ignore = "slow at the real shapes; run with --release"]
fn dense_products_at_the_real_exports_shapes_do_not_depend_on_the_thread_count() {
    let shapes: Vec<(u64, u64, u64)> = [
        (320_u64, 10240_u64),
        (10240, 320),
        (4, 10240),
        (48, 2560),
        (512, 2560),
        (10240, 2560),
        (2560, 2560),
        (2560, 6144),
    ]
    .into_iter()
    .flat_map(|(out, input)| [1_u64, 6, 17].map(|m| (m, input, out)))
    .collect();
    let failures = dense_thread_failures(&shapes, &[1, 2, 3, 5, 8]);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The ways a Kernel's outputs differ between thread counts: `run` computes
/// them on an executor of that many threads, and every count is compared with
/// the first.
fn kernel_thread_failures(
    label: &str,
    threads: &[usize],
    run: impl Fn(usize) -> Vec<HostTensor>,
) -> Vec<String> {
    let runs: Vec<(usize, Vec<HostTensor>)> = threads.iter().map(|&t| (t, run(t))).collect();
    let mut failures = Vec::new();
    for (other, outputs) in &runs[1..] {
        for (index, (one, many)) in runs[0].1.iter().zip(outputs).enumerate() {
            let difference = relative_difference(one, many);
            if difference > 1e-5 {
                failures.push(format!(
                    "{label}, output {index}: {other} threads differ from {} by {difference:.2e}",
                    runs[0].0
                ));
            }
        }
    }
    failures
}

/// A gated-delta mixer at the real Qwen3.8-Flash-Next export's dimensions
/// (16 key heads and 48 value heads of 128, hidden 2560, a convolution of 4
/// taps) on the export's own formats: `IQ4_XS` input and output projections, an
/// `IQ3_S` gate, compact bf16 `a` and `b` projections.
struct RealMixer {
    attributes: BTreeMap<String, magnetar_core::operator::OperatorAttributeValue>,
    packed_weights: [PackedWeight; 2],
    out_projection: PackedWeight,
    gates: [HostTensor; 2],
    small: [HostTensor; 4],
    states: [HostTensor; 2],
    hidden: u64,
}

impl RealMixer {
    fn new() -> Self {
        use magnetar_core::operator::OperatorAttributeValue as Value;
        let scaled = |tensor: HostTensor, shape: Vec<u64>, scale: f32| {
            let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
            HostTensor::new(shape, data).unwrap()
        };
        let (key_heads, value_heads, key_dim, value_dim, conv_kernel, hidden) =
            (16_u64, 48_u64, 128_u64, 128_u64, 4_u64, 2560_u64);
        let channels = 2 * key_heads * key_dim + value_heads * value_dim;
        let value_width = value_heads * value_dim;
        let mut attributes = BTreeMap::new();
        for (name, value) in [
            ("key_heads", key_heads),
            ("value_heads", value_heads),
            ("key_dim", key_dim),
            ("value_dim", value_dim),
            ("conv_kernel", conv_kernel),
        ] {
            attributes.insert(name.to_string(), Value::Integer(value as i64));
        }
        attributes.insert("epsilon".into(), Value::Float(1e-6));
        attributes.insert("output_gate_type".into(), Value::String("sigmoid".into()));
        attributes.insert("value_head_order".into(), Value::String("tiled".into()));
        Self {
            attributes,
            packed_weights: [
                packed(PackedWeightFormat::Iq4Xs, channels, hidden, false, 901),
                packed(PackedWeightFormat::Iq3S, value_width, hidden, false, 902),
            ],
            out_projection: packed(PackedWeightFormat::Iq4Xs, hidden, value_width, false, 903),
            gates: [
                scaled(
                    bf16_values(value_heads, hidden, 904),
                    vec![value_heads, hidden],
                    0.125,
                ),
                scaled(
                    bf16_values(value_heads, hidden, 905),
                    vec![value_heads, hidden],
                    0.125,
                ),
            ],
            small: [
                scaled(
                    activations(channels, conv_kernel, 906),
                    vec![channels, conv_kernel],
                    0.5,
                ),
                scaled(activations(1, value_heads, 907), vec![value_heads], 0.5),
                scaled(activations(1, value_heads, 908), vec![value_heads], 0.5),
                scaled(activations(1, value_dim, 909), vec![value_dim], 0.2),
            ],
            states: [
                scaled(
                    activations(channels, conv_kernel, 910),
                    vec![channels, conv_kernel],
                    0.5,
                ),
                scaled(
                    activations(value_heads, key_dim * value_dim, 911),
                    vec![value_heads, key_dim, value_dim],
                    0.2,
                ),
            ],
            hidden,
        }
    }

    /// An executor of `threads` threads holding the mixer's weights and
    /// `tokens` tokens' inputs, with the invocation that runs it.
    fn executor(&self, threads: usize, tokens: u64) -> (NativeCpuExecutor, KernelInvocation) {
        let executor = NativeCpuExecutor::with_settings(true, true, threads);
        let ids: Vec<TensorResourceId> = (0..13)
            .map(|index| TensorResourceId::new(format!("mixer.{index}")))
            .collect();
        for (offset, weight) in self.packed_weights.iter().enumerate() {
            executor
                .write_packed_weight_tensor(ids[3 + offset].clone(), weight.clone())
                .unwrap();
        }
        for (offset, gate) in self.gates.iter().enumerate() {
            executor
                .write_weight_tensor(ids[5 + offset].clone(), gate.clone())
                .unwrap();
        }
        executor
            .write_packed_weight_tensor(ids[11].clone(), self.out_projection.clone())
            .unwrap();
        let hidden_states = activations(tokens, self.hidden, 912 + tokens as u32);
        let mask = HostTensor::new([tokens], vec![1.0; tokens as usize]).unwrap();
        let plain = [
            (0, &hidden_states),
            (1, &self.states[0]),
            (2, &self.states[1]),
            (7, &self.small[0]),
            (8, &self.small[1]),
            (9, &self.small[2]),
            (10, &self.small[3]),
            (12, &mask),
        ];
        for (index, tensor) in plain {
            executor
                .reference()
                .write_tensor(ids[index].clone(), tensor.clone());
        }
        let inputs: Vec<&TensorResourceId> = ids.iter().collect();
        let invocation = invocation_reading("gated-delta-mixer", &inputs)
            .with_attributes(self.attributes.clone());
        (executor, invocation)
    }
}

/// The composed Kernels at the real Qwen3.8-Flash-Next export's dimensions
/// give the same values whatever the thread count: the gated-delta mixer on
/// the export's own formats (`IQ4_XS` input and output projections, `IQ3_S`
/// gate, compact BF16 gates), gated-residual on its BF16 weights, and
/// `moe-experts` over tables of `IQ2_S` and `Q2_0` experts (32 of the real
/// 512). Run with `--release`.
#[test]
#[ignore = "slow at the real shapes; run with --release"]
fn composed_kernels_at_the_real_exports_dimensions_do_not_depend_on_the_thread_count() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use magnetar_provider_api::{ExpertTable, ProviderExecutionApi};
    let scaled = |tensor: HostTensor, shape: Vec<u64>, scale: f32| {
        let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
        HostTensor::new(shape, data).unwrap()
    };
    let threads = [1_usize, 2, 3, 5];
    let mut failures = Vec::new();

    // The mixer: 16 key heads and 48 value heads of 128, hidden 2560.
    let mixer = RealMixer::new();
    let hidden = mixer.hidden;
    for tokens in [1_u64, 6] {
        failures.extend(kernel_thread_failures(
            &format!("gated-delta-mixer, {tokens} token(s)"),
            &threads,
            |threads| {
                let (executor, invocation) = mixer.executor(threads, tokens);
                executor
                    .state
                    .run_multi(executor.reference(), &invocation)
                    .expect("handled natively")
                    .unwrap()
            },
        ));
    }

    // gated-residual: four streams of 2560, down `[320, 10240]`, up
    // `[10240, 320]` and the injection `[4, 10240]`.
    let (hc, rank) = (4_u64, 320_u64);
    let width = hc * hidden;
    let residual_attributes = BTreeMap::from([
        ("hc_count".to_string(), Value::Integer(hc as i64)),
        ("epsilon".to_string(), Value::Float(1e-6)),
        ("weight_offset".to_string(), Value::Float(1.0)),
    ]);
    let projections = [
        scaled(bf16_values(rank, width, 920), vec![rank, width], 0.0625),
        scaled(bf16_values(width, rank, 921), vec![width, rank], 0.0625),
        scaled(bf16_values(hc, width, 922), vec![hc, width], 0.0625),
    ];
    let norm = scaled(activations(1, width, 923), vec![width], 0.2);
    for tokens in [1_u64, 6] {
        let residual = activations(tokens, width, 924 + tokens as u32);
        failures.extend(kernel_thread_failures(
            &format!("gated-residual, {tokens} token(s)"),
            &threads,
            |threads| {
                let executor = NativeCpuExecutor::with_settings(true, true, threads);
                let ids: Vec<TensorResourceId> = (0..5)
                    .map(|index| TensorResourceId::new(format!("residual.{index}")))
                    .collect();
                for (index, tensor) in [(0, &residual), (1, &norm)] {
                    executor
                        .reference()
                        .write_tensor(ids[index].clone(), tensor.clone());
                }
                for (offset, weight) in projections.iter().enumerate() {
                    executor
                        .write_weight_tensor(ids[2 + offset].clone(), weight.clone())
                        .unwrap();
                }
                let inputs: Vec<&TensorResourceId> = ids.iter().collect();
                let invocation = invocation_reading("gated-residual", &inputs)
                    .with_attributes(residual_attributes.clone());
                executor
                    .state
                    .run_multi(executor.reference(), &invocation)
                    .expect("handled natively")
                    .unwrap()
            },
        ));
    }

    // moe-experts: 32 experts (top 10) of 640, gate and up `IQ2_S`, down
    // `Q2_0`, read from tables.
    let (experts, top_k, intermediate) = (32_u64, 10_u64, 640_u64);
    let tables = [
        (PackedWeightFormat::Iq2S, intermediate, hidden, 930),
        (PackedWeightFormat::Iq2S, intermediate, hidden, 931),
        (PackedWeightFormat::Q2_0, hidden, intermediate, 932),
    ]
    .map(|(format, rows, cols, seed)| {
        let weight = packed(format, experts * rows, cols, true, seed);
        (format, rows, weight)
    });
    let expert_attributes = BTreeMap::from([
        ("experts".to_string(), Value::Integer(experts as i64)),
        ("top_k".to_string(), Value::Integer(top_k as i64)),
        ("normalize_top_k".to_string(), Value::Boolean(true)),
    ]);
    for tokens in [1_u64, 6] {
        let hidden_states = activations(tokens, hidden, 940 + tokens as u32);
        let logits = scaled(
            activations(tokens, experts, 950 + tokens as u32),
            vec![tokens, experts],
            3.0,
        );
        failures.extend(kernel_thread_failures(
            &format!("moe-experts over tables, {tokens} token(s)"),
            &threads,
            |threads| {
                let executor = NativeCpuExecutor::with_settings(true, true, threads);
                let ids: Vec<TensorResourceId> = (0..5)
                    .map(|index| TensorResourceId::new(format!("moe.{index}")))
                    .collect();
                for (offset, (format, rows, weight)) in tables.iter().enumerate() {
                    let memory = Arc::new(MemoryExperts {
                        bytes: weight.bytes().to_vec(),
                        reads: Mutex::new(Vec::new()),
                        hints: Mutex::new(Vec::new()),
                    });
                    let table =
                        ExpertTable::new(memory, *format, experts, *rows, weight.stored_cols())
                            .unwrap();
                    executor
                        .write_expert_table(ids[2 + offset].clone(), table)
                        .unwrap();
                }
                for (index, tensor) in [(0, &hidden_states), (1, &logits)] {
                    executor
                        .reference()
                        .write_tensor(ids[index].clone(), tensor.clone());
                }
                let inputs: Vec<&TensorResourceId> = ids.iter().collect();
                let invocation = invocation_reading("moe-experts", &inputs)
                    .with_attributes(expert_attributes.clone());
                vec![
                    executor
                        .state
                        .run(executor.reference(), &invocation)
                        .expect("handled natively")
                        .unwrap(),
                ]
            },
        ));
    }

    // ngram-ple: hc 4 of 2560, the 2560-wide embeddings of the 16 hashed heads,
    // key projection `[10240, 2560]` and value projection `[2560, 2560]` in bf16,
    // a convolution of 4 taps at dilation 3.
    let (stream, embed, kernel, dilation) = (hidden, 2560_u64, 4_u64, 3_u64);
    let state_len = (kernel - 1) * dilation;
    let ple_attributes = BTreeMap::from([
        ("hc_count".to_string(), Value::Integer(hc as i64)),
        ("epsilon".to_string(), Value::Float(1e-6)),
        ("weight_offset".to_string(), Value::Float(1.0)),
        ("conv_kernel".to_string(), Value::Integer(kernel as i64)),
        ("conv_dilation".to_string(), Value::Integer(dilation as i64)),
    ]);
    let ple_projections = [
        scaled(bf16_values(width, embed, 960), vec![width, embed], 0.0625),
        scaled(bf16_values(stream, embed, 961), vec![stream, embed], 0.0625),
    ];
    let ple_norms = [
        scaled(activations(1, width, 962), vec![width], 0.2),
        scaled(activations(1, width, 963), vec![width], 0.2),
        scaled(activations(1, width, 964), vec![width], 0.2),
    ];
    let ple_convolution = scaled(activations(width, kernel, 965), vec![width, kernel], 0.5);
    let ple_history = scaled(
        activations(width, state_len, 966),
        vec![width, state_len],
        0.5,
    );
    for tokens in [1_u64, 6] {
        let residual = activations(tokens, width, 967 + tokens as u32);
        let embeddings = activations(tokens, embed, 968 + tokens as u32);
        failures.extend(kernel_thread_failures(
            &format!("ngram-ple, {tokens} token(s)"),
            &threads,
            |threads| {
                let executor = NativeCpuExecutor::with_settings(true, true, threads);
                let ids: Vec<TensorResourceId> = (0..9)
                    .map(|index| TensorResourceId::new(format!("ple.{index}")))
                    .collect();
                for (offset, weight) in ple_projections.iter().enumerate() {
                    executor
                        .write_weight_tensor(ids[2 + offset].clone(), weight.clone())
                        .unwrap();
                }
                let plain = [
                    (0, &residual),
                    (1, &embeddings),
                    (4, &ple_norms[0]),
                    (5, &ple_norms[1]),
                    (6, &ple_norms[2]),
                    (7, &ple_convolution),
                    (8, &ple_history),
                ];
                for (index, tensor) in plain {
                    executor
                        .reference()
                        .write_tensor(ids[index].clone(), tensor.clone());
                }
                let inputs: Vec<&TensorResourceId> = ids.iter().collect();
                let invocation = invocation_reading("ngram-ple", &inputs)
                    .with_attributes(ple_attributes.clone());
                executor
                    .state
                    .run_multi(executor.reference(), &invocation)
                    .expect("handled natively")
                    .unwrap()
            },
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `ngram-ple` reads its key and value projections in place (the key one
/// compact bf16, the value one f32: it is under the compact threshold) and
/// matches the shared semantics on the same weights, for one token and
/// several, expanding none of them.
#[test]
fn ngram_ple_reads_its_projections_in_place() {
    use magnetar_core::operator::OperatorAttributeValue as Value;
    use operator_semantics::{NgramPle, ngram_ple};
    let (hc, stream, embed, kernel, dilation) = (4_u64, 64_u64, 320_u64, 4_u64, 3_u64);
    let width = hc * stream;
    let config = NgramPle {
        hc_count: hc as usize,
        epsilon: 1e-6,
        weight_offset: 1.0,
        conv_kernel: kernel as usize,
        conv_dilation: dilation as usize,
    };
    let state_len = (kernel - 1) * dilation;
    let attributes = BTreeMap::from([
        ("hc_count".to_string(), Value::Integer(hc as i64)),
        ("epsilon".to_string(), Value::Float(1e-6)),
        ("weight_offset".to_string(), Value::Float(1.0)),
        ("conv_kernel".to_string(), Value::Integer(kernel as i64)),
        ("conv_dilation".to_string(), Value::Integer(dilation as i64)),
    ]);
    let scaled = |tensor: HostTensor, shape: Vec<u64>, scale: f32| {
        let data: Vec<f32> = tensor.data.iter().map(|value| value * scale).collect();
        HostTensor::new(shape, data).unwrap()
    };
    let key_projection = scaled(bf16_values(width, embed, 601), vec![width, embed], 0.125);
    let value_projection = scaled(bf16_values(stream, embed, 602), vec![stream, embed], 0.125);
    let norm = |seed: u32| scaled(activations(1, width, seed), vec![width], 0.2);
    let norms = [norm(603), norm(604), norm(605)];
    let convolution = scaled(activations(width, kernel, 606), vec![width, kernel], 0.5);
    let executor = NativeCpuExecutor::with_settings(true, false, 3);
    let ids: Vec<TensorResourceId> = (0..9)
        .map(|index| TensorResourceId::new(format!("ple.{index}")))
        .collect();
    executor
        .write_weight_tensor(ids[2].clone(), key_projection.clone())
        .unwrap();
    executor
        .write_weight_tensor(ids[3].clone(), value_projection.clone())
        .unwrap();
    assert!(
        executor.is_compact(&ids[2]),
        "the key projection is compact"
    );
    assert!(
        !executor.is_compact(&ids[3]),
        "the value projection stays f32"
    );
    let mut history = scaled(
        activations(width, state_len, 607),
        vec![width, state_len],
        0.5,
    );
    for tokens in [3_u64, 1] {
        let hidden = activations(tokens, width, 610 + tokens as u32);
        let embeddings = activations(tokens, embed, 620 + tokens as u32);
        let mut host = vec![
            hidden,
            embeddings,
            key_projection.clone(),
            value_projection.clone(),
        ];
        host.extend(norms.iter().cloned());
        host.push(convolution.clone());
        host.push(history.clone());
        for index in [0, 1, 4, 5, 6, 7, 8] {
            executor
                .reference()
                .write_tensor(ids[index].clone(), host[index].clone());
        }
        let expected = ngram_ple(&host, config).unwrap();
        let inputs: Vec<&TensorResourceId> = ids.iter().collect();
        let invocation =
            invocation_reading("ngram-ple", &inputs).with_attributes(attributes.clone());
        let actual = executor
            .state
            .run_multi(executor.reference(), &invocation)
            .expect("handled natively")
            .unwrap();
        assert_eq!(actual.len(), 2);
        for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert_close(
                actual,
                expected,
                &format!("{tokens} token(s), output {output}"),
            );
        }
        history = expected[1].clone();
    }
    assert_eq!(executor.state.materialized.lock().unwrap().0, 0);
}

/// Where a gated-delta mixer's time goes at the real export's dimensions, on
/// 1 and 3 threads: the whole Kernel, then its parts run on their own (the
/// input projections, the recurrence between them, the output projection and
/// the copies of the states). A timing diagnostic, `--release -- --ignored
/// --nocapture`.
#[test]
#[ignore = "timing diagnostic"]
fn the_mixer_phase_timing_at_the_real_exports_dimensions() {
    use magnetar_provider_api::operator_semantics::{
        GatedDeltaMixer, gated_delta_mixer_from_attributes,
        gated_delta_mixer_from_projections_across,
    };
    let mixer = RealMixer::new();
    let config: GatedDeltaMixer = gated_delta_mixer_from_attributes(&mixer.attributes).unwrap();
    let repeats = 40_u32;
    let average = |started: std::time::Instant| started.elapsed() / repeats;
    for (threads, tokens) in [(1_usize, 1_u64), (3, 1), (3, 6)] {
        let (executor, invocation) = mixer.executor(threads, tokens);
        let state = &executor.state;
        let ids: Vec<&TensorResourceId> = invocation
            .inputs
            .iter()
            .map(|input| &input.resource.id)
            .collect();
        let run = || {
            state
                .run_multi(executor.reference(), &invocation)
                .unwrap()
                .unwrap()
        };
        // Warm up, and keep the outputs for the pieces.
        let outputs = run();
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(run());
        }
        let whole = average(started);

        let x = executor.reference().read_tensor(ids[0]).unwrap();
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            for &id in &ids[3..=6] {
                std::hint::black_box(
                    state
                        .project(executor.reference(), &x, id)
                        .unwrap()
                        .unwrap(),
                );
            }
        }
        let inputs = average(started);
        let projections: Vec<HostTensor> = (3..=6)
            .map(|index| {
                state
                    .project(executor.reference(), &x, ids[index])
                    .unwrap()
                    .unwrap()
            })
            .collect();
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(
                state
                    .project(executor.reference(), &outputs[0], ids[11])
                    .map(|_| ()),
            );
        }
        let _ = started;
        let normalized = {
            let started = std::time::Instant::now();
            let tensor =
                HostTensor::new([tokens, 6144], vec![0.01; tokens as usize * 6144]).unwrap();
            for _ in 0..repeats {
                std::hint::black_box(
                    state
                        .project(executor.reference(), &tensor, ids[11])
                        .unwrap()
                        .unwrap(),
                );
            }
            (average(started), tensor)
        };
        let (output_projection, _) = normalized;
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box([1, 2, 7, 8, 9, 10].map(|index| {
                executor
                    .reference()
                    .input_tensor(&invocation, index)
                    .unwrap()
            }));
        }
        let copies = average(started);
        let (states, small) = (
            [
                executor.reference().input_tensor(&invocation, 1).unwrap(),
                executor.reference().input_tensor(&invocation, 2).unwrap(),
            ],
            [7, 8, 9, 10].map(|index| {
                executor
                    .reference()
                    .input_tensor(&invocation, index)
                    .unwrap()
            }),
        );
        let pool = state.pool_for(tokens as usize);
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            std::hint::black_box(
                gated_delta_mixer_from_projections_across(
                    [
                        &projections[0].data,
                        &projections[1].data,
                        &projections[2].data,
                        &projections[3].data,
                    ],
                    tokens,
                    [&states[0], &states[1]],
                    [&small[0], &small[1], &small[2], &small[3]],
                    config,
                    &|tasks, task| pool.run(tasks, task),
                )
                .unwrap(),
            );
        }
        let recurrence = average(started);
        eprintln!(
            "{threads} thread(s), {tokens} token(s): whole {whole:?}; input projections {inputs:?}, \
             recurrence and its checks {recurrence:?}, output projection {output_projection:?}, \
             copies of the inputs {copies:?}"
        );
    }
}

/// A profiled executor reports each Kernel's invocations and seconds, longest
/// first, and starts afresh after the report.
#[test]
fn a_profiled_executor_reports_and_resets() {
    let executor = NativeCpuExecutor::with_settings(true, false, 1).profiled();
    executor.profile("slow", Some(std::time::Instant::now()));
    std::thread::sleep(std::time::Duration::from_millis(5));
    executor.profile(
        "slow",
        Some(std::time::Instant::now() - std::time::Duration::from_millis(5)),
    );
    executor.profile("fast", Some(std::time::Instant::now()));
    let profile = executor.take_profile();
    let names: Vec<(&str, u64)> = profile
        .kernels
        .iter()
        .map(|(name, count, _)| (name.as_str(), *count))
        .collect();
    assert_eq!(names, vec![("slow", 2), ("fast", 1)]);
    assert!(executor.take_profile().kernels.is_empty());
    // An executor that is not profiled reports no Kernel.
    let plain = NativeCpuExecutor::with_settings(true, false, 1);
    plain.profile("slow", Some(std::time::Instant::now()));
    assert!(plain.take_profile().kernels.is_empty());
}

/// A Provider with packed weights off declines tables, and one with them on
/// forgets a table when its resource is released.
#[test]
fn expert_tables_follow_the_packed_weights_setting_and_release() {
    use magnetar_provider_api::{ExpertTable, ExpertTableWrite, ProviderExecutionApi};
    let weight = packed(PackedWeightFormat::Q8_0, 4, 64, true, 311);
    let table = || {
        ExpertTable::new(
            Arc::new(MemoryExperts {
                bytes: weight.bytes().to_vec(),
                reads: Mutex::new(Vec::new()),
                hints: Mutex::new(Vec::new()),
            }),
            PackedWeightFormat::Q8_0,
            2,
            2,
            64,
        )
        .unwrap()
    };
    let declining = NativeCpuExecutor::with_settings(false, false, 1);
    assert!(!declining.reads_expert_tables());
    let id = TensorResourceId::new("experts");
    assert_eq!(
        declining.write_expert_table(id.clone(), table()).unwrap(),
        ExpertTableWrite::Declined
    );
    let keeping = NativeCpuExecutor::with_settings(true, false, 1);
    assert_eq!(
        keeping.write_expert_table(id.clone(), table()).unwrap(),
        ExpertTableWrite::Stored
    );
    assert_eq!(keeping.state.shape(&id), Some(vec![64, 4]));
    // The Runtime asks whether a weight resource holds data before it binds
    // it to a graph: a table does, though it holds no tensor to read back.
    assert!(matches!(
        keeping.read_tensor_value(&id),
        Some(TensorValue::Opaque)
    ));
    assert!(keeping.release_tensor(&id).unwrap());
    assert!(keeping.state.expert_table(&id).is_none());
    assert!(keeping.read_tensor_value(&id).is_none());
}

/// The specialized `Q2_0` kernel (the down projection of every routed expert
/// of the Qwen3.8-Flash-Next export) gives the generic decoding kernel's
/// values, and the dequantized product's, at the export's two shapes, a
/// block's two runs and several activation rows, from a column other than 0.
#[test]
#[cfg(target_arch = "x86_64")]
fn q2_0_avx2_kernel_matches_the_generic_kernel_and_the_dequantized_product() {
    if lacks_simd_level(SimdLevel::Avx2) {
        return;
    }
    for (m, rows, k, first) in [
        (1_u64, 17_u64, 64_u64, 0_usize),
        (1, 33, 640, 3),
        (3, 9, 640, 0),
        (2, 5, 2560, 1),
        (1, 64, 128, 0),
    ] {
        let weight = packed(PackedWeightFormat::Q2_0, rows, k, true, 700 + k as u32);
        let a = activations(m, k, 710 + m as u32);
        let quantized = quant::quantize_rows(&a.data);
        let reader = quant::RunReader::new(&weight);
        let acts = quant::Activations {
            rows: &a.data,
            quantized: Some(&quantized),
            m: m as usize,
            k: k as usize,
        };
        let count = rows as usize - first;
        let mut fast = vec![0.0_f32; m as usize * count];
        let mut generic = vec![0.0_f32; m as usize * count];
        quant::matmul_columns(&reader, &acts, first, count, &mut fast);
        quant::matmul_columns_generic(&reader, &acts, first, count, &mut generic);
        let shape = vec![m, count as u64];
        assert_close(
            &HostTensor::new(shape.clone(), fast.clone()).unwrap(),
            &HostTensor::new(shape.clone(), generic).unwrap(),
            &format!("Q2_0 {m}x{k}x{rows}, first {first}: specialized against generic"),
        );
        let dense = weight.dequantize();
        let expected = matmul(&int8_rounded(&a), &dense, false, false).unwrap();
        let expected: Vec<f32> = (0..m as usize)
            .flat_map(|r| {
                expected.data[r * rows as usize + first..(r + 1) * rows as usize].to_vec()
            })
            .collect();
        assert_close(
            &HostTensor::new(shape.clone(), fast).unwrap(),
            &HostTensor::new(shape, expected).unwrap(),
            &format!("Q2_0 {m}x{k}x{rows}, first {first}: against the dequantized product"),
        );
    }
}

/// The experimental kernel techniques (`quant::techniques`) keep the values:
/// the unsigned-code `Q2_0` kernel, the prefetch and the scalar grid loads
/// give the default kernels' values, and the 256-value activation blocks of
/// the `IQ2_XXS`/`IQ2_S` kernel give the dequantized weights' product with
/// the activations rounded as that kernel rounds them.
#[test]
#[cfg(target_arch = "x86_64")]
fn strata_techniques_keep_the_kernels_values() {
    use quant::techniques::{
        IQ_Q8K, PREFETCH, Q2_0_UNSIGNED, REGISTERS, REGISTERS_EXACT, SCALAR_GRID,
    };
    if lacks_simd_level(SimdLevel::Avx2) {
        return;
    }
    for (format, rows, k) in [
        (PackedWeightFormat::Q2_0, 33_u64, 640_u64),
        (PackedWeightFormat::Q2_0, 9, 2560),
        (PackedWeightFormat::Iq2S, 17, 2560),
        (PackedWeightFormat::Iq2Xxs, 17, 2560),
        (PackedWeightFormat::Iq2S, 5, 512),
    ] {
        for m in [1_u64, 3] {
            let weight = packed(format, rows, k, true, 900 + k as u32);
            let a = activations(m, k, 910 + m as u32);
            let quantized = quant::quantize_rows(&a.data);
            let reader = quant::RunReader::new(&weight);
            let acts = quant::Activations {
                rows: &a.data,
                quantized: Some(&quantized),
                m: m as usize,
                k: k as usize,
            };
            let count = rows as usize;
            let shape = vec![m, count as u64];
            let run = |mask: u32| {
                let mut out = vec![0.0_f32; m as usize * count];
                quant::techniques::with(mask, || {
                    quant::matmul_columns(&reader, &acts, 0, count, &mut out)
                });
                out
            };
            let base = run(0);
            let masks: &[u32] = if format == PackedWeightFormat::Q2_0 {
                &[Q2_0_UNSIGNED, PREFETCH, Q2_0_UNSIGNED | PREFETCH]
            } else {
                &[
                    PREFETCH,
                    SCALAR_GRID,
                    PREFETCH | SCALAR_GRID,
                    REGISTERS_EXACT,
                    REGISTERS_EXACT | PREFETCH | SCALAR_GRID,
                ]
            };
            for &mask in masks {
                assert_close(
                    &HostTensor::new(shape.clone(), run(mask)).unwrap(),
                    &HostTensor::new(shape.clone(), base.clone()).unwrap(),
                    &format!(
                        "{format:?} {m}x{k}x{rows}, techniques {mask}: against the default kernel"
                    ),
                );
            }
            if format != PackedWeightFormat::Q2_0 && m == 1 {
                // Same operations in the same order: the same bits.
                assert_eq!(
                    run(REGISTERS_EXACT),
                    base,
                    "{format:?} {m}x{k}x{rows}: the register kernel keeps the bits"
                );
            }
            if format != PackedWeightFormat::Q2_0 {
                let (values, scales) = quant::quantize_q8k(&a.data, k as usize);
                let rounded: Vec<f32> = values
                    .iter()
                    .enumerate()
                    .map(|(at, &value)| f32::from(value) * scales[at / 256])
                    .collect();
                let dense = weight.dequantize();
                let expected = matmul(
                    &HostTensor::new(vec![m, k], rounded).unwrap(),
                    &dense,
                    false,
                    false,
                )
                .unwrap();
                for mask in [
                    IQ_Q8K,
                    IQ_Q8K | PREFETCH | SCALAR_GRID,
                    IQ_Q8K | REGISTERS,
                    IQ_Q8K | REGISTERS | PREFETCH | SCALAR_GRID,
                ] {
                    assert_close(
                        &HostTensor::new(shape.clone(), run(mask)).unwrap(),
                        &expected,
                        &format!(
                            "{format:?} {m}x{k}x{rows}, techniques {mask}: against the dequantized product"
                        ),
                    );
                }
            }
        }
    }
}

/// S1 of `explore-component-kernel-ir-and-device-routing`: what the node's
/// CPUs could absorb of a decode step's expert misses. It times the three
/// matrices of a routed expert at the real export's shapes (gate and up
/// `[640, 2560]` in `IQ2_S` for 34 layers, `IQ2_XXS` for 11 and `IQ1_M` for 3,
/// down `[2560, 640]` in `Q2_0` for all 48), one activation row (a decode
/// step), with the matrices cold (192 distinct ones, about 100 MB, read in
/// turn, as a miss served from the page cache is) and hot (one matrix
/// repeated, the compute bound), on 1, 2 and 3 threads, and with one more
/// thread spinning as the step's host thread does while it waits for the
/// Device. The random weights make the values meaningless and the times
/// right: the kernels' work does not depend on the values. Run with
/// `--release --ignored --nocapture` on the node the lane is meant for.
#[test]
#[ignore = "diagnostic: allocates about 400 MB and runs for about a minute; run with --release on the node it measures"]
#[cfg(target_arch = "x86_64")]
fn s1_expert_matrix_costs() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;
    if lacks_simd_level(SimdLevel::Avx2) {
        return;
    }
    fn text(path: &str) -> String {
        std::fs::read_to_string(path)
            .map(|text| text.trim().replace('\n', " | "))
            .unwrap_or_else(|_| "unavailable".to_string())
    }
    fn throttled() -> (u64, u64) {
        let stat = std::fs::read_to_string("/sys/fs/cgroup/cpu.stat").unwrap_or_default();
        let field = |name: &str| {
            stat.lines()
                .find_map(|line| line.strip_prefix(name)?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        (field("nr_throttled"), field("throttled_usec"))
    }
    let model = std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
        .find(|line| line.starts_with("model name"))
        .map(|line| line.trim().to_string())
        .unwrap_or_default();
    println!("s1 machine: {model}");
    println!(
        "s1 machine: available_parallelism {}, cpu.max {}",
        std::thread::available_parallelism().map_or(0, |count| count.get()),
        text("/sys/fs/cgroup/cpu.max")
    );
    println!("s1 machine: loadavg {}", text("/proc/loadavg"));
    let throttled_before = throttled();

    struct Kind {
        name: &'static str,
        rows: u64,
        k: u64,
        weights: Vec<PackedWeight>,
        input: Vec<f32>,
        quantized: quant::QuantizedRows,
    }
    let pool = 192_usize;
    let kinds: Vec<Kind> = [
        ("IQ2_S gate/up", PackedWeightFormat::Iq2S, 640_u64, 2560_u64),
        ("IQ2_XXS gate/up", PackedWeightFormat::Iq2Xxs, 640, 2560),
        ("IQ1_M gate/up", PackedWeightFormat::Iq1M, 640, 2560),
        ("Q2_0 down", PackedWeightFormat::Q2_0, 2560, 640),
    ]
    .into_iter()
    .enumerate()
    .map(|(at, (name, format, rows, k))| {
        let weights = (0..pool)
            .map(|i| packed(format, rows, k, true, 5000 + 1000 * at as u32 + i as u32))
            .collect();
        let input = activations(1, k, 9000 + at as u32).data;
        let quantized = quant::quantize_rows(&input);
        Kind {
            name,
            rows,
            k,
            weights,
            input,
            quantized,
        }
    })
    .collect();
    let bytes: Vec<usize> = kinds
        .iter()
        .map(|kind| kind.weights[0].bytes().len())
        .collect();
    println!(
        "s1 shapes: bytes per matrix {}",
        kinds
            .iter()
            .zip(&bytes)
            .map(|(kind, bytes)| format!("{} {bytes}", kind.name))
            .collect::<Vec<_>>()
            .join(", ")
    );

    // The wall seconds of `threads` threads each making `passes` passes over
    // its share of the matrices, with `spinners` threads spinning meanwhile.
    let run = |kind: &Kind, threads: usize, generic: bool, spinners: usize, hot: bool| -> f64 {
        let readers: Vec<quant::RunReader<'_>> =
            kind.weights.iter().map(quant::RunReader::new).collect();
        let acts = quant::Activations {
            rows: &kind.input,
            quantized: Some(&kind.quantized),
            m: 1,
            k: kind.k as usize,
        };
        let (readers, acts) = (&readers, &acts);
        let (share, passes) = (pool / threads, if hot { 12 } else { 6 });
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let spinning: Vec<_> = (0..spinners)
                .map(|_| {
                    scope.spawn(|| {
                        while !stop.load(Ordering::Relaxed) {
                            std::hint::spin_loop();
                        }
                    })
                })
                .collect();
            let start = Instant::now();
            let workers: Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        let mut out = vec![0.0_f32; kind.rows as usize];
                        let mut sink = 0.0_f32;
                        for _ in 0..passes {
                            for i in 0..share {
                                let index = if hot { t } else { t + i * threads };
                                if generic {
                                    quant::matmul_columns_generic(
                                        &readers[index],
                                        acts,
                                        0,
                                        kind.rows as usize,
                                        &mut out,
                                    );
                                } else {
                                    quant::matmul_columns(
                                        &readers[index],
                                        acts,
                                        0,
                                        kind.rows as usize,
                                        &mut out,
                                    );
                                }
                                sink += out[0];
                            }
                        }
                        std::hint::black_box(sink);
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
            let wall = start.elapsed().as_secs_f64();
            stop.store(true, Ordering::Relaxed);
            for spinner in spinning {
                spinner.join().unwrap();
            }
            wall
        })
    };
    // Microseconds one thread takes a matrix: the median and the best of
    // five timed runs after one warm-up.
    let measure = |kind: &Kind, threads: usize, generic: bool, spinners: usize, hot: bool| {
        run(kind, threads, generic, spinners, hot);
        let per_matrix = (pool / threads) as f64 * if hot { 12.0 } else { 6.0 };
        let mut micros: Vec<f64> = (0..5)
            .map(|_| run(kind, threads, generic, spinners, hot) * 1e6 / per_matrix)
            .collect();
        micros.sort_by(f64::total_cmp);
        (micros[2], micros[0])
    };

    println!(
        "s1 table: kernel | memory | threads | spinning | us per matrix per thread (median, best) | matrices per second in all"
    );
    // The cold numbers of the specialized kernels by thread count, for the summary.
    let mut cold = [[0.0_f64; 4]; 4];
    for (at, kind) in kinds.iter().enumerate() {
        for (generic, hot, threads, spinners) in [
            (false, false, 1, 0),
            (false, false, 2, 0),
            (false, false, 3, 0),
            (false, false, 2, 1),
            (false, true, 1, 0),
            (true, false, 1, 0),
        ] {
            let (median, best) = measure(kind, threads, generic, spinners, hot);
            println!(
                "s1 row: {} | {} | {} | {} | {} | {median:.1}, {best:.1} | {:.0}",
                kind.name,
                if hot { "hot" } else { "cold" },
                threads,
                spinners,
                if generic {
                    "generic decoder"
                } else {
                    "specialized"
                },
                threads as f64 * 1e6 / median
            );
            if !generic && !hot {
                let column = match (threads, spinners) {
                    (1, 0) => Some(0),
                    (2, 0) => Some(1),
                    (3, 0) => Some(2),
                    (2, 1) => Some(3),
                    _ => None,
                };
                if let Some(column) = column {
                    cold[at][column] = median / threads as f64;
                }
            }
        }
    }
    let after = throttled();
    println!(
        "s1 machine: cpu.stat during the run: {} throttled periods, {} us throttled",
        after.0 - throttled_before.0,
        after.1 - throttled_before.1
    );

    // An expert is its gate, its up and its down; the export's layers use
    // IQ2_S (34), IQ2_XXS (11) and IQ1_M (3) for gate and up.
    println!(
        "s1 summary: a routed expert's three matrices, the layers' mix of the export (34 IQ2_S, 11 IQ2_XXS, 3 IQ1_M of 48)"
    );
    for (column, label) in [
        "1 thread",
        "2 threads",
        "3 threads",
        "2 threads and a spinning one",
    ]
    .into_iter()
    .enumerate()
    {
        let (s, x, m, q) = (
            cold[0][column],
            cold[1][column],
            cold[2][column],
            cold[3][column],
        );
        let micros = (34.0 * (2.0 * s + q) + 11.0 * (2.0 * x + q) + 3.0 * (2.0 * m + q)) / 48.0;
        // A decode step on the Device takes 40 ms when every expert is resident.
        let experts = 40_000.0 / micros;
        println!(
            "s1 summary: {label}: {micros:.0} us an expert in all, {experts:.0} experts or {:.0} matrices in a 40 ms step, {:.0} % of the 311 matrices a step misses on one GPU with the 16 GiB tier",
            3.0 * experts,
            100.0 * 3.0 * experts / 311.0
        );
    }
}

#[test]
fn unavailable_features_and_scalar_caps_cannot_select_vector_kernels() {
    for flags in 0..8 {
        for cap in [None, Some("scalar"), Some("avx2"), Some("avx512")] {
            let selected = select_simd(cap, flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            assert_eq!(
                selected == SimdLevel::Avx2,
                flags == 7 && cap != Some("scalar")
            );
        }
    }
}

#[test]
fn executor_caps_both_pools_before_spawning_workers() {
    let limit = std::thread::available_parallelism().map_or(1, usize::from);
    let executor = NativeCpuExecutor::with_pools(true, true, usize::MAX, Some(usize::MAX));
    assert_eq!(executor.threads(), limit);
    assert!(executor.state.decode_pool.is_none());
    let single = NativeCpuExecutor::with_pools(true, true, 1, Some(usize::MAX));
    assert_eq!(single.state.pool_for(1).threads(), 1);
    assert!(single.state.decode_pool.is_none());
}

#[test]
fn long_prefill_uses_f32_across_panel_boundaries() {
    let weight = packed(PackedWeightFormat::Q4K, 269, 256, true, 81);
    let activations = activations(65, 256, 91);
    let expected = matmul(&activations, &weight.dequantize(), false, false).unwrap();
    let actual = state(true, 1).packed_matmul(&activations, &weight).unwrap();
    assert_close(&actual, &expected, "65 rows, 64-column panels and tail");
}

/// Whatever form a weight was in, writing it packed or as an expert table
/// leaves only the new one: a Kernel must not find the old values, nor the
/// Provider keep their bytes.
#[test]
fn a_weight_written_in_another_form_replaces_the_one_before() {
    let id = TensorResourceId::new("w");
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let blocks = packed(PackedWeightFormat::Q8_0, 4, 64, true, 311);
    let write_compact = || {
        let weight = compact_values(ENCODINGS[0], 320, 256, 91);
        executor.write_weight_tensor(id.clone(), weight).unwrap();
        assert!(executor.is_compact(&id));
    };
    write_compact();
    executor
        .write_packed_weight_tensor(id.clone(), blocks.clone())
        .unwrap();
    assert!(!executor.is_compact(&id));
    assert_eq!(
        executor.stored_weight_bytes(&id),
        Some(blocks.bytes().len() as u64)
    );

    write_compact();
    let table = ExpertTable::new(
        Arc::new(MemoryExperts {
            bytes: blocks.bytes().to_vec(),
            reads: Mutex::new(Vec::new()),
            hints: Mutex::new(Vec::new()),
        }),
        PackedWeightFormat::Q8_0,
        2,
        2,
        64,
    )
    .unwrap();
    executor.write_expert_table(id.clone(), table).unwrap();
    assert!(!executor.is_packed(&id));
}

/// Neither a compact KV store nor an id that holds nothing is a weight on the
/// native path either: the compact store's rows are not counted as weight
/// bytes, as on the Reference CPU path.
#[test]
fn the_native_cpu_reports_no_weight_bytes_for_a_compact_kv_store() {
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let id = TensorResourceId::new("store");
    let held = || ProviderExecutionApi::stored_weight_bytes(&executor, &id);
    assert_eq!(held(), None);
    assert!(
        executor
            .write_zeroed_kv_store(&id, &[4, 32], KvStorePrecision::Tq4, 32)
            .unwrap()
    );
    assert!(executor.inner.actual_allocation_bytes(&id).is_some());
    assert_eq!(held(), None);
}

/// A block whose largest magnitude is exactly 127 has scale 1, so each value
/// divides to itself: a value that is exactly `k + 0.5` is a tie and must
/// quantize to the even neighbour, as the format's reference quantizer does.
#[cfg(target_arch = "x86_64")]
#[test]
fn quantize_q8k_rounds_ties_to_the_even_neighbour() {
    let mut block = [0.0_f32; 256];
    block[0] = 127.0;
    // Ties: 2.5 -> 2 (even below), 3.5 -> 4 (even above), and the negative pair.
    block[1] = 2.5;
    block[2] = 3.5;
    block[3] = -2.5;
    block[4] = -3.5;
    let (values, scales) = quant::quantize_q8k(&block, 256);
    assert_eq!(scales, vec![1.0]);
    assert_eq!(values[0], 127);
    assert_eq!(values[1], 2, "2.5 rounds to the even 2");
    assert_eq!(values[2], 4, "3.5 rounds to the even 4");
    assert_eq!(values[3], -2, "-2.5 rounds to the even -2");
    assert_eq!(values[4], -4, "-3.5 rounds to the even -4");
}
