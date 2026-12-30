//! `rope-by-row` and `attention-by-row` (`decode-sessions-in-one-pass`)
//! against the lone step of each session and against the Reference CPU.

use super::tests::assert_close;
use super::*;
use magnetar_core::operator::OperatorAttributeValue as Value;
use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};

type Attributes = BTreeMap<String, Value>;

fn attributes(values: &[(&str, Value)]) -> Attributes {
    values
        .iter()
        .map(|(name, value)| (name.to_string(), value.clone()))
        .collect()
}

fn varied(shape: &[u64], seed: u64) -> HostTensor {
    let data: Vec<f32> = (0..shape.iter().product::<u64>())
        .map(|index| ((index * 7919 + seed * 104_729) % 2003) as f32 / 1000.0 - 1.0)
        .collect();
    HostTensor::new(shape.to_vec(), data).unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn write(executor: &ReferenceCpuExecutor, id: &str, tensor: &HostTensor) {
    executor.write_tensor(TensorResourceId::new(id), tensor.clone());
}

fn read(executor: &ReferenceCpuExecutor, id: &str) -> HostTensor {
    executor.read_tensor(&TensorResourceId::new(id)).unwrap()
}

fn resource(id: &str, shape: &[u64]) -> KernelResource {
    KernelResource::new(
        TensorResourceDescriptor::new(
            TensorResourceId::new(id),
            TensorDescriptor::materialized(
                ShapeDescriptor::new(shape.to_vec()),
                DTypeDescriptor::portable(ComputeDType::Float32),
            ),
            ResourceAffinity::new(FallbackClass::Transparent),
        ),
        KernelMemoryClass::Host,
    )
}

/// Dispatches `kernel` as the Runtime does, the advertisement and the catalog
/// checking the invocation first. Each input is declared with the shape the
/// executor holds it in; a resource it does not hold as a `[4, KV_WIDTH]`
/// store.
fn run(
    executor: &ReferenceCpuExecutor,
    kernel: &str,
    inputs: &[&str],
    output: (&str, &[u64]),
    attributes: &Attributes,
) -> Result<(), KernelError> {
    let (advertisement, mut invocation) = prepared(executor, kernel, inputs, output, attributes);
    if advertisement.workspace.required {
        let mut memory = MemoryManager::default();
        let workspace = executor.allocate_workspace(&mut memory, 4096).unwrap();
        invocation = invocation.with_workspace(workspace);
    }
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let result = executor.execute_invocation(&advertisement, operator, &invocation);
    result.error.map_or(Ok(()), Err)
}

/// The invocation that [`run`] dispatches.
fn prepared(
    executor: &ReferenceCpuExecutor,
    kernel: &str,
    inputs: &[&str],
    output: (&str, &[u64]),
    attributes: &Attributes,
) -> (KernelAdvertisement, KernelInvocation) {
    let advertisement = native_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.id.name == kernel)
        .unwrap();
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("by-row"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_output(resource(output.0, output.1))
    .with_attributes(attributes.clone());
    for &id in inputs {
        let shape = executor
            .storage
            .lock()
            .unwrap()
            .get(&TensorResourceId::new(id))
            .map_or(vec![4, KV_WIDTH], StoredTensor::shape);
        invocation = invocation.with_input(resource(id, &shape));
    }
    (advertisement, invocation)
}

/// Both executors of this crate, the native one with its one-row pool.
fn executors(threads: usize) -> [(Option<NativeCpuExecutor>, &'static str); 2] {
    [
        (None, "Reference CPU"),
        (
            Some(NativeCpuExecutor::with_pools(true, true, threads, Some(1))),
            "native",
        ),
    ]
}

fn rope_forms() -> [Vec<(&'static str, Value)>; 4] {
    let text = |value: &str| Value::String(value.into());
    [
        vec![],
        vec![("rotation_pairing", text("half_split"))],
        vec![
            ("partial_rotary_factor", Value::Float(0.5)),
            ("scale", Value::Float(0.5)),
        ],
        vec![
            ("frequency_scaling", text("yarn")),
            ("frequency_scaling_factor", Value::Float(4.0)),
            ("original_context_length", Value::Integer(64)),
            ("beta_fast", Value::Float(32.0)),
            ("beta_slow", Value::Float(1.0)),
            ("attention_factor", Value::Float(1.1)),
            ("truncate", Value::Boolean(false)),
        ],
    ]
}

#[test]
fn each_rope_row_has_the_bits_of_its_own_step() {
    let positions = [5_u64, 0, 1023];
    let (rows, width) = (positions.len() as u64, 3 * 8_u64);
    let input = varied(&[rows, width], 1);
    let at = HostTensor::new([rows], positions.map(|position| position as f32).to_vec()).unwrap();
    for (native, name) in executors(4) {
        let reference = ReferenceCpuExecutor::new();
        let executor = native
            .as_ref()
            .map_or(&reference, NativeCpuExecutor::reference);
        write(executor, "x", &input);
        write(executor, "positions", &at);
        for form in rope_forms() {
            let mut form = attributes(&form);
            form.insert("base".into(), Value::Float(10_000.0));
            form.insert("dimension".into(), Value::Integer(8));
            form.insert("head_count".into(), Value::Integer(3));
            let out = ("out", &[rows, width][..]);
            run(executor, "rope-by-row", &["x", "positions"], out, &form).unwrap();
            let turned = read(executor, "out");
            for (row, position) in positions.into_iter().enumerate() {
                let range = row * width as usize..(row + 1) * width as usize;
                let alone =
                    HostTensor::new([1, width], input.data[range.clone()].to_vec()).unwrap();
                write(executor, "alone", &alone);
                let mut lone = form.clone();
                lone.insert("position_offset".into(), Value::Integer(position as i64));
                let out = ("alone-out", &[1, width][..]);
                run(executor, "rope", &["alone"], out, &lone).unwrap();
                assert_eq!(
                    bits(&turned.data[range]),
                    bits(&read(executor, "alone-out").data),
                    "{name}, row {row}, {form:?}"
                );
            }
        }
    }
}

/// The sessions of one pass: the rows each holds and its stores' capacity.
const SESSIONS: [(u64, u64); 5] = [(0, 1), (3, 9), (8, 9), (1, 4), (21, 40)];
const HEADS: u64 = 4;
const KV_HEADS: u64 = 2;
// Not a multiple of the eight lanes of `dot`.
const DIM: u64 = 12;
const KV_WIDTH: u64 = KV_HEADS * DIM;
const Q_WIDTH: u64 = HEADS * DIM;

fn attention_attributes() -> Attributes {
    attributes(&[
        ("head_count", Value::Integer(HEADS as i64)),
        ("kv_head_count", Value::Integer(KV_HEADS as i64)),
        ("head_dimension", Value::Integer(DIM as i64)),
    ])
}

struct Pass {
    q: HostTensor,
    k: HostTensor,
    v: HostTensor,
    /// The K then the V store of each row, before the pass.
    stores: Vec<(String, HostTensor)>,
}

impl Pass {
    /// Writes `sessions`' rows and stores into `executor`; the invocation's
    /// inputs in order.
    fn new(executor: &ReferenceCpuExecutor, sessions: &[(u64, u64)]) -> (Self, Vec<String>) {
        let rows = sessions.len() as u64;
        let pass = Self {
            q: varied(&[rows, Q_WIDTH], 1),
            k: varied(&[rows, KV_WIDTH], 2),
            v: varied(&[rows, KV_WIDTH], 3),
            stores: sessions
                .iter()
                .enumerate()
                .flat_map(|(row, &(_, capacity))| {
                    ["k", "v"].into_iter().enumerate().map(move |(at, kind)| {
                        let seed = 4 + (2 * row + at) as u64;
                        (format!("{kind}{row}"), varied(&[capacity, KV_WIDTH], seed))
                    })
                })
                .collect(),
        };
        let held: Vec<f32> = sessions.iter().map(|&(held, _)| held as f32).collect();
        write(executor, "q", &pass.q);
        write(executor, "k", &pass.k);
        write(executor, "v", &pass.v);
        write(executor, "held", &HostTensor::new([rows], held).unwrap());
        for (id, store) in &pass.stores {
            write(executor, id, store);
        }
        let inputs = ["q", "k", "v", "held"]
            .into_iter()
            .map(String::from)
            .chain(pass.stores.iter().map(|(id, _)| id.clone()))
            .collect();
        (pass, inputs)
    }

    /// Runs the lone decode step of row `row` over copies of its stores, as
    /// the Runtime does: `kv-write`, then `attention` over the rows held.
    fn alone(
        &self,
        executor: &ReferenceCpuExecutor,
        row: usize,
        held: u64,
        extra: &[(&str, Value)],
    ) -> HostTensor {
        let range = |tensor: &HostTensor| {
            let width = tensor.shape[1];
            let start = row * width as usize;
            HostTensor::new([1, width], tensor.data[start..][..width as usize].to_vec()).unwrap()
        };
        for (at, rows) in [&self.k, &self.v].into_iter().enumerate() {
            let store = &self.stores[2 * row + at].1;
            let id = ["alone-k", "alone-v"][at];
            write(executor, id, store);
            write(executor, "alone-row", &range(rows));
            run(
                executor,
                "kv-write",
                &[id, "alone-row"],
                (id, &store.shape),
                &attributes(&[("row_offset", Value::Integer(held as i64))]),
            )
            .unwrap();
        }
        write(executor, "alone-q", &range(&self.q));
        let mut lone = attention_attributes();
        lone.extend(attributes(extra));
        lone.insert("causal".into(), Value::Boolean(true));
        lone.insert("key_count".into(), Value::Integer(held as i64 + 1));
        run(
            executor,
            "attention",
            &["alone-q", "alone-k", "alone-v"],
            ("alone-out", &[1, Q_WIDTH]),
            &lone,
        )
        .unwrap();
        read(executor, "alone-out")
    }
}

fn attention_forms() -> [Vec<(&'static str, Value)>; 4] {
    [
        vec![],
        vec![("window_size", Value::Integer(1))],
        vec![("window_size", Value::Integer(4))],
        vec![("scale", Value::Float(0.3))],
    ]
}

/// Every row, at its own position over its own stores, has the output and
/// store bits of its session's own step, and agrees with the Reference CPU.
#[test]
fn each_attention_row_has_the_bits_of_its_own_step() {
    // More rows than threads, up to the most a pass takes.
    let most: Vec<(u64, u64)> = (0..16).map(|row| (row % 7, 8)).collect();
    for sessions in [&SESSIONS[..], &SESSIONS[..1], &most] {
        for threads in [1, 4] {
            for (native, name) in executors(threads) {
                let reference = ReferenceCpuExecutor::new();
                let executor = native
                    .as_ref()
                    .map_or(&reference, NativeCpuExecutor::reference);
                for form in attention_forms() {
                    let (pass, inputs) = Pass::new(executor, sessions);
                    let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                    let mut by_row = attention_attributes();
                    by_row.extend(attributes(&form));
                    let rows = sessions.len() as u64;
                    let out = ("out", &[rows, Q_WIDTH][..]);
                    run(executor, "attention-by-row", &inputs, out, &by_row).unwrap();
                    let attended = read(executor, "out");

                    let oracle = ReferenceCpuExecutor::new();
                    Pass::new(&oracle, sessions);
                    run(&oracle, "attention-by-row", &inputs, out, &by_row).unwrap();
                    assert_close(&attended, &read(&oracle, "out"), name);

                    for (row, &(held, _)) in sessions.iter().enumerate() {
                        let what = format!("{name}, {threads} threads, row {row}, {form:?}");
                        let alone = pass.alone(executor, row, held, &form);
                        let width = Q_WIDTH as usize;
                        assert_eq!(
                            bits(&attended.data[row * width..][..width]),
                            bits(&alone.data),
                            "{what}"
                        );
                        for (at, alone) in ["alone-k", "alone-v"].into_iter().enumerate() {
                            assert_eq!(
                                bits(&read(executor, &pass.stores[2 * row + at].0).data),
                                bits(&read(executor, alone).data),
                                "{what}: {alone}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The positions, and the pass that reads them: Q rotated, then attended.
fn rotated_pass(stores: &[&str]) -> [(&'static str, Vec<String>, &'static str, Attributes); 2] {
    let names = |names: &[&str]| {
        names
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>()
    };
    let rope = attributes(&[
        ("base", Value::Float(10_000.0)),
        ("dimension", Value::Integer(DIM as i64)),
        ("head_count", Value::Integer(HEADS as i64)),
    ]);
    let attend = [&["rotated", "k", "v", "held"], stores].concat();
    [
        ("rope-by-row", names(&["q", "held"]), "rotated", rope),
        (
            "attention-by-row",
            names(&attend),
            "out",
            attention_attributes(),
        ),
    ]
}

/// A pass captured over the stores of some sessions is replayed over those of
/// others, no larger, each at its own position: every bit is the one of the
/// pass run on them, and the captured stores are left alone.
#[test]
fn a_captured_pass_is_replayed_over_the_stores_of_other_sessions() {
    use magnetar_provider_api::{StepCaptureRequest, StepReplayError};
    let id = |name: &str| TensorResourceId::new(name);
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let out_shape = [2, Q_WIDTH];
    for threads in [1, 4] {
        let executor = NativeCpuExecutor::with_pools(true, true, threads, Some(1));
        assert!(executor.replays_on_other_stores());
        let reference = executor.reference();
        Pass::new(reference, &[(6, 9), (1, 5)]);
        let mut memory = MemoryManager::default();
        executor
            .begin_step_capture(&StepCaptureRequest {
                advancing_attributes: vec!["row_offset".into()],
            })
            .unwrap();
        for (kernel, inputs, output, form) in rotated_pass(&["k0", "v0", "k1", "v1"]) {
            let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let output = (output, &out_shape[..]);
            let (advertisement, mut invocation) =
                prepared(reference, kernel, &inputs, output, &form);
            if advertisement.workspace.required {
                let workspace = reference.allocate_workspace(&mut memory, 4096).unwrap();
                invocation = invocation.with_workspace(workspace);
            }
            let operator = catalog.get(&advertisement.implemented_operator).unwrap();
            let handle = executor
                .submit_kernel(&advertisement, operator, &invocation, &mut memory)
                .unwrap();
            executor.complete_kernel(&handle).unwrap();
        }
        let capture = executor.end_step_capture().unwrap();
        let captured = ["k0", "v0", "k1", "v1"].map(|store| read(reference, store));

        // Two others, with 5 and 4 rows, one of them at the start; the same
        // stores and rows for the pass run directly.
        let oracle = NativeCpuExecutor::with_pools(true, true, threads, Some(1));
        for executor in [reference, oracle.reference()] {
            for (seed, (store, rows)) in [("ka", 5), ("va", 5), ("kb", 4), ("vb", 4)]
                .into_iter()
                .enumerate()
            {
                write(
                    executor,
                    store,
                    &varied(&[rows, KV_WIDTH], 40 + seed as u64),
                );
            }
            for (seed, (rows, width)) in [("q", Q_WIDTH), ("k", KV_WIDTH), ("v", KV_WIDTH)]
                .into_iter()
                .enumerate()
            {
                write(executor, rows, &varied(&[2, width], 50 + seed as u64));
            }
        }
        let at = |positions: [f32; 2]| HostTensor::new([2], positions.to_vec()).unwrap();
        let others = |first: [&str; 2], second: [&str; 2]| {
            let captured = ["k0", "v0", "k1", "v1"].map(id);
            let instead = [first, second].concat();
            captured
                .into_iter()
                .zip(instead.into_iter().map(id))
                .collect::<Vec<_>>()
        };
        for (positions, first, second) in [
            ([4.0, 0.0], ["ka", "va"], ["kb", "vb"]),
            ([1.0, 3.0], ["kb", "vb"], ["ka", "va"]),
        ] {
            let stores = others(first, second);
            executor
                .replay_step_on(&capture, vec![(id("held"), at(positions))], &stores)
                .unwrap();
            write(oracle.reference(), "held", &at(positions));
            for (kernel, inputs, output, form) in rotated_pass(&[first, second].concat()) {
                let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                let output = (output, &out_shape[..]);
                run(oracle.reference(), kernel, &inputs, output, &form).unwrap();
            }
            for tensor in ["out", "ka", "va", "kb", "vb"] {
                let (got, want) = (read(reference, tensor), read(oracle.reference(), tensor));
                assert_eq!(
                    bits(&got.data),
                    bits(&want.data),
                    "{tensor} at {positions:?}"
                );
            }
        }
        for (store, before) in ["k0", "v0", "k1", "v1"].into_iter().zip(&captured) {
            assert_eq!(
                bits(&read(reference, store).data),
                bits(&before.data),
                "{store}"
            );
        }

        // What does not fit runs nothing.
        let before = ["held", "out", "ka", "k1"].map(|tensor| read(reference, tensor));
        let refused = |positions: [f32; 2], stores: &[(TensorResourceId, TensorResourceId)]| {
            let inputs = vec![(id("held"), at(positions))];
            let refusal = executor.replay_step_on(&capture, inputs, stores);
            assert!(
                matches!(refusal, Err(StepReplayError::Invalidated { .. })),
                "{refusal:?}"
            );
        };
        refused([5.0, 0.0], &others(["ka", "va"], ["kb", "vb"]));
        refused([0.0, 0.0], &others(["ka", "va"], ["k0", "v0"]));
        refused([0.0, 0.0], &others(["ka", "va"], ["ka", "va"]));
        for (store, precision) in [
            ("k-rounded", KvStorePrecision::Bf16),
            ("k-compact", KvStorePrecision::Tq4),
        ] {
            let head = if precision.is_turboquant() { 8 } else { DIM };
            let shape = [4, KV_WIDTH];
            assert!(reference.write_zeroed_kv_store(&id(store), &shape, precision, head));
        }
        refused([0.0, 0.0], &others(["k-rounded", "va"], ["kb", "vb"]));
        refused([0.0, 0.0], &others(["k-compact", "va"], ["kb", "vb"]));
        for (tensor, before) in ["held", "out", "ka", "k1"].into_iter().zip(&before) {
            assert_eq!(
                bits(&read(reference, tensor).data),
                bits(&before.data),
                "{tensor}"
            );
        }
        // The captured stores again, at other positions.
        executor
            .replay_step(&capture, 0, vec![(id("held"), at([0.0, 2.0]))])
            .unwrap();
        executor.release_step_capture(&capture);
        let gone = executor.replay_step_on(&capture, vec![], &[]);
        assert!(matches!(gone, Err(StepReplayError::Invalidated { .. })));
    }
}

/// A refused invocation changes no store, whichever row is at fault.
#[test]
fn a_refused_attention_by_row_leaves_every_store_unchanged() {
    const THREE: [(u64, u64); 3] = [(1, 4), (2, 4), (3, 4)];
    fn zeroed(executor: &ReferenceCpuExecutor, id: &str, precision: KvStorePrecision, head: u64) {
        let id = TensorResourceId::new(id);
        assert!(executor.write_zeroed_kv_store(&id, &[4, KV_WIDTH], precision, head));
    }
    type Change = fn(&ReferenceCpuExecutor, &mut Vec<String>);
    fn held(executor: &ReferenceCpuExecutor, values: [f32; 3]) {
        let held = HostTensor::new([3], values.to_vec()).unwrap();
        write(executor, "held", &held);
    }
    let cases: [(&str, &str, Change); 16] = [
        ("full store", "hold 4 rows of 4", |e, _| {
            held(e, [1.0, 2.0, 4.0])
        }),
        ("past the room", "hold 9 rows of 4", |e, _| {
            held(e, [1.0, 2.0, 9.0])
        }),
        ("half a position", "not a row position", |e, _| {
            held(e, [1.0, 2.0, 0.5])
        }),
        ("negative position", "not a row position", |e, _| {
            held(e, [1.0, 2.0, -1.0])
        }),
        ("no position", "not a row position", |e, _| {
            held(e, [1.0, 2.0, f32::NAN])
        }),
        ("position too far", "not a row position", |e, _| {
            held(e, [1.0, 2.0, 16_777_216.0])
        }),
        ("too few positions", "expects", |e, _| {
            write(e, "held", &HostTensor::new([2], vec![1.0, 2.0]).unwrap());
        }),
        ("rows share a store", "share a store", |_, inputs| {
            inputs[8] = "k0".into()
        }),
        ("K is V", "share a store", |_, inputs| {
            inputs[9] = "k2".into()
        }),
        ("stores are operands", "distinct", |_, inputs| {
            inputs[8] = "v".into();
            inputs[9] = "k".into();
        }),
        ("one store short", "takes 6 stores, not 5", |_, inputs| {
            inputs.pop();
        }),
        ("one store more", "takes 6 stores, not 7", |e, inputs| {
            write(e, "extra", &varied(&[4, KV_WIDTH], 30));
            inputs.push("extra".into());
        }),
        ("a narrow store", "not two", |e, _| {
            write(e, "v2", &varied(&[4, DIM], 9))
        }),
        ("no such store", "not an f32 KV store", |_, inputs| {
            inputs[9] = "nothing".into()
        }),
        ("block-codec store", "not an f32 KV store", |e, _| {
            zeroed(e, "v2", KvStorePrecision::Bf16, DIM);
        }),
        ("compact store", "not an f32 KV store", |e, _| {
            zeroed(e, "v2", KvStorePrecision::Tq4, 8);
        }),
    ];
    for (native, name) in executors(2) {
        let reference = ReferenceCpuExecutor::new();
        let executor = native
            .as_ref()
            .map_or(&reference, NativeCpuExecutor::reference);
        for (case, reason, change) in cases {
            let (pass, mut inputs) = Pass::new(executor, &THREE);
            change(executor, &mut inputs);
            let stored = |id: &String| {
                executor
                    .read_tensor(&TensorResourceId::new(id.as_str()))
                    .map(|tensor| bits(&tensor.data))
            };
            let ids: Vec<&String> = pass.stores.iter().map(|(id, _)| id).collect();
            let before: Vec<_> = ids.iter().map(|id| stored(id)).collect();
            let given: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let out = ("out", &[3, Q_WIDTH][..]);
            let result = run(
                executor,
                "attention-by-row",
                &given,
                out,
                &attention_attributes(),
            );
            let error = format!("{:?}", result.expect_err(case));
            assert!(error.contains(reason), "{name}, {case}: {error}");
            for (id, before) in ids.iter().zip(before) {
                assert!(stored(id) == before, "{name}, {case}: '{id}' changed");
            }
        }
        // The output may not name a store either.
        let (pass, inputs) = Pass::new(executor, &THREE);
        let given: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let out = ("v2", &[3, Q_WIDTH][..]);
        let result = run(
            executor,
            "attention-by-row",
            &given,
            out,
            &attention_attributes(),
        );
        assert!(format!("{result:?}").contains("distinct"), "{result:?}");
        for (id, store) in &pass.stores {
            assert_eq!(&read(executor, id), store, "{name}: '{id}' changed");
        }
    }
}

#[test]
fn rope_by_row_refuses_what_is_not_a_position_per_row() {
    let executor = NativeCpuExecutor::with_settings(true, true, 1);
    let executor = executor.reference();
    write(executor, "x", &varied(&[2, 8], 1));
    let form = attributes(&[
        ("base", Value::Float(10_000.0)),
        ("dimension", Value::Integer(8)),
    ]);
    for positions in [
        &[1.0][..],
        &[1.0, 2.0, 3.0],
        &[1.0, 0.5],
        &[1.0, -1.0],
        &[1.0, 16_777_216.0],
    ] {
        let rows = positions.len() as u64;
        write(
            executor,
            "positions",
            &HostTensor::new([rows], positions.to_vec()).unwrap(),
        );
        let out = ("out", &[2, 8][..]);
        let result = run(executor, "rope-by-row", &["x", "positions"], out, &form);
        assert!(result.is_err(), "{positions:?}");
        assert_eq!(executor.read_tensor(&TensorResourceId::new("out")), None);
    }
}

/// The Runtime shares a pass only where both operators are advertised, with
/// every feature its attributes need.
#[test]
fn both_by_row_operators_are_advertised_with_the_features_of_rope() {
    let advertisements = native_cpu_kernel_advertisements();
    let features = |name: &str| {
        advertisements
            .iter()
            .find(|advertisement| advertisement.id.name == name)
            .map(|advertisement| advertisement.id.features.clone())
    };
    assert_eq!(features("rope-by-row"), features("rope"));
    assert!(features("attention-by-row").is_some());

    let without = ReferenceCpuProvider::with_features(ReferenceCpuFeatureFlags {
        attention: false,
        rope: false,
        ..ReferenceCpuFeatureFlags::baseline()
    });
    assert!(
        without
            .kernel_advertisements()
            .iter()
            .all(|advertisement| !advertisement.id.name.starts_with("rope")
                && !advertisement.id.name.starts_with("attention"))
    );
}
