//! Unit tests for the Reference CPU numeric kernels.
//!
//! Kept in its own file so coverage tooling classifies it as test source
//! rather than Runtime implementation source.
//!
//! `matmul` and `attention` were restructured for the sake of allocation and
//! cache behaviour. This Provider is the oracle other Providers are validated
//! against, so "faster" is only acceptable if it is also *bit-identical*.
//! These tests compare each kernel against the straightforward form it
//! replaced and require exact equality, not approximate.

use super::*;

#[test]
fn gated_delta_mixer_invocation_checks_outputs_and_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "gated-delta-mixer")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let shapes = [
        vec![1, 1],
        vec![3, 1],
        vec![1, 1, 1],
        vec![3, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![3, 1],
        vec![1],
        vec![1],
        vec![1],
        vec![1, 1],
        vec![1],
    ];
    let values = [
        vec![1.0],
        vec![0.0; 3],
        vec![0.0],
        vec![1.0; 3],
        vec![1.0],
        vec![0.0],
        vec![0.0],
        vec![1.0; 3],
        vec![0.0],
        vec![0.0],
        vec![1.0],
        vec![1.0],
        vec![1.0],
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("gated-delta-mixer"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (index, (shape, values)) in shapes.iter().zip(values).enumerate() {
        let name = format!("input{index}");
        executor.write_tensor(
            TensorResourceId::new(&name),
            HostTensor::new(shape.clone(), values).unwrap(),
        );
        invocation = invocation.with_input(resource(&name, shape.clone()));
    }
    for (name, shape) in [
        ("out", vec![1, 1]),
        ("conv", vec![3, 1]),
        ("state", vec![1, 1, 1]),
    ] {
        invocation = invocation.with_output(resource(name, shape));
    }
    invocation = invocation.with_attributes(BTreeMap::from([
        ("key_heads".into(), OperatorAttributeValue::Integer(1)),
        ("value_heads".into(), OperatorAttributeValue::Integer(1)),
        ("key_dim".into(), OperatorAttributeValue::Integer(1)),
        ("value_dim".into(), OperatorAttributeValue::Integer(1)),
        ("conv_kernel".into(), OperatorAttributeValue::Integer(1)),
        ("epsilon".into(), OperatorAttributeValue::Float(1e-6)),
    ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 3);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert!((read("out")[0] - 0.731_055_86).abs() < 1e-6);
    assert!((read("state")[0] - 0.365_528_94).abs() < 1e-6);
    assert_eq!(read("conv"), vec![1.0; 3]);
    let mut aliased = invocation.clone();
    aliased.outputs[1] = resource("input1", shapes[1].clone());
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("input1"), vec![0.0; 3]);
}

#[test]
fn geodesic_residual_provider_matches_pinned_pytorch_reference() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "geodesic-residual")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let inputs = [
        (
            "x",
            HostTensor::new([1, 4], vec![1.0, -2.0, 0.5, 4.0]).unwrap(),
        ),
        (
            "g",
            HostTensor::new([1, 4], vec![0.7, 1.2, -1.0, 0.3]).unwrap(),
        ),
        ("scale", HostTensor::new([1], vec![1.2]).unwrap()),
        ("bias", HostTensor::new([1], vec![0.04]).unwrap()),
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("geodesic"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, tensor) in inputs {
        invocation = invocation.with_input(resource(name, tensor.shape.clone()));
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    invocation = invocation
        .with_output(resource("out", vec![1, 4]))
        .with_attributes(BTreeMap::from([(
            "layer_index".into(),
            OperatorAttributeValue::Integer(0),
        )]));
    assert_eq!(
        executor
            .execute_invocation(advertisement, operator, &invocation)
            .status,
        KernelResultStatus::Succeeded
    );
    let actual = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
    let expected = [1.8208141, -0.37730992, -0.7845274, 4.1444893];
    for (actual, expected) in actual.data.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn sigmoid_moe_provider_matches_transformers_grouped_router() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "moe-experts")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let inputs = [
        ("h", HostTensor::new([1, 1], vec![1.0]).unwrap()),
        (
            "logits",
            HostTensor::new([1, 8], vec![2.0, -1.0, 0.2, -2.0, 1.0, 0.1, -1.0, 0.4]).unwrap(),
        ),
        ("gate", HostTensor::new([1, 8], vec![1.0; 8]).unwrap()),
        ("up", HostTensor::new([1, 8], vec![1.0; 8]).unwrap()),
        (
            "down",
            HostTensor::new([1, 8], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap(),
        ),
        (
            "bias",
            HostTensor::new([8], vec![-0.9, 0.4, 0.0, 0.0, 0.0, 0.3, 0.1, 0.2]).unwrap(),
        ),
        (
            "scale",
            HostTensor::new([8], vec![1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.5]).unwrap(),
        ),
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("sigmoid-moe"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, tensor) in inputs {
        invocation = invocation.with_input(resource(name, tensor.shape.clone()));
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    invocation = invocation
        .with_output(resource("out", vec![1, 1]))
        .with_attributes(BTreeMap::from([
            ("experts".into(), OperatorAttributeValue::Integer(8)),
            ("top_k".into(), OperatorAttributeValue::Integer(2)),
            (
                "routing_scoring".into(),
                OperatorAttributeValue::String("sigmoid".into()),
            ),
            (
                "routing_normalization".into(),
                OperatorAttributeValue::String("always".into()),
            ),
            ("routing_scale".into(), OperatorAttributeValue::Float(2.45)),
            (
                "routing_group_count".into(),
                OperatorAttributeValue::Integer(2),
            ),
            (
                "routing_group_selected".into(),
                OperatorAttributeValue::Integer(1),
            ),
        ]));
    assert_eq!(
        executor
            .execute_invocation(advertisement, operator, &invocation)
            .status,
        KernelResultStatus::Succeeded
    );
    let actual = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
    let expected =
        (1.0 / (1.0 + (-1.0_f32).exp())) * (6.0 * 2.0 * 1.144_644_5 + 8.0 * 0.5 * 1.305_355_7);
    assert!((actual.data[0] - expected).abs() < 1e-5);
}

#[test]
fn ungated_relu_squared_moe_matches_pytorch_and_supports_optional_scale() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "moe-experts")
        .unwrap();
    assert!(advertisement.id.features.contains(MOE_RELU_SQUARED_FEATURE));
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    for with_scale in [false, true] {
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new("relu2-moe"),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        );
        let mut inputs = vec![
            ("h", HostTensor::new([1, 1], vec![2.0]).unwrap()),
            ("logits", HostTensor::new([1, 2], vec![0.4, -0.3]).unwrap()),
            ("in", HostTensor::new([1, 2], vec![-3.0, 2.0]).unwrap()),
            ("down", HostTensor::new([1, 2], vec![7.0, 3.0]).unwrap()),
            ("bias", HostTensor::new([2], vec![-0.5, 0.4]).unwrap()),
        ];
        if with_scale {
            inputs.push(("scale", HostTensor::new([2], vec![1.0, 0.5]).unwrap()));
        }
        for (name, tensor) in inputs {
            invocation = invocation.with_input(resource(name, tensor.shape.clone()));
            executor.write_tensor(TensorResourceId::new(name), tensor);
        }
        invocation = invocation
            .with_output(resource("out", vec![1, 1]))
            .with_attributes(BTreeMap::from([
                ("experts".into(), OperatorAttributeValue::Integer(2)),
                ("top_k".into(), OperatorAttributeValue::Integer(1)),
                (
                    "activation".into(),
                    OperatorAttributeValue::String("relu_squared".into()),
                ),
                (
                    "routing_scoring".into(),
                    OperatorAttributeValue::String("sigmoid".into()),
                ),
                (
                    "routing_normalization".into(),
                    OperatorAttributeValue::String("multiple".into()),
                ),
                ("routing_scale".into(), OperatorAttributeValue::Float(2.45)),
            ]));
        assert_eq!(
            executor
                .execute_invocation(advertisement, operator, &invocation)
                .status,
            KernelResultStatus::Succeeded
        );
        let actual = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
        // Independently evaluated in PyTorch, including non-normalized top-1.
        let expected = if with_scale { 25.022_781 } else { 50.045_563 };
        assert!((actual.data[0] - expected).abs() < 1e-5);
    }
    let activation = advertisements
        .iter()
        .find(|item| item.id.name == "activation")
        .unwrap();
    assert!(
        activation
            .id
            .features
            .contains(ACTIVATION_RELU_SQUARED_FEATURE)
    );
    let operator = catalog.get(&activation.implemented_operator).unwrap();
    executor.write_tensor(
        TensorResourceId::new("activation.in"),
        HostTensor::new([3], vec![-2.0, 0.5, 3.0]).unwrap(),
    );
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("relu2-activation"),
        activation.implemented_operator.clone(),
        activation.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("activation.in", vec![3]))
    .with_output(resource("activation.out", vec![3]))
    .with_attributes(BTreeMap::from([(
        "kind".into(),
        OperatorAttributeValue::String("relu_squared".into()),
    )]));
    assert_eq!(
        executor
            .execute_invocation(activation, operator, &invocation)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("activation.out"))
            .unwrap()
            .data,
        vec![0.0, 0.25, 9.0]
    );
}

#[test]
fn encoder_attention_respects_bidirectional_window_and_padding() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "encoder-attention")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("encoder"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, tensor) in [
        ("q", HostTensor::new([3, 2], vec![0.0; 6]).unwrap()),
        ("k", HostTensor::new([3, 2], vec![0.0; 6]).unwrap()),
        (
            "v",
            HostTensor::new([3, 2], vec![1.0, 2.0, 3.0, 4.0, 90.0, 90.0]).unwrap(),
        ),
        ("mask", HostTensor::new([3], vec![1.0, 1.0, 0.0]).unwrap()),
    ] {
        invocation = invocation.with_input(resource(name, tensor.shape.clone()));
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    invocation = invocation
        .with_output(resource("out", vec![3, 2]))
        .with_attributes(BTreeMap::from([
            ("head_count".into(), OperatorAttributeValue::Integer(1)),
            ("head_dimension".into(), OperatorAttributeValue::Integer(2)),
            ("local_radius".into(), OperatorAttributeValue::Integer(1)),
        ]));
    assert_eq!(
        executor
            .execute_invocation(advertisement, operator, &invocation)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("out"))
            .unwrap()
            .data,
        vec![2.0, 3.0, 2.0, 3.0, 3.0, 4.0]
    );
}

#[test]
fn mamba2_invocation_returns_three_distinct_outputs_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "mamba2-mixer")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("mamba2"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, tensor) in [
        ("x", HostTensor::new([1, 1], vec![1.0]).unwrap()),
        ("conv_state", HostTensor::new([3, 1], vec![0.0; 3]).unwrap()),
        ("ssm_state", HostTensor::new([1, 1, 1], vec![0.0]).unwrap()),
        ("in_proj", HostTensor::new([1, 5], vec![1.0; 5]).unwrap()),
        ("conv", HostTensor::new([3, 1], vec![1.0; 3]).unwrap()),
        ("dt_bias", HostTensor::new([1], vec![0.0]).unwrap()),
        ("a_log", HostTensor::new([1], vec![0.0]).unwrap()),
        ("d", HostTensor::new([1], vec![1.0]).unwrap()),
        ("norm", HostTensor::new([1], vec![1.0]).unwrap()),
        ("out_proj", HostTensor::new([1, 1], vec![1.0]).unwrap()),
    ] {
        invocation = invocation.with_input(resource(name, tensor.shape.clone()));
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    invocation = invocation
        .with_output(resource("out", vec![1, 1]))
        .with_output(resource("next_conv", vec![3, 1]))
        .with_output(resource("next_ssm", vec![1, 1, 1]))
        .with_attributes(BTreeMap::from([
            ("heads".into(), OperatorAttributeValue::Integer(1)),
            ("head_dim".into(), OperatorAttributeValue::Integer(1)),
            ("groups".into(), OperatorAttributeValue::Integer(1)),
            ("state_dim".into(), OperatorAttributeValue::Integer(1)),
            ("conv_kernel".into(), OperatorAttributeValue::Integer(1)),
            ("epsilon".into(), OperatorAttributeValue::Float(1e-5)),
            ("dt_min".into(), OperatorAttributeValue::Float(0.0)),
            ("conv_bias".into(), OperatorAttributeValue::Boolean(false)),
            ("linear_bias".into(), OperatorAttributeValue::Boolean(false)),
        ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 3);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert!((read("out")[0] - 0.999_993_9).abs() < 2e-6);
    assert_eq!(read("next_conv"), vec![1.0; 3]);
    assert!((read("next_ssm")[0] - 0.701_868_3).abs() < 2e-6);
    let mut aliased = invocation.clone();
    aliased.outputs[2] = resource("ssm_state", vec![1, 1, 1]);
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("ssm_state"), vec![0.0]);
}

#[test]
fn mamba3_invocation_returns_five_outputs_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "mamba3-mimo")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let tensor = |shape: Vec<u64>, data: Vec<f32>| HostTensor::new(shape, data).unwrap();
    let inputs = [
        tensor(vec![1, 1, 1, 2], vec![1.0, 0.0]),
        tensor(vec![1, 1, 1, 2], vec![1.0, 0.0]),
        tensor(vec![1, 1, 1], vec![1.0]),
        tensor(vec![1, 1, 1], vec![1.0]),
        tensor(vec![1, 1], vec![-1.0]),
        tensor(vec![1, 1], vec![1.0]),
        tensor(vec![1, 1], vec![1.0]),
        tensor(vec![1, 1, 1], vec![0.0]),
        tensor(vec![1, 1], vec![0.0]),
        tensor(vec![1, 1, 2], vec![0.0, 0.0]),
        tensor(vec![1, 1, 2], vec![0.0, 0.0]),
        tensor(vec![1, 1], vec![0.0]),
        tensor(vec![1, 1, 2], vec![0.0, 0.0]),
        tensor(vec![1, 1, 2], vec![0.0, 0.0]),
        tensor(vec![1, 1, 1], vec![1.0]),
        tensor(vec![1, 1, 1], vec![1.0]),
        tensor(vec![1, 1, 1], vec![1.0]),
        tensor(vec![1], vec![0.0]),
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("mamba3"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (index, tensor) in inputs.into_iter().enumerate() {
        let name = format!("input{index}");
        invocation = invocation.with_input(resource(&name, tensor.shape.clone()));
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    for (name, shape) in [
        ("out", vec![1, 1, 1]),
        ("angle", vec![1, 1]),
        ("ssm", vec![1, 1, 2]),
        ("key", vec![1, 1, 2]),
        ("input_state", vec![1, 1]),
    ] {
        invocation = invocation.with_output(resource(name, shape));
    }
    invocation = invocation.with_attributes(BTreeMap::from([
        ("heads".into(), OperatorAttributeValue::Integer(1)),
        ("groups".into(), OperatorAttributeValue::Integer(1)),
        ("rank".into(), OperatorAttributeValue::Integer(1)),
        ("head_dim".into(), OperatorAttributeValue::Integer(1)),
        ("state_dim".into(), OperatorAttributeValue::Integer(2)),
        ("angles".into(), OperatorAttributeValue::Integer(1)),
    ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 5);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert!((read("out")[0] - 0.731_058_6).abs() < 1e-6);
    assert_eq!(read("ssm"), vec![1.0, 0.0]);
    assert_eq!(read("key"), vec![1.0, 0.0]);
    let mut aliased = invocation.clone();
    aliased.outputs[2] = resource("input9", vec![1, 1, 2]);
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("input9"), vec![0.0, 0.0]);
}

#[test]
fn mamba3_mixer_invocation_returns_states_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "mamba3-mixer")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let shapes = [
        vec![1, 1],
        vec![2, 1],
        vec![2, 1, 4],
        vec![1, 2, 4],
        vec![2, 1],
        vec![1, 10],
        vec![1, 9],
        vec![2],
        vec![4],
        vec![4],
        vec![1, 2, 4],
        vec![1, 2, 4],
        vec![1, 2, 1],
        vec![1, 2, 1],
        vec![1, 2, 1],
        vec![2],
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("mamba3-mixer"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (index, shape) in shapes.iter().enumerate() {
        let name = format!("input{index}");
        let count = shape.iter().product::<u64>() as usize;
        executor.write_tensor(
            TensorResourceId::new(&name),
            HostTensor::new(shape.clone(), vec![0.0; count]).unwrap(),
        );
        invocation = invocation.with_input(resource(&name, shape.clone()));
    }
    for (name, shape) in [
        ("out", vec![1, 2]),
        ("angle", vec![2, 1]),
        ("ssm", vec![2, 1, 4]),
        ("key", vec![1, 2, 4]),
        ("input_state", vec![2, 1]),
    ] {
        invocation = invocation.with_output(resource(name, shape));
    }
    invocation = invocation.with_attributes(BTreeMap::from([
        ("heads".into(), OperatorAttributeValue::Integer(2)),
        ("groups".into(), OperatorAttributeValue::Integer(1)),
        ("rank".into(), OperatorAttributeValue::Integer(1)),
        ("head_dim".into(), OperatorAttributeValue::Integer(1)),
        ("state_dim".into(), OperatorAttributeValue::Integer(4)),
        ("angles".into(), OperatorAttributeValue::Integer(1)),
        ("epsilon".into(), OperatorAttributeValue::Float(1e-6)),
        ("decay_floor".into(), OperatorAttributeValue::Float(1e-4)),
        (
            "zero_centered_norm".into(),
            OperatorAttributeValue::Boolean(true),
        ),
    ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 5);
    for name in ["out", "angle", "ssm", "key", "input_state"] {
        assert!(
            executor
                .read_tensor(&TensorResourceId::new(name))
                .unwrap()
                .data
                .iter()
                .all(|&v| v == 0.0)
        );
    }
    let mut aliased = invocation.clone();
    aliased.outputs[2] = resource("input2", shapes[2].clone());
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert!(
        executor
            .read_tensor(&TensorResourceId::new("input2"))
            .unwrap()
            .data
            .iter()
            .all(|&v| v == 0.0)
    );
}

#[test]
fn token_shift_keeps_raw_state_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "token-shift")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let inputs = [
        ("raw", vec![2, 1, 2], vec![2.0, 4.0, 6.0, 10.0]),
        ("gate", vec![2, 1], vec![0.0, 0.0]),
        ("start", vec![2], vec![1.0, 0.0]),
        ("previous", vec![1, 2], vec![100.0, 200.0]),
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("token-shift"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, shape, data) in inputs {
        invocation = invocation.with_input(resource(name, shape.clone()));
        executor.write_tensor(
            TensorResourceId::new(name),
            HostTensor::new(shape, data).unwrap(),
        );
    }
    invocation = invocation
        .with_output(resource("mixed", vec![2, 1, 2]))
        .with_output(resource("next", vec![1, 2]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 2);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert_eq!(read("mixed"), vec![2.0, 4.0, 4.0, 7.0]);
    assert_eq!(read("next"), vec![6.0, 10.0]);
    let mut aliased = invocation.clone();
    aliased.outputs[1] = resource("previous", vec![1, 2]);
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("previous"), vec![100.0, 200.0]);
}

#[test]
fn differential_attention_subtracts_noise_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "differential-attention")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let inputs = [
        ("query", vec![1, 3, 1], vec![1.0, 2.0, 3.0]),
        ("key", vec![1, 1, 1], vec![1.0]),
        ("value", vec![1, 1, 1], vec![2.0]),
        ("lambda", vec![1, 1], vec![0.0]),
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("differential-attention"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (name, shape, data) in inputs {
        invocation = invocation.with_input(resource(name, shape.clone()));
        executor.write_tensor(
            TensorResourceId::new(name),
            HostTensor::new(shape, data).unwrap(),
        );
    }
    invocation = invocation
        .with_output(resource("out", vec![1, 2, 1]))
        .with_attributes(BTreeMap::from([
            ("scale".into(), OperatorAttributeValue::Float(1.0)),
            ("softcap".into(), OperatorAttributeValue::Float(0.0)),
            ("window_left".into(), OperatorAttributeValue::Integer(0)),
            (
                "round_bfloat16".into(),
                OperatorAttributeValue::Boolean(false),
            ),
        ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert_eq!(read("out"), vec![1.0, 1.0]);
    let mut aliased = invocation.clone();
    aliased.outputs[0] = resource("query", vec![1, 2, 1]);
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("query"), vec![1.0, 2.0, 3.0]);
}

#[test]
fn projected_differential_attention_returns_states_and_rejects_aliasing() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "projected-differential-attention")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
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
    let shapes = [
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1, 1],
        vec![1, 1, 1],
        vec![1],
        vec![1, 2],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1, 1],
        vec![1],
        vec![1],
        vec![2],
    ];
    let mut invocation = KernelInvocation::new(
        KernelInvocationId::new("projected-differential-attention"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    );
    for (index, shape) in shapes.iter().enumerate() {
        let name = format!("input{index}");
        let mut data = vec![0.0; shape.iter().product::<u64>() as usize];
        if [0, 7, 8, 9].contains(&index) {
            data[0] = 1.0;
        }
        if index == 10 {
            data[0] = 2.0;
        }
        executor.write_tensor(
            TensorResourceId::new(&name),
            HostTensor::new(shape.clone(), data).unwrap(),
        );
        invocation = invocation.with_input(resource(&name, shape.clone()));
    }
    for (name, shape) in [
        ("out", vec![1, 1, 1]),
        ("raw-key", vec![1, 1]),
        ("raw-value", vec![1, 1]),
        ("keys", vec![1, 1, 1]),
        ("values", vec![1, 1, 1]),
    ] {
        invocation = invocation.with_output(resource(name, shape));
    }
    invocation = invocation.with_attributes(BTreeMap::from([
        ("query_heads".into(), OperatorAttributeValue::Integer(2)),
        ("kv_heads".into(), OperatorAttributeValue::Integer(1)),
        ("head_dim".into(), OperatorAttributeValue::Integer(1)),
        ("rank".into(), OperatorAttributeValue::Integer(1)),
        ("past_length".into(), OperatorAttributeValue::Integer(0)),
        ("epsilon".into(), OperatorAttributeValue::Float(1e-6)),
        (
            "zero_centered_norm".into(),
            OperatorAttributeValue::Boolean(true),
        ),
        ("scale".into(), OperatorAttributeValue::Float(1.0)),
        ("softcap".into(), OperatorAttributeValue::Float(0.0)),
        ("window_left".into(), OperatorAttributeValue::Integer(3)),
        (
            "round_bfloat16".into(),
            OperatorAttributeValue::Boolean(false),
        ),
    ]));
    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    assert_eq!(result.updated_resources.len(), 5);
    let read = |name| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    assert_eq!(read("out"), vec![1.0]);
    assert_eq!(read("raw-key"), vec![1.0]);
    assert_eq!(read("raw-value"), vec![2.0]);
    let mut aliased = invocation.clone();
    aliased.outputs[1] = resource("input1", vec![1, 1]);
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &aliased)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("input1"), vec![0.0]);
}

#[test]
fn encoder_affine_exact_gelu_and_slice_execute_as_distinct_kernels() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let catalog = magnetar_core::operator::initial_operator_catalog();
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
    for (name, tensor) in [
        (
            "x",
            HostTensor::new([2, 4], vec![-2.0, 0.0, 0.5, 3.0, 1.0, -1.0, 2.0, -2.0]).unwrap(),
        ),
        (
            "scale",
            HostTensor::new([4], vec![1.0, 0.5, -1.0, 2.0]).unwrap(),
        ),
        (
            "bias",
            HostTensor::new([4], vec![0.25, -0.1, 0.7, 0.9]).unwrap(),
        ),
    ] {
        executor.write_tensor(TensorResourceId::new(name), tensor);
    }
    let run = |name: &str, inputs: Vec<(&str, Vec<u64>)>, output: (&str, Vec<u64>), attributes| {
        let advertisement = advertisements
            .iter()
            .find(|item| item.id.name == name)
            .unwrap();
        let operator = catalog.get(&advertisement.implemented_operator).unwrap();
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(name),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        );
        for (id, shape) in inputs {
            invocation = invocation.with_input(resource(id, shape));
        }
        invocation = invocation
            .with_output(resource(output.0, output.1))
            .with_attributes(attributes);
        assert_eq!(
            executor
                .execute_invocation(advertisement, operator, &invocation)
                .status,
            KernelResultStatus::Succeeded,
            "{name}"
        );
    };
    run(
        "affine-layernorm",
        vec![("x", vec![2, 4]), ("scale", vec![4]), ("bias", vec![4])],
        ("norm", vec![2, 4]),
        BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(1e-5))]),
    );
    run(
        "gelu-exact",
        vec![("norm", vec![2, 4])],
        ("gelu", vec![2, 4]),
        BTreeMap::new(),
    );
    run(
        "slice-last",
        vec![("gelu", vec![2, 4])],
        ("out", vec![2, 2]),
        BTreeMap::from([
            ("start".into(), OperatorAttributeValue::Integer(1)),
            ("width".into(), OperatorAttributeValue::Integer(2)),
        ]),
    );
    let actual = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
    for (&actual, expected) in
        actual
            .data
            .iter()
            .zip([-0.085_945_67, 0.463_285_98, -0.140_943_65, -0.161_602_23])
    {
        assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
    }
    let gelu = advertisements
        .iter()
        .find(|item| item.id.name == "gelu-exact")
        .unwrap();
    let operator = catalog.get(&gelu.implemented_operator).unwrap();
    let alias = KernelInvocation::new(
        KernelInvocationId::new("gelu-alias"),
        gelu.implemented_operator.clone(),
        gelu.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("x", vec![2, 4]))
    .with_output(resource("x", vec![2, 4]));
    assert_ne!(
        executor.execute_invocation(gelu, operator, &alias).status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("x"))
            .unwrap()
            .data,
        vec![-2.0, 0.0, 0.5, 3.0, 1.0, -1.0, 2.0, -2.0]
    );
    let slice = advertisements
        .iter()
        .find(|item| item.id.name == "slice-last")
        .unwrap();
    let operator = catalog.get(&slice.implemented_operator).unwrap();
    let wrong_shape = KernelInvocation::new(
        KernelInvocationId::new("slice-shape"),
        slice.implemented_operator.clone(),
        slice.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("x", vec![2, 4]))
    .with_output(resource("wrong", vec![2, 3]))
    .with_attributes(BTreeMap::from([
        ("start".into(), OperatorAttributeValue::Integer(1)),
        ("width".into(), OperatorAttributeValue::Integer(2)),
    ]));
    assert_ne!(
        executor
            .execute_invocation(slice, operator, &wrong_shape)
            .status,
        KernelResultStatus::Succeeded
    );
    assert!(
        executor
            .read_tensor(&TensorResourceId::new("wrong"))
            .is_none()
    );
}

#[test]
fn scalar_remainder_kernel_preserves_inputs_and_rejects_invalid_calls() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|item| item.id.name == "remainder-scalar")
        .unwrap();
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    let resource = |id: &str| {
        KernelResource::new(
            TensorResourceDescriptor::new(
                TensorResourceId::new(id),
                TensorDescriptor::materialized(
                    ShapeDescriptor::new(vec![2, 3]),
                    DTypeDescriptor::portable(ComputeDType::Float32),
                ),
                ResourceAffinity::new(FallbackClass::Transparent),
            ),
            KernelMemoryClass::Host,
        )
    };
    let values = vec![-7.0, -1.0, 0.0, 1.0, 7.0, 12.5];
    executor.write_tensor(
        TensorResourceId::new("input"),
        HostTensor::new([2, 3], values.clone()).unwrap(),
    );
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("remainder"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("input"))
    .with_output(resource("output"))
    .with_attributes(BTreeMap::from([(
        "divisor".into(),
        OperatorAttributeValue::Float(3.0),
    )]));
    assert_eq!(
        executor
            .execute_invocation(advertisement, operator, &invocation)
            .status,
        KernelResultStatus::Succeeded
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("output"))
            .unwrap()
            .data,
        [2.0, 2.0, 0.0, 1.0, 1.0, 0.5]
    );
    let mut alias = invocation.clone();
    alias.outputs[0] = resource("input");
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &alias)
            .status,
        KernelResultStatus::Succeeded
    );
    let mut invalid = invocation;
    invalid
        .attributes
        .insert("divisor".into(), OperatorAttributeValue::Float(0.0));
    invalid.outputs[0] = resource("invalid-output");
    assert_ne!(
        executor
            .execute_invocation(advertisement, operator, &invalid)
            .status,
        KernelResultStatus::Succeeded
    );
    assert!(
        executor
            .read_tensor(&TensorResourceId::new("invalid-output"))
            .is_none()
    );
    assert_eq!(
        executor
            .read_tensor(&TensorResourceId::new("input"))
            .unwrap()
            .data,
        values
    );
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn value(&mut self) -> f32 {
        (self.next_u64() % 2001) as f32 / 100.0 - 10.0
    }

    fn tensor(&mut self, rows: u64, cols: u64) -> HostTensor {
        let data = (0..rows * cols).map(|_| self.value()).collect::<Vec<_>>();
        HostTensor::new([rows, cols], data).unwrap()
    }
}

/// The triple loop `matmul` replaced: per-element indexing with the transpose
/// branch inside the innermost loop.
fn reference_matmul(
    a: &HostTensor,
    b: &HostTensor,
    transpose_a: bool,
    transpose_b: bool,
) -> Vec<f32> {
    let (a_rows, a_cols) = a.rows_cols().unwrap();
    let (b_rows, b_cols) = b.rows_cols().unwrap();
    let (m, k) = if transpose_a {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let (_, n) = if transpose_b {
        (b_cols, b_rows)
    } else {
        (b_rows, b_cols)
    };
    let (m, k, n) = (m as usize, k as usize, n as usize);
    let a_at = |row: usize, col: usize| -> f32 {
        if transpose_a {
            a.data[col * (a_cols as usize) + row]
        } else {
            a.data[row * (a_cols as usize) + col]
        }
    };
    let b_at = |row: usize, col: usize| -> f32 {
        if transpose_b {
            b.data[col * (b_cols as usize) + row]
        } else {
            b.data[row * (b_cols as usize) + col]
        }
    };
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut accumulator = 0.0_f32;
            for inner in 0..k {
                accumulator += a_at(row, inner) * b_at(inner, col);
            }
            out[row * n + col] = accumulator;
        }
    }
    out
}

#[test]
fn matmul_is_bit_identical_to_the_straightforward_form() {
    let mut rng = Rng(0x513d);
    for transpose_a in [false, true] {
        for transpose_b in [false, true] {
            for trial in 0..40_u64 {
                let m = 1 + trial % 7;
                let k = 1 + (trial / 2) % 6;
                let n = 1 + (trial / 3) % 5;
                let a = if transpose_a {
                    rng.tensor(k, m)
                } else {
                    rng.tensor(m, k)
                };
                let b = if transpose_b {
                    rng.tensor(n, k)
                } else {
                    rng.tensor(k, n)
                };

                let expected = reference_matmul(&a, &b, transpose_a, transpose_b);
                let actual = matmul(&a, &b, transpose_a, transpose_b).unwrap();

                assert_eq!(
                    actual.data, expected,
                    "m {m} k {k} n {n} ta {transpose_a} tb {transpose_b}"
                );
            }
        }
    }
}

#[test]
fn matmul_propagates_non_finite_values_rather_than_skipping_zeros() {
    // 0.0 * NaN is NaN. A zero-skip optimization would silently drop it, so a
    // zero row in `a` against a NaN column in `b` must still yield NaN.
    let a = HostTensor::new([1, 2], [0.0, 0.0]).unwrap();
    let b = HostTensor::new([2, 1], [f32::NAN, 1.0]).unwrap();
    assert!(matmul(&a, &b, false, false).unwrap().data[0].is_nan());

    let b_infinite = HostTensor::new([2, 1], [f32::INFINITY, 1.0]).unwrap();
    assert!(
        matmul(&a, &b_infinite, false, false).unwrap().data[0].is_nan(),
        "0.0 * inf must be NaN"
    );
}

/// The `attention` body before the scratch buffers were hoisted.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &HostTensor,
    k: &HostTensor,
    v: &HostTensor,
    head_count: u64,
    head_dimension: u64,
    kv_head_count: u64,
    window_size: Option<u64>,
    causal: bool,
) -> Vec<f32> {
    let (seq_len, q_model_dim) = q.rows_cols().unwrap();
    let (_, kv_model_dim) = k.rows_cols().unwrap();
    let group_size = (head_count / kv_head_count) as usize;
    let seq_len = seq_len as usize;
    let q_model_dim = q_model_dim as usize;
    let kv_model_dim = kv_model_dim as usize;
    let head_dimension = head_dimension as usize;
    let scale = 1.0 / (head_dimension as f32).sqrt();
    let mut out = vec![0.0_f32; seq_len * q_model_dim];
    for head in 0..head_count as usize {
        let kv_head = head / group_size;
        let q_offset = head * head_dimension;
        let kv_offset = kv_head * head_dimension;
        for query_index in 0..seq_len {
            let key_upper = if causal { query_index + 1 } else { seq_len };
            let key_lower = window_size
                .map(|window| query_index.saturating_sub((window as usize).saturating_sub(1)))
                .unwrap_or(0)
                .min(key_upper);
            let mut scores = vec![f32::NEG_INFINITY; seq_len];
            for (key_index, score) in scores
                .iter_mut()
                .enumerate()
                .take(key_upper)
                .skip(key_lower)
            {
                let mut dot = 0.0_f32;
                for dim in 0..head_dimension {
                    dot += q.data[query_index * q_model_dim + q_offset + dim]
                        * k.data[key_index * kv_model_dim + kv_offset + dim];
                }
                *score = dot * scale;
            }
            let max = scores[key_lower..key_upper]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let exponentials = scores[key_lower..key_upper]
                .iter()
                .map(|value| (value - max).exp())
                .collect::<Vec<_>>();
            let sum: f32 = exponentials.iter().sum();
            for dim in 0..head_dimension {
                let mut accumulator = 0.0_f32;
                for (offset, weight) in exponentials.iter().enumerate() {
                    let key_index = key_lower + offset;
                    accumulator +=
                        (weight / sum) * v.data[key_index * kv_model_dim + kv_offset + dim];
                }
                out[query_index * q_model_dim + q_offset + dim] = accumulator;
            }
        }
    }
    out
}

#[test]
fn attention_is_bit_identical_to_the_straightforward_form() {
    let mut rng = Rng(0xa77e);
    let shapes = [
        // (head_count, kv_head_count, head_dimension)
        (1_u64, 1_u64, 1_u64),
        (1, 1, 4),
        (2, 1, 3),
        (4, 2, 2),
        (3, 3, 5),
    ];
    for (head_count, kv_head_count, head_dimension) in shapes {
        for seq_len in 1..=6_u64 {
            for causal in [false, true] {
                // A window is only defined for causal attention.
                let windows: &[Option<u64>] = if causal {
                    &[None, Some(1), Some(2), Some(4)]
                } else {
                    &[None]
                };
                for window_size in windows {
                    let q = rng.tensor(seq_len, head_count * head_dimension);
                    let k = rng.tensor(seq_len, kv_head_count * head_dimension);
                    let v = rng.tensor(seq_len, kv_head_count * head_dimension);

                    let expected = reference_attention(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        kv_head_count,
                        *window_size,
                        causal,
                    );
                    let actual = attention(
                        &q,
                        &k,
                        &v,
                        head_count,
                        head_dimension,
                        Some(kv_head_count),
                        *window_size,
                        causal,
                    )
                    .unwrap();

                    assert_eq!(
                        actual.data, expected,
                        "heads {head_count}/{kv_head_count} dim {head_dimension} seq {seq_len} causal {causal} window {window_size:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn attention_scratch_reuse_does_not_leak_between_queries() {
    // The scratch buffers are shared across every (head, query) pair now. A
    // stale tail from a wider earlier window would corrupt a later, narrower
    // one, so walk windows from wide to narrow within one call.
    let mut rng = Rng(0x5c47);
    let q = rng.tensor(6, 4);
    let k = rng.tensor(6, 4);
    let v = rng.tensor(6, 4);

    let expected = reference_attention(&q, &k, &v, 2, 2, 2, Some(3), true);
    let actual = attention(&q, &k, &v, 2, 2, Some(2), Some(3), true).unwrap();

    assert_eq!(actual.data, expected);
}

// ---------------------------------------------------------------------------
// Incremental decode
// ---------------------------------------------------------------------------

/// A decode step against a populated cache must produce exactly what the full
/// prefill produces for that position.
///
/// This is the property incremental decoding rests on, and the one the kernels
/// could not express before: `attention` required the query and key sequences
/// to be the same length, so a single new token against N cached keys was
/// rejected outright.
#[test]
fn attention_decode_step_matches_the_corresponding_prefill_row() {
    let mut rng = Rng(0xdec0);
    for (head_count, kv_head_count, head_dimension) in [(1_u64, 1_u64, 2_u64), (4, 2, 3)] {
        for total_len in 1..=6_u64 {
            let k = rng.tensor(total_len, kv_head_count * head_dimension);
            let v = rng.tensor(total_len, kv_head_count * head_dimension);
            let q_full = rng.tensor(total_len, head_count * head_dimension);

            let prefill = attention(
                &q_full,
                &k,
                &v,
                head_count,
                head_dimension,
                Some(kv_head_count),
                None,
                true,
            )
            .unwrap();

            // The last row of the prefill is the same computation a decode
            // step performs for that token.
            let width = (head_count * head_dimension) as usize;
            let last = (total_len as usize - 1) * width;
            let expected = &prefill.data[last..last + width];

            let q_step = HostTensor::new(
                [1, head_count * head_dimension],
                &q_full.data[last..last + width],
            )
            .unwrap();
            let decode = attention(
                &q_step,
                &k,
                &v,
                head_count,
                head_dimension,
                Some(kv_head_count),
                None,
                true,
            )
            .unwrap();

            assert_eq!(
                decode.data, expected,
                "heads {head_count}/{kv_head_count} dim {head_dimension} len {total_len}"
            );
        }
    }
}

/// The sliding window must be measured from the query's absolute position, not
/// from its index within the (length-1) decode query.
#[test]
fn attention_decode_step_windows_from_the_absolute_position() {
    let mut rng = Rng(0x1d05);
    let total_len = 6_u64;
    let k = rng.tensor(total_len, 2);
    let v = rng.tensor(total_len, 2);
    let q_full = rng.tensor(total_len, 2);

    for window in [1_u64, 2, 3] {
        let prefill = attention(&q_full, &k, &v, 1, 2, Some(1), Some(window), true).unwrap();
        let last = (total_len as usize - 1) * 2;
        let expected = &prefill.data[last..last + 2];

        let q_step = HostTensor::new([1, 2], &q_full.data[last..last + 2]).unwrap();
        let decode = attention(&q_step, &k, &v, 1, 2, Some(1), Some(window), true).unwrap();

        assert_eq!(decode.data, expected, "window {window}");
    }
}

#[test]
fn attention_rejects_more_queries_than_cached_keys() {
    let mut rng = Rng(11);
    let q = rng.tensor(3, 2);
    let k = rng.tensor(2, 2);
    let v = rng.tensor(2, 2);
    let error = attention(&q, &k, &v, 1, 2, Some(1), None, true)
        .expect_err("more queries than keys must be rejected");
    assert_eq!(error.code, ReferenceCpuErrorCode::ShapeUnsupported);
}

/// RoPE for a decode step must rotate by the token's absolute position, which
/// is what the offset carries. Without it, every generated token would be
/// rotated as if it were the first.
#[test]
fn rope_offset_matches_the_corresponding_prefill_row() {
    let mut rng = Rng(0x0ffe);
    let rows = 5_u64;
    let cols = 4_u64;
    let full = rng.tensor(rows, cols);

    let prefill = rope(&full, 10000.0, 1.0, cols, 0, 1).unwrap();

    for row in 0..rows as usize {
        let start = row * cols as usize;
        let single = HostTensor::new([1, cols], &full.data[start..start + cols as usize]).unwrap();
        let stepped = rope(&single, 10000.0, 1.0, cols, row as u64, 1).unwrap();

        assert_eq!(
            stepped.data,
            &prefill.data[start..start + cols as usize],
            "row {row}"
        );
    }
}

#[test]
fn rope_offset_zero_is_the_previous_behaviour() {
    let mut rng = Rng(0x0ff0);
    let input = rng.tensor(4, 4);
    let rotated = rope(&input, 10000.0, 1.0, 4, 0, 1).unwrap();
    // Position 0 leaves the first row untouched, as before the offset existed.
    assert_eq!(rotated.data[..4], input.data[..4]);
}

/// `make-first-native-cuda-hot-path-device-resident` task 3.5: a multi-head
/// call (`head_count > 1`, `dimension == head_width`) must rotate each
/// head's column block exactly as if that block had been sliced out and
/// rotated on its own with `head_count = 1` -- RoPE's position dimension is
/// per-row, not per-head, so every head in a row shares the same position
/// and should produce the same rotation independently. This is the
/// regression the review's corrected `head_width = cols / head_count`
/// formula exists for: the first draft's `col_base = head * dimension`
/// only coincided with the correct offset when there was exactly one
/// rotated block per head, which this test (multiple heads, each fully
/// rotated) exercises directly.
#[test]
fn rope_multi_head_matches_independent_single_head_slices() {
    let mut rng = Rng(0x0fe1);
    let rows = 3_u64;
    let head_count = 4_u64;
    let head_width = 2_u64;
    let cols = head_count * head_width;
    let input = rng.tensor(rows, cols);

    let multi_head = rope(&input, 10000.0, 1.0, head_width, 5, head_count).unwrap();

    for head in 0..head_count as usize {
        let mut slice_data = Vec::with_capacity((rows * head_width) as usize);
        for row in 0..rows as usize {
            let start = row * cols as usize + head * head_width as usize;
            slice_data.extend_from_slice(&input.data[start..start + head_width as usize]);
        }
        let slice = HostTensor::new([rows, head_width], slice_data).unwrap();
        let single_head = rope(&slice, 10000.0, 1.0, head_width, 5, 1).unwrap();

        for row in 0..rows as usize {
            let multi_start = row * cols as usize + head * head_width as usize;
            let single_start = row * head_width as usize;
            assert_eq!(
                multi_head.data[multi_start..multi_start + head_width as usize],
                single_head.data[single_start..single_start + head_width as usize],
                "head {head}, row {row}"
            );
        }
    }
}

/// Partial RoPE (`dimension < head_width`): only the first `dimension`
/// columns of each head's block rotate; the remainder of that block is
/// preserved unchanged, not zeroed or otherwise disturbed.
#[test]
fn rope_partial_rotation_preserves_the_untouched_tail() {
    let mut rng = Rng(0x0fe2);
    let rows = 2_u64;
    let head_count = 2_u64;
    let head_width = 4_u64;
    let dimension = 2_u64; // strictly less than head_width: partial RoPE
    let cols = head_count * head_width;
    let input = rng.tensor(rows, cols);

    let rotated = rope(&input, 10000.0, 1.0, dimension, 0, head_count).unwrap();

    for row in 0..rows as usize {
        for head in 0..head_count as usize {
            let block_start = row * cols as usize + head * head_width as usize;
            let tail_start = block_start + dimension as usize;
            let tail_end = block_start + head_width as usize;
            assert_eq!(
                rotated.data[tail_start..tail_end],
                input.data[tail_start..tail_end],
                "head {head}, row {row}: untouched tail must be preserved, not zeroed"
            );
        }
    }
}

/// GQA-shaped independence: two RoPE calls over tensors with different
/// `head_count` (as Q and K would have under grouped-query attention) each
/// use their own `head_width` derived from their own `cols`/`head_count`,
/// independently of the other call -- proven by checking each against its
/// own single-head-slice oracle (the same technique as the multi-head
/// test above), not by comparing the two calls to each other (they are
/// legitimately different tensors).
#[test]
fn rope_head_count_is_independent_per_call_matching_gqa_shapes() {
    let mut rng = Rng(0x0fe3);
    let rows = 2_u64;
    let head_width = 2_u64;
    let q_head_count = 4_u64; // e.g. attention_head_count
    let kv_head_count = 2_u64; // e.g. kv_head_count under GQA

    for head_count in [q_head_count, kv_head_count] {
        let cols = head_count * head_width;
        let input = rng.tensor(rows, cols);
        let multi_head = rope(&input, 10000.0, 1.0, head_width, 3, head_count).unwrap();
        for head in 0..head_count as usize {
            let mut slice_data = Vec::with_capacity((rows * head_width) as usize);
            for row in 0..rows as usize {
                let start = row * cols as usize + head * head_width as usize;
                slice_data.extend_from_slice(&input.data[start..start + head_width as usize]);
            }
            let slice = HostTensor::new([rows, head_width], slice_data).unwrap();
            let single_head = rope(&slice, 10000.0, 1.0, head_width, 3, 1).unwrap();
            for row in 0..rows as usize {
                let multi_start = row * cols as usize + head * head_width as usize;
                let single_start = row * head_width as usize;
                assert_eq!(
                    multi_head.data[multi_start..multi_start + head_width as usize],
                    single_head.data[single_start..single_start + head_width as usize],
                    "head_count {head_count}, head {head}, row {row}"
                );
            }
        }
    }
}

/// The corrected validation: `head_count` must evenly divide `cols`, and
/// `dimension` must not exceed the resulting `head_width` -- the first
/// draft's `head_count * dimension == cols` would have rejected this
/// legal partial-RoPE, GQA-shaped case.
#[test]
fn rope_rejects_head_count_that_does_not_evenly_divide_cols() {
    let mut rng = Rng(0x0fe4);
    let input = rng.tensor(2, 6);
    let result = rope(&input, 10000.0, 1.0, 2, 0, 4);
    assert!(
        result.is_err(),
        "6 columns does not divide evenly into 4 heads"
    );
}

#[test]
fn rope_rejects_dimension_larger_than_head_width() {
    let mut rng = Rng(0x0fe5);
    let input = rng.tensor(2, 8);
    // head_count = 2 -> head_width = 4; dimension = 6 > head_width.
    let result = rope(&input, 10000.0, 1.0, 6, 0, 2);
    assert!(result.is_err(), "dimension must not exceed head_width");
}

#[test]
fn add_same_shape_behavior_is_unchanged() {
    let a = HostTensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new(vec![2, 3], vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).unwrap();
    let result = add(&a, &b).unwrap();
    assert_eq!(result.shape, vec![2, 3]);
    assert_eq!(result.data, vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0]);
}

/// Real Qwen2/2.5 QKV projection bias: `[rows, cols] + [cols]`, the bias
/// row broadcast across every row of `a`.
#[test]
fn add_broadcasts_a_single_row_bias_across_every_row() {
    let a = HostTensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let bias = HostTensor::new(vec![2], vec![100.0, 1000.0]).unwrap();
    let result = add(&a, &bias).unwrap();
    assert_eq!(result.shape, vec![3, 2]);
    assert_eq!(
        result.data,
        vec![101.0, 1002.0, 103.0, 1004.0, 105.0, 1006.0]
    );

    // [1, cols] is accepted identically to [cols].
    let bias_2d = HostTensor::new(vec![1, 2], vec![100.0, 1000.0]).unwrap();
    let result_2d = add(&a, &bias_2d).unwrap();
    assert_eq!(result_2d.data, result.data);
}

#[test]
fn add_rejects_an_incompatible_broadcast_shape() {
    let a = HostTensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let wrong = HostTensor::new(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
    assert!(add(&a, &wrong).is_err());
}

/// `implement-device-resident-multi-step-cuda-decode` task 2.3: KV-history
/// concatenation's exact contract -- `a`'s rows stacked above `b`'s rows,
/// trailing dimensions preserved.
#[test]
fn concat_stacks_a_rows_above_b_rows() {
    let a = HostTensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new(vec![1, 3], vec![7.0, 8.0, 9.0]).unwrap();
    let result = concat(&a, &b).unwrap();
    assert_eq!(result.shape, vec![3, 3]);
    assert_eq!(
        result.data,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
}

#[test]
fn concat_rejects_a_trailing_dimension_mismatch() {
    let a = HostTensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new(vec![1, 4], vec![7.0, 8.0, 9.0, 10.0]).unwrap();
    assert!(concat(&a, &b).is_err());
}

/// `implement-device-resident-multi-step-cuda-decode` task 4.4:
/// `copy_tensor_admitted` duplicates a resource's bytes to a fresh
/// identity, admitted the same way `write_tensor_admitted` already is.
#[test]
fn copy_tensor_admitted_duplicates_bytes_to_a_fresh_identity() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::default();
    let source_id = TensorResourceId::new("copy-source");
    executor
        .write_tensor_admitted(
            &mut memory,
            source_id.clone(),
            HostTensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("source write succeeds");

    let dest_id = TensorResourceId::new("copy-destination");
    executor
        .copy_tensor_admitted(
            &mut memory,
            &source_id,
            dest_id.clone(),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect("copy succeeds");

    assert_eq!(
        executor
            .read_tensor(&dest_id)
            .expect("destination resource is present")
            .data,
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn copy_tensor_admitted_rejects_a_missing_source() {
    let executor = ReferenceCpuExecutor::new();
    let mut memory = MemoryManager::default();
    let error = executor
        .copy_tensor_admitted(
            &mut memory,
            &TensorResourceId::new("does-not-exist"),
            TensorResourceId::new("copy-destination-2"),
            MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Session("test-session".into()),
        )
        .expect_err("copying a nonexistent source must fail structurally");
    assert!(matches!(error, TensorValueAdmissionError::Memory(_)));
}

/// `fix-rope-rotation-pairing`: Hugging Face's `q * cos + rotate_half(q) *
/// sin` for one head block, written independently of `rope_with_pairing`.
fn hugging_face_rotate_half_rope(
    row: &[f32],
    base: f32,
    dimension: usize,
    position: f32,
) -> Vec<f32> {
    let half = dimension / 2;
    let mut out = row.to_vec();
    for column in 0..dimension {
        let pair = column % half;
        let angle = position * base.powf(-2.0 * pair as f32 / dimension as f32);
        let rotated = if column < half {
            -row[column + half]
        } else {
            row[column - half]
        };
        out[column] = row[column] * angle.cos() + rotated * angle.sin();
    }
    out
}

#[test]
fn rope_half_split_matches_hugging_face_rotate_half_including_partial_rope() {
    let mut rng = Rng(0x7a1f);
    // Two heads of width 6, rotating the first 4 columns of each.
    let input = rng.tensor(3, 12);
    let rotated = rope_with_pairing(&input, 10000.0, 1.0, 4, 2, 2, RopePairing::HalfSplit).unwrap();
    for row in 0..3 {
        for head in 0..2 {
            let start = row * 12 + head * 6;
            assert_eq!(
                rotated.data[start + 4..start + 6],
                input.data[start + 4..start + 6],
                "partial RoPE leaves the tail untouched"
            );
            let expected = hugging_face_rotate_half_rope(
                &input.data[start..start + 4],
                10000.0,
                4,
                (2 + row) as f32,
            );
            for (actual, expected) in rotated.data[start..start + 4].iter().zip(&expected) {
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        }
    }
}

#[test]
fn rope_keeps_the_interleaved_default_and_pairings_differ() {
    let mut rng = Rng(0x7a20);
    let input = rng.tensor(2, 8);
    let interleaved =
        rope_with_pairing(&input, 10000.0, 1.0, 8, 0, 1, RopePairing::Interleaved).unwrap();
    let half_split =
        rope_with_pairing(&input, 10000.0, 1.0, 8, 0, 1, RopePairing::HalfSplit).unwrap();
    assert_eq!(rope(&input, 10000.0, 1.0, 8, 0, 1).unwrap(), interleaved);
    assert_ne!(interleaved.data[8..], half_split.data[8..]);
    assert_eq!(
        RopePairing::from_attribute("half_split"),
        Some(RopePairing::HalfSplit)
    );
    assert_eq!(
        RopePairing::from_attribute("interleaved"),
        Some(RopePairing::Interleaved)
    );
    assert_eq!(RopePairing::from_attribute("neox"), None);
}

#[test]
fn kernel_observation_log_keeps_only_the_most_recent_observations() {
    let executor = ReferenceCpuExecutor::new();
    let total = 2 * KERNEL_OBSERVATION_LOG_CAPACITY + 7;
    for index in 0..total {
        let kind = if index + 1 == total {
            KernelObservationKind::KernelDispatchCompleted
        } else {
            KernelObservationKind::KernelDispatchStarted
        };
        executor.observe(KernelObservation::new(kind));
    }
    let observations = executor.observations();
    assert_eq!(observations.len(), KERNEL_OBSERVATION_LOG_CAPACITY);
    assert!(executor.observations.lock().unwrap().len() <= 2 * KERNEL_OBSERVATION_LOG_CAPACITY);
    assert_eq!(
        observations.last().map(|observation| observation.kind),
        Some(KernelObservationKind::KernelDispatchCompleted)
    );
}

/// The Runtime's fused `matmul-bias` (`graph_fusion`) must be
/// bit-identical to the `matmul` + row-broadcast `add` pair it replaces.
#[test]
fn matmul_bias_is_bit_identical_to_matmul_then_add() {
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let advertisement = advertisements
        .iter()
        .find(|advertisement| advertisement.id.name == "matmul-bias")
        .expect("matmul-bias is advertised");
    let catalog = magnetar_core::operator::initial_operator_catalog();
    let operator = catalog.get(&advertisement.implemented_operator).unwrap();
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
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
    let (m, k, n) = (3u64, 37u64, 21u64);
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1.3e-3)
            .collect()
    };
    let a = HostTensor::new(vec![m, k], values(m * k, 1)).unwrap();
    let b = HostTensor::new(vec![k, n], values(k * n, 2)).unwrap();
    let bias = HostTensor::new(vec![n], values(n, 3)).unwrap();
    executor.write_tensor(TensorResourceId::new("a"), a.clone());
    executor.write_tensor(TensorResourceId::new("b"), b.clone());
    executor.write_tensor(TensorResourceId::new("bias"), bias.clone());
    let invocation = KernelInvocation::new(
        KernelInvocationId::new("invocation-matmul-bias"),
        advertisement.implemented_operator.clone(),
        advertisement.id.clone(),
        ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
        ResourceAffinity::new(FallbackClass::Transparent),
    )
    .with_input(resource("a", vec![m, k]))
    .with_input(resource("b", vec![k, n]))
    .with_input(resource("bias", vec![n]))
    .with_output(resource("out", vec![m, n]));

    let result = executor.execute_invocation(advertisement, operator, &invocation);
    assert_eq!(result.status, KernelResultStatus::Succeeded);
    let fused = executor.read_tensor(&TensorResourceId::new("out")).unwrap();
    let unfused = add(&matmul(&a, &b, false, false).unwrap(), &bias).unwrap();
    assert_eq!(
        fused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        unfused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let half_accumulation = invocation.clone().with_attributes(BTreeMap::from([(
        "accumulation_dtype".to_string(),
        OperatorAttributeValue::DType(ComputeDType::Float16),
    )]));
    let rejected = executor.execute_invocation(advertisement, operator, &half_accumulation);
    assert_ne!(
        rejected.status,
        KernelResultStatus::Succeeded,
        "like matmul, matmul-bias only accumulates in f32"
    );
}

/// The Runtime's fused `matmul-residual` and `silu-mul` must be
/// bit-identical to the `matmul` + `residual-add` and `silu` + `mul` pairs
/// they replace.
#[test]
fn matmul_residual_and_silu_mul_are_bit_identical_to_their_pairs() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let catalog = magnetar_core::operator::initial_operator_catalog();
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
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1.3e-3)
            .collect()
    };
    let bits = |tensor: &HostTensor| tensor.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let run = |name: &str, inputs: Vec<(&str, HostTensor)>, out_shape: Vec<u64>| {
        let advertisement = advertisements
            .iter()
            .find(|advertisement| advertisement.id.name == name)
            .unwrap_or_else(|| panic!("{name} is advertised"));
        let operator = catalog.get(&advertisement.implemented_operator).unwrap();
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(format!("invocation-{name}")),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        );
        for (id, tensor) in inputs {
            let id = format!("{name}-{id}");
            invocation = invocation.with_input(resource(&id, tensor.shape.clone()));
            executor.write_tensor(TensorResourceId::new(id), tensor);
        }
        let out = format!("{name}-out");
        invocation = invocation.with_output(resource(&out, out_shape));
        let result = executor.execute_invocation(advertisement, operator, &invocation);
        assert_eq!(result.status, KernelResultStatus::Succeeded, "{name}");
        executor.read_tensor(&TensorResourceId::new(out)).unwrap()
    };

    let (m, k, n) = (3u64, 37u64, 21u64);
    let a = HostTensor::new(vec![m, k], values(m * k, 1)).unwrap();
    let b = HostTensor::new(vec![k, n], values(k * n, 2)).unwrap();
    let residual = HostTensor::new(vec![m, n], values(m * n, 3)).unwrap();
    let fused = run(
        "matmul-residual",
        vec![
            ("a", a.clone()),
            ("b", b.clone()),
            ("residual", residual.clone()),
        ],
        vec![m, n],
    );
    let unfused = residual_add(&residual, &matmul(&a, &b, false, false).unwrap()).unwrap();
    assert_eq!(bits(&fused), bits(&unfused));

    let gate = HostTensor::new(vec![m, n], values(m * n, 4)).unwrap();
    let up = HostTensor::new(vec![m, n], values(m * n, 5)).unwrap();
    let fused = run(
        "silu-mul",
        vec![("gate", gate.clone()), ("up", up.clone())],
        vec![m, n],
    );
    let unfused = mul(&silu(&gate), &up).unwrap();
    assert_eq!(bits(&fused), bits(&unfused));
}

/// `append-kv-history-in-place`: `kv-write` writes rows in place and
/// rejects overruns; attention over the first `key_count` rows of a store
/// with a NaN tail equals attention over exactly those rows; attention
/// advertises the `key-count` feature.
#[test]
fn kv_write_in_place_and_key_count_attention_ignore_the_store_tail() {
    let mut store = HostTensor::new([4, 2], vec![0.0; 8]).unwrap();
    let rows = HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    kv_write_in_place(&mut store, &rows, 1).unwrap();
    assert_eq!(store.data, vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    assert!(kv_write_in_place(&mut store, &rows, 3).is_err());

    let width = 4u64;
    let values = |rows: u64, seed: u64| {
        (0..rows * width)
            .map(|i| (((i * 37 + seed * 11) % 17) as f32) / 17.0 - 0.5)
            .collect::<Vec<_>>()
    };
    let q = HostTensor::new([2, width], values(2, 1)).unwrap();
    let k = HostTensor::new([5, width], values(5, 2)).unwrap();
    let v = HostTensor::new([5, width], values(5, 3)).unwrap();
    let expected = attention(&q, &k, &v, 2, 2, Some(2), None, true).unwrap();
    let tail = |tensor: &HostTensor| {
        let mut data = vec![f32::NAN; (8 * width) as usize];
        data[..tensor.data.len()].copy_from_slice(&tensor.data);
        HostTensor::new([8, width], data).unwrap()
    };
    let bounded = attention(
        &q,
        &leading_rows(&tail(&k), 5).unwrap(),
        &leading_rows(&tail(&v), 5).unwrap(),
        2,
        2,
        Some(2),
        None,
        true,
    )
    .unwrap();
    assert_eq!(bounded.data, expected.data);
    assert!(
        reference_cpu_kernel_advertisements()
            .iter()
            .any(
                |advertisement| advertisement.implemented_operator.name() == "attention"
                    && advertisement.id.features.contains(KEY_COUNT_FEATURE)
            )
    );
}

#[test]
fn rope_applies_banded_frequency_scaling_and_advertises_it() {
    let mut rng = Rng(0x11a3);
    let (rows, head_count, head_width) = (2_usize, 2_usize, 16_usize);
    let cols = head_count * head_width;
    let input = rng.tensor(rows as u64, cols as u64);
    let (base, offset) = (500_000.0_f32, 9_000_u64);
    let scaling = RopeBandedFrequencyScaling {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context_length: 64,
    };
    let rotated = rope_with_frequency_scaling(
        &input,
        base,
        1.0,
        head_width as u64,
        offset,
        head_count as u64,
        RopePairing::HalfSplit,
        Some(&scaling),
    )
    .unwrap();
    let half = head_width / 2;
    for row in 0..rows {
        let position = (offset as usize + row) as f32;
        for head in 0..head_count {
            let start = row * cols + head * head_width;
            for pair in 0..half {
                let frequency =
                    scaling.scale_frequency(base.powf(-2.0 * pair as f32 / head_width as f32));
                let (sin, cos) = (position * frequency).sin_cos();
                let (a, b) = (input.data[start + pair], input.data[start + pair + half]);
                assert_eq!(rotated.data[start + pair], a * cos - b * sin);
                assert_eq!(rotated.data[start + pair + half], a * sin + b * cos);
            }
        }
    }
    let rope = reference_cpu_kernel_advertisements()
        .into_iter()
        .find(|advertisement| advertisement.implemented_operator.name() == "rope")
        .expect("rope is advertised");
    assert!(
        rope.id
            .features
            .contains(ROPE_BANDED_FREQUENCY_SCALING_FEATURE)
    );
}

/// Qwen3.5's attention forms (`support-qwen38-flash-next`): the per-head
/// query/gate split and the zero-centered RMSNorm weight.
#[test]
fn per_head_split_and_norm_weight_offset_follow_their_attributes() {
    use magnetar_kernel::{kernel::KernelInvocationId, kernel::KernelResource};
    let executor = ReferenceCpuExecutor::new();
    let advertisements = reference_cpu_kernel_advertisements();
    let catalog = magnetar_core::operator::initial_operator_catalog();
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
    let run = |name: &str,
               inputs: &[(&str, Vec<u64>, Vec<f32>)],
               outputs: &[(&str, Vec<u64>)],
               attributes: BTreeMap<String, OperatorAttributeValue>| {
        let advertisement = advertisements
            .iter()
            .find(|item| item.id.name == name)
            .unwrap();
        let operator = catalog.get(&advertisement.implemented_operator).unwrap();
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(name),
            advertisement.implemented_operator.clone(),
            advertisement.id.clone(),
            ProviderBinding::new(REFERENCE_CPU_PROVIDER_NAME),
            ResourceAffinity::new(FallbackClass::Transparent),
        );
        for (id, shape, values) in inputs {
            executor.write_tensor(
                TensorResourceId::new(*id),
                HostTensor::new(shape.clone(), values.clone()).unwrap(),
            );
            invocation = invocation.with_input(resource(id, shape.clone()));
        }
        for (id, shape) in outputs {
            invocation = invocation.with_output(resource(id, shape.clone()));
        }
        let invocation = invocation.with_attributes(attributes);
        executor
            .execute_invocation(advertisement, operator, &invocation)
            .status
    };
    let read = |name: &str| {
        executor
            .read_tensor(&TensorResourceId::new(name))
            .unwrap()
            .data
    };
    for name in ["split", "rmsnorm"] {
        let advertisement = advertisements
            .iter()
            .find(|item| item.id.name == name)
            .unwrap();
        let feature = if name == "split" {
            SPLIT_PER_HEAD_FEATURE
        } else {
            RMSNORM_WEIGHT_OFFSET_FEATURE
        };
        assert!(advertisement.id.features.contains(feature), "{name}");
    }

    // Two rows of two heads, each [query 2 | gate 2].
    let row: Vec<f32> = (1..=8).map(|value| value as f32).collect();
    let input = [row.clone(), row.iter().map(|value| value + 10.0).collect()].concat();
    let heads = BTreeMap::from([("head_count".into(), OperatorAttributeValue::Integer(2))]);
    assert_eq!(
        run(
            "split",
            &[("rows", vec![2, 8], input.clone())],
            &[("query", vec![2, 4]), ("gate", vec![2, 4])],
            heads,
        ),
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("query"), [1.0, 2.0, 5.0, 6.0, 11.0, 12.0, 15.0, 16.0]);
    assert_eq!(read("gate"), [3.0, 4.0, 7.0, 8.0, 13.0, 14.0, 17.0, 18.0]);
    // Without `head_count`, the last dimension splits in half.
    assert_eq!(
        run(
            "split",
            &[("rows", vec![2, 8], input)],
            &[("left", vec![2, 4]), ("right", vec![2, 4])],
            BTreeMap::new(),
        ),
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("left"), [1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0]);

    // `weight_offset` 1 scales the normalized row by `1 + weight`.
    let x = vec![3.0, 4.0];
    let weight = vec![0.5, -0.25];
    let offset = BTreeMap::from([
        ("epsilon".into(), OperatorAttributeValue::Float(1e-6)),
        ("weight_offset".into(), OperatorAttributeValue::Float(1.0)),
    ]);
    assert_eq!(
        run(
            "rmsnorm",
            &[("x", vec![1, 2], x.clone()), ("w", vec![2], weight.clone())],
            &[("offset", vec![1, 2])],
            offset,
        ),
        KernelResultStatus::Succeeded
    );
    let plus_one: Vec<f32> = weight.iter().map(|value| value + 1.0).collect();
    assert_eq!(
        run(
            "rmsnorm",
            &[("x", vec![1, 2], x), ("w1", vec![2], plus_one)],
            &[("plain", vec![1, 2])],
            BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(1e-6))]),
        ),
        KernelResultStatus::Succeeded
    );
    assert_eq!(read("offset"), read("plain"));
}

/// Every weight is kept as f32, and neither a compact KV store nor an id
/// that holds nothing is a weight.
#[test]
fn the_reference_cpu_reports_four_bytes_a_value() {
    let executor = ReferenceCpuExecutor::new();
    let id = TensorResourceId::new("weight");
    let held = || ProviderExecutionApi::stored_weight_bytes(&executor, &id);
    assert_eq!(held(), None);
    let weight = HostTensor::new([3, 5], vec![0.5; 15]).unwrap();
    executor.write_weight_tensor(id.clone(), weight).unwrap();
    assert_eq!(held(), Some(3 * 5 * 4));
    assert!(executor.release_tensor(&id));
    assert_eq!(held(), None);
    assert!(executor.write_zeroed_kv_store(&id, &[4, 32], KvStorePrecision::Tq4, 32));
    assert_eq!(held(), None);
}
