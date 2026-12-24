# magnetar-provider-cpu

## Purpose

The Reference CPU Provider for the
[Magnetar](https://github.com/astorise/Magnetar) local AI Runtime: a
correctness-first, host-visible Kernel execution baseline proving portable
local inference without a GPU or external service dependency. Implements
`ProviderExecutionApi` and Magnetar's Provider contract -- Kernel
advertisement, submission/completion, memory-admitted tensor storage, and
Kernel-level compute for the portable Operator set Magnetar's first-native
execution path uses (matmul, embedding, rmsnorm, rope, attention, and
related tensor operators).

## Status

**Real extraction, not a template.** This crate now holds the actual
`ReferenceCpuExecutor`/`ReferenceCpuProvider` implementation, its numeric
kernels (matmul, attention, rope, rmsnorm, softmax, silu, gelu, dtype/layout
conversion), and SIMD-feature-flag plumbing, ported out of
`magnetar-runtime/src/reference_cpu.rs`. `magnetar-runtime` keeps its own
copy of that file in-crate, deliberately: it is still what magnetar-runtime's
~1000-test suite instantiates directly as a generic test double, and it is
never referenced by this crate or vice versa. The two are independent,
intentionally near-duplicate implementations, not one moved file -- see
"Relationship to magnetar-runtime" below for why a literal move was not
possible yet.

## Native CPU profile

The same crate also exposes the optimized native CPU Provider. The host
selects the Provider when registering and resolving a Device. The reference
implementation remains the correctness baseline. Native execution delegates
operators it does not specialize to that implementation. The portable WIT
contract is unchanged.

| Environment variable | Effect |
|---|---|
| `MAGNETAR_CPU_PACKED_WEIGHTS=0` | Disable packed storage. |
| `MAGNETAR_CPU_INT8_ACTIVATIONS=0` | Keep activations in f32 for packed products. |
| `MAGNETAR_CPU_SIMD=scalar` | Cap packed dispatch at scalar before first use. |
| `MAGNETAR_CPU_THREADS` | Bound the pool by this count and available parallelism. |
| `MAGNETAR_CPU_COMPACT_WEIGHTS=0` | Keep dense weights in f32 instead of compact bfloat16 or F16 bits. |

A dense matrix of at least 65,536 values is held as 2-byte bits when every
value is exactly a bfloat16 value, or every value exactly a finite F16 value
(the embedding table and output head of AWQ and GPTQ checkpoints).

Packed AVX2 dispatch requires AVX2, FMA and F16C together. Missing features
select scalar. Device feature metadata describes the host. It does not imply
a qualified VNNI, NEON, NUMA or thread-affinity profile.

For a packed product with inner width K, short batches through 64 rows can
share quantized activations across columns. Longer batches and f32 mode
decode panels of at most 64 columns, up to 256 × K bytes of f32 weights per
active panel, plus inputs, outputs and kernel scratch. Reading W bytes of
weights at sustained bandwidth B bytes/s takes at least W/B seconds on a
streaming pass. This bound excludes conversion and scheduling overhead.

## External kernel ABI

The version 1 C header in [include/magnetar_cpu_kernel.h](include/magnetar_cpu_kernel.h)
and its Rust mirror specify a 64-bit table, borrowed tensor views, task ranges
and per-task workspace. Output storage is writable. Kernel code must return
zero on success and may neither retain storage nor start worker threads.
No external kernel loader is enabled.

The proposed Linux loader requires verified bytes, an authorized publisher,
separate execution permission and qualification for the selected target.
Before loading, it must check the ELF machine and shared-object type, reject
initializers and text relocations, restrict dependencies, and verify the
exported table symbol. The table version, callbacks and required CPU features
must match the manifest and the host. In-process native code has no sandbox.

## Governing contract

[`cpu-provider`](https://github.com/astorise/Magnetar/blob/main/openspec/specs/cpu-provider/spec.md)
in the main Magnetar repository's OpenSpec capability set defines this
Provider's baseline requirement: Magnetar SHALL define a Reference CPU
Provider as a correctness-first baseline Provider for inference execution.
The broader `provider` capability spec governs the full
`ProviderExecutionApi`/`Provider` contract this crate implements.

## Relationship to magnetar-runtime

This crate depends only on the Provider/Device/Kernel/Tensor contracts of the
Magnetar layer crates (`magnetar-provider-api`, `magnetar-kernel`,
`magnetar-graph` and `magnetar-core`), not on `magnetar-runtime` itself, and
never the reverse; `magnetar-runtime` compiles and tests cleanly without this
crate present. It is pinned into the main
[Magnetar](https://github.com/astorise/Magnetar) repository as a git
submodule at `providers/cpu`.

One detail keeps this from being a clean, self-contained port: `HostTensor`,
`ReferenceCpuError`, and `ReferenceCpuErrorCode` are *imported* from
`magnetar_provider_api` here rather than redefined locally, because
`magnetar-runtime/src/provider.rs`'s `ProviderExecutionApi` trait
(`write_tensor`/`read_tensor`/`write_tensor_admitted`) is still typed
directly against `HostTensor` -- an explicitly documented, provisional
transport ahead of a fully Resource-based rewrite (`magnetar-runtime` task
group 5 / Correctif 5), not yet complete. `HostTensor::new`/`rows_cols`
return `ReferenceCpuError`, and `magnetar-runtime`'s own
`impl From<ReferenceCpuError> for KernelError` cannot be duplicated here
(Rust's orphan rule forbids `impl ForeignTrait for ForeignType` regardless of
which side is "local"), so that error type is pulled in too. This is the
smallest set of types load-bearing enough to force sharing: everything else
in this crate (`ReferenceCpuFeatureFlags`, the kernel functions,
`ReferenceCpuExecutor`, `ReferenceCpuProvider`, SIMD detection, conformance
reporting) is this crate's own, independent of magnetar-runtime's in-crate
copy. Once magnetar-runtime's Resource-based rewrite removes `HostTensor`
from the generic trait boundary, this crate can define its own `HostTensor`/
`ReferenceCpuError` instead of importing magnetar-runtime's.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting, Clippy with warnings denied, tests with the committed `Cargo.lock`, and `cargo-deny`.

The crate is built inside a Magnetar checkout, at `providers/cpu`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path providers/cpu/Cargo.toml -- --check
cargo clippy --locked --manifest-path providers/cpu/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path providers/cpu/Cargo.toml
cargo deny --manifest-path providers/cpu/Cargo.toml check
```
