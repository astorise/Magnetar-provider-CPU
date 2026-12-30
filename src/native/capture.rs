//! Step capture and replay on the optimized CPU Provider
//! (`capture-cpu-steps`): a capture records the step's Kernel invocations
//! as the Runtime dispatches them; a replay runs them again directly, every
//! advancing attribute increased by the replay offset, without the
//! Runtime's per-node dispatch (plan resolution, admission, observations).
//!
//! Every resource lives in host storage under its identity, so a replay
//! reads and writes the same resources a per-node run would, whatever
//! storage they have now: a replay is never stale. A host write during the
//! capture (data a replay would not repeat) fails the capture.
//!
//! A pass over one row of each of several sessions also replays over the
//! stores of others (`replay-passes-over-any-stores`): the recorded
//! `attention-by-row` invocations read and write those instead.

use super::*;
use magnetar_provider_api::{CapturedRowStores, StepCaptureId, StepReplayError};

#[derive(Default)]
pub(super) struct Recording {
    pub(super) advancing: Vec<String>,
    /// The invocations the step dispatched, in order.
    pub(super) invocations: Vec<KernelInvocation>,
    /// Why the capture cannot be replayed, if something made it so.
    pub(super) failure: Option<String>,
    /// How a replay runs the invocations, worked out at the first replay.
    pub(super) schedule: std::sync::OnceLock<Vec<Scheduled>>,
    /// The sessions' stores the step fills, worked out at the first replay
    /// over others.
    pub(super) row_stores: std::sync::OnceLock<CapturedRowStores>,
}

impl Recording {
    pub(super) fn row_stores(&self) -> &CapturedRowStores {
        self.row_stores.get_or_init(|| {
            let mut stores = CapturedRowStores::default();
            (self.invocations.iter()).for_each(|invocation| stores.capture(invocation));
            stores
        })
    }
}

/// One step of a replay: recorded invocations by index, run in this
/// order; several when they are dense products of one input run in one
/// pool run (`NativeState::schedule`).
pub(super) struct Scheduled {
    pub(super) invocations: Vec<usize>,
}

#[derive(Default)]
pub(super) struct CaptureState {
    pub(super) recording: Option<Recording>,
    pub(super) captures: BTreeMap<StepCaptureId, Arc<Recording>>,
    pub(super) next: u64,
}

impl CaptureState {
    /// Fails the capture in progress, if any, because of `what`.
    pub(super) fn poison(&mut self, what: &str) {
        if let Some(recording) = &mut self.recording {
            recording
                .failure
                .get_or_insert_with(|| format!("{what} during the capture"));
        }
    }
}

/// `invocation` with every integer attribute named in `advancing`
/// increased by `offset`: borrowed when it has none to increase (a step's
/// matmuls), so a replay copies only the invocations it changes.
pub(super) fn advanced<'a>(
    invocation: &'a KernelInvocation,
    advancing: &[String],
    offset: u64,
) -> Result<std::borrow::Cow<'a, KernelInvocation>, StepReplayError> {
    let changes = offset != 0
        && advancing.iter().any(|name| {
            matches!(
                invocation.attributes.get(name),
                Some(OperatorAttributeValue::Integer(_))
            )
        });
    if !changes {
        return Ok(std::borrow::Cow::Borrowed(invocation));
    }
    let mut invocation = invocation.clone();
    let offset = i64::try_from(offset).map_err(|_| StepReplayError::Invalidated {
        reason: format!("replay offset {offset} does not fit an attribute"),
    })?;
    for name in advancing {
        if let Some(OperatorAttributeValue::Integer(value)) = invocation.attributes.get_mut(name) {
            *value = value
                .checked_add(offset)
                .ok_or_else(|| StepReplayError::Invalidated {
                    reason: format!("attribute {name} overflows at offset {offset}"),
                })?;
        }
    }
    Ok(std::borrow::Cow::Owned(invocation))
}

/// `invocation` over the stores that take the place of its own, each with
/// the shape it has now: borrowed when it reads none of them.
pub(super) fn over_other_stores<'a>(
    invocation: &'a KernelInvocation,
    stores: &BTreeMap<TensorResourceId, (TensorResourceId, Vec<u64>)>,
) -> std::borrow::Cow<'a, KernelInvocation> {
    let changes =
        |input: &magnetar_kernel::kernel::KernelResource| stores.contains_key(&input.resource.id);
    if !invocation.inputs.iter().any(changes) {
        return std::borrow::Cow::Borrowed(invocation);
    }
    let mut invocation = invocation.clone();
    for input in &mut invocation.inputs {
        if let Some((store, shape)) = stores.get(&input.resource.id) {
            input.resource.id = store.clone();
            input.resource.descriptor.shape = ShapeDescriptor::new(shape.clone());
        }
    }
    std::borrow::Cow::Owned(invocation)
}

/// A replay failure, as the Provider reports it.
pub(super) fn replay_failed(reason: String) -> StepReplayError {
    StepReplayError::Failed(ProviderExecutionError::new(
        ProviderExecutionErrorCode::ExecutionFailed,
        ProviderExecutionPhase::Complete,
        ProviderBinding::new(NATIVE_CPU_PROVIDER_NAME),
        None,
        reason,
    ))
}
