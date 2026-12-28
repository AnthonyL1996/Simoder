#![forbid(unsafe_code)]

//! Typed world/gesture interaction wire contract, admission validation, per-operation readiness,
//! and the native interaction-seam boundary.
//!
//! # Admission boundary
//!
//! Admission stays in this module. Each `ScopedOperation` interaction variant decodes strict,
//! field-typed JSON, then [`super::ScopedOperation::interaction_request`] validates the Sandbox
//! scope, `f32`-representable finiteness of world points, normalized gesture coordinates,
//! canonical capture receipt, tool identity and bounded step/rotation counts before any seam is
//! consulted. A seam receives only an already admitted [`AdmittedInteraction`]; it never repeats
//! argument validation.
//!
//! # Native seam boundary
//!
//! The native seam is one [`InteractionSeam`] implementation returned by
//! [`installed_interaction_seam`]. This build ships no qualified native seam, so that function
//! returns the fail-closed [`NoInteractionSeam`]: the readiness catalogue names
//! `missing-interaction-seam` for every interaction operation and dispatch refuses before a
//! game-thread job is reserved. A native seam is installed by returning its qualified static
//! instance from [`installed_interaction_seam`]; it does not duplicate admission. Tests pass a
//! test-qualified seam directly to [`route_interaction`] to prove dispatch routing without
//! claiming a real game seam.
//!
//! [`route_interaction`] runs on the owning game thread. Before invoking the seam it checks
//! live deadline/authority/capture state, verifies through the bounded router (`observe` +
//! `region-details`) that the active game state is a finalized SinglePlayer Sandbox city matching
//! `admitted.target`, performs the fail-closed precondition observation, and rechecks the live
//! deadline, authority and capture receipt immediately prior to `seam.apply`. No OS input, window
//! activation or cursor movement is part of this boundary.
//!
//! # Postcondition contract
//!
//! After the seam applies a settled interaction, the host reads one typed observation:
//!
//! * `build-road` and `place-building`: a `unit-snapshot` before/after reference diff;
//! * `assign-zone`: `zone-lots` before/after RCI lot counts;
//! * `click` and `drag`: `get-build-tools` selected-tool state before/after.
//!
//! A seam that queues work over later frames returns `{"settled": false, ...}` in its receipt;
//! the host then reports `unobserved` with that concrete reason instead of claiming a change. A
//! failed or malformed post-apply observation also reports `unobserved` (with `verified: false`),
//! while a seam that returns a non-object or malformed receipt is reported as an indeterminate
//! failure rather than a success.

use std::time::Instant;

use serde_json::{Value, json};

use super::ROUTER;

mod postcondition;
mod types;

pub(crate) use types::*;

/// Why a dispatched interaction is refused or could not be trusted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InteractionRefusal {
    /// The host or seam has no qualified capability for this operation.
    Unavailable(&'static str),
    /// Refused before any game change (stale capture, expired deadline, revoked authority, or
    /// failed active-Sandbox precondition verification).
    Denied(&'static str),
    /// The seam committed or returned an untrustworthy result; the outcome is indeterminate.
    Failed(String),
}

impl InteractionRefusal {
    /// Encode the refusal as the reply envelope [`crate::game_operation_state::OperationRecord`]
    /// expects: `dispatched: false` for a refusal before any game change, `dispatched: true` for
    /// an indeterminate outcome.
    pub(crate) fn into_reply(self) -> String {
        match self {
            Self::Unavailable(reason) | Self::Denied(reason) => {
                json!({"ok": false, "dispatched": false, "error": reason}).to_string()
            }
            Self::Failed(reason) => {
                json!({"ok": false, "dispatched": true, "error": reason}).to_string()
            }
        }
    }
}

/// Game-thread facilities an installed seam may use while applying an admitted request.
pub(crate) struct InteractionContext<'a> {
    /// Re-check the native owner, client grant revision, Sandbox scope and window binding.
    pub(crate) authorize: &'a dyn Fn() -> bool,
    /// Re-check that a capture-bound gesture still names a fresh receipt for this session/window.
    pub(crate) capture_current: &'a dyn Fn(u64) -> bool,
    /// Evaluate an EAWebKit router script on the verified owning window binding.
    pub(crate) evaluate: &'a dyn Fn(&str, &str) -> Result<String, String>,
    /// Absolute deadline for this operation.
    pub(crate) deadline: Instant,
}

impl InteractionContext<'_> {
    /// Evaluate one bounded JSON request through the game's EAWebKit router on this thread and
    /// return its `result` object. This is the host-supported way for a seam to read precondition
    /// and postcondition state (`observe`, `region-details`, `unit-snapshot`, `zone-lots`,
    /// `get-build-tools`, ...).
    pub(crate) fn evaluate_router(&self, request: &Value) -> Result<Value, String> {
        let reply = (self.evaluate)(ROUTER, &request.to_string())?;
        let parsed: Value = serde_json::from_str(&reply)
            .map_err(|error| format!("EAWebKit router returned malformed JSON ({error})"))?;
        if parsed.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(format!("EAWebKit router refused the read: {reply}"));
        }
        Ok(parsed.get("result").cloned().unwrap_or(Value::Null))
    }

    /// Whether the operation deadline has already passed.
    pub(crate) fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }
}

/// Host boundary for the native game-interaction seam.
///
/// A seam reports which catalogued operations it is qualified to perform and applies an already
/// admitted request on the game's owning thread. The default implementation is fail-closed: it
/// reports no operations and refuses every request without touching the game.
pub(crate) trait InteractionSeam: Send + Sync {
    /// Operations this seam is qualified to apply. The readiness catalogue reports an operation
    /// ready only when the installed seam lists it (and the Sandbox scope is configured).
    fn operations(&self) -> &'static [InteractionOperation] {
        &[]
    }

    /// Apply one admitted request on the owning game thread and return the seam receipt object.
    ///
    /// The receipt may carry `"settled": false` when the seam queued the gesture over later
    /// frames; the host then reports an `unobserved` postcondition instead of a claimed change.
    /// Every other member is bounded and echoed under `result.receipt`. Admission validation is
    /// already complete: a seam must not accept un-admitted fields, and must re-check
    /// `context.authorize()` immediately before committing to native state.
    fn apply(
        &self,
        admitted: &AdmittedInteraction,
        context: &InteractionContext<'_>,
    ) -> Result<Value, InteractionRefusal> {
        let _ = (admitted, context);
        Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL,
        ))
    }
}

/// Fail-closed seam used when this build installs no qualified native interaction seam.
pub(crate) struct NoInteractionSeam;

impl InteractionSeam for NoInteractionSeam {}

static NO_INTERACTION_SEAM: NoInteractionSeam = NoInteractionSeam;

/// Return the qualified native interaction seam installed in this build.
///
/// This is the single registration point for a native seam. On the retail x86 target the
/// build-pinned native seam is consulted directly (no env flag gate); it advertises only
/// `click`/`drag` and only after its build/signature/object gates pass. When it advertises
/// nothing (unverified build, unresolved signatures or a non-x86 target), this returns
/// [`NoInteractionSeam`] and every interaction operation stays `missing-interaction-seam`.
pub(crate) fn installed_interaction_seam() -> &'static dyn InteractionSeam {
    #[cfg(all(windows, target_arch = "x86", not(test)))]
    {
        let native = crate::win32_interaction_seam::installed_native_interaction_seam();
        if !native.operations().is_empty() {
            return native;
        }
    }
    &NO_INTERACTION_SEAM
}

/// Verify deadline, owning-thread authority and (for capture-bound gestures) capture freshness.
fn check_live_authority(
    admitted: &AdmittedInteraction,
    context: &InteractionContext<'_>,
) -> Result<(), InteractionRefusal> {
    if context.expired() {
        return Err(InteractionRefusal::Denied(
            "The interaction operation expired before the seam applied it",
        ));
    }
    if !(context.authorize)() {
        return Err(InteractionRefusal::Denied(
            "Game operation authority was revoked, busy, or stale",
        ));
    }
    if let Some(capture_id) = admitted.request.capture_id()
        && !(context.capture_current)(capture_id)
    {
        return Err(InteractionRefusal::Denied(STALE_CAPTURE_REASON));
    }
    Ok(())
}

/// Route one admitted interaction through `seam` on the owning game thread.
///
/// Returns the JSON receipt for the operation record (`{"ok":true,"result":{...}}`) on success,
/// or the typed refusal the caller maps through [`InteractionRefusal::into_reply`]. This function
/// is production code: `win32_game_operations` calls it inside its owning-thread job, and tests
/// pass a test-qualified seam to prove routing without claiming a real game seam.
pub(crate) fn route_interaction(
    seam: &dyn InteractionSeam,
    admitted: &AdmittedInteraction,
    context: &InteractionContext<'_>,
) -> Result<String, InteractionRefusal> {
    let operation = admitted.request.operation();
    if !seam.operations().contains(&operation) {
        return Err(InteractionRefusal::Unavailable(
            MISSING_INTERACTION_SEAM_DETAIL,
        ));
    }
    check_live_authority(admitted, context)?;
    postcondition::verify_active_sandbox(admitted.target, context)?;
    let before = postcondition::read_observation(operation, context).map_err(|_| {
        InteractionRefusal::Denied(
            "Could not read the interaction precondition observation before applying",
        )
    })?;
    check_live_authority(admitted, context)?;
    let receipt = seam.apply(admitted, context)?;
    postcondition::validate_seam_receipt(&receipt)?;
    let settled = receipt
        .get("settled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let postcondition = if settled {
        let after = postcondition::read_observation(operation, context);
        postcondition::build_postcondition(operation, before, after)
    } else {
        postcondition::InteractionPostcondition::Unobserved {
            reason: "the seam queued the interaction; no settled postcondition was observed yet"
                .to_owned(),
        }
    };
    Ok(json!({
        "ok": true,
        "result": {
            "operation": operation.name(),
            "target": admitted.target.to_json(),
            "postcondition": postcondition.to_json(),
            "receipt": receipt,
        }
    })
    .to_string())
}
