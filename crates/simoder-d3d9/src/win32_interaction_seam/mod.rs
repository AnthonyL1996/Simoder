//! Opt-in v1 native click/drag interaction seam (screen path).
//!
//! # Scope
//!
//! This seam implements only the two capture-bound screen gestures admitted by
//! [`crate::game_operations::interaction`]: `click` and `drag`. It drives the game's own
//! `cGameAppMode` mouse handlers (down, move/pick, up) on the owning thread and records the
//! engine state they accept. It does **not** implement `build-road`, `assign-zone` or
//! `place-building`: the world-to-screen projection and the direct tool-apply layer are not yet
//! qualified, so those three operations stay `missing-interaction-seam`.
//!
//! # Fail-closed gates
//!
//! The seam is enabled by default on verified retail x86 builds (no environment flag gate). It
//! reports `click`/`drag` ready only when all of the following hold in the running process:
//!
//! * the loader published a verified retail `SimCity.exe` build assessment;
//! * every [`catalogue::InteractionNativeTarget`] entry resolved through the pinned hook
//!   build-policy layer with its exact 16-byte `10.3.6.0` entry prefix;
//! * before a gesture commits, the live view manager, active `SimCity` app mode, input manager,
//!   active `SCUpdateAppMode`, physics world, camera/viewport and their vtable slots match the
//!   resolved targets, the app-mode input gate and UI gate report ready, and the game's own
//!   move/pick handler runs for the start point.
//!
//! Any failed gate refuses the request before or during the gesture and never falls back to OS
//! input, window activation, message posting, cursor movement or a remembered capture.
//!
//! # Qualification status
//!
//! **Live qualification is pending.** This v1 seam exists to run the documented live probe on a
//! disposable Sandbox city; it must not be treated as qualified until that probe (obscured and
//! minimized window, zero foreground/cursor/input change, captured evidence and postcondition
//! observations) is recorded. The receipt returned by a successful probe lists the gates and the
//! accepted engine state so the probe can distinguish a refused gate from a gesture the engine
//! consumed.
//!
//! # Limits
//!
//! * The gesture is synchronous within one owning-thread job: down, bounded intermediate
//!   move/pick samples, then up. The game's input-manager update that publishes the `clicked`
//!   action flag still runs on its normal frame; if the game loop is not ticking (for example a
//!   minimized window that fully pauses it), the seam fails closed when the input manager still
//!   holds a previous pending event and never calls the update pump itself.
//! * A drag issues at most [`geometry::MAX_DRAG_SAMPLES`] move/pick calls; larger admitted step
//!   counts are refused explicitly.
//! * The up handler resolves native click/double-click geometry (elapsed < 1 s and distance <= 5 px,
//!   or extended press state); a long drag primarily feeds the move/pick hover state and the
//!   input-manager press/release state for the active mode to consume. That behavioural link is
//!   exactly what the live probe must confirm.
//! * Interaction isolation is serialization plus a single in-flight guard; strict exclusion of a
//!   simultaneous real player click would need a new input-enqueuer hook and is not part of v1.

mod catalogue;
mod geometry;
mod gesture;
#[cfg(all(windows, target_arch = "x86", not(test)))]
mod live;
#[cfg(test)]
mod tests;

use crate::game_operations::interaction::InteractionOperation;

/// Operations this v1 seam can ever qualify for.
static PROBE_OPERATIONS: [InteractionOperation; 2] =
    [InteractionOperation::Click, InteractionOperation::Drag];

/// Operations the v1 seam advertises given its build and resolution gates.
///
/// Only `click` and `drag` are ever returned. `build-road`, `assign-zone` and
/// `place-building` are deliberately absent so the readiness catalogue keeps them at
/// `missing-interaction-seam`.
pub(crate) fn qualified_operations(
    build_verified: bool,
    targets_resolved: bool,
) -> &'static [InteractionOperation] {
    if build_verified && targets_resolved {
        &PROBE_OPERATIONS
    } else {
        &[]
    }
}

#[cfg(all(windows, target_arch = "x86", not(test)))]
mod installed {
    //! Owning-thread installation surface for the x86 retail target.

    use std::sync::OnceLock;

    use serde_json::Value;

    use super::{catalogue, qualified_operations};
    use crate::game_operations::interaction::{
        AdmittedInteraction, InteractionContext, InteractionOperation, InteractionRefusal,
        InteractionSeam, MISSING_INTERACTION_SEAM_DETAIL,
    };
    use crate::win32_hook_util::snapshot_loaded_module;

    /// Process-lifetime resolution result. Only populated after a verified retail build
    /// assessment; a resolved failure is kept fail-closed for the process lifetime.
    static RESOLUTION: OnceLock<Result<catalogue::ResolvedNativeTargets, String>> = OnceLock::new();
    /// The one installed seam instance.
    static SEAM: NativeInteractionSeam = NativeInteractionSeam;

    /// Return the verified target batch, resolving it once after the build gate passes.
    ///
    /// `operations()` can be called from startup probes, capabilities and admission on arbitrary
    /// threads, so resolution only reads the loaded module image and the loader-published build
    /// assessment (both thread-safe); it never touches game-thread objects or mutable game state.
    fn resolved_targets() -> Option<&'static catalogue::ResolvedNativeTargets> {
        if !crate::diagnostics_observation::verified_game_build() {
            return None;
        }
        let resolution = RESOLUTION.get_or_init(|| {
            let snapshot = snapshot_loaded_module(None)?;
            catalogue::ResolvedNativeTargets::resolve(
                &snapshot.as_view(),
                catalogue::RETAIL_BUILD_SHA256,
            )
        });
        resolution.as_ref().ok()
    }

    /// Native interaction seam backed by the verified `cGameAppMode`/`cGameInputManager` entries.
    struct NativeInteractionSeam;

    impl InteractionSeam for NativeInteractionSeam {
        fn operations(&self) -> &'static [InteractionOperation] {
            qualified_operations(
                crate::diagnostics_observation::verified_game_build(),
                resolved_targets().is_some(),
            )
        }

        fn apply(
            &self,
            admitted: &AdmittedInteraction,
            context: &InteractionContext<'_>,
        ) -> Result<Value, InteractionRefusal> {
            let Some(resolved) = resolved_targets() else {
                return Err(InteractionRefusal::Unavailable(
                    MISSING_INTERACTION_SEAM_DETAIL,
                ));
            };
            super::live::apply(resolved, admitted, context)
        }
    }

    /// Return the installed v1 native interaction seam (fail-closed until every gate passes).
    pub(crate) fn installed_native_interaction_seam() -> &'static dyn InteractionSeam {
        &SEAM
    }
}

#[cfg(all(windows, target_arch = "x86", not(test)))]
pub(crate) use installed::installed_native_interaction_seam;
