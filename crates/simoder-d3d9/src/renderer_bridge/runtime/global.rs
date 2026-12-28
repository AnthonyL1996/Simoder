#![forbid(unsafe_code)]

//! Process-global bridge singleton, live-authorized entry points and native lifecycle hooks.
//!
//! Compilation, pack I/O and live ModManager authorization resolution run outside the core lock;
//! only short state reads/commits and the Present-boundary swap take the lock. The Present fast
//! path (no pending generation) is lock-free apart from one relaxed atomic ordinal increment.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use serde_json::Value;
use simoder_core::LogLevel;

use super::super::emit_bridge_log;
use super::super::hlsl::{HlslCompiler, default_compiler};
use super::super::ledger::HandleOrigin;
use super::super::manifest::BuildPin;
use super::super::pack::discover_packs;
use super::super::program::{ProgramSnapshot, Stage};
#[cfg(all(windows, not(test)))]
use super::super::swap::NativeHandleOps;
#[cfg(not(all(windows, not(test))))]
use super::super::swap::UnavailableHandleOps;
use super::ProgramRef;
use super::authorization::{
    BridgePaths, ModRootProvider, live_mod_roots, live_mod_roots_with_warnings,
};
use super::core::BridgeCore;
use super::plan::{execute_plan, run_validate};
use crate::pe::BuildAssessment;

/// Global bridge core; short critical sections only.
static CORE: OnceLock<Mutex<BridgeCore>> = OnceLock::new();
/// Serializes `authorization_tick` across the game/UI mod-sync lane and the hot-reload watcher
/// thread without blocking the render thread (`CORE` is only held for short reads/commits).
static AUTHORIZATION_LOCK: Mutex<()> = Mutex::new(());
/// Maximum discovery retries inside one `authorization_tick` when live roots mutate mid-scan.
const MAX_AUTHORIZATION_PASSES: usize = 4;
/// Whether a bridge core has been installed (bootstrap); avoids locking for disabled creation.
static INITIALIZED: AtomicBool = AtomicBool::new(false);
/// Lock-free Present fast-path flag: true while a pending generation awaits Present.
static PENDING: AtomicBool = AtomicBool::new(false);
/// Lock-free Present ordinal.
static PRESENT_ORDINAL: AtomicU64 = AtomicU64::new(0);

/// Result of one automatic hot-reload attempt on the watcher thread.
#[derive(Debug)]
pub(crate) struct HotReloadResult {
    /// Whether a hot pending generation was committed; `false` means the attempt was deferred
    /// because a pending generation or a newer active generation won the race.
    pub(crate) staged: bool,
}

fn core() -> &'static Mutex<BridgeCore> {
    CORE.get_or_init(|| Mutex::new(BridgeCore::empty()))
}

/// Mark whether a pending generation exists (called with the core lock held).
pub(super) fn set_pending_flag(pending: bool) {
    PENDING.store(pending, Ordering::Release);
}

/// Ensure the global bridge core exists before first use.
pub(crate) fn ensure_initialized() {
    let _ = core();
}

/// Run `f` against the global core under its lock.
fn with_core<R>(f: impl FnOnce(&mut BridgeCore) -> R) -> R {
    let mut guard = core().lock();
    // The render thread increments PRESENT_ORDINAL without the lock; synchronize the core's copy
    // at every locked entry so status, firstPresent and tests observe the lock-free fast path.
    guard.present_ordinal = guard
        .present_ordinal
        .max(PRESENT_ORDINAL.load(Ordering::Relaxed));
    f(&mut guard)
}

/// Clone the bootstrapped paths, or report that the bridge is not bootstrapped.
fn live_roots_for_global() -> Result<Vec<(String, PathBuf)>, String> {
    let paths = with_core(|core| core.paths.clone());
    let Some(paths) = paths else {
        return Err("renderer bridge is not bootstrapped".into());
    };
    Ok(paths.live_mod_roots())
}

/// Bootstrap discovery and the automatic hot-reload/authorization watcher off the render thread.
///
/// The bridge is admitted only for an enabled runtime on the verified retail file. Its pack pin
/// is always the canonical verified retail pin ([`BuildPin::for_bootstrap`]): the loaded `.text`
/// digest, not the packed on-disk raw `.text` digest carried by the assessment for diagnostics.
pub(crate) fn bootstrap(
    data_root: &std::path::Path,
    _mods_root: &std::path::Path,
    build: Option<&BuildAssessment>,
    enabled: bool,
) {
    let Some(build) = BuildPin::for_bootstrap(build, enabled) else {
        let mut guard = core().lock();
        *guard = BridgeCore::disabled(BuildPin::from_config());
        set_pending_flag(false);
        INITIALIZED.store(true, Ordering::Release);
        drop(guard);
        emit_bridge_log(
            LogLevel::Info,
            "BRIDGE disabled reason=unverified-build-or-runtime-disabled",
        );
        return;
    };
    // Resolve the initial authorization and warnings outside the core lock.
    let (mod_roots, warnings) = live_mod_roots_with_warnings();
    let provider: ModRootProvider = Arc::new(live_mod_roots);
    let paths = BridgePaths::with_live_mod_roots(data_root, mod_roots.clone(), provider);
    let discovery = discover_packs(Some(&paths.standalone_root), &mod_roots, &build);
    let mut core_value = BridgeCore::from_discovery(paths, build, discovery);
    for warning in warnings {
        core_value.record_error(&warning);
    }
    let mut guard = core().lock();
    *guard = core_value;
    set_pending_flag(false);
    PRESENT_ORDINAL.store(0, Ordering::Relaxed);
    INITIALIZED.store(true, Ordering::Release);
    drop(guard);
    super::super::hot_reload::spawn_watcher();
}

/// Selection used by `device_proxy/native.rs` for one SM3 shader creation (render thread).
pub(crate) fn select_override(
    stage: Stage,
    input_dwords: &[u32],
    baseline_dwords: &[u32],
    is_shadow: bool,
) -> SelectionOutcome {
    if !INITIALIZED.load(Ordering::Acquire) {
        return SelectionOutcome::default();
    }
    let input = crate::shader_bytecode::dwords_to_bytes(input_dwords);
    let baseline = crate::shader_bytecode::dwords_to_bytes(baseline_dwords);
    let snapshot = ProgramSnapshot::observe(stage, &input, &baseline);
    with_core(|core| core.observe_and_select(stage, snapshot, is_shadow))
}

/// Record a created shader handle reported by `device_proxy/native.rs`.
pub(crate) fn on_shader_created(
    handle: usize,
    stage_code: u32,
    origin_code: u32,
    override_hr: i32,
    is_shadow: bool,
    program: Option<ProgramRef>,
) {
    let Some(stage) = Stage::from_c_code(stage_code) else {
        emit_bridge_log(
            LogLevel::Warning,
            &format!("BRIDGE warning invalid-shader-created-stage={stage_code}"),
        );
        return;
    };
    let Some(origin) = HandleOrigin::from_c_code(origin_code) else {
        emit_bridge_log(
            LogLevel::Warning,
            &format!("BRIDGE warning invalid-shader-created-origin={origin_code}"),
        );
        return;
    };
    with_core(|core| {
        core.on_shader_created(handle, stage, origin, override_hr, is_shadow, program)
    });
}

/// Lifecycle hook: a device was created; clear the handle ledger, keep the active generation.
pub(crate) fn on_device_created(_device: usize) {
    with_core(|core| core.on_device_created());
}

/// Lifecycle hook: called before `IDirect3DDevice9::Reset`; shader objects survive Reset, so the
/// ledger, aliases and bridge-owned handles are retained (only a new device clears them).
#[cfg(all(windows, not(test)))]
pub(crate) fn on_reset_before(_device: usize) {
    let mut ops = NativeHandleOps;
    with_core(|core| core.on_reset_before_with(&mut ops));
}

/// Lifecycle hook for non-native/test builds: no COM handles exist to release.
#[cfg(not(all(windows, not(test))))]
pub(crate) fn on_reset_before(_device: usize) {
    let mut ops = UnavailableHandleOps;
    with_core(|core| core.on_reset_before_with(&mut ops));
}

/// Lifecycle hook: called before Present; lock-free ordinal fast path, swap only when pending.
#[cfg(all(windows, not(test)))]
pub(crate) fn on_present_before(device: usize) {
    let ordinal = PRESENT_ORDINAL
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1);
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    let mut ops = NativeHandleOps;
    with_core(|core| core.on_present_before_at(ordinal, device, &mut ops));
}

/// Lifecycle hook for non-native/test builds.
#[cfg(not(all(windows, not(test))))]
pub(crate) fn on_present_before(device: usize) {
    let ordinal = PRESENT_ORDINAL
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1);
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    let mut ops = UnavailableHandleOps;
    with_core(|core| core.on_present_before_at(ordinal, device, &mut ops));
}

/// Active pack id and source root, if one is currently active (hot-reload poller).
pub(crate) fn active_pack_identity() -> Option<(String, PathBuf)> {
    with_core(|core| core.active_identity())
}

/// Reconcile live mod authorization and re-discover packs when the authorized roots changed.
///
/// Called on both the watcher thread and the game/UI mod-sync lane before `onEnable`/`onDisable`.
/// Calls are serialized by `AUTHORIZATION_LOCK` so a concurrent watcher pass cannot overwrite or
/// drop freshly authorized packs before `onEnable` selects them. Discovery runs off `CORE` and
/// updates only the pack catalogue and committed roots without invalidating or recompiling an
/// already-active pack.
///
/// Reconciliation runs on every tick, even when the live roots equal the last committed roots, so a
/// retried Clear or a pending unauthorized target is never stranded. Roots advance only when the
/// discovered snapshot still matches the current live authorization; if roots mutate mid-scan,
/// discovery retries up to `MAX_AUTHORIZATION_PASSES` times before deferring to the next tick.
pub(crate) fn authorization_tick() {
    let _serial = AUTHORIZATION_LOCK.lock();
    let mut logged_begin = false;
    for _ in 0..MAX_AUTHORIZATION_PASSES {
        let Ok(live) = live_roots_for_global() else {
            return;
        };
        let prepared: Result<_, String> = with_core(|core| {
            let changed = core.mod_roots_changed(&live);
            core.reconcile_authorization(&live);
            if !changed {
                return Ok(None);
            }
            let plan = core.prepare_authorization_discovery(live.clone())?;
            Ok(Some(plan))
        });
        let plan = match prepared {
            Ok(Some(plan)) => plan,
            Ok(None) => return,
            Err(error) => {
                emit_bridge_log(
                    LogLevel::Warning,
                    &format!("BRIDGE authorization-changed refresh-failed reason={error}"),
                );
                return;
            }
        };
        if !logged_begin {
            emit_bridge_log(LogLevel::Info, "BRIDGE authorization-changed refresh=begin");
            logged_begin = true;
        }
        let executed = match execute_plan(plan, default_compiler()) {
            Ok(executed) => executed,
            Err(error) => {
                with_core(|core| core.record_error(&format!("refresh-rejected: {error}")));
                emit_bridge_log(
                    LogLevel::Warning,
                    &format!("BRIDGE authorization-changed refresh-failed reason={error}"),
                );
                return;
            }
        };
        let Ok(live_after) = live_roots_for_global() else {
            return;
        };
        if live_after != live {
            with_core(|core| core.reconcile_authorization(&live_after));
            continue;
        }
        let applied = with_core(|core| {
            core.reconcile_authorization(&live_after);
            core.commit_authorization_discovery(executed, &live_after)
        });
        if applied {
            emit_bridge_log(
                LogLevel::Info,
                "BRIDGE authorization-changed refresh=applied",
            );
            return;
        }
    }
    emit_bridge_log(
        LogLevel::Info,
        "BRIDGE authorization-changed refresh=deferred",
    );
}

/// Stage an automatic hot-reload Clear when the active pack disappeared; only while `expected_pack_id`
/// is still active so a concurrent manual selection wins.
pub(crate) fn stage_hot_reload_clear(expected_pack_id: &str) -> bool {
    with_core(|core| {
        if core.active_id() != Some(expected_pack_id) {
            return false;
        }
        core.stage_hot_reload_clear()
    })
}

/// Re-read and recompile the active pack for the automatic hot-reload poller; compilation runs
/// outside the core lock and the result is staged as a hot pending generation (never applied here).
///
/// Live mod roots are resolved outside the lock and handed to
/// [`BridgeCore::prepare_reload_with_roots`]. The commit is conditional: it is deferred if any
/// pending generation appeared (manual wins) or if the active generation or authorization changed
/// while the compile ran.
pub(crate) fn hot_reload_active(expected_pack_id: &str) -> Result<HotReloadResult, String> {
    hot_reload_active_with_compiler(expected_pack_id, default_compiler())
}

/// Host-test entry point for the hot-reload path with an injected HLSL compiler.
#[cfg(test)]
pub(crate) fn hot_reload_active_for_test(
    expected_pack_id: &str,
    compiler: &dyn HlslCompiler,
) -> Result<HotReloadResult, String> {
    hot_reload_active_with_compiler(expected_pack_id, compiler)
}

/// Shared hot-reload implementation with an injectable compiler (host tests inject a fake).
pub(crate) fn hot_reload_active_with_compiler(
    expected_pack_id: &str,
    compiler: &dyn HlslCompiler,
) -> Result<HotReloadResult, String> {
    let live = live_roots_for_global()?;
    let prepared = with_core(
        |core| -> Result<
            Option<(super::plan::SelectionPlan, Option<super::core::ActiveToken>)>,
            String,
        > {
            if core.active_id() != Some(expected_pack_id) || core.has_pending() {
                return Ok(None);
            }
            let expected_active = core.active_token();
            let plan = core.prepare_reload_with_roots(None, &live)?;
            Ok(Some((plan, expected_active)))
        },
    )?;
    let Some((plan, expected_active)) = prepared else {
        return Ok(HotReloadResult { staged: false });
    };
    let executed = match execute_plan(plan, compiler) {
        Ok(executed) => executed,
        Err(error) => {
            with_core(|core| core.record_error(&format!("hot-reload-rejected: {error}")));
            emit_bridge_log(
                LogLevel::Warning,
                &format!("BRIDGE hot-reload-rejected reason={error}"),
            );
            return Err(error);
        }
    };
    // Re-resolve live roots outside the lock before committing so a revocation during compilation
    // cannot be published as a hot generation. Reconciliation may also stage a Clear.
    let live_after = live_roots_for_global()?;
    let staged = with_core(|core| {
        core.reconcile_authorization(&live_after);
        core.commit_hot_reload_if(executed, &expected_active)
    });
    if !staged {
        emit_bridge_log(
            LogLevel::Info,
            "BRIDGE hot-reload-deferred reason=pending-or-active-changed",
        );
    }
    Ok(HotReloadResult { staged })
}

/// Select an active pack (or clear with `None`); owner-bound when `owner` is `Some`.
pub(crate) fn select_pack(owner: Option<&str>, pack_id: Option<&str>) -> Result<Value, String> {
    select_pack_with(owner, pack_id, default_compiler())
}

/// Test-only selection with an injected compiler so discovery and immediate selection can be
/// exercised without the host D3DX9 compiler.
#[cfg(test)]
pub(crate) fn select_pack_with_compiler(
    owner: Option<&str>,
    pack_id: Option<&str>,
    compiler: &dyn HlslCompiler,
) -> Result<Value, String> {
    select_pack_with(owner, pack_id, compiler)
}

/// Shared owner-bound selection flow using the supplied compiler.
fn select_pack_with(
    owner: Option<&str>,
    pack_id: Option<&str>,
    compiler: &dyn HlslCompiler,
) -> Result<Value, String> {
    let live = live_roots_for_global()?;
    let plan = with_core(|core| {
        core.reconcile_authorization(&live);
        core.prepare_select_with_roots(owner, pack_id, &live)
    })?;
    let executed = match execute_plan(plan, compiler) {
        Ok(executed) => executed,
        Err(error) => {
            with_core(|core| core.record_error(&format!("select-rejected: {error}")));
            return Err(error);
        }
    };
    with_core(|core| core.commit_executed(executed))
}

/// Re-read and recompile the active pack from disk (cache reused by content fingerprint).
pub(crate) fn reload_active(owner: Option<&str>) -> Result<Value, String> {
    let live = live_roots_for_global()?;
    let plan = with_core(|core| {
        core.reconcile_authorization(&live);
        core.prepare_reload_with_roots(owner, &live)
    })?;
    let executed = match execute_plan(plan, default_compiler()) {
        Ok(executed) => executed,
        Err(error) => {
            with_core(|core| core.record_error(&format!("reload-rejected: {error}")));
            return Err(error);
        }
    };
    with_core(|core| core.commit_executed(executed))
}

/// Rediscover packs and recompile the active pack after invalidating its cache (manual action).
pub(crate) fn refresh_packs(owner: Option<&str>) -> Result<Value, String> {
    let live = live_roots_for_global()?;
    let plan = with_core(|core| {
        core.reconcile_authorization(&live);
        core.prepare_refresh(owner)
    })?;
    let executed = match execute_plan(plan, default_compiler()) {
        Ok(executed) => executed,
        Err(error) => {
            with_core(|core| core.record_error(&format!("refresh-rejected: {error}")));
            return Err(error);
        }
    };
    // Serialize the post-compile live-root check and commit against `authorization_tick` without
    // holding `AUTHORIZATION_LOCK` across off-lock HLSL compilation.
    let _serial = AUTHORIZATION_LOCK.lock();
    let live_after = live_roots_for_global()?;
    with_core(|core| {
        core.reconcile_authorization(&live_after);
        core.commit_manual_refresh(executed, &live_after)
    })
}

/// Validate one discovered pack without activating it. Pack I/O, HLSL compilation and cache I/O
/// run outside the core lock; only job preparation and error/report commit take the lock.
pub(crate) fn validate_pack(pack_id: &str) -> Result<Value, String> {
    let compiler = default_compiler();
    let live = live_roots_for_global()?;
    let job = with_core(|core| {
        core.reconcile_authorization(&live);
        core.prepare_validate_with_roots(pack_id, &live)
    })?;
    let outcome = run_validate(&job, compiler);
    with_core(|core| core.commit_validate(&job, outcome))
}

/// Inspect one discovered pack without compiling or activating it.
///
/// A mod scope (`owner = Some(mod_id)`) may inspect only its own pack; the host scope (`None`) may
/// inspect any discovered pack. `live` roots are resolved outside the core lock.
pub(crate) fn inspect_pack(owner: Option<&str>, pack_id: &str) -> Result<Value, String> {
    let live = live_roots_for_global()?;
    with_core(|core| core.inspect_json(owner, pack_id, &live))
}

/// Install `core` as the process-global bridge for one test body and restore the previous state.
///
/// Renderer bridge tests normally drive `BridgeCore` directly; Base API tests need the global
/// singleton so their Lua calls exercise the real owner-scoped entry points. Tests using this
/// helper are serialized and must not run concurrently with bootstrap-based tests.
#[cfg(test)]
pub(crate) fn with_test_core<R>(test_core: BridgeCore, f: impl FnOnce() -> R) -> R {
    static TEST_CORE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = TEST_CORE_LOCK.lock();
    let previous_initialized = INITIALIZED.swap(true, Ordering::AcqRel);
    let previous = {
        let mut guard = core().lock();
        let previous = std::mem::replace(&mut *guard, test_core);
        set_pending_flag(false);
        PRESENT_ORDINAL.store(0, Ordering::Relaxed);
        previous
    };
    let result = f();
    let mut guard = core().lock();
    *guard = previous;
    set_pending_flag(false);
    drop(guard);
    INITIALIZED.store(previous_initialized, Ordering::Release);
    result
}

/// Current bridge status JSON.
pub(crate) fn status_json() -> Value {
    with_core(|core| core.status_json())
}

/// Discovered pack list JSON.
pub(crate) fn packs_json() -> Value {
    with_core(|core| core.packs_json())
}

/// Bounded program catalogue JSON.
pub(crate) fn programs_json(offset: usize, limit: usize) -> Value {
    with_core(|core| core.programs_json(offset, limit))
}

/// Recent bridge-error ring JSON.
pub(crate) fn errors_json() -> Value {
    with_core(|core| core.errors_json())
}

pub(crate) use super::core::SelectionOutcome;
